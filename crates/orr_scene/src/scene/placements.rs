//! CPU placements on creation. The caller may fill the transforms after adding the copies,
//! so the frame assigns their partitions once all the writers have finished.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::Zeroable;
use orr_gpu::GpuPtr;
use orr_math::Vec3;
use orr_pack::AffineRows;
use rustc_hash::FxHashMap;

use super::{InstanceRange, InstancesDesc, Scene, TransformGroupId};
use crate::memory::UploadWindow;
use crate::upload::Record;

#[derive(Default)]
pub(crate) struct InitialPlacements(Mutex<FxHashMap<TransformGroupId, Batch>>);

#[derive(Default)]
struct Batch {
    writes: Vec<(u32, GpuPtr<AffineRows>, Vec<AffineRows>)>,
    live_start: usize,
    copies: Vec<(InstanceRange, u32, GpuPtr<u32>)>,
}

impl InitialPlacements {
    // The upload window may be write-combined device memory. Keep the initial writes
    // in host memory until we have read the translations.
    #[allow(clippy::mut_from_ref, reason = "a separate allocation for each write")]
    pub(super) fn write(
        &self,
        group: TransformGroupId,
        first: u32,
        count: u32,
        src: GpuPtr<AffineRows>,
    ) -> &mut [AffineRows] {
        let mut batches = self.0.lock().unwrap();
        let batch = batches.entry(group).or_default();
        let mut rows = vec![AffineRows::zeroed(); count as usize];
        let ptr = rows.as_mut_ptr();
        batch.writes.push((first, src, rows));
        // SAFETY: the inner Vec owns a distinct allocation. Appending writes moves only
        // the Vec headers. Access to their contents requires &mut self in finish, after
        // the last borrow of the frame, including this slice, has ended.
        unsafe { std::slice::from_raw_parts_mut(ptr, count as usize) }
    }

    pub(super) fn add(&self, desc: &InstancesDesc, first: u32, src: GpuPtr<u32>) {
        let range = InstanceRange {
            first,
            count: desc.copies,
        };
        self.0
            .lock()
            .unwrap()
            .entry(desc.transforms)
            .or_default()
            .copies
            .push((range, desc.first, src));
    }

    pub(super) fn remove(&self, group: TransformGroupId) {
        if let Some(batch) = self.0.lock().unwrap().get_mut(&group) {
            // The id is reusable immediately, but slices from write still borrow the frame.
            batch.live_start = batch.writes.len();
            batch.copies.clear();
        }
    }

    pub(crate) fn finish(&mut self, scene: &Scene, window: &mut UploadWindow, seq: &AtomicU64) {
        let mut batches = std::mem::take(self.0.get_mut().unwrap());
        if batches.is_empty() {
            return;
        }
        let cpu = &mut *scene.cpu.lock().unwrap();
        let mut sets = FxHashMap::default();
        let mut positions = FxHashMap::default();
        for (&id, batch) in &mut batches {
            positions.clear();
            for (index, (first, src, rows)) in batch.writes.drain(..).enumerate() {
                window.write(src, &rows);
                if index >= batch.live_start && !batch.copies.is_empty() {
                    for (i, row) in (first..).zip(rows) {
                        positions.insert(i, Vec3::from_array(row.rows.map(|r| r[3])));
                    }
                }
            }
            if batch.copies.is_empty() {
                continue;
            }
            let anchor = cpu.groups[id.0 as usize]
                .as_ref()
                .expect("live placement group")
                .anchor;
            for &(range, first, _) in &batch.copies {
                for i in 0..range.count {
                    let slot = range.first + i;
                    if let Some(&p) = positions.get(&(first + i))
                        && let Some(cost) = cpu.ptlas.placed_cost(slot)
                    {
                        sets.entry((anchor.cell, cost))
                            .or_insert_with(Vec::new)
                            .push((slot, p + anchor.offset));
                    }
                }
            }
        }
        for points in sets.values() {
            cpu.ptlas.group_spatially(points);
        }
        for batch in batches.values() {
            for &(range, _, src) in &batch.copies {
                window.write(src, cpu.ptlas.assignments(range.first, range.count));
                cpu.records.push(Record::values(
                    seq.fetch_add(1, Ordering::Relaxed),
                    cpu.ptlas.slot_table.entry(range.first),
                    src,
                    range.count,
                ));
            }
        }
    }
}
