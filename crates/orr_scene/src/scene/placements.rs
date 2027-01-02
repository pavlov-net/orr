//! CPU placements on creation. The caller may fill the transforms after adding the copies,
//! so the frame assigns their partitions once all the writers have finished.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::Zeroable;
use orr_gpu::{Device, GpuPtr};
use orr_math::Vec3;
use orr_pack::{Aabb, AffineRows};

use super::{InstanceRange, InstancesDesc, ModelId, Scene, TransformGroupId};
use crate::memory::UploadWindow;
use crate::mount::Mounts;
use crate::upload::Record;

#[derive(Default)]
pub(crate) struct InitialPlacements(Mutex<BTreeMap<TransformGroupId, Batch>>);

#[derive(Default)]
struct Batch {
    writes: Vec<(u32, GpuPtr<AffineRows>, Vec<AffineRows>)>,
    live_start: usize,
    copies: Vec<(InstanceRange, u32, ModelId, GpuPtr<u32>)>,
}

impl InitialPlacements {
    // The upload window may be write-combined device memory. Keep the initial writes
    // in host memory until we have read the transforms.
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
            .push((range, desc.first, desc.model, src));
    }

    pub(super) fn remove(&self, group: TransformGroupId) {
        if let Some(batch) = self.0.lock().unwrap().get_mut(&group) {
            // The id is reusable immediately, but slices from write still borrow the frame.
            batch.live_start = batch.writes.len();
            batch.copies.clear();
        }
    }

    pub(crate) fn finish(
        &mut self,
        scene: &Scene,
        mounts: &Mounts,
        device: &Device,
        window: &mut UploadWindow,
        seq: &AtomicU64,
    ) {
        let batches = std::mem::take(self.0.get_mut().unwrap());
        if batches.is_empty() {
            return;
        }
        let cpu = &mut *scene.cpu.lock().unwrap();
        let mut sets = BTreeMap::new();
        for (&id, batch) in &batches {
            for (_, src, rows) in &batch.writes {
                window.write(*src, rows);
            }
            let live = &batch.writes[batch.live_start..];
            if live.is_empty() || device.caps().cluster.max_partitions == 0 {
                continue;
            }
            let group = cpu.groups.get_mut(id).expect("live placement group");
            let mut extent = Aabb::EMPTY;
            for (_, _, rows) in live {
                for row in rows {
                    extent.extend(row.rows.map(|r| r[3]));
                }
            }
            if extent == Aabb::EMPTY {
                continue;
            }
            group.extent = Some((extent.min.into(), extent.max.into()));
            if batch.copies.is_empty() {
                continue;
            }
            // Each transform as the last write of it left it.
            let mut written = vec![None; group.count as usize];
            for (first, _, rows) in live {
                for (to, row) in written[*first as usize..].iter_mut().zip(rows) {
                    *to = Some(row);
                }
            }
            let anchor = group.anchor;
            let placed: &mut Vec<_> = sets.entry(anchor.cell.to_array()).or_default();
            for &(range, first, model, _) in &batch.copies {
                let mesh = cpu.ptlas.partition_sah.then(|| mounts.source_mesh(model));
                let mut zoned = Aabb::EMPTY;
                let slots = range.first..range.first + range.count;
                for (slot, p) in slots.zip(written.iter().skip(first as usize)) {
                    let Some(p) = *p else {
                        continue;
                    };
                    if cpu.ptlas.placed(slot) {
                        placed.push((slot, bounds(p, anchor.offset, mesh)));
                    } else {
                        zoned.extend(p.rows.map(|r| r[3]));
                    }
                }
                if zoned != Aabb::EMPTY {
                    let bounds = [zoned.min, zoned.max].map(|at| Vec3::from(at) + anchor.offset);
                    (cpu.ptlas).bound_zone(range.first, range.count, anchor.cell, bounds.into());
                }
            }
        }
        for (cell, mut points) in sets {
            cpu.ptlas.group_spatially(cell.into(), device, &mut points);
        }
        for batch in batches.values() {
            for &(range, _, _, src) in &batch.copies {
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

// The box of a copy placed by `rows` about `offset`, or its translation alone without `mesh`. For
// sorting only, use the source mesh's rest shape even on edits and posed copies.
fn bounds(rows: &AffineRows, offset: Vec3, mesh: Option<&orr_pack::mesh::MeshHeader>) -> Aabb {
    let mut b = Aabb::EMPTY;
    for (i, row) in rows.rows.iter().enumerate() {
        let t = row[3] + offset[i];
        b.min[i] = t;
        b.max[i] = t;
        let Some(mesh) = mesh else {
            continue;
        };
        for (a, &scale) in row[..3].iter().enumerate() {
            let l = scale * mesh.bounds.min[a];
            let h = scale * mesh.bounds.max[a];
            b.min[i] += l.min(h);
            b.max[i] += l.max(h);
        }
    }
    b
}
