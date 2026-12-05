//! The slots of a skinned pool: which are held, where each takes its pose from, and the jobs
//! that keep every palette entry valid.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::shaders::pose::JobGpu;

/// `pose.slang` `JOB_*`.
pub(crate) const JOB_SHOWN: u32 = 1;
pub(crate) const JOB_STILL: u32 = 2;

/// A slot of a [`SkinnedPool`](crate::SkinnedPool). It names the slot until the slot is
/// freed, and never a later holder of the same slot or a slot of another pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotId {
    pool: u32,
    index: u32,
    generation: u32,
}

impl SlotId {
    /// The slot's place in its pool, below the pool's capacity, for data kept per slot
    /// beside the pool, such as a [`PoseArrays`](crate::PoseArrays) with one pose per slot.
    pub fn index(self) -> usize {
        self.index as usize
    }
}

/// What a pool holds and what its last [`SkinnedPool::record`](crate::SkinnedPool::record)
/// did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolCounts {
    /// Slots the pool was made with.
    pub capacity: u32,
    /// Slots held now.
    pub live: u32,
    /// Slots the kernel sampled clips for.
    pub sampled: u32,
    /// Slots whose pose came from the CPU.
    pub uploaded: u32,
    /// Slots that kept the pose they had.
    pub held: u32,
    /// Slots whose palette entries were unset: freed ones, and held ones not yet posed.
    pub cleared: u32,
}

/// Where a slot's pose comes from at the next record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// The pose it has.
    Hold,
    /// The blend its holder gave, sampled by the kernel.
    Sampled,
    /// The model-space transforms its holder gave.
    Uploaded,
}

pub(crate) struct Slot {
    generation: u32,
    live: bool,
    /// Its model-space transforms hold a pose of its holder's.
    posed: bool,
    /// Records its palette entries still need unsetting in while it shows nothing: one for
    /// each of the palette group's two buffers.
    unset: u8,
    /// Its next shown pose is written as last frame's too.
    pub(crate) still: bool,
    /// Its holder has given it a transform.
    pub(crate) placed: bool,
    /// Its holder's next transform is written without motion.
    pub(crate) placed_still: bool,
    /// Its transform changed since the last write.
    pub(crate) moved: bool,
    pub(crate) source: Source,
}

impl Slot {
    /// Whether the next record writes a pose for it.
    fn shown(&self) -> bool {
        self.live && (self.posed || self.source != Source::Hold)
    }

    /// Its job at the next record as slot `slot`, if its palette entries need writing, with
    /// the run of samples `first` and `count` name.
    fn job(&self, slot: u32, first: u32, count: u32) -> Option<JobGpu> {
        let flags = if self.shown() {
            JOB_SHOWN | if self.still { JOB_STILL } else { 0 }
        } else if self.unset > 0 {
            0
        } else {
            return None;
        };
        Some(JobGpu {
            slot,
            flags,
            first,
            count,
        })
    }
}

pub(crate) struct Slots {
    /// Which pool's slots these are, among the pools of the process.
    pool: u32,
    slots: Vec<Slot>,
    /// Free slot indices; the last is taken first.
    free: Vec<u32>,
}

/// Pools made so far.
static POOLS: AtomicU32 = AtomicU32::new(0);

impl Slots {
    /// `capacity` free slots, whose palette entries no record has written yet.
    pub(crate) fn new(capacity: u32) -> Self {
        Self {
            pool: POOLS.fetch_add(1, Ordering::Relaxed),
            slots: (0..capacity)
                .map(|_| Slot {
                    generation: 0,
                    live: false,
                    posed: false,
                    unset: 2,
                    still: false,
                    placed: false,
                    placed_still: false,
                    moved: false,
                    source: Source::Hold,
                })
                .collect(),
            free: (0..capacity).rev().collect(),
        }
    }

    pub(crate) fn capacity(&self) -> u32 {
        self.slots.len() as u32
    }

    pub(crate) fn live(&self) -> u32 {
        self.capacity() - self.free.len() as u32
    }

    pub(crate) fn alloc(&mut self) -> Option<SlotId> {
        let index = self.free.pop()?;
        let s = &mut self.slots[index as usize];
        s.live = true;
        s.posed = false;
        s.still = true;
        s.placed = false;
        s.placed_still = true;
        s.source = Source::Hold;
        Some(SlotId {
            pool: self.pool,
            index,
            generation: s.generation,
        })
    }

    /// Frees the slot. Its transform counts as changed, for the pool to clear.
    pub(crate) fn free(&mut self, id: SlotId) {
        let s = self.get_mut(id);
        s.live = false;
        s.generation = s.generation.wrapping_add(1);
        s.posed = false;
        s.unset = 2;
        s.placed = false;
        s.moved = true;
        s.source = Source::Hold;
        self.free.push(id.index);
    }

    pub(crate) fn contains(&self, id: SlotId) -> bool {
        let slot = self.slots.get(id.index());
        id.pool == self.pool && slot.is_some_and(|s| s.live && s.generation == id.generation)
    }

    /// A held slot. Panics for an id that names none.
    pub(crate) fn get_mut(&mut self, id: SlotId) -> &mut Slot {
        assert!(self.contains(id), "{id:?} is not a held slot of the pool");
        &mut self.slots[id.index()]
    }

    pub(crate) fn iter(&self) -> std::slice::Iter<'_, Slot> {
        self.slots.iter()
    }

    pub(crate) fn iter_mut(&mut self) -> std::slice::IterMut<'_, Slot> {
        self.slots.iter_mut()
    }

    /// Replaces `out` with the jobs of the next record, those that sample first, and returns
    /// how many sample. `run` gives the first sample and the sample count of a slot that
    /// samples. Every slot that shows a pose has a job, so its palette entries are rewritten
    /// each frame, and so has every slot whose entries are still to be unset.
    pub(crate) fn jobs(
        &self,
        out: &mut Vec<JobGpu>,
        mut run: impl FnMut(u32) -> (u32, u32),
    ) -> u32 {
        let slots = || self.slots.iter().zip(0..);
        out.clear();
        for (s, slot) in slots().filter(|(s, _)| s.source == Source::Sampled) {
            let (first, count) = run(slot);
            out.extend(s.job(slot, first, count));
        }
        let sampled = out.len() as u32;
        for (s, slot) in slots().filter(|(s, _)| s.source != Source::Sampled) {
            out.extend(s.job(slot, 0, 0));
        }
        sampled
    }

    /// A record failed, so which of the palette group's buffers each unsetting reached is
    /// unknown: every slot that shows nothing has its entries unset in two records again.
    pub(crate) fn unsettle(&mut self) {
        for s in &mut self.slots {
            s.unset = 2;
        }
    }

    /// Takes the frame as [`Self::jobs`] listed it: every slot holds its pose from here on.
    /// Of the counts it tallies what the frame did with the slots.
    pub(crate) fn commit(&mut self) -> PoolCounts {
        let mut counts = PoolCounts::default();
        for s in &mut self.slots {
            if s.shown() {
                match s.source {
                    Source::Sampled => counts.sampled += 1,
                    Source::Uploaded => counts.uploaded += 1,
                    Source::Hold => counts.held += 1,
                }
                s.posed = true;
                s.still = false;
            } else if s.unset > 0 {
                counts.cleared += 1;
                s.unset -= 1;
            }
            s.source = Source::Hold;
        }
        counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The jobs of one record, as (slot, flags) pairs, with the record committed.
    fn record(slots: &mut Slots) -> Vec<(u32, u32)> {
        let mut jobs = Vec::new();
        slots.jobs(&mut jobs, |_| (0, 1));
        slots.commit();
        jobs.iter().map(|j| (j.slot, j.flags)).collect()
    }

    fn pose(slots: &mut Slots, id: SlotId) {
        slots.get_mut(id).source = Source::Sampled;
    }

    /// A GPU-written palette group flips between two buffers each frame, so entries that
    /// show nothing are unset in two records: after the pool is made, after a free, and
    /// again after a record that failed.
    #[test]
    fn hidden_entries_are_unset_in_both_buffers() {
        let mut slots = Slots::new(2);
        assert_eq!(record(&mut slots), [(0, 0), (1, 0)]);
        assert_eq!(record(&mut slots), [(0, 0), (1, 0)]);
        assert_eq!(record(&mut slots), []);

        let id = slots.alloc().unwrap();
        assert_eq!(record(&mut slots), [], "nothing shows before a pose");
        pose(&mut slots, id);
        assert_eq!(record(&mut slots), [(0, JOB_SHOWN | JOB_STILL)]);
        assert_eq!(record(&mut slots), [(0, JOB_SHOWN)], "the pose holds");

        let mut other = Slots::new(2);
        other.alloc().unwrap();
        assert!(!other.contains(id), "an id names a slot of its own pool");

        slots.free(id);
        assert!(!slots.contains(id));
        assert_eq!(record(&mut slots), [(0, 0)]);
        assert_eq!(record(&mut slots), [(0, 0)]);
        assert_eq!(record(&mut slots), []);

        slots.unsettle();
        assert_eq!(record(&mut slots), [(0, 0), (1, 0)]);
        assert_eq!(record(&mut slots), [(0, 0), (1, 0)]);
        assert_eq!(record(&mut slots), []);
    }

    /// A slot freed and taken again within one frame shows its new holder without motion,
    /// and jobs that sample come before those that do not.
    #[test]
    fn a_reused_slot_starts_still() {
        let mut slots = Slots::new(2);
        let a = slots.alloc().unwrap();
        let b = slots.alloc().unwrap();
        pose(&mut slots, a);
        slots.get_mut(b).source = Source::Uploaded;
        let (shown, still) = (JOB_SHOWN, JOB_SHOWN | JOB_STILL);
        assert_eq!(record(&mut slots), [(0, still), (1, still)]);

        slots.free(a);
        let c = slots.alloc().unwrap();
        assert_eq!(c.index(), a.index());
        assert_ne!(c, a);
        pose(&mut slots, c);
        assert_eq!(record(&mut slots), [(0, still), (1, shown)]);

        pose(&mut slots, b);
        assert_eq!(record(&mut slots), [(1, shown), (0, shown)]);
    }
}
