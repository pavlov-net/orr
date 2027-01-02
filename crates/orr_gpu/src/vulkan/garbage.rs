//! Deferred destruction: objects freed while the GPU may still use them wait for timeline
//! points, then the reclaimer's thread destroys them.

use std::sync::Weak;
use std::sync::atomic::Ordering;

use lye::vk;

use super::device::Shared;
use crate::memory::Charge;
use crate::reclaim::{Progress, Waiting};
use crate::{MemoryKind, QueueKind};

/// Timelines a device can have: one per queue kind.
pub(super) const MAX_TIMELINES: usize = QueueKind::ALL.len();

/// Per timeline, the value that must complete before an item is destroyed (0: none).
pub(super) type After = [u64; MAX_TIMELINES];

/// What waits for the GPU, each with its device memory of its own.
pub(super) type Garbage = Waiting<(Option<Own>, Item)>;

pub(super) enum Item {
    Buffer(RawBuffer),
    Image {
        image: vk::Image,
        memory: Option<(orr_memory::Allocation, Charge)>,
        views: [vk::ImageView; 2],
    },
    Pipeline(vk::Pipeline),
    Accel(vk::AccelerationStructureKHR),
    /// A sparse buffer; the memory bound to it belongs to others.
    SparseBuffer {
        buffer: vk::Buffer,
        address: u64,
        size: u64,
    },
    /// An execution set, its command layouts and its pipelines, destroyed in that order.
    ExecutionSet {
        set: vk::IndirectExecutionSetEXT,
        layouts: Vec<vk::IndirectCommandsLayoutEXT>,
        pipelines: Vec<vk::Pipeline>,
    },
    ImageSlot(u32),
    /// A library's objects, released by its closure.
    Release(Box<dyn FnOnce() + Send>),
    /// An import of host memory.
    Imported(super::host_memory::Imported),
}

/// A buffer bound to memory from orr_gpu's pools, as `gpu_malloc` creates it.
pub(super) struct RawBuffer {
    pub(super) buffer: vk::Buffer,
    pub(super) allocation: orr_memory::Allocation,
    pub(super) kind: MemoryKind,
    pub(super) size: u64,
    pub(super) address: u64,
    pub(super) charge: Charge,
}

impl RawBuffer {
    /// The memory and memory offset of byte `offset` of the buffer.
    pub(super) fn memory_at(&self, offset: u64) -> (vk::DeviceMemory, u64) {
        (self.allocation.memory, self.allocation.offset + offset)
    }
}

/// Due allocations with device memory of their own that one paced collection frees, when as many
/// are due: a `vkFreeMemory` costs the driver real time, in which other threads' calls wait, and an
/// eviction can empty hundreds of pool blocks at once.
const OWN_FREES: usize = 2;
/// One paced collection frees one in this many of the due allocations with device memory of their
/// own when that is more than [`OWN_FREES`], so what waits shrinks by that share each
/// collection however much was freed at once, and stays within this many collections' worth of
/// what is freed steadily.
const OWN_SHARE: usize = 32;

/// The device memory of its own an item gives back to the system: its heap and bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Own {
    pub(super) heap: usize,
    pub(super) bytes: u64,
}

impl Item {
    /// The memory type and bytes of the `VkDeviceMemory` of its own it frees.
    fn own_memory(&self) -> Option<(u32, u64)> {
        let a = match self {
            Item::Buffer(b) => &b.allocation,
            Item::Image { memory, .. } => &memory.as_ref()?.0,
            _ => return None,
        };
        a.dedicated.then_some((a.memory_type, a.size))
    }
}

/// Removes and returns the items that the GPU has come to, `done`, oldest first. `paced`, it takes of
/// those with device memory of their own the oldest [`OWN_FREES`], or one in [`OWN_SHARE`] of them
/// when that is more; the rest wait for the next collections.
fn take_due<T>(
    items: &mut Vec<(Progress, (Option<Own>, T))>,
    done: &Progress,
    paced: bool,
) -> Vec<(Option<Own>, T)> {
    let due_own = items
        .iter()
        .filter(|(after, (own, _))| own.is_some() && done.reaches(after))
        .count();
    let mut quota = if paced {
        due_own.div_ceil(OWN_SHARE).max(OWN_FREES)
    } else {
        due_own
    };
    items
        .extract_if(.., |(after, (own, _))| {
            if !done.reaches(after) {
                return false;
            }
            if own.is_none() {
                return true;
            }
            let taken = quota > 0;
            quota = quota.saturating_sub(1);
            taken
        })
        .map(|(_, item)| item)
        .collect()
}

impl Shared {
    /// Destroys `item` once everything submitted so far has completed and every command list
    /// open now has resolved: the lists may have recorded uses of it.
    pub(super) fn defer_after_submitted(&self, item: Item) {
        self.defer_at(self.submitted_progress(), item);
    }

    /// Destroys `item` once the GPU has come to `after`.
    pub(super) fn defer_at(&self, after: Progress, item: Item) {
        let types = &self.memory.properties.memory_types;
        let own = item.own_memory().map(|(ty, bytes)| Own {
            heap: types[ty as usize].heap_index as usize,
            bytes,
        });
        if let Some(own) = own {
            self.freeing[own.heap].fetch_add(own.bytes, Ordering::Relaxed);
        }
        self.garbage.push(after, (own, item));
        self.reclaim_later();
    }

    /// Everything submitted so far, and the lists open now.
    pub(crate) fn submitted_progress(&self) -> Progress {
        let lists = self.lists.lock().unwrap().next();
        Progress {
            queues: self.submitted(),
            lists,
        }
    }

    /// What the GPU has completed so far.
    pub(crate) fn completed_progress(&self) -> Progress {
        let queues = self.completed();
        Progress {
            queues,
            lists: self.lists.lock().unwrap().first_unresolved(&queues),
        }
    }

    /// Destroys what is due, but only a few of the allocations with device memory of their own.
    pub(crate) fn collect(&self) {
        self.destroy_due(true);
    }

    /// Destroys all that is due, and what that frees in turn.
    pub(crate) fn collect_all(&self) {
        while self.destroy_due(false) {}
    }

    /// Returns whether anything was due.
    fn destroy_due(&self, paced: bool) -> bool {
        let _collecting = self.collecting.lock().unwrap();
        let done = self.completed_progress();
        let due = (self.garbage).look(|items| take_due(items, &done, paced));
        let any = !due.is_empty();
        for (own, item) in due {
            self.destroy(item);
            if let Some(own) = own {
                self.freeing[own.heap].fetch_sub(own.bytes, Ordering::Release);
            }
        }
        if any {
            self.collected.fetch_add(1, Ordering::Release);
        }
        any
    }

    /// Drops what stands in for cluster acceleration structures in `[start, end)`, memory being
    /// freed.
    fn forget_clusters(&self, start: u64, end: u64) {
        if let Some(clusters) = self.clusters.get().and_then(Weak::upgrade) {
            clusters.forget(start, end);
        }
    }

    pub(super) fn destroy(&self, item: Item) {
        let d = &self.device;
        // SAFETY: every item is owned by the garbage list alone and no submitted work
        // references it any more.
        unsafe {
            match item {
                Item::Buffer(b) => {
                    self.forget_clusters(b.address, b.address + b.size);
                    self.unregister_buffer(&b);
                    self.pools.allocator.destroy_buffer(b.buffer, b.allocation);
                }
                Item::Image {
                    image,
                    memory,
                    views,
                } => {
                    for v in views {
                        d.destroy_image_view(v, None);
                    }
                    match memory {
                        Some((m, charge)) => {
                            self.ledger.release(charge);
                            self.pools.allocator.destroy_image(image, m);
                        }
                        None => d.destroy_image(image, None),
                    }
                }
                Item::Pipeline(p) if self.held.is_none() => d.destroy_pipeline(p, None),
                Item::Pipeline(_) => {}
                Item::Accel(a) => self.accel_fn.destroy_acceleration_structure(a, None),
                Item::SparseBuffer {
                    buffer,
                    address,
                    size,
                } => {
                    self.forget_clusters(address, address + size);
                    self.unregister_range(address);
                    d.destroy_buffer(buffer, None);
                }
                Item::ExecutionSet {
                    set,
                    layouts,
                    pipelines,
                } => {
                    let f = self
                        .generated_fn
                        .as_ref()
                        .expect("execution sets need Caps::generated_commands");
                    if set != vk::IndirectExecutionSetEXT::null() {
                        f.destroy_indirect_execution_set(set, None);
                    }
                    for l in layouts {
                        f.destroy_indirect_commands_layout(l, None);
                    }
                    for p in pipelines {
                        self.destroy(Item::Pipeline(p));
                    }
                }
                Item::ImageSlot(slot) => self.heaps().release_image_slot(slot),
                Item::Release(release) => release(),
                Item::Imported(i) => self.destroy_imported(i),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(value: u64) -> Progress {
        Progress {
            queues: [value; MAX_TIMELINES],
            lists: 0,
        }
    }

    fn own(bytes: u64) -> Option<Own> {
        Some(Own { heap: 1, bytes })
    }

    /// A burst of frees of own memory and a steady run of them after it leave oldest first,
    /// past entries that are not due and beside every due entry without memory of its own, and
    /// what waits falls to a few collections' worth of the steady frees.
    #[test]
    fn own_memory_frees_oldest_first_at_a_rate_that_follows_what_waits() {
        const BURST: u32 = 400;
        const STEADY: u32 = 3;
        let mut w = Vec::new();
        // Not due until the end, ahead of everything else.
        w.push((at(2), (own(1), u32::MAX)));
        for i in 0..BURST {
            w.push((at(0), (own(10), i)));
        }
        let mut next = BURST;
        let mut freed = Vec::new();
        let mut longest = 0;
        for collection in 0..200u32 {
            for _ in 0..STEADY {
                w.push((at(1), (own(10), next)));
                next += 1;
            }
            w.push((at(0), (None, u32::MAX - 1)));
            let due = take_due(&mut w, &at(1), true);
            assert_eq!(
                due.last(),
                Some(&(None, u32::MAX - 1)),
                "an entry without memory"
            );
            for &(_, i) in &due[..due.len() - 1] {
                // Entry `i` was deferred at the collection its number gives.
                let deferred = i.saturating_sub(BURST) / STEADY;
                longest = longest.max(collection - deferred);
                freed.push(i);
            }
        }
        assert!(freed.is_sorted(), "oldest first");
        let waiting = next as usize - freed.len();
        assert!(
            waiting <= OWN_SHARE * STEADY as usize,
            "{waiting} still wait"
        );
        assert!(longest <= 64, "an entry waited {longest} collections");
        let rest = take_due(&mut w, &at(2), false);
        assert_eq!((rest[0].1, rest.len()), (u32::MAX, 1 + waiting));
    }
}
