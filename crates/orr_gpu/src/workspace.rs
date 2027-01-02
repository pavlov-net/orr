//! Memory that GPU work needs only while it runs: a [`Workspace`] hands out pieces of blocks that
//! its device keeps between one and the next.

use std::alloc::Layout;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use bytemuck::Pod;

use crate::backend::{Allocation, Shared};
use crate::reclaim::Progress;
use crate::{Error, GpuAddress, GpuPtr, MemoryKind, QueueKind, TimelinePoint};

/// Every piece starts at a multiple of this many bytes, as an allocation does.
const ALIGN: u64 = 256;
/// Bytes of a block at least: many of them are open at once.
const LEAST_BYTES: u64 = 256 << 10;
/// How long what GPU work used stays unused at most: longer than a frame, whose work the next one
/// repeats.
pub(crate) const KEPT_FOR: Duration = Duration::from_millis(250);
/// How long it stays unused where a budget counts it as free already: long enough for the next of
/// several pieces of work in a row to take it.
const KEPT_SHORTLY: Duration = Duration::from_millis(16);
/// A block no workspace has.
struct Unused {
    memory: Allocation<u8>,
    /// Where the GPU is done with it.
    after: Progress,
    /// The CPU steps of this queue can have it before, since each starts once the GPU is done with
    /// the ones before it.
    steps: Option<QueueKind>,
    /// From here on it goes.
    until: Instant,
}

/// The blocks a device keeps for its workspaces.
#[derive(Default)]
pub(crate) struct Blocks(Mutex<Vec<Unused>>);

impl Blocks {
    fn unused(&self) -> MutexGuard<'_, Vec<Unused>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Frees the unused blocks that `goes` picks. Under the lock, so that whoever looks for memory to
    /// free finds them either here or among what waits for the GPU.
    fn free(&self, goes: impl Fn(&Unused) -> bool) {
        let mut unused = self.unused();
        for u in unused.extract_if(.., |u| goes(u)) {
            u.memory.free_at(u.after);
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.unused().is_empty()
    }

    /// Frees the blocks that no work has taken in time.
    pub(crate) fn age(&self) {
        let now = Instant::now();
        self.free(|u| now >= u.until);
    }

    /// Frees the blocks that the GPU is done with, at the next collection.
    pub(crate) fn reclaim(&self, shared: &Shared) {
        let now = shared.completed_progress();
        self.free(|u| now.reaches(&u.after));
    }

    /// A block of `kind` with room for `bytes`, for a CPU step of queue `steps` or for any work.
    fn take(
        &self,
        shared: &Arc<Shared>,
        kind: MemoryKind,
        bytes: u64,
        steps: Option<QueueKind>,
    ) -> Result<Allocation<u8>, Error> {
        {
            let mut unused = self.unused();
            let smallest = |ready: &dyn Fn(&Unused) -> bool| {
                (unused.iter().enumerate())
                    .filter(|(_, u)| {
                        let sizes = bytes..=(2 * bytes).max(LEAST_BYTES);
                        u.memory.kind() == kind && sizes.contains(&u.memory.size()) && ready(u)
                    })
                    .min_by_key(|(_, u)| u.memory.size())
                    .map(|(i, _)| i)
            };
            let best = (steps.and_then(|_| smallest(&|u| u.steps == steps))).or_else(|| {
                let now = shared.completed_progress();
                smallest(&|u| now.reaches(&u.after))
            });
            if let Some(i) = best {
                return Ok(unused.swap_remove(i).memory);
            }
        }
        let new = |bytes| shared.allocate_work(kind, bytes);
        new(block_bytes(bytes)).or_else(|_| new(bytes))
    }
}

/// The bytes of a new block for `bytes`: with up to an eighth more, so that similar work finds it
/// large enough.
fn block_bytes(bytes: u64) -> u64 {
    let step = (bytes.next_power_of_two() / 8).max(LEAST_BYTES);
    bytes.next_multiple_of(step)
}

/// Memory for GPU work that needs it only while it runs, from
/// [`Device::workspace`](crate::Device::workspace), such as the scratch and the input of builds. It
/// takes blocks that the device keeps, so that few pieces of work make the device allocate.
///
/// Dropping it gives the memory back once the GPU is done with the work submitted before the drop and
/// with the command lists open at it; [`Workspace::free_after`] names the point instead.
pub struct Workspace {
    shared: Arc<Shared>,
    kept: Arc<Blocks>,
    /// The queue of the CPU step it is for, if any.
    steps: Option<QueueKind>,
    /// Each block and what is used of it.
    blocks: Vec<(Allocation<u8>, u64)>,
}

impl Workspace {
    /// For work of any kind, or where `steps` names a queue for what one of its CPU steps records,
    /// which can have the memory of the steps before it.
    pub(crate) fn new(shared: &Arc<Shared>, kept: &Arc<Blocks>, steps: Option<QueueKind>) -> Self {
        Self {
            shared: Arc::clone(shared),
            kept: Arc::clone(kept),
            steps,
            blocks: Vec::new(),
        }
    }

    /// `count` values of `T` in `kind` memory, of any content, at a multiple of 256 bytes.
    pub fn allocate<T>(&mut self, kind: MemoryKind, count: u64) -> Result<GpuPtr<T>, Error> {
        let bytes = count * size_of::<T>() as u64;
        Ok(self.place(kind, bytes, ALIGN)?.cast())
    }

    /// `layout.size()` bytes of `kind` memory, of any content, at a multiple of `layout.align()` and
    /// of 256 bytes.
    pub fn allocate_layout(
        &mut self,
        kind: MemoryKind,
        layout: Layout,
    ) -> Result<GpuPtr<u8>, Error> {
        self.place(kind, layout.size() as u64, layout.align() as u64)
    }

    fn place(&mut self, kind: MemoryKind, bytes: u64, align: u64) -> Result<GpuPtr<u8>, Error> {
        let (bytes, align) = (bytes.max(1), align.max(ALIGN));
        // Where in the block a piece starts after the first `used` bytes.
        let start = |m: &Allocation<u8>, used: u64| {
            let address = m.gpu().address().0;
            (address + used).next_multiple_of(align) - address
        };
        let open = (self.blocks.iter())
            .position(|(m, used)| m.kind() == kind && start(m, *used) + bytes <= m.size());
        let block = match open {
            Some(b) => b,
            // A block starts at a multiple of `ALIGN`.
            None => self.add(kind, bytes + (align - ALIGN))?,
        };
        let (memory, used) = &mut self.blocks[block];
        let at = start(memory, *used);
        *used = at + bytes;
        Ok(memory.gpu().offset(at))
    }

    /// A block with at least `bytes` bytes of `kind` memory that later pieces take nothing of, for
    /// threads that write it on their own.
    pub fn block(&mut self, kind: MemoryKind, bytes: u64) -> Result<&Allocation<u8>, Error> {
        let block = self.add(kind, bytes)?;
        let (memory, used) = &mut self.blocks[block];
        *used = memory.size();
        Ok(memory)
    }

    /// Takes a block for `bytes`, and returns its index.
    fn add(&mut self, kind: MemoryKind, bytes: u64) -> Result<usize, Error> {
        let memory = (self.kept).take(&self.shared, kind, bytes, self.steps)?;
        self.blocks.push((memory, 0));
        Ok(self.blocks.len() - 1)
    }

    /// A copy of `values` in [`MemoryKind::Upload`] memory.
    pub fn upload<T: Pod>(&mut self, values: &[T]) -> Result<GpuPtr<T>, Error> {
        let to = self.allocate(MemoryKind::Upload, values.len() as u64)?;
        self.write(to, values);
        Ok(to)
    }

    /// Writes `values` at `to`, in host-visible memory of this workspace. Panics where they are not in
    /// one of its pieces.
    pub fn write<T: Pod>(&mut self, to: GpuPtr<T>, values: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        let (block, at) = self.find(to.address(), bytes.len());
        let mapped = self.blocks[block].0.as_mut_slice();
        mapped.expect("host-visible memory")[at..][..bytes.len()].copy_from_slice(bytes);
    }

    /// The `count` values at `from`, in host-visible memory of this workspace, once the submit that
    /// wrote them has completed. Panics where they are not in one of its pieces.
    pub fn read<T: Pod>(&self, from: GpuPtr<T>, count: usize) -> &[T] {
        let bytes = count * size_of::<T>();
        let (block, at) = self.find(from.address(), bytes);
        let mapped = self.blocks[block].0.as_slice();
        bytemuck::cast_slice(&mapped.expect("host-visible memory")[at..][..bytes])
    }

    /// Gives the memory back once `after` has completed.
    pub fn free_after(mut self, after: TimelinePoint) {
        self.give_back(Progress::at(after), KEPT_FOR);
    }

    /// As [`Self::free_after`], but what no work takes soon goes back to the system: for memory that a
    /// budget counts as free from here on.
    pub fn free_soon(mut self, after: TimelinePoint) {
        self.give_back(Progress::at(after), KEPT_SHORTLY);
    }

    /// Gives the memory back, which no work uses any more.
    pub(crate) fn free_now(mut self) {
        self.give_back(Progress::default(), KEPT_FOR);
    }

    fn give_back(&mut self, after: Progress, stays: Duration) {
        let now = Instant::now();
        let steps = self.steps;
        let blocks = self.blocks.drain(..).map(|(memory, _)| {
            // A smaller block, made where memory was short, would go to the smallest work for as long
            // as that comes back, beside the block that all other work needs.
            let usual = memory.size() == block_bytes(memory.size());
            Unused {
                memory,
                after,
                steps,
                until: if usual { now + stays } else { now },
            }
        });
        self.kept.unused().extend(blocks);
        self.shared.reclaim_later();
    }

    /// The block with `bytes` bytes at `address`, and where in it they start.
    fn find(&self, address: GpuAddress, bytes: usize) -> (usize, usize) {
        let within = |a: &Allocation<u8>| {
            let at = address.0.checked_sub(a.gpu().address().0)?;
            (at + bytes as u64 <= a.size()).then_some(at as usize)
        };
        (self.blocks.iter().enumerate())
            .find_map(|(i, (a, _))| Some((i, within(a)?)))
            .expect("a piece of this workspace")
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        if !self.blocks.is_empty() {
            self.give_back(self.shared.submitted_progress(), KEPT_FOR);
        }
    }
}
