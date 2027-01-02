//! When memory that the GPU used can go, and what waits until then. Each backend has its own way to
//! look at it: a thread that waits, or a queue of Grand Central Dispatch.

use std::sync::atomic::Ordering;
use std::sync::{Mutex, PoisonError, Weak};
use std::time::Duration;

use crate::backend::Shared;
use crate::{Error, QueueKind, TimelinePoint};

/// How often what waits to be freed is looked at: less often than every frame of the fastest
/// displays, since looking takes the locks that recording and allocating take.
pub(crate) const FREE_EVERY: Duration = Duration::from_millis(8);

/// How far each queue has come, by [`QueueKind`], and the first command list that is unresolved
/// ([`OpenLists`](crate::queue::OpenLists)).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Progress {
    pub(crate) queues: [u64; QueueKind::ALL.len()],
    pub(crate) lists: u64,
}

impl Progress {
    /// Where `point` has completed.
    pub(crate) fn at(point: TimelinePoint) -> Self {
        let mut after = Self::default();
        let queue = after.queues.get_mut(point.timeline as usize);
        *queue.expect("frees wait for a queue's points, not a host timeline's") = point.value;
        after
    }

    pub(crate) fn reaches(&self, other: &Self) -> bool {
        self.lists >= other.lists && self.queues.iter().zip(&other.queues).all(|(a, b)| a >= b)
    }
}

/// Items that wait for the GPU to come to a point, in the order they were deferred.
pub(crate) struct Waiting<T>(Mutex<Items<T>>);

struct Items<T> {
    items: Vec<(Progress, T)>,
    /// A thread has taken items out to look through, and puts back those that still wait.
    out: bool,
}

impl<T> Default for Waiting<T> {
    fn default() -> Self {
        Self(Mutex::new(Items {
            items: Vec::new(),
            out: false,
        }))
    }
}

impl<T> Waiting<T> {
    pub(crate) fn push(&self, after: Progress, item: T) {
        let mut items = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        items.items.push((after, item));
    }

    pub(crate) fn is_empty(&self) -> bool {
        let items = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        items.items.is_empty() && !items.out
    }

    /// Removes the items `take` takes of all there are, oldest first. Whoever drops something
    /// meanwhile doesn't wait for it, as there can be many. One thread at a time.
    pub(crate) fn look<R>(&self, take: impl FnOnce(&mut Vec<(Progress, T)>) -> R) -> R {
        let mut old = {
            let mut items = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            items.out = true;
            std::mem::take(&mut items.items)
        };
        let taken = take(&mut old);
        let mut items = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        old.append(&mut items.items);
        items.items = old;
        items.out = false;
        taken
    }
}

impl Shared {
    /// What `create` makes. Where it finds no memory, this frees what the GPU is done with, a part at
    /// a time, and tries again for as long as something goes, here or on another thread.
    pub(crate) fn with_reclaim<T>(
        &self,
        create: impl Fn() -> Result<T, Error>,
    ) -> Result<T, Error> {
        loop {
            let before = self.collected.load(Ordering::Acquire);
            let made = create();
            if !matches!(made, Err(Error::OutOfMemory { .. })) {
                return made;
            }
            self.free_kept_blocks();
            self.collect();
            if self.collected.load(Ordering::Acquire) == before {
                return made;
            }
        }
    }

    /// Frees at once all memory that the GPU is done with, what workspaces have given back included.
    pub(crate) fn free_unused(&self) {
        self.free_kept_blocks();
        self.collect_all();
    }

    /// Has the blocks that workspaces have given back and that the GPU is done with go at the next
    /// collection.
    fn free_kept_blocks(&self) {
        if let Some(c) = self.clusters.get().and_then(Weak::upgrade) {
            c.blocks.reclaim(self);
        }
    }
}
