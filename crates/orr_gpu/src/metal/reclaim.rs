//! What frees memory that the GPU is done with, and tells who waits for a point that it has
//! completed: a queue of Grand Central Dispatch, which looks at what waits while anything does.

use std::cell::Cell;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchQueueAttr, DispatchRetained, DispatchTime};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLSharedEvent, MTLSharedEventListener};

use super::device::{Device, Shared};
use super::queue::Queue;
use super::{MAX_TIMELINES, lock};
use crate::TimelinePoint;
use crate::reclaim::FREE_EVERY;

type Queues = [Option<Queue>; MAX_TIMELINES];

thread_local! {
    /// This thread is running [`look`].
    static LOOKS: Cell<bool> = const { Cell::new(false) };
}

pub(super) struct Reclaimer {
    queue: DispatchRetained<DispatchQueue>,
    listener: Retained<MTLSharedEventListener>,
    /// A look at what waits is due to run.
    scheduled: AtomicBool,
    /// The last handle to the device has gone.
    ended: AtomicBool,
    /// Set once the device is whole.
    device: OnceLock<(Weak<Shared>, Weak<Queues>)>,
}

impl Reclaimer {
    pub(super) fn new() -> Self {
        Self {
            queue: DispatchQueue::new("orr reclaim", DispatchQueueAttr::SERIAL),
            listener: MTLSharedEventListener::new(),
            scheduled: AtomicBool::new(false),
            ended: AtomicBool::new(false),
            device: OnceLock::new(),
        }
    }
}

/// Frees memory while the [`Device`] is held.
pub(super) struct Reclaiming(Arc<Shared>);

impl Reclaiming {
    pub(super) fn start(shared: &Arc<Shared>, queues: &Arc<Queues>) -> Self {
        let device = (Arc::downgrade(shared), Arc::downgrade(queues));
        let _ = shared.reclaimer.device.set(device);
        shared.reclaim_later();
        Self(Arc::clone(shared))
    }
}

impl Drop for Reclaiming {
    /// Waits for a look that runs, unless this is in it, freeing what held the last handle to the
    /// device.
    fn drop(&mut self) {
        let r = &self.0.reclaimer;
        r.ended.store(true, Ordering::Release);
        if !LOOKS.get() {
            r.queue.exec_sync(|| {});
        }
    }
}

/// Frees what is due, and has the queue look again while anything waits.
fn look(shared: &Shared, queues: &Queues) {
    let _zone = crate::zone!("free memory");
    let blocks = shared.clusters.get().and_then(Weak::upgrade);
    if let Some(c) = &blocks {
        c.blocks.age();
    }
    for queue in queues.iter().flatten() {
        queue.free_unused_list();
    }
    shared.resolve_passes();
    shared.collect();
    // Before the look at what is left, so that whoever adds something after it schedules the next.
    shared.reclaimer.scheduled.store(false, Ordering::Release);
    let left = !shared.garbage.is_empty()
        || !lock(&shared.unresolved).is_empty()
        || blocks.is_some_and(|c| !c.blocks.is_empty())
        || queues.iter().flatten().any(Queue::keeps_lists);
    if left {
        shared.reclaim_later();
    }
}

impl Shared {
    /// Has the queue look at what waits to be freed, in [`FREE_EVERY`].
    pub(crate) fn reclaim_later(&self) {
        let r = &self.reclaimer;
        let Some((shared, queues)) = r.device.get() else {
            return;
        };
        if r.ended.load(Ordering::Acquire) || r.scheduled.swap(true, Ordering::AcqRel) {
            return;
        }
        let (shared, queues) = (Weak::clone(shared), Weak::clone(queues));
        let when = DispatchTime::try_from(FREE_EVERY).expect("a time from now");
        let work = move || {
            let Some(s) = shared.upgrade() else { return };
            if s.reclaimer.ended.load(Ordering::Acquire) {
                return;
            }
            LOOKS.set(true);
            if let Some(q) = queues.upgrade() {
                autoreleasepool(|_| look(&s, &q));
            }
            LOOKS.set(false);
        };
        r.queue.after(when, work).expect("a serial queue");
    }
}

impl Device {
    /// Runs `then` once `point`, on any queue's or host timeline, has completed. It runs on a thread
    /// of Metal's, so it should only wake another.
    pub fn when_complete(&self, point: TimelinePoint, then: impl FnOnce() + Send + 'static) {
        let then = Mutex::new(Some(then));
        let shared = Arc::downgrade(&self.shared);
        let block = RcBlock::new(
            move |_: NonNull<ProtocolObject<dyn MTLSharedEvent>>, _: u64| {
                let then = lock(&then).take();
                match (then, shared.upgrade()) {
                    (Some(then), Some(s)) => s.after_file_loads(point, Box::new(then)),
                    (Some(then), None) => then(),
                    (None, _) => {}
                }
            },
        );
        let event = self.shared.event(point.timeline);
        // SAFETY: Metal copies the block, which captures only `Send` values.
        unsafe {
            event.notifyListener_atValue_block(
                &self.shared.reclaimer.listener,
                point.value,
                RcBlock::as_ptr(&block),
            );
        }
    }
}
