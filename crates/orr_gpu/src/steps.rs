//! The thread that runs a queue's submits with CPU steps, so that no submit waits for the GPU.
//!
//! A submit whose lists hold CPU steps (`HostStep`) would block its caller until the GPU has run
//! everything before each step. Instead the queue's step thread takes it: it waits for the GPU,
//! runs the step and submits the rest, then signals the point the submit returned at once.
//! Submits made while one is with the thread follow it there.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread::JoinHandle;

use crate::Error;
use crate::backend::Queue;

/// The failed submits of a queue whose errors are kept.
const FAILURES_KEPT: usize = 256;

/// How far a queue's timeline has had its signals handed to the driver, behind the values the
/// queue has given out while the step thread holds submits, and which of those submits failed.
#[derive(Default)]
pub(crate) struct Issued {
    value: Mutex<u64>,
    changed: Condvar,
    /// By value, oldest first: why its submit did not run whole.
    failures: Mutex<VecDeque<(u64, Error)>>,
}

impl Issued {
    pub(crate) fn issue(&self, value: u64) {
        let mut issued = self.value.lock().unwrap_or_else(PoisonError::into_inner);
        *issued = value.max(*issued);
        self.changed.notify_all();
    }

    pub(crate) fn reached(&self, value: u64) -> bool {
        *self.value.lock().unwrap_or_else(PoisonError::into_inner) >= value
    }

    /// Keeps `e` as why the submit that signals `value` did not run whole, unless it failed
    /// before; ahead of that signal, so that whoever sees the point complete finds it.
    pub(crate) fn fail(&self, value: u64, e: Error) {
        let mut failures = self.failures();
        let Err(at) = failures.binary_search_by_key(&value, |&(v, _)| v) else {
            return;
        };
        log::error!("submit {value} did not run whole: {e}");
        failures.insert(at, (value, e));
        if failures.len() > FAILURES_KEPT {
            failures.pop_front();
        }
    }

    /// Why the submit that signals `value` did not run whole, if it didn't.
    pub(crate) fn failure(&self, value: u64) -> Option<Error> {
        let failures = self.failures();
        let at = failures.binary_search_by_key(&value, |&(v, _)| v).ok()?;
        Some(failures[at].1.clone())
    }

    fn failures(&self) -> MutexGuard<'_, VecDeque<(u64, Error)>> {
        self.failures.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Blocks until `value`'s signal has been handed to the driver. Every point waited on comes
    /// from an earlier submit, so these waits cannot form a cycle.
    pub(crate) fn wait(&self, value: u64) {
        let issued = self.value.lock().unwrap_or_else(PoisonError::into_inner);
        drop(
            self.changed
                .wait_while(issued, |issued| *issued < value)
                .unwrap_or_else(PoisonError::into_inner),
        );
    }
}

/// Work for the step thread, run in order.
pub(crate) type Job = Box<dyn FnOnce(&Queue) + Send>;

/// What a queue has handed to its step thread. While any is queued or running, later work queues
/// behind it, so the queue submits and signals in order.
#[derive(Default)]
pub(crate) struct Backlog {
    /// Jobs sent to the thread and not yet done.
    queued: Arc<AtomicUsize>,
    /// Started on first use.
    thread: Option<StepThread>,
}

struct StepThread {
    send: mpsc::Sender<Job>,
    handle: JoinHandle<()>,
}

/// The address of a queue for its step thread. A queue starts the thread only once it lives
/// in its device's queue array, where it stays until dropped; dropping it joins the thread.
struct QueueRef(*const Queue);

// SAFETY: queues are `Sync`; the pointee outlives the thread (see above).
unsafe impl Send for QueueRef {}

/// Frees whoever waits for a signal of this queue when its step thread ends, panicking or
/// not: no later signal can come from it.
struct ReleaseWaiters<'q>(&'q Queue);

impl Drop for ReleaseWaiters<'_> {
    fn drop(&mut self) {
        self.0.issued().issue(u64::MAX);
    }
}

impl Backlog {
    pub(crate) fn busy(&self) -> bool {
        self.queued.load(Ordering::Acquire) > 0
    }

    /// Hands `job` to the step thread of `queue`, whose backlog this is.
    pub(crate) fn send(&mut self, queue: &Queue, job: Job) {
        let thread = self.thread.get_or_insert_with(|| {
            let (send, receive) = mpsc::channel::<Job>();
            let queued = Arc::clone(&self.queued);
            let address = QueueRef(queue);
            let handle = std::thread::Builder::new()
                .name(format!("orr {:?} queue steps", queue.kind))
                .spawn(move || {
                    let address = address;
                    // SAFETY: the queue outlives the thread (`QueueRef`).
                    let q = unsafe { address.0.as_ref_unchecked() };
                    crate::name_thread!(&format!("orr {:?} queue steps", q.kind));
                    let _release = ReleaseWaiters(q);
                    for job in receive {
                        job(q);
                        queued.fetch_sub(1, Ordering::Release);
                    }
                })
                .expect("spawning a queue's step thread");
            StepThread { send, handle }
        });
        self.queued.fetch_add(1, Ordering::Relaxed);
        thread
            .send
            .send(job)
            .expect("the step thread runs while its queue lives");
    }

    /// Lets the step thread of the `queue` being dropped finish what it was given and ends it.
    pub(crate) fn join(&mut self, queue: &Queue) {
        if let Some(StepThread { send, handle }) = self.thread.take() {
            drop(send);
            if handle.join().is_err() {
                log::error!("{:?} queue: the step thread panicked", queue.kind);
            }
        }
    }
}
