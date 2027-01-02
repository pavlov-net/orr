//! The thread that frees what the GPU is done with, and tells who waits for a point that it has
//! completed. Vulkan calls nobody back, so a thread has to wait.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use lye::vk;

use super::debug::name_object;
use super::device::{Device, Shared};
use super::garbage::MAX_TIMELINES;
use super::queue::{Queue, timeline_semaphore};
use crate::reclaim::FREE_EVERY;
use crate::{Error, TimelinePoint};

type Then = Box<dyn FnOnce() + Send>;

/// The thread while the [`Device`] is held: once the last handle has gone, nothing more is submitted
/// and the thread ends.
pub(super) struct Reclaiming(Arc<Shared>);

thread_local! {
    /// Whether this is the thread of a device.
    static RECLAIMS: Cell<bool> = const { Cell::new(false) };
}

type Queues = [Option<Queue>; MAX_TIMELINES];

/// What the thread shares with the others.
pub(super) struct Reclaimer {
    /// The timeline that ends the thread's wait: it waits for one value more than the last it saw.
    pub(super) wake: vk::Semaphore,
    thread: Mutex<Option<JoinHandle<()>>>,
    state: Mutex<State>,
    /// Nothing waited to be freed when the thread last looked, so it sleeps until woken.
    idle: AtomicBool,
}

#[derive(Default)]
struct State {
    /// What `wake` has been signaled to.
    woken: u64,
    waiting: Vec<(TimelinePoint, Then)>,
    /// The device is lost, and the thread has ended.
    lost: bool,
    /// The last handle to the device has gone, or the process exits.
    ends: bool,
}

/// What ends the thread's next wait: any of these values, or the time.
struct Until {
    semaphores: Vec<vk::Semaphore>,
    values: Vec<u64>,
    timeout: Option<Duration>,
}

impl Reclaimer {
    pub(super) fn new(device: &lye::Device) -> Result<Self, Error> {
        Ok(Reclaimer {
            wake: timeline_semaphore(device)?,
            thread: Mutex::default(),
            state: Mutex::default(),
            idle: AtomicBool::new(false),
        })
    }

    /// Ends the thread's wait.
    fn wake(&self, device: &lye::Device, state: &mut State) {
        state.woken += 1;
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.wake)
            .value(state.woken);
        // SAFETY: the semaphore lives as long as the device; its value grows.
        let signaled = unsafe { device.signal_semaphore(&info) };
        if let Err(e) = signaled {
            log::error!("vkSignalSemaphore for the thread that frees memory: {e}");
        }
    }
}

impl Reclaiming {
    pub(super) fn start(shared: &Arc<Shared>, queues: &Arc<Queues>) -> Result<Self, Error> {
        name_object(
            &shared.debug_fn,
            shared.reclaimer.wake,
            "orr reclaimer wake",
        );
        let (s, q) = (Arc::clone(shared), Arc::downgrade(queues));
        let thread = std::thread::Builder::new()
            .name("orr reclaim".into())
            .spawn(move || run(&s, &q))
            .map_err(|e| Error::Invalid(format!("the thread that frees memory: {e}")))?;
        *shared.reclaimer.thread.lock().unwrap() = Some(thread);
        #[cfg(unix)]
        end_at_exit(shared);
        Ok(Reclaiming(Arc::clone(shared)))
    }
}

impl Drop for Reclaiming {
    fn drop(&mut self) {
        self.0.end_reclaiming();
    }
}

/// Ends the thread as the process exits while the device is still held, as by a static. The driver
/// takes itself apart in exit handlers of its own, under the threads that still call it. The last
/// handler added runs first, and by now the driver has added its own. Windows needs none of this: it
/// stops the other threads before it unloads a library.
#[cfg(unix)]
fn end_at_exit(shared: &Arc<Shared>) {
    static DEVICES: Mutex<Vec<Weak<Shared>>> = Mutex::new(Vec::new());
    extern "C" fn end_all() {
        let devices = std::mem::take(
            &mut *DEVICES
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for shared in devices.iter().filter_map(Weak::upgrade) {
            shared.end_reclaiming();
        }
    }
    {
        let mut devices = DEVICES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        devices.retain(|d| d.strong_count() > 0);
        devices.push(Arc::downgrade(shared));
    }
    // For every device: once the last has gone the driver can be unloaded, and the next loads it
    // again and with it its handlers.
    // SAFETY: the handler takes nothing and is code of this program.
    if unsafe { libc::atexit(end_all) } != 0 {
        log::warn!("atexit took no handler: the process can crash as it exits with a device held");
    }
}

fn run(shared: &Shared, queues: &Weak<Queues>) {
    crate::name_thread!("orr reclaim");
    RECLAIMS.set(true);
    let mut next = Instant::now();
    while let Some(until) = shared.reclaim(queues, &mut next) {
        let info = vk::SemaphoreWaitInfo::default()
            .flags(vk::SemaphoreWaitFlags::ANY)
            .semaphores(&until.semaphores)
            .values(&until.values);
        let timeout = until.timeout.map_or(u64::MAX, |t| t.as_nanos() as u64);
        // SAFETY: the semaphores live as long as the device.
        match unsafe { shared.device.wait_semaphores(&info, timeout) } {
            Ok(()) | Err(vk::Result::TIMEOUT) => {}
            Err(e @ vk::Result::ERROR_DEVICE_LOST) => return shared.lose(e),
            Err(e) => {
                log::error!("vkWaitSemaphores on the thread that frees memory: {e}");
                std::thread::sleep(FREE_EVERY);
            }
        }
    }
}

impl Shared {
    /// Has the thread free what it can and end, and waits for it, unless this is it, freeing what held
    /// the last handle to the device.
    fn end_reclaiming(&self) {
        let r = &self.reclaimer;
        {
            let mut state = r.state.lock().unwrap();
            state.ends = true;
            r.wake(&self.device, &mut state);
        }
        let thread = r.thread.lock().unwrap().take();
        if let Some(thread) = thread
            && !RECLAIMS.get()
            && thread.join().is_err()
        {
            log::error!("the thread that frees memory panicked");
        }
    }

    /// Has the thread look at what waits to be freed, where nothing did.
    pub(crate) fn reclaim_later(&self) {
        let r = &self.reclaimer;
        if r.idle.swap(false, Ordering::AcqRel) {
            r.wake(&self.device, &mut r.state.lock().unwrap());
        }
    }

    /// Tells who waits for points that have completed and, from `next` on, frees what is due and
    /// sets the next time to. `None` once the thread is to end, and everything that the GPU is done
    /// with has gone.
    fn reclaim(&self, queues: &Weak<Queues>, next: &mut Instant) -> Option<Until> {
        let r = &self.reclaimer;
        let (ends, woken, done) = {
            let mut state = r.state.lock().unwrap();
            let done: Vec<_> = (state.waiting)
                .extract_if(.., |(p, _)| self.completed_value(p.timeline) >= p.value)
                .collect();
            (state.ends, state.woken, done)
        };
        for (_, then) in done {
            then();
        }
        if ends {
            let waiting = std::mem::take(&mut r.state.lock().unwrap().waiting);
            // Past the lock, which what it holds can take as it drops.
            drop(waiting);
            self.free_unused();
            return None;
        }
        let now = Instant::now();
        let clusters = self.clusters.get().and_then(Weak::upgrade);
        if now >= *next {
            let _zone = crate::zone!("free memory");
            if let Some(c) = &clusters {
                c.blocks.age();
            }
            self.collect();
            *next = now + FREE_EVERY;
        }
        // Before the look, so that whoever adds something after it wakes the thread.
        r.idle.store(true, Ordering::Release);
        let left = (queues.upgrade()).is_some_and(|q| {
            (q.iter().flatten()).fold(false, |left, q| left | q.retire_completed())
        }) || !self.garbage.is_empty()
            || clusters.is_some_and(|c| !c.blocks.is_empty());
        if left {
            r.idle.store(false, Ordering::Release);
        }
        let mut until = Until {
            semaphores: vec![r.wake],
            values: vec![woken + 1],
            timeout: left.then(|| next.saturating_duration_since(Instant::now())),
        };
        for (p, _) in &r.state.lock().unwrap().waiting {
            until.semaphores.push(self.semaphore(p.timeline));
            until.values.push(p.value);
        }
        Some(until)
    }

    /// No point completes any more, as a wait has failed with `e`, the device's loss.
    fn lose(&self, e: vk::Result) {
        let e = self.vk_error("vkWaitSemaphores", e);
        log::error!("the thread that frees memory ends: {e}");
        let waiting = {
            let mut state = self.reclaimer.state.lock().unwrap();
            state.lost = true;
            std::mem::take(&mut state.waiting)
        };
        for (_, then) in waiting {
            then();
        }
    }
}

impl Device {
    /// Runs `then` once `point`, on any queue's or host timeline, has completed, or the device is
    /// lost. It runs on the thread that frees memory, or at once on this one where the device is lost
    /// already, so it should only wake another.
    pub fn when_complete(&self, point: TimelinePoint, then: impl FnOnce() + Send + 'static) {
        let r = &self.shared.reclaimer;
        let mut state = r.state.lock().unwrap();
        if state.lost {
            drop(state);
            return then();
        }
        state.waiting.push((point, Box::new(then)));
        r.wake(&self.shared.device, &mut state);
    }
}
