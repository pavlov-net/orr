//! The loading side: one loading thread that issues archive reads and submits the loading
//! and copy queues, and jobs that run on threads the consumer lends.
//!
//! The loading thread never blocks on the GPU. Work that reads results back between submits
//! (a mount's acceleration structures, a finer cut's BLAS) or frees what a submit used once it
//! completes (a mount's staged copies) is a [`Resumable`] future it polls in place of waiting,
//! and the device wakes it once the points such work waits for have completed, so it sleeps until
//! a message, a read or the GPU.
//!
//! A pipeline compile holds a lent thread for seconds or minutes. While compiles hold them all, a
//! helper thread runs the jobs of loads, so what frames stream does not wait for the compiles.

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::fs::File;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;
use std::pin::Pin;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::task::{Context, Poll, Waker};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use orr_io::{AlignedBuf, ReadBuffers, ReadFile, Ring, SECTOR, Wake};

use orr_gpu::{
    CommandList, ComputePipeline, DecompressRegion, Device, GpuAddress, GpuPtr, Hazards,
    ImportedMemory, PipelineJobs, QueueKind, Stages, TimelinePoint,
};
use orr_pack::{Archive, Blob, Codec, Filter, MetalIoLoad};

use crate::edit::{self, EditBatch, EditTask};
use crate::memory::Block;
use crate::mount::{Batch, MountRead, MountTask, finish, start, submit_staged};
use crate::residency::InFlight;
use crate::scenes::patience;
use crate::shaders::unfilter::{UnfilterChunk, UnfilterRoot};
use crate::stream::{self, CutBatch, CutTask, StreamBatch, StreamTask};
use crate::{Error, PackSource, Result};

type Job = Box<dyn FnOnce() + Send>;

/// Messages to the loading thread.
pub(crate) enum Msg {
    Mount(Arc<MountTask>, PackSource),
    /// A mount's read of this many bytes, to start once the in-flight limit has room.
    MountRead(u64, MountRead),
    Read(orr_io::Read),
    /// Every job and read of the mount has finished.
    Done(Arc<MountTask>),
    /// Streamed units to read and place.
    Stream(Arc<StreamTask>),
    /// Every read of a stream task has finished.
    StreamDone,
    /// A finer cached cut to build.
    Cut(CutTask),
    /// An edit's pages to read and place.
    Edit(Arc<EditTask>),
    /// Every read of the edit has finished.
    EditDone(Arc<EditTask>),
    /// A job panicked on the helper thread, with this payload.
    Panicked(Box<dyn Any + Send>),
    Stop,
}

/// The queue a job waits in. A worker takes the front job of the first queue that holds one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Queue {
    /// Threads that join work another thread already runs and waits on, as a deferred compile's
    /// helpers do: they add no work, only finish what is under way sooner.
    Joining,
    /// Reads and decodes of streamed units, user blobs and edits, which frames wait on.
    Stream,
    /// Jobs other crates queue with [`Loading::spawn`]: pipeline compiles and hot reload.
    Spawned,
    /// [`Urgency::Useful`] jobs.
    Useful,
    /// A mount's parse, reads and placement, whose backlog waits behind the others.
    Mount,
    /// [`Urgency::Idle`] jobs.
    Idle,
}

const QUEUES: usize = Queue::ALL.len();

impl Queue {
    const ALL: [Self; 6] = [
        Self::Joining,
        Self::Stream,
        Self::Spawned,
        Self::Useful,
        Self::Mount,
        Self::Idle,
    ];

    /// The queues of loads' jobs, which take milliseconds; one of any other may hold its thread
    /// for as long as a pipeline compile takes.
    const LOADS: [Self; 2] = [Self::Stream, Self::Mount];
}

/// How soon a job from [`Loading::spawn_result_at`] runs, the soonest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Urgency {
    /// A frame or a caller waits on it: behind streamed loads alone, as [`Loading::spawn`]'s.
    Needed,
    /// Behind those and ahead of mounts.
    Useful,
    /// Behind everything else, mounts included: work that only saves time later.
    Idle,
}

impl Urgency {
    fn queue(self) -> Queue {
        match self {
            Self::Needed => Queue::Spawned,
            Self::Useful => Queue::Useful,
            Self::Idle => Queue::Idle,
        }
    }
}

struct Jobs {
    queues: [VecDeque<Job>; QUEUES],
    stopped: bool,
    /// Threads in [`Loading::run_worker`].
    workers: usize,
    /// Those that run an [`Urgency::Idle`] job.
    idling: usize,
    /// Those that run no job but a load's ([`Queue::LOADS`]).
    free: usize,
    /// Threads that run another job, in [`Loading::run_worker`] or not.
    long: usize,
    /// The helper thread has to end.
    unhelped: bool,
}

impl Jobs {
    /// A worker's next job. Idle jobs, compiles of seconds among them, leave one worker of
    /// several free for what a frame or a mount comes to wait on.
    fn pop(&mut self) -> Option<(Queue, Job)> {
        let idles = self.idling == 0 || self.idling + 1 < self.workers;
        self.pop_through(if idles { Queue::Idle } else { Queue::Mount })
    }

    /// The front job of the first queue up to `last` that holds one.
    fn pop_through(&mut self, last: Queue) -> Option<(Queue, Job)> {
        let job = Queue::ALL[..=last as usize]
            .iter()
            .find_map(|&q| Some((q, self.queues[q as usize].pop_front()?)))?;
        self.plot();
        Some(job)
    }

    /// Whether every thread lent, as far as orr knows, runs a job that may take long.
    fn held_up(&self) -> bool {
        self.long > 0 && self.free == 0 && !self.stopped
    }

    /// The helper thread's next job: a load's, while the lent threads are held up.
    fn pop_held_up(&mut self) -> Option<Job> {
        if !self.held_up() {
            return None;
        }
        let job = (Queue::LOADS.iter()).find_map(|&q| self.queues[q as usize].pop_front())?;
        self.plot();
        Some(job)
    }

    fn plot(&self) {
        orr_gpu::plot!(
            "orr loading jobs queued",
            self.queues.iter().map(VecDeque::len).sum::<usize>() as f64
        );
    }
}

/// What a job from [`Loading::spawn_result`] leaves behind, polled from any thread. Dropping it
/// cancels the job and frees what it holds if no thread has started it; a job already running
/// finishes, and its result is dropped with it.
pub struct JobResult<T> {
    slot: Arc<JobSlot<T>>,
}

struct JobSlot<T> {
    state: Mutex<JobState<T>>,
    finished: Condvar,
}

enum JobState<T> {
    Queued(Box<dyn FnOnce() -> T + Send>),
    Running,
    /// The job's value, or the message it panicked with.
    Finished(std::result::Result<T, String>),
    Taken,
}

impl<T> JobState<T> {
    fn finished(&self) -> bool {
        matches!(self, Self::Finished(_) | Self::Taken)
    }
}

impl<T> JobSlot<T> {
    /// Runs the job where it is still queued: its handle may have canceled it, or another of
    /// its places in the queues ([`JobResult::raise`]) have come up first.
    fn run(&self) {
        let job = {
            let mut state = self.state.lock().unwrap();
            match std::mem::replace(&mut *state, JobState::Running) {
                JobState::Queued(job) => job,
                other => {
                    *state = other;
                    return;
                }
            }
        };
        let result = catch_unwind(AssertUnwindSafe(job)).map_err(|payload| {
            let text = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned());
            text.unwrap_or_else(|| "panicked".to_owned())
        });
        *self.state.lock().unwrap() = JobState::Finished(result);
        self.finished.notify_all();
    }
}

impl<T> JobResult<T> {
    /// Whether a thread has started the job.
    pub fn started(&self) -> bool {
        !matches!(*self.slot.state.lock().unwrap(), JobState::Queued(_))
    }

    /// Whether the job has finished.
    pub fn finished(&self) -> bool {
        self.slot.state.lock().unwrap().finished()
    }

    /// Takes the job's value, or the message it panicked with, once it has finished and the first
    /// time this is called.
    pub fn take(&self) -> Option<std::result::Result<T, String>> {
        let mut state = self.slot.state.lock().unwrap();
        match std::mem::replace(&mut *state, JobState::Taken) {
            JobState::Finished(result) => Some(result),
            other => {
                *state = other;
                None
            }
        }
    }

    /// Runs the job on the calling thread, or where another has started it, blocks until that
    /// has finished.
    pub(crate) fn run(&self) {
        self.slot.run();
        self.block();
    }

    fn block(&self) {
        let state = self.slot.state.lock().unwrap();
        drop(
            self.slot
                .finished
                .wait_while(state, |s| !s.finished())
                .unwrap(),
        );
    }

    /// Blocks until the job has finished, running queued jobs on the calling thread meanwhile, so
    /// it finishes with no workers and after [`Loading::stop_workers`]. `loading` is the side that
    /// made the job.
    pub fn wait(&self, loading: &Loading) {
        self.wait_at(loading, Urgency::Idle);
    }

    /// Queues the job again at `urgency`, sooner than it was queued: it runs when the first
    /// of its places in the queues comes up, once. For a job queued behind work that something
    /// has since come to wait on.
    pub fn raise(&self, loading: &Loading, urgency: Urgency)
    where
        T: Send + 'static,
    {
        if self.started() {
            return;
        }
        let slot = Arc::clone(&self.slot);
        loading.queue(urgency.queue(), move || slot.run());
    }

    /// [`Self::wait`] for a job queued at `urgency`, running only the queued jobs that come
    /// no later than it, so the wait for a needed job never takes on a mount.
    pub fn wait_at(&self, loading: &Loading, urgency: Urgency) {
        while !self.finished() && loading.run_one_through(urgency.queue()) {}
        // Nothing ahead of it is queued, so an unfinished job is on another thread.
        self.block();
    }
}

impl<T> Drop for JobResult<T> {
    fn drop(&mut self) {
        let mut state = self.slot.state.lock().unwrap();
        if matches!(*state, JobState::Queued(_)) {
            *state = JobState::Taken;
        }
    }
}

/// The loading side's job queue and its thread's inbox. `Send + Sync`; [`crate::Scenes::loading`]
/// returns it.
pub struct Loading {
    jobs: Mutex<Jobs>,
    job_ready: Condvar,
    /// Wakes the helper thread as the lent threads come to be held up, or a load's job does while
    /// they are.
    held_up: Condvar,
    signal: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    inbox: Mutex<VecDeque<Msg>>,
    wake: Arc<Wake>,
    batches: Mutex<Vec<Batch>>,
    streams: Mutex<Vec<StreamBatch>>,
    edits: Mutex<Vec<EditBatch>>,
    cuts: Mutex<Vec<CutBatch>>,
    positioned: bool,
    /// What archive reads read into, on the ring or on workers, and streamed units stage in.
    buffers: ReadBuffers,
    /// The device, where it imports host memory.
    importer: Option<Device>,
    /// The arena of `buffers` as `importer` reads it. The loading thread imports it first thing:
    /// pinning its pages takes a while.
    imported: OnceLock<std::result::Result<Option<ImportedMemory>, orr_gpu::Error>>,
    in_flight: Arc<InFlight>,
    /// What the loading thread held the last time it went round its loop.
    status: Mutex<Status>,
}

/// What the loading thread holds, for [`Loading::report`].
#[derive(Clone, Debug, Default)]
struct Status {
    /// Times it has gone round its loop.
    rounds: u64,
    /// When it last did, and whether it is waiting to be woken.
    at: Option<Instant>,
    waiting: bool,
    /// Stream tasks whose reads have not all ended, mounts placing, mount reads waiting for
    /// room in the in-flight limit.
    streams: usize,
    placing: usize,
    reads: usize,
    /// Mount builds, finer cut builds and batches of staged copies in their lanes, each
    /// lane's front waiting for the point beside it.
    mounts: (usize, Option<TimelinePoint>),
    cuts: (usize, Option<TimelinePoint>),
    copies: (usize, Option<TimelinePoint>),
    /// Batches of streamed loads in flight, likewise.
    batches: (usize, Option<TimelinePoint>),
}

/// A mount's bytes in the in-flight limit, of a started read or of staged copies, which end
/// when it drops.
pub(crate) struct Ticket {
    bytes: u64,
    loading: Weak<Loading>,
}

impl Ticket {
    /// The `bytes` of a read [`InFlight::start_mounts`] started.
    pub(crate) fn new(loading: &Arc<Loading>, bytes: u64) -> Self {
        Self {
            bytes,
            loading: Arc::downgrade(loading),
        }
    }

    pub(crate) fn empty(loading: Weak<Loading>) -> Self {
        Self { bytes: 0, loading }
    }

    /// Adds `bytes` to the ticket and to the in-flight bytes; nothing once the loading side
    /// is gone.
    pub(crate) fn add(&mut self, bytes: u64) {
        if let Some(l) = self.loading.upgrade() {
            l.in_flight.add_mount(bytes);
            self.bytes += bytes;
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Takes the ticket's bytes, leaving it empty.
    pub(crate) fn take(&mut self) -> Self {
        let empty = Self::empty(Weak::clone(&self.loading));
        std::mem::replace(self, empty)
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if let Some(l) = self.loading.upgrade() {
            l.in_flight.end_mount(self.bytes);
            l.wake_mounts();
        }
    }
}

impl Loading {
    /// A loading side whose reads take an arena of `arena_bytes`, which `device` imports
    /// where it offers and takes the import. `in_flight` is what mount reads share the
    /// in-flight limit with streamed loads through.
    pub(crate) fn new(
        positioned: bool,
        arena_bytes: u64,
        device: Option<&Device>,
        in_flight: Arc<InFlight>,
    ) -> Result<Self> {
        let device = device.filter(|d| d.caps().host_memory_import);
        let align = device.map_or(SECTOR as u64, |d| d.caps().limits.host_import_align);
        let too_large = || std::io::Error::from(std::io::ErrorKind::InvalidInput);
        let bytes =
            usize::try_from(arena_bytes.next_multiple_of(align)).map_err(|_| too_large())?;
        let align = usize::try_from(align).map_err(|_| too_large())?;
        let buffers = ReadBuffers::aligned(bytes, align)?;
        Ok(Self {
            jobs: Mutex::new(Jobs {
                queues: Default::default(),
                stopped: false,
                workers: 0,
                idling: 0,
                free: 0,
                long: 0,
                unhelped: false,
            }),
            job_ready: Condvar::new(),
            held_up: Condvar::new(),
            signal: Mutex::new(None),
            inbox: Mutex::new(VecDeque::new()),
            wake: Arc::default(),
            batches: Mutex::new(Vec::new()),
            streams: Mutex::new(Vec::new()),
            edits: Mutex::new(Vec::new()),
            cuts: Mutex::new(Vec::new()),
            positioned,
            buffers,
            importer: device.cloned(),
            imported: OnceLock::new(),
            in_flight,
            status: Mutex::default(),
        })
    }

    /// What the loading side holds: the loading thread's lanes and the points they wait for,
    /// the jobs queued for workers, the batches no frame has taken and the bytes in flight.
    /// For reporting a load that does not land.
    pub fn report(&self, device: &Device) -> String {
        use std::fmt::Write;
        let done = |p: TimelinePoint| {
            let state = if device.is_complete(p) {
                "complete"
            } else {
                "pending"
            };
            format!("{p:?} {state}")
        };
        let lane = |(items, until): (usize, Option<TimelinePoint>)| {
            format!(
                "{items} waiting for {}",
                until.map_or_else(|| "nothing".into(), done)
            )
        };
        let mut out = String::new();
        let s = self.status.lock().unwrap().clone();
        let round = s.at.map_or_else(
            || "has ended no round".to_owned(),
            |at| {
                let ago = at.elapsed().as_secs_f64();
                format!("ended round {} {ago:.3} s ago", s.rounds)
            },
        );
        let _ = writeln!(
            out,
            "loading thread: {round}, {}; {} stream tasks reading, {} mounts placing, {} mount \
             reads waiting for room",
            if s.waiting {
                "waiting to be woken"
            } else {
                "running"
            },
            s.streams,
            s.placing,
            s.reads,
        );
        let _ = writeln!(
            out,
            "lanes: mount builds {}; cut builds {}; staged copies {}; streamed loads {}",
            lane(s.mounts),
            lane(s.cuts),
            lane(s.copies),
            lane(s.batches),
        );
        {
            let jobs = self.jobs.lock().unwrap();
            let queued: Vec<usize> = jobs.queues.iter().map(VecDeque::len).collect();
            let _ = writeln!(
                out,
                "jobs queued by queue {queued:?}, workers stopped {}",
                jobs.stopped
            );
        }
        let inbox = self.inbox.lock().unwrap().len();
        let batches: Vec<Option<TimelinePoint>> = (self.batches.lock().unwrap().iter())
            .map(|b| b.points.iter().copied().find(|&p| !device.is_complete(p)))
            .collect();
        let streams = self.streams.lock().unwrap().len();
        let cuts = self.cuts.lock().unwrap().len();
        let edits = self.edits.lock().unwrap().len();
        let _ = writeln!(
            out,
            "inbox {inbox} messages; {} mount batches, {streams} stream batches, {cuts} cut \
             batches, {edits} edit batches not taken",
            batches.len(),
        );
        for point in batches {
            let _ = writeln!(
                out,
                "  mount batch waits for {}",
                point.map_or_else(|| "nothing".into(), done)
            );
        }
        let _ = writeln!(out, "in flight: {:?}", self.in_flight);
        out
    }

    /// Runs jobs on the calling thread until [`Loading::stop_workers`]: archive decodes and
    /// placement, host image copies, positioned reads where the system's completion ring is
    /// missing, and jobs other crates queue with [`Loading::spawn`] (pipeline compiles, hot
    /// reload). Streamed loads go first, then jobs from [`Loading::spawn`], then mounts. Call it
    /// from as many threads as loading should use, with the priority and affinity you choose.
    /// From two on, one never runs [`Urgency::Idle`] jobs, so that none of those holds up a load.
    /// While other long jobs hold them all, a thread of orr's own runs the loads' jobs.
    pub fn run_worker(&self) {
        let mut jobs = self.jobs.lock().unwrap();
        jobs.workers += 1;
        jobs.free += 1;
        while !jobs.stopped {
            match jobs.pop() {
                Some((queue, job)) => {
                    let idle = usize::from(queue == Queue::Idle);
                    let long = usize::from(!Queue::LOADS.contains(&queue));
                    jobs.idling += idle;
                    jobs.free -= long;
                    self.start_long(&mut jobs, long);
                    drop(jobs);
                    let zone = orr_gpu::zone!("loading job");
                    let ran = catch_unwind(AssertUnwindSafe(job));
                    drop(zone);
                    jobs = self.jobs.lock().unwrap();
                    jobs.idling -= idle;
                    jobs.free += long;
                    jobs.long -= long;
                    if let Err(panic) = ran {
                        jobs.workers -= 1;
                        jobs.free -= 1;
                        self.held_up.notify_one();
                        drop(jobs);
                        // One that left idle jobs to this thread may take them now.
                        self.job_ready.notify_all();
                        resume_unwind(panic);
                    }
                }
                None => jobs = self.job_ready.wait(jobs).unwrap(),
            }
        }
        jobs.workers -= 1;
        jobs.free -= 1;
    }

    /// Counts `long` more long jobs running, which may leave the loads' to the helper thread.
    fn start_long(&self, jobs: &mut Jobs, long: usize) {
        jobs.long += long;
        if jobs.held_up() {
            self.held_up.notify_one();
        }
    }

    /// Runs the loads' jobs while long ones hold every lent thread, until
    /// [`Loading::stop_helper`].
    fn run_helper(&self) {
        let mut jobs = self.jobs.lock().unwrap();
        while !jobs.unhelped {
            if let Some(job) = jobs.pop_held_up() {
                drop(jobs);
                let _zone = orr_gpu::zone!("loading job");
                job();
                jobs = self.jobs.lock().unwrap();
            } else {
                jobs = self.held_up.wait(jobs).unwrap();
            }
        }
    }

    fn stop_helper(&self) {
        self.jobs.lock().unwrap().unhelped = true;
        self.held_up.notify_one();
    }

    /// Runs at most one queued job, the one [`Loading::run_worker`] would take next; false when
    /// none was queued. For threads that interleave loading with other work.
    pub fn run_one(&self) -> bool {
        self.run_one_through(Queue::Idle)
    }

    /// [`Self::run_one`] among the jobs that come no later than those queued at `urgency`: for
    /// threads that help a wait for jobs of that urgency without taking on what is queued
    /// behind them.
    pub fn run_one_at(&self, urgency: Urgency) -> bool {
        self.run_one_through(urgency.queue())
    }

    fn run_one_through(&self, last: Queue) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        let Some((queue, job)) = jobs.pop_through(last) else {
            return false;
        };
        let long = usize::from(!Queue::LOADS.contains(&queue));
        self.start_long(&mut jobs, long);
        drop(jobs);
        let zone = orr_gpu::zone!("loading job");
        let ran = catch_unwind(AssertUnwindSafe(job));
        drop(zone);
        self.jobs.lock().unwrap().long -= long;
        if let Err(panic) = ran {
            resume_unwind(panic);
        }
        true
    }

    /// Makes every [`Loading::run_worker`] return after its current job; later calls return
    /// at once. [`Loading::run_one`] still runs jobs.
    pub fn stop_workers(&self) {
        self.jobs.lock().unwrap().stopped = true;
        self.job_ready.notify_all();
    }

    /// Queues `job` for the next worker, behind streamed loads and ahead of mounts.
    pub fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        self.queue(Queue::Spawned, job);
    }

    /// Queues `job`, a thread that joins work a job of `urgency` runs and waits on: where a frame
    /// or a caller waits on that job, ahead of everything else queued; else at the job's urgency.
    pub fn spawn_joining(&self, urgency: Urgency, job: impl FnOnce() + Send + 'static) {
        let queue = match urgency {
            Urgency::Needed => Queue::Joining,
            other => other.queue(),
        };
        self.queue(queue, job);
    }

    pub(crate) fn queue(&self, queue: Queue, job: impl FnOnce() + Send + 'static) {
        let mut jobs = self.jobs.lock().unwrap();
        jobs.queues[queue as usize].push_back(Box::new(job));
        jobs.plot();
        let held_up = jobs.held_up();
        drop(jobs);
        self.job_ready.notify_one();
        if held_up {
            self.held_up.notify_one();
        }
        let signal = self.signal.lock().unwrap().clone();
        if let Some(signal) = signal {
            signal();
        }
    }

    /// Queues `job` as [`Loading::spawn`] does and returns a handle to its result. A panic in
    /// `job` ends the job, not the worker, and comes back through the handle.
    pub fn spawn_result<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> T + Send + 'static,
    ) -> JobResult<T> {
        self.spawn_result_at(Urgency::Needed, job)
    }

    /// [`Loading::spawn_result`] with the job queued at `urgency`.
    pub fn spawn_result_at<T: Send + 'static>(
        &self,
        urgency: Urgency,
        job: impl FnOnce() -> T + Send + 'static,
    ) -> JobResult<T> {
        let slot = Arc::new(JobSlot {
            state: Mutex::new(JobState::Queued(Box::new(job))),
            finished: Condvar::new(),
        });
        let out = Arc::clone(&slot);
        self.queue(urgency.queue(), move || out.run());
        JobResult { slot }
    }

    /// Makes pipelines on `device` in jobs of `urgency`.
    pub fn pipeline_jobs(self: &Arc<Self>, device: &Device, urgency: Urgency) -> PipelineJobs {
        let loading = Arc::clone(self);
        PipelineJobs::new(device, move |job| loading.queue(urgency.queue(), job))
    }

    /// Calls `signal` each time a job is queued, so a consumer's own thread pool can call
    /// [`Loading::run_one`] when there is work instead of polling. Replaces any earlier
    /// signal. `signal` runs on whichever thread queues the job (the render thread, the loading
    /// thread or a worker), so it must return promptly and never block.
    pub fn set_job_signal(&self, signal: impl Fn() + Send + Sync + 'static) {
        *self.signal.lock().unwrap() = Some(Arc::new(signal));
    }

    /// The buffers reads on workers take.
    pub(crate) fn buffers(&self) -> &ReadBuffers {
        &self.buffers
    }

    /// The arena as the device reads it; `None` where it does not import host memory, or refused
    /// this import or had no memory for it. Blocks while the first call imports it.
    fn imported(&self) -> Result<Option<&ImportedMemory>> {
        let import = || {
            let Some(device) = &self.importer else {
                return Ok(None);
            };
            let (at, len) = self.buffers.pages();
            let keep = Box::new(self.buffers.clone());
            // SAFETY: the clone keeps the arena's pages until the import drops it.
            match unsafe { device.import_host_memory(at, len as u64, keep, "read arena") } {
                Ok(m) => Ok(Some(m)),
                // A driver may refuse an import it offers, as the extension allows, or have no
                // memory to map it with; staging then takes the staging pool, as on a device
                // without the import.
                Err(
                    e @ (orr_gpu::Error::ImportRefused(_) | orr_gpu::Error::OutOfMemory { .. }),
                ) => {
                    log::warn!("the read arena was not imported: {e}");
                    Ok(None)
                }
                Err(e) => Err(e),
            }
        };
        match self.imported.get_or_init(import) {
            Ok(imported) => Ok(imported.as_ref()),
            Err(e) => Err(e.clone().into()),
        }
    }

    /// Staging of at least `len` bytes in the arena, which the device reads in place, and
    /// its memory; `None` where the device does not import the arena or it has no room. The
    /// range returns when the buffer drops.
    pub(crate) fn staging(&self, len: u64) -> Result<Option<(AlignedBuf, Block)>> {
        let Some(imported) = self.imported()? else {
            return Ok(None);
        };
        let taken = usize::try_from(len).ok();
        let Some(mut buf) = taken.and_then(|len| self.buffers.try_take(len)) else {
            return Ok(None);
        };
        let at = self.buffers.offset(&buf).expect("an arena range") as u64;
        let block = Block::arena(
            &self.buffers,
            imported.gpu().0 + at,
            buf.as_mut_ptr() as usize,
            buf.capacity() as u64,
        );
        Ok(Some((buf, block)))
    }

    /// Makes the CPU's writes to `block` visible to the GPU work submitted next, where the
    /// device imports the arena as memory that is not coherent.
    pub(crate) fn flush(&self, block: &Block) -> Result<()> {
        match self.imported()? {
            Some(imported) if block.own_pages() => {
                Ok(imported.flush(block.gpu() - imported.gpu().0, block.size())?)
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn send(&self, msg: Msg) {
        self.inbox.lock().unwrap().push_back(msg);
        self.wake.set();
    }

    /// Wakes the loading thread, to submit a mount's staged copies that have reached their
    /// batch.
    pub(crate) fn wake(&self) {
        self.wake.set();
    }

    pub(crate) fn in_flight(&self) -> &InFlight {
        &self.in_flight
    }

    /// Wakes the loading thread while mount reads wait, to start those the in-flight limit has
    /// room for now.
    pub(crate) fn wake_mounts(&self) {
        if self.in_flight.mounts_waiting() {
            self.wake.set();
        }
    }

    pub(crate) fn push_batch(&self, batch: Batch) {
        self.batches.lock().unwrap().push(batch);
    }

    /// Takes every batch whose loading-queue work has completed, without waiting. Adds what it
    /// signals to `points`, which the frame that lands it waits for, as the others here do.
    pub(crate) fn take_batches(
        &self,
        device: &Device,
        points: &mut Vec<TimelinePoint>,
    ) -> Vec<Batch> {
        let batches = take_landed(&self.batches, |b| b.landed(device));
        points.extend(batches.iter().flat_map(|b| &b.points));
        batches
    }

    pub(crate) fn push_stream(&self, batch: StreamBatch) {
        self.streams.lock().unwrap().push(batch);
    }

    pub(crate) fn push_cuts(&self, batch: CutBatch) {
        self.cuts.lock().unwrap().push(batch);
    }

    /// Takes every batch of finer cuts whose build has completed, without waiting.
    pub(crate) fn take_cuts(
        &self,
        device: &Device,
        points: &mut Vec<TimelinePoint>,
    ) -> Vec<CutBatch> {
        let batches = take_landed(&self.cuts, |b| b.landed(device));
        points.extend(batches.iter().flat_map(|b| &b.points));
        batches
    }

    pub(crate) fn push_edit(&self, batch: EditBatch) {
        self.edits.lock().unwrap().push(batch);
    }

    /// Takes every edit whose copies have completed, without waiting.
    pub(crate) fn take_edits(
        &self,
        device: &Device,
        points: &mut Vec<TimelinePoint>,
    ) -> Vec<EditBatch> {
        let batches = take_landed(&self.edits, |b| b.landed(device));
        points.extend(batches.iter().flat_map(|b| &b.points));
        batches
    }

    /// Settles the stream batches whose GPU work has completed, which a frame then takes.
    pub(crate) fn settle_streams(&self, device: &Device) {
        let mut streams = self.streams.lock().unwrap();
        for b in streams.iter_mut().filter(|b| b.landed(device)) {
            b.settle(device);
        }
    }

    /// Takes the stream batches whose GPU work has completed, settled, without waiting, in the
    /// order their tasks were sent up to the first that has not: a load lands no earlier than one
    /// it depends on, and CLAS pool batches replay in the order they ran.
    pub(crate) fn take_streams(
        &self,
        device: &Device,
        points: &mut Vec<TimelinePoint>,
    ) -> Vec<StreamBatch> {
        let mut streams = self.streams.lock().unwrap();
        let landed = streams.iter().take_while(|b| b.landed(device)).count();
        points.extend(streams[..landed].iter().flat_map(|b| &b.points));
        let mut taken: Vec<_> = streams.drain(..landed).collect();
        drop(streams);
        for b in &mut taken {
            b.settle(device);
        }
        taken
    }
}

/// Takes the items of `list` that `landed` holds for, in order.
fn take_landed<T>(list: &Mutex<Vec<T>>, landed: impl Fn(&T) -> bool) -> Vec<T> {
    list.lock().unwrap().extract_if(.., |b| landed(b)).collect()
}

/// Whether the work signaling each of `points` has completed.
pub(crate) fn landed(device: &Device, points: &[TimelinePoint]) -> bool {
    points.iter().all(|&p| device.is_complete(p))
}

/// Why the first of `points`, all completed, whose submit did not run whole failed.
pub(crate) fn failure(device: &Device, points: &[TimelinePoint]) -> Option<Error> {
    points
        .iter()
        .find_map(|&p| device.failure(p))
        .map(Error::from)
}

/// Loading-thread work that waits only on GPU points its own submits signal, through
/// [`completion`], borrowing what the loading thread holds while it runs.
pub(crate) type Resumable<'a> = Pin<Box<dyn Future<Output = ()> + 'a>>;

thread_local! {
    /// What the last pending [`Completion`] polled on this thread waits for.
    static UNTIL: Cell<Option<Until>> = const { Cell::new(None) };
}

/// A point that loading work waits for, and when it gives up.
#[derive(Clone, Copy)]
struct Until {
    point: TimelinePoint,
    limit: Instant,
}

/// How long loading work waits for a point of its own submits on `d` before it fails.
pub(crate) fn wait_limit(d: &Device) -> Duration {
    patience(d).max(Duration::from_secs(60))
}

/// Completes once `point` has; fails once the device is lost or [`wait_limit`] has passed.
pub(crate) fn completion(device: &Device, point: TimelinePoint) -> Completion<'_> {
    Completion {
        device,
        point,
        limit: Instant::now() + wait_limit(device),
        told: false,
    }
}

pub(crate) struct Completion<'d> {
    device: &'d Device,
    point: TimelinePoint,
    limit: Instant,
    /// The device has the waker.
    told: bool,
}

impl Future for Completion<'_> {
    type Output = Result<()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<()>> {
        let render = self.device.queue(QueueKind::Render).expect("render queue");
        match render.wait(self.point, Duration::ZERO) {
            Ok(()) => Poll::Ready(Ok(())),
            // A wait with no time left need not report the loss.
            Err(orr_gpu::Error::Timeout) if self.device.is_lost() => {
                Poll::Ready(Err(orr_gpu::Error::DeviceLost.into()))
            }
            Err(orr_gpu::Error::Timeout) if Instant::now() >= self.limit => {
                Poll::Ready(Err(orr_gpu::Error::Timeout.into()))
            }
            Err(orr_gpu::Error::Timeout) => {
                // The loading thread polls all its work with the one waker.
                if !std::mem::replace(&mut self.told, true) {
                    let waker = cx.waker().clone();
                    self.device.when_complete(self.point, || waker.wake());
                }
                UNTIL.set(Some(Until {
                    point: self.point,
                    limit: self.limit,
                }));
                Poll::Pending
            }
            Err(e) => Poll::Ready(Err(e.into())),
        }
    }
}

/// Resumable work run one item at a time in the order it came, so a lane of builds holds no
/// more transient memory at once than one build does.
#[derive(Default)]
struct Lane<'a> {
    items: VecDeque<Resumable<'a>>,
    /// What the front item waits for.
    until: Option<Until>,
}

impl Lane<'_> {
    /// Polls the front item, and each next one once the one before has finished.
    fn advance(&mut self, waker: &Waker) {
        let mut cx = Context::from_waker(waker);
        while let Some(item) = self.items.front_mut() {
            UNTIL.set(None);
            let _zone = orr_gpu::zone!("resume loading work");
            if item.as_mut().poll(&mut cx).is_pending() {
                self.until = Some(UNTIL.take().expect("loading work waits only on the GPU"));
                return;
            }
            self.items.pop_front();
        }
        self.until = None;
    }

    /// How many items it has, and the point the front one waits for.
    fn status(&self) -> (usize, Option<TimelinePoint>) {
        (self.items.len(), self.until.map(|u| u.point))
    }
}

/// The handles of one mounted archive file, opened together at mount so that a file renamed
/// over the path later is never read through them.
pub(crate) struct ArchiveFile {
    /// For `orr_pack::Archive`, taken once.
    pub(crate) archive: Mutex<Option<File>>,
    pub(crate) reads: Arc<ReadFile>,
}

impl ArchiveFile {
    pub(crate) fn open(path: &Path) -> std::io::Result<Self> {
        let (reads, archive) = ReadFile::open_with_shared(path)?;
        Ok(Self {
            archive: Mutex::new(Some(archive)),
            reads: Arc::new(reads),
        })
    }
}

/// Where a pack's blobs are read from: the archive, its file handles when it is a file,
/// and whether reads go through the ring.
pub(crate) struct BlobSource {
    pub(crate) loading: Weak<Loading>,
    pub(crate) archive: Arc<Archive>,
    pub(crate) file: Option<Arc<ArchiveFile>>,
    pub(crate) ring: bool,
}

type Stored = Box<dyn FnOnce(Result<&[u8]>) + Send>;

/// What [`read_into`] hands its decoded bytes to, with the stored bytes its read returned: 0
/// where the read failed, all of them where only the decode did.
type Decoded = Box<dyn FnOnce(Result<&[u8]>, u64) + Send>;

/// Reads the stored bytes of blob `b`, or of its chunk `chunk`, then hands them to `then` in a
/// job on `queue`. A read error goes to `then` on the thread that saw it. Without a loading
/// side `then` is not called.
pub(crate) fn read_stored(
    src: &BlobSource,
    b: Blob,
    chunk: Option<u32>,
    queue: Queue,
    then: Stored,
) {
    let Some(loading) = src.loading.upgrade() else {
        return;
    };
    if src.archive.stored(&b, chunk).is_some() {
        let a = Arc::clone(&src.archive);
        loading.queue(queue, move || {
            then(Ok(a.stored(&b, chunk).expect("stored in place")));
        });
        return;
    }
    let range = src.archive.stored_range(&b, chunk);
    let stored_len = match chunk {
        Some(i) => src.archive.chunks(&b)[i as usize].stored_len,
        None => b.stored_len,
    };
    let at = range.offset + u64::from(range.skip);
    read_range(
        src,
        range.offset,
        range.len as usize,
        queue,
        move |r| match r {
            Ok(buf) => then(part_read(buf.as_slice(), range.offset, at, stored_len)),
            Err(e) => then(Err(e)),
        },
    );
}

/// The `len` bytes at `offset` in a file in `bytes`, which were read from `from` on.
pub(crate) fn part_read(bytes: &[u8], from: u64, offset: u64, len: u32) -> Result<&[u8]> {
    let start = (offset - from) as usize;
    let end = start + len as usize;
    bytes.get(start..end).ok_or_else(|| {
        orr_pack::Error::Truncated {
            need: from + end as u64,
            have: from + bytes.len() as u64,
        }
        .into()
    })
}

/// Reads `len` bytes of the file of `src` from `offset`, both whole sectors, into a read buffer
/// and hands it to `then` in a job on `queue`. A read error goes to `then` on the thread that saw
/// it. Without a loading side `then` is not called.
pub(crate) fn read_range(
    src: &BlobSource,
    offset: u64,
    len: usize,
    queue: Queue,
    then: impl FnOnce(Result<AlignedBuf>) + Send + 'static,
) {
    let Some(loading) = src.loading.upgrade() else {
        return;
    };
    let file = Arc::clone(&src.file.as_ref().expect("file archive").reads);
    read_file(&loading, src.ring, file, offset, len, None, queue, then);
}

/// Reads `len` bytes of `file` from `offset` into `into`, or into a read buffer without one, on
/// the ring or a worker, and hands the buffer, filled with at most `len` bytes, to `done` in a
/// job on `queue`. A read error goes to `done` on the thread that saw it.
#[allow(clippy::too_many_arguments)]
fn read_file(
    loading: &Arc<Loading>,
    ring: bool,
    file: Arc<ReadFile>,
    offset: u64,
    len: usize,
    into: Option<AlignedBuf>,
    queue: Queue,
    done: impl FnOnce(Result<AlignedBuf>) + Send + 'static,
) {
    if ring {
        let weak = Arc::downgrade(loading);
        loading.send(Msg::Read(orr_io::Read {
            file,
            offset,
            len,
            into,
            done: Box::new(move |r| match (r, weak.upgrade()) {
                (Ok(buf), Some(l)) => l.queue(queue, move || done(Ok(buf))),
                (Err(e), _) => done(Err(e.into())),
                (Ok(_), None) => {}
            }),
        }));
    } else {
        let buffers = loading.buffers.clone();
        loading.queue(queue, move || {
            let mut buf = into.unwrap_or_else(|| buffers.take(len));
            let read = file.read(offset, &mut buf);
            buf.truncate(len);
            done(read.map(|()| buf).map_err(Error::from));
        });
    }
}

/// Whether [`read_into`] reads blob `b`, or its chunk `chunk`, straight into a destination at
/// a sector that holds its decoded length rounded up to a sector, of the process's own pages
/// ([`Block::own_pages`]) or not: its stored form is its decoded form, at a sector of the file,
/// and the destination is memory the file's reads can go into. An empty blob covers no
/// sector, and a ring read fills at least one.
pub(crate) fn reads_straight(
    src: &BlobSource,
    b: &Blob,
    chunk: Option<u32>,
    own_pages: bool,
) -> bool {
    let len = chunk.map_or(b.raw_len, |i| b.chunk_len(i));
    b.codec() == Codec::None
        && b.filter() == Filter::None
        && len > 0
        && src.archive.stored_range(b, chunk).skip == 0
        && src
            .file
            .as_ref()
            .is_some_and(|f| own_pages || f.reads.reads_into_driver_mappings())
}

/// Reads blob `b`, or its chunk `chunk`, decodes it into `dst` and hands the decoded bytes,
/// which `dst` then starts with, and the stored bytes read to `then` in a job on `queue`.
/// `dst` is mapped cached memory of at least the decoded length, which nothing else uses until
/// `then` returns; where [`reads_straight`] holds and `dst` is as it asks, the read goes
/// straight into `dst`. A read error goes to `then` on the thread that saw it. Without a
/// loading side `then` is not called. A blob in the archive's Metal IO file loads once the
/// caller starts `file_loads`.
pub(crate) fn read_into(
    src: &BlobSource,
    b: Blob,
    chunk: Option<u32>,
    dst: Block,
    queue: Queue,
    file_loads: &mut FileLoads,
    then: Decoded,
) {
    let len = chunk.map_or(b.raw_len, |i| b.chunk_len(i)) as usize;
    assert!(len as u64 <= dst.size(), "a decode outside its slot");
    let at = dst.cpu().expect("mapped staging");
    if b.codec() == Codec::MetalIo {
        let to = NonNull::new(at as *mut u8).expect("mapped staging");
        let done = move |r: Result<()>| {
            // SAFETY: the caller gives this load the first `len` bytes at `at`, which the
            // Metal IO load has filled.
            let out = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
            then(r.map(|()| out), len as u64);
            drop(dst);
        };
        file_loads.add(src, &b, chunk, to, queue, done);
        return;
    }
    // Vulkan maps memory at `minMemoryMapAlignment`, which may be below a sector.
    if reads_straight(src, &b, chunk, dst.own_pages())
        && at.is_multiple_of(SECTOR)
        && len.next_multiple_of(SECTOR) as u64 <= dst.size()
    {
        read_straight(src, b, chunk, dst, len, queue, then);
        return;
    }
    let a = Arc::clone(&src.archive);
    read_stored(
        src,
        b,
        chunk,
        queue,
        Box::new(move |stored| {
            // SAFETY: the caller gives this load the first `len` bytes of `dst`.
            let out = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len) };
            let read = stored.as_ref().map_or_default(|s| s.len() as u64);
            let decoded = stored.and_then(|s| {
                a.decode(&b, chunk, s, out)?;
                Ok(&*out)
            });
            then(decoded, read);
            drop(dst);
        }),
    );
}

/// Whether the device decompresses blob `b` itself: a GDeflate blob, on a device with
/// [`orr_gpu::Caps::memory_decompression`], which also undoes its filter
/// ([`Decompressions`]); an archive holds GDeflate blobs only with filters the GPU undoes.
/// Elsewhere the CPU decodes it. Packs are trusted: nothing checks a page before the GPU
/// decompresses it, and one that doesn't decode can lose the device.
pub(crate) fn decodes_on_gpu(device: &Device, b: &Blob) -> bool {
    b.codec() == Codec::GDeflate && device.caps().memory_decompression
}

/// GDeflate decompressions and the undos of their filters, which [`Decompressions::record`]
/// records from tables it lays out in one block of mapped memory.
#[derive(Default)]
pub(crate) struct Decompressions {
    regions: Vec<DecompressRegion>,
    undo: Vec<UnfilterChunk>,
}

/// Chunks one undo dispatch takes at most: the least group count on y every device allows.
const UNFILTER_CHUNKS: usize = 65_535;

/// Where [`Decompressions::record`] puts its tables in its block.
struct Tables {
    /// The count of each run of regions one decompression takes, which follow the regions.
    runs: Vec<u32>,
    undo_at: u64,
    roots_at: u64,
    bytes: u64,
}

impl Decompressions {
    /// Adds blob `b`, or its chunk `chunk`, whose stored bytes start at `stored`: one region
    /// per chunk, decompressing to `decompressed`, and for a filtered blob one undo per chunk
    /// from there into `dst`. Without a filter `decompressed` is `dst`.
    pub(crate) fn add(
        &mut self,
        a: &Archive,
        b: &Blob,
        chunk: Option<u32>,
        stored: u64,
        decompressed: u64,
        dst: u64,
    ) {
        let chunks = a.chunks(b);
        let filter = b.filter().gpu_fields();
        debug_assert!(filter.is_some() || decompressed == dst);
        let (js, step) = match chunk {
            Some(j) => (j..j + 1, 0),
            None => (0..b.chunk_count.into(), u64::from(b.chunk_raw_len())),
        };
        let mut src = stored;
        for (k, j) in (0u64..).zip(js) {
            let len = b.chunk_len(j);
            let compressed = chunks[j as usize].stored_len;
            self.regions.push(DecompressRegion {
                src,
                dst: decompressed + k * step,
                compressed_bytes: u64::from(compressed),
                decompressed_bytes: u64::from(len),
            });
            src += u64::from(compressed);
            if let Some((block_log2, fields)) = filter {
                self.undo.push(UnfilterChunk {
                    src: ptr(decompressed + k * step),
                    dst: ptr(dst + k * step),
                    len,
                    block_log2,
                    fields,
                });
            }
        }
    }

    /// Adds what `other` holds.
    pub(crate) fn append(&mut self, mut other: Self) {
        self.regions.append(&mut other.regions);
        self.undo.append(&mut other.undo);
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    fn tables(&self, device: &Device) -> Tables {
        let limit = device.caps().limits.max_decompress_regions as usize;
        let runs: Vec<u32> = self.regions.chunks(limit).map(|c| c.len() as u32).collect();
        let undo_at = (size_of_val(self.regions.as_slice()) + size_of_val(runs.as_slice()))
            .next_multiple_of(16) as u64;
        let roots_at = undo_at + size_of_val(self.undo.as_slice()) as u64;
        let roots = self.undo.len().div_ceil(UNFILTER_CHUNKS);
        let bytes = roots_at + (roots * size_of::<UnfilterRoot>()) as u64;
        Tables {
            runs,
            undo_at,
            roots_at,
            bytes,
        }
    }

    /// Bytes of mapped memory [`Decompressions::record`] needs.
    pub(crate) fn bytes(&self, device: &Device) -> u64 {
        self.tables(device).bytes
    }

    /// Writes the tables into `tables`, mapped memory of at least [`Decompressions::bytes`]
    /// that stays until the work has run, and records the decompressions, then the undos with
    /// `unfilter`, into `list`. Work that reads what they write waits on the list's submission.
    pub(crate) fn record(
        &self,
        device: &Device,
        list: &mut CommandList<'_>,
        unfilter: &ComputePipeline,
        tables: &Block,
    ) {
        let t = self.tables(device);
        let at = tables.gpu();
        let roots: Vec<UnfilterRoot> = (0..self.undo.len().div_ceil(UNFILTER_CHUNKS) as u64)
            .map(|k| UnfilterRoot {
                chunks: ptr(at
                    + t.undo_at
                    + k * (UNFILTER_CHUNKS * size_of::<UnfilterChunk>()) as u64),
                _pad: 0,
            })
            .collect();
        let runs_at = size_of_val(self.regions.as_slice()) as u64;
        let wrote = tables.write_mapped(0, bytemuck::cast_slice(&self.regions))
            && tables.write_mapped(runs_at, bytemuck::cast_slice(&t.runs))
            && tables.write_mapped(t.undo_at, bytemuck::cast_slice(&self.undo))
            && tables.write_mapped(t.roots_at, bytemuck::cast_slice(&roots));
        assert!(wrote, "mapped memory of the decompression tables");
        let limit = u64::from(device.caps().limits.max_decompress_regions);
        let run = limit * size_of::<DecompressRegion>() as u64;
        list.label("decompress");
        for (k, &n) in (0..).zip(&t.runs) {
            list.decompress(ptr(at + k * run), ptr(at + runs_at + 4 * k), n);
        }
        if !self.undo.is_empty() {
            list.label("unfilter");
            list.barrier(Stages::DECOMPRESS, Stages::COMPUTE, Hazards::empty());
        }
        for (k, chunks) in (0..).zip(self.undo.chunks(UNFILTER_CHUNKS)) {
            let root: GpuPtr<UnfilterRoot> =
                ptr(at + t.roots_at + k * size_of::<UnfilterRoot>() as u64);
            let groups = [orr_pack::GDEFLATE_PAGE / 1024, chunks.len() as u32, 1];
            list.dispatch(unfilter, root, groups);
        }
    }
}

/// A device address in memory a decompression holds until it has run.
fn ptr<T>(at: u64) -> GpuPtr<T> {
    // SAFETY: callers name addresses in their tables, stored bytes, scratch or destinations,
    // which they hold until the work has run.
    unsafe { GpuPtr::from_address(GpuAddress(at)) }
}

/// What [`read_stored_into`] hands the stored bytes to: where they start in its `dst`, and
/// the bytes themselves there.
pub(crate) type StoredAt = Box<dyn FnOnce(Result<(u64, &[u8])>) + Send>;

/// Bytes of mapped memory [`read_stored_into`] needs for blob `b` or chunk `chunk`.
pub(crate) fn stored_room(src: &BlobSource, b: &Blob, chunk: Option<u32>) -> u64 {
    u64::from(src.archive.stored_range(b, chunk).len)
}

/// Reads the stored bytes of blob `b`, or of its chunk `chunk`, into `dst` for the GPU to
/// decode, and hands them and where they start in `dst` to `then` in a job on `queue`. `dst`
/// is mapped memory of at least [`stored_room`] bytes, which nothing else uses until `then`
/// returns; the read goes straight into it where it can, else through a read buffer. A read
/// error goes to `then` on the thread that saw it. Without a loading side `then` is not
/// called.
pub(crate) fn read_stored_into(
    src: &BlobSource,
    b: Blob,
    chunk: Option<u32>,
    dst: Block,
    queue: Queue,
    then: StoredAt,
) {
    let range = src.archive.stored_range(&b, chunk);
    assert!(
        u64::from(range.len) <= dst.size(),
        "a read outside its slot"
    );
    let at = dst.cpu().expect("mapped staging");
    let straight = src.archive.stored(&b, chunk).is_none()
        && at.is_multiple_of(SECTOR)
        && src
            .file
            .as_ref()
            .is_some_and(|f| dst.own_pages() || f.reads.reads_into_driver_mappings());
    if !straight {
        read_stored(
            src,
            b,
            chunk,
            queue,
            Box::new(move |stored| {
                then(stored.map(|s| {
                    // SAFETY: the caller gives this load the first `range.len` bytes of `dst`,
                    // which hold the stored bytes.
                    let out = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, s.len()) };
                    out.copy_from_slice(s);
                    (0, &*out)
                }));
                drop(dst);
            }),
        );
        return;
    }
    let Some(loading) = src.loading.upgrade() else {
        return;
    };
    let stored_len = match chunk {
        Some(i) => src.archive.chunks(&b)[i as usize].stored_len,
        None => b.stored_len,
    };
    let skip = u64::from(range.skip);
    let ptr = NonNull::new(at as *mut u8).expect("a mapping");
    // SAFETY: `at` is at a sector boundary and holds `range.len` bytes, which only this read
    // uses until `then` returns.
    let buf = unsafe { AlignedBuf::borrowed(ptr, range.len as usize, dst) };
    let file = Arc::clone(&src.file.as_ref().expect("file archive").reads);
    read_file(
        &loading,
        src.ring,
        file,
        range.offset,
        range.len as usize,
        Some(buf),
        queue,
        move |r| match r {
            Err(e) => then(Err(e)),
            Ok(buf) => {
                let at = range.offset + skip;
                let stored = part_read(buf.as_slice(), range.offset, at, stored_len);
                then(stored.map(|s| (skip, s)));
            }
        },
    );
}

/// Reads the `len` stored bytes of blob `b` or chunk `chunk`, which need no decode, straight
/// into `dst`, mapped at a sector, on the ring or a worker, as [`read_into`] does.
fn read_straight(
    src: &BlobSource,
    b: Blob,
    chunk: Option<u32>,
    dst: Block,
    len: usize,
    queue: Queue,
    then: Decoded,
) {
    let Some(loading) = src.loading.upgrade() else {
        return;
    };
    let range = src.archive.stored_range(&b, chunk);
    debug_assert_eq!(range.skip, 0, "such chunks start on a page");
    let at = NonNull::new(dst.cpu().expect("mapped staging") as *mut u8).expect("a mapping");
    // SAFETY: `at` is at a sector boundary and holds `range.len` bytes, the decoded length
    // rounded up to a sector, which only this read uses until `then` returns.
    let buf = unsafe { AlignedBuf::borrowed(at, range.len as usize, dst) };
    let file = Arc::clone(&src.file.as_ref().expect("file archive").reads);
    read_file(
        &loading,
        src.ring,
        file,
        range.offset,
        len,
        Some(buf),
        queue,
        move |r| match r {
            Err(e) => then(Err(e), 0),
            Ok(buf) if buf.len() < len => then(
                Err(orr_pack::Error::Truncated {
                    need: range.offset + len as u64,
                    have: range.offset + buf.len() as u64,
                }
                .into()),
                0,
            ),
            Ok(buf) => then(Ok(buf.as_slice()), len as u64),
        },
    );
}

/// Reads and decodes blob `b`, or its chunk `chunk`, for the CPU, and hands the decoded bytes
/// to `then` in a job on `queue`. A read error goes to `then` on the thread that saw it.
/// Without a loading side `then` is not called.
pub(crate) fn read_decoded(
    src: &BlobSource,
    b: Blob,
    chunk: Option<u32>,
    queue: Queue,
    then: impl FnOnce(Result<&[u8]>) + Send + 'static,
) {
    if b.codec() != Codec::MetalIo {
        let a = Arc::clone(&src.archive);
        read_stored(
            src,
            b,
            chunk,
            queue,
            Box::new(move |stored| match stored {
                Ok(s) => decoded(&a, &b, chunk, s, then),
                Err(e) => then(Err(e)),
            }),
        );
        return;
    }
    let len = chunk.map_or(b.raw_len, |i| b.chunk_len(i)) as usize;
    let mut buf = vec![0u8; len];
    let dst = NonNull::from(buf.as_mut_slice()).cast::<u8>();
    let mut loads = FileLoads::default();
    loads.add(src, &b, chunk, dst, queue, move |r| {
        then(r.map(|()| &buf[..]));
    });
    // SAFETY: `buf` holds the decoded length and moves into the callback, which runs once the
    // load has landed; moving a `Vec` keeps its heap buffer where it is.
    unsafe { loads.start() };
}

/// Loads of [`Codec::MetalIo`] blobs to memory the CPU maps, which Metal gets in one request for
/// each archive.
#[derive(Default)]
pub(crate) struct FileLoads(Vec<(Arc<Archive>, Vec<MetalIoLoad>)>);

impl FileLoads {
    /// Adds the load of blob `b`, or of its chunk `chunk`, into `dst`, which calls `then` in a
    /// job on `queue`. Without a loading side `then` is not called.
    fn add(
        &mut self,
        src: &BlobSource,
        b: &Blob,
        chunk: Option<u32>,
        dst: NonNull<u8>,
        queue: Queue,
        then: impl FnOnce(Result<()>) + Send + 'static,
    ) {
        let loading = Weak::clone(&src.loading);
        let done = Box::new(move |r: std::io::Result<()>| {
            if let Some(l) = loading.upgrade() {
                l.queue(queue, move || then(r.map_err(Error::from)));
            }
        });
        let load = src.archive.metal_io_load(b, chunk, dst, done);
        match (self.0.iter_mut()).find(|(a, _)| Arc::ptr_eq(a, &src.archive)) {
            Some((_, loads)) => loads.push(load),
            None => self.0.push((Arc::clone(&src.archive), vec![load])),
        }
    }

    /// Starts them.
    ///
    /// # Safety
    ///
    /// Each `dst` must hold the decoded length, written by nothing else until its `then` is
    /// called.
    pub(crate) unsafe fn start(self) {
        for (archive, loads) in self.0 {
            // SAFETY: the caller's contract.
            unsafe { archive.load_metal_io(loads) };
        }
    }
}

/// Bytes a worker decodes into, kept between uses.
pub(crate) type Scratch = std::cell::RefCell<Vec<u8>>;

thread_local! {
    static BLOB: Scratch = const { Scratch::new(Vec::new()) };
}

/// Hands `f` `len` bytes to decode into, whatever they hold: the calling worker's `scratch` up to
/// the default chunk length, which no mesh page is over, and bytes of their own for a longer
/// decode, such as a whole mount blob, which the worker would keep past the load.
pub(crate) fn with_scratch<T>(
    scratch: &'static std::thread::LocalKey<Scratch>,
    len: usize,
    f: impl FnOnce(&mut [u8]) -> T,
) -> T {
    if len > orr_pack::DEFAULT_CHUNK as usize {
        return f(&mut vec![0; len]);
    }
    scratch.with_borrow_mut(|s| {
        if s.is_empty() {
            *s = vec![0; orr_pack::DEFAULT_CHUNK as usize];
        }
        f(&mut s[..len])
    })
}

/// Decodes blob `b`, or its chunk `chunk`, from its stored bytes into the calling worker's
/// scratch and hands the decoded bytes to `then`, for decoded bytes the CPU reads.
pub(crate) fn decoded<R>(
    archive: &Archive,
    b: &Blob,
    chunk: Option<u32>,
    stored: &[u8],
    then: impl FnOnce(Result<&[u8]>) -> R,
) -> R {
    let len = chunk.map_or(b.raw_len, |i| b.chunk_len(i));
    with_scratch(&BLOB, len as usize, |s| {
        let r = archive.decode(b, chunk, stored, s);
        then(r.map(|()| &s[..]).map_err(Error::from))
    })
}

/// The helper thread, stopped and joined when this drops: as the loading thread ends, by
/// `Msg::Stop` or a panic, or when it fails to start.
struct Helper {
    loading: Arc<Loading>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Helper {
    fn drop(&mut self) {
        self.loading.stop_helper();
        if let Some(t) = self.thread.take() {
            // It sends what it panics with.
            let _ = t.join();
        }
    }
}

/// Starts the loading thread, which handles IO completions, messages and resumable work until
/// `Msg::Stop`, and the helper thread, which it joins before it ends.
pub(crate) fn spawn(loading: &Arc<Loading>, device: &Device) -> std::io::Result<JoinHandle<()>> {
    let l = Arc::clone(loading);
    let thread = std::thread::Builder::new()
        .name("orr loading help".into())
        .spawn(move || {
            orr_gpu::name_thread!("orr loading help");
            if let Err(panic) = catch_unwind(AssertUnwindSafe(|| l.run_helper())) {
                l.send(Msg::Panicked(panic));
            }
        })?;
    let helper = Helper {
        loading: Arc::clone(loading),
        thread: Some(thread),
    };
    let (l, d) = (Arc::clone(loading), device.clone());
    std::thread::Builder::new()
        .name("orr loading".into())
        .spawn(move || {
            let _helper = helper;
            run(&l, &d);
        })
}

fn run(loading: &Arc<Loading>, device: &Device) {
    orr_gpu::name_thread!("orr loading");
    let mut ring = if loading.positioned {
        None
    } else {
        Ring::native(&loading.buffers)
    };
    let arena = format!(
        "a read arena of {} bytes{}",
        loading.buffers.bytes(),
        match loading.imported() {
            Ok(Some(_)) => " the GPU imports".into(),
            Ok(None) => String::new(),
            Err(e) => format!(" the GPU could not import: {e}"),
        }
    );
    match &ring {
        Some(r) => log::info!(
            "archive reads on the system's ring into {arena}, {} bytes of it registered",
            r.registered_bytes()
        ),
        None => log::info!("archive reads on workers into {arena}"),
    }
    // Stream tasks finish in the order they were sent, each once its own reads and those of
    // the tasks before it have ended: a tile's unbind then submits before a later task binds
    // it again, and batches reach the render thread in the order their CLAS pool work runs.
    let mut streams: VecDeque<Arc<StreamTask>> = VecDeque::new();
    // Mount builds and batches of finer cuts each run one at a time, so a cut does not wait out
    // a mount's build. Mounts' batches of staged copies complete in the order they were
    // submitted, on one queue, each then freeing its staging.
    let waker = Waker::from(Arc::clone(&loading.wake));
    let (mut mounts, mut cuts, mut copies) = (Lane::default(), Lane::default(), Lane::default());
    // Stream tasks' batches, whose staging goes back once their GPU work has completed, whether or
    // not a frame begins.
    let mut batches = Lane::default();
    // Finer cuts to build once the lane is free.
    let mut unbuilt: VecDeque<CutTask> = VecDeque::new();
    // Mount reads waiting for room in the in-flight limit, in the order they came.
    let mut reads = VecDeque::new();
    // Mounts still placing, whose staged copies submit in batches.
    let mut placing: Vec<Arc<MountTask>> = Vec::new();
    loop {
        let msgs: Vec<Msg> = loading.inbox.lock().unwrap().drain(..).collect();
        let idle = msgs.is_empty();
        for msg in msgs {
            match msg {
                Msg::Stop => return,
                // The load it ran never ends, nor do those after it, so the frames hear of it.
                Msg::Panicked(panic) => resume_unwind(panic),
                Msg::Mount(task, source) => {
                    let _zone = orr_gpu::zone!("start mount");
                    placing.push(Arc::clone(&task));
                    start(loading, ring.is_some(), task, source);
                }
                Msg::MountRead(bytes, read) => reads.push_back((bytes, read)),
                Msg::Read(read) => match &mut ring {
                    Some(ring) => ring.push(read),
                    None => unreachable!("reads go to the ring only when there is one"),
                },
                Msg::Done(task) => {
                    let _zone = orr_gpu::zone!("finish mount");
                    placing.retain(|t| !Arc::ptr_eq(t, &task));
                    copies.items.extend(submit_staged(device, &task));
                    mounts.items.push_back(finish(loading, device, task));
                }
                Msg::Stream(task) => {
                    let _zone = orr_gpu::zone!("start stream");
                    stream::start(loading, &task);
                    streams.push_back(task);
                }
                Msg::StreamDone => {
                    while let Some(task) = streams.pop_front_if(|t| t.read()) {
                        let _zone = orr_gpu::zone!("finish stream");
                        batches.items.extend(stream::finish(loading, device, &task));
                    }
                }
                Msg::Cut(task) => unbuilt.push_back(task),
                Msg::Edit(task) => edit::start(&task),
                Msg::EditDone(task) => edit::finish(loading, device, &task),
            }
        }
        copies.advance(&waker);
        loading
            .in_flight
            .start_mounts(&mut reads, |bytes, read| read.start(loading, bytes));
        // A mount submits its staged copies once they reach a batch, and every mount holding
        // staged bytes does while reads wait for room and no batch is in flight to free some.
        let all = !reads.is_empty() && copies.items.is_empty();
        for task in placing.iter().filter(|t| t.batch_due(all)) {
            copies.items.extend(submit_staged(device, task));
        }
        copies.advance(&waker);
        mounts.advance(&waker);
        cuts.advance(&waker);
        batches.advance(&waker);
        while cuts.items.is_empty() && !unbuilt.is_empty() {
            let batch = stream::next_cuts(&mut unbuilt);
            cuts.items
                .push_back(stream::build_cuts(loading, device, batch));
            cuts.advance(&waker);
        }
        if let Some(r) = &mut ring {
            r.pump();
        }
        let waits = idle && loading.inbox.lock().unwrap().is_empty();
        {
            let mut status = loading.status.lock().unwrap();
            *status = Status {
                rounds: status.rounds + 1,
                at: Some(Instant::now()),
                waiting: waits,
                streams: streams.len(),
                placing: placing.len(),
                reads: reads.len(),
                mounts: mounts.status(),
                cuts: (cuts.items.len() + unbuilt.len(), cuts.status().1),
                copies: copies.status(),
                batches: batches.status(),
            };
        }
        orr_gpu::plot!("orr loading streams", streams.len() as f64);
        orr_gpu::plot!("orr loading mount reads", reads.len() as f64);
        if waits {
            let limit = ([&mounts, &cuts, &copies, &batches].into_iter())
                .filter_map(|lane| lane.until.map(|u| u.limit))
                .min();
            let timeout = limit.map(|l| l.saturating_duration_since(Instant::now()));
            let _zone = orr_gpu::zone!("loading idle");
            loading.wake.wait(ring.as_ref(), timeout);
            // A round that then stalls reports as running, not as waiting.
            loading.status.lock().unwrap().waiting = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_worker_keeps_no_more_than_a_chunk_of_what_it_decoded_into() {
        let chunk = orr_pack::DEFAULT_CHUNK as usize;
        for len in [1, chunk, 9 * chunk] {
            assert_eq!(with_scratch(&BLOB, len, |s| s.len()), len);
            assert_eq!(BLOB.with_borrow(Vec::capacity), chunk);
        }
    }

    #[test]
    fn a_result_job_finishes_with_no_workers_and_after_a_stop() {
        let loading = Loading::new(true, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).unwrap();
        loading.stop_workers();
        let first = loading.spawn_result(|| 1);
        let second = loading.spawn_result(|| 2);
        assert!(!first.started() && !first.finished());
        assert_eq!(first.take(), None);
        second.wait(&loading);
        assert!(first.finished() && second.finished());
        assert_eq!(second.take(), Some(Ok(2)));
        assert_eq!(second.take(), None);
        assert!(second.finished());
        second.wait(&loading);
        assert_eq!(first.take(), Some(Ok(1)));
    }

    #[test]
    fn a_panicking_job_reports_it_and_leaves_its_worker_running() {
        let loading =
            Arc::new(Loading::new(true, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).unwrap());
        let worker = {
            let l = Arc::clone(&loading);
            std::thread::spawn(move || l.run_worker())
        };
        let panicked = loading.spawn_result(|| -> u32 { panic!("kernel {}", 7) });
        panicked.wait(&loading);
        assert_eq!(panicked.take(), Some(Err("kernel 7".to_owned())));
        let next = loading.spawn_result(|| 3);
        next.wait(&loading);
        assert_eq!(next.take(), Some(Ok(3)));
        loading.stop_workers();
        worker.join().unwrap();
    }

    #[test]
    fn waiting_for_a_job_on_a_worker_returns_when_it_finishes() {
        let loading =
            Arc::new(Loading::new(true, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).unwrap());
        let worker = {
            let l = Arc::clone(&loading);
            std::thread::spawn(move || l.run_worker())
        };
        let job = loading.spawn_result(|| {
            std::thread::sleep(Duration::from_millis(50));
            4
        });
        while !job.started() {
            std::thread::yield_now();
        }
        job.wait(&loading);
        assert_eq!(job.take(), Some(Ok(4)));
        loading.stop_workers();
        worker.join().unwrap();
    }

    #[test]
    fn idle_jobs_leave_a_worker_free() {
        let loading =
            Arc::new(Loading::new(true, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).unwrap());
        let workers = [(); 2].map(|()| {
            let l = Arc::clone(&loading);
            std::thread::spawn(move || l.run_worker())
        });
        while loading.jobs.lock().unwrap().workers < 2 {
            std::thread::yield_now();
        }
        let (open, gate) = std::sync::mpsc::channel::<()>();
        let gate = Arc::new(Mutex::new(gate));
        let idle = [(); 2].map(|()| {
            let gate = Arc::clone(&gate);
            loading.spawn_result_at(Urgency::Idle, move || gate.lock().unwrap().recv().unwrap())
        });
        while !idle[0].started() {
            std::thread::yield_now();
        }
        let (ran, runs) = std::sync::mpsc::channel();
        loading.spawn(move || ran.send(()).unwrap());
        runs.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(!idle[1].started());
        for job in &idle {
            open.send(()).unwrap();
            while !job.finished() {
                std::thread::yield_now();
            }
        }
        loading.stop_workers();
        for w in workers {
            w.join().unwrap();
        }
    }

    #[test]
    fn loads_do_not_wait_for_compiles_on_every_lent_thread() {
        // Threads in `run_worker`, then a pool's in `run_one`.
        for lend in [Loading::run_worker, |l: &Loading| assert!(l.run_one())] {
            let loading = Arc::new(
                Loading::new(true, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).unwrap(),
            );
            let (open, gate) = std::sync::mpsc::channel::<()>();
            let gate = Arc::new(Mutex::new(gate));
            let compiles = [Urgency::Needed, Urgency::Useful].map(|urgency| {
                let gate = Arc::clone(&gate);
                loading.spawn_result_at(urgency, move || gate.lock().unwrap().recv().unwrap())
            });
            let mut threads = Vec::from_fn(2, |_| {
                let l = Arc::clone(&loading);
                std::thread::spawn(move || lend(&l))
            });
            while !compiles.iter().all(JobResult::started) {
                std::thread::yield_now();
            }
            let l = Arc::clone(&loading);
            threads.push(std::thread::spawn(move || l.run_helper()));
            let (ran, runs) = std::sync::mpsc::channel();
            for queue in Queue::LOADS {
                let ran = ran.clone();
                loading.queue(queue, move || ran.send(()).unwrap());
                runs.recv_timeout(Duration::from_secs(10)).unwrap();
            }
            for _ in &compiles {
                open.send(()).unwrap();
            }
            loading.stop_workers();
            loading.stop_helper();
            for t in threads {
                t.join().unwrap();
            }
        }
    }

    /// The other worker takes the idle jobs of one that a panic ended.
    #[test]
    fn a_panic_in_an_idle_job_leaves_the_rest_to_run() {
        let loading =
            Arc::new(Loading::new(true, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).unwrap());
        let workers = [(); 2].map(|()| {
            let l = Arc::clone(&loading);
            std::thread::spawn(move || l.run_worker())
        });
        while loading.jobs.lock().unwrap().workers < 2 {
            std::thread::yield_now();
        }
        loading.queue(Queue::Idle, || panic!("on purpose"));
        let (ran, runs) = std::sync::mpsc::channel();
        loading.queue(Queue::Idle, move || ran.send(()).unwrap());
        runs.recv_timeout(Duration::from_secs(10)).unwrap();
        loading.stop_workers();
        let panicked = workers.map(|w| w.join().is_err());
        assert_ne!(panicked[0], panicked[1]);
    }

    #[test]
    fn dropping_the_handle_cancels_a_queued_job() {
        let loading = Loading::new(true, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).unwrap();
        let ran = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ran);
        drop(loading.spawn_result(move || flag.store(true, Ordering::Relaxed)));
        assert!(loading.run_one());
        assert!(!ran.load(Ordering::Relaxed));
    }

    #[test]
    fn a_raised_job_runs_ahead_of_mounts_and_once() {
        let loading = Loading::new(true, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).unwrap();
        loading.stop_workers();
        let mounted = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&mounted);
        loading.queue(Queue::Mount, move || flag.store(true, Ordering::Relaxed));
        let runs = Arc::new(AtomicU64::new(0));
        let count = Arc::clone(&runs);
        let job =
            loading.spawn_result_at(Urgency::Idle, move || count.fetch_add(1, Ordering::Relaxed));
        // Where it stands, behind the mount, a wait for it as needed would not reach it.
        job.raise(&loading, Urgency::Needed);
        job.wait_at(&loading, Urgency::Needed);
        assert_eq!(job.take(), Some(Ok(0)));
        assert!(!mounted.load(Ordering::Relaxed));
        // Its place in the idle queue is still there and does nothing.
        while loading.run_one() {}
        assert!(mounted.load(Ordering::Relaxed));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    }
}
