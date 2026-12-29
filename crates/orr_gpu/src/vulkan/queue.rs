//! Queues, timelines, submits and the command-list resources each queue recycles.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use lye::vk;
use lye::vk::TaggedStructure as _;

use super::command::{CommandList, Discard, Finished, PassRecord, Work};
use super::debug::name_object;
use super::device::{Device, Shared};
use super::garbage::{After, MAX_TIMELINES};
use super::swapchain::SwapchainFrame;
use crate::clusters::Clusters;
use crate::steps::{Backlog, Issued};
use crate::sync::latest;
use crate::{Error, PassResult, PipelineStats, QueueKind, TimelinePoint};

/// The queries of one query pool; a list that needs more takes another pool.
const POOL_QUERIES: u32 = 512;

/// The stages that may write an acquired swapchain image; the acquire wait blocks them.
pub(super) const SWAPCHAIN_WRITE_STAGES: vk::PipelineStageFlags2 =
    vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
            | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw()
            | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw(),
    );

/// A queue's timeline semaphore, the last value given to a submit and how far their signals
/// have been handed to the driver.
pub(super) struct Timeline {
    pub(super) semaphore: vk::Semaphore,
    pub(super) submitted: AtomicU64,
    pub(super) issued: Issued,
}

/// The pool, buffer and query pools one command list records with. Each list owns its pool,
/// so recording and ending on different threads needs no pool lock.
pub(crate) struct ListResources {
    pool: vk::CommandPool,
    /// The one recording: the last begun of `cmds`.
    pub(super) cmd: vk::CommandBuffer,
    /// The buffers the pool has made, of which a list uses one more than it has splits.
    cmds: Vec<vk::CommandBuffer>,
    /// Two per pass; on queues with timestamps.
    pub(super) timestamps: Option<Queries>,
    /// One per pass, and one more per split in it; on graphics and compute queues.
    pub(super) stats: Option<Queries>,
    /// Compacted sizes of classic acceleration structures; on graphics and compute queues.
    pub(super) compacted: Option<Queries>,
}

/// Queries of one kind, numbered from 0 across as many pools as the lists that recorded with
/// them needed. The pools stay with the list's resources, so a list that records as many
/// again creates none.
pub(crate) struct Queries {
    ty: vk::QueryType,
    statistics: vk::QueryPipelineStatisticFlags,
    pools: Vec<vk::QueryPool>,
    /// The leading pools reset since the resources began recording; the rest may hold an
    /// earlier recording's queries.
    ready: usize,
}

impl Queries {
    fn new(ty: vk::QueryType, statistics: vk::QueryPipelineStatisticFlags) -> Self {
        Self {
            ty,
            statistics,
            pools: Vec::new(),
            ready: 0,
        }
    }

    /// The pool and index in it of query `index`, after creating and resetting the pools up to
    /// it. Panics when the device cannot create a pool.
    pub(super) fn slot(&mut self, d: &lye::Device, index: u32) -> (vk::QueryPool, u32) {
        let pool = (index / POOL_QUERIES) as usize;
        while self.ready <= pool {
            if self.ready == self.pools.len() {
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(self.ty)
                    .query_count(POOL_QUERIES)
                    .pipeline_statistics(self.statistics);
                // SAFETY: valid create info for this device.
                let created = unsafe { d.create_query_pool(&info, None) }
                    .unwrap_or_else(|e| panic!("vkCreateQueryPool: {e}"));
                self.pools.push(created);
            }
            // SAFETY: the pool is idle: the submit that last used it completed, and this
            // recording has not used it yet.
            unsafe { d.reset_query_pool(self.pools[self.ready], 0, POOL_QUERIES) };
            self.ready += 1;
        }
        self.at(index)
    }

    /// The pool and index in it of query `index`, which [`Self::slot`] made.
    fn at(&self, index: u32) -> (vk::QueryPool, u32) {
        (
            self.pools[(index / POOL_QUERIES) as usize],
            index % POOL_QUERIES,
        )
    }

    /// Results of queries `0..out.len()`, which a completed submit wrote.
    fn read(&self, d: &lye::Device, out: &mut [u64]) {
        for (pool, chunk) in self.pools.iter().zip(out.chunks_mut(POOL_QUERIES as usize)) {
            // SAFETY: every query in range was written by the completed submit.
            let _ =
                unsafe { d.get_query_pool_results(*pool, 0, chunk, vk::QueryResultFlags::TYPE_64) };
        }
    }

    /// Before the resources record again: [`Self::slot`] resets each pool as a recording first
    /// reaches it.
    fn begin(&mut self) {
        self.ready = 0;
    }

    fn destroy(self, d: &lye::Device) {
        for pool in self.pools {
            // SAFETY: the pool is idle and owned by these resources alone.
            unsafe { d.destroy_query_pool(pool, None) };
        }
    }
}

/// Lists for the driver, on the submitting thread or the step thread.
struct Submit {
    finished: Vec<Finished>,
    /// What the lists run, in order.
    work: Vec<Work>,
    wait: Vec<TimelinePoint>,
    /// A semaphore the submit waits before it writes swapchain images, and one it signals for
    /// the present.
    binary: Option<(vk::Semaphore, vk::Semaphore)>,
}

struct Pending {
    value: u64,
    res: ListResources,
    passes: Vec<PassRecord>,
}

#[derive(Default)]
struct Pools {
    free: Vec<ListResources>,
    pending: VecDeque<Pending>,
}

/// One device queue with its own timeline.
pub struct Queue {
    pub(crate) kind: QueueKind,
    pub(super) family: u32,
    /// Locked, after `submit_lock`, for every use of the queue, which other kinds can share.
    raw: Arc<Mutex<vk::Queue>>,
    /// Held for every submit, so timeline values are taken in order; before `submit_lock`.
    backlog: Mutex<Backlog>,
    /// The first discards of images in lists that were never submitted, for the next submit.
    lost_discards: Mutex<Vec<Discard>>,
    /// Held for every queue operation. True while the last operation on the timeline is a
    /// sparse bind, which the next submit waits for: binds are not ordered with submits.
    submit_lock: Mutex<bool>,
    pools: Mutex<Pools>,
    /// The family takes sparse binds.
    sparse: bool,
    /// Graphics or compute: heaps bind and pipeline statistics work.
    pub(super) shaders: bool,
    /// Graphics: task, mesh and pixel statistics.
    pub(super) graphics: bool,
    /// Valid timestamp bits; 0 when the family has no timestamps.
    timestamp_mask: u64,
    pub(super) shared: Arc<Shared>,
    pub(super) clusters: Arc<Clusters>,
}

impl Queue {
    pub(crate) fn new(
        shared: Arc<Shared>,
        clusters: Arc<Clusters>,
        kind: QueueKind,
        family: u32,
        raw: Arc<Mutex<vk::Queue>>,
        props: &vk::QueueFamilyProperties,
    ) -> Queue {
        let flags = props.queue_flags;
        let mask = match props.timestamp_valid_bits {
            0 => 0,
            64 => u64::MAX,
            b => (1u64 << b) - 1,
        };
        Queue {
            kind,
            family,
            raw,
            backlog: Mutex::default(),
            lost_discards: Mutex::default(),
            submit_lock: Mutex::new(false),
            pools: Mutex::default(),
            sparse: flags.contains(vk::QueueFlags::SPARSE_BINDING),
            shaders: flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
            graphics: flags.contains(vk::QueueFlags::GRAPHICS),
            timestamp_mask: mask,
            shared,
            clusters,
        }
    }

    #[cfg(feature = "nsight-perf")]
    pub(super) fn kind(&self) -> QueueKind {
        self.kind
    }

    #[cfg(feature = "nsight-perf")]
    pub(super) fn raw(&self) -> vk::Queue {
        *self.raw.lock().unwrap()
    }

    /// The point everything submitted to this queue so far signals.
    #[cfg(feature = "nsight-perf")]
    pub(super) fn submitted_point(&self) -> TimelinePoint {
        self.point(self.timeline().submitted.load(Ordering::Acquire))
    }

    /// Held around every call that uses the raw queue, which no other kind shares on the devices
    /// that have counters.
    #[cfg(feature = "nsight-perf")]
    pub(super) fn lock_submits(&self) -> MutexGuard<'_, bool> {
        self.submit_lock.lock().unwrap()
    }

    fn timeline(&self) -> &Timeline {
        self.shared.timeline(self.kind.index() as u32)
    }

    pub(crate) fn issued(&self) -> &Issued {
        &self.timeline().issued
    }

    /// Locks the queue for an operation that is not a submit, once the submits so far are with
    /// the driver.
    fn lock_after_submits(&self) -> (MutexGuard<'_, Backlog>, MutexGuard<'_, bool>) {
        let backlog = self.backlog.lock().unwrap();
        self.issued()
            .wait(self.timeline().submitted.load(Ordering::Acquire));
        (backlog, self.submit_lock.lock().unwrap())
    }

    fn stat_flags(&self) -> vk::QueryPipelineStatisticFlags {
        use vk::QueryPipelineStatisticFlags as F;
        let mut flags = F::COMPUTE_SHADER_INVOCATIONS;
        if self.graphics {
            flags |= F::FRAGMENT_SHADER_INVOCATIONS;
            if self.shared.mesh_queries {
                flags |= F::TASK_SHADER_INVOCATIONS_EXT | F::MESH_SHADER_INVOCATIONS_EXT;
            }
        }
        flags
    }

    fn create_resources(&self) -> Result<ListResources, Error> {
        let d = &self.shared.device;
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(self.family);
        // SAFETY: valid create info for this device.
        let pool = unsafe { d.create_command_pool(&info, None) }
            .map_err(Error::vk("vkCreateCommandPool"))?;
        let none = vk::QueryPipelineStatisticFlags::empty();
        let timestamps =
            (self.timestamp_mask != 0).then(|| Queries::new(vk::QueryType::TIMESTAMP, none));
        let stats = self
            .shaders
            .then(|| Queries::new(vk::QueryType::PIPELINE_STATISTICS, self.stat_flags()));
        let compacted = self.shaders.then(|| {
            Queries::new(
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                none,
            )
        });
        Ok(ListResources {
            pool,
            cmd: vk::CommandBuffer::null(),
            cmds: Vec::new(),
            timestamps,
            stats,
            compacted,
        })
    }

    /// Frees the lists of submits up to `completed`, storing their passes' results and sending
    /// them to the profiler, and returns the pools still locked.
    fn retire(&self, completed: u64) -> MutexGuard<'_, Pools> {
        let mut pools = self.pools.lock().unwrap();
        // A counter frame's submits stay pending until it decides their counters.
        #[cfg(feature = "nsight-perf")]
        let completed = self
            .shared
            .perf
            .iter()
            .flat_map(|_| &pools.pending)
            .filter(|p| {
                p.passes
                    .iter()
                    .any(|r| r.counters.as_ref().is_some_and(|c| c.slot.get().is_none()))
            })
            .map(|p| p.value - 1)
            .fold(completed, u64::min);
        while pools.pending.front().is_some_and(|p| p.value <= completed) {
            let p = pools.pending.pop_front().unwrap();
            if !p.passes.is_empty() {
                let _zone = crate::zone!("read pass results");
                let results = self.read_passes(&p.res, &p.passes);
                self.shared.gpu_zones.passes(self.kind, &results);
                self.shared.store_results(self.point(p.value), results);
            }
            pools.free.push(p.res);
        }
        pools
    }

    fn destroy_resources(&self, r: ListResources) {
        let d = &self.shared.device;
        // SAFETY: the resources are idle and owned by this queue alone.
        unsafe { d.destroy_command_pool(r.pool, None) };
        for queries in [r.timestamps, r.stats, r.compacted].into_iter().flatten() {
            queries.destroy(d);
        }
    }

    /// A list recording for this queue. Any thread may record it; send it to the queue's
    /// owner thread to submit.
    pub fn command_list(&self) -> Result<CommandList<'_>, Error> {
        let completed = self.completed();
        let reused = self.retire(completed).free.pop();
        let mut res = match reused {
            Some(r) => r,
            None => self.create_resources()?,
        };
        for queries in [&mut res.timestamps, &mut res.stats, &mut res.compacted]
            .into_iter()
            .flatten()
        {
            queries.begin();
        }
        // SAFETY: the resources are idle (their last submit completed) and owned by this list.
        let begun = unsafe {
            self.shared
                .device
                .reset_command_pool(res.pool, vk::CommandPoolResetFlags::empty())
        }
        .map_err(Error::vk("vkResetCommandPool"))
        .and_then(|()| self.begin_buffer(&mut res, 0));
        if let Err(e) = begun {
            self.recycle(res);
            return Err(e);
        }
        let timeline = self.kind.index() as u32;
        let seq = self.shared.lists.lock().unwrap().open(timeline, completed);
        Ok(CommandList::new(self, res, seq))
    }

    /// Begins buffer `index` of `res`, one more than its list has begun.
    pub(super) fn begin_buffer(&self, res: &mut ListResources, index: usize) -> Result<(), Error> {
        let d = &self.shared.device;
        if index == res.cmds.len() {
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(res.pool)
                .command_buffer_count(1);
            // SAFETY: the pool is the list's alone.
            let made = unsafe { d.allocate_command_buffers(&alloc) }
                .map_err(Error::vk("vkAllocateCommandBuffers"))?;
            res.cmds.extend(made);
        }
        res.cmd = res.cmds[index];
        // SAFETY: the buffer is new or was reset with its pool.
        unsafe {
            d.begin_command_buffer(
                res.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(Error::vk("vkBeginCommandBuffer"))?;
        if self.shaders {
            self.shared.heaps().bind(&self.shared.heap_fn, res.cmd);
        }
        Ok(())
    }

    /// Returns an unsubmitted list's resources for reuse.
    pub(super) fn recycle(&self, res: ListResources) {
        self.pools.lock().unwrap().free.push(res);
    }

    /// Leaves the first discards of images in a list that is not submitted to the next submit.
    pub(super) fn lose(&self, discards: Vec<Discard>) {
        if !discards.is_empty() {
            self.lost_discards.lock().unwrap().extend(discards);
        }
    }

    fn point(&self, value: u64) -> TimelinePoint {
        TimelinePoint {
            timeline: self.kind.index() as u32,
            value,
        }
    }

    /// Submits `lists` in order after every `wait` point has completed. The returned point
    /// completes when all of them have run. Call from the queue's owner thread.
    ///
    /// Never waits for the GPU: where the build or move of a cluster BLAS needs the CPU part way,
    /// on a device without cluster acceleration structures of its own, another thread takes the
    /// submit from there. What fails there is the point's: [`Queue::wait`] returns it, and
    /// [`Device::failure`] has it once the point has completed.
    pub fn submit(
        &self,
        lists: Vec<CommandList<'_>>,
        wait: &[TimelinePoint],
    ) -> Result<TimelinePoint, Error> {
        self.submit_with(lists, wait, None)
    }

    /// Submits `lists`, which write `frame`'s image, as [`Queue::submit`] does; then `frame`
    /// can be presented. The lists run once `frame` is acquired; the image's contents are
    /// undefined until they write it. Present queue only.
    pub fn submit_present(
        &self,
        lists: Vec<CommandList<'_>>,
        wait: &[TimelinePoint],
        frame: &SwapchainFrame,
    ) -> Result<TimelinePoint, Error> {
        assert_eq!(
            self.kind,
            QueueKind::Present,
            "swapchain frames are submitted on the Present queue"
        );
        assert!(
            !frame.submitted.get(),
            "a swapchain frame is submitted once"
        );
        let mut acquire = self.command_list()?;
        acquire.swapchain_barrier(frame.texture(), true);
        let mut release = self.command_list()?;
        release.swapchain_barrier(frame.texture(), false);
        let mut all = Vec::with_capacity(lists.len() + 2);
        all.push(acquire);
        all.extend(lists);
        all.push(release);
        let point = self.submit_with(all, wait, Some((frame.acquire, frame.present)))?;
        frame.submitted.set(true);
        Ok(point)
    }

    fn submit_with(
        &self,
        mut lists: Vec<CommandList<'_>>,
        wait: &[TimelinePoint],
        binary: Option<(vk::Semaphore, vk::Semaphore)>,
    ) -> Result<TimelinePoint, Error> {
        let _zone = crate::zone!("submit", self.kind.profile_name());
        // Every check comes before the first list is finished: a list that is finished but
        // neither submitted nor released would hold every later free.
        for list in &lists {
            list.assert_submittable(self);
        }
        if let Some(e) = lists.iter_mut().find_map(CommandList::failure) {
            return Err(e);
        }
        let mut first = None;
        if !self.lost_discards.lock().unwrap().is_empty() {
            let list = first.insert(self.command_list()?);
            list.discard_again(std::mem::take(&mut self.lost_discards.lock().unwrap()));
        }
        let mut finished: Vec<Finished> = Vec::with_capacity(lists.len() + 1);
        let mut work = Vec::new();
        for list in first.into_iter().chain(lists) {
            match list.finish() {
                Ok(mut f) => {
                    work.append(&mut f.work);
                    // From here on, so that no queue's next submit discards again what this one
                    // fills, which may wait for the step thread.
                    f.discards.retain(|d| d.general.take());
                    finished.push(f);
                }
                Err(e) => {
                    self.release(finished);
                    return Err(e);
                }
            }
        }
        let submit = Submit {
            finished,
            work,
            wait: latest(wait),
            binary,
        };
        let mut backlog = self.backlog.lock().unwrap();
        // The driver may run queues of several kinds as one, which would wait forever for a
        // signal it is given later, so such a wait is the step thread's too.
        let defer = backlog.busy()
            || submit.work.iter().any(|w| matches!(w, Work::Host(_)))
            || wait.iter().any(|&p| !self.shared.is_issued(p));
        let mut after_bind = (!defer).then(|| self.submit_lock.lock().unwrap());
        // A counter frame closes under the submit lock, so its end waits for every list
        // recorded in it.
        #[cfg(feature = "nsight-perf")]
        if submit
            .finished
            .iter()
            .flat_map(|f| &f.passes)
            .filter_map(|p| p.counters.as_ref())
            .any(|c| c.ranged && !c.open.load(Ordering::Acquire))
        {
            drop((after_bind, backlog));
            self.release(submit.finished);
            panic!("a list recorded in a counter frame was submitted after the frame ended");
        }
        let timeline = self.timeline();
        let point = self.point(timeline.submitted.load(Ordering::Acquire) + 1);
        if let Some(after_bind) = &mut after_bind {
            self.commit(submit, point, after_bind)?;
        } else {
            timeline.submitted.store(point.value, Ordering::Release);
            let job = move |q: &Queue| {
                let mut after_bind = q.submit_lock.lock().unwrap();
                // The point keeps the error.
                let _ = q.commit(submit, point, &mut after_bind);
                q.issued().issue(point.value);
            };
            backlog.send(self, Box::new(job));
            // Counters are ranged by the order of calls on the queue.
            #[cfg(feature = "nsight-perf")]
            if self.shared.perf.is_some() {
                timeline.issued.wait(point.value);
            }
        }
        Ok(point)
    }

    /// Hands `submit` to the driver, running its CPU steps on the way; in submit order. If that
    /// fails once `point` has been given out, the point still completes, without the rest of
    /// the lists, and keeps the error.
    fn commit(
        &self,
        submit: Submit,
        point: TimelinePoint,
        after_bind: &mut bool,
    ) -> Result<(), Error> {
        let Submit {
            mut finished,
            mut work,
            wait,
            binary,
        } = submit;
        for &p in &wait {
            self.shared.wait_issued(p);
        }
        let mut waits: Vec<_> = wait
            .iter()
            .map(|p| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.shared.semaphore(p.timeline))
                    .value(p.value)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .collect();
        let timeline = self.timeline();
        if *after_bind {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(timeline.semaphore)
                    .value(point.value - 1)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let mut signals = vec![
            vk::SemaphoreSubmitInfo::default()
                .semaphore(timeline.semaphore)
                .value(point.value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        ];
        if let Some((acquired, present)) = binary {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(acquired)
                    .stage_mask(SWAPCHAIN_WRITE_STAGES),
            );
            signals.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(present)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        work.reverse();
        let mut run = || -> Result<(), Error> {
            let mut cmds = Vec::new();
            while let Some(next) = work.pop() {
                let step = match next {
                    Work::Commands(cmd) => {
                        cmds.push(vk::CommandBufferSubmitInfo::default().command_buffer(cmd));
                        continue;
                    }
                    Work::Host(step) => step,
                };
                // Alone it would find the GPU done.
                if !cmds.is_empty() {
                    self.run_buffers(&cmds, &waits)?;
                    cmds.clear();
                    waits.clear();
                }
                let mut list = self.command_list()?;
                step(&mut list);
                if let Some(e) = list.failure() {
                    self.issued().fail(point.value, e);
                }
                let mut f = list.finish()?;
                work.extend(f.work.drain(..).rev());
                finished.push(f);
            }
            self.submit_buffers(&cmds, &waits, &signals, vk::Fence::null())
        };
        let run = run();
        if let Err(e) = run {
            self.release(finished);
            if timeline.submitted.load(Ordering::Acquire) >= point.value {
                self.issued().fail(point.value, e.clone());
                self.submit_buffers(&[], &waits, &signals, vk::Fence::null())?;
                *after_bind = false;
            }
            return Err(e);
        }
        *after_bind = false;
        timeline.submitted.fetch_max(point.value, Ordering::AcqRel);
        let marks = finished
            .iter_mut()
            .flat_map(|f| std::mem::take(&mut f.marks))
            .collect();
        self.shared.record_submit(self.kind, point.value, marks);
        self.shared
            .lists
            .lock()
            .unwrap()
            .submitted(finished.iter().map(|f| f.seq), point);
        let mut pools = self.pools.lock().unwrap();
        for f in finished {
            pools.pending.push_back(Pending {
                value: point.value,
                res: f.res,
                passes: f.passes,
            });
        }
        drop(pools);
        timeline.issued.issue(point.value);
        Ok(())
    }

    /// Submits `cmds` alone; the caller holds the submit lock.
    fn submit_buffers(
        &self,
        cmds: &[vk::CommandBufferSubmitInfo<'_>],
        waits: &[vk::SemaphoreSubmitInfo<'_>],
        signals: &[vk::SemaphoreSubmitInfo<'_>],
        fence: vk::Fence,
    ) -> Result<(), Error> {
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(waits)
            .command_buffer_infos(cmds)
            .signal_semaphore_infos(signals);
        // SAFETY: the lock serializes access to the queue; every buffer has ended recording.
        unsafe {
            let raw = self.raw.lock().unwrap();
            self.shared.device.queue_submit2(*raw, &[submit], fence)
        }
        .map_err(|e| self.shared.vk_error("vkQueueSubmit2", e))
    }

    /// Submits `cmds` alone and waits on the CPU until they have run; the caller holds the
    /// submit lock.
    fn run_buffers(
        &self,
        cmds: &[vk::CommandBufferSubmitInfo<'_>],
        waits: &[vk::SemaphoreSubmitInfo<'_>],
    ) -> Result<(), Error> {
        let d = &self.shared.device;
        // SAFETY: valid create info.
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(Error::vk("vkCreateFence"))?;
        let run = self.submit_buffers(cmds, waits, &[], fence).and_then(|()| {
            // SAFETY: the fence is live and was just submitted.
            unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }
                .map_err(|e| self.shared.vk_error("vkWaitForFences", e))
        });
        // SAFETY: the fence was never submitted, has signaled or its device is lost.
        unsafe { d.destroy_fence(fence, None) };
        run
    }

    /// Runs `f` with the raw queue while no other operation uses it.
    pub(super) fn with_raw<R>(&self, f: impl FnOnce(vk::Queue) -> R) -> R {
        let _locked = self.lock_after_submits();
        f(*self.raw.lock().unwrap())
    }

    /// Takes back the resources of lists that were not submitted.
    fn release(&self, mut finished: Vec<Finished>) {
        for f in &mut finished {
            for lost in &f.lost {
                lost.store(true, Ordering::Relaxed);
            }
            for d in &f.discards {
                d.general.give_back();
            }
            self.lose(std::mem::take(&mut f.discards));
        }
        {
            let mut lists = self.shared.lists.lock().unwrap();
            for f in &finished {
                lists.dropped(f.seq);
            }
        }
        let mut pools = self.pools.lock().unwrap();
        for f in finished {
            pools.free.push(f.res);
        }
    }

    /// Whether the queue takes sparse binds.
    pub(crate) fn binds_sparse(&self) -> bool {
        self.sparse
    }

    /// Queues sparse binds after everything submitted to this queue so far; its next submit
    /// waits for them. The returned point completes once they are bound. Without `wait` it
    /// queues nothing and returns no point while another thread is binding.
    pub(super) fn bind_sparse(
        &self,
        buffers: &[vk::SparseBufferMemoryBindInfo<'_>],
        opaque: &[vk::SparseImageOpaqueMemoryBindInfo<'_>],
        images: &[vk::SparseImageMemoryBindInfo<'_>],
        wait: bool,
    ) -> Result<Option<TimelinePoint>, Error> {
        let _zone = crate::zone!("bind sparse");
        assert!(
            self.sparse,
            "the {:?} queue cannot bind sparse memory",
            self.kind
        );
        let timeline = self.timeline();
        // Vulkan has each bound buffer and image used by one thread at a time, whichever
        // queue binds.
        let _binding = match self.shared.sparse_binding.try_lock() {
            Ok(binding) => binding,
            Err(std::sync::TryLockError::WouldBlock) if !wait => return Ok(None),
            Err(_) => self.shared.sparse_binding.lock().unwrap(),
        };
        let (_backlog, mut after_bind) = self.lock_after_submits();
        let value = timeline.submitted.load(Ordering::Acquire) + 1;
        let wait_values = [value - 1];
        let signal_values = [value];
        let semaphores = [timeline.semaphore];
        let mut values = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(&semaphores)
            .buffer_binds(buffers)
            .image_opaque_binds(opaque)
            .image_binds(images)
            .signal_semaphores(&semaphores)
            .push(&mut values);
        // SAFETY: the lock serializes access to the queue; the binds name live buffers and
        // memory.
        unsafe {
            let raw = self.raw.lock().unwrap();
            self.shared
                .device
                .queue_bind_sparse(*raw, &[info], vk::Fence::null())
        }
        .map_err(|e| self.shared.vk_error("vkQueueBindSparse", e))?;
        timeline.submitted.store(value, Ordering::Release);
        timeline.issued.issue(value);
        *after_bind = true;
        Ok(Some(self.point(value)))
    }

    /// Ends a frame for capture tools: an empty submit carrying `VkFrameBoundaryEXT` when
    /// [`Caps::frame_boundary`](crate::Caps::frame_boundary) is set, nothing otherwise.
    pub fn mark_frame_end(&self, frame: u64) -> Result<(), Error> {
        if !self.shared.caps.frame_boundary {
            return Ok(());
        }
        let mut boundary = vk::FrameBoundaryEXT::default()
            .flags(vk::FrameBoundaryFlagsEXT::FRAME_END)
            .frame_id(frame);
        let submit = vk::SubmitInfo2::default().push(&mut boundary);
        let _locked = self.lock_after_submits();
        // SAFETY: the lock serializes access to the queue.
        unsafe {
            let raw = self.raw.lock().unwrap();
            self.shared
                .device
                .queue_submit2(*raw, &[submit], vk::Fence::null())
        }
        .map_err(|e| self.shared.vk_error("vkQueueSubmit2", e))
    }

    /// The last completed value of this queue's timeline.
    pub fn completed(&self) -> u64 {
        self.shared.completed_value(self.kind.index() as u32)
    }

    /// Blocks until `point`, on any queue's timeline, has completed. Fails with
    /// [`Device::failure`] when it has but its submit did not run whole.
    pub fn wait(&self, point: TimelinePoint, timeout: Duration) -> Result<(), Error> {
        self.shared.wait(point, timeout)?;
        self.shared.failure(point).map_or(Ok(()), Err)
    }

    fn read_passes(&self, res: &ListResources, passes: &[PassRecord]) -> Vec<PassResult> {
        let d = &self.shared.device;
        let mut ticks = vec![0u64; 2 * passes.len()];
        if let Some(timestamps) = &res.timestamps {
            timestamps.read(d, &mut ticks);
        }
        // Values come in flag-bit order: FRAGMENT (7), COMPUTE (10), TASK (11), MESH (12).
        let read_stats = |index: u32| {
            let flags = vk::QueryResultFlags::TYPE_64;
            let (pool, index) = res.stats.as_ref().expect("passes with stats").at(index);
            // As many as the pool counts are written.
            let mut v = [[0u64; 4]];
            // SAFETY: the query was begun and ended in the completed submit.
            let _ = unsafe { d.get_query_pool_results(pool, index, &mut v, flags) };
            let v = v[0];
            let (pixel, compute) = if self.graphics {
                (v[0], v[1])
            } else {
                (0, v[0])
            };
            let meshes = self.graphics && self.shared.mesh_queries;
            PipelineStats {
                compute,
                task: meshes.then_some(v[2]),
                mesh: meshes.then_some(v[3]),
                pixel,
            }
        };
        let period = f64::from(self.shared.caps.limits.timestamp_period_ns);
        // A queue without timestamps read no ticks to place.
        let calibration = res
            .timestamps
            .as_ref()
            .and_then(|_| self.shared.calibration());
        let mask = self.timestamp_mask;
        passes
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let (begin, end) = (ticks[2 * i], ticks[2 * i + 1]);
                let span = end.wrapping_sub(begin) & self.timestamp_mask;
                let stats = p.stats.clone().map(read_stats).reduce(add);
                PassResult {
                    name: p.name,
                    gpu_ms: span as f64 * period * 1e-6,
                    cpu: calibration
                        .and_then(|c| Some((c.to_instant(begin, mask)?, c.to_instant(end, mask)?))),
                    stats,
                    exact: p.exact,
                    #[cfg(feature = "nsight-perf")]
                    counters: p
                        .counters
                        .as_ref()
                        .and_then(|c| c.slot.get().cloned().flatten()),
                }
            })
            .collect()
    }

    /// Reads the passes of the completed submit `value` without recycling its lists.
    fn take_results(&self, value: u64) -> Option<Vec<PassResult>> {
        let pools = self.pools.lock().unwrap();
        let mut found = None;
        for p in pools.pending.iter().filter(|p| p.value == value) {
            found
                .get_or_insert_with(Vec::new)
                .extend(self.read_passes(&p.res, &p.passes));
        }
        found
    }
}

fn add(a: PipelineStats, b: PipelineStats) -> PipelineStats {
    PipelineStats {
        compute: a.compute + b.compute,
        task: a.task.zip(b.task).map(|(a, b)| a + b),
        mesh: a.mesh.zip(b.mesh).map(|(a, b)| a + b),
        pixel: a.pixel + b.pixel,
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        self.backlog.lock().unwrap().join(self);
        // Not for the timeline, whose last points a panicked step thread never signals.
        // SAFETY: the lock serializes access to the queue.
        let _ = unsafe {
            let raw = self.raw.lock().unwrap();
            self.shared.device.queue_wait_idle(*raw)
        };
        let pools = std::mem::take(&mut *self.pools.lock().unwrap());
        for r in pools
            .free
            .into_iter()
            .chain(pools.pending.into_iter().map(|p| p.res))
        {
            self.destroy_resources(r);
        }
    }
}

/// A GPU tick paired with the CPU instant it was read at.
#[derive(Clone, Copy)]
pub(super) struct Calibration {
    ticks: u64,
    at: Instant,
    period_ns: f64,
}

impl Calibration {
    /// The instant of `ticks`, a timestamp whose arithmetic wraps at `mask`, its queue's valid
    /// timestamp bits.
    fn to_instant(self, ticks: u64, mask: u64) -> Option<Instant> {
        let ahead = ticks.wrapping_sub(self.ticks) & mask;
        // Ticks before the calibration wrap to the top half of the mask.
        if ahead <= mask / 2 {
            self.at
                .checked_add(Duration::from_nanos((ahead as f64 * self.period_ns) as u64))
        } else {
            let behind = self.ticks.wrapping_sub(ticks) & mask;
            self.at.checked_sub(Duration::from_nanos(
                (behind as f64 * self.period_ns) as u64,
            ))
        }
    }
}

/// Recalibrates when the last calibration is older than this: the GPU's clock drifts from the
/// CPU's.
const CALIBRATION_AGE: Duration = Duration::from_millis(50);

impl Shared {
    pub(super) fn timeline(&self, index: u32) -> &Timeline {
        self.timelines[index as usize]
            .as_ref()
            .expect("a timeline of a queue the device did not create")
    }

    /// The semaphore behind timeline `index`: a queue's or a host timeline's.
    pub(super) fn semaphore(&self, index: u32) -> vk::Semaphore {
        match self.timelines.get(index as usize) {
            Some(_) => self.timeline(index).semaphore,
            None => self.host_timelines.lock().unwrap()[index as usize - MAX_TIMELINES],
        }
    }

    fn completed_value(&self, index: u32) -> u64 {
        // SAFETY: the semaphore is live.
        unsafe {
            self.device
                .get_semaphore_counter_value(self.semaphore(index))
        }
        .unwrap_or(0)
    }

    /// Per timeline, everything submitted so far.
    pub(super) fn submitted(&self) -> After {
        std::array::from_fn(|i| {
            self.timelines[i]
                .as_ref()
                .map_or_default(|t| t.submitted.load(Ordering::Acquire))
        })
    }

    pub(super) fn completed(&self) -> After {
        std::array::from_fn(|i| {
            if self.timelines[i].is_some() {
                self.completed_value(i as u32)
            } else {
                0
            }
        })
    }

    pub(super) fn after_point(&self, p: TimelinePoint) -> After {
        assert!(
            (p.timeline as usize) < MAX_TIMELINES,
            "frees wait for a queue's points, not a host timeline's"
        );
        let mut after = [0; MAX_TIMELINES];
        after[p.timeline as usize] = p.value;
        after
    }

    /// Whether the signal of `point` is with the driver, or a host timeline's, the CPU's to give.
    fn is_issued(&self, point: TimelinePoint) -> bool {
        self.queue_timeline(point)
            .is_none_or(|t| t.issued.reached(point.value))
    }

    /// Blocks until [`Self::is_issued`].
    fn wait_issued(&self, point: TimelinePoint) {
        if let Some(t) = self.queue_timeline(point) {
            t.issued.wait(point.value);
        }
    }

    /// The queue timeline of `point`; `None` for a host timeline.
    fn queue_timeline(&self, point: TimelinePoint) -> Option<&Timeline> {
        self.timelines.get(point.timeline as usize)?.as_ref()
    }

    fn failure(&self, point: TimelinePoint) -> Option<Error> {
        self.queue_timeline(point)?.issued.failure(point.value)
    }

    pub(super) fn wait(&self, point: TimelinePoint, timeout: Duration) -> Result<(), Error> {
        // The timeout bounds the GPU, not a CPU step that has yet to hand it the work.
        if !timeout.is_zero() {
            self.wait_issued(point);
        }
        let semaphore = self.semaphore(point.timeline);
        self.wait_values(&[semaphore], &[point.value], timeout)
    }

    /// Blocks until everything submitted so far, on every timeline, has completed.
    pub(super) fn wait_submitted(&self, timeout: Duration) -> Result<(), Error> {
        let (semaphores, values): (Vec<_>, Vec<_>) = self
            .timelines
            .iter()
            .flatten()
            .map(|t| {
                let submitted = t.submitted.load(Ordering::Acquire);
                t.issued.wait(submitted);
                (t.semaphore, submitted)
            })
            .unzip();
        self.wait_values(&semaphores, &values, timeout)
    }

    fn wait_values(
        &self,
        semaphores: &[vk::Semaphore],
        values: &[u64],
        timeout: Duration,
    ) -> Result<(), Error> {
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(semaphores)
            .values(values);
        // SAFETY: the semaphores are live.
        unsafe {
            self.device
                .wait_semaphores(&info, timeout.as_nanos().min(u128::from(u64::MAX)) as u64)
        }
        .map_err(|e| self.vk_error("vkWaitSemaphores", e))
    }

    /// A calibration of the device's timestamps, which every queue shares.
    fn calibration(&self) -> Option<Calibration> {
        let calibrated = self.calibrated_fn.as_ref()?;
        let mut slot = self.calibration.lock().unwrap();
        if let Some(c) = *slot
            && c.at.elapsed() < CALIBRATION_AGE
        {
            return Some(c);
        }
        let infos =
            [vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE)];
        let before = Instant::now();
        // SAFETY: the device domain is always calibrateable.
        let (ticks, _) = unsafe { calibrated.get_calibrated_timestamps(&infos) }.ok()?;
        let after = Instant::now();
        let c = Calibration {
            ticks: ticks[0],
            at: before + (after - before) / 2,
            period_ns: f64::from(self.caps.limits.timestamp_period_ns),
        };
        *slot = Some(c);
        Some(c)
    }

    fn store_results(&self, point: TimelinePoint, results: Vec<PassResult>) {
        const KEEP: usize = 256;
        let mut store = self.results.lock().unwrap();
        if let Some(entry) = store.iter_mut().find(|(p, _)| *p == point) {
            entry.1.extend(results);
            return;
        }
        if store.len() == KEEP {
            store.pop_front();
        }
        store.push_back((point, results));
    }
}

/// A timeline the CPU advances: submits wait on its points like on a queue's, and
/// [`HostTimeline::signal`] lets them run. For gating GPU work on CPU progress, such as a test
/// holding a queue. Frees take queue points, not these. Its semaphore stays with the device.
pub struct HostTimeline {
    index: u32,
    semaphore: vk::Semaphore,
    shared: Arc<Shared>,
}

impl HostTimeline {
    /// The point the timeline passes once signaled `value` or more.
    pub fn point(&self, value: u64) -> TimelinePoint {
        TimelinePoint {
            timeline: self.index,
            value,
        }
    }

    /// Moves the timeline to `value`, more than it has been signaled before.
    pub fn signal(&self, value: u64) {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(value);
        // SAFETY: the semaphore is live while the device is; `value` grows (the caller's).
        unsafe { self.shared.device.signal_semaphore(&info) }
            .expect("vkSignalSemaphore on a host timeline");
    }

    /// The value last signaled.
    pub fn value(&self) -> u64 {
        // SAFETY: the semaphore is live.
        unsafe {
            self.shared
                .device
                .get_semaphore_counter_value(self.semaphore)
        }
        .unwrap_or(0)
    }
}

impl Device {
    /// A host timeline at 0.
    pub fn create_host_timeline(&self, name: &str) -> Result<HostTimeline, Error> {
        let mut ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        // SAFETY: valid create info.
        let semaphore = unsafe {
            self.shared
                .device
                .create_semaphore(&vk::SemaphoreCreateInfo::default().push(&mut ty), None)
        }
        .map_err(Error::vk("vkCreateSemaphore"))?;
        name_object(&self.shared.debug_fn, semaphore, name);
        let mut hosts = self.shared.host_timelines.lock().unwrap();
        hosts.push(semaphore);
        Ok(HostTimeline {
            index: (MAX_TIMELINES + hosts.len() - 1) as u32,
            semaphore,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Whether `point`, on any queue's or host timeline, has completed.
    pub fn is_complete(&self, point: TimelinePoint) -> bool {
        self.shared.completed_value(point.timeline) >= point.value
    }

    /// Why the submit that signals `point`, which has completed, did not run whole: what
    /// [`Queue::submit`] left to another thread failed there. Kept for a queue's last 256
    /// such submits.
    pub fn failure(&self, point: TimelinePoint) -> Option<Error> {
        self.shared.failure(point)
    }

    /// Pass timings and statistics of the submit that signals `point`, once it has
    /// completed; `None` before. Results of the 256 most recent submits with passes are kept.
    pub fn pass_results(&self, point: TimelinePoint) -> Option<Vec<PassResult>> {
        if !self.is_complete(point) {
            return None;
        }
        // A submit keeps its passes before it is issued.
        self.shared.wait_issued(point);
        // `Queue::retire` moves results from pending to the store under the pools lock, so
        // pending is read first: a submit found in neither has no passes.
        let queue = self.queue(*QueueKind::ALL.get(point.timeline as usize)?)?;
        if let Some(r) = queue.take_results(point.value) {
            return Some(r);
        }
        let store = self.shared.results.lock().unwrap();
        let found = store.iter().find(|(p, _)| *p == point);
        Some(found.map_or_default(|(_, r)| r.clone()))
    }

    /// Destroys objects whose deferred-free points have completed and frees every queue's lists
    /// of completed submits, so a queue that records nothing new still delivers its passes'
    /// results. Call once a frame.
    pub fn collect_garbage(&self) {
        let _zone = crate::zone!("collect garbage");
        self.clusters.age();
        self.shared.collect();
        for queue in QueueKind::ALL.iter().filter_map(|&k| self.queue(k)) {
            drop(queue.retire(queue.completed()));
        }
    }
}
