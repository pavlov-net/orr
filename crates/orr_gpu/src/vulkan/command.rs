//! Command recording. Record calls read only their arguments and the device's fixed state.

use std::ffi::CString;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::Pod;
use lye::vk;

use super::device::Shared;
use super::diagnostics::Mark;
use super::mesh::{MeshPipeline, VertexPipeline};
use super::pipeline::ComputePipeline;
use super::queue::{ListResources, Queue};
use super::ray::RayPipeline;
use super::texture::{General, Texture, indirect_copy_format, vk_extent, vk_offset};
use crate::clusters::{Clusters, HostStep};
use crate::command::check_groups;
use crate::{
    Caps, ClearColor, ColorLoad, DecompressRegion, DepthLoad, DispatchArgs, Error, GpuAddress,
    GpuPtr, Hazards, HitTable, MAX_INLINE_ROOT_BYTES, MemoryCopy, MeshArgs, Rendering, Stages,
    StoreOp, TextureCopy, TextureLayers, TextureRegion, TextureUsage,
};

/// What device address commands are told about every `gpu_malloc` and sparse range: their
/// buffers have storage usage. Sparse ranges may be partly bound, so none claims to be fully
/// bound.
pub(super) const ADDRESS_FLAGS: vk::AddressCommandFlagsKHR =
    vk::AddressCommandFlagsKHR::STORAGE_BUFFER_USAGE;

pub(super) fn address_range(address: GpuAddress, size: u64) -> vk::DeviceAddressRangeKHR {
    vk::DeviceAddressRangeKHR {
        address: address.0,
        size,
    }
}

pub(super) struct PassRecord {
    pub(super) name: &'static str,
    /// Its statistics queries: none without statistics, more than one where the list split.
    pub(super) stats: Range<u32>,
    /// Its timestamps wait for the queue's earlier work.
    pub(super) exact: bool,
    /// The pass's counters, when it was recorded in a counter frame.
    #[cfg(feature = "nsight-perf")]
    pub(super) counters: Option<super::perf::Counted>,
}

/// What a submit runs of a list, one after the other.
pub(super) enum Work {
    Commands(vk::CommandBuffer),
    Host(HostStep),
}

/// A [`CommandList::discard`] of an image no submitted list has put in `GENERAL` yet.
pub(super) struct Discard {
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    pub(super) general: Arc<General>,
}

/// What a finished list hands to its submit.
pub(super) struct Finished {
    pub(super) res: ListResources,
    /// Ends with the commands of `res`' last buffer.
    pub(super) work: Vec<Work>,
    pub(super) passes: Vec<PassRecord>,
    pub(super) marks: Vec<Mark>,
    pub(super) discards: Vec<Discard>,
    /// The list's sequence number in the device's open lists.
    pub(super) seq: u64,
    /// Set when no submit runs the list.
    pub(super) lost: Vec<Arc<AtomicBool>>,
}

/// A one-shot command list for one queue. Record on any thread, then hand it to the queue's
/// owner for [`Queue::submit`]. Dropping it unsubmitted discards it. It names memory and
/// objects without holding them, so what is dropped while it is open lives until its submit
/// has completed, or until it is dropped unsubmitted.
pub struct CommandList<'q> {
    queue: &'q Queue,
    res: Option<ListResources>,
    /// The buffers before the one recording, each before the step its split left.
    work: Vec<Work>,
    passes: Vec<PassRecord>,
    open: bool,
    /// The passes and labels begun so far.
    marks: Vec<Mark>,
    /// The open label.
    label: Option<&'static str>,
    /// Statistics queries begun so far.
    stats_queries: u32,
    /// Passes begun now are timed exactly.
    exact: bool,
    /// Rendering extent while between `begin_rendering` and `end_rendering`.
    rendering: Option<[u32; 2]>,
    bound: vk::Pipeline,
    /// Raw commands ran since the heaps were last bound.
    rebind_heaps: bool,
    /// Compacted-size queries recorded so far.
    pub(super) compact_queries: u32,
    /// The images it is the first to put in `GENERAL`, once it is submitted.
    discards: Vec<Discard>,
    /// The list's sequence number in the device's open lists, until a submit takes it.
    seq: Option<u64>,
    /// Why what was recorded is not whole.
    failed: Option<Error>,
    /// Set when the list ends without a submit that runs it.
    lost: Vec<Arc<AtomicBool>>,
}

impl<'q> CommandList<'q> {
    pub(crate) fn new(queue: &'q Queue, res: ListResources, seq: u64) -> Self {
        Self {
            queue,
            res: Some(res),
            work: Vec::new(),
            passes: Vec::new(),
            open: false,
            marks: Vec::new(),
            label: None,
            stats_queries: 0,
            exact: false,
            rendering: None,
            bound: vk::Pipeline::null(),
            rebind_heaps: false,
            compact_queries: 0,
            discards: Vec::new(),
            seq: Some(seq),
            failed: None,
            lost: Vec::new(),
        }
    }

    /// What a pipeline is made of, or none where it could not be made, which fails the list's
    /// submit.
    pub(super) fn usable<T>(&mut self, made: Result<T, Error>) -> Option<T> {
        made.map_err(|e| self.fail(e)).ok()
    }

    pub(super) fn queue(&self) -> &'q Queue {
        self.queue
    }

    pub(super) fn in_rendering(&self) -> bool {
        self.rendering.is_some()
    }

    /// Raw commands may have bound anything: the next heap-mode command rebinds the heaps,
    /// its pipeline and its root.
    pub(super) fn raw_recorded(&mut self) {
        self.rebind_heaps = true;
        self.bound = vk::Pipeline::null();
    }

    pub(super) fn cmd(&self) -> vk::CommandBuffer {
        self.res().cmd
    }

    pub(super) fn res(&self) -> &ListResources {
        self.res.as_ref().expect("command list already finished")
    }

    pub(super) fn res_mut(&mut self) -> &mut ListResources {
        self.res.as_mut().expect("command list already finished")
    }

    /// The device's state and what it keeps for cluster operations.
    pub(crate) fn clusters(&self) -> (Arc<Shared>, Arc<Clusters>) {
        (
            Arc::clone(&self.queue.shared),
            Arc::clone(&self.queue.clusters),
        )
    }

    pub(crate) fn queue_kind(&self) -> crate::QueueKind {
        self.queue.kind
    }

    /// Leaves `step` to the submit, between what is recorded so far and the rest.
    pub(crate) fn split(&mut self, step: HostStep) {
        assert!(self.rendering.is_none(), "a CPU step inside rendering");
        self.end_statistics();
        let ended = self.cmd();
        // SAFETY: the buffer is recording and owned by this list.
        unsafe { self.device().end_command_buffer(ended) }
            .unwrap_or_else(|e| panic!("vkEndCommandBuffer: {e}"));
        self.work.push(Work::Commands(ended));
        self.work.push(Work::Host(step));
        let buffers = self.work.len() / 2;
        let queue = self.queue;
        queue
            .begin_buffer(self.res_mut(), buffers)
            .unwrap_or_else(|e| panic!("a command list's next buffer: {e}"));
        self.bound = vk::Pipeline::null();
        self.rebind_heaps = false;
        if self.open && !self.passes.last().unwrap().stats.is_empty() {
            self.begin_statistics();
        }
    }

    /// Begins a statistics query of the open pass, where the queue has them.
    fn begin_statistics(&mut self) {
        let index = self.stats_queries;
        let d = &self.queue.shared.device;
        let res = self.res.as_mut().unwrap();
        let Some(queries) = &mut res.stats else {
            return;
        };
        let (pool, query) = queries.slot(d, index);
        // SAFETY: recording; the query is reset.
        unsafe { d.cmd_begin_query(res.cmd, pool, query, vk::QueryControlFlags::empty()) };
        self.stats_queries += 1;
        self.passes.last_mut().unwrap().stats.end = self.stats_queries;
    }

    /// Ends the statistics query of the open pass, if it has one.
    fn end_statistics(&mut self) {
        if !self.open || self.passes.last().unwrap().stats.is_empty() {
            return;
        }
        let index = self.stats_queries - 1;
        let d = &self.queue.shared.device;
        let res = self.res.as_mut().unwrap();
        let queries = res.stats.as_mut().expect("a query was begun");
        let (pool, query) = queries.slot(d, index);
        // SAFETY: recording; the query was begun in this buffer.
        unsafe { d.cmd_end_query(res.cmd, pool, query) };
    }

    fn device(&self) -> &lye::Device {
        &self.queue.shared.device
    }

    /// Panics unless the list can be submitted to `queue`.
    pub(super) fn assert_submittable(&self, queue: &Queue) {
        assert!(
            std::ptr::eq(self.queue, queue),
            "a command list was submitted to another queue"
        );
        assert!(
            !self.open,
            "pass {:?} was not ended",
            self.passes.last().map(|p| p.name)
        );
        assert!(self.rendering.is_none(), "rendering was not ended");
    }

    /// Ends recording and hands the resources to the submit, which has checked
    /// [`Self::assert_submittable`].
    pub(super) fn finish(mut self) -> Result<Finished, Error> {
        self.end_label();
        let res = self.res.take().unwrap();
        // SAFETY: the buffer is recording and owned by this list.
        if let Err(e) = unsafe { self.device().end_command_buffer(res.cmd) } {
            self.queue.recycle(res);
            return Err(Error::vk("vkEndCommandBuffer")(e));
        }
        let mut work = std::mem::take(&mut self.work);
        work.push(Work::Commands(res.cmd));
        Ok(Finished {
            res,
            work,
            passes: std::mem::take(&mut self.passes),
            marks: std::mem::take(&mut self.marks),
            discards: std::mem::take(&mut self.discards),
            seq: self.seq.take().expect("a list is finished once"),
            lost: std::mem::take(&mut self.lost),
        })
    }

    /// Notes that `e` kept something from being recorded. The list's submit fails with the first
    /// such error; in a CPU step's list, which runs all the same, the submit's point keeps it.
    pub(crate) fn fail(&mut self, e: Error) {
        self.failed.get_or_insert(e);
    }

    /// Takes the error [`Self::fail`] noted.
    pub(super) fn failure(&mut self) -> Option<Error> {
        self.failed.take()
    }

    /// Sets `flag` when the list ends without a submit that runs it. What records changes to memory
    /// that later frames build on learns so that they never happened.
    pub fn when_lost(&mut self, flag: &Arc<AtomicBool>) {
        self.lost.push(Arc::clone(flag));
    }

    /// Moves a swapchain image into `GENERAL` after its acquire (`acquired`), or into
    /// `PRESENT_SRC` after the last write before its present.
    pub(super) fn swapchain_barrier(&mut self, t: &Texture, acquired: bool) {
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let b = vk::ImageMemoryBarrier2::default()
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(t.image)
            .subresource_range(t.full_range());
        let b = if acquired {
            b.src_stage_mask(super::queue::SWAPCHAIN_WRITE_STAGES)
                .dst_stage_mask(all)
                .dst_access_mask(rw)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
        } else {
            b.src_stage_mask(all)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(all)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
        };
        // SAFETY: recording.
        unsafe {
            self.device().cmd_pipeline_barrier2(
                self.cmd(),
                &vk::DependencyInfo::default().image_memory_barriers(&[b]),
            );
        }
    }

    /// Makes writes in `before` stages visible to `after` stages. [`Stages::RAY`],
    /// [`Stages::DECOMPRESS`] and [`Stages::PREPROCESS`] are ignored without their [`Caps`], since
    /// no such work can run then. It carries memory accesses even with no hazards: `drain` relies
    /// on that to make NVIDIA's driver wait before an exact pass's timestamp.
    pub fn barrier(&mut self, before: Stages, after: Stages, hazards: Hazards) {
        let caps = &self.queue.shared.caps;
        let mut src = vk_stages(before, caps);
        let mut dst = vk_stages(after, caps);
        let mut src_access = vk::AccessFlags2::MEMORY_WRITE;
        let mut dst_access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        // `decompress` is an indirect command. NVIDIA's driver starts it before earlier writes to its
        // output have finished unless the barrier names the stage that reads indirect arguments too.
        if after.contains(Stages::DECOMPRESS) && caps.memory_decompression {
            dst |= vk::PipelineStageFlags2::DRAW_INDIRECT;
        }
        if hazards.contains(Hazards::DRAW_ARGUMENTS) {
            dst |= vk::PipelineStageFlags2::DRAW_INDIRECT;
            if caps.indirect_copy {
                dst |= vk::PipelineStageFlags2::COPY_INDIRECT_KHR;
            }
        }
        if hazards.contains(Hazards::ACCEL_STRUCT) {
            src_access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
            dst_access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
            src |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        }
        if hazards.contains(Hazards::DESCRIPTORS) {
            dst_access |=
                vk::AccessFlags2::RESOURCE_HEAP_READ_EXT | vk::AccessFlags2::SAMPLER_HEAP_READ_EXT;
        }
        if before.contains(Stages::HOST) {
            src_access |= vk::AccessFlags2::HOST_WRITE;
        }
        if after.contains(Stages::HOST) {
            dst_access |= vk::AccessFlags2::HOST_READ;
        }
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(src)
            .src_access_mask(src_access)
            .dst_stage_mask(dst)
            .dst_access_mask(dst_access)];
        // SAFETY: recording.
        unsafe {
            self.device().cmd_pipeline_barrier2(
                self.cmd(),
                &vk::DependencyInfo::default().memory_barriers(&b),
            );
        };
    }

    /// Puts `t` in `GENERAL` with undefined contents. Required before a texture's first use
    /// and whenever its placed memory held another resource. A texture's first is not lost with
    /// a list that is never submitted: the queue's next submit begins with it.
    pub fn discard(&mut self, t: &Texture) {
        self.discard_after(t, vk::PipelineStageFlags2::NONE);
    }

    /// [`Self::discard`] for a texture earlier commands may still be using: it waits for them.
    pub fn discard_after_use(&mut self, t: &Texture) {
        self.discard_after(t, vk::PipelineStageFlags2::ALL_COMMANDS);
    }

    fn discard_after(&mut self, t: &Texture, src: vk::PipelineStageFlags2) {
        self.discard_image(t.image, t.full_range(), src);
        if t.general.waits() {
            self.discards.push(Discard {
                image: t.image,
                range: t.full_range(),
                general: Arc::clone(&t.general),
            });
        }
    }

    /// Records again the discards of lists that were never submitted, of the images that still
    /// wait for one.
    pub(super) fn discard_again(&mut self, mut lost: Vec<Discard>) {
        // An image that goes from here on waits for this list, which is open.
        lost.retain(|d| d.general.waits());
        for d in &lost {
            self.discard_image(d.image, d.range, vk::PipelineStageFlags2::NONE);
        }
        self.discards.extend(lost);
    }

    fn discard_image(
        &mut self,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        src: vk::PipelineStageFlags2,
    ) {
        // The layout transition writes the image, so earlier writes need making available
        // before it, not only finishing.
        let src_access = if src == vk::PipelineStageFlags2::NONE {
            vk::AccessFlags2::NONE
        } else {
            vk::AccessFlags2::MEMORY_WRITE
        };
        let b = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src)
            .src_access_mask(src_access)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range)];
        // SAFETY: recording.
        unsafe {
            self.device().cmd_pipeline_barrier2(
                self.cmd(),
                &vk::DependencyInfo::default().image_memory_barriers(&b),
            );
        }
    }

    /// The pipeline and push data a command changed behind the list's back: the next
    /// command binds and pushes its own.
    pub(super) fn pipeline_lost(&mut self) {
        self.bound = vk::Pipeline::null();
    }

    pub(super) fn bind(&mut self, point: vk::PipelineBindPoint, pipeline: vk::Pipeline, root: u64) {
        self.bind_data(point, pipeline, &root.to_le_bytes());
    }

    /// Binds `pipeline`, whose kernel holds its root in the push data, and pushes `root`.
    fn bind_inline<R: Pod>(
        &mut self,
        point: vk::PipelineBindPoint,
        pipeline: vk::Pipeline,
        inline_root_bytes: u32,
        root: &R,
    ) {
        assert_eq!(
            size_of::<R>(),
            inline_root_bytes as usize,
            "the root pushed is not the size of the kernel's inline root"
        );
        const {
            assert!(
                size_of::<R>() <= MAX_INLINE_ROOT_BYTES,
                "an inline root is larger than the push data every run can use"
            );
        };
        self.bind_data(point, pipeline, bytemuck::bytes_of(root));
    }

    fn bind_data(&mut self, point: vk::PipelineBindPoint, pipeline: vk::Pipeline, data: &[u8]) {
        let cmd = self.cmd();
        if self.rebind_heaps {
            self.queue
                .shared
                .heaps()
                .bind(&self.queue.shared.heap_fn, cmd);
            self.rebind_heaps = false;
        }
        if self.bound != pipeline {
            // SAFETY: recording on a compute-capable queue.
            unsafe { self.device().cmd_bind_pipeline(cmd, point, pipeline) };
            self.bound = pipeline;
        }
        let push = vk::PushDataInfoEXT {
            offset: 0,
            data: vk::HostAddressRangeConstEXT::default().address(data),
            ..Default::default()
        };
        // A ray tracing pipeline whose stages declare no root takes none.
        if !data.is_empty() {
            // SAFETY: recording; heaps are bound.
            unsafe { self.queue.shared.heap_fn.cmd_push_data(cmd, &push) };
        }
    }

    /// Binds `p`, whose kernel reads its root from GPU memory, and pushes the address of `root`;
    /// whether it could.
    fn bind_compute<R>(&mut self, p: &ComputePipeline, root: GpuPtr<R>) -> bool {
        assert_eq!(
            p.inline_root_bytes, 0,
            "an ORR_ROOT_INLINE kernel runs with dispatch_inline or dispatch_indirect_inline"
        );
        let Some(raw) = self.usable(p.raw()) else {
            return false;
        };
        self.bind(vk::PipelineBindPoint::COMPUTE, raw, root.address().0);
        true
    }

    /// [`Self::bind_compute`] for a kernel that holds its root in the push data.
    fn bind_compute_inline<R: Pod>(&mut self, p: &ComputePipeline, root: &R) -> bool {
        let Some(raw) = self.usable(p.raw()) else {
            return false;
        };
        let point = vk::PipelineBindPoint::COMPUTE;
        self.bind_inline(point, raw, p.inline_root_bytes, root);
        true
    }

    /// Runs `p` over `groups` workgroups, at most 65,535 along an axis, with `root` as its root
    /// pointer.
    #[track_caller]
    pub fn dispatch<R>(&mut self, p: &ComputePipeline, root: GpuPtr<R>, groups: [u32; 3]) {
        if self.bind_compute(p, root) {
            self.dispatch_bound(groups);
        }
    }

    /// As [`Self::dispatch`], for a kernel declared with `ORR_ROOT_INLINE`: `root` is pushed with
    /// the dispatch.
    #[track_caller]
    pub fn dispatch_inline<R: Pod>(&mut self, p: &ComputePipeline, root: &R, groups: [u32; 3]) {
        if self.bind_compute_inline(p, root) {
            self.dispatch_bound(groups);
        }
    }

    #[track_caller]
    fn dispatch_bound(&mut self, groups: [u32; 3]) {
        check_groups(groups);
        // SAFETY: recording with a compute pipeline bound.
        unsafe {
            self.device()
                .cmd_dispatch(self.cmd(), groups[0], groups[1], groups[2]);
        };
    }

    /// Binds `p` with `root` and returns the regions of a launch of raygen `raygen` over the
    /// hit records `hits`.
    fn bind_rays<R: Pod>(
        &mut self,
        p: &RayPipeline,
        raygen: u32,
        hits: &HitTable,
        root: &R,
    ) -> [vk::StridedDeviceAddressRegionKHR; 4] {
        let limits = &self.queue.shared.caps.limits;
        if hits.count > 0 {
            assert!(
                hits.stride >= p.hit_stride()
                    && hits.stride <= u64::from(limits.max_ray_record_stride)
                    && hits
                        .stride
                        .is_multiple_of(u64::from(limits.ray_handle_align))
                    && hits
                        .address
                        .0
                        .is_multiple_of(u64::from(limits.ray_table_align)),
                "hit table {hits:?}: the stride is at least {} and at most {}, a multiple of {}, and the address a multiple of {}",
                p.hit_stride(),
                limits.max_ray_record_stride,
                limits.ray_handle_align,
                limits.ray_table_align
            );
        }
        self.bind_inline(
            vk::PipelineBindPoint::RAY_TRACING_KHR,
            p.raw,
            p.inline_root_bytes,
            root,
        );
        let hit = if hits.count == 0 {
            vk::StridedDeviceAddressRegionKHR::default()
        } else {
            let size = hits.stride * hits.count;
            self.queue.shared.locate(hits.address, size);
            vk::StridedDeviceAddressRegionKHR {
                device_address: hits.address.0,
                stride: hits.stride,
                size,
            }
        };
        [p.raygen(raygen, hits), p.miss, hit, p.callable]
    }

    /// Runs raygen `raygen` of `p` once per element of `extent`, with `root` pushed with the
    /// launch, its traces choosing records of `hits`.
    pub fn trace_rays<R: Pod>(
        &mut self,
        p: &RayPipeline,
        raygen: u32,
        hits: &HitTable,
        root: &R,
        extent: [u32; 3],
    ) {
        let [raygen, miss, hit, callable] = self.bind_rays(p, raygen, hits, root);
        let rt = self
            .queue
            .shared
            .rt_fn
            .as_ref()
            .expect("a ray tracing pipeline exists");
        // SAFETY: recording with a ray tracing pipeline bound; its own regions are live while
        // it is, and the hit records are the caller's live allocation.
        unsafe {
            rt.cmd_trace_rays(
                self.cmd(),
                &raygen,
                &miss,
                &hit,
                &callable,
                extent[0],
                extent[1],
                extent[2],
            );
        };
    }

    /// As [`Self::trace_rays`], over the extent `args` holds on the GPU (width, height,
    /// depth). Order its writes before the launch with [`Hazards::DRAW_ARGUMENTS`].
    pub fn trace_rays_indirect<R: Pod>(
        &mut self,
        p: &RayPipeline,
        raygen: u32,
        hits: &HitTable,
        root: &R,
        args: GpuPtr<DispatchArgs>,
    ) {
        let [raygen, miss, hit, callable] = self.bind_rays(p, raygen, hits, root);
        let shared = &self.queue.shared;
        shared.locate(args.address(), size_of::<DispatchArgs>() as u64);
        let rt = shared
            .rt_fn
            .as_ref()
            .expect("a ray tracing pipeline exists");
        // SAFETY: as in `trace_rays`, and the arguments lie in one buffer.
        unsafe {
            rt.cmd_trace_rays_indirect(
                self.cmd(),
                &raygen,
                &miss,
                &hit,
                &callable,
                args.address().0,
            );
        };
    }

    /// Starts drawing into `r`'s attachments, which stay in `GENERAL`. Viewport and scissor
    /// cover the extent. Order earlier writes to the attachments with a barrier before
    /// `COLOR_OUT` and `DEPTH`.
    pub fn begin_rendering(&mut self, r: &Rendering<'_>) {
        assert!(self.rendering.is_none(), "begin_rendering inside rendering");
        assert!(
            self.queue.graphics,
            "rendering needs a queue with graphics (Render or Present)"
        );
        let colors: Vec<_> = r
            .colors
            .iter()
            .map(|a| {
                let (load, clear) = match a.load {
                    ColorLoad::Keep => (vk::AttachmentLoadOp::LOAD, vk::ClearColorValue::default()),
                    ColorLoad::Discard => (
                        vk::AttachmentLoadOp::DONT_CARE,
                        vk::ClearColorValue::default(),
                    ),
                    ColorLoad::Clear(c) => (
                        vk::AttachmentLoadOp::CLEAR,
                        match c {
                            ClearColor::Float(v) => vk::ClearColorValue { float32: v },
                            ClearColor::Uint(v) => vk::ClearColorValue { uint32: v },
                            ClearColor::Sint(v) => vk::ClearColorValue { int32: v },
                        },
                    ),
                };
                vk::RenderingAttachmentInfo::default()
                    .image_view(a.texture.attachment(TextureUsage::COLOR))
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(load)
                    .store_op(store_op(a.store))
                    .clear_value(vk::ClearValue { color: clear })
            })
            .collect();
        let depth = r.depth.map(|a| {
            let (load, value) = match a.load {
                DepthLoad::Keep => (vk::AttachmentLoadOp::LOAD, 0.0),
                DepthLoad::Discard => (vk::AttachmentLoadOp::DONT_CARE, 0.0),
                DepthLoad::Clear(v) => (vk::AttachmentLoadOp::CLEAR, v),
            };
            vk::RenderingAttachmentInfo::default()
                .image_view(a.texture.attachment(TextureUsage::DEPTH))
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(load)
                .store_op(store_op(a.store))
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: value,
                        stencil: 0,
                    },
                })
        });
        let stencil = r
            .depth
            .filter(|a| a.texture.desc().format.has_stencil())
            .and(depth);
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: r.extent[0],
                height: r.extent[1],
            },
        };
        let mut info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&colors);
        if let Some(d) = &depth {
            info = info.depth_attachment(d);
        }
        if let Some(s) = &stencil {
            info = info.stencil_attachment(s);
        }
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: r.extent[0] as f32,
            height: r.extent[1] as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let cmd = self.cmd();
        // SAFETY: recording on a graphics queue; the attachments are live views in GENERAL.
        unsafe {
            self.device().cmd_begin_rendering(cmd, &info);
            self.device().cmd_set_viewport(cmd, 0, &[viewport]);
            self.device().cmd_set_scissor(cmd, 0, &[area]);
        }
        self.rendering = Some(r.extent);
    }

    /// Limits drawing to the rectangle at `offset` of size `extent`, clamped to the
    /// rendering extent. Lasts until the next `set_scissor` or `end_rendering`.
    pub fn set_scissor(&mut self, offset: [u32; 2], extent: [u32; 2]) {
        let full = self.rendering.expect("set_scissor outside rendering");
        let x = offset[0].min(full[0]);
        let y = offset[1].min(full[1]);
        let rect = vk::Rect2D {
            offset: vk::Offset2D {
                x: x as i32,
                y: y as i32,
            },
            extent: vk::Extent2D {
                width: extent[0].min(full[0] - x),
                height: extent[1].min(full[1] - y),
            },
        };
        // SAFETY: recording inside rendering.
        unsafe { self.device().cmd_set_scissor(self.cmd(), 0, &[rect]) };
    }

    /// Ends drawing begun by [`Self::begin_rendering`].
    pub fn end_rendering(&mut self) {
        assert!(
            self.rendering.take().is_some(),
            "end_rendering without begin_rendering"
        );
        // SAFETY: recording inside rendering begun in this list.
        unsafe { self.device().cmd_end_rendering(self.cmd()) };
    }

    /// Draws `vertices` vertices for each of `instances`, with both IDs starting at zero.
    /// The shaders fetch their inputs through `root`. Inside rendering only.
    pub fn draw<R>(&mut self, p: &VertexPipeline, root: GpuPtr<R>, vertices: u32, instances: u32) {
        assert!(self.rendering.is_some(), "draw outside rendering");
        self.bind(vk::PipelineBindPoint::GRAPHICS, p.raw, root.address().0);
        // SAFETY: recording inside rendering with a vertex pipeline bound.
        unsafe {
            self.device()
                .cmd_draw(self.cmd(), vertices, instances, 0, 0);
        }
    }

    /// Draws `p` over `groups` task workgroups (mesh workgroups without a task stage) with
    /// `root` as its root pointer. Inside rendering only.
    pub fn draw_mesh_tasks<R>(&mut self, p: &MeshPipeline, root: GpuPtr<R>, groups: [u32; 3]) {
        assert!(
            self.rendering.is_some(),
            "draw_mesh_tasks outside rendering"
        );
        let Some(raw) = self.usable(p.raw()) else {
            return;
        };
        self.bind(vk::PipelineBindPoint::GRAPHICS, raw, root.address().0);
        // SAFETY: recording inside rendering with a mesh pipeline bound.
        unsafe {
            self.queue.shared.mesh_fn.cmd_draw_mesh_tasks(
                self.cmd(),
                groups[0],
                groups[1],
                groups[2],
            );
        }
    }

    /// Draws `p` once per element of `args`, reading the draw count from `count` on the GPU
    /// and drawing at most `max`. Inside rendering only.
    pub fn draw_mesh_tasks_indirect_count<R>(
        &mut self,
        p: &MeshPipeline,
        root: GpuPtr<R>,
        args: GpuPtr<MeshArgs>,
        count: GpuPtr<u32>,
        max: u32,
    ) {
        assert!(
            self.rendering.is_some(),
            "draw_mesh_tasks_indirect_count outside rendering"
        );
        let Some(raw) = self.usable(p.raw()) else {
            return;
        };
        self.bind(vk::PipelineBindPoint::GRAPHICS, raw, root.address().0);
        let shared = &self.queue.shared;
        let stride = size_of::<MeshArgs>() as u64;
        let args_bytes = stride * u64::from(max);
        let (args_buffer, args_offset) = shared.locate(args.address(), args_bytes);
        let (count_buffer, count_offset) = shared.locate(count.address(), 4);
        if let Some(dac) = &shared.dac_fn {
            let info = vk::DrawIndirectCount2InfoKHR::default()
                .address_range(vk::StridedDeviceAddressRangeKHR {
                    address: args.address().0,
                    size: args_bytes,
                    stride,
                })
                .address_flags(ADDRESS_FLAGS)
                .count_address_range(address_range(count.address(), 4))
                .count_address_flags(ADDRESS_FLAGS)
                .max_draw_count(max);
            // SAFETY: recording inside rendering with a mesh pipeline bound; the arguments and
            // the count each lie in one buffer.
            unsafe { dac.cmd_draw_mesh_tasks_indirect_count2(self.cmd(), &info) };
            return;
        }
        // SAFETY: recording inside rendering with a mesh pipeline bound; the arguments and
        // the count each lie in one buffer.
        unsafe {
            shared.mesh_fn.cmd_draw_mesh_tasks_indirect_count(
                self.cmd(),
                args_buffer,
                args_offset,
                count_buffer,
                count_offset,
                max,
                stride as u32,
            );
        }
    }

    /// Runs `p` with workgroup counts read from `args` on the GPU.
    pub fn dispatch_indirect<R>(
        &mut self,
        p: &ComputePipeline,
        root: GpuPtr<R>,
        args: GpuPtr<DispatchArgs>,
    ) {
        if self.bind_compute(p, root) {
            self.dispatch_indirect_bound(args);
        }
    }

    /// As [`Self::dispatch_indirect`], for a kernel declared with `ORR_ROOT_INLINE`.
    pub fn dispatch_indirect_inline<R: Pod>(
        &mut self,
        p: &ComputePipeline,
        root: &R,
        args: GpuPtr<DispatchArgs>,
    ) {
        if self.bind_compute_inline(p, root) {
            self.dispatch_indirect_bound(args);
        }
    }

    fn dispatch_indirect_bound(&mut self, args: GpuPtr<DispatchArgs>) {
        let shared = &self.queue.shared;
        let bytes = size_of::<DispatchArgs>() as u64;
        let (buffer, offset) = shared.locate(args.address(), bytes);
        if let Some(dac) = &shared.dac_fn {
            let info = vk::DispatchIndirect2InfoKHR::default()
                .address_range(address_range(args.address(), bytes))
                .address_flags(ADDRESS_FLAGS);
            // SAFETY: recording with a compute pipeline bound; the arguments lie in one buffer.
            unsafe { dac.cmd_dispatch_indirect2(self.cmd(), &info) };
            return;
        }
        // SAFETY: recording with a compute pipeline bound; the arguments lie in one buffer.
        unsafe {
            self.device()
                .cmd_dispatch_indirect(self.cmd(), buffer, offset);
        };
    }

    /// Copies `bytes` bytes between GPU allocations.
    pub fn copy(&mut self, dst: GpuPtr<u8>, src: GpuPtr<u8>, bytes: u64) {
        let shared = &self.queue.shared;
        let (s, so) = shared.locate(src.address(), bytes);
        let (d, d_off) = shared.locate(dst.address(), bytes);
        if let Some(dac) = &shared.dac_fn {
            let region = [vk::DeviceMemoryCopyKHR::default()
                .src_range(address_range(src.address(), bytes))
                .src_flags(ADDRESS_FLAGS)
                .dst_range(address_range(dst.address(), bytes))
                .dst_flags(ADDRESS_FLAGS)];
            let info = vk::CopyDeviceMemoryInfoKHR::default().regions(&region);
            // SAFETY: recording; both ranges lie inside live buffers.
            unsafe { dac.cmd_copy_memory(self.cmd(), Some(&info)) };
            return;
        }
        let region = [vk::BufferCopy2::default()
            .src_offset(so)
            .dst_offset(d_off)
            .size(bytes)];
        let info = vk::CopyBufferInfo2::default()
            .src_buffer(s)
            .dst_buffer(d)
            .regions(&region);
        // SAFETY: recording; both ranges lie inside live buffers.
        unsafe { self.device().cmd_copy_buffer2(self.cmd(), &info) };
    }

    /// Copies between `memory` and `region` of `t`, into the texture when `to_texture`.
    /// `row_texels`: texels from one row in memory to the next; 0 packs rows tightly.
    fn texture_copy(
        &self,
        t: &Texture,
        region: &TextureRegion,
        memory: GpuPtr<u8>,
        row_texels: u32,
        to_texture: bool,
    ) {
        let format = t.desc().format;
        let block = format.block_extent();
        assert!(
            row_texels == 0 || (row_texels >= region.extent[0] && row_texels.is_multiple_of(block)),
            "rows of {row_texels} texels for a region {} texels wide in {format:?}",
            region.extent[0]
        );
        let rows = TextureRegion {
            extent: [
                row_texels.max(region.extent[0]),
                region.extent[1],
                region.extent[2],
            ],
            ..*region
        };
        let bytes = rows.bytes(format);
        let shared = &self.queue.shared;
        let cmd = self.cmd();
        let layout = vk::ImageLayout::GENERAL;
        let (buffer, offset) = shared.locate(memory.address(), bytes);
        if let Some(dac) = &shared.dac_fn {
            let regions = [vk::DeviceMemoryImageCopyKHR::default()
                .address_range(address_range(memory.address(), bytes))
                .address_flags(ADDRESS_FLAGS)
                .address_row_length(row_texels)
                .image_subresource(t.layers(region))
                .image_layout(layout)
                .image_offset(vk_offset(region))
                .image_extent(vk_extent(region))];
            let info = vk::CopyDeviceMemoryImageInfoKHR::default()
                .image(t.image)
                .regions(&regions);
            // SAFETY: recording; the texture is in GENERAL and the range lies in one buffer.
            unsafe {
                if to_texture {
                    dac.cmd_copy_memory_to_image(cmd, Some(&info));
                } else {
                    dac.cmd_copy_image_to_memory(cmd, Some(&info));
                }
            }
            return;
        }
        let regions = [vk::BufferImageCopy2::default()
            .buffer_offset(offset)
            .buffer_row_length(row_texels)
            .image_subresource(t.layers(region))
            .image_offset(vk_offset(region))
            .image_extent(vk_extent(region))];
        let device = self.device();
        // SAFETY: recording; the texture is in GENERAL and the range lies in one buffer.
        unsafe {
            if to_texture {
                let info = vk::CopyBufferToImageInfo2::default()
                    .src_buffer(buffer)
                    .dst_image(t.image)
                    .dst_image_layout(layout)
                    .regions(&regions);
                device.cmd_copy_buffer_to_image2(cmd, &info);
            } else {
                let info = vk::CopyImageToBufferInfo2::default()
                    .src_image(t.image)
                    .src_image_layout(layout)
                    .dst_buffer(buffer)
                    .regions(&regions);
                device.cmd_copy_image_to_buffer2(cmd, &info);
            }
        }
    }

    /// Copies tightly packed texels from `src` into `region` of `dst`.
    pub fn copy_to_texture(&mut self, dst: &Texture, region: &TextureRegion, src: GpuPtr<u8>) {
        self.copy_rows_to_texture(dst, region, src, 0);
    }

    /// Copies texels from `src`, whose rows start `row_texels` texels apart (a multiple of the
    /// format's block width, at least the region's width), into `region` of `dst`: an edge
    /// tile of a cooked texture, whose rows keep the full tile width.
    pub fn copy_rows_to_texture(
        &mut self,
        dst: &Texture,
        region: &TextureRegion,
        src: GpuPtr<u8>,
        row_texels: u32,
    ) {
        self.texture_copy(dst, region, src, row_texels, true);
    }

    /// Copies `region` of `src` into `dst`, tightly packed.
    pub fn copy_from_texture(&mut self, dst: GpuPtr<u8>, src: &Texture, region: &TextureRegion) {
        self.texture_copy(src, region, dst, 0, false);
    }

    /// Decompresses up to `max_count` GDeflate 1.0 regions listed at `regions`, as many as the
    /// GPU-written `count` says. Each region decompresses to at most 65,536 bytes; its addresses
    /// are multiples of 4. Later reads of the output wait on a barrier from [`Stages::DECOMPRESS`].
    /// Needs [`Caps::memory_decompression`] and a graphics or compute queue.
    pub fn decompress(
        &mut self,
        regions: GpuPtr<DecompressRegion>,
        count: GpuPtr<u32>,
        max_count: u32,
    ) {
        let f = self
            .queue
            .shared
            .decompress_fn
            .as_ref()
            .expect("decompression needs Caps::memory_decompression");
        assert!(
            self.queue.shaders,
            "decompression runs on a graphics or compute queue"
        );
        let limit = self.queue.shared.caps.limits.max_decompress_regions;
        assert!(
            max_count <= limit,
            "{max_count} decompression regions, more than the device's {limit}"
        );
        let stride = size_of::<DecompressRegion>() as u32;
        let shared = &self.queue.shared;
        shared.locate(regions.address(), u64::from(max_count) * u64::from(stride));
        shared.locate(count.address(), 4);
        // SAFETY: recording on a graphics or compute queue with the extension enabled; the
        // regions and the count each lie in one buffer.
        unsafe {
            f.cmd_decompress_memory_indirect_count(
                self.cmd(),
                vk::MemoryDecompressionMethodFlagsEXT::GDEFLATE_1_0,
                regions.address().0,
                count.address().0,
                max_count,
                stride,
            );
        }
    }

    /// Copies the first `count` regions listed at `regions`, which the GPU may have written
    /// (ordered by a barrier with [`Hazards::DRAW_ARGUMENTS`]); later reads of the copied bytes
    /// wait on a barrier from [`Stages::TRANSFER`]. No two regions write the same byte or write
    /// bytes another reads. Needs [`Caps::indirect_copy`] and a graphics or compute queue.
    pub fn copy_indirect(&mut self, regions: GpuPtr<MemoryCopy>, count: u32) {
        let f = self.indirect_copy_fn();
        if count == 0 {
            return;
        }
        let stride = size_of::<MemoryCopy>() as u64;
        let bytes = stride * u64::from(count);
        self.queue.shared.locate(regions.address(), bytes);
        let info = vk::CopyMemoryIndirectInfoKHR::default()
            .copy_count(count)
            .copy_address_range(vk::StridedDeviceAddressRangeKHR {
                address: regions.address().0,
                size: bytes,
                stride,
            });
        // SAFETY: recording on a graphics or compute queue with the extension enabled; the
        // list lies in one buffer.
        unsafe { f.cmd_copy_memory_indirect(self.cmd(), &info) };
    }

    /// Copies the regions listed at `regions` into `dst`, one per entry of `layers`, which
    /// names the mip and layers region `i` writes; the GPU writes everything else of a
    /// region (ordered by a barrier with [`Hazards::DRAW_ARGUMENTS`]). Later reads wait on a
    /// barrier from [`Stages::TRANSFER`]. `dst` is in `GENERAL` and its format passes
    /// [`crate::Device::indirect_copy_format`]. Needs a graphics or compute queue.
    pub fn copy_to_texture_indirect(
        &mut self,
        dst: &Texture,
        regions: GpuPtr<TextureCopy>,
        layers: &[TextureLayers],
    ) {
        let f = self.indirect_copy_fn();
        let format = dst.desc().format;
        debug_assert!(
            indirect_copy_format(&self.queue.shared, format),
            "indirect copies into {format:?} textures are not supported"
        );
        if layers.is_empty() {
            return;
        }
        let subresources: Vec<vk::ImageSubresourceLayers> = layers
            .iter()
            .map(|l| {
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(l.mip)
                    .base_array_layer(l.base_layer)
                    .layer_count(l.layers)
            })
            .collect();
        let stride = size_of::<TextureCopy>() as u64;
        let bytes = stride * layers.len() as u64;
        self.queue.shared.locate(regions.address(), bytes);
        let info = vk::CopyMemoryToImageIndirectInfoKHR::default()
            .copy_address_range(vk::StridedDeviceAddressRangeKHR {
                address: regions.address().0,
                size: bytes,
                stride,
            })
            .dst_image(dst.image)
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .image_subresources(&subresources);
        // SAFETY: recording on a graphics or compute queue with the extension enabled; the
        // texture is in GENERAL and the list lies in one buffer.
        unsafe { f.cmd_copy_memory_to_image_indirect(self.cmd(), &info) };
    }

    fn indirect_copy_fn(&self) -> &'q lye::khr::copy_memory_indirect::Device {
        let shared = &self.queue.shared;
        let f = shared
            .indirect_copy_fn
            .as_ref()
            .expect("indirect copies need Caps::indirect_copy");
        assert!(
            self.queue.shaders,
            "indirect copies run on a graphics or compute queue"
        );
        f
    }

    /// Occupancy priority (0 lowest, 0.5 the default, 1 highest) and throttling (0 none, 1 the
    /// most) of the dispatches recorded after it in this list, against work running beside them on
    /// other queues. Does nothing without [`Caps::occupancy_priority`].
    pub fn set_occupancy(&mut self, priority: f32, throttling: f32) {
        assert!(
            (0.0..=1.0).contains(&priority) && (0.0..=1.0).contains(&throttling),
            "occupancy priority {priority} and throttling {throttling} outside 0..=1"
        );
        let Some(f) = &self.queue.shared.occupancy_fn else {
            return;
        };
        assert!(
            self.queue.shaders,
            "occupancy priority needs a compute queue"
        );
        let params = vk::ComputeOccupancyPriorityParametersNV::default()
            .occupancy_priority(priority)
            .occupancy_throttling(throttling);
        // SAFETY: recording on a compute queue with the extension enabled.
        unsafe { f.cmd_set_compute_occupancy_priority(self.cmd(), &params) };
    }

    /// Names what is recorded from here to the next label or pass, or to the list's end, for
    /// captures, [`crate::Device::diagnostics_report`] and crash dumps, as a pass does, but
    /// without a pass's timings. The open label's own name leaves it open. Panics inside a pass.
    pub fn label(&mut self, name: &'static str) {
        assert!(!self.open, "label {name} inside a pass");
        if self.label == Some(name) {
            return;
        }
        self.end_label();
        self.begin_mark(name);
        self.label = Some(name);
    }

    /// The open label.
    pub(crate) fn open_label(&self) -> Option<&'static str> {
        self.label
    }

    fn end_label(&mut self) {
        if self.label.take().is_some() {
            self.end_mark();
        }
    }

    fn begin_mark(&mut self, name: &'static str) {
        let label = CString::new(name).unwrap_or_default();
        let mark = Mark::new(self.queue.kind, name);
        let cmd = self.cmd();
        // SAFETY: recording.
        unsafe {
            self.queue.shared.debug_fn.cmd_begin_debug_utils_label(
                cmd,
                &vk::DebugUtilsLabelEXT::default().label_name(&label),
            );
        }
        self.queue.shared.write_mark(cmd, mark.id, false);
        self.marks.push(mark);
    }

    fn end_mark(&mut self) {
        let shared = &self.queue.shared;
        let cmd = self.cmd();
        shared.write_mark(cmd, self.marks.last().expect("an open mark").id, true);
        // SAFETY: recording; the list began the label.
        unsafe { shared.debug_fn.cmd_end_debug_utils_label(cmd) };
    }

    /// Opens a named pass: a debug label and GPU timestamps, and with `stats` shader invocation
    /// counts. Passes do not nest; [`crate::Device::pass_results`] reads them. Inside a counter
    /// frame on this list's queue the pass is also a counter range, and is timed exactly
    /// ([`Self::set_exact_timing`]). With [`crate::Diagnostics::Checkpoints`] or
    /// [`crate::Diagnostics::Aftermath`] the pass's begin and end are also marked for
    /// [`crate::Device::diagnostics_report`] and crash dumps.
    pub fn begin_pass(&mut self, name: &'static str, stats: bool) {
        assert!(!self.open, "pass {name} begun inside another pass");
        self.end_label();
        let index = self.passes.len() as u32;
        self.begin_mark(name);
        let cmd = self.cmd();
        #[cfg(feature = "nsight-perf")]
        let counters = self
            .queue
            .shared
            .perf
            .as_ref()
            .and_then(|p| p.push_range(self.queue.kind, cmd, name));
        let counted = cfg_select! {
            feature = "nsight-perf" => counters.is_some(),
            _ => false,
        };
        let exact = self.res().timestamps.is_some() && (self.exact || counted);
        if exact {
            self.drain(name);
        }
        let d = &self.queue.shared.device;
        let res = self.res.as_mut().unwrap();
        let timestamp = res.timestamps.as_mut().map(|q| q.slot(d, 2 * index));
        if let Some((pool, query)) = timestamp {
            // SAFETY: recording; the query is reset.
            unsafe {
                d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, pool, query);
            }
        }
        self.passes.push(PassRecord {
            name,
            stats: self.stats_queries..self.stats_queries,
            exact,
            #[cfg(feature = "nsight-perf")]
            counters,
        });
        self.open = true;
        if stats {
            self.begin_statistics();
        }
    }

    /// Times the passes begun after it exactly while `exact`, until it is called again: each
    /// pass's begin and end timestamps wait for everything before them on the queue to
    /// finish, so the pass's time is its own work's, whole. Without it a pass's end timestamp
    /// can be written before its last workgroups finish, and its begin timestamp before the
    /// work ahead of it does, so time moves between passes. An exact pass overlaps nothing
    /// else on this queue, so it costs the overlap the queue would otherwise find; work on
    /// other queues still runs beside it. [`PassResult::exact`](crate::PassResult::exact) says
    /// which passes were timed so. Exact passes begin and end outside rendering.
    pub fn set_exact_timing(&mut self, exact: bool) {
        self.exact = exact;
    }

    /// Waits for everything recorded and submitted before on this queue, before an exact
    /// pass's timestamp.
    fn drain(&mut self, name: &str) {
        assert!(
            self.rendering.is_none(),
            "the exactly timed pass {name} begins or ends inside rendering"
        );
        // NVIDIA's driver writes a timestamp after an execution-only barrier without waiting
        // for the work before it; a barrier with memory accesses makes it wait.
        self.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
    }

    /// Closes the pass [`Self::begin_pass`] opened.
    pub fn end_pass(&mut self) {
        assert!(self.open, "end_pass without begin_pass");
        let index = self.passes.len() as u32 - 1;
        let &PassRecord { name, exact, .. } = self.passes.last().unwrap();
        self.end_statistics();
        if exact {
            self.drain(name);
        }
        let d = &self.queue.shared.device;
        let res = self.res.as_mut().unwrap();
        let cmd = res.cmd;
        let timestamp = res.timestamps.as_mut().map(|q| q.slot(d, 2 * index + 1));
        // SAFETY: recording; the pass's queries were begun in this list.
        unsafe {
            if let Some((pool, query)) = timestamp {
                d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, pool, query);
            }
            #[cfg(feature = "nsight-perf")]
            if self.passes[index as usize]
                .counters
                .as_ref()
                .is_some_and(|c| c.ranged)
                && let Some(p) = &self.queue.shared.perf
            {
                p.pop_range(cmd);
            }
        }
        self.end_mark();
        self.open = false;
    }
}

impl Drop for CommandList<'_> {
    fn drop(&mut self) {
        let shared = &self.queue.shared;
        self.queue.lose(std::mem::take(&mut self.discards));
        if let Some(res) = self.res.take() {
            self.queue.recycle(res);
        }
        if let Some(seq) = self.seq.take() {
            shared.lists.lock().unwrap().dropped(seq);
        }
        for lost in &self.lost {
            lost.store(true, Ordering::Relaxed);
        }
    }
}

fn store_op(store: StoreOp) -> vk::AttachmentStoreOp {
    match store {
        StoreOp::Store => vk::AttachmentStoreOp::STORE,
        StoreOp::Discard => vk::AttachmentStoreOp::DONT_CARE,
        StoreOp::None => vk::AttachmentStoreOp::NONE,
    }
}

fn vk_stages(s: Stages, caps: &Caps) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as P;
    if s.contains(Stages::ALL) {
        // ALL_COMMANDS covers every queue command but not host access.
        return if s.contains(Stages::HOST) {
            P::ALL_COMMANDS | P::HOST
        } else {
            P::ALL_COMMANDS
        };
    }
    let mut out = P::NONE;
    for (flag, stages) in [
        (
            Stages::TRANSFER,
            if caps.cooperative_vector.is_empty() {
                P::ALL_TRANSFER
            } else {
                P::ALL_TRANSFER | P::CONVERT_COOPERATIVE_VECTOR_MATRIX_NV
            },
        ),
        (Stages::COMPUTE, P::COMPUTE_SHADER),
        (Stages::TASK, P::TASK_SHADER_EXT),
        (Stages::MESH, P::MESH_SHADER_EXT),
        (Stages::VERTEX, P::VERTEX_SHADER),
        (Stages::PIXEL, P::FRAGMENT_SHADER),
        (
            Stages::RAY,
            if caps.ray_dispatch {
                P::RAY_TRACING_SHADER_KHR
            } else {
                P::NONE
            },
        ),
        (Stages::COLOR_OUT, P::COLOR_ATTACHMENT_OUTPUT),
        (
            Stages::DEPTH,
            P::EARLY_FRAGMENT_TESTS | P::LATE_FRAGMENT_TESTS,
        ),
        (Stages::AS_BUILD, P::ACCELERATION_STRUCTURE_BUILD_KHR),
        (Stages::HOST, P::HOST),
        (
            Stages::DECOMPRESS,
            if caps.memory_decompression {
                P::MEMORY_DECOMPRESSION_EXT
            } else {
                P::NONE
            },
        ),
        (
            Stages::PREPROCESS,
            if caps.generated_commands {
                P::COMMAND_PREPROCESS_EXT
            } else {
                P::NONE
            },
        ),
    ] {
        if s.contains(flag) {
            out |= stages;
        }
    }
    out
}
