use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::Pod;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4RenderCommandEncoder,
    MTL4TimestampGranularity, MTL4VisibilityOptions, MTLBuffer, MTLComputePipelineState, MTLDevice,
    MTLSize, MTLStages,
};

use super::device::Shared;
use super::io::IoLoad;
use super::memory::{Allocation, malloc};
use super::mesh::PendingPass;
use super::pipeline::ComputePipeline;
use super::queue::{Queue, TimestampRing};
use super::texture::Texture;
use super::{lock, not_implemented};
use crate::clusters::{BUILDS_PER_STEP, Clusters, HostStep};
use crate::command::check_groups;
use crate::{
    ClusterCaps, DecompressRegion, DispatchArgs, Error, GpuAddress, GpuPtr, Hazards, MemoryCopy,
    MemoryKind, QueueKind, Stages, TextureCopy, TextureLayers,
};

/// Bytes of a block that inline roots are copied into at least.
const INLINE_BLOCK: u64 = 64 << 10;

type ComputeEncoder = ProtocolObject<dyn MTL4ComputeCommandEncoder>;
pub(super) type RenderEncoder = ProtocolObject<dyn MTL4RenderCommandEncoder>;

/// The encoder commands go into now. Render encoders open and close within one command.
pub(super) enum Encoder {
    None,
    Compute(Retained<ComputeEncoder>),
}

/// A recorded command: what it encodes, run when its command buffer is encoded.
pub(super) type Command = Box<dyn FnOnce(&mut Encoding)>;

type CommandBuffer = Retained<ProtocolObject<dyn MTL4CommandBuffer>>;

/// The commands of one command buffer and the CPU step that follows it.
pub(super) struct Segment {
    pub(super) commands: Vec<Command>,
    pub(super) step: Option<HostStep>,
    /// The pass open where the segment starts, when a CPU step splits it: its command buffer
    /// opens the pass's debug group again and labels its encoders.
    pub(super) pass: Option<&'static str>,
}

/// A command buffer being encoded from a segment's commands.
pub(super) struct Encoding {
    pub(super) buffer: CommandBuffer,
    /// Buffer 0 holds the root, 1 the texture view pool's base ID, 2 the sampler IDs; a ray
    /// tracing launch's 3 its launch block, which its root follows.
    pub(super) table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    encoder: Encoder,
    /// The open pass or label, which labels the encoders it opens, as profilers list work by
    /// encoder.
    pass: Option<&'static str>,
    /// Stages the next encoder waits for, and its stages that wait: a queue barrier. It takes
    /// in every barrier recorded while an encoder is open, since work in later encoders comes
    /// after that encoder's work.
    pending: Option<(MTLStages, MTLStages)>,
    /// What the open compute encoder has recorded.
    open: OpenEncoder,
}

/// The state of an open compute encoder.
#[derive(Default)]
struct OpenEncoder {
    /// Barriers recorded since its last command, applied before its next. Barriers with no
    /// work between them combine, as they do on Vulkan.
    held: Option<(MTLStages, MTLStages)>,
    /// Its queue barriers, as the stages they wait for and the stages that wait: work in
    /// earlier encoders they already order before its work.
    waits: Vec<(MTLStages, MTLStages)>,
    /// Its acceleration-structure builds.
    builds: usize,
    /// It writes textures by other addresses than their own, which later work sees only past
    /// its end: encoder barriers flush without aliases.
    aliased: bool,
}

impl Encoding {
    pub(super) fn end_encoder(&mut self) {
        let open = std::mem::take(&mut self.open);
        match std::mem::replace(&mut self.encoder, Encoder::None) {
            Encoder::None => {}
            Encoder::Compute(e) => {
                if open.aliased {
                    e.barrierAfterStages_beforeQueueStages_visibilityOptions(
                        MTLStages::All,
                        MTLStages::All,
                        MTL4VisibilityOptions::Device | MTL4VisibilityOptions::ResourceAlias,
                    );
                }
                e.endEncoding();
            }
        }
    }

    /// The compute encoder, for a command that writes a texture by other addresses than its own.
    /// A barrier after it ends the encoder.
    pub(super) fn compute_aliased(&mut self) -> Retained<ComputeEncoder> {
        let e = self.compute();
        self.open.aliased = true;
        e
    }

    /// Applies the pending queue barrier to a new encoder.
    pub(super) fn open_barrier(&mut self, encoder: &ProtocolObject<dyn MTL4CommandEncoder>) {
        if let Some((after_queue, before)) = self.pending.take() {
            encoder.barrierAfterQueueStages_beforeStages_visibilityOptions(
                after_queue,
                before,
                MTL4VisibilityOptions::Device,
            );
        }
    }

    /// Labels a new encoder with the open pass or label.
    pub(super) fn label(&self, encoder: &ProtocolObject<dyn MTL4CommandEncoder>) {
        if let Some(name) = self.pass {
            encoder.setLabel(Some(&NSString::from_str(name)));
        }
    }

    /// The compute encoder, opened if another or none is open, with the barriers recorded
    /// since its last command applied.
    pub(super) fn compute(&mut self) -> Retained<ComputeEncoder> {
        if let Encoder::Compute(e) = &self.encoder {
            let e = e.clone();
            if let Some((before, after)) = self.open.held.take() {
                self.order_within(&e, before, after);
            }
            return e;
        }
        let e = autoreleasepool(|_| self.buffer.computeCommandEncoder())
            .expect("computeCommandEncoder");
        self.open.waits.extend(self.pending);
        self.open_barrier(ProtocolObject::from_ref(&*e));
        self.label(ProtocolObject::from_ref(&*e));
        e.setArgumentTable(Some(&self.table));
        self.encoder = Encoder::Compute(e.clone());
        e
    }

    /// A fresh compute encoder, with the pending barrier, that holds a 4-byte copy within
    /// `scratch` (8 bytes at an offset of a buffer): Metal drops an encoder without work, and
    /// the barriers and timestamps on it with it.
    pub(super) fn carrier(&mut self, scratch: &Scratch) -> Retained<ComputeEncoder> {
        self.end_encoder();
        let e = self.compute();
        let (b, at) = (&scratch.0, scratch.1 as usize);
        // SAFETY: both halves of 8 bytes of inline memory the list keeps.
        unsafe {
            e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(b, at, b, at + 4, 4);
        }
        e
    }

    /// Orders work of `before` stages recorded so far before work of `after` stages recorded
    /// later. The open compute encoder stays open unless it wrote aliased textures: the barrier
    /// applies to its next command, and to the encoders that open after it.
    fn barrier(&mut self, before: MTLStages, after: MTLStages) {
        if self.open.aliased {
            self.end_encoder();
        }
        join(&mut self.pending, before, after);
        if matches!(self.encoder, Encoder::Compute(_)) {
            join(&mut self.open.held, before, after);
        }
    }

    /// Makes `e`'s later work of `after` stages wait for its earlier work of `before` stages,
    /// with an encoder barrier, and for earlier encoders' work, with a queue barrier unless
    /// one on `e` already orders it.
    fn order_within(&mut self, e: &ComputeEncoder, before: MTLStages, after: MTLStages) {
        let after = after & COMPUTE_STAGES;
        if after.is_empty() {
            return;
        }
        let inside = before & COMPUTE_STAGES;
        if !inside.is_empty() {
            e.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                inside,
                after,
                MTL4VisibilityOptions::Device,
            );
        }
        let waited = |&(b, a): &(MTLStages, MTLStages)| b.contains(before) && a.contains(after);
        if !self.open.waits.iter().any(waited) {
            e.barrierAfterQueueStages_beforeStages_visibilityOptions(
                before,
                after,
                MTL4VisibilityOptions::Device,
            );
            self.open.waits.push((before, after));
        }
    }
}

/// Adds a barrier from `before` to `after` stages to `barrier`.
fn join(barrier: &mut Option<(MTLStages, MTLStages)>, before: MTLStages, after: MTLStages) {
    let (b, a) = barrier.get_or_insert((MTLStages::empty(), MTLStages::empty()));
    *b |= before;
    *a |= after;
}

/// Eight bytes of a list's inline memory, as its buffer and offset, for [`Encoding::carrier`].
pub(super) struct Scratch(super::Obj<super::Buffer>, u64);

/// What a list encodes with and copies inline roots into. Its queue hands it to a later list once
/// the GPU has run this one: a new allocator takes its memory from the system again.
pub(super) struct ListResources {
    allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    /// The command buffers encoded so far.
    encoded: Vec<CommandBuffer>,
    /// What inline roots are copied into, and the block and byte the next one goes to.
    inline: Vec<Allocation<u8>>,
    inline_at: (usize, u64),
}

// SAFETY: one list at a time holds them, and the objects may be used from any thread, one at a
// time.
unsafe impl Send for ListResources {}

impl ListResources {
    fn new(shared: &Shared, kind: QueueKind) -> Result<Self, Error> {
        let allocator = shared
            .device
            .newCommandAllocator()
            .ok_or_else(|| Error::Metal {
                call: "newCommandAllocator",
                message: format!("{kind:?} queue command list"),
            })?;
        let desc = MTL4ArgumentTableDescriptor::new();
        desc.setMaxBufferBindCount(4);
        let table = shared
            .device
            .newArgumentTableWithDescriptor_error(&desc)
            .map_err(|e| super::device::metal_error("newArgumentTableWithDescriptor", &e))?;
        let b = &shared.bindings;
        // SAFETY: both addresses are of live device buffers the residency set holds.
        unsafe {
            table.setAddress_atIndex(b.pool_base.gpuAddress(), 1);
            table.setAddress_atIndex(b.samplers.gpuAddress(), 2);
        }
        Ok(Self {
            allocator,
            table,
            encoded: Vec::new(),
            inline: Vec::new(),
            inline_at: (0, 0),
        })
    }

    /// The device address of a copy of `parts` one after another, at a multiple of 16.
    fn inline_parts(&mut self, shared: &Arc<Shared>, parts: &[&[u8]]) -> u64 {
        let bytes: usize = parts.iter().map(|p| p.len()).sum();
        let len = (bytes as u64).next_multiple_of(16);
        let (block, at) = &mut self.inline_at;
        while (self.inline.get(*block)).is_some_and(|b| *at + len > b.size()) {
            (*block, *at) = (*block + 1, 0);
        }
        if *block == self.inline.len() {
            let (kind, size) = (MemoryKind::Upload, len.max(INLINE_BLOCK));
            let new = malloc::<u8>(shared, kind, size, "inline roots", false);
            self.inline.push(new.expect("inline root block"));
        }
        let to = &mut self.inline[*block];
        let address = to.gpu().address().0 + *at;
        let mut mapped = &mut to.as_mut_slice().expect("mapped")[*at as usize..][..bytes];
        for p in parts {
            mapped
                .split_off_mut(..p.len())
                .expect("room for the parts")
                .copy_from_slice(p);
        }
        *at += len;
        address
    }

    /// Makes them ready for another list, once the GPU has run what they encoded.
    fn reset(&mut self) {
        self.encoded.clear();
        self.allocator.reset();
        self.inline_at = (0, 0);
    }
}

/// What a list's commands use until its submit completes.
pub(super) struct Finished {
    /// The list's segments in order, not yet encoded.
    pub(super) segments: Vec<Segment>,
    pub(super) resources: ListResources,
    pub(super) keep: Vec<Box<dyn Any + Send>>,
    /// File loads not yet encoded.
    pub(super) loads: Vec<IoLoad>,
    /// The list's passes: each name and the sequence number of its begin timestamp.
    pub(super) passes: Vec<(&'static str, u64)>,
    /// The list's sequence number in the device's open lists.
    pub(super) seq: u64,
}

// SAFETY: a finished list moves to the thread that commits it, encodes there and is dropped on
// whichever thread frees memory. Its commands capture Metal objects, which may be used from
// any thread one at a time, plain values, and the `Send` closures of `metal_raw`.
unsafe impl Send for Finished {}

impl Finished {
    /// Encodes segment `index`'s commands into a new command buffer, which the list keeps.
    /// Each segment is encoded once the CPU step before it has run.
    pub(super) fn encode(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        index: usize,
        segment: Segment,
    ) -> CommandBuffer {
        let buffer = device.newCommandBuffer().expect("newCommandBuffer");
        buffer.beginCommandBufferWithAllocator(&self.resources.allocator);
        let mut e = Encoding {
            buffer,
            table: self.resources.table.clone(),
            encoder: Encoder::None,
            pass: segment.pass,
            // Sparse mapping updates queued before the list come first; after a CPU step, the
            // step's work does.
            pending: Some(if index == 0 {
                (MTLStages::ResourceState, MTLStages::All)
            } else {
                (MTLStages::All, MTLStages::All)
            }),
            open: OpenEncoder::default(),
        };
        if let Some(name) = segment.pass {
            e.buffer.pushDebugGroup(&NSString::from_str(name));
        }
        for c in segment.commands {
            c(&mut e);
        }
        e.end_encoder();
        // A debug group stays within its command buffer; the next segment opens it again.
        if e.pass.is_some() {
            e.buffer.popDebugGroup();
        }
        e.buffer.endCommandBuffer();
        self.resources.encoded.push(e.buffer.clone());
        e.buffer
    }
}

/// A one-shot command list for one queue. Record on any thread, then hand it to the queue's
/// owner for [`Queue::submit`]. Dropping it unsubmitted discards it. It names memory and
/// objects without holding them, so what is dropped while it is open lives until its submit
/// has completed, or until it is dropped unsubmitted.
pub struct CommandList<'q> {
    pub(super) queue: &'q Queue,
    /// Until `finish` takes them.
    resources: Option<ListResources>,
    /// The commands since the last CPU step.
    commands: Vec<Command>,
    /// The render pass between `begin_rendering` and `end_rendering`.
    pub(super) pass: Option<PendingPass>,
    pub(super) keep: Vec<Box<dyn Any + Send>>,
    /// File loads, which run before the list's commands.
    pub(super) loads: Vec<IoLoad>,
    /// The segments before `commands`, each with the CPU step that follows it.
    segments: Vec<Segment>,
    /// Each pass's name and the sequence number of its begin timestamp in the device's
    /// timestamp ring.
    passes: Vec<(&'static str, u64)>,
    /// A pass is open.
    in_pass: bool,
    /// The open label.
    label: Option<&'static str>,
    /// The pass or label open where `commands` start.
    segment_pass: Option<&'static str>,
    /// The list's sequence number in the device's open lists, until `finish` takes it.
    seq: Option<u64>,
    /// Why what was recorded is not whole.
    failed: Option<Error>,
    /// Set when the list ends without a submit.
    lost: Vec<Arc<AtomicBool>>,
}

// SAFETY: one thread at a time records a list: `CommandList` is not `Sync` and every method
// takes `&mut self`; its commands capture what `Finished` says.
unsafe impl Send for CommandList<'_> {}

impl<'q> CommandList<'q> {
    pub(super) fn new(queue: &'q Queue) -> Result<Self, Error> {
        let shared = &queue.shared;
        let completed = queue.completed();
        let resources = match queue.reuse_list(completed) {
            Some(mut r) => {
                r.reset();
                r
            }
            None => ListResources::new(shared, queue.kind)?,
        };
        let seq = lock(&shared.lists).open(queue.timeline(), completed);
        Ok(Self {
            queue,
            resources: Some(resources),
            commands: Vec::new(),
            pass: None,
            keep: Vec::new(),
            loads: Vec::new(),
            segments: Vec::new(),
            passes: Vec::new(),
            in_pass: false,
            label: None,
            segment_pass: None,
            seq: Some(seq),
            failed: None,
            lost: Vec::new(),
        })
    }

    /// What a pipeline is made of, or none where it could not be made, which fails the list's
    /// submit.
    pub(super) fn usable<T>(&mut self, made: Result<T, Error>) -> Option<T> {
        made.map_err(|e| self.fail(e)).ok()
    }

    /// Ends recording; the queue encodes and commits the segments and keeps the rest until
    /// the submit completes.
    pub(super) fn finish(mut self) -> Finished {
        let mut segments = std::mem::take(&mut self.segments);
        segments.push(Segment {
            commands: std::mem::take(&mut self.commands),
            step: None,
            pass: self.segment_pass,
        });
        Finished {
            segments,
            resources: self.resources.take().expect("a list is finished once"),
            keep: std::mem::take(&mut self.keep),
            loads: std::mem::take(&mut self.loads),
            passes: std::mem::take(&mut self.passes),
            seq: self.seq.take().expect("a list is finished once"),
        }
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

    /// The name of the open pass or label.
    fn open_pass(&self) -> Option<&'static str> {
        if self.in_pass {
            Some(self.passes.last().unwrap().0)
        } else {
            self.label
        }
    }

    /// What orr's stand-ins for cluster acceleration structures need of the device.
    pub(crate) fn clusters(&self) -> (Arc<Shared>, Arc<Clusters>) {
        (
            Arc::clone(&self.queue.shared),
            Arc::clone(&self.queue.clusters),
        )
    }

    pub(crate) fn queue_kind(&self) -> QueueKind {
        self.queue.kind
    }

    pub(crate) fn cluster_caps(&self) -> ClusterCaps {
        self.queue.shared.caps.cluster
    }

    /// Ends the command buffer so far and leaves `step` to the CPU before what follows: the
    /// queue runs it once the GPU has completed this list's work so far and commits what it
    /// records before the rest. Later commands wait for all of it.
    ///
    /// What a list records after a step is encoded only once the step has run. Metal resolves
    /// acceleration-structure IDs through a table that grows as structures are created, and work
    /// encoded before a growth misses IDs past the old size, so work encoded before a step would
    /// miss the structures the step creates.
    pub(crate) fn split(&mut self, step: HostStep) {
        assert!(self.pass.is_none(), "a CPU step inside rendering");
        self.segments.push(Segment {
            commands: std::mem::take(&mut self.commands),
            step: Some(step),
            pass: self.segment_pass,
        });
        self.segment_pass = self.open_pass();
    }

    /// Records `command`, which encodes in order with the list's other commands.
    pub(super) fn record(&mut self, command: impl FnOnce(&mut Encoding) + 'static) {
        self.commands.push(Box::new(command));
    }

    /// Records `command` into the compute encoder, opened if another or none is open, with
    /// the list's argument table.
    pub(super) fn compute(
        &mut self,
        command: impl FnOnce(&ComputeEncoder, &ProtocolObject<dyn MTL4ArgumentTable>) + 'static,
    ) {
        self.record(move |e| {
            let encoder = e.compute();
            command(&encoder, &e.table);
        });
    }

    /// Records `command`, which encodes an acceleration-structure build, into the compute
    /// encoder, as [`Self::compute`] does, but in a fresh one when the open one holds
    /// [`BUILDS_PER_STEP`] builds.
    pub(super) fn build(&mut self, command: impl FnOnce(&ComputeEncoder) + 'static) {
        self.record(move |e| {
            if e.open.builds == BUILDS_PER_STEP {
                e.end_encoder();
            }
            let encoder = e.compute();
            e.open.builds += 1;
            command(&encoder);
        });
    }

    /// Eight bytes of inline memory for [`Encoding::carrier`].
    pub(super) fn scratch(&mut self) -> Scratch {
        let at = self.inline_bytes(&[0; 8]);
        let (b, offset) = self.queue.shared.locate(GpuAddress(at), 8);
        Scratch(b, offset)
    }

    /// The device address of a copy of `bytes`, for an inline root.
    pub(super) fn inline_bytes(&mut self, bytes: &[u8]) -> u64 {
        self.inline_parts(&[bytes])
    }

    /// As [`Self::inline_bytes`], for `parts` one after another.
    pub(super) fn inline_parts(&mut self, parts: &[&[u8]]) -> u64 {
        let resources = self.resources.as_mut().expect("a list that records");
        resources.inline_parts(&self.queue.shared, parts)
    }

    /// Makes work of `before` stages, and its writes, visible to work of `after` stages
    /// recorded later on this queue. Work in one compute encoder stays in it, ordered by
    /// encoder barriers.
    pub fn barrier(&mut self, before: Stages, after: Stages, hazards: Hazards) {
        let (mut b, mut a) = (mtl_stages(before), mtl_stages(after));
        if hazards.contains(Hazards::ACCEL_STRUCT) {
            b |= MTLStages::AccelerationStructure;
        }
        // Indirect dispatches, ray launches and `mesh.rs`'s draw gates, which draws with a count
        // go through, read their arguments in the dispatch stage; other draws read theirs in
        // their own stages, which `after` names.
        if hazards.contains(Hazards::DRAW_ARGUMENTS) {
            a |= MTLStages::Dispatch;
        }
        if b.is_empty() || a.is_empty() {
            return;
        }
        self.record(move |e| e.barrier(b, a));
    }

    /// Nothing on Metal: textures have no layouts.
    pub fn discard(&mut self, t: &Texture) {
        let _ = t;
    }

    /// Nothing on Metal: textures have no layouts.
    pub fn discard_after_use(&mut self, t: &Texture) {
        let _ = t;
    }

    /// Runs `p` over `groups` workgroups, at most 65,535 along an axis, with the root at `root`.
    #[track_caller]
    pub fn dispatch<R>(&mut self, p: &ComputePipeline, root: GpuPtr<R>, groups: [u32; 3]) {
        root_in_memory(p);
        self.dispatch_at(p, root.address().0, groups);
    }

    /// Runs `p`, whose kernel holds its root inline (`ORR_ROOT_INLINE`), with `root`.
    #[track_caller]
    pub fn dispatch_inline<R: Pod>(&mut self, p: &ComputePipeline, root: &R, groups: [u32; 3]) {
        root_inline::<R>(p);
        let address = self.inline_bytes(bytemuck::bytes_of(root));
        self.dispatch_at(p, address, groups);
    }

    #[track_caller]
    fn dispatch_at(&mut self, p: &ComputePipeline, root: u64, groups: [u32; 3]) {
        check_groups(groups);
        let workgroup = p.workgroup();
        let Some(bind) = self.bind_compute(p, root) else {
            return;
        };
        self.compute(move |e, table| {
            bind(e, table);
            e.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(workgroup));
        });
    }

    /// What binds `p` and the root at `root` in the compute encoder, for a dispatch's command
    /// to run first; none where `p` could not be made.
    fn bind_compute(
        &mut self,
        p: &ComputePipeline,
        root: u64,
    ) -> Option<impl FnOnce(&ComputeEncoder, &ProtocolObject<dyn MTL4ArgumentTable>) + use<>> {
        let state = self.usable(p.raw())?.clone();
        self.keep.push(Box::new(state.clone()));
        Some(
            move |e: &ComputeEncoder, table: &ProtocolObject<dyn MTL4ArgumentTable>| {
                e.setComputePipelineState(&state);
                // SAFETY: the root's address is the caller's to keep valid until the submit
                // completes, as on every backend.
                unsafe { table.setAddress_atIndex(root, 0) };
                e.setArgumentTable(Some(table));
            },
        )
    }

    /// Runs one of orr_gpu's own pipeline states over `groups` workgroups of `workgroup`
    /// threads, with a copy of `root` as its root.
    pub(super) fn dispatch_state(
        &mut self,
        state: &super::Obj<ProtocolObject<dyn MTLComputePipelineState>>,
        root: &[u8],
        groups: [u32; 3],
        workgroup: [u32; 3],
    ) {
        let address = self.inline_bytes(root);
        let s = state.clone();
        self.compute(move |e, table| {
            e.setComputePipelineState(&s);
            // SAFETY: the root copy lives in the list's inline blocks until the submit
            // completes.
            unsafe { table.setAddress_atIndex(address, 0) };
            e.setArgumentTable(Some(table));
            e.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(workgroup));
        });
        self.keep.push(Box::new(state.clone()));
    }

    /// Runs `p` over the workgroup counts the GPU reads from `args`.
    pub fn dispatch_indirect<R>(
        &mut self,
        p: &ComputePipeline,
        root: GpuPtr<R>,
        args: GpuPtr<DispatchArgs>,
    ) {
        root_in_memory(p);
        self.dispatch_indirect_at(p, root.address().0, args);
    }

    /// [`CommandList::dispatch_indirect`] for kernels that hold the root inline.
    pub fn dispatch_indirect_inline<R: Pod>(
        &mut self,
        p: &ComputePipeline,
        root: &R,
        args: GpuPtr<DispatchArgs>,
    ) {
        root_inline::<R>(p);
        let root = self.inline_bytes(bytemuck::bytes_of(root));
        self.dispatch_indirect_at(p, root, args);
    }

    fn dispatch_indirect_at(&mut self, p: &ComputePipeline, root: u64, args: GpuPtr<DispatchArgs>) {
        let shared = &self.queue.shared;
        shared.locate(args.address(), size_of::<DispatchArgs>() as u64);
        let (workgroup, args) = (p.workgroup(), args.address().0);
        let Some(bind) = self.bind_compute(p, root) else {
            return;
        };
        self.compute(move |e, table| {
            bind(e, table);
            // SAFETY: `args` lies within a live buffer (checked by `locate`).
            unsafe {
                e.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                    args,
                    size(workgroup),
                );
            }
        });
    }

    /// Copies `bytes` bytes from `src` to `dst`.
    pub fn copy(&mut self, dst: GpuPtr<u8>, src: GpuPtr<u8>, bytes: u64) {
        let shared = &self.queue.shared;
        let (sb, so) = shared.locate(src.address(), bytes);
        let (db, d) = shared.locate(dst.address(), bytes);
        self.compute(move |e, _| {
            // SAFETY: both ranges lie within live buffers (checked by `locate`).
            unsafe {
                e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &sb,
                    so as usize,
                    &db,
                    d as usize,
                    bytes as usize,
                );
            }
        });
    }

    /// Panics: Metal reports
    /// [`Caps::memory_decompression`](crate::Caps::memory_decompression) false.
    pub fn decompress(
        &mut self,
        regions: GpuPtr<DecompressRegion>,
        count: GpuPtr<u32>,
        max_count: u32,
    ) {
        let _ = (regions, count, max_count);
        not_implemented("CommandList::decompress")
    }

    /// Panics: Metal reports [`Caps::indirect_copy`](crate::Caps::indirect_copy) false.
    pub fn copy_indirect(&mut self, regions: GpuPtr<MemoryCopy>, count: u32) {
        let _ = (regions, count);
        not_implemented("CommandList::copy_indirect")
    }

    /// Panics: Metal has no indirect copies.
    pub fn copy_to_texture_indirect(
        &mut self,
        dst: &Texture,
        regions: GpuPtr<TextureCopy>,
        layers: &[TextureLayers],
    ) {
        let _ = (dst, regions, layers);
        not_implemented("CommandList::copy_to_texture_indirect")
    }

    /// Nothing on Metal.
    pub fn set_occupancy(&mut self, priority: f32, throttling: f32) {
        let _ = (priority, throttling);
    }

    /// Names what is recorded from here to the next label or pass, or to the list's end, for
    /// captures and traces, as a pass does, but without a pass's timings. The open label's own
    /// name leaves it open. Panics inside a pass.
    pub fn label(&mut self, name: &'static str) {
        assert!(!self.in_pass, "label {name} inside a pass");
        if self.label == Some(name) {
            return;
        }
        self.end_label();
        self.begin_group(name);
        self.label = Some(name);
    }

    /// The open label.
    pub(crate) fn open_label(&self) -> Option<&'static str> {
        self.label
    }

    fn end_label(&mut self) {
        if self.label.take().is_some() {
            self.end_group();
        }
    }

    fn begin_group(&mut self, name: &'static str) {
        self.record(move |e| {
            e.end_encoder();
            e.buffer.pushDebugGroup(&NSString::from_str(name));
            e.pass = Some(name);
        });
    }

    fn end_group(&mut self) {
        self.record(|e| {
            e.end_encoder();
            e.buffer.popDebugGroup();
            e.pass = None;
        });
    }

    /// Opens a named pass: a debug group and GPU timestamps. `stats` asks for nothing:
    /// Apple GPUs expose only the timestamp counter set, no shader invocation counts.
    /// Passes do not nest; [`crate::Device::pass_results`] reads them.
    pub fn begin_pass(&mut self, name: &'static str, stats: bool) {
        let _ = stats;
        assert!(!self.in_pass, "pass {name} begun inside another pass");
        self.end_label();
        self.begin_group(name);
        let seq = self
            .queue
            .shared
            .timestamps
            .next
            .fetch_add(2, Ordering::Relaxed);
        self.write_timestamp(seq);
        self.passes.push((name, seq));
        self.in_pass = true;
    }

    /// Nothing on Metal: every pass is timed exactly, since each of its timestamps waits for
    /// everything before it on the queue to finish.
    pub fn set_exact_timing(&mut self, exact: bool) {
        let _ = exact;
    }

    /// Closes the pass [`Self::begin_pass`] opened.
    pub fn end_pass(&mut self) {
        assert!(self.in_pass, "end_pass without begin_pass");
        let (_, seq) = *self.passes.last().unwrap();
        self.write_timestamp(seq + 1);
        self.end_group();
        self.in_pass = false;
    }

    /// Writes ring entry `seq` once everything before it on the queue has finished. A
    /// command buffer's own timestamp follows only that buffer's work, and earlier buffers
    /// run concurrently with it; the barrier on this encoder takes in all of them. What the
    /// caller recorded for the next encoder stays pending for it.
    fn write_timestamp(&mut self, seq: u64) {
        let scratch = self.scratch();
        let heap = self.queue.shared.timestamps.heap.clone();
        self.record(move |e| {
            let pending = e.pending.replace((MTLStages::All, MTLStages::All));
            let c = e.carrier(&scratch);
            // SAFETY: ring indices are within the heap.
            unsafe {
                c.writeTimestampWithGranularity_intoHeap_atIndex(
                    MTL4TimestampGranularity::Precise,
                    &heap,
                    TimestampRing::index(seq),
                );
            }
            e.end_encoder();
            e.pending = pending;
        });
    }
}

impl Drop for CommandList<'_> {
    fn drop(&mut self) {
        if let Some(seq) = self.seq.take() {
            lock(&self.queue.shared.lists).dropped(seq);
            for lost in &self.lost {
                lost.store(true, Ordering::Relaxed);
            }
        }
        // Nothing encoded with the resources of a list that `finish` has not taken.
        if let Some(r) = self.resources.take() {
            self.queue.leave_lists(0, [r]);
        }
    }
}

fn root_in_memory(p: &ComputePipeline) {
    assert_eq!(
        p.inline_root_bytes, 0,
        "an ORR_ROOT_INLINE kernel runs with dispatch_inline or dispatch_indirect_inline"
    );
}

fn root_inline<R>(p: &ComputePipeline) {
    assert_eq!(
        p.inline_root_bytes as usize,
        size_of::<R>(),
        "the inline root is not the kernel's ORR_ROOT_INLINE type"
    );
}

pub(super) fn size([x, y, z]: [u32; 3]) -> MTLSize {
    MTLSize {
        width: x as usize,
        height: y as usize,
        depth: z as usize,
    }
}

/// The stages of work a compute encoder runs.
const COMPUTE_STAGES: MTLStages = MTLStages::Dispatch
    .union(MTLStages::Blit)
    .union(MTLStages::AccelerationStructure);

/// The Metal stages of `s`; empty for the host, which needs no GPU barrier.
fn mtl_stages(s: Stages) -> MTLStages {
    if s.contains(Stages::ALL) {
        return MTLStages::All;
    }
    let mut m = MTLStages::empty();
    if s.intersects(Stages::TRANSFER) {
        m |= MTLStages::Blit;
    }
    if s.intersects(Stages::COMPUTE | Stages::RAY | Stages::DECOMPRESS | Stages::PREPROCESS) {
        m |= MTLStages::Dispatch;
    }
    if s.intersects(Stages::TASK) {
        m |= MTLStages::Object;
    }
    if s.intersects(Stages::MESH) {
        m |= MTLStages::Mesh;
    }
    if s.intersects(Stages::VERTEX) {
        m |= MTLStages::Vertex;
    }
    if s.intersects(Stages::PIXEL | Stages::COLOR_OUT | Stages::DEPTH) {
        m |= MTLStages::Fragment;
    }
    if s.intersects(Stages::AS_BUILD) {
        m |= MTLStages::AccelerationStructure;
    }
    m
}
