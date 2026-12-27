//! Ray tracing pipelines: raygen, miss, hit and callable shaders created through a deferred
//! operation that several threads join, so the driver compiles the shaders in parallel. The
//! raygen, miss and callable regions of the binding table are the pipeline's own; the hit
//! region is the caller's ([`crate::HitTable`]).

use std::mem::DropGuard;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use lye::vk;

use super::device::{Device, Shared};
use super::driver_cpu::{DriverCpu, timed};
use super::garbage::{Item, RawBuffer};
use super::pipeline::StageParts;
use super::portable::{self, HIT_HANDLE_BYTES, PipelineTables};
use crate::ray::CheckedRayPipeline;
use crate::{
    CompileCost, CompileThreads, Error, GpuAddress, HitGroup, HitTable, MemoryKind, PipelineKind,
    RayPipelineDesc, RayPipelineFlags, RayShader, ShaderStage, Stage, Tlas,
};

/// A ray tracing pipeline and the raygen, miss and callable regions of its binding table.
/// Dropping it destroys both once the GPU is done with the work submitted before the drop and
/// with the command lists open at it.
pub struct RayPipeline {
    pub(super) raw: vk::Pipeline,
    /// The size of the root the stages hold in the push data; 0 when none declares one.
    pub(super) inline_root_bytes: u32,
    /// Every hit group's handle, in group order, then [`Self::empty_hit_handle`].
    hit_handles: Vec<u8>,
    handle_bytes: usize,
    hit_records: Vec<u32>,
    hit_stride: u64,
    raygens: Raygens,
    miss_count: u32,
    pub(super) miss: vk::StridedDeviceAddressRegionKHR,
    pub(super) callable: vk::StridedDeviceAddressRegionKHR,
    table: Option<RawBuffer>,
    compiled: Option<CompileCost>,
    shared: Arc<Shared>,
}

/// A pipeline's raygen records.
enum Raygens {
    /// In its own table.
    Table(Vec<vk::StridedDeviceAddressRegionKHR>),
    /// Of the portable form: each one's handle and record data, between which a launch puts its
    /// tables; and the device's empty TLAS.
    PerLaunch(Vec<(Vec<u8>, Vec<u8>)>, Tlas),
}

impl Drop for RayPipeline {
    fn drop(&mut self) {
        self.shared.defer_after_submitted(Item::Pipeline(self.raw));
        if let Some(table) = self.table.take() {
            self.shared.defer_after_submitted(Item::Buffer(table));
        }
    }
}

impl RayPipeline {
    /// What compiling the pipeline cost the driver; `None` where it came from the
    /// driver's cache.
    pub fn compile_cost(&self) -> Option<&CompileCost> {
        self.compiled.as_ref()
    }

    /// The handle of hit group `group`, which starts each of its records.
    pub fn hit_handle(&self, group: u32) -> &[u8] {
        let at = group as usize * self.handle_bytes;
        &self.hit_handles[at..at + self.handle_bytes]
    }

    /// The handle of a triangle's record that names no hit group: a trace meets the triangle as its
    /// opacity says and a hit on it runs no shader.
    pub fn empty_hit_handle(&self) -> &[u8] {
        self.hit_handle(self.hit_records.len() as u32)
    }

    /// The region of a launch of raygen `raygen` over the hit records `hits`, whose memory lasts as
    /// long as the command lists open now.
    pub(super) fn raygen(&self, raygen: u32, hits: &HitTable) -> vk::StridedDeviceAddressRegionKHR {
        let (records, nothing) = match &self.raygens {
            Raygens::Table(regions) => return regions[raygen as usize],
            Raygens::PerLaunch(records, nothing) => (records, *nothing),
        };
        let (handle, data) = &records[raygen as usize];
        let align = u64::from(self.shared.caps.limits.ray_table_align);
        let size = (handle.len() + size_of::<PipelineTables>() + data.len()) as u64;
        let size = size.next_multiple_of(align);
        let mut memory = self
            .shared
            .allocate::<u8>(MemoryKind::Upload, size, "raygen record")
            .unwrap_or_else(|e| panic!("a raygen record: {e}"));
        let address = memory.gpu().address();
        let tables = PipelineTables {
            hits: hits.address,
            misses: GpuAddress(self.miss.device_address),
            hit_stride: hits.stride as u32,
            miss_stride: self.miss.stride as u32,
            nothing,
            miss_count: self.miss_count,
            reserved0: 0,
            address: GpuAddress(address.0 + handle.len() as u64),
        };
        let record = [handle, bytemuck::bytes_of(&tables), data].concat();
        memory.as_mut_slice().expect("upload is mapped")[..record.len()].copy_from_slice(&record);
        vk::StridedDeviceAddressRegionKHR {
            device_address: address.0,
            stride: size,
            size,
        }
    }

    /// The record data bytes hit group `group`'s shaders read after the handle.
    pub fn hit_record_bytes(&self, group: u32) -> u32 {
        self.hit_records[group as usize]
    }

    /// The least stride of a [`crate::HitTable`] this pipeline traces: room for the handle and
    /// every hit group's record data, rounded to
    /// [`Limits::ray_handle_align`](crate::Limits::ray_handle_align).
    pub fn hit_stride(&self) -> u64 {
        self.hit_stride
    }

    /// Writes a record of hit group `group` with record data `data` at the start of `record`,
    /// a record of a mapped hit table.
    pub fn write_hit_record(&self, record: &mut [u8], group: u32, data: &[u8]) {
        assert!(
            data.len() >= self.hit_record_bytes(group) as usize,
            "hit group {group} reads {} bytes of record data; {} given",
            self.hit_record_bytes(group),
            data.len()
        );
        let (handle, rest) = record.split_at_mut(self.handle_bytes);
        handle.copy_from_slice(self.hit_handle(group));
        rest[..data.len()].copy_from_slice(data);
    }
}

/// One deferred creation and the threads joined to it, shared with the tasks of a pool.
struct Joined {
    shared: Arc<Shared>,
    op: vk::DeferredOperationKHR,
    state: Mutex<JoinState>,
    /// Signaled when the operation completes or a thread leaves it.
    changed: Condvar,
}

#[derive(Default)]
struct JoinState {
    /// A join returned success: the operation is complete.
    done: bool,
    /// Threads inside a join, which may yet complete it.
    joined: u32,
    /// The first error a join returned.
    error: Option<vk::Result>,
    /// The driver CPU of the joins that have ended.
    cpu: DriverCpu,
}

/// How a thread's join of a deferred operation ended.
enum Join {
    /// The operation completed in it.
    Complete,
    /// The driver had no more work for the thread.
    NoWork,
    Failed(vk::Result),
}

impl Joined {
    /// Joins the operation until it has no more work for this thread. While the driver has no
    /// work for the thread yet, it waits for the operation to complete elsewhere and joins again.
    fn join(&self) -> Join {
        let f = &self.shared.deferred_fn;
        self.state.lock().unwrap().joined += 1;
        let mut cpu = Duration::ZERO;
        let out = loop {
            // SAFETY: the operation is live while `self` is.
            let (joined, took) = timed(|| unsafe { f.deferred_operation_join(self.op) });
            cpu += took;
            match joined {
                Ok(()) => break Join::Complete,
                Err(vk::Result::THREAD_IDLE_KHR) => {
                    let state = self.state.lock().unwrap();
                    let (state, _) = self
                        .changed
                        .wait_timeout_while(state, Duration::from_millis(1), |s| !s.done)
                        .unwrap();
                    if state.done {
                        break Join::NoWork;
                    }
                }
                Err(vk::Result::THREAD_DONE_KHR) => break Join::NoWork,
                Err(e) => break Join::Failed(e),
            }
        };
        let mut state = self.state.lock().unwrap();
        state.joined -= 1;
        state.cpu.join(cpu);
        match out {
            Join::Complete => state.done = true,
            Join::Failed(e) => {
                state.error.get_or_insert(e);
            }
            Join::NoWork => {}
        }
        drop(state);
        self.changed.notify_all();
        out
    }

    /// The operation's result once it is complete, and the driver CPU its joins took. Joins
    /// until then: a thread that runs out of work waits while others are joined, and joins again
    /// once none is, unless a join failed, whose error it returns.
    fn finish(&self) -> (vk::Result, DriverCpu) {
        let f = &self.shared.deferred_fn;
        loop {
            if matches!(self.join(), Join::Complete) {
                break;
            }
            let state = self.state.lock().unwrap();
            let state = self
                .changed
                .wait_while(state, |s| !s.done && s.joined > 0)
                .unwrap();
            if state.done {
                break;
            }
            if let Some(e) = state.error {
                return (e, state.cpu);
            }
        }
        // Threads still joined are returning from their last join, whose CPU counts.
        let state = self.state.lock().unwrap();
        let cpu = self
            .changed
            .wait_while(state, |s| s.joined > 0)
            .unwrap()
            .cpu;
        // SAFETY: the operation is live and complete.
        let result = match unsafe { f.get_deferred_operation_result(self.op) } {
            Ok(()) => vk::Result::SUCCESS,
            Err(e) => e,
        };
        (result, cpu)
    }
}

impl Drop for Joined {
    fn drop(&mut self) {
        // SAFETY: the last holder: no thread is joined to the operation.
        unsafe {
            self.shared
                .deferred_fn
                .destroy_deferred_operation(self.op, None);
        }
    }
}

/// Runs `create` with a deferred operation that `threads` join, or with none when one thread
/// compiles, and returns its result once the operation is complete, with the driver CPU the
/// creation took.
fn create_deferred(
    shared: &Arc<Shared>,
    threads: CompileThreads<'_>,
    create: impl FnOnce(vk::DeferredOperationKHR) -> vk::Result,
) -> (vk::Result, DriverCpu) {
    let most = match threads {
        CompileThreads::Spawned(n) => n,
        CompileThreads::Pool { max, .. } => max,
    };
    if most <= 1 {
        return DriverCpu::serial(|| create(vk::DeferredOperationKHR::null()));
    }
    let f = &shared.deferred_fn;
    // SAFETY: the device is live.
    let op = match unsafe { f.create_deferred_operation(None) } {
        Ok(op) => op,
        Err(e) => return (e, DriverCpu::default()),
    };
    let joined = Arc::new(Joined {
        shared: Arc::clone(shared),
        op,
        state: Mutex::new(JoinState::default()),
        changed: Condvar::new(),
    });
    let (created, serial) = timed(|| create(op));
    let result = match created {
        vk::Result::OPERATION_DEFERRED_KHR => None,
        vk::Result::OPERATION_NOT_DEFERRED_KHR => Some(vk::Result::SUCCESS),
        other => Some(other),
    };
    if let Some(result) = result {
        let cpu = DriverCpu {
            serial,
            ..DriverCpu::default()
        };
        return (result, cpu);
    }
    // SAFETY: the operation is pending.
    let concurrency = unsafe { f.get_deferred_operation_max_concurrency(op) };
    let helpers = concurrency.min(most).saturating_sub(1);
    log::debug!("deferred creation: concurrency {concurrency}, {helpers} helper threads");
    let (result, cpu) = match threads {
        CompileThreads::Spawned(_) => std::thread::scope(|s| {
            for _ in 0..helpers {
                let joined = &joined;
                s.spawn(move || {
                    joined.join();
                });
            }
            joined.finish()
        }),
        CompileThreads::Pool { spawn, .. } => {
            for _ in 0..helpers {
                let joined = Arc::clone(&joined);
                spawn(Box::new(move || {
                    joined.join();
                }));
            }
            joined.finish()
        }
    };
    (result, DriverCpu { serial, ..cpu })
}

/// The creation flags of `flags`.
fn creation_flags(flags: RayPipelineFlags) -> vk::PipelineCreateFlags2 {
    use vk::PipelineCreateFlags2 as P;
    let mut out = P::empty();
    for (flag, vk_flag) in [
        (
            RayPipelineFlags::OPACITY_MICROMAPS,
            P::RAY_TRACING_OPACITY_MICROMAP_EXT,
        ),
        (
            RayPipelineFlags::SWEPT_SPHERES,
            P::RAY_TRACING_ALLOW_SPHERES_AND_LINEAR_SWEPT_SPHERES_NV,
        ),
        (
            RayPipelineFlags::SKIP_TRIANGLES,
            P::RAY_TRACING_SKIP_BUILT_IN_PRIMITIVES_KHR,
        ),
        (RayPipelineFlags::SKIP_AABBS, P::RAY_TRACING_SKIP_AABBS_KHR),
        (
            RayPipelineFlags::NO_NULL_ANY_HIT,
            P::RAY_TRACING_NO_NULL_ANY_HIT_SHADERS_KHR,
        ),
        (
            RayPipelineFlags::NO_NULL_CLOSEST_HIT,
            P::RAY_TRACING_NO_NULL_CLOSEST_HIT_SHADERS_KHR,
        ),
        (
            RayPipelineFlags::NO_NULL_INTERSECTION,
            P::RAY_TRACING_NO_NULL_INTERSECTION_SHADERS_KHR,
        ),
    ] {
        if flags.contains(flag) {
            out |= vk_flag;
        }
    }
    out
}

fn vk_stage(stage: Stage) -> vk::ShaderStageFlagBits {
    use vk::ShaderStageFlagBits as S;
    match stage {
        Stage::RayGen => S::RAYGEN_KHR,
        Stage::ClosestHit => S::CLOSEST_HIT_KHR,
        Stage::AnyHit => S::ANY_HIT_KHR,
        Stage::Intersection => S::INTERSECTION_KHR,
        Stage::Miss => S::MISS_KHR,
        Stage::Callable => S::CALLABLE_KHR,
        other => unreachable!("{other:?} is not a ray tracing stage"),
    }
}

/// What a pipeline is made of: its stages, each with the stage it runs in, the records of its raygens
/// and misses by stage and data, and its hit groups.
pub(super) struct Shape<'a> {
    pub(super) stages: Vec<ShaderStage<'a>>,
    pub(super) kinds: Vec<Stage>,
    pub(super) misses: Vec<(u32, &'a [u8])>,
    pub(super) hit_groups: Vec<HitGroup>,
}

/// One region of the pipeline's own table: each record's group and data, `None` for zeros, and
/// its stride.
struct Region<'a> {
    records: Vec<Option<(usize, &'a [u8])>>,
    stride: u64,
}

impl Device {
    /// Creates a ray tracing pipeline from `desc`, its shaders compiled on `desc.threads`.
    /// Threads asking for one pipeline at once compile it once: the others wait for it. Fails
    /// unless [`Caps::ray_dispatch`](crate::Caps::ray_dispatch).
    pub fn create_ray_pipeline(
        &self,
        desc: &RayPipelineDesc<'_>,
        name: &str,
    ) -> Result<RayPipeline, Error> {
        let _zone = crate::zone!("create pipeline", name);
        let shared = &self.shared;
        let caps = &shared.caps;
        let Some(rt) = &shared.rt_fn else {
            return Err(Error::Unsupported {
                device: caps.device_name.clone(),
                missing: "ray tracing pipelines (VK_KHR_ray_tracing_pipeline)".into(),
            });
        };
        let invalid = |what: String| Error::Invalid(format!("ray pipeline {name}: {what}"));
        let limits = &caps.limits;
        let CheckedRayPipeline {
            inline_root_bytes: root,
            hit_records,
        } = desc.check(caps, name)?;
        let reaches = desc.raygens.iter().filter_map(|r| r.reach);
        if let Some(c) = reaches.flat_map(|r| r.calls).find(|c| c.runs != c.stage) {
            return Err(invalid(format!(
                "stage {} in place of stage {}: every launch runs the stages its records name",
                c.runs, c.stage
            )));
        }
        let shape = Shape {
            stages: desc.stages.to_vec(),
            kinds: desc.stages.iter().map(|s| s.entry.stage).collect(),
            misses: desc.misses.iter().map(|r| (r.stage, r.data)).collect(),
            hit_groups: desc.hit_groups.to_vec(),
        };
        let native = caps.kernels.cluster_structures;
        let (shape, tails) = if native {
            (shape, Vec::new())
        } else {
            portable::reshape(desc, shape)
        };
        let stages = &shape.stages;
        let folded = desc.threads.map(stages.len(), |i| stages[i].fold());
        let parts = stages
            .iter()
            .zip(&folded)
            .map(|(s, code)| {
                let s = s.folded(code.as_deref().unwrap_or(s.spirv));
                StageParts::new(shared, &s, s.entry.stage, name)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let general = |index: u32| {
            vk::RayTracingShaderGroupCreateInfoKHR::default()
                .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
                .general_shader(index)
                .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                .any_hit_shader(vk::SHADER_UNUSED_KHR)
                .intersection_shader(vk::SHADER_UNUSED_KHR)
        };
        let mut groups = Vec::new();
        let raygens = desc.raygens.iter().map(|r| r.record.stage);
        groups.extend(raygens.chain(shape.misses.iter().map(|m| m.0)).map(general));
        for g in &shape.hit_groups {
            let HitGroup {
                closest_hit,
                any_hit,
                intersection,
            } = *g;
            let member = |index: Option<u32>| index.unwrap_or(vk::SHADER_UNUSED_KHR);
            let (closest, any, isect) =
                (member(closest_hit), member(any_hit), member(intersection));
            groups.push(
                vk::RayTracingShaderGroupCreateInfoKHR::default()
                    .ty(if intersection.is_some() {
                        vk::RayTracingShaderGroupTypeKHR::PROCEDURAL_HIT_GROUP
                    } else {
                        vk::RayTracingShaderGroupTypeKHR::TRIANGLES_HIT_GROUP
                    })
                    .general_shader(vk::SHADER_UNUSED_KHR)
                    .closest_hit_shader(closest)
                    .any_hit_shader(any)
                    .intersection_shader(isect),
            );
        }
        let mut callables = Vec::with_capacity(desc.callables.len());
        for r in desc.callables {
            callables.push(match r {
                Some(r) => {
                    groups.push(general(r.stage));
                    Some((groups.len() - 1, r.data))
                }
                None => None,
            });
        }
        // A hit record's handle is longer in the portable form.
        let hit_handle_bytes = limits.ray_handle_bytes as usize;
        let handle_bytes = hit_handle_bytes - if native { 0 } else { HIT_HANDLE_BYTES };
        let handle_align = u64::from(limits.ray_handle_align);
        let base = u64::from(limits.ray_table_align);
        fn region(records: Vec<Option<(usize, &[u8])>>, align: u64, handle: u64) -> Region<'_> {
            let data = records
                .iter()
                .flatten()
                .map(|r| r.1.len() as u64)
                .max()
                .unwrap_or(0);
            Region {
                records,
                stride: (handle + data).next_multiple_of(align),
            }
        }
        let handle = handle_bytes as u64;
        let raygens = desc.raygens.iter().enumerate().filter(|_| native);
        let misses = shape.misses.iter().enumerate();
        let first_hit = desc.raygens.len() + shape.misses.len();
        let regions = [
            region(
                raygens.map(|(i, r)| Some((i, r.record.data))).collect(),
                base,
                handle,
            ),
            region(
                misses
                    .map(|(i, m)| Some((desc.raygens.len() + i, m.1)))
                    .collect(),
                handle_align,
                handle,
            ),
            region(callables, handle_align, handle),
        ];
        let hit_stride = (hit_handle_bytes as u64
            + u64::from(hit_records.iter().copied().max().unwrap_or(0)))
        .next_multiple_of(handle_align);
        let max_stride = u64::from(limits.max_ray_record_stride);
        if let Some(stride) = regions
            .iter()
            .map(|r| r.stride)
            .chain([hit_stride])
            .find(|&s| s > max_stride)
        {
            return Err(invalid(format!(
                "records of {stride} bytes are over the device's {max_stride}"
            )));
        }
        let mut state = Vec::new();
        for g in &groups {
            for v in [
                g.ty.as_raw() as u32,
                g.general_shader,
                g.closest_hit_shader,
                g.any_hit_shader,
                g.intersection_shader,
            ] {
                state.extend_from_slice(&v.to_le_bytes());
            }
        }
        state.extend_from_slice(&desc.max_recursion.to_le_bytes());
        state.extend_from_slice(&desc.flags.bits().to_le_bytes());
        let mut extra = self.creation_flags | creation_flags(desc.flags);
        // Every miss index a trace names has a record with a stage.
        if !shape.misses.is_empty() {
            extra |= vk::PipelineCreateFlags2::RAY_TRACING_NO_NULL_MISS_SHADERS_KHR;
        }
        let clusters = native && desc.flags.contains(RayPipelineFlags::CLUSTERS);
        let started = std::time::Instant::now();
        let (raw, compiled) = shared.create_pipeline(
            &parts.iter().collect::<Vec<_>>(),
            &state,
            extra,
            PipelineKind::Ray,
            name,
            "vkCreateRayTracingPipelinesKHR",
            |next| {
                let mut chains: Vec<_> = parts.iter().map(StageParts::chain).collect();
                let stages: Vec<_> = chains
                    .iter_mut()
                    .zip(&shape.kinds)
                    .map(|(c, &kind)| c.info(vk_stage(kind)))
                    .collect();
                let mut cluster =
                    vk::RayTracingPipelineClusterAccelerationStructureCreateInfoNV::default()
                        .allow_cluster_acceleration_structure(true);
                let mut info = vk::RayTracingPipelineCreateInfoKHR::default()
                    .stages(&stages)
                    .groups(&groups)
                    .max_pipeline_ray_recursion_depth(desc.max_recursion);
                if clusters {
                    cluster.p_next = next.cast_mut();
                    info.p_next = std::ptr::from_ref(&cluster).cast();
                } else {
                    info.p_next = next;
                }
                let mut pipeline = vk::Pipeline::null();
                let (result, cpu) = create_deferred(shared, desc.threads, |op| {
                    // SAFETY: valid create info that outlives the operation, which
                    // `create_deferred` waits for; the SPIR-V was validated by the shader
                    // build.
                    unsafe {
                        (rt.fp().create_ray_tracing_pipelines)(
                            rt.device(),
                            op,
                            vk::PipelineCache::null(),
                            1,
                            &raw const info,
                            std::ptr::null(),
                            &raw mut pipeline,
                        )
                    }
                });
                match result {
                    vk::Result::SUCCESS => Ok((pipeline, cpu)),
                    e => Err(e),
                }
            },
            // A shader's stack is what it keeps in memory across its calls and traces, which the
            // driver reports per group and no pipeline statistic does.
            |raw| {
                let mut shaders = Vec::new();
                let mut seen = std::collections::BTreeSet::new();
                for (i, g) in groups.iter().enumerate() {
                    for (which, stage) in [
                        (vk::ShaderGroupShaderKHR::GENERAL, g.general_shader),
                        (vk::ShaderGroupShaderKHR::CLOSEST_HIT, g.closest_hit_shader),
                        (vk::ShaderGroupShaderKHR::ANY_HIT, g.any_hit_shader),
                        (
                            vk::ShaderGroupShaderKHR::INTERSECTION,
                            g.intersection_shader,
                        ),
                    ] {
                        if stage == vk::SHADER_UNUSED_KHR || !seen.insert(stage) {
                            continue;
                        }
                        // SAFETY: the group and its shader exist in the pipeline just made.
                        let bytes = unsafe {
                            rt.get_ray_tracing_shader_group_stack_size(raw, i as u32, which)
                        };
                        let s = &stages[stage as usize];
                        let shader = if s.label.is_empty() {
                            s.entry.spirv_name
                        } else {
                            s.label
                        };
                        shaders.push(RayShader {
                            shader: shader.to_string_lossy().into_owned(),
                            stack_bytes: bytes,
                            instructions: parts[stage as usize].instructions(),
                        });
                    }
                }
                shaders
            },
        )?;
        log::debug!(
            "ray pipeline {name}: {} stages, {} groups, {:.1} ms with {:?}",
            stages.len(),
            groups.len(),
            started.elapsed().as_secs_f64() * 1e3,
            desc.threads
        );
        // SAFETY: nothing uses the pipeline until it is returned.
        let raw = DropGuard::new(raw, |p| unsafe { shared.device.destroy_pipeline(p, None) });
        // SAFETY: the pipeline has `groups.len()` groups.
        let handles = unsafe {
            rt.get_ray_tracing_shader_group_handles(
                *raw,
                0,
                groups.len() as u32,
                groups.len() * handle_bytes,
            )
        }
        .map_err(Error::vk("vkGetRayTracingShaderGroupHandlesKHR"))?;

        let mut starts = [0u64; 3];
        let mut size = 0;
        for (r, start) in regions.iter().zip(&mut starts) {
            *start = size;
            size = (size + r.stride * r.records.len() as u64).next_multiple_of(base);
        }
        let (table, ptr) = shared.create_buffer(
            MemoryKind::Upload,
            size,
            vk::BufferUsageFlags2::SHADER_BINDING_TABLE_KHR
                | vk::BufferUsageFlags2::SHADER_DEVICE_ADDRESS,
            base,
            name,
        )?;
        let table = DropGuard::new(table, |t| shared.destroy(Item::Buffer(t)));
        let ptr = ptr.ok_or_else(|| {
            Error::Invalid("ray pipeline table: upload memory is not mapped".into())
        })?;
        for (r, start) in regions.iter().zip(starts) {
            for (i, rec) in r.records.iter().enumerate() {
                // Upload memory is zeroed, which a record of zeros leaves as it is.
                let Some((group, data)) = *rec else {
                    continue;
                };
                let at = (start + r.stride * i as u64) as usize;
                let handle = &handles[group * handle_bytes..][..handle_bytes];
                // SAFETY: the record lies inside the mapped buffer, which nothing else
                // reads or writes yet.
                unsafe {
                    let dst = ptr.as_ptr().add(at);
                    std::ptr::copy_nonoverlapping(handle.as_ptr(), dst, handle_bytes);
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst.add(handle_bytes), data.len());
                }
            }
        }
        let mut hit_handles: Vec<u8> = (handles[first_hit * handle_bytes..]
            .chunks_exact(handle_bytes))
        .take(shape.hit_groups.len())
        .enumerate()
        .flat_map(|(i, handle)| [handle, tails.get(i).map_or(&[], |t| t.as_slice())])
        .flatten()
        .copied()
        .collect();
        // The portable form's shape ends with the empty group.
        hit_handles.resize((hit_records.len() + 1) * hit_handle_bytes, 0);
        let region = |r: &Region<'_>, start: u64| {
            if r.records.is_empty() {
                vk::StridedDeviceAddressRegionKHR::default()
            } else {
                vk::StridedDeviceAddressRegionKHR {
                    device_address: table.address + start,
                    stride: r.stride,
                    size: r.stride * r.records.len() as u64,
                }
            }
        };
        let raygen_stride = regions[0].stride;
        let raygens = if native {
            let regions = (0..desc.raygens.len() as u64)
                .map(|i| vk::StridedDeviceAddressRegionKHR {
                    device_address: table.address + starts[0] + i * raygen_stride,
                    stride: raygen_stride,
                    size: raygen_stride,
                })
                .collect();
            Raygens::Table(regions)
        } else {
            let records = (desc.raygens.iter().zip(handles.chunks_exact(handle_bytes)))
                .map(|(r, handle)| (handle.to_vec(), r.record.data.to_vec()))
                .collect();
            Raygens::PerLaunch(records, self.empty_tlas())
        };
        Ok(RayPipeline {
            raw: DropGuard::dismiss(raw),
            inline_root_bytes: root,
            hit_handles,
            handle_bytes: hit_handle_bytes,
            hit_records,
            hit_stride,
            raygens,
            miss_count: desc.misses.len() as u32,
            miss: region(&regions[1], starts[1]),
            callable: region(&regions[2], starts[2]),
            table: Some(DropGuard::dismiss(table)),
            compiled,
            shared: Arc::clone(shared),
        })
    }
}
