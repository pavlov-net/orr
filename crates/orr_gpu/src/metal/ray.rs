//! Ray tracing pipelines over `orr_shaders.pipeline`'s compute form. Each raygen is a launch
//! kernel of 64-thread groups; the closest-hit, miss and callable stages are `[[visible]]`
//! binary functions the kernel calls through a visible function table by stage index; any-hit
//! and intersection stages are intersection functions whose resource IDs start the hit records,
//! which traces hand Metal's intersector as an intersection function buffer.
//!
//! Metal adds only the last instancing level's intersection function table offset, so a hit
//! through an instance structure over a cluster's BLAS loses its instance's contribution. Each
//! instance's offset is written past the hit table's prefix (`orr_shaders::abi::METAL_HIT_PREFIX`),
//! and those hits, whose structure and geometry offsets are 0, land on the prefix record of their
//! ray type, which names the triangle dispatcher: it finds the hit's record itself and runs that
//! record's any-hit, a `[[visible]]` function of the launch's table at the any-hit's stage index.
//!
//! Every function is compiled once, apart from any pipeline and in parallel, as a binary
//! function whose handle is the same in every pipeline that links it, so one hit table serves
//! every raygen's kernel. Static linking would let `[[function_groups]]` narrow the table calls,
//! but its handles are each pipeline's own and it compiles every stage into every raygen's
//! kernel.
//!
//! The record layouts, the launch block and the argument table are the contract of
//! `orr_shaders.pipeline`'s compute form and `abi.slang`'s `PipelineLaunch`.

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4BinaryFunctionDescriptor, MTL4BinaryFunctionOptions, MTL4CommandEncoder,
    MTL4ComputeCommandEncoder, MTL4FunctionDescriptor, MTL4LibraryFunctionDescriptor,
    MTL4PipelineStageDynamicLinkingDescriptor, MTL4SpecializedFunctionDescriptor,
    MTL4StaticLinkingDescriptor, MTL4VisibilityOptions, MTLComputePipelineState, MTLFunctionHandle,
    MTLResidencySet, MTLResource, MTLStages, MTLVisibleFunctionTable,
    MTLVisibleFunctionTableDescriptor,
};
use orr_shaders::abi::{
    METAL_ANY_HIT_CALL, METAL_HIT_PREFIX, METAL_LAUNCH_BYTES, METAL_LAUNCH_FIELDS, METAL_TRACE,
    METAL_TRIANGLE_DISPATCHER, metal_defines, metal_launch_offset,
};

use super::cache::BinaryFunction;
use super::command::CommandList;
use super::device::{Device, Shared};
use super::heap::id_bits;
use super::memory::{Allocation, malloc};
use super::pipeline::ShaderStage;
use super::{GpuWord, Obj, lock};
use crate::nesting::Nesting;
use crate::ray::CheckedRayPipeline;
use crate::{
    DispatchArgs, Error, GpuPtr, HitGroup, HitTable, MemoryKind, RayPipelineDesc, RaygenRecord,
    ShaderRecord, Stage,
};

/// Bytes of a record's handle, which its data follows.
pub(super) const HANDLE_BYTES: u32 = 32;
/// The alignment of a record stride and of a region's start.
pub(super) const HANDLE_ALIGN: u32 = 32;
pub(super) const TABLE_ALIGN: u32 = 64;
/// The largest stride of an intersection function buffer (MSL 6.19.8).
pub(super) const MAX_RECORD_STRIDE: u32 = 4096;
/// Threads of a launch kernel's group, as the build's launch kernels declare.
const GROUP: u32 = 64;

/// The function a triangle group's records name when it has no any-hit, which accepts each
/// candidate its opacity lets the ray meet, and the kernel that turns an indirect launch's extent into threadgroups.
fn source() -> String {
    let (defines, trace) = (metal_defines(), METAL_TRACE);
    format!(
        r#"{defines}{trace}
using namespace metal;
using namespace metal::raytracing;
[[intersection(triangle, ORR_INTERSECTION_TAGS)]]
bool orr_accept_triangle(float2 bary [[barycentric_coord]], array_ref<uint> user [[user_instance_id]], const device void* data [[primitive_data]], ray_data orr_ray_head& rd [[payload]]) {{
    return orr_ray_triangle_opacity(data, bary, user[0], ORR_RAY_FLAGS(rd)) != ORR_RAY_IGNORES;
}}
struct GroupArgs {{ device const uint* extent; device uint* groups; }};
kernel void launch_groups(constant GroupArgs& a [[buffer(0)]]) {{
    a.groups[0] = (a.extent[0] + {GROUP} - 1) / {GROUP};
    a.groups[1] = a.extent[1];
    a.groups[2] = a.extent[2];
}}
struct RemapArgs {{
    device const ulong* src;
    device ulong* dst;
    device const ulong* pairs;
    uint pair_count;
    uint records;
    uint stride_words;
}};
kernel void remap_handles(constant RemapArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    if (i >= a.records)
        return;
    device const ulong* s = a.src + ulong(i) * a.stride_words;
    device ulong* d = a.dst + ulong(i) * a.stride_words;
    ulong h = s[0];
    for (uint k = 0; k < a.pair_count; k++) {{
        if (a.pairs[2 * k] == h) {{
            h = a.pairs[2 * k + 1];
            break;
        }}
    }}
    d[0] = h;
    for (uint w = 1; w < a.stride_words; w++)
        d[w] = s[w];
}}
"#
    )
}

/// The arguments of `launch_groups`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GroupArgs {
    extent: u64,
    groups: u64,
}

/// The arguments of `remap_handles`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RemapArgs {
    src: u64,
    dst: u64,
    pairs: u64,
    pair_count: u32,
    records: u32,
    stride_words: u32,
    pad: u32,
}

/// `abi.slang`'s `PipelineLaunch`: what a launch kernel and its stages read at argument-table
/// buffer 3, which the launch's root follows.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PipelineLaunch {
    table: u64,
    hits: u64,
    pool: u64,
    samplers: u64,
    hit_stride: u32,
    hit_count: u32,
    raygen: u64,
    misses: u64,
    callables: u64,
    extent_address: u64,
    checks: u64,
    linked: u64,
    miss_stride: u32,
    miss_count: u32,
    callable_stride: u32,
    callable_count: u32,
    reserved0: u32,
    reserved1: u32,
    extent: [u32; 4],
}

macro_rules! launch_layout {
    ($($field:ident),*) => {
        const _: () = {
            assert!(size_of::<PipelineLaunch>() == METAL_LAUNCH_BYTES as usize);
            assert!([$(stringify!($field)),*].len() == METAL_LAUNCH_FIELDS.len());
            $(assert!(
                std::mem::offset_of!(PipelineLaunch, $field)
                    == metal_launch_offset(stringify!($field))
            );)*
        };
    };
}
launch_layout!(
    table,
    hits,
    pool,
    samplers,
    hit_stride,
    hit_count,
    raygen,
    misses,
    callables,
    extent_address,
    checks,
    linked,
    miss_stride,
    miss_count,
    callable_stride,
    callable_count,
    reserved0,
    reserved1,
    extent
);

/// What every ray tracing pipeline of a device shares: the default intersection functions,
/// the indirect launch's kernel and the word `ASSERTS` builds' checks set.
pub(super) struct RayShared {
    library: Obj<ProtocolObject<dyn objc2_metal::MTLLibrary>>,
    groups: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    /// Copies a hit table with its handles' function IDs swapped, for statically linked
    /// kernels ([`Raygen::remap`]).
    remap: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    checks: GpuWord,
    reported: std::sync::atomic::AtomicU32,
}

impl RayShared {
    fn get(shared: &Shared) -> Result<&RayShared, Error> {
        if let Some(r) = shared.ray.get() {
            return Ok(r);
        }
        let library = super::source_library(&shared.device, &source())?;
        let f = MTL4LibraryFunctionDescriptor::new();
        f.setName(Some(&NSString::from_str("launch_groups")));
        f.setLibrary(Some(&library));
        let groups = shared.compute_state(&f, [1, 1, 1], "launch groups")?;
        let f = MTL4LibraryFunctionDescriptor::new();
        f.setName(Some(&NSString::from_str("remap_handles")));
        f.setLibrary(Some(&library));
        let remap = shared.compute_state(&f, [GROUP, 1, 1], "remap handles")?;
        let checks = GpuWord::new(&shared.device, "orr ray pipeline checks").ok_or_else(|| {
            Error::Metal {
                call: "newBufferWithLength",
                message: "ray pipeline checks".to_owned(),
            }
        })?;
        let made = RayShared {
            library: Obj(library),
            groups,
            remap,
            checks,
            reported: Default::default(),
        };
        // Of threads that race here, one's joins the residency set and serves; the others' are
        // dropped unused.
        Ok(shared.ray.get_or_init(|| {
            made.checks.make_resident(shared);
            made
        }))
    }

    /// The checks `ASSERTS` builds' launches found failing (`orr_shaders.pipeline`'s
    /// `PIPELINE_CHECK_*` bits) among completed work, logged once each.
    pub(super) fn failures(&self) -> u32 {
        // The GPU only ORs into the word.
        let bits = self.checks.read();
        let before = self
            .reported
            .fetch_or(bits, std::sync::atomic::Ordering::Relaxed);
        let new = bits & !before;
        if new & 1 != 0 {
            log::error!(
                "a trace's intersection function buffer index is neither past the hit table's \
                 prefix by the record its instance's contribution and geometry name nor the \
                 prefix record of its ray type: Metal does not take the last instancing \
                 level's offset alone, as the backend lays them out"
            );
        }
        if new & 2 != 0 {
            log::error!(
                "a launch ran a record's closest-hit, miss or callable stage that its raygen's \
                 reach leaves out, so its kernel links none to call"
            );
        }
        bits.count_ones()
    }
}

/// A raygen's launch kernel and the table of the stages it calls.
struct Raygen {
    state: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    table: Obj<ProtocolObject<dyn MTLVisibleFunctionTable>>,
    /// The address of its record.
    record: u64,
    /// The address of its function table's bits, one a stage, set where it holds it.
    linked: u64,
    /// With statically linked functions, each kernel has its own ID for a function, and hit
    /// records hold that of the first kernel that links it: pairs of that ID and this kernel's,
    /// which a launch swaps in a copy of the hit table.
    remap: Option<Arc<Allocation<u64>>>,
}

/// What the launch kernel of a raygen links.
struct Links {
    /// Its visible function table: stages and the binary functions that run for them.
    table: Vec<(usize, usize)>,
    /// The binary functions it links, in order.
    functions: BTreeSet<usize>,
    /// The levels of calls its threads keep stack for, as its stages' code nests them. Metal
    /// counts every indirect call as one: a stage another runs, the intersection function of a
    /// trace, and the any-hit the dispatcher calls from it.
    levels: u32,
}

impl Links {
    /// Of raygen `r` of `desc`, whose stages nest as `nesting` says, whose visible stages'
    /// functions are `visible`, and whose intersection functions are `groups`' and `prefix`, called
    /// by a dispatcher where it `dispatches`.
    fn new(
        desc: &RayPipelineDesc<'_>,
        r: &RaygenRecord<'_>,
        nesting: &Nesting<'_>,
        visible: &[(usize, usize)],
        groups: &[usize],
        prefix: usize,
        dispatches: bool,
    ) -> Result<Self, u32> {
        let called = |&&(s, _): &&(usize, usize)| desc.stages[s].entry.stage.called();
        let function = |stage: u32| {
            let at = visible.iter().find(|(s, _)| *s == stage as usize);
            at.expect("a checked call's stage is visible").1
        };
        let mut table: Vec<_> = match r.reach {
            Some(reach) => (reach.calls.iter())
                .map(|c| (c.stage as usize, function(c.runs)))
                .collect(),
            None => visible.iter().filter(called).copied().collect(),
        };
        let runs = |stage: u32| match r.reach {
            Some(reach) => (reach.calls.iter())
                .find(|c| c.stage == stage)
                .map(|c| c.runs),
            None => Some(stage),
        };
        let traces = r.reach.is_none_or(|reach| reach.traces);
        let trace = if traces { 1 + u32::from(dispatches) } else { 0 };
        let levels = nesting.levels(r.record.stage, &runs, trace)?;
        let mut functions = BTreeSet::new();
        if traces {
            table.extend(visible.iter().filter(|e| !called(e)));
            functions.extend(groups);
            functions.insert(prefix);
        }
        functions.extend(table.iter().map(|&(_, f)| f));
        Ok(Self {
            table,
            functions,
            levels,
        })
    }
}

/// A region of the pipeline's own records.
#[derive(Clone, Copy, Default)]
struct Region {
    address: u64,
    stride: u32,
    count: u32,
}

/// A ray tracing pipeline: a launch kernel per raygen, the binary functions they link and the
/// raygen, miss and callable records. Command lists keep what they use until their submit
/// completes, so dropping it is safe at any time.
pub struct RayPipeline {
    raygens: Vec<Raygen>,
    /// The size of the root the stages hold inline; 0 when none declares one.
    inline_root_bytes: u32,
    /// Every hit group's handle, in group order.
    handles: Vec<u8>,
    /// The handle of the hit table's prefix records.
    prefix: [u8; HANDLE_BYTES as usize],
    hit_records: Vec<u32>,
    hit_stride: u64,
    misses: Region,
    callables: Region,
    /// The kernel that turns an indirect launch's extent into threadgroups.
    launch_groups: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    /// The address of the word `ASSERTS` builds' checks set.
    checks: u64,
    records: Arc<Allocation<u8>>,
    /// The binary functions, which the kernels link and the hit records name.
    functions: Arc<Vec<Obj<BinaryFunction>>>,
    shared: Arc<Shared>,
}

impl Drop for RayPipeline {
    fn drop(&mut self) {
        let tables: Vec<_> = self.raygens.iter().map(|r| r.table.clone()).collect();
        self.shared.defer(Box::new(move |shared| {
            let mut r = lock(&shared.residency);
            for t in &tables {
                r.set.removeAllocation(ProtocolObject::from_ref(&**t));
            }
            r.dirty = true;
        }));
    }
}

impl RayPipeline {
    /// `None`: Metal compiles in a service of its own, whose CPU time no thread here takes.
    pub fn compile_cost(&self) -> Option<&crate::CompileCost> {
        None
    }

    /// The handle of hit group `group`, which starts each of its records.
    pub fn hit_handle(&self, group: u32) -> &[u8] {
        let at = group as usize * HANDLE_BYTES as usize;
        &self.handles[at..at + HANDLE_BYTES as usize]
    }

    /// The records a [`crate::HitTable`] holds before its record 0.
    pub fn hit_prefix_records(&self) -> u32 {
        METAL_HIT_PREFIX
    }

    /// Writes the records of a [`crate::HitTable`] of stride `stride` that come before its
    /// record 0 to `prefix`, [`Self::hit_prefix_records`] records long.
    pub fn write_hit_prefix(&self, prefix: &mut [u8], stride: u64) {
        assert_eq!(
            prefix.len() as u64,
            u64::from(METAL_HIT_PREFIX) * stride,
            "the prefix is {} records of {stride} bytes",
            METAL_HIT_PREFIX
        );
        prefix.fill(0);
        for record in prefix.chunks_mut(stride as usize) {
            record[..HANDLE_BYTES as usize].copy_from_slice(&self.prefix);
        }
    }

    /// The record data bytes hit group `group`'s shaders read after the handle.
    pub fn hit_record_bytes(&self, group: u32) -> u32 {
        self.hit_records[group as usize]
    }

    /// The least stride of a [`crate::HitTable`] this pipeline traces.
    pub fn hit_stride(&self) -> u64 {
        self.hit_stride
    }

    /// Writes a record of hit group `group` with record data `data` at the start of `record`.
    pub fn write_hit_record(&self, record: &mut [u8], group: u32, data: &[u8]) {
        assert!(
            data.len() >= self.hit_record_bytes(group) as usize,
            "hit group {group} reads {} bytes of record data; {} given",
            self.hit_record_bytes(group),
            data.len()
        );
        let (handle, rest) = record.split_at_mut(HANDLE_BYTES as usize);
        handle.copy_from_slice(self.hit_handle(group));
        rest[..data.len()].copy_from_slice(data);
    }
}

/// What a binary function is compiled from: a stage, and the function of its library when it
/// is not the entry's own (a procedural group's intersection with its any-hit), or one of the
/// default functions.
enum Source<'a> {
    Stage(&'a ShaderStage<'a>, Option<String>),
    Default(&'static str),
}

impl Device {
    /// Creates a ray tracing pipeline from `desc`: its functions compiled on `desc.threads`,
    /// each once per device and through the pipeline cache.
    pub fn create_ray_pipeline(
        &self,
        desc: &RayPipelineDesc<'_>,
        name: &str,
    ) -> Result<RayPipeline, Error> {
        let _zone = crate::zone!("create pipeline", name);
        let shared = &self.shared;
        let caps = &shared.caps;
        if !caps.ray_dispatch {
            return Err(Error::Unsupported {
                device: caps.device_name.clone(),
                missing: "ray tracing pipelines (intersection function buffers, Apple9)".into(),
            });
        }
        let invalid = |what: String| Error::Invalid(format!("ray pipeline {name}: {what}"));
        let CheckedRayPipeline {
            inline_root_bytes: root,
            hit_records,
        } = desc.check(caps, name)?;

        // The binary functions: each closest-hit, miss and callable stage's visible function,
        // and each hit group's intersection function, shared between groups alike.
        let mut sources: Vec<Source<'_>> = Vec::new();
        let mut visible = Vec::new();
        for (i, s) in desc.stages.iter().enumerate() {
            match s.entry.stage {
                kind if kind.called() => {
                    visible.push((i, sources.len()));
                    sources.push(Source::Stage(s, None));
                }
                // What the triangle dispatcher calls for a record of a group with this any-hit.
                Stage::AnyHit => {
                    visible.push((i, sources.len()));
                    let call = format!("{}{METAL_ANY_HIT_CALL}", s.metal_name()?);
                    sources.push(Source::Stage(s, Some(call)));
                }
                _ => {}
            }
        }
        // Each hit group's intersection function, by its index among the binary functions: a
        // stage's own, a procedural pair's or the default, each compiled once.
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum Isect {
            Own(u32),
            Pair(u32, u32),
            Accept,
        }
        let mut made = std::collections::HashMap::new();
        let mut groups = Vec::with_capacity(desc.hit_groups.len());
        for g in desc.hit_groups {
            let key = match (g.intersection, g.any_hit) {
                (Some(isect), Some(any)) => Isect::Pair(isect, any),
                (Some(i), None) | (None, Some(i)) => Isect::Own(i),
                (None, None) => Isect::Accept,
            };
            let f = match made.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    sources.push(match key {
                        Isect::Pair(isect, any) => {
                            let (is, a) =
                                (&desc.stages[isect as usize], &desc.stages[any as usize]);
                            // The pair's function is the intersection's library's, which runs
                            // the any-hit under the intersection's constants.
                            if !std::ptr::eq(is.module, a.module)
                                || is.spec.bytes != a.spec.bytes
                                || is.spec.entries != a.spec.entries
                            {
                                return Err(invalid(format!(
                                    "intersection {:?} and any-hit {:?} of one group come from \
                                     different modules or constants: Metal runs them as one \
                                     function of the intersection's module",
                                    is.entry.name, a.entry.name
                                )));
                            }
                            let any_name = a.entry.name.to_str().map_err(|_| {
                                invalid(format!("any-hit {:?} is not named in UTF-8", a.entry.name))
                            })?;
                            Source::Stage(is, Some(format!("{}__{any_name}", is.metal_name()?)))
                        }
                        Isect::Own(i) => Source::Stage(&desc.stages[i as usize], None),
                        Isect::Accept => Source::Default("orr_accept_triangle"),
                    });
                    *e.insert(sources.len() - 1)
                }
            };
            groups.push(f);
        }
        // The prefix records' function, which a hit through an instance structure runs: the
        // dispatcher of a triangle group's any-hit module, or, where no triangle group has an
        // any-hit, the default, which accepts as every triangle record does.
        let dispatching = desc
            .hit_groups
            .iter()
            .find(|g| g.intersection.is_none() && g.any_hit.is_some())
            .and_then(|g| g.any_hit);
        sources.push(match dispatching {
            Some(any) => Source::Stage(
                &desc.stages[any as usize],
                Some(METAL_TRIANGLE_DISPATCHER.to_owned()),
            ),
            None => Source::Default("orr_accept_triangle"),
        });
        let prefix_function = sources.len() - 1;
        let dispatches = dispatching.is_some();
        let nesting = Nesting {
            calls: (desc.stages.iter())
                .map(|s| {
                    s.code.stage_calls(s.entry.name).ok_or_else(|| {
                        invalid(format!(
                            "the code of {:?} does not say which stages it runs",
                            s.entry.name
                        ))
                    })
                })
                .collect::<Result<_, _>>()?,
            callables: (desc.callables.iter())
                .map(|c| c.map(|record| record.stage))
                .collect(),
            invoked: (desc.hit_groups.iter())
                .filter_map(|g| g.closest_hit)
                .chain(desc.misses.iter().map(|m| m.stage))
                .collect(),
            max_recursion: desc.max_recursion,
        };
        let launches = (desc.raygens.iter())
            .map(|r| {
                Links::new(
                    desc,
                    r,
                    &nesting,
                    &visible,
                    &groups,
                    prefix_function,
                    dispatches,
                )
            })
            .collect::<Result<Vec<Links>, u32>>()
            .map_err(|stage| {
                invalid(format!(
                    "a chain of calls leads from callable stage {:?} back to it",
                    desc.stages[stage as usize].entry.name
                ))
            })?;
        let started = std::time::Instant::now();
        let ray = RayShared::get(shared)?;
        // Metal's capture layer hands out the compiler's binary functions without its wrapper,
        // then throws when a pipeline links one ("unrecognized selector baseObject", macOS
        // 27.2), so under it, or when the device asks, each launch kernel links the functions
        // statically and finds them by name.
        let statically = shared.static_ray_linking;
        let (functions, named) = if statically {
            let mut named: Vec<((Obj<MTL4FunctionDescriptor>, String), blake3::Hash)> =
                Vec::with_capacity(sources.len());
            for source in &sources {
                let (function, key, label) = self.function_source(ray, source)?;
                // A kernel finds a statically linked function by name: a specialization by the
                // name it is given, unique per key, and a plain function by its library name.
                let named_as = match function.downcast::<MTL4SpecializedFunctionDescriptor>() {
                    Ok(specialized) => {
                        let unique = format!("{label}_{}", &key.to_hex()[..16]);
                        specialized.setSpecializedName(Some(&NSString::from_str(&unique)));
                        (Retained::into_super(specialized), unique)
                    }
                    Err(plain) => (plain, label.to_owned()),
                };
                named.push(((Obj(named_as.0), named_as.1), key));
            }
            (Vec::new(), named)
        } else {
            let compiled = desc.threads.map(sources.len(), |i| {
                self.binary_function(ray, &sources[i], name)
            });
            let functions = compiled.into_iter().collect::<Result<Vec<_>, _>>()?;
            (functions, Vec::new())
        };
        let function_keys: Vec<_> = (functions.iter().map(|(_, k, _)| k))
            .chain(named.iter().map(|(_, k)| k))
            .collect();
        let states = desc.threads.map(desc.raygens.len(), |i| {
            let linked = &launches[i].functions;
            let s = &desc.stages[desc.raygens[i].record.stage as usize];
            let function = s.function(shared)?;
            let d = super::pipeline::compute_descriptor(shared, &function, [GROUP, 1, 1], name);
            let mut key = blake3::Hasher::new();
            key.update(b"launch");
            s.key(&mut key);
            for &f in linked {
                key.update(function_keys[f].as_bytes());
            }
            key.update(&launches[i].levels.to_le_bytes());
            key.update(&[u8::from(statically)]);
            // The depth is the dynamic linking descriptor's, also where the functions link
            // statically.
            let linking = MTL4PipelineStageDynamicLinkingDescriptor::new();
            linking.setMaxCallStackDepth(launches[i].levels as usize);
            if statically {
                let linked_statically = MTL4StaticLinkingDescriptor::new();
                let refs: Vec<&MTL4FunctionDescriptor> =
                    linked.iter().map(|&f| &*named[f].0.0.0).collect();
                linked_statically
                    .setFunctionDescriptors(Some(&objc2_foundation::NSArray::from_slice(&refs)));
                d.setStaticLinkingDescriptor(Some(&linked_statically));
            } else {
                d.setSupportBinaryLinking(true);
                let refs: Vec<&BinaryFunction> = linked.iter().map(|&f| &*functions[f].0).collect();
                linking
                    .setBinaryLinkedFunctions(Some(&objc2_foundation::NSArray::from_slice(&refs)));
            }
            shared.cached_linked_compute(key.finalize(), self.cached_only, &d, &linking, name)
        });
        let states = states.into_iter().collect::<Result<Vec<_>, _>>()?;
        // The pipeline is one entry of the cache's report, a hit when the cache held every
        // part of it.
        let hit = functions.iter().all(|(.., hit)| *hit) && states.iter().all(|(_, hit)| *hit);
        shared.pipeline_cache.count(hit);
        let states: Vec<_> = states.into_iter().map(|(s, _)| s).collect();
        log::debug!(
            "ray pipeline {name}: {} functions, {} launch kernels with stack for {:?} levels of \
             calls, {:.1} ms with {:?}",
            functions.len(),
            states.len(),
            launches.iter().map(|l| l.levels).collect::<Vec<_>>(),
            started.elapsed().as_secs_f64() * 1e3,
            desc.threads
        );

        // Function handles, which every kernel that links a function shares.
        let handle = |state: &ProtocolObject<dyn MTLComputePipelineState>, f: usize| {
            match named.get(f) {
                Some(((_, n), _)) => state.functionHandleWithName(&NSString::from_str(n)),
                None => state.functionHandleWithBinaryFunction(&functions[f].0),
            }
            .ok_or_else(|| {
                let n = named.get(f).map_or("", |((_, n), _)| n.as_str());
                invalid(format!("no handle of binary function {f} {n:?}"))
            })
        };
        let mut ids = vec![0u64; sources.len()];
        let mut pairs: Vec<Vec<u64>> = vec![Vec::new(); states.len()];
        for &f in groups.iter().chain([&prefix_function]) {
            if ids[f] != 0 {
                continue;
            }
            let mut linking = (states.iter().zip(&mut pairs).zip(&launches))
                .filter(|(_, l)| l.functions.contains(&f))
                .map(|(s, _)| s);
            // A function no launch traces to keeps the ID 0, which no launch reads.
            let Some((first, _)) = linking.next() else {
                continue;
            };
            let id = id_bits(handle(first, f)?.gpuResourceID());
            for (s, pairs) in linking {
                let own = id_bits(handle(s, f)?.gpuResourceID());
                if own == id {
                    continue;
                }
                if !statically {
                    return Err(invalid(format!(
                        "binary function {f} has another resource ID in another launch kernel, \
                         though compiled pipeline-independent"
                    )));
                }
                pairs.extend([id, own]);
            }
            ids[f] = id;
        }
        let mut prefix = [0u8; HANDLE_BYTES as usize];
        prefix[0..8].copy_from_slice(&ids[prefix_function].to_le_bytes());
        let mut handles = vec![0u8; desc.hit_groups.len() * HANDLE_BYTES as usize];
        for ((g, f), h) in desc
            .hit_groups
            .iter()
            .zip(&groups)
            .zip(handles.as_chunks_mut::<{ HANDLE_BYTES as usize }>().0)
        {
            let HitGroup {
                closest_hit,
                any_hit,
                intersection,
            } = *g;
            h[0..8].copy_from_slice(&ids[*f].to_le_bytes());
            for (at, s) in [(8, closest_hit), (12, any_hit), (16, intersection)] {
                h[at..at + 4].copy_from_slice(&s.map_or(0, |s| s + 1).to_le_bytes());
            }
        }
        let stride = |data: usize| {
            (u64::from(HANDLE_BYTES) + data as u64).next_multiple_of(u64::from(HANDLE_ALIGN))
        };
        let hit_stride = stride(hit_records.iter().copied().max().unwrap_or(0) as usize);
        let most = |records: &mut dyn Iterator<Item = &ShaderRecord<'_>>| {
            stride(records.map(|r| r.data.len()).max().unwrap_or(0))
        };
        let raygen_stride = most(&mut desc.raygens.iter().map(|r| &r.record));
        let miss_stride = most(&mut desc.misses.iter());
        let callable_stride = most(&mut desc.callables.iter().flatten());
        let max_stride = u64::from(MAX_RECORD_STRIDE);
        if let Some(s) = [raygen_stride, miss_stride, callable_stride, hit_stride]
            .into_iter()
            .find(|&s| s > max_stride)
        {
            return Err(invalid(format!(
                "records of {s} bytes are over the device's {max_stride}"
            )));
        }
        let align = u64::from(TABLE_ALIGN);
        let starts = [
            0,
            (raygen_stride * desc.raygens.len() as u64).next_multiple_of(align),
        ];
        let callable_start =
            (starts[1] + miss_stride * desc.misses.len() as u64).next_multiple_of(align);
        let linked_start = (callable_start + callable_stride * desc.callables.len() as u64)
            .next_multiple_of(align);
        let linked_stride = 4 * desc.stages.len().div_ceil(32) as u64;
        let size = linked_start + linked_stride * desc.raygens.len() as u64;
        let mut records = malloc::<u8>(shared, MemoryKind::Upload, size.max(16), name, false)?;
        let base = records.gpu().address().0;
        {
            let bytes = records.as_mut_slice().expect("upload is mapped");
            bytes.fill(0);
            let mut put = |at: u64, r: &ShaderRecord<'_>| {
                let at = at as usize;
                bytes[at..at + 4].copy_from_slice(&(r.stage + 1).to_le_bytes());
                let data = at + HANDLE_BYTES as usize;
                bytes[data..data + r.data.len()].copy_from_slice(r.data);
            };
            for (i, r) in desc.raygens.iter().enumerate() {
                put(starts[0] + raygen_stride * i as u64, &r.record);
            }
            for (i, r) in desc.misses.iter().enumerate() {
                put(starts[1] + miss_stride * i as u64, r);
            }
            for (i, r) in desc.callables.iter().enumerate() {
                if let Some(r) = r {
                    put(callable_start + callable_stride * i as u64, r);
                }
            }
            for (i, l) in launches.iter().enumerate() {
                let at = (linked_start + linked_stride * i as u64) as usize;
                for &(stage, _) in &l.table {
                    bytes[at + stage / 8] |= 1 << (stage % 8);
                }
            }
        }

        // Each kernel's table of the visible stages, by stage index.
        let mut raygens = Vec::with_capacity(states.len());
        for (i, (state, pairs)) in states.into_iter().zip(pairs).enumerate() {
            let remap = if pairs.is_empty() {
                None
            } else {
                let mut a =
                    malloc::<u64>(shared, MemoryKind::Upload, pairs.len() as u64, name, false)?;
                a.as_mut_slice()
                    .expect("upload is mapped")
                    .copy_from_slice(&pairs);
                Some(Arc::new(a))
            };
            let td = MTLVisibleFunctionTableDescriptor::new();
            // SAFETY: a count, which Metal sizes the table by.
            unsafe { td.setFunctionCount(desc.stages.len()) };
            let table = state
                .newVisibleFunctionTableWithDescriptor(&td)
                .ok_or_else(|| invalid("no visible function table".into()))?;
            table.setLabel(Some(&NSString::from_str(name)));
            for &(stage, f) in &launches[i].table {
                let h = handle(&state, f)?;
                // SAFETY: the handle is of a function the kernel links, of the table's
                // signature, at an index below the table's count.
                unsafe { table.setFunction_atIndex(Some(&h), stage) };
            }
            {
                let mut r = lock(&shared.residency);
                r.set.addAllocation(ProtocolObject::from_ref(&*table));
                r.dirty = true;
            }
            raygens.push(Raygen {
                state,
                table: Obj(table),
                record: base + starts[0] + raygen_stride * i as u64,
                linked: base + linked_start + linked_stride * i as u64,
                remap,
            });
        }
        let region = |start: u64, stride: u64, count: usize| Region {
            address: if count == 0 { 0 } else { base + start },
            stride: stride as u32,
            count: count as u32,
        };
        Ok(RayPipeline {
            raygens,
            inline_root_bytes: root,
            handles,
            prefix,
            hit_records,
            hit_stride,
            misses: region(starts[1], miss_stride, desc.misses.len()),
            callables: region(callable_start, callable_stride, desc.callables.len()),
            launch_groups: ray.groups.clone(),
            checks: ray.checks.address(),
            records: Arc::new(records),
            functions: Arc::new(functions.into_iter().map(|(f, ..)| f).collect()),
            shared: Arc::clone(shared),
        })
    }

    /// The binary function `source` describes, its cache key and whether the cache held it,
    /// compiled pipeline-independent.
    fn binary_function(
        &self,
        ray: &RayShared,
        source: &Source<'_>,
        name: &str,
    ) -> Result<(Obj<BinaryFunction>, blake3::Hash, bool), Error> {
        let (function, key, label) = self.function_source(ray, source)?;
        let d = MTL4BinaryFunctionDescriptor::new();
        d.setName(&NSString::from_str(&key.to_hex()));
        d.setFunctionDescriptor(&function);
        d.setOptions(MTL4BinaryFunctionOptions::PipelineIndependent);
        let (f, hit) =
            self.shared
                .cached_binary(key, self.cached_only, &d, &format!("{name}: {label}"))?;
        Ok((f, key, hit))
    }

    /// The function `source` describes, its cache key and its label.
    fn function_source<'s>(
        &self,
        ray: &RayShared,
        source: &'s Source<'s>,
    ) -> Result<(Retained<MTL4FunctionDescriptor>, blake3::Hash, &'s str), Error> {
        let shared = &self.shared;
        let mut key = blake3::Hasher::new();
        key.update(b"binary");
        let (function, label): (Retained<MTL4FunctionDescriptor>, &str) = match source {
            Source::Stage(s, function) => {
                s.key(&mut key);
                match function {
                    Some(f) => {
                        key.update(f.as_bytes());
                        (s.function_named(shared, f)?, f)
                    }
                    None => (s.function(shared)?, s.metal_name()?),
                }
            }
            Source::Default(f) => {
                key.update(f.as_bytes());
                key.update(source_hash().as_bytes());
                let d = MTL4LibraryFunctionDescriptor::new();
                d.setName(Some(&NSString::from_str(f)));
                d.setLibrary(Some(&ray.library));
                (Retained::into_super(d), f)
            }
        };
        Ok((function, key.finalize(), label))
    }
}

/// The hash of the default functions' source, which their cache keys hold.
fn source_hash() -> &'static blake3::Hash {
    static HASH: OnceLock<blake3::Hash> = OnceLock::new();
    HASH.get_or_init(|| blake3::hash(source().as_bytes()))
}

impl CommandList<'_> {
    /// Runs raygen `raygen` of `p` once per element of `extent`, with `root` its inline root,
    /// its traces choosing records of `hits`.
    pub fn trace_rays<R: Pod>(
        &mut self,
        p: &RayPipeline,
        raygen: u32,
        hits: &HitTable,
        root: &R,
        extent: [u32; 3],
    ) {
        let groups = [extent[0].div_ceil(GROUP), extent[1], extent[2]];
        if groups.contains(&0) {
            return;
        }
        let bind = self.bind_rays(p, raygen, hits, root, extent, 0);
        self.compute(move |e, table| {
            bind(e, table);
            e.dispatchThreadgroups_threadsPerThreadgroup(
                super::command::size(groups),
                super::command::size([GROUP, 1, 1]),
            );
        });
    }

    /// As [`Self::trace_rays`], over the extent `args` holds on the GPU (width, height,
    /// depth). Order its writes before the launch with [`crate::Hazards::DRAW_ARGUMENTS`].
    pub fn trace_rays_indirect<R: Pod>(
        &mut self,
        p: &RayPipeline,
        raygen: u32,
        hits: &HitTable,
        root: &R,
        args: GpuPtr<DispatchArgs>,
    ) {
        // The threadgroup counts, in the list's inline memory; the caller's barrier on `args`
        // holds for this dispatch too, which runs in the launch's stage.
        let at = self.inline_bytes(&[0; size_of::<DispatchArgs>()]);
        let a = GroupArgs {
            extent: args.address().0,
            groups: at,
        };
        self.dispatch_state(
            &p.launch_groups,
            bytemuck::bytes_of(&a),
            [1, 1, 1],
            [1, 1, 1],
        );
        self.compute(|e, _| {
            e.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                MTLStages::Dispatch,
                MTLStages::Dispatch,
                MTL4VisibilityOptions::Device,
            );
        });
        let bind = self.bind_rays(p, raygen, hits, root, [0; 3], args.address().0);
        self.compute(move |e, table| {
            bind(e, table);
            // SAFETY: the counts are in the list's inline memory, written above.
            unsafe {
                e.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                    at,
                    super::command::size([GROUP, 1, 1]),
                );
            }
        });
    }

    /// What binds raygen `raygen`'s kernel with `root` at buffer 0 and its launch block, which
    /// `root` follows, at 3, for the launch's command to run first: the extent `extent`, or the one at
    /// `extent_address` when that is not 0.
    fn bind_rays<R: Pod>(
        &mut self,
        p: &RayPipeline,
        raygen: u32,
        hits: &HitTable,
        root: &R,
        extent: [u32; 3],
        extent_address: u64,
    ) -> impl FnOnce(
        &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        &ProtocolObject<dyn MTL4ArgumentTable>,
    ) + 'static {
        assert_eq!(
            size_of::<R>(),
            p.inline_root_bytes as usize,
            "the root is not the size of the stages' inline root"
        );
        if hits.count > 0 {
            assert!(
                hits.stride >= p.hit_stride()
                    && hits.stride <= u64::from(MAX_RECORD_STRIDE)
                    && hits.stride.is_multiple_of(u64::from(HANDLE_ALIGN))
                    && hits.address.0.is_multiple_of(u64::from(TABLE_ALIGN)),
                "hit table {hits:?}: the stride is at least {} and at most {MAX_RECORD_STRIDE}, \
                 a multiple of {HANDLE_ALIGN}, and the address a multiple of {TABLE_ALIGN}",
                p.hit_stride()
            );
        }
        let r = &p.raygens[raygen as usize];
        let mut hits_address = hits.address.0;
        if let Some(pairs) = r.remap.as_ref().filter(|_| hits.count > 0) {
            let prefix = u64::from(METAL_HIT_PREFIX) * hits.stride;
            let records = hits.count + u64::from(METAL_HIT_PREFIX);
            let bytes = records * hits.stride;
            let copy = malloc::<u8>(
                &p.shared,
                MemoryKind::DeviceLocal,
                bytes,
                "remapped hits",
                false,
            )
            .expect("remapped hit table");
            let args = RemapArgs {
                src: hits.address.0 - prefix,
                dst: copy.gpu().address().0,
                pairs: pairs.gpu().address().0,
                pair_count: (pairs.len() / 2) as u32,
                records: records as u32,
                stride_words: (hits.stride / 8) as u32,
                pad: 0,
            };
            hits_address = args.dst + prefix;
            let state = RayShared::get(&p.shared)
                .expect("ray pipelines' kernels")
                .remap
                .clone();
            self.dispatch_state(
                &state,
                bytemuck::bytes_of(&args),
                [(records as u32).div_ceil(GROUP), 1, 1],
                [GROUP, 1, 1],
            );
            self.barrier(
                crate::Stages::COMPUTE,
                crate::Stages::COMPUTE,
                crate::Hazards::empty(),
            );
            self.keep.push(Box::new((copy, Arc::clone(pairs))));
        }
        let launch = PipelineLaunch {
            table: id_bits(r.table.gpuResourceID()),
            raygen: r.record,
            hits: hits_address,
            misses: p.misses.address,
            callables: p.callables.address,
            extent_address,
            checks: p.checks,
            linked: r.linked,
            hit_stride: hits.stride as u32,
            hit_count: hits.count as u32,
            miss_stride: p.misses.stride,
            miss_count: p.misses.count,
            callable_stride: p.callables.stride,
            callable_count: p.callables.count,
            reserved0: 0,
            reserved1: 0,
            extent: [extent[0], extent[1], extent[2], 0],
            pool: self.queue.shared.bindings.pool_base_id,
            samplers: self.queue.shared.bindings.samplers_address,
        };
        let launch = self.inline_parts(&[bytemuck::bytes_of(&launch), bytemuck::bytes_of(root)]);
        let root = launch + size_of::<PipelineLaunch>() as u64;
        let state = r.state.clone();
        self.keep.push(Box::new((
            r.state.clone(),
            r.table.clone(),
            Arc::clone(&p.records),
            Arc::clone(&p.functions),
        )));
        move |e, table| {
            e.setComputePipelineState(&state);
            // SAFETY: the copies live in the list's inline blocks until the submit completes.
            unsafe {
                table.setAddress_atIndex(root, 0);
                table.setAddress_atIndex(launch, 3);
            }
            e.setArgumentTable(Some(table));
        }
    }
}
