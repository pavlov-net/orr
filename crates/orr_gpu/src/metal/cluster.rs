//! Cluster and partitioned acceleration structures, which Metal lacks, emulated over its
//! classic ones.
//!
//! Every object lives in the caller's memory behind a 64-byte header (its kind, size and the
//! Metal resource ID of the acceleration structure standing for it), so moves are copies and
//! kernels find a structure from an address. The Metal structures themselves live in the
//! backend's own allocations; [`Objects`] keeps them by the address of their object and
//! releases one when another object is placed over its memory or that memory is freed.
//!
//! - A CLAS holds its triangles (vertices, indices and per-triangle data:
//!   [`METAL_TRIANGLE_WORDS`], which points into the memory of the triangle's micromap) and a
//!   Metal BLAS over those its micromap doesn't make transparent. A CLAS of an op marked
//!   [`RtasFlags::FLAT_ONLY`] has no Metal BLAS.
//! - A cluster BLAS marked [`RtasFlags::TRANSIENT`] is an instance structure over its CLAS'
//!   BLAS, a cheap build that traces through three levels; any other is one flat BLAS over
//!   the same triangles, slower to build and faster to trace.
//! - A PTLAS keeps its instances' last writes and its partitions' translations, and is
//!   rebuilt whole from them, with the instance count read on the GPU.
//!
//! Metal builds only what the CPU encodes with exact counts, so cluster ops copy their
//! records back and finish in a CPU step ([`CommandList::split`]) once the GPU has written
//! them. PTLAS builds need none.
//! The work recorded after a step is encoded once the step has created its structures, so it
//! sees them ([`super::command::HostStep`]).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{
    MTL4AccelerationStructureDescriptor, MTL4AccelerationStructureGeometryDescriptor,
    MTL4AccelerationStructureTriangleGeometryDescriptor, MTL4BufferRange,
    MTL4ComputeCommandEncoder, MTL4IndirectInstanceAccelerationStructureDescriptor,
    MTL4InstanceAccelerationStructureDescriptor, MTL4LibraryFunctionDescriptor,
    MTL4PrimitiveAccelerationStructureDescriptor, MTLAccelerationStructure,
    MTLAccelerationStructureDescriptor, MTLAccelerationStructureInstanceDescriptorType,
    MTLAccelerationStructureUsage, MTLAttributeFormat, MTLComputePipelineState, MTLDevice,
    MTLIndexType, MTLResidencySet,
};

use orr_shaders::abi::{METAL_TRIANGLE_WORDS, metal_defines};

use super::accel::usage;
use super::command::{BUILDS_PER_ENCODER, CommandList};
use super::device::{Device, Shared};
use super::heap::id_bits;
use super::memory::{Allocation, malloc};
use super::{GpuWord, Obj, lock};
use crate::cluster_runs::{Run, TRANSPARENT, cluster_runs, instance_runs};
use crate::rtas::consts;
use crate::rtas_ops::{PtlasArgs, RtasIo, RtasLimits, RtasMode, RtasOp, RtasOpDesc, RtasSizes};
use crate::{Error, GpuAddress, GpuPtr, Hazards, MemoryKind, RtasFlags, Stages};

type Structure = ProtocolObject<dyn MTLAccelerationStructure>;

/// A structure, what to build it from and the scratch the build needs.
type Build = (
    Obj<Structure>,
    Retained<MTL4AccelerationStructureDescriptor>,
    u64,
);

/// The builds left for a later CPU step.
struct RemainingBuilds(Vec<Build>);

// SAFETY: the step takes the descriptors whole; no other thread holds them.
unsafe impl Send for RemainingBuilds {}

const SOURCE: &str = include_str!("cluster.msl");
pub(super) const HEADER: u64 = 64;
/// Bytes of a triangle's primitive data.
pub(super) const DATA_BYTES: u64 = 4 * METAL_TRIANGLE_WORDS as u64;
/// Alignment of objects in the caller's memory.
pub(super) const ALIGN: u32 = 64;
/// Alignment of a PTLAS.
const PTLAS_ALIGN: u64 = 256;
const PTLAS_HEADER: u64 = 256;
/// Bytes of a stored PTLAS write and of a Metal indirect instance descriptor.
const WRITE_BYTES: u64 = 104;
pub(super) const INSTANCE_BYTES: u64 = 72;
/// Threads per group of every kernel here.
pub(super) const GROUP: u32 = 64;

/// Strides of the records `rtas` `store` writes: the Vulkan structs.
const CLAS_BUILD_STRIDE: u32 = 64;
const TEMPLATE_BUILD_STRIDE: u32 = 72;
const INSTANTIATE_STRIDE: u32 = 32;
const CLUSTER_BLAS_STRIDE: u32 = 16;
const MOVE_STRIDE: u32 = 8;
const PTLAS_COMMAND_STRIDE: u32 = 24;
const PTLAS_WRITE_STRIDE: u32 = 104;
const PTLAS_UPDATE_STRIDE: u32 = 16;
const PTLAS_TRANSLATE_STRIDE: u32 = 16;

/// Object kinds, as header word 0 and the kernels name them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Clas = 1,
    Template = 2,
    BlasInstanced = 3,
    BlasFlat = 4,
    Ptlas = 5,
    /// A classic TLAS's header (`accel.rs`).
    Tlas = 6,
}

/// What the CPU knows of an object at an address.
pub(super) struct Object {
    end: u64,
    kind: Kind,
    tris: u32,
    verts: u32,
    /// A CLAS or template's triangles in the order written by `pack`.
    runs: Vec<Run>,
    raw: Option<Obj<Structure>>,
}

/// The objects the backend placed, by start address.
#[derive(Default)]
pub(super) struct Objects {
    by_start: BTreeMap<u64, Object>,
}

impl Objects {
    /// Removes the objects overlapping `[start, end)` and returns their structures.
    fn evict(&mut self, start: u64, end: u64) -> Vec<Obj<Structure>> {
        let overlapping: Vec<u64> = self
            .by_start
            .range(..end)
            .rev()
            .take_while(|(_, o)| o.end > start)
            .map(|(&s, _)| s)
            .collect();
        overlapping
            .into_iter()
            .filter_map(|s| self.by_start.remove(&s).and_then(|o| o.raw))
            .collect()
    }

    fn insert(&mut self, start: u64, o: Object) -> Vec<Obj<Structure>> {
        let gone = self.evict(start, o.end);
        self.by_start.insert(start, o);
        gone
    }
}

impl Shared {
    /// Forgets the objects in `[start, end)`, memory being freed, and releases their
    /// structures; runs when nothing submitted uses them any more.
    pub(super) fn forget_objects(&self, start: u64, end: u64) {
        let gone = lock(&self.objects).evict(start, end);
        self.release_structures(gone);
    }

    fn release_structures(&self, gone: Vec<Obj<Structure>>) {
        if gone.is_empty() {
            return;
        }
        let mut r = lock(&self.residency);
        for s in &gone {
            r.set.removeAllocation(ProtocolObject::from_ref(&**s));
        }
        r.dirty = true;
    }

    /// Places `o` at `start`; the structures it covers are released once everything
    /// submitted before has completed.
    fn place(&self, start: u64, o: Object) {
        if let Some(raw) = &o.raw {
            let mut r = lock(&self.residency);
            r.set.addAllocation(ProtocolObject::from_ref(&**raw));
            r.dirty = true;
        }
        let gone = lock(&self.objects).insert(start, o);
        if !gone.is_empty() {
            self.defer(Box::new(move |shared| shared.release_structures(gone)));
        }
    }

    /// A Metal acceleration structure for `desc`, and the scratch its build needs.
    fn structure(&self, desc: &MTL4AccelerationStructureDescriptor) -> (Obj<Structure>, u64) {
        let base: &MTLAccelerationStructureDescriptor = desc;
        let sizes = self.device.accelerationStructureSizesWithDescriptor(base);
        let raw = self
            .device
            .newAccelerationStructureWithSize(sizes.accelerationStructureSize.max(1))
            .expect("newAccelerationStructureWithSize");
        (Obj(raw), sizes.buildScratchBufferSize as u64)
    }
}

/// The kernels of `cluster.msl`, compiled once per device.
pub(super) struct Kernels {
    pub(super) micromap: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    read_geometry: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    pack: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    blas_instances: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    blas_gather: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    copy_words: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    ptlas_clear: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    ptlas_apply: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    ptlas_descriptors: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    ptlas_check: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    ptlas_check_writes: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Kernels {
    pub(super) fn get(shared: &Shared) -> &Kernels {
        shared.cluster_kernels.get_or_init(|| {
            Kernels::new(shared).unwrap_or_else(|e| panic!("compiling the cluster kernels: {e}"))
        })
    }

    fn new(shared: &Shared) -> Result<Kernels, Error> {
        let mut defines = format!("#define TRANSPARENT_BIT {TRANSPARENT}u\n");
        for (name, index) in [
            ("TRANSPARENT", consts::OMM_INDEX_TRANSPARENT),
            ("OPAQUE", consts::OMM_INDEX_OPAQUE),
            ("UNKNOWN_TRANSPARENT", consts::OMM_INDEX_UNKNOWN_TRANSPARENT),
            ("UNKNOWN_OPAQUE", consts::OMM_INDEX_UNKNOWN_OPAQUE),
            ("DISABLE", consts::OMM_INDEX_DISABLE),
        ] {
            defines += &format!("#define OMM_INDEX_{name} ({index})\n");
        }
        let source = source(&format!("{defines}{SOURCE}"));
        let library = super::source_library(&shared.device, &source)?;
        let state = |name: &str| {
            let f = MTL4LibraryFunctionDescriptor::new();
            f.setName(Some(&NSString::from_str(name)));
            f.setLibrary(Some(&library));
            shared.compute_state(&f, [GROUP, 1, 1], name)
        };
        Ok(Kernels {
            micromap: state("micromap")?,
            read_geometry: state("read_geometry")?,
            pack: state("pack")?,
            blas_instances: state("blas_instances")?,
            blas_gather: state("blas_gather")?,
            copy_words: state("copy_words")?,
            ptlas_clear: state("ptlas_clear")?,
            ptlas_apply: state("ptlas_apply")?,
            ptlas_descriptors: state("ptlas_descriptors")?,
            ptlas_check: state("ptlas_check")?,
            ptlas_check_writes: state("ptlas_check_writes")?,
        })
    }
}

/// The debug PTLAS check's count of rejected builds, which the GPU adds to.
pub(super) struct PtlasCheck {
    failures: GpuWord,
    reported: std::sync::atomic::AtomicU32,
}

impl PtlasCheck {
    fn get(shared: &Shared) -> &PtlasCheck {
        shared.ptlas_check.get_or_init(|| {
            let failures = GpuWord::new(&shared.device, "orr PTLAS check failures")
                .expect("the PTLAS check's failure count");
            failures.make_resident(shared);
            PtlasCheck {
                failures,
                reported: Default::default(),
            }
        })
    }

    /// Rejected builds among completed work; logs the ones not reported before.
    pub(super) fn failures(&self) -> u32 {
        // The GPU only adds to the count.
        let n = self.failures.read();
        let before = self.reported.swap(n, Ordering::Relaxed);
        if n > before {
            log::error!(
                "{} PTLAS build(s) rejected: more commands than PtlasLimits::max_ops, an unknown op, two commands of one op type or a write's custom index above 24 bits",
                n - before
            );
        }
        n
    }
}

/// Little-endian word `i` of `bytes`.
fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(bytes.as_chunks().0[i])
}

fn word64(bytes: &[u8], i: usize) -> u64 {
    u64::from(word(bytes, i)) | u64::from(word(bytes, i + 1)) << 32
}

pub(super) fn range(address: u64, length: u64) -> MTL4BufferRange {
    MTL4BufferRange {
        bufferAddress: address,
        length,
    }
}

/// Bytes that `tris` triangles and `verts` vertices take in CLAS (`clas`) or templates, past
/// the headers.
fn geometry_bytes(clas: bool, tris: u32, verts: u32) -> u64 {
    let v = if clas { 12 * u64::from(verts) } else { 0 };
    v + (12 + DATA_BYTES) * u64::from(tris)
}

/// Bytes of a CLAS (`clas`) or template with `tris` triangles and `verts` vertices.
fn object_bytes(clas: bool, tris: u32, verts: u32) -> u64 {
    (HEADER + geometry_bytes(clas, tris, verts)).next_multiple_of(16)
}

/// Bytes of a PTLAS's state.
fn ptlas_bytes(instances: u32, partitions: u32) -> u64 {
    PTLAS_HEADER
        + 16 * (u64::from(partitions) + 1)
        + (WRITE_BYTES + INSTANCE_BYTES) * u64::from(instances)
}

fn args_stride(op: RtasOp) -> u32 {
    match op {
        RtasOp::BuildClas => CLAS_BUILD_STRIDE,
        RtasOp::BuildTemplates => TEMPLATE_BUILD_STRIDE,
        RtasOp::InstantiateTemplates => INSTANTIATE_STRIDE,
        RtasOp::BuildClusterBlas => CLUSTER_BLAS_STRIDE,
        RtasOp::Move => MOVE_STRIDE,
        RtasOp::Ptlas => PTLAS_COMMAND_STRIDE,
    }
}

/// `kernels` after what every kernel that writes instance descriptors or triangles shares.
pub(super) fn source(kernels: &str) -> String {
    format!(
        "{}{}{kernels}",
        metal_defines(),
        include_str!("instance.msl")
    )
}

fn max_args(d: &RtasOpDesc) -> u32 {
    match (d.op, d.limits) {
        (
            RtasOp::BuildClas | RtasOp::BuildTemplates | RtasOp::InstantiateTemplates,
            RtasLimits::Cluster(l),
        ) => l.max_args,
        (RtasOp::BuildClusterBlas, RtasLimits::Blas(l)) => l.max_args,
        (RtasOp::Move, RtasLimits::Move(l)) => l.max_args,
        (RtasOp::Ptlas, RtasLimits::Ptlas(l)) => l.max_ops,
        (op, limits) => panic!("{op:?} takes other limits than {limits:?}"),
    }
}

/// The Metal BLAS of the CLAS at `at`, one geometry per run.
fn clas_structure(
    shared: &Shared,
    flags: RtasFlags,
    at: u64,
    tris: u32,
    verts: u32,
    runs: &[Run],
) -> Build {
    let vertices = at + HEADER;
    let indices = vertices + 12 * u64::from(verts);
    let data = indices + 12 * u64::from(tris);
    // A CLAS is traced only below an instance structure, whose hits Metal sends to the hit
    // table's prefix record of the ray type when its geometry and instance offsets are 0
    // (`orr_shaders::abi::METAL_HIT_PREFIX`).
    let geometry = |r: &Run| {
        triangles(
            vertices,
            u64::from(verts),
            indices + 12 * u64::from(r.first),
            r.count,
            data + DATA_BYTES * u64::from(r.first),
            r.opaque,
            0,
        )
    };
    let geometries: Vec<_> = if runs.is_empty() {
        vec![triangles(
            vertices,
            u64::from(verts),
            indices,
            0,
            data,
            true,
            0,
        )]
    } else {
        runs.iter().map(geometry).collect()
    };
    let desc = primitive(&geometries, flags);
    let (s, scratch) = shared.structure(&desc);
    (s, desc, scratch)
}

/// The triangle geometry of a run of a CLAS, or of a flat BLAS's triangles of one geometry index
/// and opacity: unindexed when `indices` is 0. `geometry` is its intersection function table
/// offset: a flat BLAS's orr geometry index.
fn triangles(
    vertices: u64,
    verts: u64,
    indices: u64,
    tris: u32,
    data: u64,
    opaque: bool,
    geometry: u32,
) -> Retained<MTL4AccelerationStructureGeometryDescriptor> {
    let g = MTL4AccelerationStructureTriangleGeometryDescriptor::new();
    // SAFETY: the ranges are objects the build's kernels wrote, live until it completes.
    unsafe {
        g.setVertexBuffer(range(vertices, 12 * verts.max(1)));
        g.setVertexStride(12);
        g.setTriangleCount(tris as usize);
        if indices != 0 {
            g.setIndexBuffer(range(indices, 12 * u64::from(tris)));
        }
        g.setPrimitiveDataBuffer(range(data, DATA_BYTES * u64::from(tris)));
        g.setPrimitiveDataElementSize(DATA_BYTES as usize);
        g.setPrimitiveDataStride(DATA_BYTES as usize);
        g.setIntersectionFunctionTableOffset(geometry as usize);
    }
    g.setVertexFormat(MTLAttributeFormat::Float3);
    g.setIndexType(MTLIndexType::UInt32);
    g.setOpaque(opaque);
    // Cluster triangles take each candidate once, opaque ones too, since rays and instances
    // can force them non-opaque.
    g.setAllowDuplicateIntersectionFunctionInvocation(false);
    Retained::into_super(g)
}

fn primitive(
    geometries: &[Retained<MTL4AccelerationStructureGeometryDescriptor>],
    flags: RtasFlags,
) -> Retained<MTL4AccelerationStructureDescriptor> {
    let p = MTL4PrimitiveAccelerationStructureDescriptor::new();
    p.setGeometryDescriptors(Some(&NSArray::from_retained_slice(geometries)));
    p.setUsage(usage(flags));
    Retained::into_super(p)
}

fn instances(descriptors: u64, count: u32) -> Retained<MTL4AccelerationStructureDescriptor> {
    let t = MTL4InstanceAccelerationStructureDescriptor::new();
    // SAFETY: a kernel writes `count` descriptors at `descriptors` before the build.
    unsafe {
        t.setInstanceDescriptorBuffer(range(descriptors, INSTANCE_BYTES * u64::from(count.max(1))));
        t.setInstanceDescriptorStride(INSTANCE_BYTES as usize);
        t.setInstanceCount(count as usize);
    }
    t.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Indirect);
    t.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
    Retained::into_super(t)
}

/// The address of the Metal instance descriptors of a PTLAS whose state is at `state`.
fn ptlas_instances(state: u64, instances: u32, partitions: u32) -> u64 {
    state + PTLAS_HEADER + 16 * (u64::from(partitions) + 1) + WRITE_BYTES * u64::from(instances)
}

/// The rebuilt TLAS of a PTLAS whose state is at `state`.
fn ptlas_descriptor(
    state: u64,
    instances: u32,
    partitions: u32,
) -> Retained<MTL4AccelerationStructureDescriptor> {
    let t = MTL4IndirectInstanceAccelerationStructureDescriptor::new();
    let descriptors = ptlas_instances(state, instances, partitions);
    // SAFETY: the state holds `instances` descriptors and the count at header word 4.
    unsafe {
        t.setInstanceDescriptorBuffer(range(
            descriptors,
            INSTANCE_BYTES * u64::from(instances.max(1)),
        ));
        t.setInstanceDescriptorStride(INSTANCE_BYTES as usize);
        t.setMaxInstanceCount(instances as usize);
        t.setInstanceCountBuffer(range(state + 16, 4));
    }
    t.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Indirect);
    t.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
    Retained::into_super(t)
}

/// A header: kind, size, resource ID, then `extra` words.
pub(super) fn header(kind: Kind, size: u64, id: u64, extra: &[u32]) -> [u32; 16] {
    let mut h = [0u32; 16];
    h[0] = kind as u32;
    h[1] = size as u32;
    h[2] = id as u32;
    h[3] = (id >> 32) as u32;
    h[4..4 + extra.len()].copy_from_slice(extra);
    h
}

impl Device {
    /// The memory `d` needs at most: the implicit result (or the PTLAS) and scratch. One
    /// query sizes a whole batch; for an [`RtasMode::Explicit`] build of CLAS or templates,
    /// `result_max` is the most one of its results takes.
    pub fn rtas_sizes(&self, d: &RtasOpDesc) -> RtasSizes {
        d.check(&self.shared.caps.cluster);
        let n = u64::from(max_args(d));
        let align = u64::from(ALIGN);
        let result_max = match d.limits {
            RtasLimits::Cluster(l) if d.mode == RtasMode::Explicit => object_bytes(
                d.op != RtasOp::BuildTemplates,
                l.max_tris_per_cluster,
                l.max_verts_per_cluster,
            ),
            RtasLimits::Cluster(l) => {
                let clas = d.op != RtasOp::BuildTemplates;
                n * (HEADER + align) + geometry_bytes(clas, l.max_total_tris, l.max_total_verts)
            }
            RtasLimits::Blas(_) => n * HEADER,
            RtasLimits::Move(l) => l.max_bytes + n * align,
            RtasLimits::Ptlas(l) => {
                let desc = ptlas_descriptor(0, l.instances, l.partitions);
                let base: &MTLAccelerationStructureDescriptor = &desc;
                let sizes = self
                    .shared
                    .device
                    .accelerationStructureSizesWithDescriptor(base);
                return RtasSizes {
                    result_max: ptlas_bytes(l.instances, l.partitions),
                    scratch: (sizes.buildScratchBufferSize as u64).max(256),
                };
            }
        };
        // The backend allocates its own scratch for cluster ops.
        RtasSizes {
            result_max,
            scratch: 256,
        }
    }

    /// Bytes the CLAS of `clusters` clusters holding `tris` triangles and `verts` vertices in all
    /// are expected to take, each rounded up to a multiple of `align`, for budgets set before
    /// they are built. The total is a multiple of `align`, and they never take more here.
    pub fn clas_estimate(&self, clusters: u32, tris: u32, verts: u32, align: u64) -> u64 {
        (u64::from(clusters) * (HEADER + align.max(16) - 1) + geometry_bytes(true, tris, verts))
            .next_multiple_of(align)
    }

    /// Bytes per argument record of `op` in the layout `rtas` `store` writes. For
    /// [`RtasOp::Ptlas`], the command record.
    pub fn rtas_args_stride(&self, op: RtasOp) -> u32 {
        args_stride(op)
    }

    /// Bytes per record of the arrays PTLAS commands point at.
    pub fn ptlas_args_stride(&self, args: PtlasArgs) -> u32 {
        match args {
            PtlasArgs::Write => PTLAS_WRITE_STRIDE,
            PtlasArgs::Update => PTLAS_UPDATE_STRIDE,
            PtlasArgs::Translate => PTLAS_TRANSLATE_STRIDE,
        }
    }
}

/// A cluster op's records as the GPU wrote them, read back for its CPU step.
struct Readback {
    memory: Allocation<u8>,
    stride: usize,
    /// Byte offset of the explicit destinations, after the records.
    destinations: usize,
    starts: usize,
    words: usize,
}

impl Readback {
    fn bytes(&self) -> &[u8] {
        self.memory.as_slice().expect("readback is mapped")
    }

    fn count(&self, max: u32) -> u32 {
        word(self.bytes(), 0).min(max)
    }

    fn record(&self, i: usize) -> &[u8] {
        &self.bytes()[16 + i * self.stride..][..self.stride]
    }

    fn geometry(&self, i: usize, tris: u32) -> &[u32] {
        let first = word(&self.bytes()[self.starts..], i) as usize;
        let words: &[u32] = bytemuck::cast_slice(&self.bytes()[self.words..]);
        &words[first..first + tris as usize]
    }

    fn destination(&self, i: usize) -> u64 {
        u64::from_le_bytes(
            self.bytes()[self.destinations + 8 * i..][..8]
                .try_into()
                .unwrap(),
        )
    }
}

impl CommandList<'_> {
    /// Records `d` over the records and count kernels wrote at `io`, then makes the results
    /// visible to traces, builds and kernels. Order the argument writes before it with a
    /// barrier into [`Stages::AS_BUILD`].
    pub fn rtas_execute(&mut self, d: &RtasOpDesc, io: &RtasIo) {
        d.check(&self.queue.shared.caps.cluster);
        if d.op == RtasOp::Ptlas {
            self.ptlas(d, io);
        } else {
            let (d, io) = (*d, *io);
            let readback = self.read_records(&d, &io);
            self.split(Box::new(move |list: &mut CommandList<'_>| {
                list.cluster_step(&d, &io, &readback);
            }));
        }
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
    }

    /// Copies the count, the records and any explicit destinations into memory the CPU
    /// reads.
    fn read_records(&mut self, d: &RtasOpDesc, io: &RtasIo) -> Readback {
        let n = u64::from(max_args(d));
        let stride = u64::from(args_stride(d.op));
        let explicit = d.mode == RtasMode::Explicit;
        let destinations = 16 + n * stride;
        let starts = destinations + if explicit { 8 * n } else { 0 };
        let geometry = matches!(d.op, RtasOp::BuildClas | RtasOp::BuildTemplates)
            && d.mode != RtasMode::GetSizes
            && n != 0;
        let (words, bytes) = if geometry {
            let RtasLimits::Cluster(l) = d.limits else {
                unreachable!("max_args checks the limits")
            };
            let words = starts + 4 * n;
            (words, words + 4 * u64::from(l.max_total_tris))
        } else {
            (starts, starts)
        };
        let mut memory = malloc::<u8>(
            &self.queue.shared,
            MemoryKind::Readback,
            bytes,
            "rtas records",
            false,
        )
        .expect("rtas readback");
        let at = memory.gpu().address().0;
        self.barrier(
            Stages::ALL,
            Stages::TRANSFER | Stages::COMPUTE,
            Hazards::empty(),
        );
        // SAFETY: each range lies in memory the caller or this list owns.
        unsafe {
            let ptr = |a: u64| GpuPtr::<u8>::from_address(GpuAddress(a));
            self.copy(ptr(at), io.count.cast(), 4);
            if n > 0 {
                self.copy(ptr(at + 16), ptr(io.args.0), n * stride);
            }
            if explicit {
                self.copy(ptr(at + destinations), io.dst_addresses.cast(), 8 * n);
            }
        }
        if geometry {
            // The word after the count allocates slices of the triangle pool.
            memory.as_mut_slice().expect("mapped")[4..8].fill(0);
            let args = GeometryArgs {
                records: io.args.0,
                count: io.count.address().0,
                used: at + 4,
                starts: at + starts,
                words: at + words,
                stride: (stride / 4) as u32,
                capacity: n as u32,
            };
            let state = Kernels::get(&self.queue.shared).read_geometry.clone();
            self.dispatch_state(
                &state,
                bytemuck::bytes_of(&args),
                [n as u32, 1, 1],
                [GROUP, 1, 1],
            );
        }
        Readback {
            starts: starts as usize,
            words: words as usize,
            memory,
            stride: stride as usize,
            destinations: destinations as usize,
        }
    }

    /// The CPU half of a cluster op: encodes it from the records the GPU wrote.
    fn cluster_step(&mut self, d: &RtasOpDesc, io: &RtasIo, rb: &Readback) {
        let count = rb.count(max_args(d)) as usize;
        if count == 0 {
            return;
        }
        match d.op {
            RtasOp::BuildClas | RtasOp::BuildTemplates | RtasOp::InstantiateTemplates => {
                self.build_objects(d, io, rb, count);
            }
            RtasOp::BuildClusterBlas => self.build_blas(d, io, rb, count),
            RtasOp::Move => self.move_objects(d, io, rb, count),
            RtasOp::Ptlas => unreachable!("PTLAS builds take no CPU step"),
        }
    }

    /// Where `sizes` go: packed from `dst_implicit`, or at the explicit destinations; none
    /// when only sizing.
    fn destinations(d: &RtasOpDesc, io: &RtasIo, rb: &Readback, sizes: &[u64]) -> Vec<u64> {
        match d.mode {
            RtasMode::Implicit => {
                let mut at = io.dst_implicit.0;
                sizes
                    .iter()
                    .map(|&s| {
                        let a = at;
                        at = (at + s).next_multiple_of(u64::from(ALIGN));
                        a
                    })
                    .collect()
            }
            RtasMode::Explicit => Vec::from_fn(sizes.len(), |i| rb.destination(i)),
            RtasMode::GetSizes => Vec::new(),
        }
    }

    /// Memory this list keeps until its submit completes.
    fn scratch_memory(&mut self, kind: MemoryKind, bytes: u64, name: &str) -> Allocation<u8> {
        malloc::<u8>(&self.queue.shared, kind, bytes.max(16), name, false).expect(name)
    }

    /// Writes the results' addresses and sizes where the caller asked for them.
    fn write_results(&mut self, io: &RtasIo, addresses: &[u64], sizes: &[u64]) {
        let mut put = |dst: GpuPtr<u8>, bytes: Vec<u8>| {
            if dst == GpuPtr::NULL || bytes.is_empty() {
                return;
            }
            let mut m = self.scratch_memory(MemoryKind::Upload, bytes.len() as u64, "rtas results");
            m.as_mut_slice().unwrap()[..bytes.len()].copy_from_slice(&bytes);
            self.copy(dst, m.gpu(), bytes.len() as u64);
            self.keep.push(Box::new(m));
        };
        put(
            io.dst_addresses.cast(),
            addresses.iter().flat_map(|a| a.to_le_bytes()).collect(),
        );
        put(
            io.dst_sizes.cast(),
            sizes
                .iter()
                .flat_map(|&s| (s as u32).to_le_bytes())
                .collect(),
        );
    }

    /// Uploads `jobs` and runs `state` with one group per job.
    fn run_jobs<T: bytemuck::Pod>(
        &mut self,
        state: &Obj<ProtocolObject<dyn MTLComputePipelineState>>,
        jobs: &[T],
    ) {
        if jobs.is_empty() {
            return;
        }
        let bytes = bytemuck::cast_slice::<T, u8>(jobs);
        let mut m = self.scratch_memory(MemoryKind::Upload, bytes.len() as u64, "cluster jobs");
        m.as_mut_slice().unwrap()[..bytes.len()].copy_from_slice(bytes);
        let root = m.gpu().address().0;
        self.dispatch_state(
            state,
            &root.to_le_bytes(),
            [jobs.len() as u32, 1, 1],
            [GROUP, 1, 1],
        );
        self.keep.push(Box::new(m));
    }

    /// Writes 64-byte headers to their addresses.
    fn write_headers(&mut self, headers: &[(u64, [u32; 16])]) {
        let k = Kernels::get(&self.queue.shared);
        let bytes: Vec<u8> = headers
            .iter()
            .flat_map(|(_, h)| bytemuck::cast_slice::<u32, u8>(h).to_vec())
            .collect();
        let mut m = self.scratch_memory(MemoryKind::Upload, bytes.len() as u64, "cluster headers");
        m.as_mut_slice().unwrap()[..bytes.len()].copy_from_slice(&bytes);
        let src = m.gpu().address().0;
        let jobs: Vec<CopyJob> = headers
            .iter()
            .enumerate()
            .map(|(i, &(dst, _))| CopyJob {
                src: src + HEADER * i as u64,
                dst,
                words: 16,
                pad: 0,
            })
            .collect();
        self.keep.push(Box::new(m));
        let state = k.copy_words.clone();
        self.run_jobs(&state, &jobs);
    }

    /// Encodes `builds` with scratch of their own, in batches.
    fn encode_builds(&mut self, mut builds: Vec<Build>) {
        if builds.is_empty() {
            return;
        }
        let rest = builds.split_off(builds.len().min(BUILDS_PER_ENCODER));
        let offsets: Vec<u64> = builds
            .iter()
            .scan(0u64, |at, (_, _, s)| {
                let o = *at;
                *at += s.next_multiple_of(256).max(256);
                Some(o)
            })
            .collect();
        let total = offsets.last().unwrap() + builds.last().unwrap().2.max(256);
        let scratch = self.scratch_memory(MemoryKind::DeviceLocal, total, "cluster scratch");
        let base = scratch.gpu().address().0;
        self.barrier(Stages::ALL, Stages::AS_BUILD, Hazards::empty());
        self.keep.extend(
            builds
                .iter()
                .map(|(raw, _, _)| Box::new(raw.clone()) as Box<_>),
        );
        self.build(builds.len(), move |e| {
            for ((raw, desc, s), o) in builds.iter().zip(offsets) {
                // SAFETY: the structure, its inputs and its scratch range are live until the
                // submit completes.
                unsafe {
                    e.buildAccelerationStructure_descriptor_scratchBuffer(
                        raw,
                        desc,
                        range(base + o, (*s).max(256)),
                    );
                }
            }
        });
        self.keep.push(Box::new(scratch));
        if !rest.is_empty() {
            let rest = RemainingBuilds(rest);
            self.split(Box::new(move |list: &mut CommandList<'_>| {
                let rest = rest;
                list.encode_builds(rest.0);
            }));
        }
    }

    /// CLAS builds, template builds and instantiations. Each object's runs come from the readback,
    /// so `pack` writes its triangles in run order and a CLAS's Metal BLAS, one geometry per run,
    /// builds in the same list.
    fn build_objects(&mut self, d: &RtasOpDesc, io: &RtasIo, rb: &Readback, count: usize) {
        let shared = Arc::clone(&self.queue.shared);
        let clas = d.op != RtasOp::BuildTemplates;
        let structures = clas && !d.flags.contains(RtasFlags::FLAT_ONLY);
        // Triangles and vertices of each record.
        let mut templates = Vec::new();
        let shapes: Vec<(u32, u32)> = Vec::from_fn(count, |i| {
            let r = rb.record(i);
            if d.op == RtasOp::InstantiateTemplates {
                let template = word64(r, 2);
                let objects = lock(&shared.objects);
                let t = objects.by_start.get(&template).unwrap_or_else(|| {
                    panic!("instantiating {template:#x}, which holds no template")
                });
                if d.mode != RtasMode::GetSizes {
                    templates.push(t.runs.clone());
                }
                (t.tris, t.verts)
            } else {
                let bits = word(r, 2);
                (bits & 0x1ff, (bits >> 9) & 0x1ff)
            }
        });
        let sizes: Vec<u64> = shapes
            .iter()
            .map(|&(t, v)| object_bytes(clas, t, v))
            .collect();
        if d.mode == RtasMode::GetSizes {
            self.write_results(io, &[], &sizes);
            return;
        }
        let addresses = Self::destinations(d, io, rb, &sizes);
        let mut jobs = Vec::with_capacity(count);
        let mut builds = Vec::new();
        let mut ids = Vec::new();
        for (i, (&(tris, verts), &at)) in shapes.iter().zip(&addresses).enumerate() {
            let record = rb.record(i);
            let (runs, order) = if d.op == RtasOp::InstantiateTemplates {
                let runs = std::mem::take(&mut templates[i]);
                instance_runs(runs, word(record, 1) & 0xff_ffff, tris)
            } else if word64(record, 10) != 0 || word64(record, 14) != 0 {
                cluster_runs(rb.geometry(i, tris))
            } else {
                let w = word(record, 3);
                let run = Run {
                    geometry: w & 0xff_ffff,
                    opaque: w >> 31 != 0,
                    first: 0,
                    count: tris,
                };
                (if tris == 0 { Vec::new() } else { vec![run] }, Vec::new())
            };
            let raw = structures.then(|| {
                let (s, desc, scratch) = clas_structure(&shared, d.flags, at, tris, verts, &runs);
                ids.push((at, id_bits(s.gpuResourceID())));
                builds.push((s.clone(), desc, scratch));
                s
            });
            shared.place(
                at,
                Object {
                    end: at + sizes[i],
                    kind: if clas { Kind::Clas } else { Kind::Template },
                    tris,
                    verts,
                    runs,
                    raw,
                },
            );
            jobs.push(PackJob {
                dst: at,
                record: io.args.0 + i as u64 * u64::from(args_stride(d.op)),
                order: if order.is_empty() {
                    0
                } else {
                    self.inline_bytes(bytemuck::cast_slice(&order))
                },
                kind: match d.op {
                    RtasOp::BuildClas => 1,
                    RtasOp::BuildTemplates => 2,
                    _ => 3,
                },
                pad: 0,
            });
        }
        let pack = Kernels::get(&shared).pack.clone();
        self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.run_jobs(&pack, &jobs);
        self.write_results(io, &addresses, &sizes);
        if ids.is_empty() {
            return;
        }
        // Each CLAS header's resource ID, words 2 and 3.
        let bytes: Vec<u8> = ids.iter().flat_map(|(_, id)| id.to_le_bytes()).collect();
        let mut m = self.scratch_memory(MemoryKind::Upload, bytes.len() as u64, "cluster ids");
        m.as_mut_slice().unwrap()[..bytes.len()].copy_from_slice(&bytes);
        let src = m.gpu().address().0;
        let jobs: Vec<CopyJob> = ids
            .iter()
            .enumerate()
            .map(|(i, &(at, _))| CopyJob {
                src: src + 8 * i as u64,
                dst: at + 8,
                words: 2,
                pad: 0,
            })
            .collect();
        self.keep.push(Box::new(m));
        let copy = Kernels::get(&shared).copy_words.clone();
        self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.run_jobs(&copy, &jobs);
        self.encode_builds(builds);
    }

    /// Cluster BLAS builds.
    fn build_blas(&mut self, d: &RtasOpDesc, io: &RtasIo, rb: &Readback, count: usize) {
        let blas: Vec<(u64, u32)> = Vec::from_fn(count, |i| {
            let r = rb.record(i);
            (word64(r, 2), word(r, 0))
        });
        let sizes = vec![HEADER; count];
        if d.mode == RtasMode::GetSizes {
            self.write_results(io, &[], &sizes);
            return;
        }
        let addresses = Self::destinations(d, io, rb, &sizes);
        if d.flags.contains(RtasFlags::TRANSIENT) {
            self.build_instanced(&blas, &addresses);
            self.write_results(io, &addresses, &sizes);
        } else {
            // A flat BLAS needs its CLAS' triangle counts: the CLAS addresses come back in
            // a second step.
            let total: u64 = blas.iter().map(|&(_, n)| 8 * u64::from(n)).sum();
            let memory = self.scratch_memory(MemoryKind::Readback, total, "cluster BLAS CLAS");
            let at = memory.gpu().address().0;
            let mut offset = 0;
            self.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
            for &(list, n) in &blas {
                if n > 0 {
                    // SAFETY: the caller's CLAS address arrays and this list's readback.
                    unsafe {
                        self.copy(
                            GpuPtr::from_address(GpuAddress(at + offset)),
                            GpuPtr::from_address(GpuAddress(list)),
                            8 * u64::from(n),
                        );
                    }
                }
                offset += 8 * u64::from(n);
            }
            let io = *io;
            let flags = d.flags;
            self.split(Box::new(move |list: &mut CommandList<'_>| {
                let bytes = memory.as_slice().expect("readback is mapped");
                let mut at = 0;
                let clas: Vec<Vec<u64>> = blas
                    .iter()
                    .map(|&(_, n)| {
                        let v = bytes[at..].as_chunks().0[..n as usize]
                            .iter()
                            .copied()
                            .map(u64::from_le_bytes)
                            .collect();
                        at += 8 * n as usize;
                        v
                    })
                    .collect();
                list.build_flat(flags, &clas, &addresses);
                list.write_results(&io, &addresses, &sizes);
            }));
        }
    }

    /// Instance structures over the CLAS' BLAS at each `(list, count)`.
    fn build_instanced(&mut self, blas: &[(u64, u32)], addresses: &[u64]) {
        let shared = Arc::clone(&self.queue.shared);
        let total: u64 = blas.iter().map(|&(_, n)| u64::from(n.max(1))).sum();
        let descriptors = self.scratch_memory(
            MemoryKind::DeviceLocal,
            INSTANCE_BYTES * total,
            "cluster BLAS instances",
        );
        let mut out = descriptors.gpu().address().0;
        let mut jobs = Vec::new();
        let mut builds = Vec::new();
        let mut headers = Vec::new();
        for (&(list, n), &at) in blas.iter().zip(addresses) {
            let desc = instances(out, n);
            let (s, scratch) = shared.structure(&desc);
            let id = id_bits(s.gpuResourceID());
            jobs.push(BlasJob {
                clas: list,
                out,
                count: n,
                pad: 0,
            });
            builds.push((s.clone(), desc, scratch));
            headers.push((at, header(Kind::BlasInstanced, HEADER, id, &[n])));
            shared.place(
                at,
                Object {
                    end: at + HEADER,
                    kind: Kind::BlasInstanced,
                    tris: 0,
                    verts: 0,
                    runs: Vec::new(),
                    raw: Some(s),
                },
            );
            out += INSTANCE_BYTES * u64::from(n.max(1));
        }
        let instances_state = Kernels::get(&shared).blas_instances.clone();
        self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.run_jobs(&instances_state, &jobs);
        self.write_headers(&headers);
        self.encode_builds(builds);
        self.keep.push(Box::new(descriptors));
    }

    /// Flat BLAS over the triangles of each list of CLAS addresses.
    fn build_flat(&mut self, flags: RtasFlags, clas: &[Vec<u64>], addresses: &[u64]) {
        let shared = Arc::clone(&self.queue.shared);
        // Each BLAS's CLAS runs by (geometry index, opacity), each gathered unindexed into one
        // geometry.
        type Groups = BTreeMap<(u32, bool), Vec<(u64, Run)>>;
        let groups: Vec<Groups> = {
            let objects = lock(&shared.objects);
            clas.iter()
                .map(|list| {
                    let mut g = Groups::new();
                    for a in list {
                        let o = objects.by_start.get(a).unwrap_or_else(|| {
                            panic!("a cluster BLAS over {a:#x}, which holds no CLAS")
                        });
                        for r in &o.runs {
                            g.entry((r.geometry, r.opaque)).or_default().push((*a, *r));
                        }
                    }
                    g
                })
                .collect()
        };
        let total: u64 = groups
            .iter()
            .flat_map(BTreeMap::values)
            .flatten()
            .map(|(_, r)| u64::from(r.count))
            .sum();
        let vertices =
            self.scratch_memory(MemoryKind::DeviceLocal, 36 * total, "flat BLAS vertices");
        let data = self.scratch_memory(
            MemoryKind::DeviceLocal,
            DATA_BYTES * total,
            "flat BLAS data",
        );
        let (mut v_at, mut d_at) = (vertices.gpu().address().0, data.gpu().address().0);
        let mut jobs = Vec::new();
        let mut builds = Vec::new();
        let mut headers = Vec::new();
        for (g, &at) in groups.iter().zip(addresses) {
            let mut geometries = Vec::new();
            for (&(geometry, opaque), runs) in g {
                let (v0, d0) = (v_at, d_at);
                let mut tris = 0;
                for &(clas, r) in runs {
                    jobs.push(GatherJob {
                        clas,
                        vertices: v_at,
                        data: d_at,
                        first: r.first,
                        count: r.count,
                    });
                    v_at += 36 * u64::from(r.count);
                    d_at += DATA_BYTES * u64::from(r.count);
                    tris += r.count;
                }
                geometries.push(triangles(
                    v0,
                    3 * u64::from(tris),
                    0,
                    tris,
                    d0,
                    opaque,
                    geometry,
                ));
            }
            let (s, kind) = if geometries.is_empty() {
                // No triangles: an instance structure over none.
                (instances(v_at, 0), Kind::BlasInstanced)
            } else {
                (primitive(&geometries, flags), Kind::BlasFlat)
            };
            let (raw, scratch) = shared.structure(&s);
            let id = id_bits(raw.gpuResourceID());
            builds.push((raw.clone(), s, scratch));
            headers.push((at, header(kind, HEADER, id, &[])));
            shared.place(
                at,
                Object {
                    end: at + HEADER,
                    kind,
                    tris: 0,
                    verts: 0,
                    runs: Vec::new(),
                    raw: Some(raw),
                },
            );
        }
        let gather = Kernels::get(&shared).blas_gather.clone();
        self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.run_jobs(&gather, &jobs);
        self.write_headers(&headers);
        self.encode_builds(builds);
        self.keep.push(Box::new(vertices));
        self.keep.push(Box::new(data));
    }

    /// Moves of CLAS, templates and cluster BLAS, through scratch only where a destination
    /// may overlap a source.
    fn move_objects(&mut self, d: &RtasOpDesc, io: &RtasIo, rb: &Readback, count: usize) {
        let shared = Arc::clone(&self.queue.shared);
        let sources: Vec<u64> = Vec::from_fn(count, |i| word64(rb.record(i), 0));
        let sizes: Vec<u64> = {
            let objects = lock(&shared.objects);
            sources
                .iter()
                .map(|s| {
                    let o = objects
                        .by_start
                        .get(s)
                        .unwrap_or_else(|| panic!("moving {s:#x}, which holds no object"));
                    o.end - s
                })
                .collect()
        };
        if d.mode == RtasMode::GetSizes {
            self.write_results(io, &[], &sizes);
            return;
        }
        let addresses = Self::destinations(d, io, rb, &sizes);
        let RtasLimits::Move(limits) = d.limits else {
            unreachable!("max_args checks the limits")
        };
        let mut jobs: Vec<_> = sources
            .iter()
            .zip(&addresses)
            .zip(&sizes)
            .map(|((&src, &dst), &size)| CopyJob {
                src,
                dst,
                words: (size / 4) as u32,
                pad: 0,
            })
            .collect();
        let copy = Kernels::get(&shared).copy_words.clone();
        self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        if !limits.no_overlap {
            let temp =
                self.scratch_memory(MemoryKind::DeviceLocal, sizes.iter().sum(), "cluster moves");
            let mut at = temp.gpu().address().0;
            let mut stage = Vec::with_capacity(count);
            for (job, &size) in jobs.iter_mut().zip(&sizes) {
                stage.push(CopyJob { dst: at, ..*job });
                job.src = at;
                at += size;
            }
            self.run_jobs(&copy, &stage);
            self.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            self.keep.push(Box::new(temp));
        }
        self.run_jobs(&copy, &jobs);
        // The objects keep their structures at their new addresses.
        let moved: Vec<Object> = {
            let mut objects = lock(&shared.objects);
            sources
                .iter()
                .map(|s| objects.by_start.remove(s).expect("looked up above"))
                .collect()
        };
        for ((o, &dst), &size) in moved.into_iter().zip(&addresses).zip(&sizes) {
            let o = Object {
                end: dst + size,
                ..o
            };
            // The structure is in the residency set already.
            let gone = lock(&shared.objects).insert(dst, o);
            if !gone.is_empty() {
                shared.defer(Box::new(move |shared| shared.release_structures(gone)));
            }
        }
        self.write_results(io, &addresses, &sizes);
    }

    /// A PTLAS build: the commands apply to the stored state on the GPU, then the TLAS is
    /// rebuilt from it.
    fn ptlas(&mut self, d: &RtasOpDesc, io: &RtasIo) {
        let RtasLimits::Ptlas(l) = d.limits else {
            panic!("{:?} takes other limits than {:?}", d.op, d.limits);
        };
        let shared = Arc::clone(&self.queue.shared);
        let state = io.dst_implicit.0;
        assert!(
            state.is_multiple_of(PTLAS_ALIGN),
            "PTLAS {state:#x} is not aligned to {PTLAS_ALIGN}"
        );
        let size = ptlas_bytes(l.instances, l.partitions);
        let desc = ptlas_descriptor(state, l.instances, l.partitions);
        // The TLAS stays with its state while the capacity does not change.
        let existing = {
            let objects = lock(&shared.objects);
            objects
                .by_start
                .get(&state)
                .filter(|o| o.kind == Kind::Ptlas && o.end == state + size)
                .and_then(|o| o.raw.clone())
        };
        let raw = match existing {
            Some(raw) => raw,
            None => {
                let (raw, _) = shared.structure(&desc);
                shared.place(
                    state,
                    Object {
                        end: state + size,
                        kind: Kind::Ptlas,
                        tris: 0,
                        verts: 0,
                        runs: Vec::new(),
                        raw: Some(raw.clone()),
                    },
                );
                raw
            }
        };
        let id = id_bits(raw.gpuResourceID());
        let k = Kernels::get(&shared);
        let (clear, apply, descriptors) = (
            k.ptlas_clear.clone(),
            k.ptlas_apply.clone(),
            k.ptlas_descriptors.clone(),
        );
        let args = |op: u32| PtlasKernelArgs {
            state,
            commands: io.args.0,
            count: io.count.address().0,
            instances: l.instances,
            partitions: l.partitions,
            op,
            pad: 0,
        };
        let threads = l.instances.max(l.partitions + 1);
        let groups = [threads.div_ceil(GROUP), 1, 1];
        if cfg!(debug_assertions) {
            let check = PtlasCheck::get(&shared);
            let args = PtlasCheckArgs {
                commands: io.args.0,
                count: io.count.address().0,
                failures: check.failures.address(),
                max_ops: l.max_ops,
                pad: 0,
            };
            let (check, writes) = (k.ptlas_check.clone(), k.ptlas_check_writes.clone());
            let args = bytemuck::bytes_of(&args);
            self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
            // Its pipeline takes groups of GROUP threads; thread 0 checks.
            self.dispatch_state(&check, args, [1, 1, 1], [GROUP, 1, 1]);
            self.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            self.dispatch_state(&writes, args, groups, [GROUP, 1, 1]);
        }
        self.barrier(
            Stages::ALL,
            Stages::COMPUTE | Stages::TRANSFER,
            Hazards::empty(),
        );
        if io.src.0 == 0 {
            self.dispatch_state(&clear, bytemuck::bytes_of(&args(0)), groups, [GROUP, 1, 1]);
        } else if io.src.0 != state {
            // SAFETY: both states are `size` bytes of the caller's memory.
            unsafe {
                self.copy(
                    GpuPtr::from_address(GpuAddress(state)),
                    GpuPtr::from_address(io.src),
                    size,
                );
            }
        }
        self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        // Words 12 to 14: the instance descriptors' address and stride, which ray tracing
        // pipelines read as a classic TLAS's (`accel.rs`).
        let instances = ptlas_instances(state, l.instances, l.partitions);
        let mut extra = [0u32; 11];
        extra[0] = l.instances;
        extra[1] = l.partitions;
        extra[8] = instances as u32;
        extra[9] = (instances >> 32) as u32;
        extra[10] = INSTANCE_BYTES as u32;
        let h = header(Kind::Ptlas, size, id, &extra);
        self.write_headers(&[(state, h)]);
        for op in 0..3 {
            self.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            self.dispatch_state(&apply, bytemuck::bytes_of(&args(op)), groups, [GROUP, 1, 1]);
        }
        self.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        self.dispatch_state(
            &descriptors,
            bytemuck::bytes_of(&args(0)),
            groups,
            [GROUP, 1, 1],
        );
        self.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        self.keep.push(Box::new(raw.clone()));
        let scratch = io.scratch.0;
        self.build(1, move |e| {
            // SAFETY: the TLAS, its descriptors and the caller's scratch are live until the
            // submit completes.
            unsafe {
                e.buildAccelerationStructure_descriptor_scratchBuffer(
                    &raw,
                    &desc,
                    range(scratch, u64::MAX),
                );
            }
        });
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GeometryArgs {
    records: u64,
    count: u64,
    used: u64,
    starts: u64,
    words: u64,
    stride: u32,
    capacity: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PackJob {
    dst: u64,
    record: u64,
    order: u64,
    kind: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlasJob {
    clas: u64,
    out: u64,
    count: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GatherJob {
    clas: u64,
    vertices: u64,
    data: u64,
    first: u32,
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CopyJob {
    src: u64,
    dst: u64,
    words: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PtlasCheckArgs {
    commands: u64,
    count: u64,
    failures: u64,
    max_ops: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PtlasKernelArgs {
    state: u64,
    commands: u64,
    count: u64,
    instances: u32,
    partitions: u32,
    op: u32,
    pad: u32,
}
