//! What stands in for cluster and partitioned acceleration structures on devices without them:
//! every Metal device, and Vulkan devices without NVIDIA's extensions.
//!
//! Every object lives in the caller's memory, as `object.slang` lays it out, so kernels find what
//! they need of it from its address. CLAS and templates are only their packed triangles, and
//! building, instantiating and moving them runs on the GPU alone. A cluster BLAS is a classic BLAS
//! over all the triangles of its CLAS, and a PTLAS a classic TLAS over the last write of each of its
//! instances, which `tlas` updates in place where the backend can and which is otherwise rebuilt
//! whole; both are made of the backend's own memory, and their object is a header that names them.
//! [`Clusters`] keeps them by the address of that header, and drops one when another takes its place
//! or the memory under it is freed.
//!
//! A backend builds a BLAS only from counts the CPU gives it, so the build of a cluster BLAS lists
//! the runs of triangles it covers on the GPU, reads them back in a CPU step
//! ([`CommandList::split`]), and records there what builds it.
//!
//! What a trace reads of a cluster it hits comes from the data of the triangle on Metal, which names
//! the CLAS's vertices, so a trace reads the CLAS too. Otherwise it comes from tables
//! (`orr_shaders.abi`'s `Tlas.cluster_triangle`): the TLAS's header names one word per instance,
//! which names the words of its cluster BLAS, kept beside the BLAS.

mod tlas;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use bytemuck::Pod;
use orr_shaders::abi::{METAL_MICROMAP_WORDS, METAL_TRIANGLE_WORDS};

use crate::backend::{Allocation, ClassicAs, CommandList, ComputePipeline, ShaderStage, Shared};
use crate::command::MAX_GROUPS;
use crate::shaders::clusters::batch::{GROUP_ROW, ITEMS, PLACE_GIVEN, PLACE_NONE, PLACE_PACKED};
use crate::shaders::clusters::object::{ALIGN, HEADER_BYTES, MAX_TRIANGLES, MAX_VERTICES};
use crate::shaders::clusters::runs::Run;
use crate::shaders::clusters::{
    args, convert, copies, entries, gather, instance, moves, pack, ptlas as ptlas_kernels, runs,
};
use crate::shaders::orr_shaders::metal_triangle::METAL_MAX_GEOMETRY_INDEX;
use crate::shaders::rtas::{PTLAS_TRANSLATE, PTLAS_UPDATE, PTLAS_WRITE, PTLAS_WRITE_STRIDE};
use crate::shaders::types::Batch;
use crate::{
    ClassicKind, ClusterCaps, ClusterVertexFormat, Error, GpuAddress, GpuPtr, Hazards, MemoryKind,
    MoveKind, PtlasLimits, QueueKind, RtasFlags, RtasIo, RtasLimits, RtasMode, RtasOp, RtasOpDesc,
    RtasSizes, ShaderModule, SpecData, Stages,
};

pub(crate) use crate::shaders::clusters::object::CLASSIC_TAG;

/// Whether traces read clusters from tables beside the structures, rather than from the data of
/// their triangles, as on Metal.
const TABLES: bool = cfg!(not(target_vendor = "apple"));

/// The least words of a triangle's data (`gather.slang`), and the bytes of an instance
/// (`instance.slang`) and of its entry in the instance table, which Metal has none of.
#[cfg(target_vendor = "apple")]
const LAYOUT: Layout = Layout {
    triangle_words: METAL_TRIANGLE_WORDS,
    instance: instance::METAL_INSTANCE_BYTES as u64,
    entry: 0,
};
#[cfg(not(target_vendor = "apple"))]
const LAYOUT: Layout = Layout {
    triangle_words: gather::TABLE_WORDS,
    instance: instance::VULKAN_INSTANCE_BYTES as u64,
    entry: 8,
};

struct Layout {
    triangle_words: u32,
    instance: u64,
    entry: u64,
}

const _: () = {
    assert!(size_of::<Batch>() <= BATCH_BYTES as usize);
    use crate::shaders::orr_shaders::metal_triangle;
    use orr_shaders::abi::{METAL_INSTANCE_BITS, METAL_TRIANGLE_BITS};
    assert!(metal_triangle::METAL_TRIANGLE_WORDS == METAL_TRIANGLE_WORDS);
    assert!(metal_triangle::METAL_MICROMAP_FOLLOWS == METAL_TRIANGLE_BITS[0].1);
    assert!(metal_triangle::METAL_CORNERS_FOLLOW == METAL_TRIANGLE_BITS[1].1);
    // `metal_cluster_triangle` has room for these.
    assert!(ALIGN.is_multiple_of(64) && HEADER_BYTES.is_multiple_of(64));
    assert!(MAX_VERTICES <= 1 << 8 && MAX_TRIANGLES <= 1 << 8);
    assert!(instance::METAL_CLUSTER == METAL_INSTANCE_BITS[0].1);
    assert!(instance::METAL_NON_OPAQUE == METAL_INSTANCE_BITS[1].1);
    assert!(instance::METAL_OPAQUE == METAL_INSTANCE_BITS[2].1);
};

/// Work a list leaves to the CPU between two of its command buffers: it runs once the GPU has
/// completed everything before it, and records into a list of its own, which runs before the
/// rest.
pub(crate) type HostStep = Box<dyn FnOnce(&mut CommandList<'_>) + Send>;

/// The instances every backend's classic TLAS holds, which partitions and global instances share.
const MAX_INSTANCES: u32 = (1 << 24) - 1;
/// Alignment of builds' scratch memory.
const WIDE_ALIGN: u32 = 256;
/// Bytes of a [`Batch`] at the start of an operation's scratch memory, with what follows aligned.
const BATCH_BYTES: u64 = 64;
/// Runs a cluster BLAS build's readback holds at least, where the build can have that many.
const LEAST_RUNS: u32 = 1 << 16;
/// CLAS of a cluster BLAS build that share a group, where its records hold more on average.
const CLAS_PER_GROUP: u32 = 256;
/// Builds between two waits for the GPU. Metal flushes an encoder's builds as one batch, which at
/// hundreds of thousands takes minutes on the CPU and again on the GPU, past any timeout that
/// detects a hang.
pub(crate) const BUILDS_PER_STEP: usize = 4096;

/// Triangles of cluster BLAS that a CPU step lays out before it leaves the rest to a later one, which
/// reuses the memory they take.
const TRIANGLES_PER_STEP: u64 = 1 << 22;

/// Bytes of a [`Block`] of several structures at most.
const BLOCK_BYTES: u64 = 16 << 20;

/// The frames that [`Working`] memory stays for after its last use.
const WORKING_KEPT: u32 = 4;

/// Bytes of a triangle's corners.
const CORNER_BYTES: u64 = 36;
/// Bytes of a partition's translation (`ptlas.slang`).
const TRANSLATION_BYTES: u64 = 16;

/// The triangles of a cluster BLAS with one geometry index, and on Metal one opacity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    /// The geometry index that hits report and that hit records go by. Off Metal it is the
    /// geometry's place in the BLAS.
    pub(crate) index: u32,
    pub(crate) opaque: bool,
    /// The BLAS's triangles before it.
    pub(crate) first: u32,
    pub(crate) triangles: u32,
    /// The words of each triangle's data.
    pub(crate) data_words: u32,
}

impl Geometry {
    /// The bytes of its triangles' data.
    pub(crate) fn data_bytes(&self) -> u64 {
        4 * u64::from(self.data_words) * u64::from(self.triangles)
    }
}

/// What a cluster BLAS is built from, for each of its triangles in the order of its geometries.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Triangles {
    /// Three positions of three f32.
    pub(crate) corners: u64,
    /// `gather.slang`'s words.
    pub(crate) data: u64,
}

/// A classic structure standing in for a cluster BLAS or a PTLAS, with its memory, which off
/// Metal ends in a cluster BLAS's words.
struct Structure {
    accel: ClassicAs,
    /// The most bytes a build of `accel` can take. The words start at the next multiple of 16.
    size: u64,
    memory: Arc<Allocation<u8>>,
    /// What `memory` is named.
    name: &'static str,
    kept: Kept,
}

/// What becomes of a [`Structure`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kept {
    /// A move compacts it. It is alone in its memory.
    Compacts,
    /// The next build at its address can take it. It is alone in its memory.
    Reused,
    /// It stays, in memory it can share.
    Stays,
}

/// Memory for compacted structures that go together.
struct Block {
    /// The start of the caller's allocation that their headers are in.
    caller: u64,
    name: &'static str,
    bytes: u64,
    /// Whether it takes less than the memory they have, each at the start of an allocation.
    shrinks: bool,
    placed: Vec<Placed>,
}

/// A structure of `size` bytes at `at` in a [`Block`], with `table` bytes of words after it.
struct Placed {
    /// Its index among the moves.
    moved: usize,
    at: u64,
    size: u64,
    table: u64,
}

/// Memory that builds of [`RtasFlags::TRANSIENT`] cluster BLAS on a queue work in one after another,
/// each in a CPU step, which starts once the GPU is done with the ones before it. New memory each
/// frame would cost more than the builds save: the GPU takes long over its first use.
struct Working {
    queue: QueueKind,
    /// Shared with the builds being recorded or left for a later step.
    memory: Arc<Allocation<u8>>,
    /// The frames since its last use.
    idle: u32,
}

/// The structure behind the header at an address.
struct Object {
    /// The end of the caller's memory it covers.
    end: u64,
    /// A PTLAS's instances and partitions.
    ptlas: Option<[u32; 2]>,
    /// The address of a cluster BLAS's words.
    words: u64,
    /// What updates a PTLAS in place, which holds its structures.
    updated: Option<Arc<Mutex<tlas::Updated>>>,
    /// `None`: a cluster BLAS without triangles, or a PTLAS updated in place.
    structure: Option<Arc<Structure>>,
}

/// The structure of `o`, where a move compacts it.
fn compacting(o: &Object) -> Option<&Structure> {
    (o.structure.as_deref()).filter(|s| s.kept == Kept::Compacts)
}

/// A build of `dst` as what stands in for a cluster BLAS.
pub(crate) struct BlasBuild<'a> {
    pub(crate) dst: &'a ClassicAs,
    pub(crate) flags: RtasFlags,
    pub(crate) geometries: &'a [Geometry],
    pub(crate) triangles: Triangles,
    pub(crate) scratch: GpuAddress,
}

/// How a PTLAS's stand-in is brought up to date.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TlasBuild {
    /// A quick build, for a structure built again every time.
    Fast,
    /// A build that rays go through faster and that updates can follow, of as many instances as a
    /// kernel wrote here, if the backend can.
    Updatable(GpuPtr<u32>),
    /// An update of an [`TlasBuild::Updatable`] one, with the count of its build.
    Update(GpuPtr<u32>),
}

/// A build of a cluster BLAS's structure.
struct Build {
    /// Where the cluster BLAS is.
    at: u64,
    structure: Arc<Structure>,
    flags: RtasFlags,
    geometries: Vec<Geometry>,
    triangles: Triangles,
    /// The memory `triangles` point into, off Metal all but their words.
    _memory: Arc<Allocation<u8>>,
    scratch: u64,
}

/// Builds of cluster BLAS whose runs of triangles go to the CPU.
struct Listed {
    d: RtasOpDesc,
    io: RtasIo,
    /// The most CLAS they have.
    clas: u32,
    readback: RunList,
    /// The runs `readback` holds.
    capacity: u32,
    name: &'static str,
}

/// What a device keeps for these operations. Its objects hold the device's state, so that state
/// doesn't hold it, but only refers to it weakly.
#[derive(Default)]
pub(crate) struct Clusters {
    pipelines: [OnceLock<ComputePipeline>; Kernel::Finish as usize + 1],
    objects: Mutex<BTreeMap<u64, Object>>,
    /// The most runs a build of cluster BLAS has had, and the most per CLAS it had room for.
    most_runs: AtomicU32,
    most_runs_per_clas: AtomicU32,
    rejected: OnceLock<Rejected>,
    /// The header of a cluster BLAS without triangles, made before any build is left to the CPU:
    /// what a build that finds no memory there puts in its place.
    empty: OnceLock<Allocation<[u64; 8]>>,
    working: Mutex<Vec<Working>>,
}

/// The count of PTLAS builds the debug check has rejected, which the GPU adds to.
struct Rejected {
    count: Allocation<u32>,
    reported: AtomicU32,
}

#[derive(Clone, Copy)]
enum Kernel {
    Args,
    Pack,
    Move,
    Stage,
    Land,
    Runs,
    Gather,
    Copies,
    Convert,
    Check,
    CheckWrites,
    Clear,
    Grids,
    Apply,
    Place,
    Begin,
    Settle,
    PlaceEntries,
    Decide,
    EmptyCells,
    Enter,
    Spare,
    Finish,
}

impl Kernel {
    fn entry(self) -> (&'static ShaderModule, &'static str) {
        match self {
            Self::Args => (&args::MODULE, "main"),
            Self::Pack => (&pack::MODULE, "main"),
            Self::Move => (&moves::MODULE, "move"),
            Self::Stage => (&moves::MODULE, "stage"),
            Self::Land => (&moves::MODULE, "land"),
            Self::Runs => (&runs::MODULE, "main"),
            Self::Gather => (&gather::MODULE, "main"),
            Self::Copies => (&copies::MODULE, "main"),
            Self::Convert => (&convert::MODULE, "main"),
            Self::Check => (&ptlas_kernels::MODULE, "check"),
            Self::CheckWrites => (&ptlas_kernels::MODULE, "check_writes"),
            Self::Clear => (&ptlas_kernels::MODULE, "clear"),
            Self::Grids => (&ptlas_kernels::MODULE, "grids"),
            Self::Apply => (&ptlas_kernels::MODULE, "apply"),
            Self::Place => (&ptlas_kernels::MODULE, "place"),
            Self::Begin => (&entries::MODULE, "begin"),
            Self::Settle => (&entries::MODULE, "settle"),
            Self::PlaceEntries => (&entries::MODULE, "place"),
            Self::Decide => (&entries::MODULE, "decide"),
            Self::EmptyCells => (&entries::MODULE, "empty_cells"),
            Self::Enter => (&entries::MODULE, "enter"),
            Self::Spare => (&entries::MODULE, "spare"),
            Self::Finish => (&entries::MODULE, "finish"),
        }
    }
}

impl Clusters {
    /// The pipeline of `kernel`, created on first use.
    fn pipeline(&self, shared: &Arc<Shared>, kernel: Kernel) -> &ComputePipeline {
        self.pipelines[kernel as usize].get_or_init(|| {
            let (module, entry) = kernel.entry();
            let name = format!("orr {} {entry}", module.name);
            let create = || -> Result<_, Error> {
                let code = module.code(shared.caps.kernels)?;
                let stage = ShaderStage::with_code(module, code, entry, SpecData::default())?;
                shared.kernel_pipeline(&stage, &name)
            };
            create().unwrap_or_else(|e| panic!("{name}: {e}"))
        })
    }

    fn objects(&self) -> MutexGuard<'_, BTreeMap<u64, Object>> {
        self.objects.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Puts `object` at `start`. What it covers goes once the GPU is done with it.
    fn insert(&self, start: u64, object: Object) {
        let gone = {
            let mut objects = self.objects();
            let gone = evict(&mut objects, start, object.end);
            objects.insert(start, object);
            gone
        };
        drop(gone);
    }

    fn working(&self) -> MutexGuard<'_, Vec<Working>> {
        self.working.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Drops the working memory that no build has used for long; once a frame.
    pub(crate) fn age(&self) {
        self.working().retain_mut(|w| {
            w.idle += 1;
            w.idle <= WORKING_KEPT
        });
    }

    /// Drops the structures of the objects in `[start, end)`, memory being freed.
    pub(crate) fn forget(&self, start: u64, end: u64) {
        let gone = evict(&mut self.objects(), start, end);
        drop(gone);
    }

    /// The PTLAS builds the debug check has rejected among completed work; logs the ones not
    /// reported before.
    pub(crate) fn rejected(&self) -> u32 {
        let Some(r) = self.rejected.get() else {
            return 0;
        };
        // SAFETY: the mapping holds one word, which the GPU only adds to.
        let n = unsafe { r.count.mapped_ptr().unwrap().read_volatile() };
        let before = r.reported.swap(n, Ordering::Relaxed);
        if n > before {
            log::error!(
                "{} PTLAS build(s) rejected: more commands than PtlasLimits::max_ops, an unknown op, two commands of one op type or a write's custom index above 24 bits",
                n - before
            );
        }
        n
    }

    fn failures(&self, shared: &Arc<Shared>) -> Result<GpuPtr<u32>, Error> {
        let r = made(&self.rejected, || {
            let mut count = allocate::<u32>(shared, MemoryKind::Readback, 1, "orr PTLAS check")?;
            count.as_mut_slice().unwrap()[0] = 0;
            Ok(Rejected {
                count,
                reported: AtomicU32::new(0),
            })
        })?;
        Ok(r.count.gpu())
    }

    fn empty(&self, shared: &Arc<Shared>) -> Result<GpuPtr<[u64; 8]>, Error> {
        let empty = made(&self.empty, || {
            let mut m = allocate(shared, MemoryKind::Upload, 1, "empty cluster BLAS")?;
            m.as_mut_slice().unwrap()[0] = header(0, 0);
            Ok(m)
        })?;
        Ok(empty.gpu())
    }
}

/// What `cell` holds, made by `make` on first use.
fn made<T>(cell: &OnceLock<T>, make: impl FnOnce() -> Result<T, Error>) -> Result<&T, Error> {
    match cell.get() {
        Some(t) => Ok(t),
        None => {
            let t = make()?;
            Ok(cell.get_or_init(|| t))
        }
    }
}

/// Removes the objects overlapping `[start, end)`.
fn evict(objects: &mut BTreeMap<u64, Object>, start: u64, end: u64) -> Vec<Object> {
    let overlapping: Vec<u64> = objects
        .range(..end)
        .rev()
        .take_while(|(_, o)| o.end > start)
        .map(|(&s, _)| s)
        .collect();
    overlapping
        .into_iter()
        .filter_map(|s| objects.remove(&s))
        .collect()
}

/// What the stand-ins take, for a device whose micromaps cluster triangles can carry where `omm`.
pub(crate) fn caps(omm: bool, max_partitions: Option<u32>) -> ClusterCaps {
    ClusterCaps {
        formats: &[ClusterVertexFormat::F32x3],
        max_tris: MAX_TRIANGLES,
        max_verts: MAX_VERTICES,
        align_clas: ALIGN,
        align_template: ALIGN,
        align_blas: ALIGN,
        align_scratch: WIDE_ALIGN,
        align_bounds: 32,
        // Off Metal a structure has a geometry for each index up to the highest one used.
        max_geometry_index: if TABLES {
            0xffff
        } else {
            METAL_MAX_GEOMETRY_INDEX
        },
        omm_in_clusters: omm,
        max_partitions: max_partitions.map_or(MAX_INSTANCES, |max| max.min(MAX_INSTANCES)),
        max_instances: MAX_INSTANCES,
    }
}

fn object_bytes(tris: u64, verts: u64, micromaps: bool) -> u64 {
    12 * verts + if micromaps { 16 } else { 8 } * tris
}

/// Where the parts of a PTLAS's memory start; the instances and their table have none where they
/// are updated in place.
struct Ptlas {
    limits: PtlasLimits,
    grids: u64,
    translations: u64,
    writes: u64,
    instances: u64,
    table: u64,
    bytes: u64,
}

impl Ptlas {
    fn new(shared: &Shared, limits: PtlasLimits) -> Self {
        let n = u64::from(limits.instances);
        let built = if shared.updates_tlas(limits.instances) {
            0
        } else {
            n
        };
        let grids = u64::from(HEADER_BYTES);
        let translations = u64::from(WIDE_ALIGN);
        const { assert!(HEADER_BYTES + 12 * ptlas_kernels::OPS <= WIDE_ALIGN) };
        let writes = translations + TRANSLATION_BYTES * (u64::from(limits.partitions) + 1);
        let instances = (writes + u64::from(PTLAS_WRITE_STRIDE) * n).next_multiple_of(16);
        let table = instances + LAYOUT.instance * built;
        Self {
            limits,
            grids,
            translations,
            writes,
            instances,
            table,
            bytes: table + LAYOUT.entry * built,
        }
    }
}

/// The sizes [`crate::Device::rtas_sizes`] gives.
pub(crate) fn sizes(shared: &Shared, d: &RtasOpDesc) -> RtasSizes {
    let n = u64::from(d.max_args());
    let align = u64::from(ALIGN);
    let header = u64::from(HEADER_BYTES);
    let micromaps = d.flags.contains(RtasFlags::ALLOW_OMM);
    let clas = d.op != RtasOp::BuildTemplates;
    let mut scratch = BATCH_BYTES;
    let result_max = match d.limits {
        RtasLimits::Cluster(l) => {
            let bytes = |tris, verts| {
                object_bytes(
                    u64::from(tris),
                    if clas { u64::from(verts) } else { 0 },
                    micromaps,
                )
            };
            if d.mode == RtasMode::Explicit {
                (header + bytes(l.max_tris_per_cluster, l.max_verts_per_cluster))
                    .next_multiple_of(16)
            } else {
                n * (header + align) + bytes(l.max_total_tris, l.max_total_verts)
            }
        }
        RtasLimits::Blas(_) => n * header,
        RtasLimits::Move(l) => {
            if !l.no_overlap {
                scratch = Staging::new(l.max_args, l.max_bytes).bytes;
            }
            l.max_bytes + n * align
        }
        RtasLimits::Ptlas(l) => {
            if !shared.updates_tlas(l.instances) {
                scratch = shared.tlas_sizes(l.instances, TlasBuild::Fast).scratch;
            }
            Ptlas::new(shared, l).bytes
        }
    };
    RtasSizes {
        result_max,
        scratch: scratch.next_multiple_of(u64::from(WIDE_ALIGN)),
    }
}

/// The bytes [`crate::Device::clas_estimate`] gives, which the CLAS never exceed.
pub(crate) fn clas_estimate(
    caps: &ClusterCaps,
    clusters: u32,
    tris: u32,
    verts: u32,
    align: u64,
) -> u64 {
    let micromaps = caps.omm_in_clusters;
    (u64::from(clusters) * (u64::from(HEADER_BYTES) + align.max(16) - 1)
        + object_bytes(tris.into(), verts.into(), micromaps))
    .next_multiple_of(align)
}

/// Where the parts of the scratch memory of a move through it start.
struct Staging {
    landings: u64,
    offsets: u64,
    objects: u64,
    bytes: u64,
}

impl Staging {
    fn new(max_args: u32, max_bytes: u64) -> Self {
        let n = u64::from(max_args);
        let offsets = BATCH_BYTES + 8 * n;
        let objects = (offsets + 4 * n).next_multiple_of(u64::from(ALIGN));
        Self {
            landings: BATCH_BYTES,
            offsets,
            objects,
            bytes: objects + max_bytes + u64::from(ALIGN) * n,
        }
    }
}

fn pointer<T>(address: u64) -> GpuPtr<T> {
    // SAFETY: every address here is of the caller's memory or this module's own, laid out as the
    // kernels that take it read it.
    unsafe { GpuPtr::from_address(GpuAddress(address)) }
}

fn allocate<T>(
    shared: &Arc<Shared>,
    kind: MemoryKind,
    count: u64,
    name: &str,
) -> Result<Allocation<T>, Error> {
    shared.allocate(kind, count.max(1), name)
}

/// The header of a cluster BLAS (`object.slang`) of structure `id`, 0 without triangles, whose
/// words are at `words`.
fn header(id: u64, words: u64) -> [u64; 8] {
    let mut header = [0; 8];
    header[0] = u64::from(HEADER_BYTES) << 32;
    header[1] = id;
    header[6] = words;
    header
}

/// Whether `size` bytes of kept memory do for a build that takes `bytes`, without wasting more
/// than it takes.
fn fits(size: u64, bytes: u64) -> bool {
    (bytes..=2 * bytes).contains(&size)
}

/// Workgroups for one per item (`batch.slang`'s `record_of`).
fn rows(items: usize) -> [u32; 3] {
    let n = u32::try_from(items).expect("fewer than 2^32 items");
    [n.min(GROUP_ROW), n.div_ceil(GROUP_ROW), 1]
}

/// What a classic TLAS keeps beside its structure: the header its traces take, and its instances
/// as its last build made them.
pub(crate) struct TlasMemory {
    header: Allocation<u8>,
    instances: Mutex<Option<TlasInstances>>,
}

#[derive(Clone)]
struct TlasInstances {
    memory: Arc<Allocation<u8>>,
    /// Where the instance table is in it.
    table_at: u64,
}

impl TlasMemory {
    pub(crate) fn new(shared: &Arc<Shared>) -> Result<Self, Error> {
        let bytes = u64::from(HEADER_BYTES);
        Ok(Self {
            header: shared.allocate(MemoryKind::DeviceLocal, bytes, "TLAS header")?,
            instances: Mutex::default(),
        })
    }

    /// The address of the header.
    pub(crate) fn address(&self) -> GpuAddress {
        self.header.gpu().address()
    }

    /// Makes what the backend builds the TLAS of structure `id` from out of `count`
    /// [`ClassicInstance`](crate::ClassicInstance) records; returns its address.
    pub(crate) fn convert(
        &self,
        list: &mut CommandList<'_>,
        id: u64,
        records: GpuAddress,
        count: u32,
    ) -> Result<GpuAddress, Error> {
        let table_at = LAYOUT.instance * u64::from(count);
        let bytes = table_at + LAYOUT.entry * u64::from(count);
        let made = {
            let mut kept = self.instances();
            // Traces of an earlier build keep the memory a larger one replaces, as does a TLAS
            // compacted from it.
            let memory = match &*kept {
                Some(TlasInstances { memory: m, .. })
                    if m.size() >= bytes && Arc::strong_count(m) == 1 =>
                {
                    Arc::clone(m)
                }
                _ => {
                    let kind = MemoryKind::DeviceLocal;
                    Arc::new(allocate(&list.clusters().0, kind, bytes, "TLAS instances")?)
                }
            };
            kept.insert(TlasInstances { memory, table_at }).clone()
        };
        self.write(list, id, &made, records, count);
        list.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        Ok(made.memory.gpu().address())
    }

    /// Makes this the memory of the TLAS of structure `id`, a copy of the one whose memory is
    /// `from`.
    pub(crate) fn follow(&self, list: &mut CommandList<'_>, id: u64, from: &Self) {
        let made = from.instances().clone().expect("the TLAS is built");
        self.write(list, id, &made, GpuAddress(0), 0);
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        *self.instances() = Some(made);
    }

    /// Writes the header of the TLAS of structure `id` over the instances `to`, and those from
    /// `count` records.
    fn write(
        &self,
        list: &mut CommandList<'_>,
        id: u64,
        to: &TlasInstances,
        records: GpuAddress,
        count: u32,
    ) {
        let instances = to.memory.gpu().address().0;
        let root = convert::Root {
            records: records.0,
            instances,
            table: pointer(instances + to.table_at),
            header: pointer(self.address().0),
            structure: id,
            count,
            pad: 0,
        };
        let mut r = Recorder::new(list);
        r.compute_after(Stages::ALL);
        r.dispatch(Kernel::Convert, &root, threads(count.max(1)));
    }

    fn instances(&self) -> MutexGuard<'_, Option<TlasInstances>> {
        self.instances
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// A list being recorded with what its device keeps.
struct Recorder<'a, 'q> {
    list: &'a mut CommandList<'q>,
    shared: Arc<Shared>,
    clusters: Arc<Clusters>,
}

/// Records `ops`, which don't read each other's results, then makes theirs visible to traces, builds
/// and kernels.
pub(crate) fn execute(list: &mut CommandList<'_>, ops: &[(RtasOpDesc, RtasIo)]) {
    if let Err(e) = Recorder::new(list).execute(ops) {
        list.fail(e);
    }
    list.barrier(Stages::ALL, Stages::ALL, Hazards::ACCEL_STRUCT);
}

/// Rejects a PTLAS build whose commands `limits` or the device can't take: it builds nothing then,
/// and counts in [`Clusters::rejected`].
pub(crate) fn check(list: &mut CommandList<'_>, limits: PtlasLimits, io: &RtasIo) {
    let mut r = Recorder::new(list);
    r.compute_after(Stages::ALL);
    match r.ptlas_root(&Ptlas::new(&r.shared, limits), io) {
        Ok(root) => r.dispatch(Kernel::Check, &root, [1, 1, 1]),
        Err(e) => list.fail(e),
    }
    list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
}

/// Workgroups for one thread per item (`batch.slang`'s `item_of`).
fn threads(items: u32) -> [u32; 3] {
    rows(items.div_ceil(ITEMS) as usize)
}

impl<'a, 'q> Recorder<'a, 'q> {
    fn new(list: &'a mut CommandList<'q>) -> Self {
        let (shared, clusters) = list.clusters();
        Self {
            list,
            shared,
            clusters,
        }
    }

    fn execute(&mut self, ops: &[(RtasOpDesc, RtasIo)]) -> Result<(), Error> {
        self.compute_after(Stages::ALL);
        let mut listed = Vec::new();
        for (d, io) in ops {
            match d.op {
                RtasOp::BuildClas | RtasOp::BuildTemplates | RtasOp::InstantiateTemplates => {
                    self.pack(d, io);
                }
                RtasOp::BuildClusterBlas => {
                    self.clusters.empty(&self.shared)?;
                    let name = self.list.open_label().unwrap_or("cluster BLAS");
                    listed.extend(self.list_runs(d, io, 0, name)?);
                }
                RtasOp::Move => self.moves(d, io)?,
                RtasOp::Ptlas => self.ptlas(d, io)?,
            }
        }
        self.blas(listed);
        Ok(())
    }

    fn dispatch<R: Pod>(&mut self, kernel: Kernel, root: &R, groups: [u32; 3]) {
        let pipeline = self.clusters.pipeline(&self.shared, kernel);
        self.list.dispatch_inline(pipeline, root, groups);
    }

    /// Runs `kernel` with the workgroups at `args`.
    fn dispatch_at<R: Pod>(&mut self, kernel: Kernel, root: &R, args: GpuPtr<u32>) {
        let pipeline = self.clusters.pipeline(&self.shared, kernel);
        self.list
            .dispatch_indirect_inline(pipeline, root, args.cast());
    }

    /// Makes kernels recorded later see what `stages` wrote.
    fn compute_after(&mut self, stages: Stages) {
        self.list
            .barrier(stages, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
    }

    /// `values` in memory that lasts until the list's submit completes.
    fn upload<T: Pod>(&mut self, values: &[T], name: &str) -> Result<GpuPtr<T>, Error> {
        let mut m = allocate::<T>(&self.shared, MemoryKind::Upload, values.len() as u64, name)?;
        m.as_mut_slice().unwrap()[..values.len()].copy_from_slice(values);
        // Dropped while the list is open, it lasts as long as the list needs it.
        Ok(m.gpu())
    }

    /// Starts a batch of the records of `d`, each with `groups` groups, whose results go where `io`
    /// says, in the scratch memory; returns it.
    fn batch(&mut self, d: &RtasOpDesc, io: &RtasIo, groups: u32) -> GpuPtr<Batch> {
        let batch = pointer(io.scratch.0);
        let root = args::Root {
            count: io.count,
            batch,
            addresses: io.dst_addresses,
            sizes: io.dst_sizes,
            packed: io.dst_implicit.0,
            mode: match d.mode {
                RtasMode::Implicit => PLACE_PACKED,
                RtasMode::Explicit => PLACE_GIVEN,
                RtasMode::GetSizes => PLACE_NONE,
            },
            max: d.max_args(),
            groups,
            pad: 0,
            pad1: 0,
        };
        self.dispatch(Kernel::Args, &root, [1, 1, 1]);
        self.compute_after(Stages::COMPUTE);
        batch
    }

    /// Runs `kernel` with the groups of each record of `batch`.
    fn each<R: Pod>(&mut self, kernel: Kernel, root: &R, batch: GpuPtr<Batch>) {
        let pipeline = self.clusters.pipeline(&self.shared, kernel);
        self.list
            .dispatch_indirect_inline(pipeline, root, batch.cast());
    }

    fn pack(&mut self, d: &RtasOpDesc, io: &RtasIo) {
        let batch = self.batch(d, io, 1);
        let root = pack::Root {
            records: pointer(io.args.0),
            batch,
            stride_words: d.op.args_stride() / 4,
            vertices: (d.op != RtasOp::BuildTemplates).into(),
            instantiate: (d.op == RtasOp::InstantiateTemplates).into(),
            pad: 0,
        };
        self.each(Kernel::Pack, &root, batch);
    }

    fn moves(&mut self, d: &RtasOpDesc, io: &RtasIo) -> Result<(), Error> {
        let RtasLimits::Move(limits) = d.limits else {
            unreachable!("max_args checks the limits")
        };
        if limits.kind == MoveKind::ClusterBlas && d.mode != RtasMode::GetSizes {
            return self.move_blas(d, io);
        }
        let batch = self.batch(d, io, 1);
        let s = Staging::new(limits.max_args, limits.max_bytes);
        let root = moves::Root {
            sources: pointer(io.args.0),
            batch,
            staging: io.scratch.0 + s.objects,
            landings: pointer(io.scratch.0 + s.landings),
            offsets: pointer(io.scratch.0 + s.offsets),
            pad: 0,
        };
        if limits.no_overlap || d.mode == RtasMode::GetSizes {
            self.each(Kernel::Move, &root, batch);
        } else {
            self.each(Kernel::Stage, &root, batch);
            self.compute_after(Stages::COMPUTE);
            self.each(Kernel::Land, &root, batch);
        }
        Ok(())
    }

    /// Copies ranges of memory once all earlier kernels are done.
    fn copies(&mut self, ranges: &[copies::Copy]) -> Result<(), Error> {
        if !ranges.is_empty() {
            let root = copies::Root {
                copies: self.upload(ranges, "cluster copies")?,
                count: ranges.len() as u32,
                pad: 0,
            };
            self.dispatch(Kernel::Copies, &root, rows(ranges.len()));
        }
        Ok(())
    }

    /// Makes the cluster BLAS at each of `at` one without triangles, in a CPU step that found no
    /// memory for it, which `e` says.
    fn lose(&mut self, at: impl IntoIterator<Item = u64>, e: Error) {
        let empty = (self.clusters.empty.get()).expect("made before the build was left to the CPU");
        let (from, bytes) = (empty.gpu().cast(), u64::from(HEADER_BYTES));
        self.list
            .barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        for at in at {
            self.place_blas(at, 0, None);
            self.list.copy(pointer(at), from, bytes);
        }
        self.list
            .barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        self.list.fail(e);
    }

    /// Builds the cluster BLAS of `listed` in one CPU step, once their runs are listed.
    fn blas(&mut self, listed: Vec<Listed>) {
        if listed.is_empty() {
            return;
        }
        self.list.barrier(
            Stages::COMPUTE | Stages::TRANSFER,
            Stages::HOST,
            Hazards::empty(),
        );
        self.list.split(Box::new(move |list| {
            Recorder::new(list).build_listed(listed);
        }));
    }

    /// Builds the cluster BLAS of `listed` in a CPU step, the last of them in a later one where they
    /// have many triangles.
    fn build_listed(&mut self, listed: Vec<Listed>) {
        let mut listed = listed.into_iter();
        let mut builds = Vec::new();
        let mut again = Vec::new();
        let mut laid_out = 0;
        while laid_out < TRIANGLES_PER_STEP
            && let Some(l) = listed.next()
        {
            let [records, used] = l.readback.counts();
            let each = used.div_ceil(l.clas.max(1));
            self.clusters.most_runs.fetch_max(used, Ordering::Relaxed);
            self.clusters
                .most_runs_per_clas
                .fetch_max(each, Ordering::Relaxed);
            if used > l.capacity {
                again.push((l, records, used));
                continue;
            }
            let destinations = l.readback.destinations(records);
            let whole = builds.len();
            match self.lay_out(&l, destinations, &l.readback.runs(used), &mut builds) {
                Ok(triangles) => laid_out += triangles,
                Err(e) => {
                    builds.truncate(whole);
                    self.lose(destinations.iter().copied(), e);
                }
            }
        }
        self.list
            .barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        self.build_all(builds);
        let mut rest: Vec<_> = listed.collect();
        if !again.is_empty() {
            // In memory that holds them all.
            self.compute_after(Stages::ALL);
            for (l, records, runs) in &again {
                match self.list_runs(&l.d, &l.io, *runs, l.name) {
                    Ok(listed) => rest.extend(listed),
                    Err(e) => self.lose(l.readback.destinations(*records).iter().copied(), e),
                }
            }
        }
        self.blas(rest);
    }

    /// Lists the runs of triangles of builds of cluster BLAS for the CPU, in memory for `runs` of
    /// them, or for a guess when 0; `None` when they only want their sizes. `name` names what they
    /// build.
    fn list_runs(
        &mut self,
        d: &RtasOpDesc,
        io: &RtasIo,
        runs: u32,
        name: &'static str,
    ) -> Result<Option<Listed>, Error> {
        let RtasLimits::Blas(limits) = d.limits else {
            unreachable!("max_args checks the limits")
        };
        let clas = limits.max_total_clas;
        let capacity = if runs != 0 {
            runs
        } else {
            // Most CLAS are one run.
            let each = self.clusters.most_runs_per_clas.load(Ordering::Relaxed);
            let most = self.clusters.most_runs.load(Ordering::Relaxed);
            clas.saturating_mul(each.max(1))
                .min(LEAST_RUNS.max(most.saturating_add(most / 2)))
        };
        let sizes_only = d.mode == RtasMode::GetSizes;
        let readback = RunList::new(
            &self.shared,
            limits.max_args,
            if sizes_only { 0 } else { capacity },
        )?;
        let groups = (clas / limits.max_args.max(1) / CLAS_PER_GROUP).clamp(1, MAX_GROUPS);
        let batch = self.batch(d, io, groups);
        let root = runs::Root {
            records: pointer(io.args.0),
            batch,
            destinations: readback.at(RunList::DESTINATIONS_AT),
            runs: readback.at(readback.runs_at),
            used: readback.at(4),
            capacity,
            pad: 0,
        };
        self.each(Kernel::Runs, &root, batch);
        if sizes_only {
            return Ok(None);
        }
        self.list
            .barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        let count_at = std::mem::offset_of!(Batch, count) as u64;
        self.list
            .copy(readback.at(0), batch.cast().offset(count_at), 4);
        Ok(Some(Listed {
            d: *d,
            io: *io,
            clas,
            readback,
            capacity,
            name,
        }))
    }

    /// Lays out the triangles of the cluster BLAS of `l` at each of `destinations` from its runs, which
    /// are in their order, and adds their builds to `builds`; returns how many triangles they have.
    fn lay_out(
        &mut self,
        l: &Listed,
        destinations: &[u64],
        mut runs: &[Run],
        builds: &mut Vec<Build>,
    ) -> Result<u64, Error> {
        let flags = l.d.flags;
        let count = runs.len();
        let blas: Vec<(&[Run], Vec<Geometry>)> = (0..destinations.len() as u32)
            .map(|i| {
                let own = runs
                    .split_off(..runs.partition_point(|r| r.blas <= i))
                    .unwrap();
                (own, geometries(own))
            })
            .collect();
        let all = || blas.iter().flat_map(|(_, g)| g);
        let total: u64 = all().map(|g| u64::from(g.triangles)).sum();
        let data_at = (CORNER_BYTES * total).next_multiple_of(16);
        // Metal's builds copy the triangles' data; tables stay with their BLAS.
        let data_bytes = if TABLES {
            0
        } else {
            all().map(Geometry::data_bytes).sum()
        };
        let memory = self.working(flags, data_at + data_bytes, "cluster BLAS triangles")?;
        let corners = memory.gpu().address().0;
        let mut from = Triangles {
            corners,
            data: corners + data_at,
        };
        let mut gathers = Vec::with_capacity(count);
        let mut headers = Vec::with_capacity(destinations.len());
        let mut starts: Vec<(u64, Vec<u32>)> = Vec::new();
        for (&at, (own, geometries)) in destinations.iter().zip(blas) {
            if geometries.is_empty() {
                headers.push(self.place_blas(at, 0, None));
                continue;
            }
            let sizes = self.shared.blas_sizes(&geometries, flags);
            let structure =
                self.blas_structure(l.name, at, &geometries, flags, sizes.result_max)?;
            let mut words = 0;
            if TABLES {
                // Where each geometry's words start, then the words.
                let count = geometries.len() as u32;
                let table = geometries.iter().map(|g| count + g.data_words * g.first);
                words = structure.memory.gpu().address().0 + words_at(structure.size);
                from.data = words + 4 * u64::from(count);
                starts.push((words, table.collect()));
            }
            headers.push(self.place_blas(at, words, Some(Arc::clone(&structure))));
            let start = from;
            let mut own = own.iter();
            for g in &geometries {
                let end = from.corners + CORNER_BYTES * u64::from(g.triangles);
                while from.corners < end {
                    let r = own.next().expect("a geometry's triangles are its runs'");
                    gathers.push(gather::Gather {
                        clas: r.clas,
                        corners: pointer(from.corners),
                        data: pointer(from.data),
                        range: r.range,
                        data_words: g.data_words,
                    });
                    let count = u64::from(triangles(r));
                    from.corners += CORNER_BYTES * count;
                    from.data += 4 * u64::from(g.data_words) * count;
                }
            }
            builds.push(Build {
                at,
                structure,
                flags,
                geometries,
                triangles: start,
                _memory: Arc::clone(&memory),
                scratch: sizes.scratch,
            });
        }
        let mut ranges = self.headers(&headers)?;
        let tables: Vec<u32> = starts.iter().flat_map(|(_, t)| t).copied().collect();
        if !tables.is_empty() {
            let mut from = self.upload(&tables, "cluster BLAS geometry starts")?;
            for (to, table) in &starts {
                ranges.push(copies::Copy {
                    from,
                    to: pointer(*to),
                    words: table.len() as u32,
                    pad: 0,
                });
                from = from.offset(table.len() as u64);
            }
        }
        self.compute_after(Stages::ALL);
        self.copies(&ranges)?;
        if !gathers.is_empty() {
            let root = gather::Root {
                runs: self.upload(&gathers, "cluster BLAS runs")?,
                count: gathers.len() as u32,
                pad: 0,
            };
            self.dispatch(Kernel::Gather, &root, rows(gathers.len()));
        }
        Ok(total)
    }

    /// Makes the cluster BLAS at `at` the one of `structure`; returns its address and header.
    fn place_blas(
        &self,
        at: u64,
        words: u64,
        structure: Option<Arc<Structure>>,
    ) -> (u64, [u64; 8]) {
        let id = structure.as_ref().map_or(0, |s| s.accel.id());
        let end = at + u64::from(HEADER_BYTES);
        self.clusters.insert(
            at,
            Object {
                end,
                ptlas: None,
                updated: None,
                words,
                structure,
            },
        );
        (at, header(id, words))
    }

    /// Records `builds`, some of them for a later CPU step where there are many.
    fn build_all(&mut self, mut builds: Vec<Build>) {
        let rest = builds.split_off(builds.len().min(BUILDS_PER_STEP));
        let align = u64::from(WIDE_ALIGN);
        let (transient, others): (Vec<_>, Vec<_>) =
            (builds.iter()).partition(|b| b.flags.contains(RtasFlags::TRANSIENT));
        for builds in [transient, others] {
            let Some(first) = builds.first() else {
                continue;
            };
            let total = (builds.iter())
                .map(|b| b.scratch.next_multiple_of(align))
                .sum();
            let scratch = match self.working(first.flags, total, "cluster BLAS scratch") {
                Ok(scratch) => scratch,
                Err(e) => {
                    self.lose(builds.iter().map(|b| b.at), e);
                    continue;
                }
            };
            let mut at = scratch.gpu().address();
            let builds: Vec<_> = (builds.iter())
                .map(|b| {
                    let scratch = at;
                    at.0 += b.scratch.next_multiple_of(align);
                    BlasBuild {
                        dst: &b.structure.accel,
                        flags: b.flags,
                        geometries: &b.geometries,
                        triangles: b.triangles,
                        scratch,
                    }
                })
                .collect();
            self.list.build_blas(&builds);
        }
        if !rest.is_empty() {
            self.list.split(Box::new(move |list| {
                Recorder::new(list).build_all(rest);
            }));
        }
    }

    /// At least `bytes` bytes of `name` for builds with `flags` to work in.
    fn working(
        &self,
        flags: RtasFlags,
        bytes: u64,
        name: &str,
    ) -> Result<Arc<Allocation<u8>>, Error> {
        let new = |bytes| {
            allocate::<u8>(&self.shared, MemoryKind::DeviceLocal, bytes, name).map(Arc::new)
        };
        if !flags.contains(RtasFlags::TRANSIENT) {
            return new(bytes);
        }
        let bytes = bytes.max(1);
        let queue = self.list.queue_kind();
        let mut kept = self.clusters.working();
        let best = kept
            .iter_mut()
            .filter(|w| w.queue == queue && Arc::strong_count(&w.memory) == 1)
            .filter(|w| fits(w.memory.size(), bytes))
            .min_by_key(|w| w.memory.size());
        if let Some(w) = best {
            w.idle = 0;
            return Ok(Arc::clone(&w.memory));
        }
        let memory = new(bytes + bytes / 4).or_else(|_| new(bytes))?;
        kept.push(Working {
            queue,
            memory: Arc::clone(&memory),
            idle: 0,
        });
        Ok(memory)
    }

    /// A structure named `name` for a build with `flags` of the cluster BLAS of `geometries` at `at`,
    /// which takes `size` bytes, with room for its words after it. A [`RtasFlags::TRANSIENT`] build
    /// takes the one it replaces, or where that doesn't fit a new one with room to grow.
    fn blas_structure(
        &self,
        name: &'static str,
        at: u64,
        geometries: &[Geometry],
        flags: RtasFlags,
        size: u64,
    ) -> Result<Arc<Structure>, Error> {
        let kind = MemoryKind::DeviceLocal;
        let transient = flags.contains(RtasFlags::TRANSIENT);
        let kept = if transient {
            Kept::Reused
        } else {
            Kept::Compacts
        };
        let structure = |size, memory| {
            let memory = (Arc::new(memory), 0);
            self.structure(ClassicKind::Blas, size, memory, name, kept)
        };
        let exact = || {
            let memory = allocate(&self.shared, kind, blas_bytes(size, geometries), name)?;
            structure(size, memory)
        };
        if !transient {
            return exact();
        }
        let replaced = self
            .clusters
            .objects()
            .get(&at)
            .filter(|o| o.ptlas.is_none())
            .and_then(|o| o.structure.clone())
            .filter(|s| {
                s.kept == Kept::Reused
                    && s.size >= size
                    && blas_bytes(s.size, geometries) <= s.memory.size()
                    && fits(s.memory.size(), blas_bytes(size, geometries))
            });
        replaced.map_or_else(
            || {
                let larger: Vec<Geometry> = (geometries.iter())
                    .map(|g| Geometry {
                        first: g.first + g.first / 4,
                        triangles: g.triangles + g.triangles / 4,
                        ..*g
                    })
                    .collect();
                let size = self.shared.blas_sizes(&larger, flags).result_max.max(size);
                let memory = self.shared.allocate(kind, blas_bytes(size, &larger), name);
                memory.map_or_else(|_| exact(), |m| structure(size, m))
            },
            Ok,
        )
    }

    /// A structure of `size` bytes at an offset of memory named `name`.
    fn structure(
        &self,
        kind: ClassicKind,
        size: u64,
        (memory, offset): (Arc<Allocation<u8>>, u64),
        name: &'static str,
        kept: Kept,
    ) -> Result<Arc<Structure>, Error> {
        let accel = self.shared.create_accel(kind, size, &memory, offset)?;
        Ok(Arc::new(Structure {
            accel,
            size,
            memory,
            name,
            kept,
        }))
    }

    /// The copies that write `headers` to their addresses.
    fn headers(&mut self, headers: &[(u64, [u64; 8])]) -> Result<Vec<copies::Copy>, Error> {
        let words: Vec<[u64; 8]> = headers.iter().map(|(_, h)| *h).collect();
        let from = self.upload(&words, "cluster headers")?;
        Ok(headers
            .iter()
            .enumerate()
            .map(|(i, (to, _))| copies::Copy {
                from: from.offset(i as u64).cast(),
                to: pointer(*to),
                words: 16,
                pad: 0,
            })
            .collect())
    }

    /// Moves of cluster BLAS: a CPU step reads which, and later ones put their structures at
    /// their new addresses.
    fn move_blas(&mut self, d: &RtasOpDesc, io: &RtasIo) -> Result<(), Error> {
        self.clusters.empty(&self.shared)?;
        let max = u64::from(d.max_args());
        let bytes = u64::from(HEADER_BYTES);
        // What the moves return is known but for their count. Uploaded here, nothing that later
        // kernels read is left out when the CPU step finds no memory.
        let packed: Option<Vec<u64>> = (d.mode == RtasMode::Implicit)
            .then(|| (0..max).map(|i| io.dst_implicit.0 + bytes * i).collect());
        let mut results: Vec<(GpuPtr<u8>, GpuPtr<u8>, u64)> = Vec::new();
        if let Some(packed) = &packed {
            let from = self.upload(packed, "cluster BLAS addresses")?;
            results.push((io.dst_addresses.cast(), from.cast(), 8));
        }
        if io.dst_sizes != GpuPtr::NULL {
            let from = self.upload(&vec![HEADER_BYTES; max as usize], "cluster BLAS sizes")?;
            results.push((io.dst_sizes.cast(), from.cast(), 4));
        }
        let mut readback = allocate::<u64>(
            &self.shared,
            MemoryKind::Readback,
            1 + 2 * max,
            "cluster BLAS moves",
        )?;
        readback.as_mut_slice().unwrap()[0] = 0;
        let to = readback.gpu();
        self.list
            .barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        self.list.copy(to.cast(), io.count.cast(), 4);
        self.list
            .copy(to.offset(1).cast(), pointer(io.args.0), 8 * max);
        if d.mode == RtasMode::Explicit {
            self.list
                .copy(to.offset(1 + max).cast(), io.dst_addresses.cast(), 8 * max);
        }
        self.list
            .barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        self.list.split(Box::new(move |list| {
            let mut r = Recorder::new(list);
            let read = readback.as_slice().unwrap();
            let count = read[0].min(max) as usize;
            let sources = &read[1..][..count];
            let destinations = packed.unwrap_or_else(|| read[1 + max as usize..].to_vec());
            let moved: Vec<Object> = {
                let mut objects = r.clusters.objects();
                sources
                    .iter()
                    .map(|s| {
                        objects
                            .remove(s)
                            .unwrap_or_else(|| panic!("moving {s:#x}, which holds no cluster BLAS"))
                    })
                    .collect()
            };
            if count > 0 {
                r.list
                    .barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
                for (to, from, each) in results {
                    r.list.copy(to, from, each * count as u64);
                }
            }
            r.land_all(destinations.into_iter().zip(moved).collect());
        }));
        Ok(())
    }

    /// Puts each of `moves` at its address, compacted where its structure compacts, some of them
    /// in a later CPU step where there are many.
    fn land_all(&mut self, mut moves: Vec<(u64, Object)>) {
        if moves.is_empty() {
            return;
        }
        let rest = moves.split_off(moves.len().min(BUILDS_PER_STEP));
        let accels: Vec<&ClassicAs> = (moves.iter())
            .filter_map(|(_, o)| Some(&compacting(o)?.accel))
            .collect();
        let sizes = (!accels.is_empty())
            .then(|| {
                let n = accels.len() as u64;
                allocate::<u64>(&self.shared, MemoryKind::Readback, n, "compacted sizes")
            })
            .and_then(Result::ok);
        // Without memory to read their sizes into, they stay as they are.
        let Some(sizes) = sizes else {
            self.land(moves, &[]);
            self.land_all(rest);
            return;
        };
        self.list.compacted_sizes(&accels, sizes.gpu());
        self.list
            .barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        self.list.split(Box::new(move |list| {
            let mut r = Recorder::new(list);
            r.land(moves, sizes.as_slice().unwrap());
            r.land_all(rest);
        }));
    }

    /// Puts each of `moves` at its address, those that compact as structures of the next of `sizes`
    /// bytes.
    fn land(&mut self, mut moves: Vec<(u64, Object)>, sizes: &[u64]) {
        let blocks = self.blocks(&moves, sizes);
        let mut ranges = Vec::new();
        let mut pairs = Vec::new();
        for b in blocks {
            // Without room for both, they stay as they are.
            let kind = MemoryKind::DeviceLocal;
            let Ok(memory) = self.shared.allocate::<u8>(kind, b.bytes, b.name) else {
                continue;
            };
            let memory = Arc::new(memory);
            for p in b.placed {
                let kind = ClassicKind::Blas;
                let place = (Arc::clone(&memory), p.at);
                let Ok(to) = self.structure(kind, p.size, place, b.name, Kept::Stays) else {
                    continue;
                };
                let o = &mut moves[p.moved].1;
                if p.table > 0 {
                    let to = memory.gpu().address().0 + p.at + words_at(p.size);
                    ranges.push(copies::Copy {
                        from: pointer(o.words),
                        to: pointer(to),
                        words: (p.table / 4) as u32,
                        pad: 0,
                    });
                    o.words = to;
                }
                let from = o.structure.replace(Arc::clone(&to)).unwrap();
                pairs.push((to, from));
            }
        }
        let accels: Vec<_> = (pairs.iter())
            .map(|(to, from)| (&to.accel, &from.accel))
            .collect();
        self.list.compact(&accels);
        let headers: Vec<_> = (moves.into_iter())
            .map(|(at, o)| self.place_blas(at, o.words, o.structure))
            .collect();
        self.compute_after(Stages::ALL);
        let landed = self.headers(&headers).and_then(|h| {
            ranges.extend(h);
            self.copies(&ranges)
        });
        if let Err(e) = landed {
            self.lose(headers.iter().map(|&(at, _)| at), e);
        }
    }

    /// The blocks that those of `moves` that compact go into, as structures of the next of `sizes`
    /// bytes. Structures share one where the caller's memory for them is one allocation, which goes as
    /// a whole: allocations are few that way, and each starts far more aligned than a structure has
    /// to be.
    fn blocks(&self, moves: &[(u64, Object)], sizes: &[u64]) -> Vec<Block> {
        let mut blocks: Vec<Block> = Vec::new();
        let compact = (moves.iter().enumerate())
            .filter_map(|(moved, (to, o))| Some((moved, *to, o.words, compacting(o)?)));
        for ((moved, to, words, from), &size) in compact.zip(sizes) {
            let (mut bytes, align) = self.shared.accel_place(size);
            let mut table = 0;
            if TABLES {
                table = from.memory.gpu().address().0 + from.memory.size() - words;
                bytes = words_at(bytes) + table;
            }
            let offset = self.shared.locate(GpuAddress(to), HEADER_BYTES.into()).1;
            let caller = to - offset;
            let shared = blocks.last().filter(|b| {
                b.caller == caller && b.name == from.name && b.bytes + bytes <= BLOCK_BYTES
            });
            if shared.is_none() {
                blocks.push(Block {
                    caller,
                    name: from.name,
                    bytes: 0,
                    shrinks: false,
                    placed: Vec::new(),
                });
            }
            let b = blocks.last_mut().unwrap();
            let at = b.bytes.next_multiple_of(align);
            b.bytes = at + bytes;
            b.shrinks |= at > 0 || bytes < from.memory.size();
            b.placed.push(Placed {
                moved,
                at,
                size,
                table,
            });
        }
        blocks.retain(|b| b.shrinks);
        blocks
    }

    fn ptlas_root(&self, p: &Ptlas, io: &RtasIo) -> Result<ptlas_kernels::Root, Error> {
        let state = io.dst_implicit.0;
        Ok(ptlas_kernels::Root {
            commands: io.args.0,
            count: io.count,
            failures: self.clusters.failures(&self.shared)?,
            translations: pointer(state + p.translations),
            writes: pointer(state + p.writes),
            instance_records: state + p.instances,
            table: pointer(state + p.table),
            instances: p.limits.instances,
            partitions: p.limits.partitions,
            max_ops: p.limits.max_ops,
            op: 0,
            header: pointer(state),
            structure: 0,
            grids: pointer(state + p.grids),
        })
    }

    /// Applies the commands to the PTLAS's memory and brings its TLAS up to date with it.
    fn ptlas(&mut self, d: &RtasOpDesc, io: &RtasIo) -> Result<(), Error> {
        let RtasLimits::Ptlas(limits) = d.limits else {
            unreachable!("max_args checks the limits")
        };
        let p = Ptlas::new(&self.shared, limits);
        let state = io.dst_implicit.0;
        let end = state + p.bytes;
        // The TLAS stays with its memory while the capacities do.
        let capacities = Some([limits.instances, limits.partitions]);
        let kept = self
            .clusters
            .objects()
            .get(&state)
            .filter(|o| o.ptlas == capacities)
            .map(|o| (o.structure.clone(), o.updated.clone()));
        let mut root = self.ptlas_root(&p, io)?;
        let (structure, updated) = match kept {
            Some(kept) => kept,
            None => {
                let updates = self.shared.updates_tlas(limits.instances);
                let structure = (!updates)
                    .then(|| self.tlas(limits.instances, TlasBuild::Fast))
                    .transpose()?;
                let updated =
                    updates.then(|| Arc::new(Mutex::new(tlas::Updated::new(limits.instances))));
                self.clusters.insert(
                    state,
                    Object {
                        end,
                        ptlas: capacities,
                        words: 0,
                        updated: updated.clone(),
                        structure: structure.clone(),
                    },
                );
                (structure, updated)
            }
        };
        root.structure = structure.as_ref().map_or(0, |s| s.accel.id());
        let instances = threads(limits.instances);
        if cfg!(debug_assertions) {
            self.dispatch(Kernel::CheckWrites, &root, instances);
            self.compute_after(Stages::COMPUTE);
        }
        if io.src.0 == 0 {
            let all = threads(limits.instances.max(limits.partitions + 1));
            self.dispatch(Kernel::Clear, &root, all);
        } else if io.src.0 != state {
            self.list
                .barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
            // What comes before is written anew.
            let [to, from] = [state, io.src.0].map(|at| pointer(at + p.translations));
            self.list.copy(to, from, p.bytes - p.translations);
        }
        self.dispatch(Kernel::Grids, &root, [1, 1, 1]);
        self.compute_after(Stages::COMPUTE | Stages::TRANSFER);
        if let Some(updated) = updated {
            let mut updated = updated.lock().unwrap_or_else(PoisonError::into_inner);
            return self.update_tlas(&mut updated, &root, io.src.0 != state);
        }
        let structure = structure.expect("one of the two");
        // Updates follow writes. Translations are apart from both.
        self.apply(&mut root, PTLAS_TRANSLATE);
        for op in [PTLAS_WRITE, PTLAS_UPDATE] {
            self.apply(&mut root, op);
            self.compute_after(Stages::COMPUTE);
        }
        self.dispatch(Kernel::Place, &root, threads(limits.instances.max(1)));
        self.list
            .barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        self.list.build_tlas(
            &structure.accel,
            GpuAddress(state + p.instances),
            limits.instances,
            TlasBuild::Fast,
            io.scratch,
        );
        Ok(())
    }

    /// Applies the records of `op`; returns the arguments of a dispatch over them.
    fn apply(&mut self, root: &mut ptlas_kernels::Root, op: u32) -> GpuPtr<u32> {
        root.op = op;
        let args = root.grids.offset(3 * u64::from(op));
        self.dispatch_at(Kernel::Apply, root, args);
        args
    }

    /// What stands in for a PTLAS of `instances` instances, built by `build`.
    fn tlas(&self, instances: u32, build: TlasBuild) -> Result<Arc<Structure>, Error> {
        let size = self.shared.tlas_sizes(instances, build).result_max;
        let name = "PTLAS";
        let memory = allocate(&self.shared, MemoryKind::DeviceLocal, size, name)?;
        let memory = (Arc::new(memory), 0);
        self.structure(ClassicKind::Tlas, size, memory, name, Kept::Stays)
    }
}

/// Where the words of a cluster BLAS are in its memory, after a structure of `size` bytes.
fn words_at(size: u64) -> u64 {
    size.next_multiple_of(16)
}

/// The bytes of a cluster BLAS of `geometries` whose structure takes `size`, with its words.
fn blas_bytes(size: u64, geometries: &[Geometry]) -> u64 {
    if !TABLES {
        return size;
    }
    let words: u64 = geometries.iter().map(Geometry::data_bytes).sum();
    words_at(size) + 4 * geometries.len() as u64 + words
}

/// How many triangles `r` has.
fn triangles(r: &Run) -> u32 {
    r.range >> 16
}

/// The geometries of a cluster BLAS over `runs`, which are in their order.
fn geometries(runs: &[Run]) -> Vec<Geometry> {
    let mut out: Vec<Geometry> = Vec::new();
    let mut first = 0;
    for r in runs {
        let index = r.geometry & 0xff_ffff;
        let opaque = r.geometry >> 31 != 0;
        if TABLES {
            // A geometry's index is its place here, so the ones no triangle has are empty, and
            // its opaque triangles beside others are told from them in its words.
            while out.len() < index as usize {
                out.push(Geometry {
                    index: out.len() as u32,
                    opaque: true,
                    first,
                    triangles: 0,
                    data_words: LAYOUT.triangle_words,
                });
            }
        }
        let count = triangles(r);
        let mut data_words = LAYOUT.triangle_words;
        if !TABLES && r.geometry & runs::MICROMAPS != 0 {
            data_words += METAL_MICROMAP_WORDS;
        }
        match out.last_mut() {
            Some(g) if g.index == index && (g.opaque == opaque || TABLES) => {
                g.triangles += count;
                g.opaque &= opaque;
                g.data_words = g.data_words.max(data_words);
            }
            _ => out.push(Geometry {
                index,
                opaque,
                first,
                triangles: count,
                data_words,
            }),
        }
        first += count;
    }
    out
}

/// What the runs of `BuildClusterBlas` records are read back into: their count, how many runs
/// they have, where each record's BLAS goes, then the runs.
struct RunList {
    memory: Allocation<u8>,
    runs_at: u64,
}

impl RunList {
    const DESTINATIONS_AT: u64 = 16;

    fn new(shared: &Arc<Shared>, records: u32, runs: u32) -> Result<Self, Error> {
        let runs_at = Self::DESTINATIONS_AT + 8 * u64::from(records);
        let bytes = runs_at + size_of::<Run>() as u64 * u64::from(runs);
        let mut memory = allocate::<u8>(shared, MemoryKind::Readback, bytes, "cluster BLAS runs")?;
        memory.as_mut_slice().unwrap()[..8].fill(0);
        Ok(Self { memory, runs_at })
    }

    fn at<T>(&self, offset: u64) -> GpuPtr<T> {
        self.memory.gpu().offset(offset).cast()
    }

    /// How many records there are, and how many runs they have.
    fn counts(&self) -> [u32; 2] {
        bytemuck::pod_read_unaligned(&self.memory.as_slice().unwrap()[..8])
    }

    /// Where each of `records` BLAS goes.
    fn destinations(&self, records: u32) -> &[u64] {
        let head = &self.memory.as_slice().unwrap()[Self::DESTINATIONS_AT as usize..];
        bytemuck::cast_slice(&head[..size_of::<u64>() * records as usize])
    }

    /// The `runs` runs of the BLAS, in the order they go into them: the same from the same
    /// clusters, whatever order kernels listed them in.
    fn runs(&self, runs: u32) -> Vec<Run> {
        let tail = &self.memory.as_slice().unwrap()[self.runs_at as usize..];
        in_order(bytemuck::cast_slice(
            &tail[..size_of::<Run>() * runs as usize],
        ))
    }
}

/// `runs` by BLAS, geometry, cluster ID, CLAS and place in it: a radix sort, since the
/// GPU waits for it.
fn in_order(runs: &[Run]) -> Vec<Run> {
    let key = |r: &Run| {
        let geometry = (r.geometry & 0xff_ffff) << 1 | u32::from(r.geometry >> 31 == 0);
        u128::from(r.blas) << 64 | u128::from(geometry) << 32 | u128::from(r.cluster_id)
    };
    let mut from = runs.to_vec();
    let mut to = from.clone();
    let (any, all) = from
        .iter()
        .map(key)
        .fold((0, !0), |(any, all), k| (any | k, all & k));
    for shift in (0..96).step_by(8).filter(|s| (any & !all) >> s & 0xff != 0) {
        let digit = |r: &Run| (key(r) >> shift) as usize & 0xff;
        let mut next = [0; 256];
        for r in &from {
            next[digit(r)] += 1;
        }
        let mut start = 0;
        for n in &mut next {
            start += std::mem::replace(n, start);
        }
        for r in &from {
            let at = &mut next[digit(r)];
            to[*at] = *r;
            *at += 1;
        }
        std::mem::swap(&mut from, &mut to);
    }
    for same in from.chunk_by_mut(|a, b| key(a) == key(b)) {
        same.sort_unstable_by_key(|r| (r.clas, r.range));
    }
    from
}
