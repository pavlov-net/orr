//! The tessellator's Rust half: the pattern table and its CLAS templates, each tessellated
//! entry's work memory, and the passes that dice every tessellated entry's patches once per
//! frame, before the producer builds.

use std::sync::Mutex;

use orr_gpu::{
    Allocation, ClusterLimits, ClusterVertexFormat, CommandList, ComputePipeline, Device,
    DispatchArgs, GpuAddress, GpuPtr, Hazards, MemoryKind, RtasFlags, RtasLimits, RtasMode, RtasOp,
    RtasOpDesc, Stages,
};
use orr_pack::mesh::MAX_SECTIONS;

use crate::memory::UploadWindow;
use crate::pipelines::{PipelineId, Pipelines};
use crate::producer::Op;
use crate::raster::thread_grid;
use crate::shaders::patterns::{self as patterns_kernel, TemplatesRoot};
use crate::shaders::subd_patches::{self as subd_kernel, SubdRoot};
use crate::shaders::tessellate::{self as tessellate_kernel, TessRoot};
use crate::shaders::tessellation::{
    DICE_PACK, TESS_ARGS, TESS_ARGS_DICE, TESS_ARGS_PATCHES, TESS_ARGS_SIGHT, TESS_ARGS_SPLIT,
    TESS_ARGS_WELD, TESS_BATCH_BYTES, TESS_COUNTERS, TESS_CUTS, TESS_SPLITS,
};
use crate::shaders::types::{
    PatchItem, PatternGpu, PatternTable, SubdCopyGpu, TessGpu, TessStateGpu,
};
use crate::subd::CageShape;
use crate::{Result, SceneRoot, SeenView, TopologyGpu};

pub(crate) use crate::pattern::PATTERNS;
pub use crate::pattern::{BARY_ONE, MAX_VERTICES, Pattern, factor_pattern};

/// `patterns.bin`: the build script's pattern table.
static TABLE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/patterns.bin"));

/// The fixed-point factors packed in `GeneratedClusterGpu::factors`, of the edges and inside.
pub fn unpack_factors(packed: [u32; 2]) -> [u32; 4] {
    let [a, b] = packed;
    [a & 0xffff, a >> 16, b & 0xffff, b >> 16]
}

fn word(at: usize) -> u32 {
    u32::from_le_bytes(TABLE[at..at + 4].try_into().expect("four bytes"))
}

fn heads() -> impl Iterator<Item = [u32; 4]> {
    (0..PATTERNS).map(|i| [0, 1, 2, 3].map(|k| word(16 * i + 4 * k)))
}

fn vertex_count() -> usize {
    heads().map(|h| h[2] as usize).sum()
}

/// Pattern `index` of the table.
pub fn pattern(index: u32) -> Pattern {
    assert!((index as usize) < PATTERNS, "pattern index {index}");
    crate::pattern::generate(crate::pattern::counts(index as usize))
}

/// The largest pattern: the vertex and triangle limits of generated clusters.
fn largest() -> (u32, u32) {
    heads().fold((0, 0), |(v, t), h| (v.max(h[2]), t.max(h[3])))
}

/// The highest geometry index each template set covers. A tessellated entry instantiates the
/// first that covers its materials: wider indices take more memory in the templates and in every
/// CLAS made from them, and NVIDIA's driver keeps up to 13 bits of them at no cost.
const GEOMETRY_LIMITS: [u32; 2] = [(1 << 13) - 1, MAX_SECTIONS as u32 - 1];

/// The pattern table on the GPU, its topologies for generated batches and, where the
/// device has cluster acceleration structures, its CLAS templates.
pub(crate) struct Patterns {
    /// Table, topologies and the `PatternTable` record, written once.
    _memory: Allocation<u8>,
    table: GpuPtr<PatternTable>,
    pub(crate) topologies: GpuPtr<TopologyGpu>,
    /// One per [`GEOMETRY_LIMITS`]; none without cluster acceleration structures.
    templates: Vec<Templates>,
    _addresses: Option<Allocation<u64>>,
    pub(crate) max_vertices: u32,
    pub(crate) max_triangles: u32,
}

/// One CLAS template per pattern and opacity, built for the first entry that instantiates them.
struct Templates {
    /// The opaque ones, then the others.
    addresses: GpuPtr<u64>,
    desc: RtasOpDesc,
    build: Mutex<Option<TemplateBuild>>,
}

/// The template set a tessellated entry instantiates.
#[derive(Clone, Copy)]
pub(crate) struct TemplateSet {
    index: usize,
    pub(crate) addresses: GpuPtr<u64>,
    pub(crate) max_geometry_index: u32,
}

/// A template build in a command list.
struct TemplateBuild {
    /// Its records and the positions they name.
    _records: Allocation<u8>,
    /// Its result block.
    _op: Op,
    /// Whether that list was submitted: one that is dropped builds nothing.
    submitted: bool,
}

impl Patterns {
    pub(crate) fn new(device: &Device) -> Result<Self> {
        let (max_vertices, max_triangles) = largest();
        let n = PATTERNS as u64;
        let table_at = 0u64;
        let topologies_at = (TABLE.len() as u64).next_multiple_of(16);
        let record_at = topologies_at + n * size_of::<TopologyGpu>() as u64;
        let len = record_at + size_of::<PatternTable>() as u64;
        let caps = device.caps().cluster;
        let traced = caps.max_tris > 0 && caps.max_partitions > 0;
        let mut memory =
            device.gpu_malloc::<u8>(MemoryKind::Upload, len, "tessellation patterns")?;
        let base = memory.gpu();
        let at = |o: u64| base.offset(o);
        let limits = if traced { &GEOMETRY_LIMITS[..] } else { &[] };
        let addresses = traced
            .then(|| {
                device.gpu_malloc::<u64>(
                    MemoryKind::DeviceLocal,
                    2 * n * limits.len() as u64,
                    "tessellation template addresses",
                )
            })
            .transpose()?;
        let vertices_at = 16 * PATTERNS as u64;
        let triangles_at = vertices_at + 4 * vertex_count() as u64;
        let topologies: Vec<TopologyGpu> = heads()
            .map(|h| TopologyGpu {
                triangles: at(table_at + triangles_at + 3 * u64::from(h[1])),
                tri_count: h[3],
                vertex_count: h[2],
            })
            .collect();
        let record = PatternTable {
            patterns: at(table_at).cast::<PatternGpu>(),
            vertices: at(table_at + vertices_at).cast(),
            triangles: at(table_at + triangles_at),
        };
        {
            let bytes = memory.as_mut_slice().expect("upload memory is mapped");
            bytes[..TABLE.len()].copy_from_slice(TABLE);
            let t = bytemuck::cast_slice(&topologies);
            bytes[topologies_at as usize..][..t.len()].copy_from_slice(t);
            let r = bytemuck::bytes_of(&record);
            bytes[record_at as usize..][..r.len()].copy_from_slice(r);
        }
        let total_tris: u32 = heads().map(|h| h[3]).sum();
        let total_verts: u32 = heads().map(|h| h[2]).sum();
        let templates = (limits.iter().zip(0u64..))
            .map(|(&max_geometry_index, i)| Templates {
                addresses: (addresses.as_ref()).map_or(GpuPtr::NULL, |a| a.gpu().offset(2 * n * i)),
                desc: RtasOpDesc {
                    op: RtasOp::BuildTemplates,
                    mode: RtasMode::Implicit,
                    flags: RtasFlags::FAST_TRACE | RtasFlags::ALLOW_DATA_ACCESS,
                    vertex_format: ClusterVertexFormat::F32x3,
                    limits: RtasLimits::Cluster(ClusterLimits {
                        max_args: 2 * PATTERNS as u32,
                        max_tris_per_cluster: max_triangles,
                        max_verts_per_cluster: max_vertices,
                        max_total_tris: 2 * total_tris,
                        max_total_verts: 2 * total_verts,
                        max_geometry_index,
                        max_geometries_per_cluster: 1,
                        min_truncate_bits: 0,
                    }),
                },
                build: Mutex::new(None),
            })
            .collect();
        let table = at(record_at).cast();
        Ok(Self {
            _memory: memory,
            table,
            topologies: at(topologies_at).cast(),
            templates,
            _addresses: addresses,
            max_vertices,
            max_triangles,
        })
    }

    /// The templates of an entry whose clusters take materials up to `max_material`; none
    /// without cluster acceleration structures.
    pub(crate) fn templates(&self, max_material: u32) -> Option<TemplateSet> {
        let covers = |t: &(usize, u32)| t.1 >= max_material;
        let (index, max_geometry_index) = GEOMETRY_LIMITS.into_iter().enumerate().find(covers)?;
        Some(TemplateSet {
            index,
            addresses: self.templates.get(index)?.addresses,
            max_geometry_index,
        })
    }

    /// The template sets that `jobs` instantiate and no submitted list has built.
    fn unbuilt(&self, jobs: &[Job]) -> impl Iterator<Item = &Templates> {
        (self.templates.iter().enumerate())
            .filter(move |&(i, t)| {
                let needs = |j: &Job| j.tess.templates.is_some_and(|s| s.index == i);
                !t.built() && jobs.iter().any(needs)
            })
            .map(|(_, t)| t)
    }

    /// Scratch bytes the template builds of `jobs` take, one after the other.
    pub(crate) fn scratch(&self, device: &Device, jobs: &[Job]) -> u64 {
        self.unbuilt(jobs)
            .map(|t| device.rtas_sizes(&t.desc).scratch)
            .max()
            .unwrap_or(0)
    }

    /// The list that carried the template builds, if any were recorded, was submitted.
    pub(crate) fn submitted(&self) {
        for t in &self.templates {
            if let Some(build) = &mut *t.build.lock().unwrap() {
                build.submitted = true;
            }
        }
    }

    /// The list that carried the template builds, if any were recorded, was dropped.
    pub(crate) fn lost(&self) {
        for t in &self.templates {
            t.build.lock().unwrap().take_if(|b| !b.submitted);
        }
    }
}

impl Templates {
    /// Whether a submitted list carried the build.
    fn built(&self) -> bool {
        self.build
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|b| b.submitted)
    }

    /// Records the build into `list`.
    fn record(
        &self,
        device: &Device,
        window: &UploadWindow,
        list: &mut CommandList<'_>,
        kernel: &ComputePipeline,
        patterns: GpuPtr<PatternTable>,
        scratch: GpuAddress,
    ) -> Result<()> {
        let n = 2 * PATTERNS as u64;
        let stride = u64::from(device.rtas_args_stride(RtasOp::BuildTemplates));
        // The records, their count and the positions they name.
        let count_at = stride * n;
        let positions_at = count_at + 16;
        let records = device.gpu_malloc::<u8>(
            MemoryKind::DeviceLocal,
            positions_at + (size_of::<[f32; 3]>() * vertex_count()) as u64,
            "tessellation template records",
        )?;
        let count = records.gpu().offset(count_at).cast::<u32>();
        let op = Op::new(
            device,
            self.desc,
            records.gpu().address(),
            count,
            self.addresses,
            "tessellation templates",
        )?;
        let root = window.put_root(
            device,
            &TemplatesRoot {
                patterns,
                records: records.gpu(),
                positions: records.gpu().offset(positions_at).cast(),
                count,
            },
        )?;
        let count = 2 * PATTERNS as u32;
        list.dispatch(kernel, root, [count.div_ceil(64), 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        op.record(list, scratch);
        list.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
        *self.build.lock().unwrap() = Some(TemplateBuild {
            _records: records,
            _op: op,
            submitted: false,
        });
        Ok(())
    }
}

/// A tessellated entry's work memory, from its producer allocation.
#[derive(Clone, Copy)]
pub(crate) struct EntryTess {
    pub(crate) record: GpuPtr<TessGpu>,
    pub(crate) args: GpuPtr<u32>,
    pub(crate) weld_slots: u32,
    pub(crate) templates: Option<TemplateSet>,
}

/// The pieces of a tessellated entry's allocation and its `TessGpu` record.
pub(crate) struct Layout {
    queue: [u64; 2],
    dice: u64,
    packs: [u64; DICE_PACK as usize],
    batched: u64,
    undisplaced: u64,
    weld: u64,
    weld_owner: u64,
    counters: u64,
    pub(crate) args: u64,
    queue_capacity: u32,
    dice_capacity: u32,
    /// 0 for an entry whose vertices need no weld.
    pub(crate) weld_slots: u32,
}

impl Layout {
    /// Takes the pieces for `max_clusters` generated clusters over `max_vertices`
    /// vertices, diced from `max_patch_clusters` patch clusters and joined on patch edges with
    /// `weld`, from `take`, which hands out 16-aligned offsets.
    pub(crate) fn new(
        max_clusters: u32,
        max_vertices: u32,
        max_patch_clusters: u32,
        weld: bool,
        take: &mut dyn FnMut(u64) -> u64,
    ) -> Self {
        let item = size_of::<PatchItem>() as u64;
        let queue_capacity = max_clusters.max(1);
        // A batch takes up to two dice list items for its one cluster.
        let dice_capacity = queue_capacity.saturating_add(max_patch_clusters);
        let weld_slots = if weld {
            (2 * max_vertices).max(64).next_power_of_two()
        } else {
            0
        };
        Self {
            queue: [
                take(item * u64::from(queue_capacity)),
                take(item * u64::from(queue_capacity)),
            ],
            dice: take(item * u64::from(dice_capacity)),
            packs: std::array::from_fn(|_| take(4 * u64::from(dice_capacity))),
            batched: take(u64::from(TESS_BATCH_BYTES) * u64::from(max_patch_clusters)),
            undisplaced: take(if weld {
                16 * u64::from(max_vertices)
            } else {
                0
            }),
            weld: take(4 * u64::from(weld_slots)),
            weld_owner: take(8 * u64::from(weld_slots)),
            counters: take(4 * u64::from(TESS_COUNTERS)),
            args: take(4 * u64::from(TESS_ARGS)),
            queue_capacity,
            dice_capacity,
            weld_slots,
        }
    }

    pub(crate) fn record(
        &self,
        at: impl Fn(u64) -> GpuPtr<u8>,
        reach: f32,
        subd: GpuPtr<SubdCopyGpu>,
    ) -> TessGpu {
        TessGpu {
            queue: self.queue.map(|o| at(o).cast()),
            dice: at(self.dice).cast(),
            packs: self.packs.map(|o| at(o).cast()),
            undisplaced: at(self.undisplaced).cast(),
            weld: at(self.weld).cast(),
            weld_owner: at(self.weld_owner).cast(),
            counters: at(self.counters).cast(),
            args: at(self.args).cast(),
            subd,
            batched: at(self.batched),
            queue_capacity: self.queue_capacity,
            dice_capacity: self.dice_capacity,
            weld_mask: self.weld_slots.saturating_sub(1),
            reach,
        }
    }
}

/// The `tessellate`, `patterns` and `subd_patches` pipelines.
pub(crate) struct TessKernels {
    pose: PipelineId,
    stencils: PipelineId,
    fill: PipelineId,
    begin: PipelineId,
    patches: PipelineId,
    args: PipelineId,
    split: PipelineId,
    sight: PipelineId,
    dice: PipelineId,
    weld_clear: PipelineId,
    weld: PipelineId,
    weld_args: PipelineId,
    weld_apply: PipelineId,
    finish: PipelineId,
    templates: PipelineId,
}

impl TessKernels {
    pub(crate) fn new(
        device: &Device,
        kernels: &orr_gpu::KernelSet,
        p: &mut Pipelines,
    ) -> Result<Self> {
        let s = &subd_kernel::MODULE;
        let pose = p.create(device, kernels, s, "pose", Default::default())?;
        let stencils = p.create(device, kernels, s, "stencils", Default::default())?;
        let fill = p.create(device, kernels, s, "fill", Default::default())?;
        let m = &tessellate_kernel::MODULE;
        let mut c = |entry| p.create(device, kernels, m, entry, Default::default());
        Ok(Self {
            pose,
            stencils,
            fill,
            begin: c("begin")?,
            patches: c("patches")?,
            args: c("args")?,
            split: c("split")?,
            sight: c("sight")?,
            dice: c("dice")?,
            weld_clear: c("weld_clear")?,
            weld: c("weld")?,
            weld_args: c("weld_args")?,
            weld_apply: c("weld_apply")?,
            finish: c("finish")?,
            templates: p.create(
                device,
                kernels,
                &patterns_kernel::MODULE,
                "templates",
                Default::default(),
            )?,
        })
    }
}

/// One tessellated entry this frame.
pub(crate) struct Job {
    pub(crate) scene: GpuPtr<SceneRoot>,
    pub(crate) entry: u32,
    pub(crate) tess: EntryTess,
    pub(crate) state: GpuPtr<TessStateGpu>,
    /// Each view's last render of the scene and their count (the traversal's), which edge
    /// factors test for what they saw; a null HZB tests the frustum alone.
    pub(crate) views: (GpuPtr<SeenView>, u32),
    /// A subdivision copy's record and its cage's sizes.
    pub(crate) subd: Option<(GpuPtr<SubdCopyGpu>, CageShape)>,
}

/// Records the template builds the jobs still need, the fill of every subdivision copy's patch
/// batch, then the passes that dice every job's patches into its generated batch, each stage's
/// dispatches side by side.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    device: &Device,
    window: &UploadWindow,
    list: &mut CommandList<'_>,
    p: &Pipelines,
    k: &TessKernels,
    patterns: &Patterns,
    jobs: &[Job],
    dice_pixels: f32,
    scratch: GpuAddress,
) -> Result<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    list.begin_pass("tessellate", false);
    for templates in patterns.unbuilt(jobs) {
        templates.record(
            device,
            window,
            list,
            p.get(k.templates),
            patterns.table,
            scratch,
        )?;
    }
    let roots = |level: u32| -> Result<Vec<GpuPtr<TessRoot>>> {
        jobs.iter()
            .map(|j| {
                window.put_root(
                    device,
                    &TessRoot {
                        scene: j.scene,
                        tess: j.tess.record,
                        state: j.state,
                        patterns: patterns.table,
                        views: j.views.0,
                        view_count: j.views.1,
                        entry: j.entry,
                        level,
                        dice_pixels,
                        _pad: 0,
                    },
                )
            })
            .collect()
    };
    let grid = |j: &Job, first: u32| -> GpuPtr<DispatchArgs> {
        j.tess.args.offset(u64::from(first)).cast()
    };
    let to_compute = |list: &mut CommandList<'_>| {
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    };
    let to_indirect = |list: &mut CommandList<'_>| {
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
    };
    record_subd(device, window, list, p, k, jobs)?;
    let levels = (0..TESS_SPLITS.max(TESS_CUTS))
        .map(roots)
        .collect::<Result<Vec<_>>>()?;
    let base = &levels[0];
    for cut in &levels[..TESS_CUTS as usize] {
        for &r in cut {
            list.dispatch(p.get(k.begin), r, [1, 1, 1]);
        }
        to_indirect(list);
        for (j, &r) in jobs.iter().zip(base) {
            list.dispatch_indirect(p.get(k.patches), r, grid(j, TESS_ARGS_PATCHES));
        }
        for (i, level) in (0..TESS_SPLITS).zip(&levels) {
            to_indirect(list);
            for (j, &r) in jobs.iter().zip(level) {
                list.dispatch_indirect(p.get(k.split), r, grid(j, TESS_ARGS_SPLIT + 3 * i));
            }
        }
        to_compute(list);
    }
    for &r in base {
        list.dispatch(p.get(k.args), r, [1, 1, 1]);
    }
    to_indirect(list);
    for (j, &r) in jobs.iter().zip(base) {
        list.dispatch_indirect(p.get(k.sight), r, grid(j, TESS_ARGS_SIGHT));
    }
    to_compute(list);
    for (j, &r) in jobs.iter().zip(base) {
        list.dispatch_indirect(p.get(k.dice), r, grid(j, TESS_ARGS_DICE));
    }
    let welds: Vec<_> = (jobs.iter().zip(base))
        .filter(|(j, _)| j.tess.weld_slots > 0)
        .collect();
    for &(j, &r) in &welds {
        list.dispatch(p.get(k.weld_clear), r, thread_grid(j.tess.weld_slots));
    }
    to_compute(list);
    if !welds.is_empty() {
        for &(_, &r) in &welds {
            list.dispatch(p.get(k.weld_args), r, [1, 1, 1]);
        }
        to_indirect(list);
        for &(j, &r) in &welds {
            list.dispatch_indirect(p.get(k.weld), r, grid(j, TESS_ARGS_WELD));
        }
        to_compute(list);
        for &(j, &r) in &welds {
            list.dispatch_indirect(p.get(k.weld_apply), r, grid(j, TESS_ARGS_WELD));
        }
        to_compute(list);
    }
    for &r in base {
        list.dispatch(p.get(k.finish), r, [1, 1, 1]);
    }
    list.end_pass();
    list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
    Ok(())
}

/// Writes the patch batch of every subdivision copy among `jobs`: skinned copies pose their
/// cage points and apply the stencils first.
fn record_subd(
    device: &Device,
    window: &UploadWindow,
    list: &mut CommandList<'_>,
    p: &Pipelines,
    k: &TessKernels,
    jobs: &[Job],
) -> Result<()> {
    let copies: Vec<(GpuPtr<SubdRoot>, CageShape)> = jobs
        .iter()
        .filter_map(|j| {
            j.subd.map(|(copy, shape)| {
                let root = SubdRoot {
                    scene: j.scene,
                    copy,
                    entry: j.entry,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                window.put_root(device, &root).map(|r| (r, shape))
            })
        })
        .collect::<Result<_>>()?;
    if copies.is_empty() {
        return Ok(());
    }
    let groups = |n: u32| [n.div_ceil(64), 1, 1];
    let skinned = || copies.iter().filter(|(_, s)| s.skinned);
    if skinned().next().is_some() {
        for (r, s) in skinned() {
            list.dispatch(p.get(k.pose), *r, groups(s.cage_points));
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        for (r, s) in skinned() {
            list.dispatch(p.get(k.stencils), *r, groups(s.points));
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    }
    for (r, s) in &copies {
        list.dispatch(p.get(k.fill), *r, groups(s.vertices.max(s.clusters).max(1)));
    }
    list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    Ok(())
}

/// Tessellation figures of a frame, summed over its scenes' tessellated entries.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TessellationStats {
    /// Tessellated entries.
    pub entries: u32,
    /// Patch triangles the entries emitted.
    pub patches: u32,
    /// Subpatches diced into generated clusters.
    pub subpatches: u32,
    /// Patch triangles whose edges all took a few segments, diced whole into batched clusters,
    /// one per patch cluster that has any.
    pub batched: u32,
    /// Subpatches past a split queue, diced at clamped factors.
    pub split_dropped: u32,
    /// Subpatches and batched patch triangles past the dice list, dropped.
    pub dice_dropped: u32,
    /// Vertices on patch edges past the weld table, left unwelded.
    pub weld_dropped: u32,
    /// Edges that no view's last render of the scene saw, where they were then, in its frustum
    /// and in front of its HZB, diced at the coarse rate.
    pub unseen_edges: u32,
    /// Vertices on patch edges that took another's displaced position.
    pub welded: u32,
    /// The lowest rate scale of any entry: 1 at the full rate, lower near capacity, and 0 for one
    /// whose patches were drawn whole for a frame, as nothing they were cut into fit.
    pub lowest_rate_scale: f32,
}

impl TessellationStats {
    pub(crate) fn add(&mut self, o: &Self) {
        if o.entries == 0 {
            return;
        }
        self.lowest_rate_scale = if self.entries == 0 {
            o.lowest_rate_scale
        } else {
            self.lowest_rate_scale.min(o.lowest_rate_scale)
        };
        self.entries += o.entries;
        self.patches += o.patches;
        self.subpatches += o.subpatches;
        self.batched += o.batched;
        self.split_dropped += o.split_dropped;
        self.dice_dropped += o.dice_dropped;
        self.weld_dropped += o.weld_dropped;
        self.unseen_edges += o.unseen_edges;
        self.welded += o.welded;
    }
}
