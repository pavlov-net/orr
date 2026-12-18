//! Cluster acceleration structures of mounted meshes, built on the loading queue.
//!
//! A mesh's clusters build into CLAS from their resident pages: the `clas` kernel expands
//! each cluster's grid positions to f32 and writes its per-triangle flags and micromap
//! indices, the batch builds implicitly into scratch, and once the built sizes are read back
//! one move puts the batch into a block of exactly that size. Clusters with micromaps build
//! in their own batches, the only ones that allow them. Each cut a mesh caches then builds
//! one cluster BLAS over the moved CLAS, sized and moved the same way; a cut with animated
//! part clusters also builds one over its body and one per animated part. Section-mask
//! BLAS build on the frame's list: those of the pinned cuts and the finer cuts built by then
//! the first frame a copy names the mask, and a later finer cut's the frame it is published.
//!
//! A mount's build and a finer cut's are futures the loading thread resumes once each
//! submit whose sizes they read back has run, so the thread goes on with reads and stream
//! tasks meanwhile and stays the one that submits the loading queue.

use std::sync::Arc;

use orr_gpu::{
    Allocation, BlasLimits, ClusterLimits, ClusterVertexFormat, CommandList, ComputePipeline,
    Device, GpuAddress, GpuPtr, Hazards, KernelSet, MemoryKind, MemoryPriority, Micromap,
    MicromapDesc, MicromapTriangle, MicromapUsage, MoveKind, MoveLimits, OmmFormat, QueueKind,
    RtasFlags, RtasIo, RtasLimits, RtasMode, RtasOp, RtasOpDesc, ShaderStage, SpecData, Stages,
    TimelinePoint,
};
use orr_pack::mesh::{Cluster, CutKey, MeshHeader, Part, in_cut};

use crate::clas_pool::ClasPool;
use crate::clusters::ClusterTable;
use crate::loading::completion;
use crate::memory::UploadWindow;
use crate::shaders::accel::{self, AccelRoot, AddressJob, ClasJob};
use crate::{ClusterRef, PartGpu, PartGroupGpu, Result, RtCutGpu};

/// `ClasJob.flags` (`accel.slang`).
const CLAS_MICROMAP: u32 = 1;
const CLAS_NON_OPAQUE: u32 = 2;

const CLAS_TEMPLATE: u32 = 4;
/// Cuts a DAG mesh caches, at most.
const DAG_CUTS: usize = 12;
/// Clusters in one CLAS batch, and in one BLAS batch of finer cuts, at most; a larger cut is a
/// batch alone.
pub(crate) const BATCH_CLUSTERS: usize = 1 << 16;

/// The loading side's acceleration-structure kernels.
pub(crate) struct AccelKernels {
    pub(crate) clas: ComputePipeline,
    records: ComputePipeline,
    /// The CLAS pool's allocator.
    pub(crate) allocate: ComputePipeline,
    /// Streamed mesh pages from their stored form: the copy pass, then the cluster decode.
    pub(crate) page_copy: ComputePipeline,
    pub(crate) page_decode: ComputePipeline,
    /// The filters of decompressed GDeflate chunks undone.
    pub(crate) unfilter: ComputePipeline,
    /// An edit's rebuild: the culling data of its clusters, then their CLAS addresses.
    pub(crate) edit_bounds: ComputePipeline,
    pub(crate) edit_refs: ComputePipeline,
}

impl AccelKernels {
    pub(crate) fn new(device: &Device, kernels: &KernelSet) -> Result<Self> {
        let pipeline = |m, entry| -> Result<ComputePipeline> {
            let module = kernels.module(m)?;
            let stage = ShaderStage::new(device, module, entry, SpecData::default())?;
            Ok(device.create_compute_pipeline(&stage, module.name)?)
        };
        Ok(Self {
            clas: pipeline(&accel::MODULE, "clas")?,
            records: pipeline(&accel::MODULE, "records")?,
            allocate: pipeline(&crate::shaders::clas_pool::MODULE, "allocate")?,
            page_copy: pipeline(&crate::shaders::page_decode::MODULE, "copy")?,
            page_decode: pipeline(&crate::shaders::page_decode::MODULE, "decode")?,
            unfilter: pipeline(&crate::shaders::unfilter::MODULE, "unfilter")?,
            edit_bounds: pipeline(&crate::shaders::edit::MODULE, "bounds")?,
            edit_refs: pipeline(&crate::shaders::edit::MODULE, "refs")?,
        })
    }
}

/// Per-frame and per-batch limits of loading-queue work.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AccelLimits {
    /// Triangles one CLAS batch builds.
    pub(crate) clas_triangles: u32,
    /// Micromaps one submit builds.
    pub(crate) micromaps: u32,
}

/// What the loading side keeps of a cluster as its page decodes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClusterInfo {
    pub(crate) page: u32,
    local: u32,
    pub(crate) vertex_count: u32,
    pub(crate) tri_count: u32,
    pub(crate) section: u16,
    part: u16,
    pub(crate) flags: u8,
    pub(crate) micromap: bool,
    pub(crate) self_error: f32,
    parent_error: f32,
    /// m a skinned vertex may move from its rest position.
    pub(crate) deformation_bound: f32,
}

impl ClusterInfo {
    pub(crate) fn new(page: u32, local: u32, c: &Cluster) -> Self {
        Self {
            page,
            local,
            vertex_count: u32::from(c.vertex_count),
            tri_count: u32::from(c.tri_count),
            section: c.section,
            part: c.part,
            flags: c.flags,
            micromap: c.omm_first != Cluster::NO_OMM && c.alpha_first < c.tri_count,
            self_error: c.self_error,
            parent_error: c.parent_error,
            deformation_bound: half::f16::from_bits(c.deformation_bound).to_f32(),
        }
    }

    /// Whether it is in the cut at threshold `t` of a mesh whose merged stage serves from
    /// `merge`.
    pub(crate) fn in_cut(&self, t: f32, merge: f32) -> bool {
        in_cut(self.self_error, self.parent_error, self.flags, t, merge)
    }
}

/// A page's micromap region: its offset in the page and the 4-state and 2-state (card) entries
/// per subdivision level.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PageMicromap {
    pub(crate) offset: u32,
    pub(crate) usage: [u32; 13],
    pub(crate) card_usage: [u32; 13],
}

impl PageMicromap {
    /// The region of page header `h`, none without entries.
    pub(crate) fn of(h: &orr_pack::mesh::PageHeader) -> Option<Self> {
        let any = |u: &[u32; 13]| u.iter().any(|&n| n > 0);
        (h.omm_offset < h.len && (any(&h.omm_usage) || any(&h.card_usage))).then_some(Self {
            offset: h.omm_offset,
            usage: h.omm_usage,
            card_usage: h.card_usage,
        })
    }

    /// The micromap build's usage counts: the card entries' 2-state levels, then the 4-state.
    pub(crate) fn usage(&self) -> Vec<MicromapUsage> {
        let of = |usage: [u32; 13], format| {
            (0..13u32)
                .zip(usage)
                .filter(|&(_, n)| n > 0)
                .map(move |(level, count)| MicromapUsage {
                    count,
                    level,
                    format,
                })
        };
        of(self.card_usage, OmmFormat::TwoState)
            .chain(of(self.usage, OmmFormat::FourState))
            .collect()
    }
}

/// One resident mesh as the build sees it.
pub(crate) struct MeshInput<'a> {
    pub(crate) header: &'a MeshHeader,
    /// Resident page addresses.
    pub(crate) pages: &'a [u64],
    /// The clusters of its pinned pages, which come first, by mesh cluster index: every
    /// cluster unless its pages stream.
    pub(crate) clusters: &'a [ClusterInfo],
    /// By page; `None` where the page has no micromap region.
    pub(crate) micromaps: &'a [Option<PageMicromap>],
    /// Discrete levels, finest first: error and mesh cluster range. Empty in DAG mode.
    pub(crate) levels: &'a [(f32, u32, u32)],
    /// Sections whose every triangle is non-opaque, with no micromap: linked coverage, dielectric
    /// and presence.
    pub(crate) non_opaque: &'a [bool],
    /// The cluster id of mesh cluster 0; the rest of `clusters` take the ids that follow.
    pub(crate) cluster_base: u32,
    /// The mesh's part table.
    pub(crate) parts: &'a [Part],
    /// [`MeshHeader::survivors`], over `motion_levels` part levels.
    pub(crate) survivors: &'a [u16],
    pub(crate) motion_levels: u32,
    /// DAG mode: the cuts whose clusters are all resident, finest first.
    pub(crate) cached: &'a [CutRow],
    /// DAG mode: the finer cuts built once their streamed pages are resident, finest first.
    pub(crate) fine: &'a [CutRow],
}

/// A cut of a DAG mesh: its threshold, and its row of the cooked sets and cut table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CutRow {
    pub(crate) threshold: f32,
    pub(crate) row: u32,
    pub(crate) key: CutKey,
}

impl CutRow {
    pub(crate) fn unbuilt(self) -> RtCutGpu {
        RtCutGpu {
            error: self.threshold,
            row: self.row,
            clusters: self.key.count,
            hash: self.key.hash,
            ..bytemuck::Zeroable::zeroed()
        }
    }
}

/// The finer and the cached cuts of a DAG mesh with cut table `table`
/// ([`MeshHeader::cut_rows`]). A mesh whose pages stream caches only cuts at or above its
/// pinned cut, whose clusters sit in its pinned pages, and builds the finer ones when `fine`
/// allows it. Each family holds at most [`DAG_CUTS`].
pub(crate) fn cut_rows(
    table: &[f32],
    keys: &[CutKey],
    streams: bool,
    fine: bool,
) -> (Vec<CutRow>, Vec<CutRow>) {
    let (&pinned_cut, thresholds) = table.split_first().expect("a DAG mesh has a pinned cut");
    let all = thresholds.iter().zip(1..).map(|(&threshold, row)| CutRow {
        threshold,
        row,
        key: Default::default(),
    });
    if !streams {
        return (Vec::new(), all.take(DAG_CUTS).collect());
    }
    let finer = all
        .clone()
        .filter(|c| fine && c.threshold < pinned_cut)
        .zip(keys)
        .map(|(c, &key)| CutRow { key, ..c })
        .take(DAG_CUTS);
    let pinned = CutRow {
        threshold: pinned_cut,
        row: 0,
        key: Default::default(),
    };
    let coarser = all.filter(|c| c.threshold > pinned_cut).take(DAG_CUTS - 1);
    (
        finer.collect(),
        std::iter::once(pinned).chain(coarser).collect(),
    )
}

/// A mesh's animated parts: from the lowest part whose clusters have `ANIMATED_PART`, by the
/// cooked [`Part::sections`] of every page, to the last of the part table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Animated {
    pub(crate) first: u32,
    pub(crate) count: u32,
}

impl Animated {
    fn of(parts: &[Part]) -> Self {
        let first = parts.iter().position(|p| p.sections != 0);
        let first = first.unwrap_or(parts.len());
        Self {
            first: first as u32,
            count: (parts.len() - first) as u32,
        }
    }

    pub(crate) fn index(self, c: &ClusterInfo) -> Option<u32> {
        let animated = c.flags & Cluster::ANIMATED_PART != 0 && u32::from(c.part) >= self.first;
        animated.then(|| u32::from(c.part) - self.first)
    }
}

/// The animated parts each part level of a mesh moves together: those whose joints move with
/// the same joint there.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PartGroups {
    /// Per level its first group, then the group count.
    pub(crate) levels: Vec<u32>,
    /// Per group, its animated parts, ascending.
    pub(crate) members: Vec<Vec<u32>>,
    /// Per level and animated part, its group among the level's.
    pub(crate) group_of: Vec<u32>,
}

impl PartGroups {
    /// The groups of `m`'s animated parts, or None where no part level merges any.
    fn of(m: &MeshInput<'_>, animated: Animated) -> Option<Self> {
        let joints = m.survivors.len().checked_div(m.motion_levels as usize)?;
        if joints == 0 {
            return None;
        }
        let parts = &m.parts[animated.first as usize..];
        let mut out = Self::default();
        let mut group_of = vec![u32::MAX; joints];
        for row in m.survivors.chunks(joints) {
            out.levels.push(out.members.len() as u32);
            let first = out.members.len();
            for (j, p) in parts.iter().enumerate() {
                let joint = usize::from(row[usize::from(p.joint)]);
                if group_of[joint] == u32::MAX {
                    group_of[joint] = out.members.len() as u32;
                    out.members.push(Vec::new());
                }
                out.members[group_of[joint] as usize].push(j as u32);
                out.group_of.push(group_of[joint] - first as u32);
            }
            for g in &out.members[first..] {
                group_of[usize::from(row[usize::from(parts[g[0] as usize].joint)])] = u32::MAX;
            }
        }
        out.levels.push(out.members.len() as u32);
        let merges = out.members.iter().any(|g| g.len() > 1);
        merges.then_some(out)
    }

    /// Each group's record: its parts' union bounds and sections, from their `records`.
    fn records(&self, records: &[PartGpu]) -> Vec<PartGroupGpu> {
        self.members
            .iter()
            .map(|g| {
                let mut r = PartGroupGpu {
                    bounds_min: [f32::INFINITY; 3],
                    sections: 0,
                    bounds_max: [f32::NEG_INFINITY; 3],
                    part: g[0],
                };
                for &j in g {
                    let p = &records[j as usize];
                    for a in 0..3 {
                        r.bounds_min[a] = r.bounds_min[a].min(p.bounds_min[a]);
                        r.bounds_max[a] = r.bounds_max[a].max(p.bounds_max[a]);
                    }
                    r.sections |= p.sections;
                }
                r
            })
            .collect()
    }
}

/// A cluster of a cached cut as its section-mask BLAS take it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RtCluster {
    clas: u64,
    section: u16,
    animated: bool,
}

/// The clusters of a cached cut.
#[derive(Clone, Debug, Default)]
pub(crate) struct RtClusters(Vec<RtCluster>);

impl RtClusters {
    fn of(members: &[CutMember]) -> Self {
        Self(
            members
                .iter()
                .map(|m| RtCluster {
                    clas: m.clas,
                    section: m.section,
                    animated: m.part.is_some(),
                })
                .collect(),
        )
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// The CLAS of those `mask` leaves, for the cut's rest slot, and of those of them on no
    /// animated part, for its body slot: None without animated part clusters, when the slot
    /// repeats the rest one.
    fn lists(&self, mask: u16) -> [Option<Vec<u64>>; 2] {
        let shown = |body: bool| {
            self.0
                .iter()
                .filter(|c| c.section >= 16 || mask >> c.section & 1 == 0)
                .filter(|c| !(body && c.animated))
                .map(|c| c.clas)
                .collect()
        };
        let parted = self.0.iter().any(|c| c.animated);
        [Some(shown(false)), parted.then(|| shown(true))]
    }
}

/// What a mesh keeps for its section-mask BLAS: the clusters of each cut.
#[derive(Clone, Debug, Default)]
pub(crate) struct MeshRt {
    /// Per cut, finest first; empty for a finer cut, whose [`FineCut`] holds them.
    pub(crate) cuts: Vec<RtClusters>,
}

impl MeshRt {
    /// Per table slot (rest of each cut, then body of each cut): the clusters left by
    /// `mask`, or None where the slot repeats the rest slot of its cut.
    fn mask_lists(&self, mask: u16) -> Vec<Option<Vec<u64>>> {
        let (mut rest, body): (Vec<_>, Vec<_>) =
            (self.cuts.iter()).map(|cut| cut.lists(mask).into()).unzip();
        rest.extend(body);
        rest
    }
}

/// A mesh's traced cuts and animated parts: their records' place in the mount's tables.
#[derive(Clone, Debug, Default)]
pub(crate) struct MeshCuts {
    pub(crate) table: GpuPtr<RtCutGpu>,
    pub(crate) count: u32,
    pub(crate) parts: GpuPtr<PartGpu>,
    /// `MeshGpu::part_groups` and `MeshGpu::level_groups`.
    pub(crate) groups: GpuPtr<PartGroupGpu>,
    pub(crate) level_groups: GpuPtr<u32>,
    pub(crate) animated: Animated,
    /// The sections of every animated part.
    pub(crate) animated_sections: u32,
    /// The finer cuts at the start of the table.
    pub(crate) fine: u32,
    pub(crate) rt: MeshRt,
    /// By mesh cluster of [`MeshInput::clusters`]: its CLAS, 0 where none is built.
    pub(crate) clas: Vec<u64>,
}

/// The acceleration structures of a mount, kept alive while it is resident.
#[derive(Default)]
pub(crate) struct MountAccel {
    blocks: Vec<Allocation<u8>>,
    /// The skin tables of the mount's skinned meshes.
    pub(crate) skins: Vec<Allocation<u8>>,
    micromaps: Vec<(Micromap, Allocation<u8>)>,
    cuts: Option<Allocation<RtCutGpu>>,
    part_blas: Option<Allocation<u64>>,
    parts: Option<Allocation<PartGpu>>,
    groups: Option<(Allocation<PartGroupGpu>, Allocation<u32>)>,
}

/// What mounts on the loading side share with the render thread: the kernels, the batch
/// limits and the resident cluster table. A mount takes its pinned pages' ids on the loading
/// side and the render thread frees them with the mount; the render thread takes a streamed
/// page's when its load starts and frees them once it is evicted, and an edit's own pages'.
pub(crate) struct AccelShared {
    pub(crate) kernels: AccelKernels,
    pub(crate) limits: AccelLimits,
    /// [`RendererDesc::cell_log2`](crate::RendererDesc::cell_log2), which instance pages must have.
    pub(crate) cell_log2: u32,
    pub(crate) clusters: ClusterTable,
}

/// The resident cluster table entries of a mesh's clusters; their CLAS once built.
pub(crate) fn cluster_refs(m: &MeshInput<'_>) -> Vec<ClusterRef> {
    m.clusters
        .iter()
        .zip(0..)
        .map(|(c, mesh_cluster)| ClusterRef {
            // SAFETY: the page is resident in the mount's block.
            page: unsafe { GpuPtr::from_address(GpuAddress(m.pages[c.page as usize])) },
            local: c.local,
            mesh_cluster,
            clas: 0,
        })
        .collect()
}

/// The order-free hash the traversal gives a set of mesh clusters.
pub(super) fn cut_hash(clusters: &[u32]) -> [u32; 2] {
    clusters.iter().copied().collect::<CutKey>().hash
}

/// The mesh clusters among `clusters` (by mesh cluster index) of the cut at threshold `t`.
fn cut_clusters(clusters: &[ClusterInfo], t: f32, merge: f32) -> Vec<u32> {
    (0..clusters.len() as u32)
        .filter(|&i| clusters[i as usize].in_cut(t, merge))
        .collect()
}

/// A cut a mesh caches: its clusters, the largest error among them and its row of the
/// cooked sets.
pub(crate) struct Cut {
    pub(crate) error: f32,
    pub(crate) clusters: Vec<u32>,
    pub(crate) row: u32,
}

/// A cluster of a cut as its BLAS take it: its CLAS, its section and, on an animated part, that
/// part's index among the mesh's animated parts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CutMember {
    pub(crate) clas: u64,
    pub(crate) section: u16,
    pub(crate) part: Option<u32>,
}

/// The clusters of each cut a mesh caches, finest first. Discrete meshes cache their levels,
/// DAG meshes [`MeshInput::cached`]. Copies whose traversed cut equals one trace it, as do
/// distant copies and posed ones.
pub(crate) fn cuts(m: &MeshInput<'_>) -> Vec<Cut> {
    if !m.levels.is_empty() {
        return m
            .levels
            .iter()
            .zip(0..)
            .map(|(&(error, first, count), row)| Cut {
                error,
                clusters: (first..first + count).collect(),
                row,
            })
            .collect();
    }
    let merge = m.header.merge_error;
    let mut out: Vec<Cut> = Vec::new();
    for c in m.cached {
        let selected = cut_clusters(m.clusters, c.threshold, merge);
        let error = selected
            .iter()
            .map(|&i| m.clusters[i as usize].self_error)
            .fold(0.0, f32::max);
        if selected.is_empty() || out.last().is_some_and(|l| l.clusters == selected) {
            continue;
        }
        out.push(Cut {
            error,
            clusters: selected,
            row: c.row,
        });
    }
    out
}

/// The queue acceleration structure builds outside a frame run on.
fn build_queue(device: &Device) -> QueueKind {
    [QueueKind::Loading, QueueKind::Render]
        .into_iter()
        .find(|&q| device.queue(q).is_some())
        .expect("the render queue always exists")
}

/// Records the build of the micromap of the page at `page`; none when its region is empty.
fn page_micromap(
    step: &mut Step<'_>,
    page: u64,
    region: &PageMicromap,
) -> Result<Option<(Micromap, Allocation<u8>)>> {
    let usage = region.usage();
    if usage.is_empty() {
        return Ok(None);
    }
    let at = GpuAddress(page + u64::from(region.offset));
    let desc = MicromapDesc {
        flags: RtasFlags::FAST_TRACE,
        usage: &usage,
        data: at,
        // SAFETY: the entries start the page's micromap region.
        triangles: unsafe { GpuPtr::<MicromapTriangle>::from_address(at) },
    };
    let device = step.device;
    let sizes = device.micromap_sizes(&desc);
    let block = device.gpu_malloc_with_priority::<u8>(
        MemoryKind::DeviceLocal,
        MemoryPriority::High,
        sizes.result_max,
        "micromap",
    )?;
    let micromap = device.create_micromap(sizes.result_max, &block, 0)?;
    let scratch = step.block(MemoryKind::DeviceLocal, sizes.scratch, "omm scratch")?;
    step.list()?
        .build_micromap(&desc, &micromap, scratch.address());
    Ok(Some((micromap, block)))
}

/// Per page, its micromap and storage if it has one, and the point the last build signals;
/// none when no page has a micromap.
type PageMicromaps = (
    Vec<Option<(Micromap, Allocation<u8>)>>,
    Option<TimelinePoint>,
);

/// Builds the micromap of each page with a micromap region on the loading queue after `wait`,
/// at most `per_submit` a submit.
pub(crate) fn page_micromaps(
    device: &Device,
    pages: &[(u64, Option<PageMicromap>)],
    per_submit: u32,
    wait: Option<TimelinePoint>,
) -> Result<PageMicromaps> {
    let caps = device.caps();
    let mut out: Vec<Option<(Micromap, Allocation<u8>)>> = pages.iter().map(|_| None).collect();
    if !(caps.omm && caps.cluster.omm_in_clusters) {
        return Ok((out, None));
    }
    let mut step = Step::new(device, build_queue(device), wait);
    let mut built = 0;
    let mut point = None;
    for (o, (page, region)) in out.iter_mut().zip(pages) {
        let Some(region) = region else { continue };
        *o = page_micromap(&mut step, *page, region)?;
        if o.is_none() {
            continue;
        }
        built += 1;
        if built % per_submit.max(1) == 0 {
            point = Some(step.submit()?);
        }
    }
    if step.list.is_some() {
        point = Some(step.submit()?);
    }
    Ok((out, point))
}

/// One list on the loading queue, the memory it reads and the point to wait first.
struct Step<'d> {
    device: &'d Device,
    kind: QueueKind,
    /// The CLAS pool whose CLAS its lists read.
    reads: Option<&'d ClasPool>,
    list: Option<CommandList<'d>>,
    keep: Vec<Allocation<u8>>,
    /// The last submitted list's memory, which the next list may still read (a move reads
    /// the implicit build's results); dropped when that next list is submitted.
    previous: Vec<Allocation<u8>>,
    wait: Vec<TimelinePoint>,
}

impl<'d> Step<'d> {
    fn new(device: &'d Device, kind: QueueKind, wait: Option<TimelinePoint>) -> Self {
        Self {
            device,
            kind,
            reads: None,
            list: None,
            keep: Vec::new(),
            previous: Vec::new(),
            wait: wait.into_iter().collect(),
        }
    }

    /// The open list, opening one if none is.
    fn list(&mut self) -> Result<&mut CommandList<'d>> {
        if self.list.is_none() {
            let queue = self.device.queue(self.kind).expect("loading queue");
            let mut list = queue.command_list()?;
            list.barrier(Stages::ALL, Stages::ALL, Hazards::ACCEL_STRUCT);
            self.list = Some(list);
        }
        Ok(self.list.as_mut().expect("opened above"))
    }

    fn block(&mut self, kind: MemoryKind, bytes: u64, name: &str) -> Result<GpuPtr<u8>> {
        let a = self.device.gpu_malloc::<u8>(kind, bytes.max(16), name)?;
        let gpu = a.gpu();
        self.keep.push(a);
        Ok(gpu)
    }

    fn upload<T: bytemuck::Pod>(&mut self, values: &[T], name: &str) -> Result<GpuPtr<T>> {
        let bytes = size_of_val(values) as u64;
        let mut a = self
            .device
            .gpu_malloc::<u8>(MemoryKind::Upload, bytes.max(16), name)?;
        a.as_mut_slice().expect("upload is mapped")[..bytes as usize]
            .copy_from_slice(bytemuck::cast_slice(values));
        let gpu = a.gpu().cast();
        self.keep.push(a);
        Ok(gpu)
    }

    fn dispatch(&mut self, p: &ComputePipeline, root: &AccelRoot, groups: u32) -> Result<()> {
        let root = self.upload(std::slice::from_ref(root), "accel root")?;
        let list = self.list()?;
        list.dispatch(p, root, [groups.max(1), 1, 1]);
        list.barrier(
            Stages::COMPUTE,
            Stages::COMPUTE | Stages::AS_BUILD,
            Hazards::empty(),
        );
        Ok(())
    }

    /// Submits the open list; the next use opens another.
    fn submit(&mut self) -> Result<TimelinePoint> {
        let list = self.list.take().expect("open list");
        let queue = self.device.queue(self.kind).expect("loading queue");
        let mut wait = std::mem::take(&mut self.wait);
        let point = match self.reads {
            Some(pool) => pool.read(self.device, |bind| {
                wait.extend(bind);
                Ok(queue.submit(vec![list], &wait)?)
            })?,
            None => queue.submit(vec![list], &wait)?,
        };
        self.previous = std::mem::take(&mut self.keep);
        Ok(point)
    }

    /// Submits the open list and completes once it has run.
    async fn submit_and_wait(&mut self) -> Result<()> {
        let point = self.submit()?;
        completion(self.device, point).await
    }
}

struct Implicit {
    addresses: GpuPtr<u64>,
    count: GpuPtr<u32>,
    sizes: Allocation<u32>,
}

/// Moves one batch into a block of exactly its aligned size for each consecutive run of
/// `runs` results, which `keep` takes in their order, and returns the new addresses.
fn pack(
    step: &mut Step<'_>,
    kind: MoveKind,
    align: u64,
    built: Implicit,
    runs: &[usize],
    keep: &mut Vec<Allocation<u8>>,
) -> Result<Vec<u64>> {
    let sizes = built.sizes.as_slice().expect("readback is mapped");
    let mut dst = Vec::with_capacity(sizes.len());
    let mut total = 0u64;
    for &n in runs {
        let first = dst.len();
        let mut bytes = 0u64;
        for &s in &sizes[first..first + n] {
            dst.push(bytes);
            bytes += u64::from(s).next_multiple_of(align);
        }
        let block = step.device.gpu_malloc_with_priority::<u8>(
            MemoryKind::DeviceLocal,
            MemoryPriority::High,
            bytes.max(align),
            "cluster AS",
        )?;
        for d in &mut dst[first..] {
            *d += block.gpu().address().0;
        }
        keep.push(block);
        total += bytes;
    }
    assert_eq!(dst.len(), sizes.len(), "every result is in a run");
    // The implicit output already holds one source address per move record.
    assert_eq!(
        step.device.rtas_args_stride(RtasOp::Move),
        size_of::<u64>() as u32
    );
    let n = sizes.len() as u32;
    let dst_addresses = step.upload(&dst, "move destinations")?;
    let desc = RtasOpDesc {
        op: RtasOp::Move,
        mode: RtasMode::Explicit,
        flags: RtasFlags::empty(),
        vertex_format: ClusterVertexFormat::F32x3,
        limits: RtasLimits::Move(MoveLimits {
            max_args: n,
            max_bytes: total,
            kind,
            no_overlap: true,
        }),
    };
    let sizes = step.device.rtas_sizes(&desc);
    let scratch = step.block(MemoryKind::DeviceLocal, sizes.scratch, "move scratch")?;
    step.list()?.rtas_execute(
        &desc,
        &RtasIo {
            args: built.addresses.address(),
            count: built.count,
            dst_implicit: GpuAddress(0),
            dst_addresses,
            dst_sizes: GpuPtr::NULL,
            scratch: scratch.address(),
            src: GpuAddress(0),
        },
    );
    Ok(dst)
}

/// Runs one implicit cluster op and reads back only the sizes needed to pack its results.
async fn implicit(
    step: &mut Step<'_>,
    desc: &RtasOpDesc,
    n: u32,
    write: impl FnOnce(&mut Step<'_>, GpuPtr<u8>, GpuPtr<u32>) -> Result<()>,
) -> Result<Implicit> {
    let d = step.device;
    let stride = u64::from(d.rtas_args_stride(desc.op));
    let records = step.block(MemoryKind::DeviceLocal, stride * u64::from(n), "records")?;
    let count = step
        .block(MemoryKind::DeviceLocal, 4, "record count")?
        .cast::<u32>();
    write(step, records, count)?;
    let sizes = d.rtas_sizes(desc);
    let dst = step.block(
        MemoryKind::DeviceLocal,
        sizes.result_max,
        "implicit results",
    )?;
    let scratch = step.block(MemoryKind::DeviceLocal, sizes.scratch, "build scratch")?;
    let addresses = step
        .block(MemoryKind::DeviceLocal, 8 * u64::from(n), "addresses")?
        .cast::<u64>();
    let built = d.gpu_malloc::<u32>(MemoryKind::Readback, u64::from(n), "built sizes")?;
    step.list()?.rtas_execute(
        desc,
        &RtasIo {
            args: records.address(),
            count,
            dst_implicit: dst.address(),
            dst_addresses: addresses,
            dst_sizes: built.gpu(),
            scratch: scratch.address(),
            src: GpuAddress(0),
        },
    );
    step.list()?
        .barrier(Stages::AS_BUILD, Stages::HOST, Hazards::empty());
    step.submit_and_wait().await?;
    Ok(Implicit {
        addresses,
        count,
        sizes: built,
    })
}

/// What [`build`] made.
pub(crate) struct Built {
    pub(crate) accel: MountAccel,
    /// By mesh.
    pub(crate) cuts: Vec<MeshCuts>,
    /// By mesh: the cluster template of each cluster of a skinned mesh; empty otherwise.
    pub(crate) templates: Vec<Vec<u64>>,
    /// The point the last move signals; none when nothing was built.
    pub(crate) point: Option<TimelinePoint>,
}

/// Builds the micromaps, CLAS and cut BLAS of `meshes` on the loading queue after `wait`.
pub(crate) async fn build(
    device: &Device,
    k: &AccelKernels,
    limits: AccelLimits,
    meshes: &[MeshInput<'_>],
    wait: Option<TimelinePoint>,
) -> Result<Built> {
    let caps = device.caps();
    let mut accel = MountAccel::default();
    let supported = caps.cluster.max_tris > 0 && caps.cluster.max_partitions > 0;
    if !supported || meshes.iter().all(|m| m.clusters.is_empty()) {
        return Ok(Built {
            accel,
            cuts: meshes
                .iter()
                .map(|m| MeshCuts {
                    animated: Animated::of(m.parts),
                    ..MeshCuts::default()
                })
                .collect(),
            templates: vec![Vec::new(); meshes.len()],
            point: None,
        });
    }
    let mut step = Step::new(device, build_queue(device), wait);

    // Micromaps, one per page with a micromap region, at most `limits.micromaps` a submit.
    let omm = caps.omm && caps.cluster.omm_in_clusters;
    let mut micromap_of: Vec<Vec<u64>> = meshes.iter().map(|m| vec![0; m.pages.len()]).collect();
    if omm {
        let mut built = 0;
        for (mi, m) in meshes.iter().enumerate() {
            for (p, region) in m.micromaps.iter().enumerate() {
                let Some(region) = region else { continue };
                let Some((micromap, block)) = page_micromap(&mut step, m.pages[p], region)? else {
                    continue;
                };
                micromap_of[mi][p] = micromap.address().0;
                accel.micromaps.push((micromap, block));
                built += 1;
                if built % limits.micromaps.max(1) == 0 {
                    step.submit()?;
                }
            }
        }
        // The CLAS builds below read the micromaps; a new list's opening barrier covers those
        // already submitted.
        if built % limits.micromaps.max(1) != 0 {
            step.list()?
                .barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
        }
    }

    // CLAS: clusters without micromaps first, then those with, in batches of at most
    // `limits.clas_triangles` triangles.
    let mut clas: Vec<Vec<u64>> = meshes.iter().map(|m| vec![0; m.clusters.len()]).collect();
    for with_omm in [false, true] {
        let mut members: Vec<(usize, usize)> = Vec::new();
        for (mi, m) in meshes.iter().enumerate() {
            for (ci, c) in m.clusters.iter().enumerate() {
                if c.tri_count == 0 {
                    continue;
                }
                let uses = omm
                    && c.micromap
                    && !m.non_opaque[c.section as usize]
                    && micromap_of[mi][c.page as usize] != 0;
                if uses == with_omm {
                    members.push((mi, ci));
                }
            }
        }
        for batch in batches(&tri_counts(meshes, &members), limits.clas_triangles) {
            build_clas(
                &mut step,
                k,
                meshes,
                &micromap_of,
                &members[batch],
                ClusterBuild::Clas { omm: with_omm },
                &mut clas,
                &mut accel.blocks,
            )
            .await?;
        }
    }

    // A template per cluster of each skinned mesh, which its skinned copies instantiate.
    let skinned = |m: &MeshInput<'_>| m.header.attributes & MeshHeader::SKIN != 0;
    let mut templates: Vec<Vec<u64>> = meshes
        .iter()
        .map(|m| vec![0; if skinned(m) { m.clusters.len() } else { 0 }])
        .collect();
    let members: Vec<(usize, usize)> = meshes
        .iter()
        .enumerate()
        .filter(|(_, m)| skinned(m))
        .flat_map(|(mi, m)| (0..m.clusters.len()).map(move |ci| (mi, ci)))
        .collect();
    for batch in batches(&tri_counts(meshes, &members), limits.clas_triangles) {
        build_clas(
            &mut step,
            k,
            meshes,
            &micromap_of,
            &members[batch],
            ClusterBuild::Template,
            &mut templates,
            &mut accel.blocks,
        )
        .await?;
    }

    // One cluster BLAS per cut over the moved CLAS.
    let mut jobs = BlasJobs::default();
    let mut plans = Vec::new();
    let mut per_mesh = Vec::with_capacity(meshes.len());
    let mut rt_cuts: Vec<Vec<RtClusters>> = Vec::with_capacity(meshes.len());
    let groups: Vec<Option<PartGroups>> = meshes
        .iter()
        .map(|m| PartGroups::of(m, Animated::of(m.parts)))
        .collect();
    for (mi, m) in meshes.iter().enumerate() {
        let animated = Animated::of(m.parts);
        let cs = cuts(m);
        per_mesh.push((cs.len() as u32, animated));
        let mut rt = Vec::with_capacity(cs.len());
        for cut in cs {
            let members: Vec<CutMember> = cut
                .clusters
                .iter()
                .map(|&c| {
                    let info = &m.clusters[c as usize];
                    CutMember {
                        clas: clas[mi][c as usize],
                        section: info.section,
                        part: animated.index(info),
                    }
                })
                .collect();
            rt.push(RtClusters::of(&members));
            plans.push(jobs.plan_cut(cut, &members, animated.count, groups[mi].as_ref()));
        }
        rt_cuts.push(rt);
    }
    let all = [jobs.jobs.len()];
    let blas = jobs.build(&mut step, k, &all, &mut accel.blocks).await?;

    let part_rows: usize = plans
        .iter()
        .filter_map(|p| p.parts.as_ref().map(Vec::len))
        .sum();
    let group_rows: usize = plans
        .iter()
        .filter_map(|p| p.groups.as_ref().map(Vec::len))
        .sum();
    let mut part_blas = device.gpu_malloc::<u64>(
        MemoryKind::Upload,
        (part_rows + group_rows).max(1) as u64,
        "part BLAS",
    )?;
    let at = |j: &Option<usize>| j.map_or_default(|j| blas[j]);
    let mut row = 0;
    let mut table_of = |jobs: &Option<Vec<Option<usize>>>| match jobs {
        None => GpuPtr::NULL,
        Some(jobs) => {
            let out =
                &mut part_blas.as_mut_slice().expect("upload is mapped")[row..row + jobs.len()];
            for (o, j) in out.iter_mut().zip(jobs) {
                *o = at(j);
            }
            row += jobs.len();
            part_blas.gpu().offset((row - jobs.len()) as u64)
        }
    };
    let mut records: Vec<RtCutGpu> = Vec::with_capacity(plans.len());
    let mut remaining = plans.iter();
    for (m, &(count, _)) in meshes.iter().zip(&per_mesh) {
        records.extend(m.fine.iter().copied().map(CutRow::unbuilt));
        for p in remaining.by_ref().take(count as usize) {
            let parts = table_of(&p.parts);
            let groups = table_of(&p.groups);
            records.push(p.record(&blas, parts, groups));
        }
    }
    let mut table = device.gpu_malloc::<RtCutGpu>(
        MemoryKind::Upload,
        records.len().max(1) as u64,
        "mesh cuts",
    )?;
    table.as_mut_slice().expect("upload is mapped")[..records.len()].copy_from_slice(&records);

    let per_part: Vec<Vec<PartGpu>> = meshes
        .iter()
        .zip(&per_mesh)
        .map(|(m, &(_, animated))| part_records(m, animated))
        .collect();
    let part_records: Vec<PartGpu> = per_part.iter().flatten().copied().collect();
    let mut parts = device.gpu_malloc::<PartGpu>(
        MemoryKind::Upload,
        part_records.len().max(1) as u64,
        "animated parts",
    )?;
    parts.as_mut_slice().expect("upload is mapped")[..part_records.len()]
        .copy_from_slice(&part_records);
    let group_records: Vec<Vec<PartGroupGpu>> = groups
        .iter()
        .zip(&per_part)
        .map(|(g, parts)| g.as_ref().map_or_default(|g| g.records(parts)))
        .collect();
    let level_words: Vec<Vec<u32>> = groups
        .iter()
        .map(|g| {
            g.as_ref()
                .map_or_default(|g| [&g.levels[..], &g.group_of].concat())
        })
        .collect();
    let mut group_table = device.gpu_malloc::<PartGroupGpu>(
        MemoryKind::Upload,
        group_records.iter().map(Vec::len).sum::<usize>().max(1) as u64,
        "part groups",
    )?;
    let mut level_table = device.gpu_malloc::<u32>(
        MemoryKind::Upload,
        level_words.iter().map(Vec::len).sum::<usize>().max(1) as u64,
        "part level groups",
    )?;
    let mut group_at = Vec::with_capacity(meshes.len());
    let (mut g, mut l) = (0, 0);
    for (records, words) in group_records.iter().zip(&level_words) {
        group_table.as_mut_slice().expect("upload is mapped")[g..g + records.len()]
            .copy_from_slice(records);
        level_table.as_mut_slice().expect("upload is mapped")[l..l + words.len()]
            .copy_from_slice(words);
        group_at.push(if records.is_empty() {
            (GpuPtr::NULL, GpuPtr::NULL)
        } else {
            (
                group_table.gpu().offset(g as u64),
                level_table.gpu().offset(l as u64),
            )
        });
        g += records.len();
        l += words.len();
    }
    // Everything fallible comes before the last submit, so a failed build leaves its moves
    // unsubmitted.
    let point = step.submit()?;

    let mut first = 0u64;
    let mut first_part = 0u64;
    let cuts = meshes
        .iter()
        .zip(clas)
        .zip(rt_cuts)
        .zip(&per_mesh)
        .zip(&per_part)
        .zip(group_at)
        .map(
            |(((((m, clas), rt), &(count, animated)), parts_of), (groups, level_groups))| {
                let fine = m.fine.len() as u32;
                let c = MeshCuts {
                    table: table.gpu().offset(first),
                    count: fine + count,
                    parts: parts.gpu().offset(first_part),
                    groups,
                    level_groups,
                    animated,
                    animated_sections: parts_of.iter().fold(0, |s, p| s | p.sections),
                    fine,
                    rt: MeshRt {
                        cuts: std::iter::repeat_n(RtClusters::default(), fine as usize)
                            .chain(rt)
                            .collect(),
                    },
                    clas,
                };
                first += u64::from(fine + count);
                first_part += u64::from(animated.count);
                c
            },
        )
        .collect();
    accel.cuts = Some(table);
    accel.part_blas = Some(part_blas);
    accel.parts = Some(parts);
    accel.groups = Some((group_table, level_table));
    Ok(Built {
        accel,
        cuts,
        templates,
        point: Some(point),
    })
}

/// The cluster BLAS of a build: each one's run of CLAS addresses.
#[derive(Default)]
struct BlasJobs {
    jobs: Vec<(usize, u32)>,
    lists: Vec<u64>,
}

impl BlasJobs {
    fn add(&mut self, clas: impl IntoIterator<Item = u64>) -> usize {
        let first = self.lists.len();
        self.lists.extend(clas);
        self.jobs.push((first, (self.lists.len() - first) as u32));
        self.jobs.len() - 1
    }

    /// The BLAS of a cut whose clusters are `members`: over all of them; with animated part
    /// clusters also over its body (when not empty), one per animated part of `parts` with
    /// clusters in it, and one per part group of `groups` with clusters in it, which a group
    /// of one part shares with the part.
    fn plan_cut(
        &mut self,
        cut: Cut,
        members: &[CutMember],
        parts: u32,
        groups: Option<&PartGroups>,
    ) -> CutPlan {
        let Cut {
            error,
            clusters,
            row,
        } = cut;
        let rest = self.add(members.iter().map(|m| m.clas));
        let mut lists = vec![Vec::new(); parts as usize];
        let mut body = Vec::new();
        for m in members {
            match m.part {
                Some(j) => lists[j as usize].push(m.clas),
                None => body.push(m.clas),
            }
        }
        let parted = lists.iter().any(|p| !p.is_empty());
        let (body, parts, groups) = if parted {
            let body = (!body.is_empty()).then(|| self.add(body));
            let jobs: Vec<Option<usize>> = lists
                .iter()
                .map(|p| (!p.is_empty()).then(|| self.add(p.iter().copied())))
                .collect();
            let groups = groups.map(|g| {
                g.members
                    .iter()
                    .map(|m| match m[..] {
                        [j] => jobs[j as usize],
                        _ => {
                            let clas: Vec<u64> = m
                                .iter()
                                .flat_map(|&j| &lists[j as usize])
                                .copied()
                                .collect();
                            (!clas.is_empty()).then(|| self.add(clas))
                        }
                    })
                    .collect()
            });
            (body, Some(jobs), groups)
        } else {
            (Some(rest), None, None)
        };
        CutPlan {
            error,
            clusters,
            row,
            rest,
            body,
            parts,
            groups,
        }
    }

    /// The implicit build of every BLAS.
    fn desc(&self) -> RtasOpDesc {
        RtasOpDesc {
            op: RtasOp::BuildClusterBlas,
            mode: RtasMode::Implicit,
            flags: RtasFlags::FAST_TRACE,
            vertex_format: ClusterVertexFormat::F32x3,
            limits: RtasLimits::Blas(BlasLimits {
                max_args: self.jobs.len() as u32,
                max_clas_per_blas: self.jobs.iter().map(|j| j.1).max().unwrap_or(1),
                max_total_clas: self.lists.len() as u32,
            }),
        }
    }

    /// The `records` kernel's jobs, with the CLAS lists at `lists`.
    fn address_jobs(&self, lists: GpuAddress) -> impl Iterator<Item = AddressJob> {
        self.jobs.iter().map(move |&(first, count)| AddressJob {
            address: lists.0 + 8 * first as u64,
            count,
            _pad: 0,
        })
    }

    /// Builds every BLAS, moved into a block of exactly their size for each consecutive run of
    /// `runs` jobs, which `keep` takes; returns their addresses.
    async fn build(
        &self,
        step: &mut Step<'_>,
        k: &AccelKernels,
        runs: &[usize],
        keep: &mut Vec<Allocation<u8>>,
    ) -> Result<Vec<u64>> {
        let address_list = step.upload(&self.lists, "BLAS CLAS addresses")?;
        let blas_jobs: Vec<AddressJob> = self.address_jobs(address_list.address()).collect();
        let n = blas_jobs.len() as u32;
        let built = implicit(step, &self.desc(), n, |step, records, count| {
            let root = AccelRoot {
                addresses: step.upload(&blas_jobs, "BLAS jobs")?,
                records,
                record_count: count,
                count: n,
                ..bytemuck::Zeroable::zeroed()
            };
            step.dispatch(&k.records, &root, n.div_ceil(64))
        })
        .await?;
        let align = u64::from(step.device.caps().cluster.align_blas);
        pack(step, MoveKind::ClusterBlas, align, built, runs, keep)
    }
}

/// A finer cached cut of a streaming mesh: the memory of its BLAS, those of section masks
/// among them, and of the table of its parts' BLAS, and what its section-mask BLAS build from.
pub(crate) struct FineCut {
    pub(crate) blocks: Vec<Arc<Allocation<u8>>>,
    _parts: Option<Allocation<u64>>,
    pub(crate) clusters: RtClusters,
}

/// What a finer cut builds from.
pub(crate) struct FineSource {
    pub(crate) cut: Cut,
    pub(crate) members: Vec<CutMember>,
    /// The mesh's animated parts.
    pub(crate) parts: u32,
}

/// Builds the BLAS of `cuts`, some of whose clusters are CLAS of `clas`, on the loading queue.
/// Returns each one's table record and memory, and the point the build signals.
pub(crate) async fn build_fine_cuts(
    device: &Device,
    k: &AccelKernels,
    clas: Option<&ClasPool>,
    cuts: Vec<FineSource>,
) -> Result<(Vec<(RtCutGpu, Box<FineCut>)>, TimelinePoint)> {
    let mut step = Step::new(device, build_queue(device), None);
    step.reads = clas;
    let mut jobs = BlasJobs::default();
    let (mut plans, mut runs) = (
        Vec::with_capacity(cuts.len()),
        Vec::with_capacity(cuts.len()),
    );
    for c in cuts {
        let first = jobs.jobs.len();
        let clusters = RtClusters::of(&c.members);
        plans.push((jobs.plan_cut(c.cut, &c.members, c.parts, None), clusters));
        runs.push(jobs.jobs.len() - first);
    }
    let mut blocks = Vec::with_capacity(runs.len());
    let blas = jobs.build(&mut step, k, &runs, &mut blocks).await?;
    // Everything fallible comes before the submit, so failed cuts have no build in flight.
    let mut built = Vec::with_capacity(plans.len());
    for ((p, clusters), block) in plans.into_iter().zip(blocks) {
        let mut part_table = None;
        let parts = match &p.parts {
            None => GpuPtr::NULL,
            Some(parts) => {
                let mut a = device.gpu_malloc::<u64>(
                    MemoryKind::Upload,
                    parts.len() as u64,
                    "part BLAS",
                )?;
                let out = a.as_mut_slice().expect("upload is mapped");
                for (o, &j) in out.iter_mut().zip(parts) {
                    *o = j.map_or_default(|j| blas[j]);
                }
                let gpu = a.gpu();
                part_table = Some(a);
                gpu
            }
        };
        let cut = FineCut {
            blocks: vec![Arc::new(block)],
            _parts: part_table,
            clusters,
        };
        built.push((p.record(&blas, parts, GpuPtr::NULL), Box::new(cut)));
    }
    Ok((built, step.submit()?))
}

/// One traced cut's BLAS jobs.
struct CutPlan {
    error: f32,
    clusters: Vec<u32>,
    row: u32,
    rest: usize,
    /// None: an empty body.
    body: Option<usize>,
    /// Per animated part, None where it has no clusters; None without animated part clusters.
    parts: Option<Vec<Option<usize>>>,
    /// Per part group, likewise; None without part groups or animated part clusters.
    groups: Option<Vec<Option<usize>>>,
}

impl CutPlan {
    /// Its table record over the built `blas`, with its parts' and part groups' BLAS tables at
    /// `parts` and `groups`.
    fn record(&self, blas: &[u64], parts: GpuPtr<u64>, groups: GpuPtr<u64>) -> RtCutGpu {
        RtCutGpu {
            blas: blas[self.rest],
            error: self.error,
            clusters: self.clusters.len() as u32,
            body: self.body.map_or_default(|j| blas[j]),
            parts,
            groups,
            hash: cut_hash(&self.clusters),
            row: self.row,
            _pad: 0,
        }
    }
}

/// Each animated part's rest bounds and the sections its clusters use.
fn part_records(m: &MeshInput<'_>, animated: Animated) -> Vec<PartGpu> {
    m.parts[animated.first as usize..]
        .iter()
        .map(|p| PartGpu {
            bounds_min: p.bounds.min,
            sections: p.sections,
            bounds_max: p.bounds.max,
            joint: u32::from(p.joint),
        })
        .collect()
}

/// The BLAS of one (mesh, section mask): a block of their implicit results and the table
/// `MaskGpu::blas` points at.
pub(crate) struct MaskBlas {
    pub(crate) table: Allocation<u64>,
    /// Shared by the masks of one build; none when every slot is empty.
    _block: Option<Arc<Allocation<u8>>>,
}

/// The BLAS of section masks to build, and the mask table slots each one's address goes to.
#[derive(Default)]
struct MaskJobs {
    blas: BlasJobs,
    slots: Vec<Vec<GpuPtr<u64>>>,
}

impl MaskJobs {
    fn add(&mut self, clas: Vec<u64>, slots: Vec<GpuPtr<u64>>) {
        self.blas.add(clas);
        self.slots.push(slots);
    }

    /// Records on `list` one implicit build of the jobs and the copies of their addresses into
    /// their slots. Returns the block they are in, none without jobs; `keep` takes the build's
    /// scratch, to free once the list has run.
    fn build(
        self,
        device: &Device,
        k: &AccelKernels,
        window: &UploadWindow,
        list: &mut CommandList<'_>,
        keep: &mut Vec<Allocation<u8>>,
    ) -> Result<Option<Arc<Allocation<u8>>>> {
        let Self { blas, slots } = self;
        let n = slots.len() as u32;
        if n == 0 {
            return Ok(None);
        }
        let dl = MemoryKind::DeviceLocal;
        let (src, out) = window.slice::<u64>(device, blas.lists.len() as u32)?;
        out.copy_from_slice(&blas.lists);
        let (job_src, job_out) = window.slice::<AddressJob>(device, n)?;
        for (o, job) in job_out.iter_mut().zip(blas.address_jobs(src.address())) {
            *o = job;
        }
        let desc = blas.desc();
        let sizes = device.rtas_sizes(&desc);
        let stride = u64::from(device.rtas_args_stride(RtasOp::BuildClusterBlas));
        let (records, _) = window.slice::<u8>(device, (stride * u64::from(n)) as u32)?;
        let (count, _) = window.slice::<u32>(device, 1)?;
        let (addresses, _) = window.slice::<u64>(device, n)?;
        let (built, _) = window.slice::<u32>(device, n)?;
        let scratch = device.gpu_malloc::<u8>(dl, sizes.scratch.max(16), "mask BLAS scratch")?;
        let scratch_at = scratch.gpu().address();
        let block = Arc::new(device.gpu_malloc_with_priority::<u8>(
            dl,
            MemoryPriority::High,
            sizes.result_max.max(16),
            "mask BLAS block",
        )?);
        let root = AccelRoot {
            addresses: job_src,
            records,
            record_count: count,
            count: n,
            ..bytemuck::Zeroable::zeroed()
        };
        let root = window.put_root(device, &root)?;
        keep.push(scratch);
        list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&k.records, root, [n.div_ceil(64), 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        list.rtas_execute(
            &desc,
            &RtasIo {
                args: records.address(),
                count,
                dst_implicit: block.gpu().address(),
                dst_addresses: addresses,
                dst_sizes: built,
                scratch: scratch_at,
                src: GpuAddress(0),
            },
        );
        list.barrier(Stages::AS_BUILD, Stages::TRANSFER, Hazards::empty());
        for (j, slots) in (0..).zip(slots) {
            for slot in slots {
                list.copy(slot.cast(), addresses.offset(j).cast(), 8);
            }
        }
        Ok(Some(block))
    }
}

/// Records on `list` the BLAS of each `(mesh, mask)` over the clusters the mask leaves of the
/// mesh's pinned cuts, one implicit build for all, and the copies of their addresses into each
/// table, whose finer cuts' slots stay 0 for [`build_fine_masks`]; `keep` takes the build's
/// scratch, to free once the list has run.
pub(crate) fn build_masks(
    device: &Device,
    k: &AccelKernels,
    window: &UploadWindow,
    list: &mut CommandList<'_>,
    masks: &[(&MeshRt, u16)],
    keep: &mut Vec<Allocation<u8>>,
) -> Result<Vec<MaskBlas>> {
    let dl = MemoryKind::DeviceLocal;
    let mut jobs = MaskJobs::default();
    let mut tables = Vec::with_capacity(masks.len());
    for &(rt, mask) in masks {
        let table = device.gpu_malloc::<u64>(dl, 2 * rt.cuts.len().max(1) as u64, "mask BLAS")?;
        for (clusters, filled) in mask_slots(rt.mask_lists(mask)) {
            let slots = filled.into_iter().map(|s| table.gpu().offset(u64::from(s)));
            jobs.add(clusters, slots.collect());
        }
        tables.push(table);
    }
    let longest = tables.iter().map(Allocation::size).max().unwrap_or(8);
    let (zeros, out) = window.slice::<u64>(device, (longest / 8) as u32)?;
    out.fill(0);
    for t in &tables {
        list.copy(t.gpu().cast(), zeros.cast(), t.size());
    }
    let block = jobs.build(device, k, window, list, keep)?;
    list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
    Ok(tables
        .into_iter()
        .map(|table| MaskBlas {
            table,
            _block: block.clone(),
        })
        .collect())
}

/// A finer cut's part of a section mask's table.
pub(crate) struct FineMask<'a> {
    pub(crate) cut: &'a FineCut,
    pub(crate) mask: u16,
    /// The table slots of its rest and its body BLAS.
    pub(crate) slots: [GpuPtr<u64>; 2],
}

/// As [`build_masks`], of finer cuts, into tables earlier frames may read. Returns the block
/// the BLAS are in, none when every slot is empty.
pub(crate) fn build_fine_masks(
    device: &Device,
    k: &AccelKernels,
    window: &UploadWindow,
    list: &mut CommandList<'_>,
    masks: &[FineMask<'_>],
    keep: &mut Vec<Allocation<u8>>,
) -> Result<Option<Arc<Allocation<u8>>>> {
    let mut jobs = MaskJobs::default();
    let zero = window.put(device, &0u64)?;
    list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
    for m in masks {
        // A slot that stays empty holds what the last build of its cut left there.
        for slot in m.slots {
            list.copy(slot.cast(), zero.cast(), 8);
        }
        for (clusters, filled) in mask_slots(m.cut.clusters.lists(m.mask).into()) {
            let slots = filled.into_iter().map(|s| m.slots[s as usize]);
            jobs.add(clusters, slots.collect());
        }
    }
    let block = jobs.build(device, k, window, list, keep)?;
    list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
    Ok(block)
}

/// The non-empty cluster lists of a mask's table slots and the slots each fills: a slot
/// that repeats its cut's rest slot takes the rest slot's BLAS.
fn mask_slots(lists: Vec<Option<Vec<u64>>>) -> Vec<(Vec<u64>, Vec<u32>)> {
    let cuts = lists.len() / 2;
    let mut out: Vec<(Vec<u64>, Vec<u32>)> = Vec::new();
    let mut rest_job = vec![None; cuts];
    for (slot, l) in lists.into_iter().enumerate() {
        match l {
            Some(l) if !l.is_empty() => {
                if slot < cuts {
                    rest_job[slot] = Some(out.len());
                }
                out.push((l, vec![slot as u32]));
            }
            Some(_) => {}
            None => {
                if let Some(j) = rest_job[slot - cuts] {
                    out[j].1.push(slot as u32);
                }
            }
        }
    }
    out
}

/// Consecutive runs of clusters of triangle counts `tris`, at most `BATCH_CLUSTERS` clusters
/// and `triangles` triangles each (a larger cluster alone).
pub(crate) fn batches(tris: &[u32], triangles: u32) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < tris.len() {
        let mut end = start;
        let mut sum = 0;
        while end < tris.len() && end - start < BATCH_CLUSTERS {
            if end > start && sum + tris[end] > triangles {
                break;
            }
            sum += tris[end];
            end += 1;
        }
        out.push(start..end);
        start = end;
    }
    out
}

/// What one batch of [`build_clas`] builds.
#[derive(Clone, Copy)]
pub(crate) enum ClusterBuild {
    /// CLAS, with micromaps when `omm`.
    Clas { omm: bool },
    /// Cluster templates, without micromaps.
    Template,
}

/// One cluster of a CLAS or template build.
pub(crate) struct ClasSource<'a> {
    /// The resident address of its page.
    pub(crate) page: u64,
    /// Its page's micromap, or 0.
    pub(crate) micromap: u64,
    pub(crate) cluster: &'a ClusterInfo,
    pub(crate) cluster_id: u32,
    pub(crate) step: f32,
    pub(crate) truncate_bits: u32,
    pub(crate) non_opaque: bool,
}

/// The `clas` kernel's jobs and the implicit build of one batch.
pub(crate) struct ClasBatch {
    pub(crate) jobs: Vec<ClasJob>,
    pub(crate) desc: RtasOpDesc,
    pub(crate) vertices: u32,
    pub(crate) triangles: u32,
}

pub(crate) fn clas_batch<'a>(
    sources: impl Iterator<Item = ClasSource<'a>>,
    build: ClusterBuild,
) -> ClasBatch {
    let with_omm = matches!(build, ClusterBuild::Clas { omm: true });
    let template = matches!(build, ClusterBuild::Template);
    let mut jobs = Vec::new();
    let (mut vertices, mut triangles) = (0u32, 0u32);
    let (mut max_tris, mut max_verts, mut min_truncate) = (1, 1, u32::MAX);
    // A cluster's geometry index is its section.
    let mut max_section = 0;
    for s in sources {
        let c = s.cluster;
        let mut flags = 0;
        if s.non_opaque {
            flags |= CLAS_NON_OPAQUE;
        }
        if with_omm {
            flags |= CLAS_MICROMAP;
        }
        if template {
            flags |= CLAS_TEMPLATE;
        }
        jobs.push(ClasJob {
            // SAFETY: the page stays resident while its CLAS build runs.
            page: unsafe { GpuPtr::from_address(GpuAddress(s.page)) },
            micromap: s.micromap,
            local: c.local,
            cluster_id: s.cluster_id,
            vertex_first: vertices,
            triangle_first: triangles,
            step: s.step,
            truncate_bits: s.truncate_bits,
            flags,
            _pad: 0,
        });
        vertices += c.vertex_count;
        triangles += c.tri_count;
        max_tris = max_tris.max(c.tri_count);
        max_verts = max_verts.max(c.vertex_count);
        max_section = max_section.max(u32::from(c.section));
        min_truncate = min_truncate.min(s.truncate_bits);
    }
    let mut flags = RtasFlags::FAST_TRACE | RtasFlags::ALLOW_DATA_ACCESS;
    if with_omm {
        flags |= RtasFlags::ALLOW_OMM;
    }
    let desc = RtasOpDesc {
        op: if template {
            RtasOp::BuildTemplates
        } else {
            RtasOp::BuildClas
        },
        mode: RtasMode::Implicit,
        flags,
        vertex_format: ClusterVertexFormat::F32x3,
        limits: RtasLimits::Cluster(ClusterLimits {
            max_args: jobs.len() as u32,
            max_tris_per_cluster: max_tris,
            max_verts_per_cluster: max_verts,
            max_total_tris: triangles,
            max_total_verts: vertices,
            max_geometry_index: max_section,
            max_geometries_per_cluster: 1,
            min_truncate_bits: min_truncate,
        }),
    };
    ClasBatch {
        jobs,
        desc,
        vertices,
        triangles,
    }
}

fn tri_counts(meshes: &[MeshInput<'_>], members: &[(usize, usize)]) -> Vec<u32> {
    members
        .iter()
        .map(|&(mi, ci)| meshes[mi].clusters[ci].tri_count)
        .collect()
}

/// One CLAS or template batch: build, read the sizes back and move into a block of its own.
#[allow(clippy::too_many_arguments)]
async fn build_clas(
    step: &mut Step<'_>,
    k: &AccelKernels,
    meshes: &[MeshInput<'_>],
    micromaps: &[Vec<u64>],
    batch: &[(usize, usize)],
    build: ClusterBuild,
    clas: &mut [Vec<u64>],
    keep: &mut Vec<Allocation<u8>>,
) -> Result<()> {
    let caps = step.device.caps();
    let template = matches!(build, ClusterBuild::Template);
    let sources = batch.iter().map(|&(mi, ci)| {
        let m = &meshes[mi];
        let c = &m.clusters[ci];
        ClasSource {
            page: m.pages[c.page as usize],
            micromap: micromaps[mi][c.page as usize],
            cluster: c,
            cluster_id: m.cluster_base + ci as u32,
            step: m.header.step(),
            // Skinned positions are off the position grid, so templates keep every bit.
            truncate_bits: if template {
                0
            } else {
                u32::from(m.header.clas_truncate_bits)
            },
            non_opaque: m.non_opaque[c.section as usize],
        }
    });
    let ClasBatch {
        jobs,
        desc,
        vertices,
        triangles,
    } = clas_batch(sources, build);
    let n = jobs.len() as u32;
    let built = implicit(step, &desc, n, |step, records, count| {
        let root = AccelRoot {
            clas: step.upload(&jobs, "CLAS jobs")?,
            records,
            record_count: count,
            vertices: step
                .block(
                    MemoryKind::DeviceLocal,
                    12 * u64::from(vertices),
                    "positions",
                )?
                .cast(),
            triangle_flags: step
                .block(MemoryKind::DeviceLocal, 4 * u64::from(triangles), "flags")?
                .cast(),
            omm_indices: step
                .block(MemoryKind::DeviceLocal, 4 * u64::from(triangles), "omm")?
                .cast(),
            bounds: step
                .block(
                    MemoryKind::DeviceLocal,
                    if template { 32 * u64::from(n) } else { 16 },
                    "template bounds",
                )?
                .cast(),
            count: n,
            ..bytemuck::Zeroable::zeroed()
        };
        step.dispatch(&k.clas, &root, n)
    })
    .await?;
    let (kind, align) = if template {
        (MoveKind::Template, caps.cluster.align_template)
    } else {
        (MoveKind::Clas, caps.cluster.align_clas)
    };
    let all = [built.sizes.as_slice().expect("readback is mapped").len()];
    let moved = pack(step, kind, u64::from(align), built, &all, keep)?;
    for (&(mi, ci), a) in batch.iter().zip(moved) {
        clas[mi][ci] = a;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cut_keeps_the_row_of_its_threshold() {
        for table in [[0.5, 0.0, 0.25, 1.0, 4.0], [0.0, 0.0, 0.25, 1.0, 4.0]] {
            for streams in [false, true] {
                let (fine, cached) = cut_rows(&table, &[CutKey::default(); 2], streams, true);
                for c in fine.iter().chain(&cached) {
                    assert_eq!(table[c.row as usize], c.threshold);
                }
                assert_eq!(cached[0].row, u32::from(!streams));
            }
        }
    }
}
