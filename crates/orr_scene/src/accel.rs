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

use std::collections::BTreeMap;
use std::hash::BuildHasher;
use std::sync::Arc;

use orr_gpu::{
    Allocation, BlasLimits, ClusterLimits, ClusterVertexFormat, CommandList, ComputePipeline,
    Device, GpuAddress, GpuPtr, Hazards, KernelSet, MemoryKind, MemoryPriority, Micromap,
    MicromapDesc, MicromapTriangle, MicromapUsage, MoveKind, MoveLimits, OmmFormat, QueueKind,
    RtasFlags, RtasIo, RtasLimits, RtasMode, RtasOp, RtasOpDesc, ShaderStage, SpecData, Stages,
    TimelinePoint,
};
use orr_pack::instance::{hides, section_bit};
use orr_pack::mesh::{Cluster, CutKey, Element, MeshHeader, Part, ShapeRef, in_cut};
use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::clas_pool::ClasPool;
use crate::clusters::ClusterTable;
use crate::loading::completion;
use crate::memory::UploadWindow;
use crate::shaders::accel::{self, AccelRoot, AddressJob, ClasJob};
use crate::shares::scene_malloc;
use crate::{ClusterRef, PartGpu, PartGroupGpu, Result, RtCutGpu};

/// `ClasJob.flags` (`accel.slang`).
const CLAS_MICROMAP: u32 = 1;
const CLAS_NON_OPAQUE: u32 = 2;

const CLAS_TEMPLATE: u32 = 4;
/// Cuts a DAG mesh caches, at most.
const DAG_CUTS: usize = 12;
/// Clusters in one CLAS batch, and in one BLAS batch of finer cuts, at most; a larger cut is a
/// batch alone. The CLAS kernel runs a workgroup for each, and a device may run no more than this
/// along an axis.
pub(crate) const BATCH_CLUSTERS: usize = 65_535;
/// CLAS that one build of a mount's cluster BLAS covers at most; a larger BLAS is a build alone. The
/// memory a build works in, and its results until they are packed, grow with them.
const BATCH_BLAS_CLAS: u32 = 1 << 14;

/// The loading side's acceleration-structure kernels.
pub(crate) struct AccelKernels {
    pub(crate) clas: ComputePipeline,
    pub(crate) records: ComputePipeline,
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
    pub(crate) edit_rest: ComputePipeline,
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
            edit_rest: pipeline(&crate::shaders::edit::MODULE, "rest")?,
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
    /// A card cluster's card set, among its mesh's.
    pub(crate) card_set: u16,
    pub(crate) self_error: f32,
    parent_error: f32,
    /// m a skinned vertex may move from its rest position.
    pub(crate) deformation_bound: f32,
    /// `Cluster::from_group`.
    pub(crate) from_group: u32,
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
            card_set: c.card_set,
            self_error: c.self_error,
            parent_error: c.parent_error,
            deformation_bound: half::f16::from_bits(c.deformation_bound).to_f32(),
            from_group: c.from_group,
        }
    }

    /// Its part's index among its mesh's animated parts, which start at part `first`; None off
    /// them.
    pub(crate) fn animated_part(&self, first: u32) -> Option<u32> {
        let animated = self.flags & Cluster::ANIMATED_PART != 0 && u32::from(self.part) >= first;
        animated.then(|| u32::from(self.part) - first)
    }

    /// Whether it is in the cut at threshold `t` of a mesh whose merged stage serves from
    /// `merge`.
    pub(crate) fn in_cut(&self, t: f32, merge: f32) -> bool {
        in_cut(self.self_error, self.parent_error, self.flags, t, merge)
    }
}

/// A page's micromap region: its offset in the page and its 4-state entries per subdivision
/// level.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PageMicromap {
    pub(crate) offset: u32,
    pub(crate) usage: [u32; 13],
}

impl PageMicromap {
    /// The region of page header `h`, none without entries.
    pub(crate) fn of(h: &orr_pack::mesh::PageHeader) -> Option<Self> {
        (h.omm_offset < h.len && h.omm_usage.iter().any(|&n| n > 0)).then_some(Self {
            offset: h.omm_offset,
            usage: h.omm_usage,
        })
    }

    /// The micromap build's usage counts.
    pub(crate) fn usage(&self) -> Vec<MicromapUsage> {
        usage_of(self.usage, OmmFormat::FourState)
    }
}

/// A micromap build's usage counts: `usage` entries of `format` per subdivision level.
fn usage_of(usage: [u32; 13], format: OmmFormat) -> Vec<MicromapUsage> {
    (0..13u32)
        .zip(usage)
        .filter(|&(_, n)| n > 0)
        .map(|(level, count)| MicromapUsage {
            count,
            level,
            format,
        })
        .collect()
}

/// A mounted card set (orr_pack::cards) as the build sees it: where its region is resident, a
/// 256-byte aligned address, and its 2-state entries per subdivision level.
pub(crate) struct CardSetInput {
    pub(crate) region: u64,
    pub(crate) usage: [u32; 13],
}

/// The micromap a cluster's CLAS takes: its card set's for a card cluster, of the mesh's card
/// sets' micromaps `card_sets`, else its page's `page`; 0 for none.
pub(crate) fn cluster_micromap(c: &ClusterInfo, page: u64, card_sets: &[u64]) -> u64 {
    if c.flags & Cluster::CARDS != 0 {
        card_sets[usize::from(c.card_set)]
    } else {
        page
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
    /// Per entry of [`MeshHeader::card_sets`], the mount's card set it is.
    pub(crate) card_sets: &'a [u32],
    /// Discrete levels, finest first: error and mesh cluster range. Empty in DAG mode.
    pub(crate) levels: &'a [(f32, u32, u32)],
    /// Sections whose every triangle is non-opaque, with no micromap: linked coverage, dielectric
    /// and presence.
    pub(crate) non_opaque: &'a [bool],
    /// The cluster id of mesh cluster 0; the rest of `clusters` take the ids that follow.
    pub(crate) cluster_base: u32,
    /// The mesh's part table.
    pub(crate) parts: &'a [Part],
    /// [`MeshHeader::shapes`].
    pub(crate) shapes: &'a [ShapeRef],
    /// [`MeshHeader::shape_sections`].
    pub(crate) shape_sections: &'a [u32],
    /// [`MeshHeader::elements`].
    pub(crate) elements: &'a [Element],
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
/// cooked [`Part::sections`] of every page, or that moves an element, to the last of the part
/// table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Animated {
    pub(crate) first: u32,
    pub(crate) count: u32,
    /// Some animated part has clusters of its own, beside those only elements move.
    pub(crate) clustered: bool,
}

impl Animated {
    fn of(parts: &[Part], elements: &[Element]) -> Self {
        let clustered = parts.iter().position(|p| p.sections != 0);
        let moved = elements
            .iter()
            .filter(|e| e.part != Element::BODY)
            .map(|e| e.part as usize)
            .min();
        let first = clustered
            .into_iter()
            .chain(moved)
            .min()
            .unwrap_or(parts.len());
        Self {
            first: first as u32,
            count: (parts.len() - first) as u32,
            clustered: clustered.is_some(),
        }
    }

    pub(crate) fn index(self, c: &ClusterInfo) -> Option<u32> {
        c.animated_part(self.first)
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

    /// The CLAS of each BLAS of the cut under `mask` and which of the slots `whole` and `body` take
    /// its address.
    fn lists<S>(&self, mask: u16, whole: S, body: S) -> Vec<(Vec<u64>, Vec<S>)> {
        let clusters = (self.0.iter()).map(|c| (c.clas, c.section, c.animated.then_some(())));
        CutSplit::of(clusters, mask).lists(whole, body, |()| None)
    }
}

/// The clusters `C` a section mask leaves of a cut, by the BLAS that hold them, `P` naming an
/// animated part.
pub(crate) struct CutSplit<C, P> {
    whole: Vec<C>,
    /// Those on no animated part; None where the whole has none on one either.
    body: Option<Vec<C>>,
    /// Those of each animated part that has any.
    parts: BTreeMap<P, Vec<C>>,
}

impl<C: Copy, P: Ord> CutSplit<C, P> {
    /// Splits `clusters`, each with its section and the animated part it is on, under `mask`.
    pub(crate) fn of(clusters: impl Iterator<Item = (C, u16, Option<P>)>, mask: u16) -> Self {
        let (mut whole, mut body, mut parts) = (Vec::new(), Vec::new(), BTreeMap::new());
        for (c, _, part) in clusters.filter(|c| !hides(mask, usize::from(c.1))) {
            whole.push(c);
            match part {
                Some(p) => parts.entry(p).or_insert_with(Vec::new).push(c),
                None => body.push(c),
            }
        }
        Self {
            whole,
            body: (!parts.is_empty()).then_some(body),
            parts,
        }
    }

    /// Each BLAS with the slots that take its address: `whole`, `body`, which the whole's fills too
    /// where the body is the whole, and those `part` names. Slots without clusters are left out.
    pub(crate) fn lists<S>(
        self,
        whole: S,
        body: S,
        part: impl Fn(P) -> Option<S>,
    ) -> Vec<(Vec<C>, Vec<S>)> {
        let mut out = match self.body {
            Some(b) => vec![(self.whole, vec![whole]), (b, vec![body])],
            None => vec![(self.whole, vec![whole, body])],
        };
        out.extend((self.parts.into_iter()).filter_map(|(p, c)| Some((c, vec![part(p)?]))));
        out.retain(|(c, _)| !c.is_empty());
        out
    }
}

/// What a mesh keeps for its section-mask BLAS: the clusters of each cut.
#[derive(Clone, Debug, Default)]
pub(crate) struct MeshRt {
    /// Per cut, finest first; empty for a finer cut, whose [`FineCut`] holds them.
    pub(crate) cuts: Vec<RtClusters>,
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
pub(crate) fn build_queue(device: &Device) -> QueueKind {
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
    region_micromap(step, page + u64::from(region.offset), &region.usage())
}

/// Records the build of the micromap whose entries, with the `usage` counts, start the region at
/// `at`, from which their data offsets count; none without entries.
fn region_micromap(
    step: &mut Step<'_>,
    at: u64,
    usage: &[MicromapUsage],
) -> Result<Option<(Micromap, Allocation<u8>)>> {
    if usage.is_empty() {
        return Ok(None);
    }
    let at = GpuAddress(at);
    let desc = MicromapDesc {
        flags: RtasFlags::FAST_TRACE,
        usage,
        data: at,
        // SAFETY: the entries start the micromap region, a page's or a card set's.
        triangles: unsafe { GpuPtr::<MicromapTriangle>::from_address(at) },
    };
    let device = step.device;
    let sizes = device.micromap_sizes(&desc);
    let block = scene_malloc::<u8>(device, MemoryPriority::High, sizes.result_max, "micromap")?;
    let micromap = device.create_micromap(sizes.result_max, &block, 0)?;
    let scratch = step.block(MemoryKind::DeviceLocal, sizes.scratch, "omm scratch")?;
    let list = step.list()?;
    list.label("micromaps");
    list.build_micromap(&desc, &micromap, scratch.address());
    Ok(Some((micromap, block)))
}

/// Per page, its micromap and storage if it has one, and the points the builds signal.
type PageMicromaps = (Vec<Option<(Micromap, Allocation<u8>)>>, Vec<TimelinePoint>);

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
        return Ok((out, Vec::new()));
    }
    let mut step = Step::new(device, build_queue(device), wait);
    let mut built = 0;
    for (o, (page, region)) in out.iter_mut().zip(pages) {
        let Some(region) = region else { continue };
        *o = page_micromap(&mut step, *page, region)?;
        if o.is_none() {
            continue;
        }
        built += 1;
        if built % per_submit.max(1) == 0 {
            step.submit()?;
        }
    }
    if step.list.is_some() {
        step.submit()?;
    }
    Ok((out, step.submitted))
}

/// One list on the loading queue, the memory it reads and the point to wait first.
pub(crate) struct Step<'d> {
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
    /// What the lists submitted since the last [`Self::submit_and_wait`] signal.
    submitted: Vec<TimelinePoint>,
}

impl<'d> Step<'d> {
    pub(crate) fn new(device: &'d Device, kind: QueueKind, wait: Option<TimelinePoint>) -> Self {
        Self {
            device,
            kind,
            reads: None,
            list: None,
            keep: Vec::new(),
            previous: Vec::new(),
            wait: wait.into_iter().collect(),
            submitted: Vec::new(),
        }
    }

    /// The open list, opening one if none is.
    pub(crate) fn list(&mut self) -> Result<&mut CommandList<'d>> {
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
    pub(crate) fn submit(&mut self) -> Result<TimelinePoint> {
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
        self.submitted.push(point);
        Ok(point)
    }

    /// Submits the open list and completes once it has run. Fails when it, or a list submitted
    /// before it, did not run whole.
    pub(crate) async fn submit_and_wait(&mut self) -> Result<()> {
        self.submit()?;
        for point in std::mem::take(&mut self.submitted) {
            completion(self.device, point).await?;
        }
        Ok(())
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
        let block = scene_malloc::<u8>(
            step.device,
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
    let list = step.list()?;
    list.label(match kind {
        MoveKind::Clas => "move clusters",
        MoveKind::Template => "move cluster templates",
        MoveKind::ClusterBlas => "move cluster BLAS",
    });
    list.rtas_execute(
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

/// Records one implicit cluster op, labeled `name`, which writes only the sizes needed to pack its
/// results, for [`Step::submit_and_wait`] to bring back.
fn implicit(
    step: &mut Step<'_>,
    name: &'static str,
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
    step.list()?.label(name);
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
    /// By mesh: the micromap of each page, 0 where it has none.
    pub(crate) micromaps: Vec<Vec<u64>>,
    /// By mesh: the micromap of each of its card sets, 0 where none is built.
    pub(crate) card_micromaps: Vec<Vec<u64>>,
    /// The point the last move signals; none when nothing was built.
    pub(crate) point: Option<TimelinePoint>,
}

/// Builds the micromaps of `card_sets`, the mount's, and the micromaps, CLAS and cut BLAS of
/// `meshes` on the loading queue after `wait`.
pub(crate) async fn build(
    device: &Device,
    k: &AccelKernels,
    limits: AccelLimits,
    card_sets: &[CardSetInput],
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
                    animated: Animated::of(m.parts, m.elements),
                    ..MeshCuts::default()
                })
                .collect(),
            templates: vec![Vec::new(); meshes.len()],
            micromaps: meshes.iter().map(|m| vec![0; m.pages.len()]).collect(),
            card_micromaps: meshes.iter().map(|m| vec![0; m.card_sets.len()]).collect(),
            point: None,
        });
    }
    let mut step = Step::new(device, build_queue(device), wait);

    // Micromaps, one per card set and one per page with a micromap region, at most
    // `limits.micromaps` a submit.
    let omm = caps.omm && caps.cluster.omm_in_clusters;
    let mut micromap_of: Vec<Vec<u64>> = meshes.iter().map(|m| vec![0; m.pages.len()]).collect();
    let mut set_micromaps = vec![0; card_sets.len()];
    if omm {
        let mut built = 0;
        for (s, set) in set_micromaps.iter_mut().zip(card_sets) {
            let usage = usage_of(set.usage, OmmFormat::TwoState);
            let Some((micromap, block)) = region_micromap(&mut step, set.region, &usage)? else {
                continue;
            };
            *s = micromap.address().0;
            accel.micromaps.push((micromap, block));
            built += 1;
            if built % limits.micromaps.max(1) == 0 {
                step.submit()?;
            }
        }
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

    let card_micromaps: Vec<Vec<u64>> = (meshes.iter())
        .map(|m| {
            m.card_sets
                .iter()
                .map(|&s| set_micromaps[s as usize])
                .collect()
        })
        .collect();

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
                let micromap =
                    cluster_micromap(c, micromap_of[mi][c.page as usize], &card_micromaps[mi]);
                let uses = omm && c.micromap && !m.non_opaque[c.section as usize] && micromap != 0;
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
                (&micromap_of, &card_micromaps),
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
            (&micromap_of, &card_micromaps),
            &members[batch],
            ClusterBuild::Template,
            &mut templates,
            &mut accel.blocks,
        )
        .await?;
    }

    // One cluster BLAS per cut over the moved CLAS.
    let mut jobs = CutJobs::default();
    let mut plans = Vec::new();
    let mut per_mesh = Vec::with_capacity(meshes.len());
    let mut rt_cuts: Vec<Vec<RtClusters>> = Vec::with_capacity(meshes.len());
    let groups: Vec<Option<PartGroups>> = meshes
        .iter()
        .map(|m| PartGroups::of(m, Animated::of(m.parts, m.elements)))
        .collect();
    for (mi, m) in meshes.iter().enumerate() {
        let animated = Animated::of(m.parts, m.elements);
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
    let blas = jobs.build(&mut step, k, &mut accel.blocks).await?;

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
    // unsubmitted. Meshes without triangles leave no list open.
    step.list()?;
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
                    animated_sections: parts_of.iter().fold(0, |s, p| s | p.sections)
                        | m.elements
                            .iter()
                            .filter(|e| e.part != Element::BODY)
                            .fold(0, |s, e| s | shape_bits(m, e.shape)),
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
        micromaps: micromap_of,
        card_micromaps,
        point: Some(point),
    })
}

/// The implicit build of a cluster BLAS over each of `counts` CLAS.
pub(crate) fn blas_desc(counts: impl Iterator<Item = u32> + Clone) -> RtasOpDesc {
    RtasOpDesc {
        op: RtasOp::BuildClusterBlas,
        mode: RtasMode::Implicit,
        flags: RtasFlags::FAST_TRACE,
        vertex_format: ClusterVertexFormat::F32x3,
        limits: RtasLimits::Blas(BlasLimits {
            max_args: counts.clone().count() as u32,
            max_clas_per_blas: counts.clone().max().unwrap_or(1),
            max_total_clas: counts.sum(),
        }),
    }
}

/// The `records` kernel's jobs of BLAS over each of `counts` CLAS, whose addresses follow one
/// another from `lists`.
pub(crate) fn address_jobs(
    lists: GpuAddress,
    counts: impl Iterator<Item = u32>,
) -> impl Iterator<Item = AddressJob> {
    counts.scan(lists.0, |at, count| {
        let address = *at;
        *at += 8 * u64::from(count);
        Some(AddressJob {
            address,
            count,
            _pad: 0,
        })
    })
}

/// The cluster BLAS of a build: each one's CLAS count and their addresses, one after another.
#[derive(Default)]
struct BlasJobs {
    counts: Vec<u32>,
    lists: Vec<u64>,
    /// By the count and the sum of the hashes of its CLAS, a BLAS and where its addresses start.
    known: FxHashMap<(usize, u64), (usize, usize)>,
}

impl BlasJobs {
    /// The job over `clas`, an earlier one where it has the same CLAS in any order.
    fn add(&mut self, clas: &[u64]) -> usize {
        let sorted = |clas: &[u64]| {
            let mut c = clas.to_vec();
            c.sort_unstable();
            c
        };
        let sum = (clas.iter()).fold(0_u64, |s, c| s.wrapping_add(FxBuildHasher.hash_one(c)));
        let new = (self.counts.len(), self.lists.len());
        let (job, at) = *self.known.entry((clas.len(), sum)).or_insert(new);
        if job < new.0 {
            let known = &self.lists[at..][..clas.len()];
            if known == clas || sorted(known) == sorted(clas) {
                return job;
            }
        }
        self.counts.push(clas.len() as u32);
        self.lists.extend_from_slice(clas);
        new.0
    }

    /// The implicit build of every BLAS.
    fn desc(&self) -> RtasOpDesc {
        blas_desc(self.counts.iter().copied())
    }

    /// The `records` kernel's jobs, with the CLAS lists at `lists`.
    fn address_jobs(&self, lists: GpuAddress) -> impl Iterator<Item = AddressJob> {
        address_jobs(lists, self.counts.iter().copied())
    }

    /// The CLAS of each BLAS.
    fn lists(&self) -> Vec<&[u64]> {
        let mut lists = &self.lists[..];
        (self.counts.iter())
            .map(|&n| lists.split_off(..n as usize).unwrap())
            .collect()
    }
}

/// The BLAS of cuts, and what each is for, which names its memory in the device's report.
#[derive(Default)]
struct CutJobs {
    blas: BlasJobs,
    uses: Vec<&'static str>,
}

impl CutJobs {
    fn add(&mut self, name: &'static str, clas: &[u64]) -> usize {
        let job = self.blas.add(clas);
        if job == self.uses.len() {
            self.uses.push(name);
        }
        job
    }

    /// The BLAS of a cut whose clusters are `members`: over all of them; with animated part
    /// clusters also over its body (when not empty), one per animated part of `parts` with
    /// clusters in it, and one per part group of `groups` with clusters in it.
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
        let split = CutSplit::of(members.iter().map(|m| (m.clas, m.section, m.part)), 0);
        // A discrete level can hold all of its geometry in its elements' shape meshes.
        let rest = (!members.is_empty()).then(|| self.add("mesh BLAS", &split.whole));
        let lists = split.parts;
        let (body, parts, groups) = if let Some(body) = split.body {
            let body = (!body.is_empty()).then(|| self.add("body BLAS", &body));
            let jobs: Vec<Option<usize>> = (0..parts)
                .map(|j| Some(self.add("part BLAS", lists.get(&j)?)))
                .collect();
            let groups = groups.map(|g| {
                g.members
                    .iter()
                    .map(|m| {
                        let clas: Vec<u64> = (m.iter().filter_map(|j| lists.get(j)))
                            .flatten()
                            .copied()
                            .collect();
                        (!clas.is_empty()).then(|| self.add("part group BLAS", &clas))
                    })
                    .collect()
            });
            (body, Some(jobs), groups)
        } else {
            (rest, None, None)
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

    /// Builds every BLAS, [`BATCH_BLAS_CLAS`] at a time, those of one use beside each other, moved into
    /// blocks of exactly their size, which `keep` takes; returns their addresses.
    async fn build(
        &self,
        step: &mut Step<'_>,
        k: &AccelKernels,
        keep: &mut Vec<Allocation<u8>>,
    ) -> Result<Vec<u64>> {
        let lists = self.blas.lists();
        let mut order: Vec<usize> = (0..lists.len()).collect();
        order.sort_by_key(|&j| self.uses[j]);
        let counts: Vec<u32> = order.iter().map(|&j| self.blas.counts[j]).collect();
        let mut blas = vec![0; lists.len()];
        for batch in batches(&counts, BATCH_BLAS_CLAS) {
            let mut built = Vec::new();
            for same in order[batch].chunk_by(|&a, &b| self.uses[a] == self.uses[b]) {
                let clas: Vec<&[u64]> = same.iter().map(|&j| lists[j]).collect();
                built.push((same, record_blas(step, k, self.uses[same[0]], &clas)?));
            }
            step.submit_and_wait().await?;
            for (same, built) in built {
                for (&j, address) in same
                    .iter()
                    .zip(pack_blas(step, built, &[same.len()], keep)?)
                {
                    blas[j] = address;
                }
            }
        }
        Ok(blas)
    }
}

/// Records the build of a cluster BLAS over each of `lists` of CLAS, labeled `name`.
fn record_blas(
    step: &mut Step<'_>,
    k: &AccelKernels,
    name: &'static str,
    lists: &[&[u64]],
) -> Result<Implicit> {
    let counts = lists.iter().map(|l| l.len() as u32);
    let desc = blas_desc(counts.clone());
    let addresses = step.upload(&lists.concat(), "BLAS CLAS addresses")?;
    let jobs: Vec<AddressJob> = address_jobs(addresses.address(), counts).collect();
    let n = jobs.len() as u32;
    implicit(step, name, &desc, n, |step, records, count| {
        let root = AccelRoot {
            addresses: step.upload(&jobs, "BLAS jobs")?,
            records,
            record_count: count,
            count: n,
            ..bytemuck::Zeroable::zeroed()
        };
        step.dispatch(&k.records, &root, n.div_ceil(64))
    })
}

/// [`pack`] of cluster BLAS.
fn pack_blas(
    step: &mut Step<'_>,
    built: Implicit,
    runs: &[usize],
    keep: &mut Vec<Allocation<u8>>,
) -> Result<Vec<u64>> {
    let align = u64::from(step.device.caps().cluster.align_blas);
    pack(step, MoveKind::ClusterBlas, align, built, runs, keep)
}

/// A finer cached cut of a streaming mesh: the memory of its BLAS and of the table of its parts'
/// BLAS, that of its BLAS under each section mask, and what those build from.
pub(crate) struct FineCut {
    _block: Allocation<u8>,
    pub(crate) masks: Vec<(u16, Arc<Allocation<u8>>)>,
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
    let mut jobs = CutJobs::default();
    let (mut plans, mut runs) = (
        Vec::with_capacity(cuts.len()),
        Vec::with_capacity(cuts.len()),
    );
    for c in cuts {
        let first = jobs.uses.len();
        let clusters = RtClusters::of(&c.members);
        plans.push((jobs.plan_cut(c.cut, &c.members, c.parts, None), clusters));
        runs.push(jobs.uses.len() - first);
        // Each cut has a block of its own.
        jobs.blas.known.clear();
    }
    let mut blocks = Vec::with_capacity(runs.len());
    let built = record_blas(&mut step, k, "fine cut BLAS", &jobs.blas.lists())?;
    step.submit_and_wait().await?;
    let blas = pack_blas(&mut step, built, &runs, &mut blocks)?;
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
            _block: block,
            masks: Vec::new(),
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
    /// None: no cluster outside its elements' shape meshes.
    rest: Option<usize>,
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
            blas: self.rest.map_or(0, |j| blas[j]),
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

/// The sections of `m` that shape `shape`'s sections show, a bit each as in
/// [`Part::sections`].
fn shape_bits(m: &MeshInput<'_>, shape: u32) -> u32 {
    m.shape_sections[m.shapes[shape as usize].sections.range()]
        .iter()
        .fold(0, |b, &o| b | section_bit(o as usize))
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
    fn add(&mut self, clas: &[u64], slots: Vec<GpuPtr<u64>>) {
        let job = self.blas.add(clas);
        match self.slots.get_mut(job) {
            Some(s) => s.extend(slots),
            None => self.slots.push(slots),
        }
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
        let block = Arc::new(scene_malloc::<u8>(
            device,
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
        let cuts = rt.cuts.len();
        for (k, cut) in rt.cuts.iter().enumerate() {
            let [whole, body] = [k, cuts + k].map(|s| table.gpu().offset(s as u64));
            for (clusters, slots) in cut.lists(mask, whole, body) {
                jobs.add(&clusters, slots);
            }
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
        let [whole, body] = m.slots;
        for (clusters, slots) in m.cut.clusters.lists(m.mask, whole, body) {
            jobs.add(&clusters, slots);
        }
    }
    let block = jobs.build(device, k, window, list, keep)?;
    list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
    Ok(block)
}

/// Consecutive runs of items of sizes `sizes`, at most `BATCH_CLUSTERS` of them and `limit` in all
/// each (a larger one alone).
pub(crate) fn batches(sizes: &[u32], limit: u32) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < sizes.len() {
        let mut end = start;
        let mut sum = 0;
        while end < sizes.len() && end - start < BATCH_CLUSTERS {
            if end > start && sum + sizes[end] > limit {
                break;
            }
            sum += sizes[end];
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
    /// Its micromap ([`cluster_micromap`]), or 0.
    pub(crate) micromap: u64,
    pub(crate) cluster: &'a ClusterInfo,
    pub(crate) cluster_id: u32,
    pub(crate) step: f32,
    pub(crate) truncate_bits: u32,
    pub(crate) non_opaque: bool,
    /// Added to its section for its geometry index: 0 but for an edit's placed element clusters.
    pub(crate) geometry_base: u32,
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
    // A cluster's geometry index is its section past its geometry base.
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
            geometry_base: s.geometry_base,
        });
        vertices += c.vertex_count;
        triangles += c.tri_count;
        max_tris = max_tris.max(c.tri_count);
        max_verts = max_verts.max(c.vertex_count);
        max_section = max_section.max(s.geometry_base + u32::from(c.section));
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
    (micromaps, card_micromaps): (&[Vec<u64>], &[Vec<u64>]),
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
            micromap: cluster_micromap(c, micromaps[mi][c.page as usize], &card_micromaps[mi]),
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
            geometry_base: 0,
        }
    });
    let ClasBatch {
        jobs,
        desc,
        vertices,
        triangles,
    } = clas_batch(sources, build);
    let n = jobs.len() as u32;
    let name = if template {
        "cluster templates"
    } else {
        "clusters"
    };
    let built = implicit(step, name, &desc, n, |step, records, count| {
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
    })?;
    step.submit_and_wait().await?;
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

    /// Parts 0 to 2 have a cluster each, and part 3 has none.
    #[test]
    fn parts_and_groups_over_the_same_clusters_share_a_blas() {
        let groups = PartGroups {
            members: vec![vec![0], vec![1, 2], vec![1, 2, 3], vec![3], vec![0, 1, 2]],
            ..PartGroups::default()
        };
        let members = [0, 1, 2].map(|part| CutMember {
            clas: 64 * (3 - u64::from(part)),
            section: 0,
            part: Some(part),
        });
        let cut = Cut {
            error: 0.0,
            clusters: vec![0, 1, 2],
            row: 0,
        };
        let mut jobs = CutJobs::default();
        let plan = jobs.plan_cut(cut, &members, 4, Some(&groups));
        assert_eq!(plan.rest, Some(0));
        assert_eq!(plan.body, None);
        assert_eq!(plan.parts, Some(vec![Some(1), Some(2), Some(3), None]));
        let shared = vec![Some(1), Some(4), Some(4), None, Some(0)];
        assert_eq!(plan.groups, Some(shared));
        assert_eq!(jobs.blas.counts, [3, 1, 1, 1, 2]);
    }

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
