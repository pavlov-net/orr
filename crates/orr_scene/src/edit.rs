//! Runtime mesh edits. An edit is a model of its own over a mesh of its own: the pages that
//! hold what it touches are per-edit copies a consumer kernel writes at the scene compute
//! point, whose clusters take cluster ids of the edit's, and every other page table entry and
//! page base follows the source mesh, whose clusters it traces under the source's ids. Edited
//! clusters stay at level 0 and their CLAS rebuild on the render queue right after the
//! scene compute point of a frame that marks the edit dirty; the edit's copies gather their
//! ray-tracing cut every frame, since cached cuts hold unedited CLAS. A skinned mesh's edit
//! rebuilds cluster templates instead, which its copies instantiate. The block of an edit's
//! pages also holds their state before the frame's kernels, which motion reads.
//!
//! An edit of a mesh with elements owns its elements' rows, which its kernels may move, and
//! private copies of the shape meshes it is asked for, which its kernels may change: other copies
//! and models keep the shared rows and shape meshes. Its copies trace each element it chose in
//! clusters of their gathered cut, the element's shape mesh's finest level placed in mesh space,
//! rebuilt with the edit's, and hold a run for the others. A copy whose run the pool refuses
//! traces its rest cut, which holds every element.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use orr_gpu::{
    Allocation, CommandList, Device, GpuAddress, GpuPtr, Hazards, MemoryKind, MemoryPriority,
    Micromap, RtasIo, RtasOp, RtasOpDesc, Stages, TimelinePoint,
};
use orr_math::Vec3;
use orr_pack::Aabb;
use orr_pack::mesh::{Cluster, Group, LOCAL_LOW_MAX, MeshHeader, PageHeader};

use crate::accel::{
    self, AccelKernels, AccelShared, ClasBatch, ClasSource, ClusterBuild, ClusterInfo, CutSplit,
    PageMicromap,
};
use crate::clusters::ClusterIds;
use crate::loading::{BlobSource, Loading, Msg, Queue, decoded, landed, read_stored};
use crate::memory::{Block, UploadWindow};
use crate::mount::{Staged, StagedCopy, page_infos, submit_copies};
use crate::producer::scratch_align;
use crate::scene::ModelId;
use crate::shaders::accel::{AccelRoot, AddressJob};
use crate::shaders::edit::{EditJob, EditRoot};
use crate::shaders::tables::NO_ELEMENT;
use crate::shares::scene_malloc;
use crate::stream::StreamedPage;
use crate::{EditGpu, EditGroupGpu, ElementGpu, Error, MaskGpu, PartGpu, Result, SkinMeshGpu};

/// Spheres an edit tests its groups against one by one; more pin the whole mesh.
pub(crate) const EDIT_SPHERES: usize = 64;

/// What [`crate::Scenes::create_edit`] edits.
#[derive(Clone, Copy, Debug)]
pub struct EditDesc<'a> {
    /// The model whose mesh the edit copies. It needs a mesh and must not be an edit itself.
    pub model: ModelId,
    /// Spheres (center xyz, radius, mesh space) around what the edit changes; `None`, or more
    /// than 64, the whole mesh. Every level 0 group meeting one is held at level 0 and handed
    /// to the consumer kernel; the rest of the mesh keeps its level of detail. A mesh cooked
    /// with discrete levels has no groups to choose from and a skinned mesh's copies take one
    /// cut: their edits hold all of level 0 and their copies draw nothing coarser. Level 0 holds
    /// a discrete mesh's own clusters, not its elements' shape meshes: its copies draw and trace
    /// its elements at their shape meshes' finest levels, placed by the edit's own element rows.
    pub touched: Option<&'a [[f32; 4]]>,
    /// A box (mesh space) the edit's triangles, edited or not and its elements' too, stay inside;
    /// `None`: the model's bounds. It culls the edit's copies, its CLAS keep the position bits
    /// every grid point in it needs, and the edit's copy of a page holds high halves where the box
    /// reaches past 16 bits from a cluster's anchor, so a kernel can move a vertex anywhere in it.
    pub bounds: Option<Aabb>,
    /// Elements of the model's mesh (indices of its `orr_pack::mesh::Element` table, which hits
    /// report as `SurfaceInput.element`) whose shape meshes the edit copies: each element of the
    /// edit that places one of those shape meshes places the edit's private copy of its finest
    /// level instead, whose groups [`EditRef::groups`] lists, and is one the edit chose, whose row
    /// its kernels may move ([`EditRef::elements`]). Other copies and models keep the shared shape
    /// mesh. A private copy's positions stay inside `bounds` once its elements'
    /// placements take them to mesh space.
    pub shapes: &'a [u32],
    /// Elements the edit expands: each places a private copy of its shape mesh's finest level of
    /// its own, listed in [`EditRef::groups`], so a kernel changes that element alone, and is one
    /// the edit chose, whose row its kernels may move; it wins over [`Self::shapes`].
    pub expanded: &'a [u32],
}

/// An edit, valid until [`crate::Scenes::destroy_edit`] or until its source's pack is
/// unmounted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EditId(pub(crate) u32);

/// A ready edit, for consumer kernels and instances.
#[derive(Clone, Copy, Debug)]
pub struct EditRef {
    /// The edit's model: its copies draw and trace the edited mesh. They are placed like
    /// the source's, with [`crate::SceneWriter::add_instances`] and its poses, or with
    /// [`crate::SceneWriter::add_skinned`] for a skinned mesh.
    pub model: ModelId,
    /// The edit's mesh: its record is `SceneRoot::meshes[mesh]`, read through the root of the
    /// frame, since the mesh table moves as it grows. `pages[group.page]` of the record of a
    /// group's mesh (`SceneRoot::meshes[group.mesh]`) is the page a kernel writes through
    /// `orr_pack.mesh`'s `store_triangle` and `store_position`, after `store_anchor` when a vertex
    /// goes below its cluster's anchor. Vertices it moves have motion from where they were the
    /// frame before.
    pub mesh: u32,
    /// The groups held at level 0, the edit's mesh's first, then those of each private shape mesh
    /// ([`EditDesc::shapes`], [`EditDesc::expanded`]), each naming its mesh. A private shape
    /// mesh's positions are in its own space, which an element's placement takes to mesh space;
    /// its pages hold high halves, so a kernel moves a vertex up to 2^24 - 1 grid steps from its
    /// cluster's anchor.
    pub groups: GpuPtr<EditGroupGpu>,
    /// The number of entries at [`Self::groups`].
    pub group_count: u32,
    /// The rows of the elements it chose ([`EditDesc::expanded`] and those of
    /// [`EditDesc::shapes`]), the edit's own: `SceneRoot::elements[elements..elements +
    /// element_count]`, row `i` of element `chosen[i]` of the mesh. A kernel moves such an element
    /// by writing its `placement` (mesh space from its shape mesh's: a turn, a uniform scale and a
    /// translation) and `scale` (that uniform scale), in a frame [`crate::Frame::edit_dirty`]
    /// admits, as it changes vertices. Every other element keeps the source's row, which nothing
    /// may write: the edit names none of them, and its copies trace them as the source's copies do.
    pub elements: u32,
    /// The number of rows at [`Self::elements`].
    pub element_count: u32,
    /// Per row at [`Self::elements`], the mesh element it places (its index of the mesh's
    /// `orr_pack::mesh::Element` table), ascending.
    pub chosen: GpuPtr<u32>,
}

/// What an edit reads of its source mesh.
pub(crate) struct EditSource {
    pub(crate) entry: u32,
    pub(crate) header: MeshHeader,
    pub(crate) groups: Arc<[Group]>,
    pub(crate) pages: Vec<StreamedPage>,
    /// Sections whose every triangle is non-opaque.
    pub(crate) non_opaque: Vec<bool>,
    /// A discrete mesh's levels, finest first: error, first mesh cluster and cluster count.
    pub(crate) levels: Vec<(f32, u32, u32)>,
}

impl EditSource {
    /// A discrete mesh's level 0: its first mesh cluster and cluster count.
    pub(crate) fn finest_level(&self) -> Option<(u32, u32)> {
        self.levels.first().map(|&(_, first, count)| (first, count))
    }
}

/// An edit's entries of the mesh page table, which a streaming source keeps in step for the
/// pages the edit has no copy of.
pub(crate) struct Mirror {
    /// Its first entry.
    pub(crate) entries: u32,
    /// By page: the edit holds a copy.
    pub(crate) own: Vec<bool>,
}

/// Whether group `g` meets one of `spheres` (mesh space), as every group does without them.
fn meets(g: &Group, spheres: Option<&[[f32; 4]]>) -> bool {
    spheres.is_none_or(|spheres| {
        spheres.iter().any(|t| {
            let s = g.simplified;
            let r = s.radius + t[3];
            Vec3::from(s.center).distance_squared(Vec3::from_slice(t)) <= r * r
        })
    })
}

/// Whether the rest cut of an edit pinned around `spheres` refines past group `g`'s
/// simplification: the cut takes level 0 where it meets them and the mesh's coarsest geometry,
/// its terminal groups, elsewhere.
fn refined(g: &Group, spheres: Option<&[[f32; 4]]>) -> bool {
    g.error.is_infinite() || (g.error > 0.0 && meets(g, spheres))
}

/// Whether cluster `c` of group `g` of a DAG mesh is in the rest cut of an edit pinned around
/// `spheres`: its group is refined and the group it simplifies from is not. Merged stage
/// clusters never are, as the edit never serves its merged stage.
pub(crate) fn rests_in(
    groups: &[Group],
    g: &Group,
    c: &ClusterInfo,
    spheres: Option<&[[f32; 4]]>,
) -> bool {
    let own = (c.from_group != Cluster::SOURCE).then(|| &groups[c.from_group as usize]);
    c.flags & Cluster::MERGED == 0
        && c.tri_count > 0
        && refined(g, spheres)
        && own.is_none_or(|f| !refined(f, spheres))
}

/// The pages an edit copies and the groups it holds at level 0: with `spheres`, every page
/// holding a group that meets one at any level, since the traversal reads each of them
/// around what is pinned, and those of its terminal groups, which its rest cut holds where
/// nothing is pinned; whole, the pages of level 0.
pub(crate) fn plan(
    groups: &[Group],
    spheres: Option<&[[f32; 4]]>,
) -> (Vec<u32>, Vec<EditGroupGpu>) {
    let meets = |g: &Group| meets(g, spheres);
    let mut pages: Vec<u32> = groups
        .iter()
        .filter(|g| match spheres {
            Some(_) => meets(g) || g.error.is_infinite(),
            None => g.depth == 0,
        })
        .map(|g| g.page)
        .collect();
    pages.sort_unstable();
    pages.dedup();
    let held = groups
        .iter()
        .filter(|g| g.depth == 0 && meets(g))
        .map(|g| EditGroupGpu {
            page: g.page,
            first_cluster: u32::from(g.first_cluster),
            cluster_count: u32::from(g.cluster_count),
            mesh: 0,
        })
        .collect();
    (pages, held)
}

/// The pages an edit of a discrete mesh copies and the groups it holds: all of level 0, the
/// mesh clusters `first..first + count`, as one group per page.
pub(crate) fn plan_level(
    pages: &[StreamedPage],
    (first, count): (u32, u32),
) -> (Vec<u32>, Vec<EditGroupGpu>) {
    let held: Vec<EditGroupGpu> = (0u32..)
        .zip(pages)
        .filter_map(|(page, p)| {
            let start = first.max(p.first);
            let end = (first + count).min(p.first + p.clusters);
            (start < end).then_some(EditGroupGpu {
                page,
                first_cluster: start - p.first,
                cluster_count: end - start,
                mesh: 0,
            })
        })
        .collect();
    (held.iter().map(|g| g.page).collect(), held)
}

/// The mesh clusters of level 0 in an edit's `own` pages, ascending.
pub(crate) fn level0_clusters(
    own: &[u32],
    pages: &[StreamedPage],
    clusters: &[Vec<ClusterInfo>],
) -> Vec<u32> {
    own.iter()
        .zip(clusters)
        .flat_map(|(&page, clusters)| {
            clusters
                .iter()
                .zip(pages[page as usize].first..)
                .filter(|(c, _)| {
                    c.self_error == 0.0 && c.tri_count > 0 && c.flags & Cluster::MERGED == 0
                })
                .map(|(_, id)| id)
        })
        .collect()
}

/// A mesh whose pages an edit copies: its source mesh, or one of its private shape meshes.
pub(crate) struct TaskMesh {
    pub(crate) source: Arc<EditSource>,
    /// The pages it copies, ascending.
    pub(crate) own: Vec<u32>,
    /// The box its positions stay inside, in its space; None for a private shape mesh, whose
    /// pages all hold high halves, since a kernel may change the placements that take the edit's
    /// box into its space.
    pub(crate) bounds: Option<Aabb>,
}

/// An edit on the loading side: its pages' reads, decodes and copies, of its source mesh's pages
/// first, then of each private shape mesh's.
pub(crate) struct EditTask {
    pub(crate) id: EditId,
    pub(crate) loading: std::sync::Weak<Loading>,
    pub(crate) source: Arc<BlobSource>,
    pub(crate) meshes: Vec<TaskMesh>,
    /// Clusters of its own pages and its placed element clusters, which each take an id.
    pub(crate) clusters: u32,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) accel: Arc<AccelShared>,
    pub(crate) done: Mutex<EditDone>,
    pub(crate) outstanding: AtomicUsize,
}

/// What the jobs of an edit have made.
#[derive(Default)]
pub(crate) struct EditDone {
    /// By own page, mesh after mesh: its resident bytes, with high halves where the edit may need
    /// them.
    pages: Vec<Vec<u8>>,
    clusters: Vec<Vec<ClusterInfo>>,
    regions: Vec<Option<PageMicromap>>,
    error: Option<Error>,
}

/// A finished edit, handed to the render thread once its copies have landed.
pub(crate) struct EditBatch {
    pub(crate) id: EditId,
    /// What its copies, its pages' micromaps and the bind of its cluster ids' entries signal.
    pub(crate) points: Vec<TimelinePoint>,
    pub(crate) result: Result<EditLoaded, Arc<Error>>,
}

impl EditBatch {
    pub(crate) fn landed(&self, device: &Device) -> bool {
        landed(device, &self.points)
    }
}

/// An edit's pages, resident in its block.
pub(crate) struct EditLoaded {
    pub(crate) block: Allocation<u8>,
    /// Bytes of the pages; their state before this frame's kernels follows them.
    pub(crate) pages_bytes: u64,
    /// By own page, mesh after mesh as [`EditTask::meshes`]: its address, clusters and micromap.
    pub(crate) addresses: Vec<u64>,
    pub(crate) clusters: Vec<Vec<ClusterInfo>>,
    pub(crate) micromaps: Vec<Option<(Micromap, Allocation<u8>)>>,
    /// Those of its own pages' clusters, page after page, then of its private shape meshes', then
    /// of its placed element clusters.
    pub(crate) ids: ClusterIds,
}

impl EditTask {
    fn end(self: &Arc<Self>) {
        if self.outstanding.fetch_sub(1, Ordering::AcqRel) == 1
            && let Some(l) = self.loading.upgrade()
        {
            l.send(Msg::EditDone(Arc::clone(self)));
        }
    }
}

/// Whether cluster `c` may need more than the low halves of its grid offsets when a kernel
/// moves its vertices anywhere in the cells `reach` of the edit's box: the kernel may lower its
/// anchor to the lowest of them first.
fn stretches(c: &Cluster, reach: &[[i64; 3]; 2]) -> bool {
    (0..3).any(|a| {
        let anchor = i64::from(c.anchor[a]);
        let lo = anchor.min(reach[0][a]);
        let hi = (anchor + i64::from(c.local_max[a])).max(reach[1][a]);
        hi - lo > i64::from(LOCAL_LOW_MAX)
    })
}

/// Starts an edit's page reads on the loading thread.
pub(crate) fn start(task: &Arc<EditTask>) {
    let _zone = orr_gpu::zone!("start edit");
    let total: usize = task.meshes.iter().map(|m| m.own.len()).sum();
    {
        let mut done = task.done.lock().unwrap();
        done.pages = vec![Vec::new(); total];
        done.clusters = vec![Vec::new(); total];
        done.regions = vec![None; total];
    }
    let archive = &task.source.archive;
    let mut i = 0;
    for (k, m) in task.meshes.iter().enumerate() {
        let s = &m.source;
        let step = f64::from(s.header.step());
        let reach = m.bounds.map(|b| {
            [
                b.min.map(|x| (f64::from(x) / step).floor() as i64),
                b.max.map(|x| (f64::from(x) / step).ceil() as i64),
            ]
        });
        let blobs = archive.blobs(&archive.entries()[s.entry as usize]);
        for &page in &m.own {
            let at = i;
            i += 1;
            let p = s.pages[page as usize];
            let Some(&b) = blobs.get(p.blob as usize) else {
                let e = orr_pack::Error::Malformed("mesh page outside its entry");
                task.done.lock().unwrap().error = Some(e.into());
                continue;
            };
            task.outstanding.fetch_add(1, Ordering::AcqRel);
            let t = Arc::clone(task);
            read_stored(
                &task.source,
                b,
                None,
                Queue::Stream,
                Box::new(move |stored| {
                    let s = &t.meshes[k].source;
                    let result = stored.and_then(|stored| {
                        decoded(&t.source.archive, &b, None, stored, |bytes| {
                            // The edit keeps the page until it stages them all, so it decodes
                            // into a buffer of its own.
                            let mut resident = vec![0; p.bytes as usize];
                            orr_pack::mesh::decode_page(bytes, &mut resident)?;
                            let view = orr_pack::mesh::PageView::new(&resident, &s.header)?;
                            if view.cluster_count() != p.clusters {
                                let e = orr_pack::Error::Malformed("edit page cluster count");
                                return Err(e.into());
                            }
                            let records: Vec<Cluster> =
                                (0..view.cluster_count()).map(|c| view.cluster(c)).collect();
                            let h: PageHeader =
                                bytemuck::pod_read_unaligned(&resident[..size_of::<PageHeader>()]);
                            let out = if !h.has_highs()
                                && reach.is_none_or(|reach| {
                                    records.iter().any(|c| stretches(c, &reach))
                                }) {
                                orr_pack::mesh::widen_page(&resident)?
                            } else {
                                resident
                            };
                            let h: PageHeader =
                                bytemuck::pod_read_unaligned(&out[..size_of::<PageHeader>()]);
                            let (clusters, region) =
                                page_infos(&h, &s.header, &records, page, &s.groups)?;
                            let mut done = t.done.lock().unwrap();
                            done.pages[at] = out;
                            done.clusters[at] = clusters;
                            done.regions[at] = region;
                            Ok(())
                        })
                    });
                    if let Err(e) = result {
                        t.done.lock().unwrap().error.get_or_insert(e);
                    }
                    t.end();
                }),
            );
        }
    }
    task.end();
}

/// Ends an edit on the loading thread: submits its copies and builds its pages' micromaps.
pub(crate) fn finish(loading: &Loading, device: &Device, task: &Arc<EditTask>) {
    let _zone = orr_gpu::zone!("finish edit");
    let done = std::mem::take(&mut *task.done.lock().unwrap());
    let EditDone {
        pages,
        clusters,
        regions,
        error,
    } = done;
    let canceled = task.cancel.load(Ordering::Relaxed);
    let staged = match error {
        Some(e) => Err(e),
        None if canceled => Err(Error::UnknownEdit(task.id)),
        None => stage(device, &pages),
    };
    let (result, points) = match staged {
        Err(e) => (Err(Arc::new(e)), Vec::new()),
        Ok((block, staging, addresses)) => {
            let pages_bytes = block.size() / 2;
            let copies = [StagedCopy::Buffer {
                src: staging,
                dst: block.gpu().address().0,
            }];
            let accel = &task.accel;
            let ids = ClusterIds::take(accel, device, task.clusters)
                .and_then(|ids| Ok((ids, accel.clusters.bind(device)?)));
            let built = ids.and_then(|(ids, bound)| {
                let copied = submit_copies(device, &copies, &[])?;
                let pages: Vec<(u64, Option<PageMicromap>)> =
                    addresses.iter().copied().zip(regions).collect();
                let most = accel.limits.micromaps;
                let (m, built) = accel::page_micromaps(device, &pages, most, copied)?;
                let points = bound.into_iter().chain(copied).chain(built).collect();
                Ok((ids, m, points))
            });
            match built {
                Ok((ids, micromaps, points)) => (
                    Ok(EditLoaded {
                        block,
                        pages_bytes,
                        addresses,
                        clusters,
                        micromaps,
                        ids,
                    }),
                    points,
                ),
                Err(e) => (Err(Arc::new(e)), Vec::new()),
            }
        }
    };
    loading.push_edit(EditBatch {
        id: task.id,
        points,
        result,
    });
}

/// The edit's block, twice the bytes of `pages` laid out 256-aligned so that their state
/// before a frame's kernels follows them, the staging holding them, and each page's address.
fn stage(device: &Device, pages: &[Vec<u8>]) -> Result<(Allocation<u8>, Staged, Vec<u64>)> {
    let mut at = 0u64;
    let places: Vec<u64> = pages
        .iter()
        .map(|p| {
            let here = at;
            at += (p.len() as u64).next_multiple_of(256);
            here
        })
        .collect();
    let bytes = at.max(16);
    let block = scene_malloc::<u8>(device, MemoryPriority::Normal, 2 * bytes, "mesh edit pages")?;
    let staging = Staged::new(device, MemoryKind::Upload, bytes)?;
    for (p, &o) in pages.iter().zip(&places) {
        staging.write(o, p);
    }
    let base = block.gpu().address().0;
    Ok((block, staging, places.iter().map(|o| base + o).collect()))
}

/// One implicit CLAS build of an edit and where its results go.
struct Build {
    batch: ClasBatch,
    jobs: Vec<EditJob>,
    /// Offset of its implicit results in the edit's CLAS block.
    at: u64,
    /// Of placed element clusters: per job, its element's row in `SceneRoot::elements`, whose
    /// placement its build reads. Empty for clusters in place, whose culling data is refit
    /// before the build.
    rows: Vec<u32>,
}

/// An edit's CLAS, or a skinned mesh's edit's templates: the clusters that rebuild when it is
/// dirty and those built once, and what their results fill.
pub(crate) struct EditClas {
    edited: Vec<Build>,
    frozen: Vec<Build>,
    /// Clusters of its private shape meshes, whose culling data is refit when it is dirty: the
    /// placed element clusters build from them.
    refit: Vec<EditJob>,
    block: Option<Allocation<u8>>,
    /// A skinned mesh's edit: its template table, by mesh cluster.
    templates: GpuPtr<u64>,
    /// Triangles one rebuild takes.
    pub(crate) triangles: u32,
    pub(crate) built: bool,
    pub(crate) rest: EditRest,
}

/// A cluster of an edit's rest cut: its cluster id, the key its gathered cuts hash it by (its mesh
/// cluster, or for a placed element cluster the mesh's cluster count past its index), the section
/// of the edit's mesh it shows and, on an animated part, that part's index among the mesh's
/// animated parts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RestCluster {
    pub(crate) id: u32,
    pub(crate) key: u32,
    pub(crate) section: u16,
    pub(crate) part: Option<u32>,
}

/// An edit's rest cut under one section mask: its BLAS, rebuilt in place whenever the edit's CLAS
/// rebuild. A mask other than 0 holds the slots its whole cut's and its body's BLAS addresses go
/// to, which its mask table entry names.
pub(crate) struct RestMask {
    pub(crate) mask: u16,
    /// Per BLAS, its cluster count and the table slots its address goes to.
    blas: Vec<(u32, Vec<GpuPtr<u64>>)>,
    /// None where the mask hides every cluster.
    memory: Option<RestMemory>,
    slots: Option<Allocation<u64>>,
    /// Its BLAS are built, or it has none.
    pub(crate) built: bool,
}

impl RestMask {
    /// The cluster count of each of its BLAS.
    fn counts(&self) -> impl Iterator<Item = u32> + Clone {
        self.blas.iter().map(|b| b.0)
    }

    /// The implicit build of its BLAS.
    fn desc(&self) -> RtasOpDesc {
        accel::blas_desc(self.counts())
    }
}

/// What the BLAS of a [`RestMask`] build in and from.
struct RestMemory {
    block: Allocation<u8>,
    /// The cluster ids of each BLAS, one BLAS after another.
    ids: Allocation<u32>,
}

/// Where the BLAS of an edit's rest cut under a mask go: its whole cut's and its body's slots,
/// and with the mask that hides nothing a table of a slot per animated part.
pub(crate) struct RestSlots {
    pub(crate) whole: GpuPtr<u64>,
    pub(crate) body: GpuPtr<u64>,
    pub(crate) parts: Option<GpuPtr<u64>>,
}

/// An edit's rest cut, its one cached cut: complete geometry at rest, which a copy traces where
/// its gathered cut is not built or its run is refused. The clusters it holds at level 0 (or, of
/// a DAG mesh pinned around spheres, there and the coarsest geometry elsewhere) and every placed
/// element cluster, under each section mask its copies take.
pub(crate) struct EditRest {
    clusters: Vec<RestCluster>,
    pub(crate) masks: Vec<RestMask>,
}

impl EditRest {
    pub(crate) fn new(clusters: Vec<RestCluster>) -> Self {
        Self {
            clusters,
            masks: Vec::new(),
        }
    }

    /// Whether it holds the BLAS of section mask `mask`.
    pub(crate) fn holds(&self, mask: u16) -> bool {
        self.masks.iter().any(|m| m.mask == mask)
    }

    /// Whether the BLAS of some mask wait for their first build.
    pub(crate) fn unbuilt(&self) -> bool {
        self.masks.iter().any(|m| !m.built)
    }

    /// Adds the BLAS of section mask `mask`, other than 0, built with the next rebuild of its
    /// edit into slots of its own.
    pub(crate) fn add_masked(&mut self, device: &Device, mask: u16) -> Result<()> {
        let mut slots = device.gpu_malloc::<u64>(MemoryKind::Upload, 2, "edit rest mask slots")?;
        // They stay 0 until the first rebuild, and where the mask hides every cluster.
        slots.as_mut_slice().expect("upload is mapped").fill(0);
        let at = slots.gpu();
        self.add(
            device,
            mask,
            RestSlots {
                whole: at,
                body: at.offset(1),
                parts: None,
            },
        )?;
        self.masks.last_mut().expect("added above").slots = Some(slots);
        Ok(())
    }

    /// Takes out every section mask other than 0 that `keep` refuses.
    pub(crate) fn release(&mut self, keep: impl Fn(u16) -> bool) -> Vec<RestMask> {
        let (kept, gone) = std::mem::take(&mut self.masks)
            .into_iter()
            .partition(|m| m.mask == 0 || keep(m.mask));
        self.masks = kept;
        gone
    }

    /// The mask table of its masks other than 0, ascending by mask.
    pub(crate) fn mask_table(&self) -> Vec<MaskGpu> {
        let mut table: Vec<MaskGpu> = (self.masks.iter())
            .filter_map(|m| {
                Some(MaskGpu {
                    mask: u32::from(m.mask),
                    _pad: 0,
                    blas: m.slots.as_ref()?.gpu(),
                })
            })
            .collect();
        table.sort_unstable_by_key(|m| m.mask);
        table
    }

    /// Adds the BLAS of `mask`, built with the next rebuild of its edit, into `slots`.
    pub(crate) fn add(&mut self, device: &Device, mask: u16, slots: RestSlots) -> Result<()> {
        let caps = device.caps();
        let traced = caps.cluster.max_tris > 0 && caps.cluster.max_partitions > 0;
        let clusters = (self.clusters.iter()).map(|c| (c.id, c.section, c.part));
        let lists =
            CutSplit::of(clusters.filter(|_| traced), mask).lists(slots.whole, slots.body, |j| {
                Some(slots.parts?.offset(u64::from(j)))
            });
        let ids: Vec<u32> = lists.iter().flat_map(|l| &l.0).copied().collect();
        let mut m = RestMask {
            mask,
            blas: (lists.into_iter())
                .map(|(ids, slots)| (ids.len() as u32, slots))
                .collect(),
            memory: None,
            slots: None,
            built: ids.is_empty(),
        };
        if !ids.is_empty() {
            let bytes = device.rtas_sizes(&m.desc()).result_max;
            let mut listed =
                device.gpu_malloc::<u32>(MemoryKind::Upload, ids.len() as u64, "edit rest cut")?;
            (listed.as_mut_slice().expect("upload is mapped")).copy_from_slice(&ids);
            m.memory = Some(RestMemory {
                block: device.gpu_malloc::<u8>(MemoryKind::DeviceLocal, bytes, "edit rest BLAS")?,
                ids: listed,
            });
        }
        self.masks.push(m);
        Ok(())
    }
}

/// A placed element cluster of an edit: a cluster of its element's shape mesh's finest level
/// (the edit's private copy where it has one), built placed by the element's row.
pub(crate) struct PlacedCluster<'a> {
    /// Its page and the page's micromap address, or 0.
    pub(crate) page: u64,
    pub(crate) micromap: u64,
    pub(crate) cluster: &'a ClusterInfo,
    /// Its index in the page.
    pub(crate) local: u32,
    pub(crate) cluster_id: u32,
    /// The position grid step of its shape mesh.
    pub(crate) step: f32,
    /// Whether the section of the edit's mesh it shows is non-opaque.
    pub(crate) non_opaque: bool,
    /// The copy's hit records of its shape mesh's sections start this many past its own.
    pub(crate) geometry_base: u32,
    /// Its element's row in `SceneRoot::elements`.
    pub(crate) row: u32,
    /// Its element is one the edit chose, whose row its kernels may move: it rebuilds with level
    /// 0. Another element's is built once.
    pub(crate) moving: bool,
}

/// What [`EditClas::new`] builds from.
pub(crate) struct ClasInputs<'a> {
    /// By own page: its address, micromap address (or 0) and clusters.
    pub(crate) pages: Vec<(u64, u64, &'a [ClusterInfo])>,
    /// The micromap of each of the mesh's card sets, which its card clusters take
    /// ([`accel::cluster_micromap`]).
    pub(crate) card_micromaps: &'a [u64],
    /// The cluster id and the mesh cluster of each own page's first cluster.
    pub(crate) cluster_bases: Vec<u32>,
    pub(crate) firsts: Vec<u32>,
    pub(crate) header: &'a MeshHeader,
    /// The box its positions stay inside.
    pub(crate) bounds: Aabb,
    pub(crate) non_opaque: &'a [bool],
    /// Clusters of coarser levels are built once only when the cut may take them.
    pub(crate) whole: bool,
    pub(crate) clas_triangles: u32,
    /// A skinned mesh's edit: the template table its level 0's builds fill.
    pub(crate) templates: Option<GpuPtr<u64>>,
    /// Its placed element clusters.
    pub(crate) placed: Vec<PlacedCluster<'a>>,
    /// Its private shape meshes' clusters, refit with level 0.
    pub(crate) refit: Vec<EditJob>,
}

/// One cluster of an edit's CLAS builds.
struct Member<'a> {
    source: ClasSource<'a>,
    /// Its index in its page.
    local: u32,
    /// Its index in the mesh, or 0 for a placed element's.
    mesh_cluster: u32,
    /// Its element's row, for a placed element's.
    row: Option<u32>,
}

/// Pushes on `list` the builds of `members` in batches of at most `triangles` triangles, their
/// results from `bytes` on, which it moves past them. Either all members have rows or none has.
fn push_builds(
    device: &Device,
    members: Vec<Member<'_>>,
    build: ClusterBuild,
    triangles: u32,
    bytes: &mut u64,
    list: &mut Vec<Build>,
) {
    let tris: Vec<u32> = members.iter().map(|m| m.source.cluster.tri_count).collect();
    let mut members = members.into_iter();
    for range in accel::batches(&tris, triangles) {
        let run = members.by_ref().take(range.len());
        let mut jobs = Vec::with_capacity(range.len());
        let mut rows = Vec::new();
        let sources = run.map(|m| {
            jobs.push(EditJob {
                // SAFETY: the page lives in the edit's block or its shape mesh's mount.
                page: unsafe { GpuPtr::from_address(GpuAddress(m.source.page)) },
                local: m.local,
                cluster_id: m.source.cluster_id,
                step: m.source.step,
                mesh_cluster: m.mesh_cluster,
            });
            rows.extend(m.row);
            m.source
        });
        let batch = accel::clas_batch(sources, build);
        let at = *bytes;
        *bytes += device
            .rtas_sizes(&batch.desc)
            .result_max
            .next_multiple_of(256);
        list.push(Build {
            batch,
            jobs,
            at,
            rows,
        });
    }
}

impl EditClas {
    pub(crate) fn new(device: &Device, i: &ClasInputs<'_>, rest: EditRest) -> Result<Self> {
        let caps = device.caps();
        let traced = caps.cluster.max_tris > 0 && caps.cluster.max_partitions > 0;
        let template = i.templates.is_some();
        let omm = !template && caps.omm && caps.cluster.omm_in_clusters;
        let step = i.header.step();
        // Skinned positions are off the position grid, so templates keep every bit; the rest
        // keep every bit a position inside the edit's bounds needs.
        let truncate_bits = if template {
            0
        } else {
            u32::from(i.header.clas_truncate_bits_within(&i.bounds))
        };
        let mut bytes = 0u64;
        let mut lists = [Vec::new(), Vec::new()];
        for (k, list) in lists.iter_mut().enumerate() {
            let level0 = k == 0;
            if !traced || (!level0 && i.whole) {
                continue;
            }
            for with_omm in [false, true] {
                let build = if template {
                    ClusterBuild::Template
                } else {
                    ClusterBuild::Clas { omm: with_omm }
                };
                let mut members = Vec::new();
                for (pi, &(page, micromap, clusters)) in i.pages.iter().enumerate() {
                    for (local, c) in clusters.iter().enumerate() {
                        let micromap = accel::cluster_micromap(c, micromap, i.card_micromaps);
                        let non_opaque = i.non_opaque[c.section as usize];
                        let uses = omm && c.micromap && micromap != 0 && !non_opaque;
                        if uses == with_omm && (c.self_error == 0.0) == level0 && c.tri_count > 0 {
                            members.push(Member {
                                source: ClasSource {
                                    page,
                                    micromap,
                                    cluster: c,
                                    cluster_id: i.cluster_bases[pi] + local as u32,
                                    step,
                                    truncate_bits,
                                    non_opaque,
                                    geometry_base: 0,
                                },
                                local: local as u32,
                                mesh_cluster: i.firsts[pi] + local as u32,
                                row: None,
                            });
                        }
                    }
                }
                push_builds(device, members, build, i.clas_triangles, &mut bytes, list);
            }
        }
        let [mut edited, mut frozen] = lists;
        // Placed element clusters are off the position grid, so they keep every bit.
        for (moving, with_omm) in [(true, false), (true, true), (false, false), (false, true)] {
            let members = (i.placed.iter())
                .filter(|p| {
                    let c = p.cluster;
                    let uses = omm && c.micromap && p.micromap != 0 && !p.non_opaque;
                    traced && p.moving == moving && uses == with_omm && c.tri_count > 0
                })
                .map(|p| Member {
                    source: ClasSource {
                        page: p.page,
                        micromap: p.micromap,
                        cluster: p.cluster,
                        cluster_id: p.cluster_id,
                        step: p.step,
                        truncate_bits: 0,
                        non_opaque: p.non_opaque,
                        geometry_base: p.geometry_base,
                    },
                    local: p.local,
                    mesh_cluster: 0,
                    row: Some(p.row),
                })
                .collect();
            let build = ClusterBuild::Clas { omm: with_omm };
            let list = if moving { &mut edited } else { &mut frozen };
            push_builds(device, members, build, i.clas_triangles, &mut bytes, list);
        }
        let block = (bytes > 0)
            .then(|| scene_malloc::<u8>(device, MemoryPriority::Normal, bytes, "mesh edit CLAS"))
            .transpose()?;
        let triangles = edited.iter().map(|b| b.batch.triangles).sum();
        Ok(Self {
            edited,
            frozen,
            refit: i.refit.clone(),
            block,
            templates: i.templates.unwrap_or(GpuPtr::NULL),
            triangles,
            built: false,
            rest,
        })
    }
}

/// The frame's edit rebuilds: positions, flags and scratch regions of one grow-only block.
pub(crate) struct EditRecorder<'a> {
    pub(crate) device: &'a Device,
    pub(crate) window: &'a UploadWindow,
    pub(crate) kernels: &'a AccelKernels,
    pub(crate) clas: GpuPtr<u64>,
    /// `SceneRoot::elements`, whose rows place the placed element clusters.
    pub(crate) elements: GpuPtr<ElementGpu>,
}

impl EditRecorder<'_> {
    /// Records on `list` the rebuild of `edits`, each with whether its CLAS rebuild, with its rest
    /// cut's BLAS, or else only the rest cut's BLAS of the section masks none has been built for;
    /// `scratch` is the grow-only block every frame reuses, on the one queue whose lists start
    /// with a full barrier.
    pub(crate) fn record(
        &self,
        list: &mut CommandList<'_>,
        edits: &[(&EditClas, bool)],
        scratch: &mut Option<Allocation<u8>>,
    ) -> Result<()> {
        struct Regions {
            vertices: u64,
            flags: u64,
            omm: u64,
            bounds: u64,
            records: u64,
            count: u64,
            scratch: u64,
        }
        struct Todo<'b> {
            build: &'b Build,
            regions: Regions,
            edited: bool,
            dst: GpuAddress,
            templates: GpuPtr<u64>,
        }
        let d = self.device;
        let align = scratch_align(d);
        let mut size = 0u64;
        let mut region = |bytes: u64| {
            let at = size.next_multiple_of(align);
            size = at + bytes.max(16);
            at
        };
        let mut todo: Vec<Todo<'_>> = Vec::new();
        let mut refits = Vec::new();
        let mut rests: Vec<(&RestMask, u64)> = Vec::new();
        for (e, rebuild) in edits.iter() {
            for m in (e.rest.masks.iter()).filter(|m| (*rebuild || !m.built) && m.memory.is_some())
            {
                rests.push((m, region(d.rtas_sizes(&m.desc()).scratch)));
            }
            if !*rebuild {
                continue;
            }
            if !e.refit.is_empty() {
                refits.push(&e.refit[..]);
            }
            let block = e.block.as_ref().map_or_default(|b| b.gpu().address().0);
            let frozen = if e.built { &[][..] } else { &e.frozen[..] };
            for (b, edited) in e
                .edited
                .iter()
                .map(|b| (b, true))
                .chain(frozen.iter().map(|b| (b, false)))
            {
                let sizes = d.rtas_sizes(&b.batch.desc);
                let stride = u64::from(d.rtas_args_stride(b.batch.desc.op));
                todo.push(Todo {
                    build: b,
                    regions: Regions {
                        vertices: region(12 * u64::from(b.batch.vertices)),
                        flags: region(4 * u64::from(b.batch.triangles)),
                        omm: region(4 * u64::from(b.batch.triangles)),
                        bounds: region(32 * b.jobs.len() as u64),
                        records: region(stride * b.jobs.len() as u64),
                        count: region(4),
                        scratch: region(sizes.scratch),
                    },
                    edited,
                    dst: GpuAddress(block + b.at),
                    templates: e.templates,
                });
            }
        }
        if todo.is_empty() && refits.is_empty() && rests.is_empty() {
            return Ok(());
        }
        for jobs in refits {
            let n = jobs.len() as u32;
            let root = self.window.put_root(
                d,
                &EditRoot {
                    jobs: self.window.put_slice(d, jobs)?,
                    clas: self.clas,
                    addresses: GpuPtr::NULL,
                    templates: GpuPtr::NULL,
                    count: n,
                    _pad0: 0,
                    rest: GpuPtr::NULL,
                },
            )?;
            list.dispatch(&self.kernels.edit_bounds, root, [n.div_ceil(64), 1, 1]);
        }
        if scratch.as_ref().is_none_or(|s| s.size() < size) {
            *scratch = Some(d.gpu_malloc::<u8>(
                MemoryKind::DeviceLocal,
                size.next_power_of_two().max(1 << 20),
                "mesh edit scratch",
            )?);
        }
        let base = scratch.as_ref().expect("made above").gpu().address().0;
        let ptr = |at: u64| -> GpuPtr<u8> {
            // SAFETY: the address lies in the scratch block.
            unsafe { GpuPtr::from_address(GpuAddress(base + at)) }
        };
        if !todo.is_empty() {
            let mut roots = Vec::with_capacity(todo.len());
            for t in &todo {
                let (b, r) = (t.build, &t.regions);
                let n = b.jobs.len() as u32;
                let jobs = self.window.put_slice(d, &b.jobs)?;
                let (addresses, _) = self.window.slice::<u64>(d, n)?;
                let root = self.window.put_root(
                    d,
                    &EditRoot {
                        jobs,
                        clas: self.clas,
                        addresses,
                        templates: t.templates,
                        count: n,
                        _pad0: 0,
                        rest: GpuPtr::NULL,
                    },
                )?;
                if t.edited && b.rows.is_empty() {
                    list.dispatch(&self.kernels.edit_bounds, root, [n.div_ceil(64), 1, 1]);
                }
                assert_eq!(b.batch.jobs.len(), b.jobs.len(), "a CLAS job per edit job");
                let clas_jobs = self.window.put_slice(d, &b.batch.jobs)?;
                let row_bytes = size_of::<ElementGpu>() as u64;
                let placements = if b.rows.is_empty() {
                    GpuPtr::NULL
                } else {
                    let base = self.elements.address().0;
                    let at: Vec<u64> = (b.rows.iter())
                        .map(|&r| base + u64::from(r) * row_bytes)
                        .collect();
                    self.window.put_slice(d, &at)?
                };
                let clas = self.window.put_root(
                    d,
                    &AccelRoot {
                        clas: clas_jobs,
                        records: ptr(r.records),
                        record_count: ptr(r.count).cast(),
                        vertices: ptr(r.vertices).cast(),
                        triangle_flags: ptr(r.flags).cast(),
                        omm_indices: ptr(r.omm).cast(),
                        bounds: ptr(r.bounds).cast(),
                        count: n,
                        placements,
                        ..bytemuck::Zeroable::zeroed()
                    },
                )?;
                roots.push((root, clas, addresses, t.dst));
            }
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            for (&(_, clas, ..), t) in roots.iter().zip(&todo) {
                let groups = t.build.jobs.len() as u32;
                list.dispatch(&self.kernels.clas, clas, [groups, 1, 1]);
            }
            list.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
            for (&(_, _, addresses, dst), t) in roots.iter().zip(&todo) {
                let r = &t.regions;
                list.rtas_execute(
                    &t.build.batch.desc,
                    &RtasIo {
                        args: GpuAddress(base + r.records),
                        count: ptr(r.count).cast(),
                        dst_implicit: dst,
                        dst_addresses: addresses,
                        dst_sizes: GpuPtr::NULL,
                        scratch: GpuAddress(base + r.scratch),
                        src: GpuAddress(0),
                    },
                );
            }
            list.barrier(
                Stages::AS_BUILD,
                Stages::COMPUTE | Stages::AS_BUILD,
                Hazards::ACCEL_STRUCT,
            );
            for (&(root, ..), t) in roots.iter().zip(&todo) {
                let n = t.build.jobs.len() as u32;
                list.dispatch(&self.kernels.edit_refs, root, [n.div_ceil(64), 1, 1]);
            }
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        }
        if !rests.is_empty() {
            self.record_rest(list, &rests, base)?;
        }
        Ok(())
    }

    /// Records on `list` the build of each rest cut BLAS of `rests`, in place in its mask's
    /// block with the scratch at its offset from `base`, and the copies of their addresses into
    /// their slots, once the cluster table holds this frame's CLAS.
    fn record_rest(
        &self,
        list: &mut CommandList<'_>,
        rests: &[(&RestMask, u64)],
        base: u64,
    ) -> Result<()> {
        let d = self.device;
        let stride = u64::from(d.rtas_args_stride(RtasOp::BuildClusterBlas));
        let mut builds = Vec::with_capacity(rests.len());
        for &(m, _) in rests {
            let ids = &m.memory.as_ref().expect("only masks with BLAS build").ids;
            let n = m.counts().sum::<u32>();
            let (clas, _) = self.window.slice::<u64>(d, n)?;
            let listed = self.window.put_root(
                d,
                &EditRoot {
                    jobs: GpuPtr::NULL,
                    clas: self.clas,
                    addresses: clas,
                    templates: GpuPtr::NULL,
                    count: n,
                    _pad0: 0,
                    rest: ids.gpu(),
                },
            )?;
            let address_jobs: Vec<AddressJob> =
                accel::address_jobs(clas.address(), m.counts()).collect();
            let k = address_jobs.len() as u32;
            let (records, _) = self.window.slice::<u8>(d, (stride * u64::from(k)) as u32)?;
            let (count, _) = self.window.slice::<u32>(d, 1)?;
            let (addresses, _) = self.window.slice::<u64>(d, k)?;
            let recorded = self.window.put_root(
                d,
                &AccelRoot {
                    addresses: self.window.put_slice(d, &address_jobs)?,
                    records,
                    record_count: count,
                    count: k,
                    ..bytemuck::Zeroable::zeroed()
                },
            )?;
            builds.push((listed, n, recorded, k, records, count, addresses));
        }
        for &(listed, n, ..) in &builds {
            list.dispatch(&self.kernels.edit_rest, listed, [n.div_ceil(64), 1, 1]);
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        for &(_, _, recorded, k, ..) in &builds {
            list.dispatch(&self.kernels.records, recorded, [k.div_ceil(64), 1, 1]);
        }
        list.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        let blas: Vec<_> = (rests.iter().zip(&builds))
            .map(|(&(m, at), &(.., records, count, addresses))| {
                let block = &m.memory.as_ref().expect("only masks with BLAS build").block;
                let io = RtasIo {
                    args: records.address(),
                    count,
                    dst_implicit: block.gpu().address(),
                    dst_addresses: addresses,
                    dst_sizes: GpuPtr::NULL,
                    scratch: GpuAddress(base + at),
                    src: GpuAddress(0),
                };
                (m.desc(), io)
            })
            .collect();
        list.rtas_execute_all(&blas);
        list.barrier(Stages::AS_BUILD, Stages::TRANSFER, Hazards::empty());
        for (&(m, _), &(.., addresses)) in rests.iter().zip(&builds) {
            for (j, (_, slots)) in (0u64..).zip(&m.blas) {
                for slot in slots {
                    list.copy(slot.cast(), addresses.offset(j).cast(), 8);
                }
            }
        }
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        Ok(())
    }
}

/// What a skinned mesh's edit changes of its skin table: its one cut is level 0, and its
/// templates are its own.
pub(crate) struct EditSkin<'a> {
    pub(crate) source: SkinMeshGpu,
    /// Level 0's mesh clusters, ascending.
    pub(crate) cut: &'a [u32],
}

/// What [`EditTables::new`] lays out.
pub(crate) struct EditTablesDesc<'a> {
    pub(crate) spheres: Option<&'a [[f32; 4]]>,
    /// Its mesh's groups, then its private shape meshes'.
    pub(crate) groups: &'a [EditGroupGpu],
    /// Of `groups`, its mesh's.
    pub(crate) own_groups: u32,
    /// The cluster id of its first placed element cluster, and per placed element cluster its
    /// element, the chosen elements' first, and how many those are.
    pub(crate) placed_base: u32,
    pub(crate) placed: &'a [u32],
    pub(crate) placed_moving: u32,
    /// The elements it chose, ascending, of its mesh's `element_count`, and the first of their
    /// rows.
    pub(crate) chosen: &'a [u32],
    pub(crate) element_count: u32,
    pub(crate) rows: u32,
    /// Its rest cut's clusters and hash.
    pub(crate) rest_clusters: u32,
    pub(crate) rest_hash: [u32; 2],
    /// Its source's animated parts, with whether its rest cut has clusters on one.
    pub(crate) animated_parts: u32,
    pub(crate) rest_parted: bool,
    /// The block of its pages and their bytes.
    pub(crate) pages: (GpuPtr<u8>, u64),
    /// Its mesh's clusters, which a skinned mesh's edit takes a template of each.
    pub(crate) clusters: u32,
    /// The cooked sets' row of level 0: past the pinned cut's row on a DAG mesh.
    pub(crate) row: u32,
    /// Its animated parts, which share the box its edited triangles stay inside.
    pub(crate) parts: &'a [PartGpu],
    pub(crate) skin: Option<EditSkin<'a>>,
}

/// An edit's small tables in one mapped block: the pin spheres, the groups, the elements of its
/// placed element clusters, the elements it chose, its rest cut with its BLAS slots, its animated
/// parts and, when its source is skinned, its skin table.
pub(crate) struct EditTables {
    _block: Allocation<u8>,
    pub(crate) edit: GpuPtr<EditGpu>,
    pub(crate) groups: GpuPtr<EditGroupGpu>,
    /// The elements it chose, ascending.
    pub(crate) chosen: GpuPtr<u32>,
    pub(crate) rt_cut: GpuPtr<crate::RtCutGpu>,
    rest_parts: GpuPtr<u64>,
    pub(crate) parts: GpuPtr<PartGpu>,
    pub(crate) skin: GpuPtr<SkinMeshGpu>,
    pub(crate) templates: GpuPtr<u64>,
}

impl EditTables {
    pub(crate) fn new(device: &Device, d: &EditTablesDesc<'_>) -> Result<Self> {
        let spheres = d.spheres.unwrap_or_default();
        let mut bytes = 0u64;
        let mut take = |n: u64| {
            let at = bytes.next_multiple_of(16);
            bytes = at + n;
            at
        };
        let edit_at = take(size_of::<EditGpu>() as u64);
        let spheres_at = take(size_of_val(spheres) as u64);
        let groups_at = take(size_of_val(d.groups) as u64);
        let placed_at = take(size_of_val(d.placed) as u64);
        let chosen_at = take(size_of_val(d.chosen) as u64);
        let chosen_of_at = take(4 * u64::from(d.element_count));
        let cut_at = take(size_of::<crate::RtCutGpu>() as u64);
        let rest_parts_at = take(8 * u64::from(d.animated_parts));
        let parts_at = take(size_of_val(d.parts) as u64);
        let skin_at = take(size_of::<SkinMeshGpu>() as u64);
        let templates_bytes = if d.skin.is_some() {
            8 * u64::from(d.clusters)
        } else {
            0
        };
        let templates_at = take(templates_bytes);
        let cut = d.skin.as_ref().map_or_default(|s| s.cut);
        let cut_clusters_at = take(size_of_val(cut) as u64);
        let cut_first_at = take(8);
        let cut_error_at = take(4);
        let a = device.gpu_malloc::<u8>(MemoryKind::Upload, bytes, "mesh edit tables")?;
        let block = Block::of(&a);
        let at = |o: u64| -> GpuPtr<u8> {
            // SAFETY: each offset above lies in the block.
            unsafe { GpuPtr::from_address(GpuAddress(block.gpu() + o)) }
        };
        let record = EditGpu {
            spheres: at(spheres_at).cast(),
            groups: at(groups_at).cast(),
            pages: d.pages.0,
            pages_bytes: d.pages.1,
            sphere_count: spheres.len() as u32,
            group_count: d.own_groups,
            whole: u32::from(d.spheres.is_none()),
            placed_base: d.placed_base,
            placed_elements: at(placed_at).cast(),
            placed_count: d.placed.len() as u32,
            placed_moving: d.placed_moving,
            chosen: at(chosen_of_at).cast(),
            rows: d.rows,
            chosen_count: d.chosen.len() as u32,
        };
        let mut chosen_of = vec![NO_ELEMENT; d.element_count as usize];
        for (i, &e) in (0u32..).zip(d.chosen) {
            chosen_of[e as usize] = i;
        }
        // Its BLAS slots stay 0 until its first rebuild builds them.
        let rest_cut = crate::RtCutGpu {
            clusters: d.rest_clusters,
            parts: if d.rest_parted {
                at(rest_parts_at).cast()
            } else {
                GpuPtr::NULL
            },
            hash: d.rest_hash,
            row: d.row,
            ..bytemuck::Zeroable::zeroed()
        };
        let zeros = vec![0u8; 8 * d.animated_parts as usize];
        let wrote = block.write_mapped(edit_at, bytemuck::bytes_of(&record))
            && block.write_mapped(spheres_at, bytemuck::cast_slice(spheres))
            && block.write_mapped(groups_at, bytemuck::cast_slice(d.groups))
            && block.write_mapped(placed_at, bytemuck::cast_slice(d.placed))
            && block.write_mapped(chosen_at, bytemuck::cast_slice(d.chosen))
            && block.write_mapped(chosen_of_at, bytemuck::cast_slice(&chosen_of))
            && block.write_mapped(cut_at, bytemuck::bytes_of(&rest_cut))
            && block.write_mapped(rest_parts_at, &zeros)
            && block.write_mapped(parts_at, bytemuck::cast_slice(d.parts));
        assert!(wrote, "edit tables are mapped");
        let skin = d.skin.as_ref().map(|s| SkinMeshGpu {
            templates: at(templates_at).cast(),
            cut_clusters: at(cut_clusters_at).cast(),
            cut_first: at(cut_first_at).cast(),
            cut_error: at(cut_error_at).cast(),
            cut_count: 1,
            ..s.source
        });
        if let Some(skin) = &skin {
            let wrote = block.write_mapped(skin_at, bytemuck::bytes_of(skin))
                && block.write_mapped(templates_at, &vec![0; templates_bytes as usize])
                && block.write_mapped(cut_clusters_at, bytemuck::cast_slice(cut))
                && block.write_mapped(cut_first_at, bytemuck::cast_slice(&[0, cut.len() as u32]))
                && block.write_mapped(cut_error_at, bytemuck::bytes_of(&0.0f32));
            assert!(wrote, "edit tables are mapped");
        }
        Ok(Self {
            edit: at(edit_at).cast(),
            groups: at(groups_at).cast(),
            chosen: at(chosen_at).cast(),
            rt_cut: at(cut_at).cast(),
            rest_parts: at(rest_parts_at).cast(),
            parts: at(parts_at).cast(),
            skin: if skin.is_some() {
                at(skin_at).cast()
            } else {
                GpuPtr::NULL
            },
            templates: at(templates_at).cast(),
            _block: a,
        })
    }

    /// Where the BLAS of its rest cut go under the mask that hides nothing: its rest cut's own
    /// slots.
    pub(crate) fn rest_slots(&self) -> RestSlots {
        let cut = self.rt_cut.address().0;
        let field = |offset: usize| -> GpuPtr<u64> {
            // SAFETY: the field lies in the block.
            unsafe { GpuPtr::from_address(GpuAddress(cut + offset as u64)) }
        };
        RestSlots {
            whole: field(std::mem::offset_of!(crate::RtCutGpu, blas)),
            body: field(std::mem::offset_of!(crate::RtCutGpu, body)),
            parts: Some(self.rest_parts),
        }
    }
}
