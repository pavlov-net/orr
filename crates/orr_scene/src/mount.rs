//! Packs mounted from a file or from memory. The loading side reads and places every asset
//! of a pack except what streams on request: the hierarchy pages below a mesh's top page, a
//! large DAG mesh's finer pages, instance pages' records and the tiles above the mip tails of
//! the textures its materials bind and of neural sets' latents. The render thread takes the
//! finished batch at step 1 and applies its tables with the frame's scatter.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use orr_gpu::{
    Allocation, ComputePipeline, Device, GpuPtr, Hazards, IoFile, MemoryKind, MemoryPriority,
    QueueKind, SamplerIndex, SparseBinds, Stages, Texture, TextureDesc, TextureIndex, TextureKind,
    TextureMemory, TextureRegion, TextureUsage, TimelinePoint, ViewDesc, Workspace,
};
use orr_io::{AlignedBuf, SECTOR};
use orr_math::{DVec3, IVec3, Vec3};
use orr_pack::cards::CardSet;
use orr_pack::clip::{self, Clip, ClipEvent};
use orr_pack::groom::{GroomInfo, Strands};
use orr_pack::instance::{InstancePageInfo, InstanceRecord, hides, section_bit};
use orr_pack::layout::LayoutInfo;
use orr_pack::material::{Material, slot};
use orr_pack::mesh::{
    CardSetRef, Cluster, Element, Group, MeshHeader, MeshInfo, NodePage, PageHeader, PageView,
    Part, Section, ShapeRef, SurfaceClass,
};
use orr_pack::model::ModelInfo;
use orr_pack::neural::{Constants, Fp8Network, NeuralInfo, NeuralTexture};
use orr_pack::skeleton::SkeletonInfo;
use orr_pack::splats::{SplatGpu, SplatsHeader};
use orr_pack::subd::{Page as SubdPage, SubdInfo};
use orr_pack::texture::{TextureHeader, TextureInfo};
use orr_pack::tiles::TextureTiles;
use orr_pack::volume::VolumeInfo;
use orr_pack::{Aabb, Archive, AssetId, Blob, Class, Codec, Filter, MetalIoMethod};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::accel::{
    self, AccelShared, CardSetInput, ClusterInfo, CutRow, MaskBlas, MeshInput, MeshRt, MountAccel,
    PageMicromap, Step,
};
use crate::clusters::ClusterEntries;
use crate::edit::{
    self, ClasInputs, EDIT_SPHERES, EditBatch, EditClas, EditDesc, EditDone, EditId, EditLoaded,
    EditRecorder, EditRef, EditRest, EditSkin, EditSource, EditTables, EditTablesDesc, EditTask,
    Mirror, PlacedCluster, RestCluster, TaskMesh,
};
use crate::groom::{Groom, ModelGroom};
use crate::lights::GATHERED_CLUSTERS;
use crate::loading::{
    ArchiveFile, BlobSource, Decompressions, Loading, Msg, Queue, Resumable, Ticket, completion,
    decoded, decodes_on_gpu, failure, landed, part_read, read_decoded, read_range,
    read_stored_into, stored_room,
};
use crate::material::{BoundTexture, MaterialId, MaterialTable, binding_sampler};
use crate::medium_proxy::VolumeRef;
use crate::memory::{Block, RangeAllocator, TableFill, UploadWindow};
use crate::neural::{self, NeuralLink, Precision};
use crate::producer::ModelForms;
use crate::residency::{Key, PlacedBytes, RequestSource, ResidencyClass, Start, UnitDesc};
use crate::scene::{Counts, MaskKey, ModelCpu, ModelId, SkinShape, StepErrors};
use crate::shaders::edit::EditJob;
use crate::shaders::tables::NO_MODEL;
use crate::shaders::types::SubdCageGpu;
use crate::shares::scene_malloc;
use crate::skin;
use crate::splats::{PlacingSplats, SplatField};
use crate::stream::{
    FineInit, Hold, MeshStream, MountUnits, PageClusters, PoolTarget, StreamUnit, StreamedPage,
    Streaming,
};
use crate::subd::{CageShape, CageTables, ModelCage};
use crate::table::{Column, Landing, Table, grow};
use crate::tiles::{TexStream, TileGrid};
use crate::traverse::{PAGED_DEPTH, PageFeedback};
use crate::upload::Record;
use crate::work::CopyWork;
use crate::{
    CardSetGpu, ClusterRef, EditGroupGpu, ElementGpu, Error, MaskGpu, MaterialGpu, MeshGpu,
    ModelGpu, NeuralSetGpu, NeuralTextureGpu, PartGpu, Result, SetTablesGpu, SkinMeshGpu,
    TextureStreamEntry, TextureStreamGpu, material_flags,
};

mod probe;

// A copy names its part level in the bits of PART_LEVEL_MASK.
const _: () = assert!(
    crate::shaders::tables::PART_LEVEL_MASK as usize + 1 == orr_pack::mesh::MAX_MOTION_LEVELS
);

/// Where a pack's bytes come from.
#[derive(Clone, Debug)]
pub enum PackSource {
    /// An archive file. Its handles open at mount with read and delete sharing, so a re-cook
    /// can rename a new archive over the path; the mount keeps reading the old file until it
    /// is remounted.
    File(PathBuf),
    /// A whole archive in memory, such as an orr_cook cook run in the consumer's process.
    Memory(Arc<[u8]>),
}

/// A mount's progress, polled with [`crate::Scenes::mount_state`].
#[derive(Clone, Debug)]
pub enum LoadState {
    /// Its index or an asset is still loading.
    Pending,
    /// Every asset is resident and its lookups succeed.
    Ready,
    /// The mount failed with this error, and its lookups fail with [`Error::MountFailed`].
    Failed(Arc<Error>),
}

/// A mounted pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MountId(pub(crate) u32);

/// A mounted instance page. It names no page once its pack is gone, whatever later takes its
/// slot in the page table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageId {
    pub(crate) slot: u32,
    pub(crate) generation: u32,
}

/// A heap image slot, sampling a texture, that returns to the device once the work submitted
/// before it drops has completed: the device can outlive the scenes that placed it.
struct ImageSlot {
    device: Device,
    index: TextureIndex,
}

impl ImageSlot {
    fn sampling(device: &Device, texture: &Texture) -> Result<Self> {
        let slot = device.alloc_image_slot()?;
        Ok(Self {
            device: device.clone(),
            index: device.write_sampled(slot, texture, &ViewDesc::default()),
        })
    }
}

impl Drop for ImageSlot {
    fn drop(&mut self) {
        self.device.free_image_slot_after_submitted(self.index.0);
    }
}

/// Heap image slots and their textures.
pub(crate) struct PlacedTexture {
    id: AssetId,
    texture: Arc<Texture>,
    slot: ImageSlot,
    primaries: u8,
    /// Bytes resident from mount: the whole texture, or a streamed one's mip tails.
    bytes: u64,
    /// How a streamed texture's tiles load; none for whole textures.
    stream: Option<Arc<TexStream>>,
    /// The neural set that stands in for the texture.
    neural: Option<NeuralLink>,
}

struct PlacedMesh {
    id: AssetId,
    entry: u32,
    /// Blob 0, which holds the header's tables, in the mesh's block.
    blob0: u64,
    pages: Vec<u64>,
    node_pages: Vec<u64>,
    /// Per page, its resident bytes, the pages it depends on and the node pages past the top
    /// one that hold its groups' leaves.
    page_units: Vec<(u64, Vec<u32>, Vec<u32>)>,
    /// Per node page, its blob, bytes and parent page.
    node_units: Vec<(u32, u32, u32)>,
    /// First mesh cluster per page, then the cluster count, in the mesh's block.
    page_clusters: u64,
    cluster_count: u32,
    sections: u32,
    /// Per section, the class and solid bits it cooked with ([`cooked_section`]).
    section_flags: Vec<u8>,
    header: MeshHeader,
    /// The ranks of its emissive and caster sets.
    ranks: [u32; 2],
    /// A caster section of the opaque class.
    opaque_casters: bool,
    /// Whether copies of the mesh trace cached cuts for each purpose's sets: a cut can hold more
    /// clusters of one section than a gathered list keeps.
    cached_only: [bool; 2],
    /// Discrete levels, finest first: error and mesh cluster range.
    level_ranges: Vec<(f32, u32, u32)>,
    /// Per part level, m of swing it loses (`MeshHeader::motion_levels`).
    motion_levels: Vec<f32>,
    /// `MeshHeader::survivors`.
    survivors: Vec<u16>,
    /// The clusters of its pinned pages by mesh cluster index, as their pages decoded.
    clusters: Vec<(u32, ClusterInfo)>,
    /// Per page, its micromap region.
    micromaps: Vec<Option<PageMicromap>>,
    parts: Vec<Part>,
    /// [`MeshInfo::shapes`], [`MeshInfo::shape_sections`] and [`MeshInfo::elements`].
    shapes: Vec<ShapeRef>,
    shape_sections: Vec<u32>,
    elements: Vec<Element>,
    /// [`MeshInfo::card_sets`].
    card_sets: Vec<CardSetRef>,
    /// Per card set, one more than the highest card its pinned pages name, as they decoded
    /// (`PageView::card_reach`).
    card_reach: Vec<u32>,
    /// Levels of a resident hierarchy; None when it is paged.
    depth: Option<u32>,
    /// The stages its hierarchy has a root for.
    roots: u32,
    /// Pages past the pinned ones stream: per page its blob, bytes and clusters.
    streamed: Option<Vec<StreamedPage>>,
    /// DAG mode: the cuts whose clusters are all resident from mount.
    cached: Vec<CutRow>,
    /// What edits of the mesh read: its groups, and every page's blob, bytes and clusters.
    groups: Arc<[Group]>,
    all_pages: Vec<StreamedPage>,
    /// Its finer cached cuts where its pages stream.
    fine: Vec<CutRow>,
}

/// The levels of a hierarchy from `roots`, whose nodes follow their parents.
fn hierarchy_depth(nodes: &[orr_pack::mesh::Node], roots: &[u32]) -> u32 {
    let mut depth = vec![0u32; nodes.len()];
    let mut levels = 0;
    for &r in roots.iter().filter(|&&r| r != MeshHeader::NO_ROOT) {
        if let Some(d) = depth.get_mut(r as usize) {
            *d = 1;
        }
    }
    for (i, n) in nodes.iter().enumerate() {
        levels = levels.max(depth[i]);
        if n.group >= 0 {
            continue;
        }
        let children = n.child_first as usize..n.child_first as usize + usize::from(n.child_count);
        let next = depth[i] + 1;
        for c in children {
            if let Some(d) = depth.get_mut(c) {
                *d = next;
            }
        }
    }
    levels
}

/// A resident skeleton: its blob ([`orr_pack::skeleton`]), which pose kernels read in place
/// through `orr_pack.skeleton`, valid until its pack is unmounted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkeletonRef {
    /// The skeleton's blob.
    pub blob: GpuPtr<u8>,
    /// Joints in the skeleton.
    pub joint_count: u32,
    /// Where the skeleton's space, which its model's mesh and its palettes stand in, stands in the
    /// space the model was cooked in (`SkeletonInfo::origin`): a copy placed by `T` stands where
    /// $T \times \mathit{translation}(\mathit{origin})$ would put the model as cooked, and a
    /// palette group that cooked pages hang from takes the origin, placed as the pages are, as its
    /// anchor.
    pub origin: DVec3,
}

/// A skeleton of a mount, on the GPU and on the CPU.
#[derive(Clone)]
pub(crate) struct MountedSkeleton {
    pub(crate) resident: SkeletonRef,
    pub(crate) info: Arc<SkeletonInfo>,
}

/// A resident clip ([`orr_pack::clip`]): its header and samples, which pose kernels read in
/// place through `orr_pack.skeleton`, valid until its pack is unmounted.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipRef {
    /// The clip's header, an [`orr_pack::clip::ClipHeader`].
    pub header: GpuPtr<u8>,
    /// The clip's samples.
    pub samples: GpuPtr<u8>,
    /// The skeleton the clip animates.
    pub skeleton: AssetId,
    /// Joints per frame.
    pub joint_count: u32,
    /// Frames, the first at the clip's start and the last at its end.
    pub frame_count: u32,
    /// Frames per second.
    pub sample_rate: f32,
    /// Seconds from the first frame to the last.
    pub duration: f32,
    /// The clip's events, on the CPU, in order of time.
    pub events: Arc<[ClipEvent]>,
}

/// A mounted instance page: its tables on the CPU, valid until its pack is unmounted. Its
/// records stream: placed in a scene, or requested with [`crate::Scenes::prefetch_page`] or
/// [`crate::Scenes::prefetch_region`], they land in the instance page pool. Its consumer data
/// (blob 2) is requested with [`crate::Scenes::request_blob`].
#[derive(Debug)]
pub struct InstancePage {
    /// The page's cooked header.
    pub info: InstancePageInfo,
    /// Null while the records are not resident. The page's exact table follows them.
    pub records: GpuPtr<InstanceRecord>,
    /// Per window of an animated page's rows, its address, 0 while it is not resident.
    pub windows: Vec<u64>,
    /// Bytes of the records and the table.
    pub bytes: u32,
    /// The mount holding it, whose models its prototypes name first.
    pub mount: MountId,
}

struct PlacedPage {
    id: AssetId,
    info: InstancePageInfo,
    entry: u32,
    bytes: u32,
}

/// A prototype of an instance page, resolved to this run's ids.
pub(crate) struct PagePrototype {
    pub(crate) model: ModelId,
    /// The page's records that name it.
    pub(crate) records: u32,
    /// Its section materials where it overrides any.
    pub(crate) sets: Option<Vec<MaterialId>>,
    pub(crate) mask: u16,
    pub(crate) pose: u8,
    pub(crate) flags: u32,
}

/// Bytes of a block that small [`Staged`] pieces share, at most.
const STAGING_BLOCK: u64 = 4 << 20;

/// Every [`Staged`] piece starts at a multiple of this many bytes.
const PIECE_ALIGN: u64 = 256;

/// Bytes that a batch of copies reads or works in, in memory that others can share.
pub(crate) struct Staged {
    block: Block,
    memory: Arc<Workspace>,
}

impl Staged {
    /// `bytes` bytes of `kind` memory that no other piece shares a block with.
    pub(crate) fn new(device: &Device, kind: MemoryKind, bytes: u64) -> Result<Self> {
        let mut memory = device.workspace();
        let block = Block::of(memory.block(kind, bytes)?).sub(0, bytes);
        let memory = Arc::new(memory);
        Ok(Self { block, memory })
    }

    /// Writes `bytes` from its byte `at` on, in upload memory.
    pub(crate) fn write(&self, at: u64, bytes: &[u8]) {
        assert!(self.block.write_mapped(at, bytes), "upload is mapped");
    }

    /// Gives its memory back once `after` has completed, if no other piece shares it still: to
    /// another piece until the next garbage collection.
    fn free_soon(self, after: TimelinePoint) {
        if let Some(memory) = Arc::into_inner(self.memory) {
            memory.free_soon(after);
        }
    }

    fn gpu(&self) -> GpuPtr<u8> {
        // SAFETY: `block` lies in `memory`.
        unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(self.block.gpu())) }
    }
}

pub(crate) enum StagedCopy {
    /// A texture's first use, ahead of its copies: the mip tails of its stream bound, then its
    /// contents discarded.
    Discard {
        texture: Arc<Texture>,
        stream: Option<Arc<TexStream>>,
    },
    Buffer {
        src: Staged,
        dst: u64,
    },
    Texture {
        src: Staged,
        texture: Arc<Texture>,
        region: TextureRegion,
    },
    /// A blob the loading queue decompresses ahead of the batch's copies: its stored bytes in
    /// upload memory, what decompresses them, and the scratch the decompression, the undo of
    /// its filter or [`StagedCopy::Decompressed`] copies read.
    Decompress {
        stored: Staged,
        scratch: Vec<Staged>,
        work: Decompressions,
    },
    /// Texels that a [`StagedCopy::Decompress`] of the same batch writes at `src`, whose rows
    /// start `row_texels` texels apart (0 when tightly packed).
    Decompressed {
        src: u64,
        texture: Arc<Texture>,
        region: TextureRegion,
        row_texels: u32,
    },
    /// Bytes at `offset` of the archive's Metal IO file, loaded to `dst`.
    File {
        file: Arc<IoFile>,
        offset: u64,
        dst: u64,
        bytes: u64,
    },
    /// Texels at `offset` of the archive's Metal IO file, as [`StagedCopy::Decompressed`].
    FileTexture {
        file: Arc<IoFile>,
        offset: u64,
        texture: Arc<Texture>,
        region: TextureRegion,
        row_texels: u32,
    },
}

impl StagedCopy {
    /// Gives its memory back once `after`, its batch, has completed.
    fn free_soon(self, after: TimelinePoint) {
        match self {
            Self::Discard { .. }
            | Self::Decompressed { .. }
            | Self::File { .. }
            | Self::FileTexture { .. } => {}
            Self::Buffer { src, .. } | Self::Texture { src, .. } => src.free_soon(after),
            Self::Decompress {
                stored, scratch, ..
            } => {
                for s in scratch.into_iter().chain([stored]) {
                    s.free_soon(after);
                }
            }
        }
    }

    /// Its staging bytes, and the scratch a decompression holds.
    fn bytes(&self) -> u64 {
        match self {
            Self::Discard { .. }
            | Self::Decompressed { .. }
            | Self::File { .. }
            | Self::FileTexture { .. } => 0,
            Self::Buffer { src, .. } | Self::Texture { src, .. } => src.block.size(),
            Self::Decompress {
                stored, scratch, ..
            } => stored.block.size() + scratch.iter().map(|s| s.block.size()).sum::<u64>(),
        }
    }
}

/// A mount's staged copies not yet submitted, with their bytes in the in-flight limit, and
/// the points of the batches the loading thread has submitted.
struct Staging {
    copies: Vec<StagedCopy>,
    /// The upload and the scratch block that the next small pieces go to, and what is used of each.
    blocks: [Option<(Staged, u64)>; 2],
    ticket: Ticket,
    /// The latest batch, whose completion follows the earlier ones on its queue.
    last: Option<TimelinePoint>,
    /// What every batch signals.
    points: Vec<TimelinePoint>,
    /// The latest bind of mip tails, which every later batch waits on.
    bound: Option<TimelinePoint>,
    /// The batches that load from the archive's Metal IO file.
    file_loads: Vec<TimelinePoint>,
}

/// A subdivision cage's tables, resident in a block of the mount.
#[derive(Clone, Copy)]
struct PlacedCage {
    id: AssetId,
    cage: GpuPtr<SubdCageGpu>,
    points: GpuPtr<[f32; 3]>,
    shape: CageShape,
}

/// A groom, its strands resident in a block of the mount.
struct PlacedGroom {
    id: AssetId,
    groom: Groom,
}

/// What the jobs of one mount have placed so far.
#[derive(Default)]
struct Placed {
    blocks: Vec<Allocation<u8>>,
    textures: Vec<PlacedTexture>,
    materials: Vec<(AssetId, Material)>,
    meshes: Vec<PlacedMesh>,
    card_sets: Vec<PlacedCards>,
    models: Vec<(AssetId, ModelInfo)>,
    pages: Vec<PlacedPage>,
    skeletons: Vec<(AssetId, MountedSkeleton)>,
    clips: Vec<(AssetId, ClipRef)>,
    cages: Vec<PlacedCage>,
    grooms: Vec<PlacedGroom>,
    volumes: Vec<(AssetId, VolumeRef)>,
    splats: Vec<(AssetId, PlacingSplats)>,
    neural: Vec<PlacedNeural>,
    tiles: Vec<PlacedTiles>,
    layouts: Vec<(AssetId, Arc<LayoutInfo>)>,
}

/// A card set (orr_pack::cards), its region in a block of the mount, which a mesh's card clusters'
/// micromap builds and card shading read.
struct PlacedCards {
    id: AssetId,
    /// Where its region is resident, 256-byte aligned as its micromap build needs.
    region: u64,
    usage: [u32; 13],
    cards: u32,
    sections: u32,
    /// Its region's bytes.
    bytes: u64,
}

/// A texture tile set, and the table `resolve` fills in a block of the mount.
struct PlacedTiles {
    id: AssetId,
    set: TextureTiles,
    table: GpuPtr<u32>,
}

/// A neural texture set: its weights in a block of the mount, and its record, written by
/// the render thread once its latents are placed.
struct PlacedNeural {
    id: AssetId,
    latents: AssetId,
    record: GpuPtr<NeuralSetGpu>,
    gpu: NeuralSetGpu,
}

/// One mount on the loading side, shared by its jobs and reads.
pub(crate) struct MountTask {
    id: MountId,
    loading: Weak<Loading>,
    device: Device,
    /// Writes go through staging and copies (no resizable BAR).
    staged: bool,
    host_copy: bool,
    /// The sampler of neural sets' latents.
    sampler: SamplerIndex,
    /// The precision neural sets decode at; none when textures sample their BC entries.
    neural: Option<Precision>,
    cancel: Arc<AtomicBool>,
    outstanding: AtomicUsize,
    error: Mutex<Option<Error>>,
    archive: OnceLock<Arc<Archive>>,
    file: OnceLock<Arc<ArchiveFile>>,
    ring: OnceLock<bool>,
    /// The device's handle of the archive's Metal IO file, when it has one.
    io: OnceLock<Arc<IoFile>>,
    placed: Mutex<Placed>,
    reads: Mutex<Reads>,
    staging: Mutex<Staging>,
    /// Staged bytes at which the loading thread submits a batch while the mount places: a
    /// quarter of the in-flight limit, so batches copy while the reads after them run.
    batch: u64,
    accel: Arc<AccelShared>,
    budget: Arc<PlacedBytes>,
    /// The device builds cluster acceleration structures.
    traced: bool,
}

impl MountTask {
    pub(crate) fn new(
        id: MountId,
        loading: &Arc<Loading>,
        device: &Device,
        sampler: SamplerIndex,
        neural: Option<Precision>,
        cancel: Arc<AtomicBool>,
        mounts: &Mounts,
    ) -> Self {
        let caps = device.caps();
        Self {
            id,
            loading: Arc::downgrade(loading),
            device: device.clone(),
            staged: !caps.rebar,
            host_copy: caps.host_image_copy,
            sampler,
            neural,
            cancel,
            // The chain from the archive's first read to the placement plan.
            outstanding: AtomicUsize::new(1),
            error: Mutex::new(None),
            archive: OnceLock::new(),
            file: OnceLock::new(),
            ring: OnceLock::new(),
            io: OnceLock::new(),
            placed: Mutex::new(Placed::default()),
            reads: Mutex::default(),
            staging: Mutex::new(Staging {
                copies: Vec::new(),
                blocks: [None, None],
                ticket: Ticket::empty(Arc::downgrade(loading)),
                last: None,
                points: Vec::new(),
                bound: None,
                file_loads: Vec::new(),
            }),
            batch: loading.in_flight().limit() / 4,
            accel: Arc::clone(&mounts.accel),
            budget: Arc::clone(mounts.streaming.placed()),
            traced: caps.cluster.max_tris > 0 && caps.cluster.max_partitions > 0,
        }
    }

    fn live(&self) -> bool {
        !self.cancel.load(Ordering::Relaxed) && self.error.lock().unwrap().is_none()
    }

    fn fail(&self, e: Error) {
        self.error.lock().unwrap().get_or_insert(e);
    }

    fn begin(&self) {
        self.outstanding.fetch_add(1, Ordering::AcqRel);
    }

    fn end(self: &Arc<Self>) {
        if self.outstanding.fetch_sub(1, Ordering::AcqRel) == 1
            && let Some(l) = self.loading.upgrade()
        {
            l.send(Msg::Done(Arc::clone(self)));
        }
    }

    /// Runs `f` unless the mount was canceled or failed, records its error, and ends one
    /// outstanding step.
    fn step(self: &Arc<Self>, f: impl FnOnce() -> Result<()>) {
        if self.live()
            && let Err(e) = f()
        {
            self.fail(e);
        }
        self.end();
    }

    fn spawn(self: &Arc<Self>, job: impl FnOnce(&Arc<Self>) + Send + 'static) {
        let t = Arc::clone(self);
        match self.loading.upgrade() {
            Some(l) => l.queue(Queue::Mount, move || job(&t)),
            None => self.end(),
        }
    }

    fn archive(&self) -> &Arc<Archive> {
        self.archive.get().expect("archive parsed")
    }

    fn source(&self) -> BlobSource {
        BlobSource {
            loading: Weak::clone(&self.loading),
            archive: Arc::clone(self.archive()),
            file: self.file.get().cloned(),
            ring: *self.ring.get().expect("read path chosen"),
            io: self.io.get().cloned(),
        }
    }

    /// Blob `blob` of entry `entry` where the loading queue decompresses it (see
    /// [`decodes_on_gpu`]).
    fn gpu_blob(&self, entry: usize, blob: usize) -> Option<Blob> {
        let a = self.archive();
        let b = *a.blobs(&a.entries()[entry]).get(blob)?;
        decodes_on_gpu(&self.device, &b).then_some(b)
    }

    /// Blob `blob` of entry `entry` where it loads from the archive's Metal IO file, with its
    /// offset there and the file.
    fn file_blob(&self, entry: usize, blob: usize) -> Option<(Blob, u64, Arc<IoFile>)> {
        let a = self.archive();
        let b = *a.blobs(&a.entries()[entry]).get(blob)?;
        let offset = a.metal_io_offset(&b, None)?;
        let file = self
            .io
            .get()
            .expect("a Metal IO archive mounts with its file");
        Some((b, offset, Arc::clone(file)))
    }

    /// The memory its blobs go to.
    fn memory(&self) -> MemoryKind {
        if self.staged {
            MemoryKind::DeviceLocal
        } else {
            MemoryKind::Upload
        }
    }

    fn block(&self, bytes: u64, name: &str) -> Result<Block> {
        let a = if self.staged {
            scene_malloc::<u8>(&self.device, MemoryPriority::Normal, bytes, name)?
        } else {
            self.device
                .gpu_malloc::<u8>(MemoryKind::Upload, bytes, name)?
        };
        let b = Block::of(&a);
        self.placed.lock().unwrap().blocks.push(a);
        Ok(b)
    }

    fn write(&self, block: Block, at: u64, bytes: &[u8]) -> Result<()> {
        if !bytes.is_empty() && !block.write_mapped(at, bytes) {
            self.stage(StagedCopy::Buffer {
                src: self.staged(bytes)?,
                dst: block.gpu() + at,
            });
        }
        Ok(())
    }

    /// Room for `bytes` bytes at a multiple of `align`, for a batch of copies to read from upload
    /// memory or to work in.
    fn piece(&self, kind: MemoryKind, bytes: u64, align: u64) -> Result<Staged> {
        // A block holds no more than a batch, so that the in-flight limit bounds the blocks too.
        let shared = STAGING_BLOCK.min(self.batch);
        if bytes > shared / 4 {
            return Staged::new(&self.device, kind, bytes);
        }
        let mut s = self.staging.lock().unwrap();
        let open = &mut s.blocks[usize::from(kind == MemoryKind::DeviceLocal)];
        let at = |used: &u64| used.next_multiple_of(align);
        if !(open.as_ref()).is_some_and(|(b, used)| at(used) + bytes <= b.block.size()) {
            *open = Some((Staged::new(&self.device, kind, shared)?, 0));
        }
        let (from, used) = open.as_mut().expect("an open block");
        let at = at(used);
        *used = at + bytes;
        Ok(Staged {
            block: from.block.sub(at, bytes),
            memory: Arc::clone(&from.memory),
        })
    }

    /// A copy of `bytes` to stage.
    fn staged(&self, bytes: &[u8]) -> Result<Staged> {
        let to = self.piece(MemoryKind::Upload, bytes.len() as u64, PIECE_ALIGN)?;
        to.write(0, bytes);
        Ok(to)
    }

    fn stage_texture(&self, t: &Arc<Texture>, region: &TextureRegion, texels: &[u8]) -> Result<()> {
        self.stage(StagedCopy::Texture {
            src: self.staged(texels)?,
            texture: Arc::clone(t),
            region: *region,
        });
        Ok(())
    }

    /// Queues `copy` for the loading thread's next batch, its bytes in flight until that
    /// completes, and wakes the loading thread once the queued bytes reach a batch.
    fn stage(&self, copy: StagedCopy) {
        self.stage_all([copy]);
    }

    /// [`MountTask::stage`] for `copies`, which land in the same batch.
    fn stage_all(&self, copies: impl IntoIterator<Item = StagedCopy>) {
        let mut s = self.staging.lock().unwrap();
        let before = s.ticket.bytes();
        for copy in copies {
            s.ticket.add(copy.bytes());
            s.copies.push(copy);
        }
        if before < self.batch
            && s.ticket.bytes() >= self.batch
            && let Some(l) = self.loading.upgrade()
        {
            l.wake();
        }
    }

    /// Whether the copies staged since the last batch submit now: they hold staging bytes, and
    /// unless `any` those bytes reach a batch. Discards alone free no room, so they wait for
    /// copies or the mount's end.
    pub(crate) fn batch_due(&self, any: bool) -> bool {
        let bytes = self.staging.lock().unwrap().ticket.bytes();
        bytes > 0 && (any || bytes >= self.batch)
    }
}

thread_local! {
    pub(crate) static PAGE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A mount's read from its file, waiting on the loading thread for room in the in-flight
/// limit.
pub(crate) struct MountRead {
    task: Arc<MountTask>,
    read: Box<dyn FnOnce(Option<Ticket>) + Send>,
}

impl MountRead {
    /// Starts the read, its `bytes` in flight until its placement has run; a read of a mount
    /// canceled or failed meanwhile ends unread.
    pub(crate) fn start(self, loading: &Arc<Loading>, bytes: u64) {
        let ticket = Ticket::new(loading, bytes);
        if self.task.live() {
            (self.read)(Some(ticket));
        } else {
            drop((self.read, ticket));
            self.task.end();
        }
    }
}

/// Bytes of the longest read that several fetches share.
const SHARED_READ: u64 = 1 << 20;

/// Where a fetched blob's bytes are.
#[derive(Clone, Copy)]
enum Fetched<'a> {
    /// In an archive in memory.
    Memory,
    /// In a piece of the file.
    Piece(&'a Piece),
    /// Decoded, from the archive's Metal IO file.
    Decoded(&'a [u8]),
}

/// Places what a mount fetched.
type Place = Box<dyn FnOnce(&Arc<MountTask>, Fetched<'_>) -> Result<()> + Send>;

/// Blobs for a mount to read and place.
struct Fetch {
    /// Where their stored bytes lie in the file.
    range: Range<u64>,
    /// The one blob, where it loads from the archive's Metal IO file instead.
    metal_io: Option<Blob>,
    /// Their decoded bytes, of which copies may be staged.
    staged: u64,
    place: Place,
}

impl Fetch {
    /// Reads and decodes `blob`, then places it with `then`, which may also fetch those of
    /// `next`, the blobs after it, that touch it in the file and fit in [`SHARED_READ`] with it,
    /// without a read of their own. Their placements `stage` copies or not.
    fn new(
        (blob, next): (Blob, &[Blob]),
        stage: bool,
        then: impl FnOnce(&Arc<MountTask>, &[u8]) -> Result<()> + Send + 'static,
    ) -> Self {
        let place = move |t: &Arc<MountTask>, from: Fetched<'_>| {
            let stored = match from {
                Fetched::Piece(p) => p.stored(&blob)?,
                Fetched::Memory => (t.archive().stored(&blob, None)).expect("an archive in memory"),
                Fetched::Decoded(bytes) => return then(t, bytes),
            };
            decoded(t.archive(), &blob, None, stored, |bytes| then(t, bytes?))
        };
        Self::of(blob, next, stage, Box::new(place))
    }

    /// Reads `first` and what touches it of `next`, for `place` to fetch them.
    fn of(first: Blob, next: &[Blob], stage: bool, place: Place) -> Self {
        let mut range = first.offset..end_of(&first);
        let mut raw = u64::from(first.raw_len);
        let metal_io = first.codec() == Codec::MetalIo;
        let in_file = next.iter().filter(|b| b.codec() != Codec::MetalIo);
        for b in in_file.filter(|_| !metal_io) {
            let touches = range.end..=range.end.next_multiple_of(SECTOR as u64);
            if touches.contains(&b.offset) && end_of(b) - range.start <= SHARED_READ {
                range.end = end_of(b);
                raw += u64::from(b.raw_len);
            }
        }
        Self {
            range,
            staged: if stage { raw } else { 0 },
            metal_io: metal_io.then_some(first),
            place,
        }
    }

    /// Places the blobs and ends one outstanding step of `t`.
    fn run(self, t: &Arc<MountTask>, from: Fetched<'_>) {
        t.step(|| (self.place)(t, from));
    }
}

/// What a read took in of a pack's file, which goes back to the read arena, and its room to the
/// in-flight limit, once its blobs are placed.
struct Piece {
    at: u64,
    bytes: AlignedBuf,
    _room: Option<Ticket>,
}

impl Piece {
    fn holds(&self, range: &Range<u64>) -> bool {
        self.at <= range.start && range.end <= self.at + self.bytes.len() as u64
    }

    fn stored(&self, b: &Blob) -> Result<&[u8]> {
        part_read(self.bytes.as_slice(), self.at, b.offset, b.stored_len)
    }
}

/// The reads of a mount's file that more blobs can be placed from.
#[derive(Default)]
struct Reads {
    /// What to place from each read that has yet to end, by its range, besides what it was queued
    /// for.
    joined: BTreeMap<(u64, u64), Vec<Fetch>>,
    /// The pieces that blobs are being placed from.
    pieces: Vec<Weak<Piece>>,
}

impl Reads {
    /// What joined the read of `range`, which took in `piece`.
    fn ended(&mut self, range: &Range<u64>, piece: &Arc<Piece>) -> Vec<Fetch> {
        self.pieces.retain(|p| p.strong_count() > 0);
        self.pieces.push(Arc::downgrade(piece));
        let joined = self.joined.remove(&(range.start, range.end));
        joined.unwrap_or_default()
    }

    /// The fetches that joined the read yet to end that holds `range`.
    fn joined(&mut self, range: &Range<u64>) -> Option<&mut Vec<Fetch>> {
        let before = self.joined.range_mut(..=(range.start, u64::MAX));
        let (&(_, end), joined) = before.last()?;
        (range.end <= end).then_some(joined)
    }
}

/// Where the stored bytes of `b` end in the file.
fn end_of(b: &Blob) -> u64 {
    b.offset + u64::from(b.stored_len)
}

/// Splits `fetches` into reads of whole sectors, in the order of the file: those that touch
/// share one, up to [`SHARED_READ`]. Those of the same bytes, as entries of the same content have,
/// share one of any length, unless their placements may stage copies, which would all wait for
/// room at once.
fn shared_reads(mut fetches: Vec<Fetch>) -> Vec<(Range<u64>, Vec<Fetch>)> {
    let sector = SECTOR as u64;
    fetches.sort_by_key(|f| f.range.start);
    let mut reads: Vec<(Range<u64>, Vec<Fetch>)> = Vec::new();
    for f in fetches {
        let start = f.range.start / sector * sector;
        let end = f.range.end.next_multiple_of(sector);
        match reads.last_mut() {
            Some((read, shared))
                if (f.staged == 0 && end <= read.end)
                    || (start <= read.end && end - read.start <= SHARED_READ) =>
            {
                read.end = read.end.max(end);
                shared.push(f);
            }
            _ => reads.push((start..end, vec![f])),
        }
    }
    reads
}

/// Blob `blob` of entry `entry`.
fn blob_of(archive: &Archive, entry: usize, blob: usize) -> Result<Blob> {
    let e = &archive.entries()[entry];
    let b = archive.blobs(e).get(blob).copied();
    Ok(b.ok_or(orr_pack::Error::Malformed("blob index outside its entry"))?)
}

/// The blobs of entry `entry`, blob 0 and the others, once it is checked to be of `class` in the
/// format this crate reads.
fn blobs_of(archive: &Archive, entry: usize, class: Class) -> Result<(Blob, &[Blob])> {
    let schema = class.schema().expect("built-in class format");
    let e = archive.expect(archive.entries()[entry].id, class as u16, schema)?;
    let others = archive.blobs(e).get(1..).unwrap_or_default();
    Ok((blob_of(archive, entry, 0)?, others))
}

/// Adds blob `blob` of entry `entry` to `fetches`, for [`fetch_all`] to run `then` with its decoded
/// bytes, of which it `stages` copies or not.
fn fetch(
    task: &Arc<MountTask>,
    fetches: &mut Vec<Fetch>,
    entry: usize,
    blob: usize,
    stages: bool,
    then: impl FnOnce(&Arc<MountTask>, &[u8]) -> Result<()> + Send + 'static,
) {
    match blob_of(task.archive(), entry, blob) {
        Ok(b) => fetches.push(Fetch::new((b, &[]), stages, then)),
        Err(e) => task.fail(e),
    }
}

/// Reads and decodes the blobs of `fetches` and places each on a worker. Blobs in a piece that
/// others are being placed from, as those that came with the blob whose placement calls this, need
/// no read, and neither do those in a read that has yet to end, unless their placement may stage
/// copies. A read from the file, or a blob in memory of which copies may be staged, waits for room
/// in the in-flight limit, which the bytes read from the file and the decoded bytes that may be
/// staged take until the placements have run; the decoded bytes stand in for those a placement
/// stages, which then take their own until their batch completes.
fn fetch_all(task: &Arc<MountTask>, fetches: Vec<Fetch>) {
    let Some(loading) = task.loading.upgrade() else {
        return;
    };
    let queue = |bytes: u64, read: Box<dyn FnOnce(Option<Ticket>) + Send>| {
        let task = Arc::clone(task);
        loading.send(Msg::MountRead(bytes, MountRead { task, read }));
    };
    if task.file.get().is_none() {
        for f in fetches {
            task.begin();
            let t = Arc::clone(task);
            let staged = f.staged;
            let place = move |room: Option<Ticket>| {
                t.spawn(move |t| {
                    f.run(t, Fetched::Memory);
                    drop(room);
                });
            };
            if staged > 0 {
                queue(staged, Box::new(place));
            } else {
                place(None);
            }
        }
        return;
    }
    let (metal_io, fetches): (Vec<_>, Vec<_>) =
        fetches.into_iter().partition(|f| f.metal_io.is_some());
    for f in metal_io {
        let b = f.metal_io.expect("a Metal IO blob");
        task.begin();
        let (source, t) = (task.source(), Arc::clone(task));
        let bytes = u64::from(b.raw_len) + f.staged;
        let read = move |room: Option<Ticket>| {
            read_decoded(&source, b, None, Queue::Mount, move |bytes| {
                t.step(|| (f.place)(&t, Fetched::Decoded(bytes?)));
                drop(room);
            });
        };
        queue(bytes, Box::new(read));
    }
    let (mut held, mut unread) = (Vec::new(), Vec::new());
    let mut reads = task.reads.lock().unwrap();
    let pieces: Vec<_> = reads.pieces.iter().filter_map(Weak::upgrade).collect();
    for f in fetches {
        if let Some(piece) = pieces.iter().find(|p| p.holds(&f.range)) {
            held.push((f, Arc::clone(piece)));
        } else if let Some(joined) = reads.joined(&f.range).filter(|_| f.staged == 0) {
            joined.push(f);
        } else {
            unread.push(f);
        }
    }
    let unread = shared_reads(unread);
    for (range, _) in &unread {
        reads.joined.entry((range.start, range.end)).or_default();
    }
    drop(reads);
    drop(pieces);
    let place = |t: &Arc<MountTask>, f: Fetch, piece: Arc<Piece>| {
        t.begin();
        t.spawn(move |t| f.run(t, Fetched::Piece(&piece)));
    };
    for (f, piece) in held {
        place(task, f, piece);
    }
    for (range, mut shared) in unread {
        task.begin();
        let len = range.end - range.start;
        let staged = shared.iter().map(|f| f.staged).sum::<u64>();
        let (source, t) = (task.source(), Arc::clone(task));
        let read = move |room: Option<Ticket>| {
            read_range(&source, range.start, len as usize, Queue::Mount, move |r| {
                let piece = match r {
                    Ok(bytes) => Arc::new(Piece {
                        at: range.start,
                        bytes,
                        _room: room,
                    }),
                    Err(e) => {
                        t.fail(e);
                        return t.end();
                    }
                };
                let last = shared.pop().expect("a blob to read");
                let joined = t.reads.lock().unwrap().ended(&range, &piece);
                for f in shared.into_iter().chain(joined) {
                    place(&t, f, Arc::clone(&piece));
                }
                last.run(&t, Fetched::Piece(&piece));
            });
        };
        queue(len + staged, Box::new(read));
    }
}

/// Reads blob `b`, which the loading queue decompresses (see [`MountTask::gpu_blob`]), into
/// staging and stages its decompression to `dst`, a multiple of 4 in a block of the mount, or
/// without one into scratch; a filtered blob decompresses into scratch of its own, from which
/// the undo of its filter writes there. Then runs `then` on a worker with where the blob lands;
/// the copies it returns, which read scratch, land in the decompression's batch. The read waits
/// for room in the in-flight limit, which its stored bytes and scratch take until their batch
/// completes.
fn fetch_gpu(
    task: &Arc<MountTask>,
    b: Blob,
    dst: Option<u64>,
    then: impl FnOnce(&Arc<MountTask>, u64) -> Result<Vec<StagedCopy>> + Send + 'static,
) {
    assert!(
        dst.is_none_or(|d| d.is_multiple_of(4)),
        "decompression to {dst:?}"
    );
    let Some(loading) = task.loading.upgrade() else {
        return;
    };
    task.begin();
    let source = task.source();
    let room = stored_room(&source, &b, None);
    let scratches = usize::from(dst.is_none()) + usize::from(b.filter() != Filter::None);
    let raw = u64::from(b.raw_len);
    let t = Arc::clone(task);
    let read = move |ticket: Option<Ticket>| {
        // At a sector, so that the read can go straight into it.
        let memory = t
            .piece(MemoryKind::Upload, room, SECTOR as u64)
            .and_then(|stored| {
                let scratch =
                    (0..scratches).map(|_| t.piece(MemoryKind::DeviceLocal, raw, PIECE_ALIGN));
                Ok((stored, scratch.collect::<Result<Vec<_>>>()?))
            });
        let (stored, scratch) = match memory {
            Ok(m) => m,
            Err(e) => {
                t.fail(e);
                t.end();
                return;
            }
        };
        let first = scratch.first().map(|s| s.gpu().address().0);
        let to = dst.or(first).expect("scratch without a destination");
        let decompressed = scratch.last().map_or(to, |s| s.gpu().address().0);
        let block = stored.block;
        let t2 = Arc::clone(&t);
        read_stored_into(
            &source,
            b,
            None,
            block,
            Queue::Mount,
            Box::new(move |read| {
                let t = t2;
                t.step(|| {
                    let (at, _) = read?;
                    let mut work = Decompressions::default();
                    work.add(t.archive(), &b, None, block.gpu() + at, decompressed, to);
                    let copies = then(&t, to)?;
                    let decompress = StagedCopy::Decompress {
                        stored,
                        scratch,
                        work,
                    };
                    t.stage_all(std::iter::once(decompress).chain(copies));
                    Ok(())
                });
                drop(ticket);
            }),
        );
    };
    let read = MountRead {
        task: Arc::clone(task),
        read: Box::new(read),
    };
    loading.send(Msg::MountRead(room + scratches as u64 * raw, read));
}

/// The copies of texture blob `blob`, which a decompression put at `src`, into `texture`:
/// each tile of its mips, all above the tail, of every layer.
fn texture_copies(
    info: &TextureInfo,
    texture: &Arc<Texture>,
    blob: usize,
    src: u64,
) -> Result<Vec<StagedCopy>> {
    let h = &info.header;
    let f = h.format()?;
    let layers = u32::from(h.layers);
    let tail = u32::from(h.tail_first_mip);
    let mut copies = Vec::new();
    let mut at = src;
    let copy = |src: u64, mip: u32, layer: u32, offset: [u32; 2], extent: [u32; 2], row: u32| {
        StagedCopy::Decompressed {
            src,
            texture: Arc::clone(texture),
            region: TextureRegion {
                mip,
                base_layer: layer,
                layers: 1,
                offset: [offset[0], offset[1], 0],
                extent: [extent[0], extent[1], 1],
            },
            row_texels: row,
        }
    };
    for mip in (0..u32::from(h.mip_count)).filter(|&m| h.mip_blob(m) == blob) {
        let [w, hh] = h.mip_size(mip);
        // `place_texture` leaves the tail's blob to the CPU.
        if mip >= tail {
            return Err(orr_pack::Error::Malformed("texture tail mip in a mip blob").into());
        }
        let [tw, th] = orr_pack::texture::tile_shape(f);
        let [gx, gy] = orr_pack::texture::tile_grid(h, mip);
        for layer in 0..layers {
            for ty in 0..gy {
                for tx in 0..gx {
                    let (x, y) = (tx * tw, ty * th);
                    let extent = [tw.min(w - x), th.min(hh - y)];
                    copies.push(copy(at, mip, layer, [x, y], extent, tw));
                    at += orr_pack::texture::TILE_BYTES as u64;
                }
            }
        }
    }
    debug_assert_eq!(at - src, info.blob_lens()[blob - 1] as u64);
    Ok(copies)
}

/// Copies texture blob `blob`, `b`, into `texture` after the loading queue decompresses it
/// (see [`fetch_gpu`]).
fn fetch_texture_blob(
    t: &Arc<MountTask>,
    (blob, b): (usize, Blob),
    info: &Arc<TextureInfo>,
    texture: &Arc<Texture>,
) {
    if info.blob_lens().get(blob - 1) != Some(&(b.raw_len as usize)) {
        t.fail(orr_pack::Error::Malformed("texture mip blob length").into());
        return;
    }
    let (info, texture) = (Arc::clone(info), Arc::clone(texture));
    fetch_gpu(t, b, None, move |_, src| {
        texture_copies(&info, &texture, blob, src)
    });
}

/// Loads texture blob `blob` into `texture` from the archive's Metal IO file.
fn load_texture_blob(
    t: &MountTask,
    blob: usize,
    (b, offset, file): (Blob, u64, Arc<IoFile>),
    info: &TextureInfo,
    texture: &Arc<Texture>,
) -> Result<()> {
    if info.blob_lens().get(blob - 1) != Some(&(b.raw_len as usize)) {
        return Err(orr_pack::Error::Malformed("texture mip blob length").into());
    }
    let copies = texture_copies(info, texture, blob, offset)?;
    t.stage_all(copies.into_iter().map(|c| match c {
        StagedCopy::Decompressed {
            src,
            texture,
            region,
            row_texels,
        } => StagedCopy::FileTexture {
            file: Arc::clone(&file),
            offset: src,
            texture,
            region,
            row_texels,
        },
        c => c,
    }));
    Ok(())
}

/// Fills `len` bytes at `at` of `block` from blob `blob` of entry `entry`: decompressed by the
/// loading queue where it can (see [`fetch_gpu`]), else added to `fetches` and decoded on the CPU.
/// Runs `then` once it is placed.
fn fetch_into(
    task: &Arc<MountTask>,
    fetches: &mut Vec<Fetch>,
    entry: usize,
    blob: usize,
    (block, at, len): (Block, u64, usize),
    what: &'static str,
    then: impl FnOnce(&Arc<MountTask>) -> Result<()> + Send + 'static,
) {
    let dst = block.gpu() + at;
    if let Some((b, offset, file)) = task.file_blob(entry, blob) {
        if b.raw_len as usize != len {
            task.fail(orr_pack::Error::Malformed(what).into());
            return;
        }
        task.stage(StagedCopy::File {
            file,
            offset,
            dst,
            bytes: len as u64,
        });
        task.begin();
        task.step(|| then(task));
        return;
    }
    if let Some(b) = task.gpu_blob(entry, blob).filter(|_| dst.is_multiple_of(4)) {
        if b.raw_len as usize != len {
            task.fail(orr_pack::Error::Malformed(what).into());
            return;
        }
        fetch_gpu(task, b, Some(dst), move |t, _| {
            then(t)?;
            Ok(Vec::new())
        });
        return;
    }
    fetch(task, fetches, entry, blob, task.staged, move |t, b| {
        if b.len() != len {
            return Err(orr_pack::Error::Malformed(what).into());
        }
        t.write(block, at, b)?;
        then(t)
    });
}

/// Starts a mount on the loading thread: the first reads of a file archive, or the parse of
/// a memory archive.
pub(crate) fn start(loading: &Arc<Loading>, ring: bool, task: Arc<MountTask>, source: PackSource) {
    task.ring.set(ring).expect("started once");
    match source {
        PackSource::Memory(bytes) => task.spawn(move |t| {
            t.step(|| {
                let archive = Archive::from_memory(bytes)?;
                if archive.header().metal_io().is_some() {
                    return Err(orr_pack::Error::MetalIo(
                        "an archive with a Metal IO file mounts only from its file".into(),
                    )
                    .into());
                }
                plan(t, archive)
            });
        }),
        PackSource::File(path) => {
            let file = match ArchiveFile::open(&path) {
                Ok(f) => Arc::new(f),
                Err(e) => {
                    task.fail(e.into());
                    task.end();
                    return;
                }
            };
            let _ = task.file.set(Arc::clone(&file));
            let buffers = loading.buffers().clone();
            task.spawn(move |t| {
                t.step(|| {
                    let mut head = buffers.take(Archive::HEAD_LEN);
                    file.reads.read(0, &mut head)?;
                    let range = Archive::toc_range(head.as_slice())?;
                    drop(head);
                    let mut toc = buffers.take(range.len as usize);
                    file.reads.read(range.offset, &mut toc)?;
                    let handle = file.archive.lock().unwrap().take().expect("archive handle");
                    let bytes = toc.as_slice().into();
                    // Its room in the arena is for the mount's reads.
                    drop(toc);
                    let archive = Archive::from_file(handle, &path, bytes)?;
                    if let Some(method) = archive.header().metal_io() {
                        open_metal_io(t, &archive, &path, method)?;
                    }
                    plan(t, archive)
                });
            });
        }
    }
}

/// Opens the device's handle of the Metal IO file of `archive`, the one at `path`.
fn open_metal_io(
    t: &MountTask,
    archive: &Archive,
    path: &std::path::Path,
    method: MetalIoMethod,
) -> Result<()> {
    if !t.device.caps().file_loads {
        return Err(orr_pack::Error::MetalIo(
            "the archive's Metal IO file loads only on a device with file loads".into(),
        )
        .into());
    }
    let io = t
        .device
        .open_io_file(&orr_pack::metal_io_path(path), Some(method))?;
    // The archive checked the file it opened; loads go through the device's own handle,
    // which may have opened a file renamed over the path since.
    let h = archive.header();
    let mut hash = [0; 32];
    t.device
        .read_io_file(&io, h.metal_io_len - hash.len() as u64, &mut hash)?;
    if hash != h.metal_io_hash.0 {
        return Err(orr_pack::Error::MetalIo(
            "the Metal IO file was not written with this archive".into(),
        )
        .into());
    }
    let _ = t.io.set(Arc::new(io));
    Ok(())
}

/// A neural texture set the mount decodes.
struct DecodedSet {
    entry: usize,
    id: AssetId,
    info: NeuralInfo,
    /// The blob of the weights it reads, and their constants.
    blob: u32,
    constants: Constants,
}

/// Entries and their blob 0, decoded, that [`plan`] reads first.
type Planned = Mutex<Vec<(usize, Vec<u8>)>>;

/// Queues the reads of every asset the mount makes resident: first of blob 0 of the materials, the
/// texture tile sets and the neural texture sets, which say how textures are placed, and of the
/// textures, which share it where they are alike. The last of them queues the others.
fn plan(t: &Arc<MountTask>, archive: Archive) -> Result<()> {
    let _zone = orr_gpu::zone!("plan mount");
    let archive = Arc::new(archive);
    let _ = t.archive.set(Arc::clone(&archive));
    let planned = Arc::new(Planned::default());
    let mut fetches = Vec::new();
    for (i, e) in archive.entries().iter().enumerate() {
        let Some(
            class @ (Class::Material
            | Class::TextureTiles
            | Class::NeuralTextureSet
            | Class::Texture),
        ) = Class::from_u16(e.class)
        else {
            continue;
        };
        let (blob, _) = blobs_of(&archive, i, class)?;
        let planned = Arc::clone(&planned);
        fetches.push(Fetch::new((blob, &[]), false, move |t, b| {
            planned.lock().unwrap().push((i, b.to_vec()));
            plan_rest(t, planned)
        }));
    }
    fetch_all(t, fetches);
    plan_rest(t, planned)
}

/// The rest of [`plan`], for the last of those who hold `planned`. With neural decoding, the
/// textures in a readable set's table get a link to the set, which kernels that decode
/// read in place of the texture, and the set's latents stream like the textures materials
/// bind. Latents of sets the mount does not decode stay out of it.
fn plan_rest(t: &Arc<MountTask>, planned: Arc<Planned>) -> Result<()> {
    let Some(planned) = Arc::into_inner(planned) else {
        return Ok(());
    };
    let _zone = orr_gpu::zone!("plan mount");
    let archive = t.archive();
    let mut planned = planned.into_inner().unwrap();
    planned.sort_unstable_by_key(|p| p.0);
    // The textures that materials bind, the tiles of their tile sets among them.
    let mut bound = HashSet::new();
    let mut materials = Vec::new();
    let of = |class: Class| {
        let entries = planned.iter().map(|(i, b)| (*i, &archive.entries()[*i], b));
        let of_class = entries.filter(move |(_, e, _)| e.class == class as u16);
        of_class.map(|(i, e, bytes)| (i, e.id, &bytes[..]))
    };
    for (_, id, bytes) in of(Class::Material) {
        let m = Material::from_bytes(bytes)?;
        bound.extend(m.textures.iter().map(|t| t.texture));
        materials.push((id, m));
    }
    t.placed.lock().unwrap().materials = materials;
    for (_, id, bytes) in of(Class::TextureTiles) {
        let set = TextureTiles::parse(bytes)?;
        if bound.contains(&id) {
            bound.extend(set.tiles.iter().map(|t| t.texture));
        }
        place_tiles(t, id, set)?;
    }
    // The neural texture sets the mount decodes, and the latents of the others, which nothing
    // reads.
    let mut sets = Vec::new();
    let mut unread_latents = HashSet::new();
    for (entry, id, bytes) in of(Class::NeuralTextureSet) {
        let info = NeuralInfo::parse(bytes)?;
        match neural::readable(&info).filter(|_| t.neural.is_some()) {
            Some((row, constants)) => sets.push(DecodedSet {
                entry,
                id,
                blob: row.blob,
                constants,
                info,
            }),
            None => {
                unread_latents.insert(info.header.latents);
            }
        }
    }
    let mut linked: HashMap<AssetId, (AssetId, NeuralTexture)> = HashMap::new();
    for s in &sets {
        bound.insert(s.info.header.latents);
        for tex in &s.info.textures {
            linked.entry(tex.texture).or_insert((s.id, *tex));
        }
    }
    let mut fetches = Vec::new();
    for (i, head) in &planned {
        let (i, e) = (*i, &archive.entries()[*i]);
        let id = e.id;
        if e.class != Class::Texture as u16 || unread_latents.contains(&id) {
            continue;
        }
        let stream = bound.contains(&id);
        let neural = linked.get(&id).copied();
        let head = head.clone();
        let place = move |t: &Arc<MountTask>, _: Fetched<'_>| {
            place_texture(t, i, id, &head, stream, neural)
        };
        // Its read takes in the mip tail; blob 0 may be another texture's, far from it.
        let blobs = archive.blobs(e);
        let tail = blobs[1..].iter().find(|b| b.is_mount());
        let first = *tail.unwrap_or(&blobs[0]);
        fetches.push(Fetch::of(first, &[], true, Box::new(place)));
    }
    for (i, e) in archive.entries().iter().enumerate() {
        let Some(class) = Class::from_u16(e.class) else {
            continue;
        };
        let id = e.id;
        type Then = Box<dyn FnOnce(&Arc<MountTask>, &[u8]) -> Result<()> + Send>;
        let then: Then = match class {
            Class::Mesh => Box::new(move |t, b| place_mesh(t, i, id, b)),
            Class::Cards => Box::new(move |t, b| place_cards(t, id, b)),
            Class::Model => Box::new(move |t, b| {
                let m = ModelInfo::parse(b)?;
                t.placed.lock().unwrap().models.push((id, m));
                Ok(())
            }),
            Class::Skeleton => Box::new(move |t, b| place_skeleton(t, id, b)),
            Class::Clip => Box::new(move |t, b| place_clip(t, i, id, b)),
            Class::Subd => Box::new(move |t, b| place_subd(t, i, id, b)),
            Class::Groom => Box::new(move |t, b| place_groom(t, i, id, b)),
            Class::Volume => Box::new(move |t, b| place_volume(t, i, id, b)),
            Class::Splats => Box::new(move |t, b| place_splats(t, i, id, b)),
            Class::InstancePage => Box::new(move |t, b| place_page(t, i, id, b)),
            Class::Layout => Box::new(move |t, b| {
                let layout = Arc::new(LayoutInfo::parse(b)?);
                t.placed.lock().unwrap().layouts.push((id, layout));
                Ok(())
            }),
            _ => continue,
        };
        fetches.push(Fetch::new(blobs_of(archive, i, class)?, t.staged, then));
    }
    for s in sets {
        let blob = blob_of(archive, s.entry, s.blob as usize)?;
        let then = move |t: &Arc<MountTask>, b: &[u8]| place_neural(t, &s, b);
        fetches.push(Fetch::new((blob, &[]), t.staged, then));
    }
    fetch_all(t, fetches);
    Ok(())
}

/// A neural texture set's decoder weights, converted into the device's layout in a block of
/// their own that also holds the set's record.
fn place_neural(t: &Arc<MountTask>, s: &DecodedSet, blob: &[u8]) -> Result<()> {
    let _zone = orr_gpu::zone!("place neural set");
    let p = t.neural.expect("sets are read with neural decoding");
    let net = Fp8Network::parse(blob)?;
    let mut w = neural::device_weights(&t.device, &s.info, &s.constants, &net, p)?;
    let record_at = w.bytes().len() as u64;
    let record_bytes = size_of::<NeuralSetGpu>() as u64;
    let block = t.block(record_at + record_bytes, "neural texture set")?;
    assert!(
        block.gpu().is_multiple_of(orr_gpu::MATRIX_ALIGN),
        "neural weights at {:#x}",
        block.gpu()
    );
    t.write(block, 0, w.bytes())?;
    w.record.weights = block.gpu();
    w.record.sampler = t.sampler;
    t.placed.lock().unwrap().neural.push(PlacedNeural {
        id: s.id,
        latents: s.info.header.latents,
        // SAFETY: the record's bytes in the set's block.
        record: unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(block.gpu() + record_at)) },
        gpu: w.record,
    });
    Ok(())
}

/// A volume's blob 0, then its majorants and every page, into one block laid out by
/// `VolumeInfo::resident_layout`.
fn place_volume(t: &Arc<MountTask>, entry: usize, id: AssetId, blob0: &[u8]) -> Result<()> {
    let _zone = orr_gpu::zone!("place volume");
    let info = VolumeInfo::parse(blob0)?;
    let layout = info.resident_layout();
    let block = t.block(layout.size, "volume")?;
    t.write(block, 0, &info.resident_head(&layout, block.gpu()))?;
    let r = VolumeRef {
        // SAFETY: the record is resident at the start of the mount's block.
        volume: unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(block.gpu())) },
        bounds: info.header.bounds(),
        grids: info.names.clone().into(),
    };
    t.placed.lock().unwrap().volumes.push((id, r));
    let cells = info.header.majorant_cells.iter().product::<u32>() as usize;
    let majorant_bytes = 4 * cells * info.grids.len();
    let at = layout.majorants;
    let majorants = (block, at, majorant_bytes);
    let mut fetches = Vec::new();
    fetch_into(
        t,
        &mut fetches,
        entry,
        1,
        majorants,
        "volume majorants",
        |_| Ok(()),
    );
    for (g, grid) in info.grids.iter().enumerate() {
        let per_page = grid.bricks_per_page();
        let count = grid.bricks.count as usize;
        for p in 0..grid.pages.count as usize {
            let bytes = (count - p * per_page).min(per_page) * grid.brick_bytes();
            let at = layout.page(&info, g, p);
            let blob = grid.pages.first as usize + p;
            fetch_into(
                t,
                &mut fetches,
                entry,
                blob,
                (block, at, bytes),
                "volume page",
                |_| Ok(()),
            );
        }
    }
    fetch_all(t, fetches);
    Ok(())
}

/// A subdivision cage's blob 0, then every page; the last page read builds the cage's
/// tables into a block of its own.
fn place_subd(t: &Arc<MountTask>, entry: usize, id: AssetId, blob0: &[u8]) -> Result<()> {
    let _zone = orr_gpu::zone!("place subdivision cage");
    struct Pending {
        info: SubdInfo,
        pages: Vec<Option<SubdPage>>,
        left: usize,
    }
    let info = SubdInfo::parse(blob0)?;
    let blobs: Vec<u32> = info.pages.iter().map(|p| p.blob).collect();
    let pending = Arc::new(Mutex::new(Pending {
        pages: vec![None; blobs.len()],
        left: blobs.len(),
        info,
    }));
    let mut fetches = Vec::new();
    for (k, blob) in blobs.into_iter().enumerate() {
        let pending = Arc::clone(&pending);
        fetch(
            t,
            &mut fetches,
            entry,
            blob as usize,
            t.staged,
            move |t, b| {
                let page = SubdPage::parse(b)?;
                let mut p = pending.lock().unwrap();
                p.pages[k] = Some(page);
                p.left -= 1;
                if p.left > 0 {
                    return Ok(());
                }
                let pages: Vec<SubdPage> = p.pages.drain(..).flatten().collect();
                let tables = CageTables::new(&p.info, &pages)?;
                drop(p);
                let a = t
                    .device
                    .gpu_malloc::<u8>(t.memory(), tables.len(), "subd cage")?;
                let base = a.gpu();
                let block = Block::of(&a);
                t.placed.lock().unwrap().blocks.push(a);
                t.write(block, 0, &tables.bytes(base))?;
                t.placed.lock().unwrap().cages.push(PlacedCage {
                    id,
                    cage: base.cast(),
                    points: tables.rest_points(base),
                    shape: tables.shape,
                });
                Ok(())
            },
        );
    }
    fetch_all(t, fetches);
    Ok(())
}

/// A groom's strands into a block of their own.
fn place_groom(t: &Arc<MountTask>, entry: usize, id: AssetId, blob0: &[u8]) -> Result<()> {
    let info = GroomInfo::parse(blob0)?;
    let mut fetches = Vec::new();
    fetch(t, &mut fetches, entry, 1, t.staged, move |t, b| {
        Strands::check(&info, b)?;
        let block = t.block(b.len() as u64, "groom")?;
        t.write(block, 0, b)?;
        // SAFETY: the strands are resident in the mount's block.
        let strands = unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(block.gpu())) };
        let groom = Groom::new(info, strands);
        let placed = PlacedGroom { id, groom };
        t.placed.lock().unwrap().grooms.push(placed);
        Ok(())
    });
    fetch_all(t, fetches);
    Ok(())
}

/// A field of splats, page by page, into memory of its own.
fn place_splats(t: &Arc<MountTask>, entry: usize, id: AssetId, blob0: &[u8]) -> Result<()> {
    let header = SplatsHeader::parse(blob0)?;
    let field = PlacingSplats::new(&t.device, header, t.memory())?;
    let blocks = field.blocks();
    t.placed.lock().unwrap().splats.push((id, field));
    let mut fetches = Vec::new();
    for p in 0..header.pages() {
        let splats = header.page(p);
        if let Some(blob) = header.harmonics_blob(p) {
            let each = 4 * header.harmonic_words();
            let room = (
                blocks.harmonics,
                (splats.start * each) as u64,
                splats.len() * each,
            );
            fetch_into(
                t,
                &mut fetches,
                entry,
                blob,
                room,
                "splat harmonics",
                |_| Ok(()),
            );
        }
        fetch(
            t,
            &mut fetches,
            entry,
            header.records_blob(p),
            t.staged,
            move |t, b| {
                let page: &[SplatGpu] = bytemuck::try_cast_slice(b)
                    .ok()
                    .filter(|page: &&[SplatGpu]| page.len() == splats.len())
                    .ok_or(orr_pack::Error::Malformed("splats"))?;
                blocks.write_boxes(splats.start, page);
                t.write(
                    blocks.splats,
                    (splats.start * size_of::<SplatGpu>()) as u64,
                    b,
                )
            },
        );
    }
    fetch_all(t, fetches);
    Ok(())
}

/// A skeleton's blob into a block of its own.
fn place_skeleton(t: &Arc<MountTask>, id: AssetId, blob: &[u8]) -> Result<()> {
    let info = SkeletonInfo::parse(blob)?;
    let block = t.block(blob.len() as u64, "skeleton")?;
    t.write(block, 0, blob)?;
    let resident = SkeletonRef {
        // SAFETY: the blob is resident in the mount's block.
        blob: unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(block.gpu())) },
        joint_count: info.joint_count() as u32,
        origin: info.origin,
    };
    let info = Arc::new(info);
    let skeleton = MountedSkeleton { resident, info };
    t.placed.lock().unwrap().skeletons.push((id, skeleton));
    Ok(())
}

/// A clip's header and samples (blobs 0 and 1) into one block.
fn place_clip(t: &Arc<MountTask>, entry: usize, id: AssetId, head: &[u8]) -> Result<()> {
    let (h, events) = clip::parse_head(head)?;
    let samples = u64::from(h.frame_count)
        * u64::from(h.joint_count)
        * size_of::<orr_pack::skeleton::Trs>() as u64;
    let header = bytemuck::bytes_of(&h);
    let at = (header.len() as u64).next_multiple_of(256);
    let block = t.block(at + samples.max(16), "clip")?;
    t.write(block, 0, header)?;
    // SAFETY: the blobs are resident in the mount's block.
    let ptr = |o: u64| unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(block.gpu() + o)) };
    let r = ClipRef {
        header: ptr(0),
        samples: ptr(at),
        skeleton: h.skeleton,
        joint_count: h.joint_count,
        frame_count: h.frame_count,
        sample_rate: h.sample_rate,
        duration: h.duration,
        events: events.into(),
    };
    t.placed.lock().unwrap().clips.push((id, r));
    let head = head.to_vec();
    let mut fetches = Vec::new();
    fetch(t, &mut fetches, entry, 1, t.staged, move |t, bytes| {
        Clip::parse(&head, bytes)?;
        t.write(block, at, bytes)
    });
    fetch_all(t, fetches);
    Ok(())
}

/// A card set's region, in a block of its own, which every mesh naming it reads.
fn place_cards(t: &Arc<MountTask>, id: AssetId, blob0: &[u8]) -> Result<()> {
    let set = CardSet::parse(blob0)?;
    let region = set.region();
    let block = t.block(region.len() as u64, "card set")?;
    t.write(block, 0, region)?;
    t.placed.lock().unwrap().card_sets.push(PlacedCards {
        id,
        region: block.gpu(),
        usage: set.header().usage,
        cards: set.card_count(),
        sections: set.header().sections,
        bytes: region.len() as u64,
    });
    Ok(())
}

/// Blob 0, then every page and the top node page of a mesh, into one block. The other node
/// pages stream where the mesh pages do and join the block otherwise: a resident page's groups
/// are drawn, so their leaves are resident too.
fn place_mesh(t: &Arc<MountTask>, entry: usize, id: AssetId, blob0: &[u8]) -> Result<()> {
    let _zone = orr_gpu::zone!("place mesh");
    let mut info = MeshInfo::parse(blob0)?;
    let header = info.header;
    let streams = streams_pages(&info);
    let pinned = if streams {
        header.pinned_pages as usize
    } else {
        info.pages.len()
    };
    let node_bytes = |p: &NodePage| p.node_count * size_of::<orr_pack::mesh::Node>() as u32;
    let mut size = (blob0.len() as u64).next_multiple_of(256);
    let mut place = |bytes: u64| {
        let at = size;
        size += bytes.next_multiple_of(256);
        at
    };
    let page_clusters_at = place(4 * (info.pages.len() as u64 + 1));
    let groups: Arc<[Group]> = std::mem::take(&mut info.groups).into();
    let (fine, cached) = if info.levels.is_empty() {
        accel::cut_rows(&info.cut_rows, &info.fine_keys, streams, t.traced)
    } else {
        Default::default()
    };
    let page_at: Vec<u64> = info.pages[..pinned]
        .iter()
        .map(|p| place(u64::from(p.resident_len)))
        .collect();
    let node_at: Vec<Option<u64>> = info
        .node_pages
        .iter()
        .map(|p| {
            (!streams || p.parent_page == NodePage::TOP).then(|| place(u64::from(node_bytes(p))))
        })
        .collect();
    let mut leaf_pages = vec![Vec::new(); info.pages.len()];
    for g in groups.iter().filter(|g| g.node_page != 0) {
        leaf_pages[g.page as usize].push(g.node_page);
    }
    let page_units = info
        .pages
        .iter()
        .zip(leaf_pages)
        .map(|(p, mut leaves)| {
            let deps = info
                .page_deps
                .get(p.deps.range())
                .ok_or(orr_pack::Error::Malformed("page dependencies"))?;
            leaves.sort_unstable();
            leaves.dedup();
            Ok((u64::from(p.resident_len), deps.to_vec(), leaves))
        })
        .collect::<Result<Vec<_>>>()?;
    let node_units = info
        .node_pages
        .iter()
        .map(|p| (p.blob, node_bytes(p), p.parent_page))
        .collect();
    let block = t.block(size, "mesh")?;
    t.write(block, 0, blob0)?;
    let depth = info
        .node_pages
        .is_empty()
        .then(|| hierarchy_depth(&info.nodes, &info.roots));
    let mut first = 0;
    let firsts: Vec<u32> = info
        .pages
        .iter()
        .map(|p| {
            let f = first;
            first += u32::from(p.cluster_count);
            f
        })
        .collect();
    let mut page_clusters = firsts.clone();
    page_clusters.push(first);
    t.write(
        block,
        page_clusters_at,
        bytemuck::cast_slice(&page_clusters),
    )?;
    let all_pages: Vec<StreamedPage> = info
        .pages
        .iter()
        .zip(&firsts)
        .map(|(p, &first)| StreamedPage {
            blob: p.blob,
            bytes: p.resident_len,
            first,
            clusters: u32::from(p.cluster_count),
            triangles: p.tri_count,
            vertices: p.vertex_count,
        })
        .collect();
    let level_ranges = info
        .levels
        .iter()
        .map(|l| (l.error, l.clusters.first, l.clusters.count))
        .collect();
    let mesh = {
        let mut placed = t.placed.lock().unwrap();
        placed.meshes.push(PlacedMesh {
            id,
            entry: entry as u32,
            blob0: block.gpu(),
            pages: vec![0; info.pages.len()],
            node_pages: vec![0; info.node_pages.len()],
            page_units,
            node_units,
            page_clusters: block.gpu() + page_clusters_at,
            cluster_count: first,
            sections: info.sections.len() as u32,
            section_flags: info.sections.iter().copied().map(cooked_section).collect(),
            header,
            ranks: [info.emissive.rank_count(), info.casters.rank_count()],
            opaque_casters: info
                .sections
                .iter()
                .any(|s| s.flags & Section::CASTER != 0 && s.class() == Some(SurfaceClass::Opaque)),
            cached_only: [&info.emissive, &info.casters].map(|t| t.widest > GATHERED_CLUSTERS),
            level_ranges,
            motion_levels: info.motion_levels.iter().map(|l| l.error).collect(),
            survivors: info.survivors.clone(),
            clusters: Vec::new(),
            micromaps: vec![None; info.pages.len()],
            parts: info.parts.clone(),
            shapes: info.shapes.clone(),
            shape_sections: info.shape_sections.clone(),
            elements: info.elements.clone(),
            card_sets: info.card_sets.clone(),
            card_reach: vec![0; info.card_sets.len()],
            depth,
            roots: info
                .roots
                .iter()
                .filter(|&&r| r != MeshHeader::NO_ROOT)
                .count() as u32,
            streamed: streams.then(|| all_pages.clone()),
            cached,
            groups: Arc::clone(&groups),
            all_pages,
            fine,
        });
        placed.meshes.len() - 1
    };
    let mut fetches = Vec::new();
    for (p, page) in info.pages[..pinned].iter().enumerate() {
        let (at, first, len) = (page_at[p], firsts[p], page.resident_len as usize);
        let groups = Arc::clone(&groups);
        fetch(
            t,
            &mut fetches,
            entry,
            page.blob as usize,
            t.staged,
            move |t, stored| {
                PAGE.with_borrow_mut(|resident| {
                    resident.resize(len, 0);
                    orr_pack::mesh::decode_page(stored, resident)?;
                    t.write(block, at, resident)?;
                    let view = PageView::new(resident, &header)?;
                    let h: PageHeader =
                        bytemuck::pod_read_unaligned(&resident[..size_of::<PageHeader>()]);
                    let records: Vec<Cluster> =
                        (0..view.cluster_count()).map(|i| view.cluster(i)).collect();
                    let (infos, micromap) = page_infos(&h, &header, &records, p as u32, &groups)?;
                    let reach = view.card_reach(header.card_sets.count as usize)?;
                    let clusters: Vec<(u32, ClusterInfo)> = (first..).zip(infos).collect();
                    let mut placed = t.placed.lock().unwrap();
                    let m = &mut placed.meshes[mesh];
                    for (r, page) in m.card_reach.iter_mut().zip(reach) {
                        *r = (*r).max(page);
                    }
                    m.pages[p] = block.gpu() + at;
                    m.clusters.extend(clusters);
                    m.micromaps[p] = micromap;
                    Ok(())
                })
            },
        );
    }
    for (n, node_page) in info.node_pages.iter().enumerate() {
        let Some(at) = node_at[n] else { continue };
        let len = node_page.node_count as usize * size_of::<orr_pack::mesh::Node>();
        let blob = node_page.blob as usize;
        fetch_into(
            t,
            &mut fetches,
            entry,
            blob,
            (block, at, len),
            "node page length",
            move |t| {
                t.placed.lock().unwrap().meshes[mesh].node_pages[n] = block.gpu() + at;
                Ok(())
            },
        );
    }
    fetch_all(t, fetches);
    Ok(())
}

/// Whether a mesh's pages past its pinned ones stream: a DAG mesh's do, unless it is skinned,
/// which reads cluster by cluster from mount.
fn streams_pages(info: &MeshInfo) -> bool {
    let h = &info.header;
    info.levels.is_empty()
        && h.attributes & MeshHeader::SKIN == 0
        && (h.pinned_pages as usize) < info.pages.len()
}

/// A page's clusters as the loading side keeps them, and its micromap region, from its
/// header and cluster records. Each cluster of a group at depth 0 of the mesh's `groups` is a
/// source cluster and every other one names a group, which the traversal reads; a card cluster
/// names one of the card sets of `mesh`.
pub(crate) fn page_infos(
    h: &PageHeader,
    mesh: &MeshHeader,
    clusters: &[Cluster],
    page: u32,
    groups: &[Group],
) -> Result<(Vec<ClusterInfo>, Option<PageMicromap>)> {
    let cards = |c: &&Cluster| c.flags & Cluster::CARDS != 0;
    if (clusters.iter().filter(cards)).any(|c| u32::from(c.card_set) >= mesh.card_sets.count) {
        return Err(orr_pack::Error::Malformed("cluster card set").into());
    }
    let first = groups.partition_point(|g| g.page < page);
    for g in groups[first..].iter().take_while(|g| g.page == page) {
        let at = usize::from(g.first_cluster)..;
        let Some(members) = clusters
            .get(at)
            .and_then(|c| c.get(..usize::from(g.cluster_count)))
        else {
            return Err(orr_pack::Error::Malformed("group outside its page").into());
        };
        let named = |c: &Cluster| match g.depth {
            0 => c.from_group == Cluster::SOURCE,
            _ => (c.from_group as usize) < groups.len(),
        };
        if !members.iter().all(named) {
            return Err(orr_pack::Error::Malformed("cluster group").into());
        }
    }
    let clusters = (0..)
        .zip(clusters)
        .map(|(i, c)| ClusterInfo::new(page, i, c))
        .collect();
    let micromap = PageMicromap::of(h);
    Ok((clusters, micromap))
}

fn gpu_format(vk_format: u32) -> Option<orr_gpu::Format> {
    use orr_gpu::Format as F;
    use orr_pack::texture::vk;
    Some(match vk_format {
        vk::R8_UNORM => F::R8Unorm,
        vk::R8G8_UNORM => F::Rg8Unorm,
        vk::R8G8B8A8_UNORM => F::Rgba8Unorm,
        vk::R8G8B8A8_SRGB => F::Rgba8Srgb,
        vk::A4R4G4B4_UNORM_PACK16 => F::A4r4g4b4Unorm,
        vk::R16_UNORM => F::R16Unorm,
        vk::R16_SNORM => F::R16Snorm,
        vk::R16_SFLOAT => F::R16Float,
        vk::R16G16_UNORM => F::Rg16Unorm,
        vk::R16G16_SFLOAT => F::Rg16Float,
        vk::R16G16B16A16_UNORM => F::Rgba16Unorm,
        vk::R16G16B16A16_SFLOAT => F::Rgba16Float,
        vk::R32_SFLOAT => F::R32Float,
        vk::R32G32_SFLOAT => F::Rg32Float,
        vk::R32G32B32A32_SFLOAT => F::Rgba32Float,
        vk::BC1_RGBA_UNORM => F::Bc1Unorm,
        vk::BC1_RGBA_SRGB => F::Bc1Srgb,
        vk::BC3_UNORM => F::Bc3Unorm,
        vk::BC3_SRGB => F::Bc3Srgb,
        vk::BC4_UNORM => F::Bc4Unorm,
        vk::BC4_SNORM => F::Bc4Snorm,
        vk::BC5_UNORM => F::Bc5Unorm,
        vk::BC5_SNORM => F::Bc5Snorm,
        vk::BC6H_UFLOAT => F::Bc6hUfloat,
        vk::BC6H_SFLOAT => F::Bc6hSfloat,
        vk::BC7_UNORM => F::Bc7Unorm,
        vk::BC7_SRGB => F::Bc7Srgb,
        _ => return None,
    })
}

/// A texture from blob 0: streamed when `stream` and it has mips above a mip tail, which
/// stays resident as the floor the residency clamp falls back to; else whole with every mip
/// copied in from its blob. Textures streamed are those the pack's materials bind and neural
/// sets' latents, which kernels sample through the footprint function's residency clamp. With
/// `neural`, the texture links to the set that stands in for it.
fn place_texture(
    t: &Arc<MountTask>,
    entry: usize,
    id: AssetId,
    blob0: &[u8],
    stream: bool,
    neural: Option<(AssetId, NeuralTexture)>,
) -> Result<()> {
    let _zone = orr_gpu::zone!("place texture");
    let info = Arc::new(TextureInfo::parse(blob0)?);
    let h = info.header;
    let format = gpu_format(h.vk_format).ok_or(Error::TextureFormat(h.vk_format))?;
    let mut desc = TextureDesc {
        kind: if h.kind == TextureHeader::CUBE {
            TextureKind::Cube
        } else {
            TextureKind::D2
        },
        format,
        extent: [h.width, h.height, 1],
        mips: u32::from(h.mip_count),
        layers: u32::from(h.layers),
        usage: TextureUsage::SAMPLED,
    };
    fits_device(t, entry, &desc)?;
    let mut neural = neural.map(|n| neural_link(t, n)).transpose()?;
    let has_tail = (1..h.mip_count).contains(&h.tail_first_mip);
    if stream && has_tail && place_streamed(t, entry, id, &info, &desc, &mut neural)? {
        return Ok(());
    }
    // Blobs the loading queue decompresses copy on it; the others the CPU writes, by host
    // copy where the texture allows one.
    // The tail, a mount blob in cooked packs, copies from the CPU.
    let tail = (h.tail_first_mip < h.mip_count).then(|| h.mip_blob(u32::from(h.tail_first_mip)));
    let gpu: Vec<_> = (1..h.blob_count())
        .map(|b| t.gpu_blob(entry, b).filter(|_| tail != Some(b)))
        .collect();
    let file: Vec<_> = (1..h.blob_count())
        .map(|b| t.file_blob(entry, b).filter(|_| tail != Some(b)))
        .collect();
    let host_copy =
        t.host_copy && gpu.iter().all(Option::is_none) && file.iter().all(Option::is_none);
    if host_copy {
        desc.usage |= TextureUsage::HOST_COPY;
    }
    let texture = Arc::new(t.device.create_texture(
        &desc,
        TextureMemory::Dedicated,
        "cooked texture",
    )?);
    let slot = ImageSlot::sampling(&t.device, &texture)?;
    t.placed.lock().unwrap().textures.push(PlacedTexture {
        id,
        texture: Arc::clone(&texture),
        slot,
        primaries: h.primaries,
        bytes: t.device.texture_requirements(&desc).0,
        stream: None,
        neural,
    });
    if !host_copy {
        t.stage(StagedCopy::Discard {
            texture: Arc::clone(&texture),
            stream: None,
        });
    }
    let mut fetches = Vec::new();
    for ((blob, gpu), file) in (1..).zip(gpu).zip(file) {
        if let Some(b) = gpu {
            fetch_texture_blob(t, (blob, b), &info, &texture);
            continue;
        }
        if let Some(file) = file {
            load_texture_blob(t, blob, file, &info, &texture)?;
            continue;
        }
        let (info, texture) = (Arc::clone(&info), Arc::clone(&texture));
        fetch(t, &mut fetches, entry, blob, !host_copy, move |t, bytes| {
            let h = &info.header;
            for mip in (0..u32::from(h.mip_count)).filter(|&m| h.mip_blob(m) == blob) {
                let [w, hh] = h.mip_size(mip);
                for layer in 0..u32::from(h.layers) {
                    let texels = info.mip_texels(bytes, mip, layer)?;
                    let region = TextureRegion {
                        mip,
                        base_layer: layer,
                        layers: 1,
                        offset: [0; 3],
                        extent: [w, hh, 1],
                    };
                    if host_copy {
                        t.device.host_copy_to_texture(&texture, &region, &texels)?;
                    } else {
                        t.stage_texture(&texture, &region, &texels)?;
                    }
                }
            }
            Ok(())
        });
    }
    fetch_all(t, fetches);
    Ok(())
}

/// A tile set's table, filled once its tiles have heap indices.
fn place_tiles(t: &Arc<MountTask>, id: AssetId, set: TextureTiles) -> Result<()> {
    let block = t.block(4 * set.words() as u64, "texture tiles")?;
    // SAFETY: the block holds the table.
    let table = unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(block.gpu())) };
    let tiles = PlacedTiles { id, set, table };
    t.placed.lock().unwrap().tiles.push(tiles);
    Ok(())
}

/// A neural link of its own for a texture that set `set` stands in for, its record (and the
/// texture's own stream record, should it not stream) in a block of their own.
fn neural_link(t: &Arc<MountTask>, (set, tex): (AssetId, NeuralTexture)) -> Result<NeuralLink> {
    let record_bytes = size_of::<NeuralTextureGpu>() as u64;
    let block = t.block(
        record_bytes + size_of::<TextureStreamGpu>() as u64,
        "neural texture record",
    )?;
    // SAFETY: both records are the block's bytes.
    let (record, own) = unsafe {
        (
            GpuPtr::from_address(orr_gpu::GpuAddress(block.gpu())),
            GpuPtr::from_address(orr_gpu::GpuAddress(block.gpu() + record_bytes)),
        )
    };
    Ok(NeuralLink {
        set,
        record,
        own,
        gpu: NeuralTextureGpu {
            set: GpuPtr::NULL,
            first: u32::from(tex.first_channel),
            count: u32::from(tex.channel_count.min(4)),
        },
        latents: None,
        latent_mips: Vec::new(),
    })
}

/// Fails, naming archive entry `entry`, when the device's limits leave out a texture of `desc`.
/// Vulkan guarantees an optimally tiled 2D image of a sampled format up to `maxImageDimension2D`
/// a side, `maxImageDimensionCube` with cube faces, and `maxImageArrayLayers` layers (Image
/// Creation Limits), and Metal states its limits per GPU family.
fn fits_device(t: &MountTask, entry: usize, desc: &TextureDesc) -> Result<()> {
    let limits = &t.device.caps().limits;
    let (side, which) = match desc.kind {
        TextureKind::Cube => (limits.max_image_extent_cube, "cube extent"),
        _ => (limits.max_image_extent_2d, "2D extent"),
    };
    let limit = if desc.extent[0].max(desc.extent[1]) > side {
        format!("{which} of {side}")
    } else if desc.layers > limits.max_image_layers {
        format!("layer limit of {}", limits.max_image_layers)
    } else {
        return Ok(());
    };
    let archive = t.archive();
    Err(Error::TextureLimit {
        entry: archive.name(&archive.entries()[entry]).to_string(),
        width: desc.extent[0],
        height: desc.extent[1],
        layers: desc.layers,
        limit,
    })
}

/// A streamed texture: a sparse image whose mip tails are bound at mount and filled from
/// the last blob, and whose tiles above them stream; its stream record points at `neural`,
/// which it takes. False, placing nothing, when the device's tile layout differs from the
/// cooked one.
fn place_streamed(
    t: &Arc<MountTask>,
    entry: usize,
    id: AssetId,
    info: &Arc<TextureInfo>,
    desc: &TextureDesc,
    neural: &mut Option<NeuralLink>,
) -> Result<bool> {
    let h = info.header;
    let texture = t
        .device
        .create_texture(desc, TextureMemory::Sparse, "streamed texture")?;
    let layout = *texture.sparse_layout().expect("a sparse texture");
    let [tw, th] = orr_pack::texture::tile_shape(h.format()?);
    if layout.tail_first_mip != u32::from(h.tail_first_mip)
        || layout.tile_bytes != orr_pack::texture::TILE_BYTES as u64
        || layout.tile_extent[..2] != [tw, th]
    {
        return Ok(false);
    }
    let texture = Arc::new(texture);
    let neural = neural.take();
    let tail = u32::from(h.tail_first_mip);
    let grid = TileGrid::new(
        (0..tail).map(|m| layout.tiles(desc, m)).collect(),
        desc.layers,
    );
    let tails = layout.tails(desc);
    let tail_bytes = u64::from(tails) * layout.tail_bytes;
    let [cx, cy] = grid.cells();
    let cells = cx * cy * desc.layers;
    let record_bytes = size_of::<TextureStreamGpu>() as u64;
    let block = t.block(record_bytes + 4 * u64::from(cells), "texture stream")?;
    let map = vec![tail; cells as usize];
    t.write(block, record_bytes, bytemuck::cast_slice(&map))?;
    // SAFETY: the block starts with the record.
    let record = unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(block.gpu())) };
    let tails = match tail_bytes {
        0 => None,
        bytes => Some((
            tails,
            scene_malloc::<u8>(&t.device, MemoryPriority::High, bytes, "texture mip tails")?,
        )),
    };
    let slot = ImageSlot::sampling(&t.device, &texture)?;
    let stream = Arc::new(TexStream {
        texture: Arc::clone(&texture),
        index: slot.index,
        layout,
        grid,
        entry: entry as u32,
        blobs: (0..tail).map(|m| h.mip_blob(m) as u32).collect(),
        record,
        tails,
        neural: neural.as_ref().map_or(GpuPtr::NULL, |n| n.record),
    });
    t.placed.lock().unwrap().textures.push(PlacedTexture {
        id,
        texture: Arc::clone(&texture),
        slot,
        primaries: h.primaries,
        bytes: tail_bytes,
        stream: Some(Arc::clone(&stream)),
        neural: neural.map(|n| NeuralLink {
            own: GpuPtr::NULL,
            ..n
        }),
    });
    t.stage(StagedCopy::Discard {
        texture: Arc::clone(&texture),
        stream: Some(stream),
    });
    if tail < desc.mips {
        let info = Arc::clone(info);
        let mut fetches = Vec::new();
        fetch(
            t,
            &mut fetches,
            entry,
            h.mip_blob(tail),
            true,
            move |t, bytes| {
                let h = &info.header;
                for mip in tail..u32::from(h.mip_count) {
                    let [w, hh] = h.mip_size(mip);
                    for layer in 0..u32::from(h.layers) {
                        let texels = info.mip_texels(bytes, mip, layer)?;
                        let region = TextureRegion {
                            mip,
                            base_layer: layer,
                            layers: 1,
                            offset: [0; 3],
                            extent: [w, hh, 1],
                        };
                        t.stage_texture(&texture, &region, &texels)?;
                    }
                }
                Ok(())
            },
        );
        fetch_all(t, fetches);
    }
    Ok(true)
}

/// An instance page: blob 0 stays on the CPU; its records stream.
fn place_page(t: &Arc<MountTask>, entry: usize, id: AssetId, blob0: &[u8]) -> Result<()> {
    let _zone = orr_gpu::zone!("place instance page");
    let info = InstancePageInfo::parse(blob0)?;
    let a = t.archive();
    let blobs = a.blobs(&a.entries()[entry]);
    let bytes = blobs.get(1).map_or_default(|b| b.raw_len);
    let h = &info.header;
    if h.cell_log2 != t.accel.cell_log2 {
        return Err(Error::CellSize {
            page: id,
            found: h.cell_log2,
            expected: t.accel.cell_log2,
        });
    }
    h.exact_rows(bytes as usize)?;
    for w in 0..h.motion_windows() {
        let held = blobs.get(h.motion_blob(w) as usize).map(|b| b.raw_len);
        if held != Some(h.motion_window_bytes(w)) {
            return Err(orr_pack::Error::Malformed("motion rows").into());
        }
    }
    t.placed.lock().unwrap().pages.push(PlacedPage {
        id,
        info,
        entry: entry as u32,
        bytes,
    });
    Ok(())
}

/// A finished mount, handed to the render thread once its loading-queue work has landed.
pub(crate) struct Batch {
    mount: MountId,
    /// What its staged copies and builds signal.
    pub(crate) points: Vec<TimelinePoint>,
    result: Result<Resolved, Arc<Error>>,
}

impl Batch {
    pub(crate) fn landed(&self, device: &Device) -> bool {
        landed(device, &self.points)
    }
}

struct ResolvedMesh {
    id: AssetId,
    entry: u32,
    page_units: Vec<(u64, Vec<u32>, Vec<u32>)>,
    node_units: Vec<(u32, u32, u32)>,
    gpu: MeshGpu,
    page_addresses: Vec<u64>,
    /// A skinned mesh's skin table.
    skin_record: Option<SkinMeshGpu>,
    sections: u32,
    section_flags: Vec<u8>,
    /// A caster section of the opaque class.
    opaque_casters: bool,
    header: MeshHeader,
    levels: Vec<(f32, u32, u32)>,
    motion_levels: Vec<f32>,
    survivors: Vec<u16>,
    /// The clusters of its pinned pages, which come first, by mesh cluster index.
    clusters: Vec<ClusterInfo>,
    micromaps: Vec<Option<PageMicromap>>,
    /// Per page, its built micromap, 0 where it has none.
    page_micromaps: Vec<u64>,
    parts: Vec<Part>,
    shapes: Vec<ShapeRef>,
    /// Per entry of `shapes`, its shape mesh among the mount's.
    shape_meshes: Vec<usize>,
    shape_sections: Vec<u32>,
    elements: Vec<Element>,
    /// [`MeshInfo::card_sets`]; per entry the mount's card set it is, and its row of
    /// `SceneRoot::card_sets`.
    card_set_refs: Vec<CardSetRef>,
    /// [`PlacedMesh::card_reach`].
    card_reach: Vec<u32>,
    card_sets: Vec<u32>,
    card_rows: Vec<CardSetGpu>,
    /// Per entry of `card_sets`, its built micromap, 0 where none is.
    card_micromaps: Vec<u64>,
    /// The cluster id of mesh cluster 0: its pinned pages' clusters take the ids that follow.
    cluster_base: u32,
    /// Resident cluster table entries of its pinned pages' clusters, from `cluster_base` on.
    refs: Vec<ClusterRef>,
    /// Their CLAS, 0 where the device builds none.
    clas: Vec<u64>,
    rt: MeshRt,
    depth: Option<u32>,
    roots: u32,
    streamed: Option<Vec<StreamedPage>>,
    cached: Vec<CutRow>,
    non_opaque: Vec<bool>,
    groups: Arc<[Group]>,
    all_pages: Vec<StreamedPage>,
    fine: Vec<CutRow>,
    animated: accel::Animated,
}

impl ResolvedMesh {
    /// How page `p` starts: pinned up to `pinned_pages`; past it absent in a mesh whose pages
    /// stream, and locked otherwise, as the mount's acceleration structures reference it.
    fn page_start(&self, p: usize) -> Start {
        if p < self.header.pinned_pages as usize {
            Start::Pinned
        } else if self.streamed.is_some() {
            Start::Absent
        } else {
            Start::Locked
        }
    }

    /// The bytes page `p` takes of the budget.
    fn page_bytes(&self, p: usize) -> u64 {
        self.page_units[p].0.next_multiple_of(256)
    }

    /// How a node page with parent page `parent` starts.
    fn node_start(&self, parent: u32) -> Start {
        if parent == NodePage::TOP || self.streamed.is_none() {
            Start::Pinned
        } else {
            Start::Absent
        }
    }
}

struct ResolvedModel {
    id: AssetId,
    mesh: Option<usize>,
    cage: Option<usize>,
    groom: Option<usize>,
    skeleton: Option<AssetId>,
    /// Its skeleton's joints; 0 without a skeleton.
    joints: u32,
    /// Indices into `Resolved::materials`, one per section.
    materials: Vec<usize>,
    bounds: Aabb,
    /// Index into `Resolved::models` of its `ModelHeader::stand_in`.
    stand_in: Option<usize>,
}

impl ResolvedMesh {
    /// The most a copy of a model of the mesh asks of the work lists in a frame.
    ///
    /// A traversal pass visits a hierarchy node once for a copy, and a group's leaf writes an
    /// item per 32 of the group's clusters at most; a cut holds a cluster once. A copy of
    /// discrete levels draws one level, in items of up to 32 clusters of one page, and gathers
    /// no cut. A skinned copy's candidates are the clusters its skinning took, an item each at
    /// most. However coarse it draws, a copy's first pass visits its hierarchy's roots, and it
    /// writes an item: its coarsest level's where it has levels. A copy of discrete levels whose
    /// level places elements queues them 64 to a node.
    fn copy_work(&self, meshes: &[ResolvedMesh]) -> CopyWork {
        let items = |clusters: u32| clusters.div_ceil(32);
        let mut work = if self.levels.is_empty() {
            let paged: u64 = self
                .node_units
                .iter()
                .map(|&(_, bytes, _)| u64::from(bytes))
                .sum();
            let paged = paged / size_of::<orr_pack::mesh::Node>() as u64;
            let nodes = self.header.nodes.count + paged as u32;
            CopyWork {
                nodes,
                items: self
                    .groups
                    .iter()
                    .map(|g| items(u32::from(g.cluster_count)))
                    .sum(),
                clusters: self.gpu.cluster_count,
                rt_clusters: self.gpu.cluster_count,
                rt_blas: 1,
                rt_nodes: nodes,
                rt_first_nodes: self.roots,
                first_nodes: self.roots,
                first_items: 1,
            }
        } else {
            let span = |m: &ResolvedMesh, first: u32, count: u32| {
                let end = first + count;
                let of_page = |p: &StreamedPage| {
                    let shared = end
                        .min(p.first + p.clusters)
                        .saturating_sub(first.max(p.first));
                    items(shared)
                };
                m.all_pages.iter().map(of_page).sum::<u32>()
            };
            // Per shape mesh and level of it: its items and clusters.
            let mut shape_spans: FxHashMap<(usize, usize), (u32, u32)> = FxHashMap::default();
            // A level draws its own clusters and, where it holds them on runs, each element's
            // shape mesh at the level `element_level` takes.
            // Rays alone meet a level only there for copies refused their run.
            let drawn = &self.levels[..self.gpu.selectable as usize];
            let levels: Vec<(u32, u32)> = (drawn.iter().enumerate())
                .map(|(li, &(error, first, count))| {
                    let own = (span(self, first, count), count);
                    if li >= self.gpu.element_levels as usize {
                        return own;
                    }
                    self.elements.iter().fold(own, |(i, c), e| {
                        let k = self.shape_meshes[e.shape as usize];
                        let shape = &meshes[k];
                        let level = element_level(error, &shape.levels, e.scale);
                        let (items, clusters) =
                            *shape_spans.entry((k, level)).or_insert_with(|| {
                                let (_, first, count) = shape.levels[level];
                                (span(shape, first, count), count)
                            });
                        (i + items, c + clusters)
                    })
                })
                .collect();
            let placing = |level: usize| match level < self.gpu.element_levels as usize {
                true => (self.elements.len() as u32).div_ceil(64),
                false => 0,
            };
            CopyWork {
                nodes: placing(0),
                first_nodes: placing(drawn.len() - 1),
                items: levels.iter().map(|l| l.0).max().unwrap_or(0),
                clusters: levels.iter().map(|l| l.1).max().unwrap_or(0),
                first_items: levels.iter().map(|l| l.0).min().unwrap_or(0),
                ..CopyWork::default()
            }
        };
        if self.header.attributes & MeshHeader::SKIN != 0 {
            work.items = work.items.max(work.clusters);
            work.first_items = work.first_items.min(1);
        }
        work
    }
}

/// `orr_scene.tables` `element_level` of a discrete level of error `error` for an element of
/// scale `scale` that places a shape mesh of `levels` (error, first cluster, cluster count): its
/// coarsest level within the error.
fn element_level(error: f32, levels: &[(f32, u32, u32)], scale: f32) -> usize {
    (1..levels.len())
        .rfind(|&j| levels[j].0 * scale <= error)
        .unwrap_or(0)
}

/// A mount's assets with every reference between them resolved inside the pack.
struct Resolved {
    source: Arc<BlobSource>,
    blocks: Vec<Allocation<u8>>,
    textures: Vec<PlacedTexture>,
    materials: Vec<ResolvedMaterial>,
    meshes: Vec<ResolvedMesh>,
    models: Vec<ResolvedModel>,
    pages: Vec<PlacedPage>,
    skeletons: Vec<(AssetId, MountedSkeleton)>,
    clips: Vec<(AssetId, ClipRef)>,
    cages: Vec<PlacedCage>,
    grooms: Vec<PlacedGroom>,
    volumes: Vec<(AssetId, VolumeRef)>,
    splats: Vec<(AssetId, PlacingSplats)>,
    fields: BTreeMap<AssetId, Arc<SplatField>>,
    neural: Vec<PlacedNeural>,
    /// Tile tables and what they hold.
    tiles: Vec<(GpuPtr<u32>, Vec<u32>)>,
    layouts: Vec<(AssetId, Arc<LayoutInfo>)>,
    card_sets: Vec<PlacedCards>,
    accel: MountAccel,
    /// Resident cluster id ranges taken for the mount's meshes.
    cluster_ranges: Vec<(u32, u32)>,
}

fn resolve(source: BlobSource, p: Placed, device: &Device) -> Result<Resolved> {
    let _zone = orr_gpu::zone!("resolve mount");
    let missing = |id| Error::Pack(orr_pack::Error::Missing(id));
    let mut textures: HashMap<AssetId, BoundTexture> = p
        .textures
        .iter()
        .map(|t| {
            let b = BoundTexture {
                index: t.slot.index,
                primaries: t.primaries,
                ..BoundTexture::NONE
            };
            (t.id, b)
        })
        .collect();
    let mut tiles = Vec::with_capacity(p.tiles.len());
    let mut sets = Vec::with_capacity(p.tiles.len());
    for s in &p.tiles {
        let mut shared: Option<BoundTexture> = None;
        let mut mixed = false;
        let words = s
            .set
            .table(|id| {
                let b = textures.get(&id)?;
                mixed |= b.primaries != shared.get_or_insert(*b).primaries;
                Some(b.index.0)
            })
            .map_err(missing)?;
        if mixed {
            return Err(orr_pack::Error::Malformed("texture tiles of mixed primaries").into());
        }
        let bound = BoundTexture {
            tiles: s.table,
            ..shared.expect("a tile set has tiles")
        };
        sets.push((s.id, bound));
        tiles.push((s.table, words));
    }
    textures.extend(sets);
    let materials = p
        .materials
        .iter()
        .map(|(id, m)| {
            let mut bound = [BoundTexture::NONE; slot::COUNT];
            for (b, t) in bound.iter_mut().zip(&m.textures) {
                if t.texture != AssetId::NONE {
                    *b = BoundTexture {
                        sampler: device.sampler(&binding_sampler(t))?,
                        ..*textures.get(&t.texture).ok_or_else(|| missing(t.texture))?
                    };
                }
            }
            Ok((*id, MaterialGpu::new(m, &bound), m.back))
        })
        .collect::<Result<Vec<_>>>()?;
    let material_index: HashMap<AssetId, usize> = materials
        .iter()
        .enumerate()
        .map(|(i, (id, ..))| (*id, i))
        .collect();
    let materials: Vec<ResolvedMaterial> = materials
        .into_iter()
        .map(|(id, m, back)| {
            let back = (back != AssetId::NONE)
                .then(|| {
                    material_index
                        .get(&back)
                        .copied()
                        .ok_or_else(|| missing(back))
                })
                .transpose()?;
            Ok((id, m, back))
        })
        .collect::<Result<_>>()?;
    let mut meshes: Vec<ResolvedMesh> = p
        .meshes
        .into_iter()
        .map(|mut m| {
            m.clusters.sort_by_key(|(i, _)| *i);
            let clusters: Vec<ClusterInfo> = m.clusters.into_iter().map(|(_, c)| c).collect();
            let mut page_addresses = m.pages;
            let pages = page_addresses.len() as u32;
            let node_pages = m.node_pages.len() as u32;
            page_addresses.extend(m.node_pages);
            let table = |span: orr_pack::Span| {
                if span.count == 0 {
                    return GpuPtr::NULL;
                }
                // SAFETY: a table of blob 0, resident in the mount's block.
                unsafe {
                    GpuPtr::from_address(orr_gpu::GpuAddress(m.blob0 + u64::from(span.first)))
                }
            };
            let sets = |s: orr_pack::mesh::SetSpans, count: u32, cached: bool| SetTablesGpu {
                sets: table(s.sets).cast(),
                ranks: table(s.ranks).cast(),
                clusters: table(s.clusters).cast(),
                cdf: table(s.cdf).cast(),
                index: table(s.index).cast(),
                nodes: table(s.nodes).cast(),
                count,
                cached: u32::from(cached),
            };
            let element_levels = match m.header.merge_level {
                l if m.header.elements.count != 0 && l != MeshHeader::NO_MERGE_LEVEL => {
                    u32::from(l)
                }
                _ => m.header.levels.count,
            };
            ResolvedMesh {
                id: m.id,
                entry: m.entry,
                page_units: m.page_units,
                node_units: m.node_units,
                // SAFETY: blob 0 of the mesh and its page cluster table, resident in the
                // mount's block.
                gpu: unsafe {
                    MeshGpu {
                        // A diagonal sum may overflow even when each coordinate is finite.
                        projections: if m.header.projections.iter().flatten().all(|x| x.is_finite())
                        {
                            table(orr_pack::Span {
                                first: std::mem::offset_of!(MeshHeader, projections) as u32,
                                count: 13,
                            })
                            .cast()
                        } else {
                            GpuPtr::NULL
                        },
                        page_clusters: GpuPtr::from_address(orr_gpu::GpuAddress(m.page_clusters)),
                        levels: table(m.header.levels).cast(),
                        page_count: pages,
                        node_page_count: node_pages,
                        cluster_count: m.cluster_count,
                        level_count: m.header.levels.count,
                        position_step: m.header.step(),
                        attributes: u32::from(m.header.attributes),
                        merge_error: m.header.merge_error,
                        group_count: m.header.groups.count,
                        rt_cut_count: 0,
                        part_count: m.header.parts.count.max(1),
                        rt_cuts: GpuPtr::NULL,
                        parts: GpuPtr::NULL,
                        masks: GpuPtr::NULL,
                        first_animated: 0,
                        animated_parts: 0,
                        mask_count: 0,
                        animated_sections: 0,
                        nodes: table(m.header.nodes),
                        node_table: table(m.header.node_pages),
                        groups: table(m.header.groups),
                        roots: table(m.header.roots).cast(),
                        root_count: m.header.roots.count,
                        pinned_pages: if m.streamed.is_some() {
                            m.header.pinned_pages
                        } else {
                            pages
                        },
                        skin: GpuPtr::NULL,
                        edit: GpuPtr::NULL,
                        pages: 0,
                        node_pages: 0,
                        fine_cuts: 0,
                        section_count: m.sections,
                        opaque_sections: m.header.opaque_sections,
                        layer_sections: m.header.layer_sections,
                        dielectric_sections: dielectric_sections(&m.section_flags),
                        still_arc: m.header.still_arc,
                        emissive: sets(m.header.emissive, m.ranks[0], m.cached_only[0]),
                        casters: sets(m.header.casters, m.ranks[1], m.cached_only[1]),
                        motion_levels: table(m.header.motion_levels).cast(),
                        joint_motion: table(m.header.joint_motion).cast(),
                        survivors: table(m.header.survivors).cast(),
                        motion_level_count: m.header.motion_levels.count,
                        motion_joints: m
                            .header
                            .survivors
                            .count
                            .checked_div(m.header.motion_levels.count)
                            .unwrap_or(0),
                        joints: table(m.header.joints).cast(),
                        deepest_joint: m.header.deepest_joint,
                        run_parts: 0,
                        part_groups: GpuPtr::NULL,
                        level_groups: GpuPtr::NULL,
                        shape_sections: table(m.header.shape_sections).cast(),
                        bounds: table(orr_pack::Span {
                            first: std::mem::offset_of!(MeshHeader, bounds) as u32,
                            count: 6,
                        })
                        .cast(),
                        elements: 0,
                        element_count: m.header.elements.count,
                        element_levels,
                        card_sets: 0,
                        // A DAG's follow its cached cuts.
                        selectable: u32::from(m.header.selectable_levels),
                        whole_cut: element_levels,
                    }
                },
                page_addresses,
                skin_record: None,
                sections: m.sections,
                section_flags: m.section_flags,
                opaque_casters: m.opaque_casters,
                header: m.header,
                levels: m.level_ranges,
                motion_levels: m.motion_levels,
                survivors: m.survivors,
                clusters,
                micromaps: m.micromaps,
                page_micromaps: Vec::new(),
                parts: m.parts,
                shapes: m.shapes,
                shape_meshes: Vec::new(),
                shape_sections: m.shape_sections,
                elements: m.elements,
                card_rows: (m.card_sets.iter())
                    .map(|r| CardSetGpu {
                        region: GpuPtr::NULL,
                        sections: table(orr_pack::Span {
                            first: m.header.card_sections.first + 4 * r.sections.first,
                            count: r.sections.count,
                        })
                        .cast(),
                        cards: 0,
                        _pad: 0,
                    })
                    .collect(),
                card_set_refs: m.card_sets,
                card_reach: m.card_reach,
                card_sets: Vec::new(),
                card_micromaps: Vec::new(),
                cluster_base: 0,
                refs: Vec::new(),
                clas: Vec::new(),
                rt: MeshRt::default(),
                depth: m.depth,
                roots: m.roots,
                streamed: m.streamed,
                cached: m.cached,
                non_opaque: Vec::new(),
                groups: m.groups,
                all_pages: m.all_pages,
                fine: m.fine,
                animated: accel::Animated::default(),
            }
        })
        .collect();
    let mesh_index: HashMap<AssetId, usize> =
        meshes.iter().enumerate().map(|(i, m)| (m.id, i)).collect();
    // A shape mesh is cooked into the pack of every mesh that places it.
    for i in 0..meshes.len() {
        let shape_meshes = (meshes[i].shapes.iter())
            .map(|s| {
                let k = *mesh_index.get(&s.mesh).ok_or_else(|| missing(s.mesh))?;
                let shape = &meshes[k];
                if shape.header.attributes & MeshHeader::SHAPE == 0
                    || shape.sections != s.sections.count
                {
                    return Err(orr_pack::Error::Malformed("shape mesh").into());
                }
                Ok(k)
            })
            .collect::<Result<Vec<_>>>()?;
        meshes[i].shape_meshes = shape_meshes;
    }
    // A card set is cooked into the pack of every mesh that names it.
    let card_index: HashMap<AssetId, usize> = (p.card_sets.iter().enumerate())
        .map(|(i, s)| (s.id, i))
        .collect();
    for m in &mut meshes {
        for ((r, row), &reach) in (m.card_set_refs.iter().zip(&mut m.card_rows)).zip(&m.card_reach)
        {
            let k = *card_index.get(&r.set).ok_or_else(|| missing(r.set))?;
            let set = &p.card_sets[k];
            if reach > set.cards {
                return Err(orr_pack::Error::Malformed("cluster card index").into());
            }
            if set.sections != r.sections.count {
                return Err(orr_pack::Error::Malformed("card set sections").into());
            }
            m.card_sets.push(k as u32);
            // SAFETY: the set's region, resident in the mount's block.
            row.region = unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(set.region)) };
            row.cards = set.cards;
        }
    }
    let model_index: HashMap<AssetId, usize> = (p.models.iter().enumerate())
        .map(|(i, (id, _))| (*id, i))
        .collect();
    let models = p
        .models
        .iter()
        .map(|(id, m)| {
            let held = |id: AssetId, find: &dyn Fn(AssetId) -> Option<usize>| match id {
                AssetId::NONE => Ok(None),
                k => find(k).map(Some).ok_or_else(|| missing(k)),
            };
            let mesh = held(m.header.mesh, &|k| mesh_index.get(&k).copied())?;
            let cage = held(m.header.subd, &|k| p.cages.iter().position(|c| c.id == k))?;
            let groom = held(m.header.groom, &|k| p.grooms.iter().position(|g| g.id == k))?;
            let sections = mesh.map_or_default(|i| meshes[i].sections as usize)
                + cage.map_or_default(|i| p.cages[i].shape.sections as usize)
                + groom.map_or_default(|i| p.grooms[i].groom.sections.len());
            let empty = mesh.is_none() && cage.is_none() && groom.is_none();
            if empty || m.materials.len() != sections {
                return Err(orr_pack::Error::Malformed("model materials per section").into());
            }
            let materials = m
                .materials
                .iter()
                .map(|id| material_index.get(id).copied().ok_or_else(|| missing(*id)))
                .collect::<Result<Vec<_>>>()?;
            let (skeleton, joints) = match m.header.skeleton {
                AssetId::NONE => (None, 0),
                k => {
                    let mut skeletons = p.skeletons.iter();
                    let found = skeletons.find(|(id, _)| *id == k);
                    let (_, skeleton) = found.ok_or_else(|| missing(k))?;
                    (Some(k), skeleton.resident.joint_count)
                }
            };
            let stand_in = match m.header.stand_in {
                AssetId::NONE => None,
                k => Some(*model_index.get(&k).ok_or_else(|| missing(k))?),
            };
            Ok(ResolvedModel {
                id: *id,
                stand_in,
                mesh,
                cage,
                groom,
                skeleton,
                joints,
                materials,
                bounds: m.header.bounds,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // A copy whose elements find no room for their instances traces a form without any.
    for m in &models {
        let whole = |k: usize| {
            let mesh = &meshes[k];
            mesh.elements.is_empty() || mesh.gpu.element_levels < mesh.gpu.level_count
        };
        let plain = |i: usize| {
            let stand_in: &ResolvedModel = &models[i];
            stand_in.mesh.is_some_and(|k| meshes[k].elements.is_empty())
        };
        let stands = match m.stand_in {
            Some(i) => plain(i),
            None => m.mesh.is_none_or(whole),
        };
        if !stands {
            return Err(orr_pack::Error::Malformed("model stand-in").into());
        }
    }
    Ok(Resolved {
        source: Arc::new(source),
        blocks: p.blocks,
        textures: p.textures,
        materials,
        meshes,
        models,
        pages: p.pages,
        skeletons: p.skeletons,
        clips: p.clips,
        cages: p.cages,
        grooms: p.grooms,
        volumes: p.volumes,
        splats: p.splats,
        fields: BTreeMap::new(),
        neural: p.neural,
        tiles,
        layouts: p.layouts,
        card_sets: p.card_sets,
        accel: MountAccel::default(),
        cluster_ranges: Vec::new(),
    })
}

/// Points each neural set at its latents and each linked texture at its set.
fn link_neural(r: &mut Resolved) -> Result<()> {
    let missing = |id| Error::Pack(orr_pack::Error::Missing(id));
    for n in &mut r.neural {
        let latents = r
            .textures
            .iter()
            .find(|t| t.id == n.latents)
            .ok_or_else(|| missing(n.latents))?;
        let d = latents.texture.desc();
        if d.format != orr_gpu::Format::A4r4g4b4Unorm || d.layers != n.gpu.latent_layers {
            return Err(orr_pack::Error::Malformed("neural set latents").into());
        }
        n.gpu.latents = latents.slot.index;
    }
    let streams: HashMap<AssetId, Option<Arc<TexStream>>> = r
        .textures
        .iter()
        .map(|t| (t.id, t.stream.clone()))
        .collect();
    for t in &mut r.textures {
        let Some(l) = &mut t.neural else { continue };
        let n = r
            .neural
            .iter()
            .find(|n| n.id == l.set)
            .ok_or_else(|| missing(l.set))?;
        l.latents.clone_from(&streams[&n.latents]);
        l.latent_mips = n.gpu.color_mips[..n.gpu.mips as usize]
            .iter()
            .map(|m| m.latent_mip as u32)
            .collect();
        l.gpu.set = n.record;
    }
    Ok(())
}

/// Takes resident cluster ids for every mesh of `r` and builds their acceleration
/// structures after `wait`. Returns the points that the bind of the ids' entries and the build's
/// last work signal.
async fn build_accel(
    device: &Device,
    shared: &AccelShared,
    r: &mut Resolved,
    wait: Option<TimelinePoint>,
) -> Result<Vec<TimelinePoint>> {
    // Sections whose linked coverage decides every triangle at run time, and thin dielectric and
    // presence sections, whose every candidate goes to the ray's candidate handler. Solid glass
    // traces opaque (`CLUSTER_SOLID`).
    let mut non_opaque: Vec<Vec<bool>> = r
        .meshes
        .iter()
        .map(|m| vec![false; m.sections as usize])
        .collect();
    for model in &r.models {
        let Some(mesh) = model.mesh else { continue };
        let sections = r.meshes[mesh].sections as usize;
        for (section, &mi) in model.materials.iter().take(sections).enumerate() {
            let m = &r.materials[mi].1;
            let thin_dielectric = m.flags & material_flags::DIELECTRIC != 0
                && m.flags & material_flags::THIN_WALLED != 0;
            let layered = thin_dielectric || m.flags & material_flags::PRESENCE != 0;
            if layered || (m.surface != 0 && m.flags & material_flags::ALPHA_TESTED != 0) {
                non_opaque[mesh][section] = true;
            }
        }
    }
    // A shape mesh's section traces as the sections it shows do in every copy that places it.
    for (k, m) in r.meshes.iter().enumerate() {
        for (shape, &target) in m.shapes.iter().zip(&m.shape_meshes) {
            for (s, &own) in m.shape_sections[shape.sections.range()].iter().enumerate() {
                if non_opaque[k][own as usize] {
                    non_opaque[target][s] = true;
                }
            }
        }
    }
    for m in &mut r.meshes {
        let n = m.clusters.len() as u32;
        let base = shared.clusters.take(device, n)?;
        r.cluster_ranges.push((base, n));
        m.cluster_base = base;
    }
    let bound = shared.clusters.bind(device)?;
    let inputs: Vec<MeshInput<'_>> = r
        .meshes
        .iter()
        .zip(&non_opaque)
        .map(|(m, non_opaque)| MeshInput {
            header: &m.header,
            pages: &m.page_addresses[..m.gpu.page_count as usize],
            clusters: &m.clusters,
            micromaps: &m.micromaps,
            card_sets: &m.card_sets,
            levels: &m.levels,
            non_opaque,
            cluster_base: m.cluster_base,
            parts: &m.parts,
            shapes: &m.shapes,
            shape_sections: &m.shape_sections,
            elements: &m.elements,
            survivors: &m.survivors,
            motion_levels: m.motion_levels.len() as u32,
            cached: &m.cached,
            fine: &m.fine,
        })
        .collect();
    let refs: Vec<Vec<ClusterRef>> = inputs.iter().map(accel::cluster_refs).collect();
    let card_sets: Vec<CardSetInput> = (r.card_sets.iter())
        .map(|s| CardSetInput {
            region: s.region,
            usage: s.usage,
        })
        .collect();
    let built = accel::build(
        device,
        &shared.kernels,
        shared.limits,
        &card_sets,
        &inputs,
        wait,
    )
    .await?;
    let mut skins = Vec::with_capacity(inputs.len());
    for (input, templates) in inputs.iter().zip(&built.templates) {
        skins.push(if input.header.attributes & MeshHeader::SKIN != 0 {
            Some(skin::mesh_table(device, input, templates)?)
        } else {
            None
        });
    }
    drop(inputs);
    r.accel = built.accel;
    let meshes = r.meshes.iter_mut().zip(refs).zip(built.cuts).zip(skins);
    let meshes = meshes
        .zip(non_opaque)
        .zip(built.micromaps)
        .zip(built.card_micromaps);
    for ((((((m, refs), cuts), skin), non_opaque), micromaps), card_micromaps) in meshes {
        m.non_opaque = non_opaque;
        m.page_micromaps = micromaps;
        m.card_micromaps = card_micromaps;
        if let Some((table, record)) = skin {
            m.gpu.skin = table.gpu().cast();
            m.skin_record = Some(record);
            r.accel.skins.push(table);
        }
        m.refs = refs;
        m.clas = cuts.clas;
        m.gpu.rt_cuts = cuts.table;
        m.gpu.rt_cut_count = cuts.count;
        if m.levels.is_empty() {
            m.gpu.selectable = cuts.count;
        }
        m.gpu.parts = cuts.parts;
        m.gpu.part_groups = cuts.groups;
        m.gpu.level_groups = cuts.level_groups;
        m.gpu.first_animated = cuts.animated.first;
        m.gpu.animated_parts = cuts.animated.count;
        m.gpu.run_parts = if cuts.animated.clustered {
            cuts.animated.count
        } else {
            0
        };
        m.gpu.animated_sections = cuts.animated_sections;
        m.gpu.fine_cuts = cuts.fine;
        m.animated = cuts.animated;
        m.rt = cuts.rt;
    }
    Ok(bound.into_iter().chain(built.point).collect())
}

/// Records staged copies and discards, in their order, in one list on the copy queue, else the
/// loading queue, else the render queue, submitted after `wait`. None when there are none.
/// Decompressions are left to [`decompress`], which the list waits on.
pub(crate) fn submit_copies(
    device: &Device,
    copies: &[StagedCopy],
    wait: &[TimelinePoint],
) -> Result<Option<TimelinePoint>> {
    if copies.is_empty() {
        return Ok(None);
    }
    let kind = [QueueKind::Copy, QueueKind::Loading, QueueKind::Render]
        .into_iter()
        .find(|&k| device.queue(k).is_some())
        .expect("render queue");
    let queue = device.queue(kind).expect("chosen queue");
    let mut list = queue.command_list()?;
    list.label("copies");
    for c in copies {
        match c {
            StagedCopy::Decompress { .. } => {}
            StagedCopy::Decompressed {
                src,
                texture,
                region,
                row_texels,
            } => {
                // SAFETY: `src` lies inside the scratch of a decompression in `copies`.
                let src = unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(*src)) };
                list.copy_rows_to_texture(texture, region, src, *row_texels);
            }
            StagedCopy::Discard { texture, .. } => list.discard(texture),
            StagedCopy::Buffer { src, dst } => {
                // SAFETY: `dst` lies inside one of the mount's blocks.
                let dst = unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(*dst)) };
                list.copy(dst, src.gpu(), src.block.size());
            }
            StagedCopy::Texture {
                src,
                texture,
                region,
            } => list.copy_to_texture(texture, region, src.gpu()),
            StagedCopy::File {
                file,
                offset,
                dst,
                bytes,
            } => {
                // SAFETY: `dst` lies inside one of the mount's blocks.
                let dst = unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(*dst)) };
                list.load_from_file(file, *offset, dst, *bytes);
            }
            StagedCopy::FileTexture {
                file,
                offset,
                texture,
                region,
                row_texels,
            } => list.load_rows_to_texture_from_file(file, *offset, texture, region, *row_texels),
        }
    }
    Ok(Some(queue.submit(vec![list], wait)?))
}

/// Submits the copies `task` has staged since its last batch as one batch, after binding the
/// mip tails of the streamed textures it discards, and returns the work that frees their
/// staging and in-flight bytes once it completes. Each batch waits on the mount's latest bind,
/// so a texture's copies in later batches follow its bind as those in its first do. None when
/// nothing was staged, or the mount was canceled or failed, which drops its copies unsubmitted.
pub(crate) fn submit_staged<'a>(
    device: &'a Device,
    task: &Arc<MountTask>,
) -> Option<Resumable<'a>> {
    let (mut copies, ticket, bound) = {
        let mut s = task.staging.lock().unwrap();
        if s.copies.is_empty() {
            return None;
        }
        // The blocks go with their copies, when those have completed.
        s.blocks = Default::default();
        (std::mem::take(&mut s.copies), s.ticket.take(), s.bound)
    };
    if !task.live() {
        return None;
    }
    // Copies wait on the batch's decompressions, which run on a queue that runs shaders.
    let mut decompressed = None;
    let submitted = bind_tails(device, &copies).and_then(|binds| {
        let bound = binds.or(bound);
        decompressed = decompress(device, &task.accel.kernels.unfilter, &mut copies)?;
        let after = decompressed.as_ref().map(|d| d.1);
        let wait: Vec<_> = bound.into_iter().chain(after).collect();
        Ok((submit_copies(device, &copies, &wait)?, bound))
    });
    let point = match submitted {
        Ok((point, bound)) => {
            let point = point.expect("staged copies");
            let mut s = task.staging.lock().unwrap();
            s.bound = bound;
            s.last = Some(point);
            let file = |c: &StagedCopy| {
                matches!(c, StagedCopy::File { .. } | StagedCopy::FileTexture { .. })
            };
            if copies.iter().any(file) {
                s.file_loads.push(point);
            }
            s.points.extend(decompressed.as_ref().map(|d| d.1));
            s.points.push(point);
            point
        }
        Err(e) => {
            task.fail(e);
            // What a submitted decompression uses stays until it has run.
            let (tables, point) = decompressed?;
            return Some(Box::pin(async move {
                // The mount has failed already.
                let _ = completion(device, point).await;
                drop((copies, ticket, tables));
            }));
        }
    };
    let task = Arc::clone(task);
    Some(Box::pin(async move {
        if let Err(e) = completion(device, point).await {
            task.fail(e);
        }
        // The next batch can have the memory at once, so that loading doesn't allocate anew for
        // each batch while a frame, which collects what is freed, takes long.
        if let Some((tables, _)) = decompressed {
            tables.free_soon(point);
        }
        for c in copies {
            c.free_soon(point);
        }
        drop(ticket);
    }))
}

/// Submits the decompressions of `copies` on the loading queue, else the render queue. Returns
/// the upload memory of their tables, which stays until they have run, and the submission's
/// point; none when `copies` decompress nothing.
fn decompress(
    device: &Device,
    unfilter: &ComputePipeline,
    copies: &mut [StagedCopy],
) -> Result<Option<(Workspace, TimelinePoint)>> {
    let mut all = Decompressions::default();
    for c in copies {
        if let StagedCopy::Decompress { work, .. } = c {
            all.append(std::mem::take(work));
        }
    }
    if all.is_empty() {
        return Ok(None);
    }
    let mut memory = device.workspace();
    let tables = Block::of(memory.block(MemoryKind::Upload, all.bytes(device))?);
    let queue = [QueueKind::Loading, QueueKind::Render]
        .into_iter()
        .find_map(|k| device.queue(k))
        .expect("render queue");
    let mut list = queue.command_list()?;
    all.record(device, &mut list, unfilter, &tables);
    let point = queue.submit(vec![list], &[])?;
    Ok(Some((memory, point)))
}

/// Binds the mip tails of the streamed textures `copies` discards; none when they have none.
fn bind_tails(device: &Device, copies: &[StagedCopy]) -> Result<Option<TimelinePoint>> {
    let mut binds = SparseBinds::new();
    let mut any = false;
    for c in copies {
        let StagedCopy::Discard {
            stream: Some(s), ..
        } = c
        else {
            continue;
        };
        if let Some((tails, memory)) = &s.tails {
            for layer in 0..*tails {
                let at = u64::from(layer) * s.layout.tail_bytes;
                binds.tail(&s.texture, layer, Some((memory, at)))?;
                any = true;
            }
        }
    }
    Ok(if any {
        Some(device.bind_sparse(&binds)?)
    } else {
        None
    })
}

/// Ends a mount on the loading thread once its last staged copies are submitted: resolves its
/// assets, builds its acceleration structures after its copies and hands the batch to the
/// render thread.
pub(crate) fn finish<'a>(
    loading: &'a Loading,
    device: &'a Device,
    task: Arc<MountTask>,
) -> Resumable<'a> {
    Box::pin(async move { finish_mount(loading, device, &task).await })
}

async fn finish_mount(loading: &Loading, device: &Device, task: &MountTask) {
    let placed = std::mem::take(&mut *task.placed.lock().unwrap());
    let (copied, mut points, file_loads) = {
        let s = &mut *task.staging.lock().unwrap();
        let points = std::mem::take(&mut s.points);
        (s.last, points, std::mem::take(&mut s.file_loads))
    };
    // The builds read what these load, and Metal stops a queue's wait for loads that take long.
    for p in file_loads {
        if let Err(e) = completion(device, p).await {
            task.fail(e);
        }
    }
    let error = task.error.lock().unwrap().take();
    let state = match error {
        _ if task.cancel.load(Ordering::Relaxed) => Err(Error::Unmounted(task.id)),
        Some(e) => Err(e),
        None => Ok(()),
    };
    let mut ranges = Vec::new();
    let result = match state.and_then(|()| resolve(task.source(), placed, device)) {
        Ok(mut r) => {
            let built = build_resolved(device, task, copied, &mut r).await;
            ranges.clone_from(&r.cluster_ranges);
            built.map(|point| (point, r))
        }
        Err(e) => Err(e),
    };
    let result = match result {
        Ok((built, r)) => {
            points.extend(built);
            Ok(r)
        }
        Err(e) => {
            task.accel.clusters.free_all(&ranges);
            points.clear();
            Err(Arc::new(e))
        }
    };
    loading.push_batch(Batch {
        mount: task.id,
        points,
        result,
    });
}

/// Links a resolved mount's neural sets, takes what it placed from the budgets and builds its
/// acceleration structures after its last batch of staged copies, `copied`. Returns what that
/// work signals.
async fn build_resolved(
    device: &Device,
    task: &MountTask,
    copied: Option<TimelinePoint>,
    r: &mut Resolved,
) -> Result<Vec<TimelinePoint>> {
    link_neural(r)?;
    task.budget.take(task.id, placed_bytes(r))?;
    // Unmounting gives back what it finds taken, so what is taken after it goes back here.
    if task.cancel.load(Ordering::Relaxed) {
        task.budget.give_back(task.id);
        return Err(Error::Unmounted(task.id));
    }
    let built = build_fields(device, r, copied).await?;
    let accel = build_accel(device, &task.accel, r, built).await?;
    Ok(built.into_iter().chain(accel).collect())
}

/// Builds the acceleration structures of the splat fields of `r` after `wait`, one by one, as a
/// large one takes much memory while it builds. Returns the point the last of them signals, or
/// `wait` without any.
async fn build_fields(
    device: &Device,
    r: &mut Resolved,
    wait: Option<TimelinePoint>,
) -> Result<Option<TimelinePoint>> {
    let mut last = wait;
    let mut step = Step::new(device, accel::build_queue(device), wait);
    for (id, placing) in std::mem::take(&mut r.splats) {
        let built = placing.build(device, step.list()?)?;
        step.submit_and_wait().await?;
        let (field, full) = built.compact(device, step.list()?)?;
        last = Some(step.submit()?);
        drop(full);
        r.fields.insert(id, field);
    }
    Ok(last)
}

/// The bytes of the units a mount placed, by class.
fn placed_bytes(r: &Resolved) -> [u64; ResidencyClass::ALL.len()] {
    let mut bytes = [0; ResidencyClass::ALL.len()];
    for m in &r.meshes {
        let pages = (0..m.page_units.len())
            .filter(|&p| m.page_start(p) != Start::Absent)
            .map(|p| m.page_bytes(p));
        let nodes = (m.node_units.iter())
            .filter(|n| m.node_start(n.2) != Start::Absent)
            .map(|n| u64::from(n.1));
        bytes[ResidencyClass::MeshPages as usize] += pages.chain(nodes).sum::<u64>();
    }
    bytes[ResidencyClass::MeshPages as usize] += r.card_sets.iter().map(|s| s.bytes).sum::<u64>();
    bytes[ResidencyClass::Textures as usize] = r.textures.iter().map(|t| t.bytes).sum();
    bytes
}

enum Entry {
    Pending(Arc<AtomicBool>),
    Ready(Box<Resident>),
    Failed(Arc<Error>),
    /// Unmounted while pending: its batch is dropped when it arrives.
    Unmounted,
}

/// What a ready mount holds: its lookups and everything to free when it is unmounted.
pub(crate) struct Resident {
    pub(crate) models: BTreeMap<AssetId, ModelId>,
    pub(crate) textures: BTreeMap<AssetId, TextureIndex>,
    /// The `TextureHeader::primaries` of each of `textures`.
    pub(crate) texture_primaries: BTreeMap<AssetId, u8>,
    pub(crate) materials: BTreeMap<AssetId, MaterialId>,
    pub(crate) pages: BTreeMap<AssetId, PageId>,
    /// The pages of each instance source, in archive order: the cook's order of their cells.
    pub(crate) sources: BTreeMap<AssetId, Vec<PageId>>,
    pub(crate) skeletons: BTreeMap<AssetId, MountedSkeleton>,
    pub(crate) clips: BTreeMap<AssetId, ClipRef>,
    pub(crate) volumes: BTreeMap<AssetId, VolumeRef>,
    pub(crate) splats: BTreeMap<AssetId, Arc<SplatField>>,
    pub(crate) layouts: BTreeMap<AssetId, Arc<LayoutInfo>>,
    /// Where the mount's blobs are read from, for requested blobs.
    source: Arc<BlobSource>,
    meshes: Vec<u32>,
    /// Per mesh of `meshes`: what its section-mask BLAS build from.
    rt: Vec<MeshRt>,
    /// Per mesh of `meshes`: the levels of its hierarchy, None when paged.
    hierarchy: Vec<Option<u32>>,
    /// Per mesh of `meshes`: what an edit starts from.
    edit_sources: Vec<EditMesh>,
    /// Per mesh of `meshes`: per shape mesh its elements place, its index in `meshes` and per
    /// section of it the mesh's section it shows.
    shapes: Vec<Vec<(u32, Vec<u32>)>>,
    /// The record of each model.
    model_gpus: HashMap<ModelId, ModelGpu>,
    /// The material of each section of each model.
    model_materials: HashMap<ModelId, Vec<MaterialId>>,
    page_ranges: Vec<(u32, u32)>,
    material_ranges: Vec<(u32, u32)>,
    element_ranges: Vec<(u32, u32)>,
    card_set_ranges: Vec<(u32, u32)>,
    /// The bytes of each card set's region, pinned with the mount.
    card_set_bytes: Vec<u64>,
    cluster_ranges: Vec<(u32, u32)>,
    _blocks: Vec<Allocation<u8>>,
    _accel: MountAccel,
    placed_textures: Vec<PlacedTexture>,
}

/// A mesh's record, resident page addresses and the source of its edits.
struct EditMesh {
    gpu: MeshGpu,
    addresses: Vec<u64>,
    /// The cluster id of mesh cluster 0: its pinned pages' clusters take the ids that follow.
    cluster_base: u32,
    source: Arc<EditSource>,
    /// A skinned mesh's skin table.
    skin: Option<SkinMeshGpu>,
    /// Per animated part, the joint it follows.
    joints: Vec<u32>,
    /// Its element rows as mounted, and per element its shape mesh among the mount's: an edit's
    /// copy of them starts from them.
    element_rows: Vec<ElementGpu>,
    element_shapes: Vec<u32>,
    /// Per section of each shape mesh, the section of this mesh it shows.
    shape_sections: Vec<u32>,
    /// A shape mesh's clusters and per page its micromap, 0 where it has none, which an edit's
    /// placed element clusters build from; empty for other meshes.
    shape_clusters: Vec<ClusterInfo>,
    shape_micromaps: Vec<u64>,
    /// The micromap of each of its card sets, which its edits' card clusters build with.
    card_micromaps: Vec<u64>,
}

/// A shape mesh an edit copies for some of its elements.
struct PrivateShape {
    /// Its source among the mount's meshes.
    mesh: u32,
    /// Its finest level's pages, which the edit copies, and its groups there.
    own: Vec<u32>,
    groups: Vec<EditGroupGpu>,
    /// The elements that place it.
    elements: Vec<u32>,
}

/// An edit on the render thread.
enum EditEntry {
    Pending(Box<EditPending>),
    Live(Box<EditLive>),
    Failed(Arc<Error>),
}

/// A range of the mesh page table by its owner's mesh: `pages` entries for its pages, then
/// `nodes` for its node pages, then one per finer cut.
#[derive(Clone, Copy, Debug)]
struct EntryOwner {
    mount: MountId,
    /// Of the mount's meshes.
    mesh: u32,
    pages: u32,
    nodes: u32,
}

impl EntryOwner {
    /// Hands entry `local` of this range to `s`: wanted to refine `request` pixels, or read in
    /// `frame`.
    fn feedback(self, s: &mut Streaming, local: u32, request: Option<f32>, frame: u64) {
        if local < self.pages {
            s.page(self.mount, self.mesh, local, true, request, frame);
        } else if local < self.pages + self.nodes {
            s.page(
                self.mount,
                self.mesh,
                local - self.pages,
                false,
                request,
                frame,
            );
        } else {
            let k = local - self.pages - self.nodes;
            s.fine_cut(self.mount, self.mesh, k, request, frame);
        }
    }
}

/// The table ranges an edit holds: its mesh, mesh page table range and model; each private shape
/// mesh and its mesh page table range; and its element rows.
#[derive(Clone)]
struct EditIds {
    mesh: Option<u32>,
    pages_at: Option<u32>,
    page_count: u32,
    model: Option<u32>,
    /// Per private shape mesh taken: its mesh, its first mesh page table entry and its pages.
    shapes: Vec<(u32, u32, u32)>,
    /// Its element rows, this frame's then as they stood before it: the first and the count.
    rows: Option<(u32, u32)>,
}

impl EditIds {
    fn none(page_count: u32) -> Self {
        Self {
            mesh: None,
            pages_at: None,
            page_count,
            model: None,
            shapes: Vec::new(),
            rows: None,
        }
    }
}

/// What an edit's landing still needs: its copies, and the source's units they depend on.
struct EditPending {
    model: ModelId,
    mount: MountId,
    mesh: u32,
    own: Vec<u32>,
    groups: Vec<EditGroupGpu>,
    /// The shape meshes it copies, whose pages follow its own.
    shapes: Vec<PrivateShape>,
    elements: EditElements,
    spheres: Option<Vec<[f32; 4]>>,
    /// The box the edit's positions stay inside, mesh space.
    bounds: Aabb,
    cancel: Arc<AtomicBool>,
    /// What [`Streaming::edit_holds`] keeps resident for it.
    holds: Vec<Key>,
    /// Its copies once they have landed.
    loaded: Option<Box<EditLoaded>>,
}

/// A landed edit.
struct EditLive {
    model: ModelId,
    /// Its mesh's index in the mesh table.
    mesh: u32,
    /// Its mesh's section-mask table, of its rest cut's masks other than 0.
    masks: MaskTable,
    mount: MountId,
    source_mesh: u32,
    ids: EditIds,
    tables: EditTables,
    group_count: u32,
    clas: EditClas,
    /// Kernels change it this frame.
    dirty: bool,
    /// What they do this frame has no motion.
    without_motion: bool,
    /// The copy of last frame's pages is behind: kernels changed it last frame.
    stale: bool,
    /// What this frame recorded for it, until it is submitted: whether its CLAS rebuild, with the
    /// BLAS of its masks, or only those not built yet; none for neither.
    rebuilt: Option<bool>,
    /// Kernels change it this frame, with motion.
    moved: bool,
    /// Its mesh has animated parts.
    parted: bool,
    mirror: Arc<Mirror>,
    loaded: EditLoaded,
    /// What it keeps locked.
    holds: Vec<Key>,
}

impl EditLive {
    /// Adds to `copies` where the copies of last frame's pages and element rows go, where they
    /// come from and their bytes.
    fn history(
        &self,
        elements: &Table<ElementGpu>,
        copies: &mut Vec<(GpuPtr<u8>, GpuPtr<u8>, u64)>,
    ) {
        let pages = self.loaded.block.gpu();
        let bytes = self.loaded.pages_bytes;
        copies.push((pages.offset(bytes), pages, bytes));
        if let Some((first, count)) = self.ids.rows {
            let n = count / 2;
            let rows = size_of::<ElementGpu>() as u64 * u64::from(n);
            copies.push((
                elements.entry(first + n).cast(),
                elements.entry(first).cast(),
                rows,
            ));
        }
    }
}

fn record_page_copies(
    list: &mut orr_gpu::CommandList<'_>,
    copies: &[(GpuPtr<u8>, GpuPtr<u8>, u64)],
) {
    if copies.is_empty() {
        return;
    }
    list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
    for &(dst, src, bytes) in copies {
        list.copy(dst, src, bytes);
    }
    list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
}

/// The traversal's view of the resident hierarchies.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Hierarchy {
    /// Levels of the deepest hierarchy; paged ones count as `PAGED_DEPTH`.
    pub(crate) depth: u32,
}

/// The mesh page table: a run of entries per mounted mesh and per edit, an entry per page,
/// then per node page, then per finer cut. A page's or a node page's entry holds where it is
/// resident, or 0, and `bases` holds beside a resident page's entry the cluster id of its
/// first cluster. Meshes name their runs by their first entry, and the traversal's feedback
/// reports by entry.
pub(crate) struct MeshPages {
    pub(crate) table: Column<u64>,
    pub(crate) bases: Column<u32>,
    ranges: Mutex<RangeAllocator>,
}

impl MeshPages {
    fn new(device: &Device) -> Result<Self> {
        let n = MemoryPriority::Normal;
        Ok(Self {
            table: Column::new(device, n, "mesh page table", false)?,
            bases: Column::new(device, n, "mesh page bases", false)?,
            ranges: Mutex::new(RangeAllocator::new(0)),
        })
    }

    /// Entries the table holds room for.
    pub(crate) fn entries(&self) -> u32 {
        self.table.capacity()
    }

    /// The first of `count` consecutive free entries. Without a free run that long the table
    /// and the bases grow as [`grown`] says. Fails past what either can hold or without
    /// device memory for the grown ones, leaving them as they were.
    fn alloc(&self, device: &Device, count: u32) -> Result<u32> {
        // A run of no entries takes none, and its start names no entry.
        if count == 0 {
            return Ok(0);
        }
        let ranges = &mut *self.ranges.lock().unwrap();
        if let Some(first) = ranges.alloc(count) {
            return Ok(first);
        }
        let held = self.table.capacity();
        let limit = self.table.limit().min(self.bases.limit());
        let (entries, (table, bases)) = grow("mesh page table entries", held, count, limit, |n| {
            Ok((self.table.room(device, n)?, self.bases.room(device, n)?))
        })?;
        self.table.grow(table, entries);
        self.bases.grow(bases, entries);
        ranges.grow(held, entries);
        Ok(ranges
            .alloc(count)
            .expect("the grown table has a free run of `count`"))
    }

    fn free(&self, first: u32, count: u32) {
        self.ranges.lock().unwrap().free(first, count);
    }

    /// As [`Column::land`].
    fn land(&self, to: &mut Landing<'_>) -> Result<()> {
        self.table.land(to)?;
        self.bases.land(to)?;
        Ok(())
    }

    /// As [`Column::submitted`].
    fn submitted(&self) {
        self.table.submitted();
        self.bases.submitted();
    }
}

/// The sections of the dielectric class among `cooked` ([`cooked_section`]'s flags), a bit per
/// section an instance can hide and one for all the rest, as `MeshHeader::layer_sections`.
fn dielectric_sections(cooked: &[u8]) -> u32 {
    cooked
        .iter()
        .enumerate()
        .filter(|&(_, &f)| SurfaceClass::from_flags(f) == Some(SurfaceClass::Dielectric))
        .fold(0, |bits, (i, _)| bits | section_bit(i))
}

/// The bits of a section's flags its clusters trace by: its [`SurfaceClass`] and whether it is
/// solid glass.
fn cooked_section(s: Section) -> u8 {
    s.flags & (Section::CLASS_MASK | Section::SOLID)
}

/// What every scene's row of a resident model's own materials reads: its first entry of
/// `model_materials` and its runs, made at `made` of [`Mounts::rows_epoch`].
#[derive(Clone)]
pub(crate) struct ModelRow {
    pub(crate) materials: u32,
    /// One per section of the model, then one per entry of its mesh's `shape_sections`, which
    /// its elements' instances show (`orr_scene.runs`).
    pub(crate) runs: Arc<[RowRun]>,
    pub(crate) made: u64,
}

/// A run of a model's row: the model's section whose material it shows, what [`cooked_section`]
/// keeps of the section its clusters cooked with (0 for a cage's sections, which no cluster
/// names) and their mesh's vertex attributes.
#[derive(Clone, Copy)]
pub(crate) struct RowRun {
    pub(crate) section: u32,
    pub(crate) cooked: u8,
    pub(crate) attributes: u8,
}

/// The render thread's mounts and the global model and mesh tables they fill.
pub(crate) struct Mounts {
    entries: Vec<Option<Entry>>,
    pub(crate) models: Table<ModelGpu>,
    pub(crate) meshes: Table<MeshGpu>,
    accel: Arc<AccelShared>,
    /// The section materials of every model, a run of them per model from its
    /// `ModelGpu::materials`.
    pub(crate) model_materials: Table<u32>,
    /// The elements of every mesh, a run of them per mesh from its `MeshGpu::elements`.
    pub(crate) elements: Table<ElementGpu>,
    /// The card sets of every mesh, a run of them per mesh from its `MeshGpu::card_sets`.
    pub(crate) card_sets: Table<CardSetGpu>,
    /// Shared with `streaming`, which writes the entries of what lands and leaves.
    pub(crate) mesh_pages: Arc<MeshPages>,
    pages: Vec<Option<InstancePage>>,
    /// By page: the mount and unit of its records, which its windows of rows follow.
    page_keys: Vec<Option<Key>>,
    /// Per slot of `pages`, the generation of the page it holds or holds next.
    page_generations: Vec<u32>,
    retired: Vec<(u64, Resident)>,
    pub(crate) streaming: Streaming,
    /// The mount and mesh of each resident model.
    owners: FxHashMap<ModelId, (MountId, u32)>,
    /// The row of each model in `owners`, which scenes give runs of their hit tables.
    pub(crate) rows: BTreeMap<ModelId, ModelRow>,
    /// Counts the changes to `rows`.
    pub(crate) rows_epoch: u64,
    /// The mount and mesh whose pages, node pages and finer cuts take each range of the mesh
    /// page table, by its first entry. An edit's range takes its source mesh's pages.
    entry_owners: BTreeMap<u32, EntryOwner>,
    /// Section-mask BLAS by mesh id, of the masks copies name.
    masks: BTreeMap<u32, MeshMasks>,
    /// By model and section mask other than 0, the scenes with copies that name them.
    copy_masks: Counts<MaskKey>,
    /// The keys of `copy_masks` have changed since the mask tables last followed them.
    masks_changed: bool,
    /// A frame did not run whole, so its masks may have no BLAS: the next builds all of them.
    masks_lost: bool,
    /// `rows_epoch` when the mask tables last followed `copy_masks`.
    masks_epoch: u64,
    /// What the mask tables' last change did, until a submitted frame holds its records.
    mask_work: MaskWork,
    /// Section-mask BLAS and tables no copy names any more, by the frame that let them go,
    /// freed once it has completed.
    retired_masks: Vec<(u64, RetiredMasks)>,
    edits: Vec<Option<EditEntry>>,
    /// Edits destroyed, freed once that frame has completed.
    retired_edits: Vec<(u64, Box<EditLive>)>,
    /// Triangles this frame's edits may still rebuild.
    edit_room: u32,
    /// No edit has rebuilt this frame yet.
    edit_first: bool,
    /// The rebuilds' positions and build scratch, reused every frame.
    edit_scratch: Option<Allocation<u8>>,
    /// The meshes, edits' too, that hold what only some do: what of it each holds.
    mesh_features: FxHashMap<u32, MeshFeatures>,
}

/// What a mesh holds that not every mesh does.
struct MeshFeatures {
    /// Clusters of cards (`MeshHeader::CARDS`).
    cards: bool,
    /// Elements (`MeshGpu::element_count`).
    elements: bool,
}

/// A mesh's section-mask BLAS, ascending by mask, and the table `MeshGpu::masks` points at, with
/// the mesh's mount and index.
struct MeshMasks {
    mount: MountId,
    mesh: u32,
    table: MaskTable,
    built: Vec<(u16, MaskBlas)>,
}

/// Section-mask BLAS, tables and edits' rest masks no copy names any more.
#[derive(Default)]
struct RetiredMasks {
    _blas: Vec<MaskBlas>,
    /// Finer cuts' BLAS.
    _finer: Vec<Arc<Allocation<u8>>>,
    _tables: Vec<Allocation<MaskGpu>>,
    _rests: Vec<edit::RestMask>,
}

/// What [`Mounts::build_masks`] recorded in a frame not submitted yet. A frame that never is
/// leaves the GPU's tables as they were, so what it retired stays and the next one records its
/// work again.
#[derive(Default)]
struct MaskWork {
    retired: RetiredMasks,
    /// The meshes, edits' too, whose tables changed.
    tables: BTreeSet<u32>,
    /// The masks built, by mesh id.
    built: Vec<(u32, u16)>,
    /// The finer cuts whose masks were built.
    published: Vec<(MountId, u32, usize)>,
    /// `Mounts::rows_epoch` when the masks copies name were followed, if they were.
    epoch: Option<u64>,
}

impl MeshMasks {
    /// Leaves to `retired` the BLAS of the masks `keep` refuses, its finer cuts' in `streaming`
    /// too; returns whether there were any.
    fn release(
        &mut self,
        keep: impl Fn(u16) -> bool,
        streaming: &mut Streaming,
        retired: &mut RetiredMasks,
    ) -> bool {
        let gone: Vec<(u16, MaskBlas)> = self.built.extract_if(.., |b| !keep(b.0)).collect();
        if gone.is_empty() {
            return false;
        }
        let masks: Vec<u16> = gone.iter().map(|g| g.0).collect();
        let finer = streaming.release_masks(self.mount, self.mesh, &masks);
        retired._finer.extend(finer);
        retired._blas.extend(gone.into_iter().map(|g| g.1));
        true
    }
}

/// By mesh id, the section masks its table is to hold, with the mesh's mount and index.
type WantedMasks = BTreeMap<u32, (MountId, u32, BTreeSet<u16>)>;

/// A mesh's section-mask table, `MeshGpu::masks`: an entry per mask its copies name, ascending
/// by mask for the kernels' binary search, in an allocation that grows as masks come and is let
/// go once none is left.
#[derive(Default)]
pub(crate) struct MaskTable {
    table: Option<Allocation<MaskGpu>>,
    capacity: u32,
}

impl MaskTable {
    /// Records what makes the table of the mesh whose `MeshGpu` is at `mesh` hold `entries`,
    /// ascending by mask: the entries, their count and, where the table moves, its address.
    /// Returns the allocation it leaves, which frames before this one may still read.
    fn write(
        &mut self,
        device: &Device,
        window: &UploadWindow,
        seq: &AtomicU64,
        records: &mut Vec<Record>,
        mesh: u64,
        entries: &[MaskGpu],
    ) -> Result<Option<Allocation<MaskGpu>>> {
        let next = || seq.fetch_add(1, Ordering::Relaxed);
        let n = entries.len() as u32;
        // Everything fallible comes before the change, so a failure loses no allocation the GPU
        // still reads.
        let grown = (n > self.capacity)
            .then(|| {
                // Distinct masks other than 0 are at most `u16::MAX`.
                let (held, more) = (self.capacity, n - self.capacity);
                grow("section masks", held, more, 0xffff, |n| {
                    let normal = MemoryPriority::Normal;
                    Ok(scene_malloc(device, normal, u64::from(n), "mask table")?)
                })
            })
            .transpose()?;
        let src = window.put_slice(device, entries)?;
        let (at_src, at) = window.slice::<u64>(device, 1)?;
        let count = window.put(device, &n)?;
        let left = match grown {
            Some((capacity, table)) => {
                self.capacity = capacity;
                self.table.replace(table)
            }
            None if n == 0 => {
                self.capacity = 0;
                self.table.take()
            }
            None => None,
        };
        at[0] = 0;
        if let Some(t) = &self.table {
            at[0] = t.gpu().address().0;
            records.push(Record::values(next(), t.gpu(), src, n));
        }
        let field = |offset: usize| mesh + offset as u64;
        records.push(Record::copy(
            next(),
            field(std::mem::offset_of!(MeshGpu, masks)),
            at_src.address().0,
            2,
        ));
        records.push(Record::copy(
            next(),
            field(std::mem::offset_of!(MeshGpu, mask_count)),
            count.address().0,
            1,
        ));
        Ok(left)
    }
}

/// What applying a batch writes into: the frame's records and the global tables.
pub(crate) struct Apply<'a> {
    pub(crate) device: &'a Device,
    pub(crate) window: &'a UploadWindow,
    pub(crate) seq: &'a AtomicU64,
    pub(crate) records: &'a mut Vec<Record>,
    pub(crate) materials: &'a MaterialTable,
    /// Sections and animated parts by `ModelId`.
    pub(crate) model_cpu: &'a mut Vec<ModelCpu>,
    /// What producer entries draw of each model, by `ModelId`.
    pub(crate) forms: &'a mut Vec<ModelForms>,
}

impl Apply<'_> {
    /// Sets `words` 32-bit words from `dst` to `value`.
    pub(crate) fn fill(&mut self, dst: GpuPtr<u32>, words: u32, value: u32) {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        self.records
            .push(Record::fill(seq, dst.address().0, words, value));
    }

    pub(crate) fn put<T: bytemuck::Pod>(&mut self, dst: GpuPtr<T>, values: &[T]) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        let src = self.window.put_slice(self.device, values)?;
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        self.records
            .push(Record::values(seq, dst, src, values.len() as u32));
        Ok(())
    }
}

/// A material, its record, and the index among the pack's materials of its back.
type ResolvedMaterial = (AssetId, MaterialGpu, Option<usize>);

type ResolvedTables = (
    Vec<ResolvedMaterial>,
    Vec<ResolvedMesh>,
    Vec<ResolvedModel>,
    Vec<PlacedPage>,
    Vec<PlacedCage>,
    Vec<PlacedGroom>,
);

/// A mount's residency units. Mesh pages are pinned up to `pinned_pages`; past it they
/// stream, each after the pages it depends on and the node pages holding its groups' leaves,
/// in a mesh whose pages stream, and are locked otherwise (the mount's acceleration
/// structures reference every cluster). A mesh's top node page is pinned and its other node
/// pages stream, each after its parent page, where its mesh pages do, and are pinned
/// otherwise.
/// Whole textures and streamed textures' mip tails are pinned, as are card sets (`card_sets`, their
/// bytes); a streamed texture's tiles stream, each after the coarser tile covering it, and
/// instance pages' records stream.
fn units(
    meshes: &[ResolvedMesh],
    entries: &[u32],
    clusters: ClusterEntries,
    textures: &[PlacedTexture],
    card_sets: &[u64],
    pages: &[(PageId, &PlacedPage)],
) -> Result<MountUnits> {
    let malformed = |what| Error::Pack(orr_pack::Error::Malformed(what));
    let mut units = Vec::new();
    let mut streamed = Vec::with_capacity(meshes.len());
    let mut node_pages = Vec::with_capacity(meshes.len());
    let mut mesh_pages = Vec::with_capacity(meshes.len());
    let mut mesh_streams = Vec::new();
    let mut fine = Vec::new();
    for (mesh, (m, &entries)) in (0u32..).zip(meshes.iter().zip(entries)) {
        let base = units.len() as u32;
        let mut mesh_streamed = Vec::new();
        let stream = m.streamed.as_ref().map(|pages| {
            Arc::new(MeshStream {
                entry: m.entry,
                header: m.header,
                pages: pages.clone(),
                entries,
                clusters,
                non_opaque: m.non_opaque.clone(),
                groups: Arc::clone(&m.groups),
                mesh,
                pinned: m.header.pinned_pages,
                mirrors: Mutex::new(Vec::new()),
            })
        });
        if let (Some(s), true) = (&stream, m.gpu.fine_cuts > 0) {
            let pages = m
                .fine
                .iter()
                .map(|c| {
                    let mut pages: Vec<u32> = m
                        .groups
                        .iter()
                        .filter(|g| g.error > c.threshold && g.page >= m.header.pinned_pages)
                        .map(|g| g.page)
                        .collect();
                    pages.sort_unstable();
                    pages.dedup();
                    pages
                })
                .collect();
            let mut resident: Vec<Option<Box<PageClusters>>> = std::iter::repeat_with(|| None)
                .take(m.all_pages.len())
                .collect();
            for (r, p) in resident.iter_mut().zip(&m.all_pages[..s.pinned as usize]) {
                let at = p.first as usize..(p.first + p.clusters) as usize;
                *r = Some(Box::new(PageClusters {
                    infos: m.clusters[at.clone()].to_vec(),
                    clas: m.clas[at].to_vec(),
                }));
            }
            fine.push(FineInit {
                mesh,
                stream: Arc::clone(s),
                table: m.gpu.rt_cuts,
                cuts: m.fine.clone(),
                pages,
                merge: m.header.merge_error,
                animated: m.animated,
                resident,
            });
        }
        let stream_index = mesh_streams.len() as u32;
        let nodes = base + m.page_units.len() as u32;
        for (p, (_, deps, leaves)) in m.page_units.iter().enumerate() {
            if deps.iter().any(|&d| d as usize >= p) {
                return Err(malformed("a page depends on a later page"));
            }
            let start = m.page_start(p);
            let load = (start == Start::Absent).then(|| {
                mesh_streamed.push(units.len() as u32);
                StreamUnit::MeshPage {
                    mesh: stream_index,
                    page: p as u32,
                }
            });
            let leaves = leaves.iter().map(|n| nodes + n);
            let unit = UnitDesc {
                class: ResidencyClass::MeshPages,
                bytes: m.page_bytes(p),
                built: 0,
                deps: deps.iter().map(|d| base + d).chain(leaves).collect(),
                start,
            };
            units.push((unit, load));
        }
        mesh_streams.extend(stream);
        mesh_pages.push((base..nodes).collect());
        node_pages.push((nodes..nodes + m.node_units.len() as u32).collect());
        for (n, &(blob, bytes, parent)) in m.node_units.iter().enumerate() {
            let start = m.node_start(parent);
            let (deps, stream) = if start == Start::Pinned {
                (Vec::new(), None)
            } else {
                if parent as usize >= n {
                    return Err(malformed("a node page's parent follows it"));
                }
                let stream = StreamUnit::Pool {
                    entry: m.entry,
                    blob,
                    bytes,
                    target: PoolTarget::Table(entries + m.gpu.page_count + n as u32),
                };
                mesh_streamed.push(units.len() as u32);
                (vec![nodes + parent], Some(stream))
            };
            let unit = UnitDesc {
                class: ResidencyClass::MeshPages,
                bytes: u64::from(bytes),
                built: 0,
                deps,
                start,
            };
            units.push((unit, stream));
        }
        streamed.push(mesh_streamed);
    }
    let pinned = |class, bytes| {
        let unit = UnitDesc {
            class,
            bytes,
            built: 0,
            deps: Vec::new(),
            start: Start::Pinned,
        };
        (unit, None)
    };
    let mut streams = Vec::new();
    for t in textures {
        units.push(pinned(ResidencyClass::Textures, t.bytes));
        let Some(s) = &t.stream else { continue };
        let first = units.len() as u32;
        let texture = streams.len() as u32;
        for tile in 0..s.grid.tile_count() {
            let unit = UnitDesc {
                class: ResidencyClass::Textures,
                bytes: s.layout.tile_bytes,
                built: 0,
                deps: s.grid.parent(tile).map(|p| first + p).into_iter().collect(),
                start: Start::Absent,
            };
            units.push((unit, Some(StreamUnit::Tile { texture, tile })));
        }
        streams.push((Arc::clone(s), first));
    }
    for &bytes in card_sets {
        units.push(pinned(ResidencyClass::MeshPages, bytes));
    }
    let mut page_units = Vec::with_capacity(pages.len());
    for &(id, p) in pages {
        page_units.push(units.len() as u32);
        if p.info.header.record_count == 0 {
            units.push(pinned(ResidencyClass::InstancePages, 0));
            continue;
        }
        let unit = UnitDesc {
            class: ResidencyClass::InstancePages,
            bytes: u64::from(p.bytes).next_multiple_of(256),
            built: 0,
            deps: Vec::new(),
            start: Start::Absent,
        };
        let load = StreamUnit::Pool {
            entry: p.entry,
            blob: 1,
            bytes: p.bytes,
            target: PoolTarget::InstancePage(id),
        };
        units.push((unit, Some(load)));
        let h = &p.info.header;
        for window in 0..h.motion_windows() {
            let bytes = h.motion_window_bytes(window);
            let unit = UnitDesc {
                class: ResidencyClass::InstancePages,
                bytes: u64::from(bytes).next_multiple_of(256),
                built: 0,
                deps: Vec::new(),
                start: Start::Absent,
            };
            let load = StreamUnit::Pool {
                entry: p.entry,
                blob: h.motion_blob(window),
                bytes,
                target: PoolTarget::PageWindow { page: id, window },
            };
            units.push((unit, Some(load)));
        }
    }
    Ok(MountUnits {
        fine,
        page_units,
        units,
        meshes: streamed,
        node_pages,
        textures: streams,
        mesh_pages,
        mesh_streams,
    })
}

/// Writes a mesh's `rows` into entries of `table` of their own, noted in `ranges`; returns the
/// first, 0 without rows.
fn put_rows<T: bytemuck::Pod>(
    table: &Table<T>,
    ranges: &mut Vec<(u32, u32)>,
    rows: &[T],
    w: &mut Apply<'_>,
) -> Result<u32> {
    if rows.is_empty() {
        return Ok(0);
    }
    let n = rows.len() as u32;
    let first = table.alloc(w.device, n)?;
    ranges.push((first, n));
    w.put(table.entry(first), rows)?;
    Ok(first)
}

/// The shape meshes an edit of `m` copies: one per element `expanded` names, then one per shape
/// mesh an element `shapes` names places, for the elements placing it that no expansion takes.
fn private_shapes(
    m: &EditMesh,
    sources: &[EditMesh],
    shapes: &[u32],
    expanded: &[u32],
) -> Vec<PrivateShape> {
    let mut plans: BTreeMap<u32, (Vec<u32>, Vec<EditGroupGpu>)> = BTreeMap::new();
    let mut plan = |mesh: u32, elements: Vec<u32>| {
        let (own, groups) = plans
            .entry(mesh)
            .or_insert_with(|| {
                let source = &sources[mesh as usize].source;
                let level = source.finest_level();
                edit::plan_level(
                    &source.pages,
                    level.expect("a shape mesh has discrete levels"),
                )
            })
            .clone();
        PrivateShape {
            mesh,
            own,
            groups,
            elements,
        }
    };
    let expanded: BTreeSet<u32> = expanded.iter().copied().collect();
    let mut out: Vec<PrivateShape> = (expanded.iter())
        .map(|&e| plan(m.element_shapes[e as usize], vec![e]))
        .collect();
    let mut copied: BTreeMap<u32, Vec<u32>> = (shapes.iter())
        .filter(|e| !expanded.contains(e))
        .map(|&e| (m.element_shapes[e as usize], Vec::new()))
        .collect();
    for (e, shape) in (0u32..).zip(&m.element_shapes) {
        if let Some(elements) = copied.get_mut(shape)
            && !expanded.contains(&e)
        {
            elements.push(e);
        }
    }
    out.extend((copied.into_iter()).map(|(shape, elements)| plan(shape, elements)));
    out
}

/// How an edit places its mesh's elements.
struct EditElements {
    /// Per element, the private shape mesh among the edit's that it is placed by, which the
    /// elements it chose have: their rows its kernels may move.
    private: Vec<Option<usize>>,
    /// Per placed element cluster, its element, its shape mesh among the mount's and its mesh
    /// cluster there: each cluster of the finest level of the shape mesh of each element it chose,
    /// whose kernels move them, then each cluster of every other element's shape mesh at the level
    /// for the error of the source's first level that holds its elements in its clusters, or its
    /// coarsest where none does, which hold still in its rest cut.
    placed: Vec<(u32, u32, u32)>,
    /// Of `placed`, those of the elements it chose.
    moving: usize,
}

impl EditElements {
    /// Those of an edit of `m` with the private shape meshes `shapes`.
    fn new(m: &EditMesh, sources: &[EditMesh], shapes: &[PrivateShape]) -> Self {
        let mut private = vec![None; m.element_rows.len()];
        for (i, s) in shapes.iter().enumerate() {
            for &e in &s.elements {
                private[e as usize] = Some(i);
            }
        }
        let clusters = |e: u32, chosen: bool| {
            let shape = m.element_shapes[e as usize];
            let levels = &sources[shape as usize].source.levels;
            let level = if chosen {
                0
            } else {
                let merged = m.gpu.element_levels.min(m.gpu.level_count - 1);
                let error = m.source.levels[merged as usize].0;
                element_level(error, levels, m.element_rows[e as usize].scale)
            };
            let (_, first, count) = levels[level];
            (first..first + count).map(move |c| (e, shape, c))
        };
        let elements = 0..m.element_rows.len() as u32;
        let chosen = |e: &u32| private[*e as usize].is_some();
        let mut placed: Vec<_> = (elements.clone().filter(chosen))
            .flat_map(|e| clusters(e, true))
            .collect();
        let moving = placed.len();
        placed.extend((elements.filter(|e| !chosen(e))).flat_map(|e| clusters(e, false)));
        Self {
            private,
            placed,
            moving,
        }
    }
}

impl Mounts {
    pub(crate) fn new(
        device: &Device,
        budgets: &crate::Budgets,
        in_flight: Arc<crate::residency::InFlight>,
        pools: crate::scenes::PoolBytes,
        accel: &Arc<AccelShared>,
        streams: GpuPtr<TextureStreamEntry>,
        fif: u32,
    ) -> Result<Self> {
        let mesh_pages = Arc::new(MeshPages::new(device)?);
        Ok(Self {
            entries: Vec::new(),
            accel: Arc::clone(accel),
            models: Table::new(device, MemoryPriority::Normal, "models")?,
            meshes: Table::new(device, MemoryPriority::Normal, "meshes")?,
            // Hit tables read every entry up to the capacity as a material, free ones too.
            model_materials: Table::new(device, MemoryPriority::Normal, "model materials")?
                .zeroed(),
            elements: Table::new(device, MemoryPriority::Normal, "mesh elements")?,
            card_sets: Table::new(device, MemoryPriority::Normal, "mesh card sets")?,
            pages: Vec::new(),
            page_keys: Vec::new(),
            page_generations: Vec::new(),
            retired: Vec::new(),
            streaming: Streaming::new(
                device,
                budgets,
                in_flight,
                pools,
                accel,
                &mesh_pages,
                streams,
                fif,
            )?,
            mesh_pages,
            owners: FxHashMap::default(),
            rows: BTreeMap::new(),
            rows_epoch: 0,
            entry_owners: BTreeMap::new(),
            masks: BTreeMap::new(),
            copy_masks: Counts::default(),
            masks_changed: false,
            masks_lost: false,
            masks_epoch: 0,
            mask_work: MaskWork::default(),
            retired_masks: Vec::new(),
            edits: Vec::new(),
            retired_edits: Vec::new(),
            edit_room: 0,
            edit_first: true,
            edit_scratch: None,
            mesh_features: FxHashMap::default(),
        })
    }

    /// Starts an edit of `desc.model` on the loading side.
    pub(crate) fn create_edit(
        &mut self,
        desc: &EditDesc<'_>,
        loading: &Arc<Loading>,
    ) -> Result<EditId> {
        let model = desc.model;
        let refuse = |reason| Err(Error::NotEditable { model, reason });
        let Some(&(mount, mesh)) = self.owners.get(&model) else {
            return refuse("the model has no resident mesh");
        };
        let r = self.resident(mount)?;
        if !r.models.values().any(|&m| m == model) {
            return refuse("the model is an edit");
        }
        let m = &r.edit_sources[mesh as usize];
        let named = desc.shapes.iter().chain(desc.expanded);
        if named.clone().any(|&e| e as usize >= m.element_rows.len()) {
            return refuse("an element it names is not one of the mesh's");
        }
        let (spheres, (own, groups)) = match m.source.finest_level() {
            Some(level) => (None, edit::plan_level(&m.source.pages, level)),
            None => {
                // Emissive and caster sets hold level 0 of the whole mesh.
                let spheres = desc.touched.filter(|t| {
                    t.len() <= EDIT_SPHERES
                        && m.skin.is_none()
                        && m.gpu.emissive.count == 0
                        && m.gpu.casters.count == 0
                });
                (spheres, edit::plan(&m.source.groups, spheres))
            }
        };
        let holds = self
            .streaming
            .edit_holds(mount, mesh, &own, spheres.is_some());
        let src_model = r.model_gpus[&model];
        let bounds = desc.bounds.unwrap_or(Aabb {
            min: src_model.bounds_min,
            max: src_model.bounds_max,
        });
        let shapes = private_shapes(m, &r.edit_sources, desc.shapes, desc.expanded);
        let elements = EditElements::new(m, &r.edit_sources, &shapes);
        let copied = |mesh: u32, own: &[u32]| -> u32 {
            let pages = &r.edit_sources[mesh as usize].source.pages;
            own.iter().map(|&q| pages[q as usize].clusters).sum()
        };
        let clusters = copied(mesh, &own)
            + shapes.iter().map(|s| copied(s.mesh, &s.own)).sum::<u32>()
            + elements.placed.len() as u32;
        let meshes = std::iter::once(TaskMesh {
            source: Arc::clone(&m.source),
            own: own.clone(),
            bounds: Some(bounds),
        })
        .chain(shapes.iter().map(|s| TaskMesh {
            source: Arc::clone(&r.edit_sources[s.mesh as usize].source),
            own: s.own.clone(),
            bounds: None,
        }))
        .collect();
        let cancel = Arc::new(AtomicBool::new(false));
        let task = EditTask {
            id: EditId(self.edits.len() as u32),
            loading: Arc::downgrade(loading),
            source: Arc::clone(&r.source),
            meshes,
            clusters,
            cancel: Arc::clone(&cancel),
            accel: Arc::clone(&self.accel),
            done: Mutex::new(EditDone::default()),
            outstanding: AtomicUsize::new(1),
        };
        let id = task.id;
        self.edits
            .push(Some(EditEntry::Pending(Box::new(EditPending {
                model,
                mount,
                mesh,
                own,
                groups,
                shapes,
                elements,
                spheres: spheres.map(<[_]>::to_vec),
                bounds,
                cancel,
                holds,
                loaded: None,
            }))));
        loading.send(Msg::Edit(Arc::new(task)));
        Ok(id)
    }

    pub(crate) fn edit_state(&self, id: EditId) -> LoadState {
        match self.edits.get(id.0 as usize).and_then(Option::as_ref) {
            Some(EditEntry::Pending(_)) => LoadState::Pending,
            Some(EditEntry::Live(e)) if !e.clas.built => LoadState::Pending,
            Some(EditEntry::Live(_)) => LoadState::Ready,
            Some(EditEntry::Failed(e)) => LoadState::Failed(Arc::clone(e)),
            None => LoadState::Failed(Arc::new(Error::UnknownEdit(id))),
        }
    }

    pub(crate) fn edit(&self, id: EditId) -> Result<EditRef> {
        match self.edits.get(id.0 as usize).and_then(Option::as_ref) {
            Some(EditEntry::Live(e)) if e.clas.built => Ok(EditRef {
                model: e.model,
                mesh: e.mesh,
                groups: e.tables.groups,
                group_count: e.group_count,
                elements: e.ids.rows.map_or(0, |(first, _)| first),
                element_count: e.ids.rows.map_or(0, |(_, count)| count / 2),
                chosen: e.tables.chosen,
            }),
            _ => Err(Error::UnknownEdit(id)),
        }
    }

    /// Keeps an edit's landed copies until the units they depend on are resident.
    pub(crate) fn land_edit(&mut self, device: &Device, batch: EditBatch) {
        let slot = &mut self.edits[batch.id.0 as usize];
        let Some(EditEntry::Pending(pending)) = slot else {
            return;
        };
        let failed = failure(device, &batch.points).map(Arc::new);
        match failed.map_or(batch.result, Err) {
            Ok(loaded) => pending.loaded = Some(Box::new(loaded)),
            Err(e) => *slot = Some(EditEntry::Failed(e)),
        }
    }

    /// Asks for what pending edits depend on, and takes the ids and table ranges of each whose
    /// copies have landed beside it, with it locked, and writes their tables. An edit's copies
    /// are drawn whatever the source streams, so they are drawn only with what the traversal
    /// reads around them.
    pub(crate) fn step_edits(&mut self, w: &mut Apply<'_>) {
        for i in 0..self.edits.len() {
            let Some(EditEntry::Pending(p)) = &self.edits[i] else {
                continue;
            };
            if p.loaded.is_none() {
                self.streaming.want(&p.holds);
                continue;
            }
            let entry = match self.streaming.hold(&p.holds) {
                Hold::Waiting => continue,
                Hold::Failed => EditEntry::Failed(Arc::new(Error::NotEditable {
                    model: p.model,
                    reason: "a page its copies depend on failed to load",
                })),
                Hold::Held => {
                    let Some(EditEntry::Pending(mut p)) = self.edits[i].take() else {
                        unreachable!("matched above")
                    };
                    let loaded = *p.loaded.take().expect("landed");
                    let holds = p.holds.clone();
                    match self.place_edit(*p, loaded, w) {
                        Ok(live) => EditEntry::Live(Box::new(live)),
                        Err(e) => {
                            self.streaming.release(&holds);
                            EditEntry::Failed(Arc::new(e))
                        }
                    }
                }
            };
            self.edits[i] = Some(entry);
        }
    }

    fn place_edit(
        &mut self,
        p: EditPending,
        loaded: EditLoaded,
        w: &mut Apply<'_>,
    ) -> Result<EditLive> {
        let sources = &self.resident(p.mount)?.edit_sources;
        let page_count = sources[p.mesh as usize].gpu.page_count;
        let shape_pages: Vec<u32> = (p.shapes.iter())
            .map(|s| sources[s.mesh as usize].gpu.page_count)
            .collect();
        let rows = 2 * p.elements.private.iter().flatten().count() as u32;
        let mut ids = EditIds::none(page_count);
        let placed = self
            .take_edit_ids(&mut ids, &shape_pages, rows, w.device)
            .and_then(|(mesh, start, model)| {
                self.write_edit(&p, loaded, &ids, (mesh, start, model), w)
            });
        if placed.is_err() {
            self.free_edit_ids(&ids);
        }
        placed
    }

    /// Takes an edit's mesh, mesh page range and model, a mesh and mesh page range for each
    /// private shape mesh of `shape_pages` pages, and `rows` element rows into `ids`; what it
    /// took stays there on an error, for [`Self::free_edit_ids`].
    fn take_edit_ids(
        &mut self,
        ids: &mut EditIds,
        shape_pages: &[u32],
        rows: u32,
        device: &Device,
    ) -> Result<(u32, u32, u32)> {
        let mesh = *ids.mesh.insert(self.meshes.alloc(device, 1)?);
        let start = *ids
            .pages_at
            .insert(self.mesh_pages.alloc(device, ids.page_count)?);
        let model = *ids.model.insert(self.models.alloc(device, 1)?);
        for &pages in shape_pages {
            let shape = self.meshes.alloc(device, 1)?;
            match self.mesh_pages.alloc(device, pages) {
                Ok(at) => ids.shapes.push((shape, at, pages)),
                Err(e) => {
                    self.meshes.free(shape, 1);
                    return Err(e);
                }
            }
        }
        if rows > 0 {
            ids.rows = Some((self.elements.alloc(device, rows)?, rows));
        }
        Ok((mesh, start, model))
    }

    fn free_edit_ids(&mut self, ids: &EditIds) {
        for &(shape, at, pages) in &ids.shapes {
            self.meshes.free(shape, 1);
            self.mesh_features.remove(&shape);
            self.entry_owners.remove(&at);
            self.mesh_pages.free(at, pages);
        }
        if let Some((first, count)) = ids.rows {
            self.elements.free(first, count);
        }
        if let Some(mesh) = ids.mesh {
            self.meshes.free(mesh, 1);
            self.mesh_features.remove(&mesh);
        }
        if let Some(start) = ids.pages_at {
            self.mesh_pages.free(start, ids.page_count);
        }
        if let Some(model) = ids.model {
            self.models.free(model, 1);
        }
    }

    /// Writes a landed edit's tables under the ids it took.
    fn write_edit(
        &mut self,
        p: &EditPending,
        loaded: EditLoaded,
        ids: &EditIds,
        (mesh, start, model): (u32, u32, u32),
        w: &mut Apply<'_>,
    ) -> Result<EditLive> {
        let r = self.resident(p.mount)?;
        let sources = &r.edit_sources;
        let source = &sources[p.mesh as usize];
        let stream = Arc::clone(&source.source);
        let src_gpu = source.gpu;
        let src_model = r.model_gpus[&p.model];
        let src_skin = source.skin;
        let page_count = ids.page_count;
        let base = loaded.ids.first;
        let elements = &p.elements;
        let bounds = p.bounds;
        let parts: Vec<PartGpu> = source
            .joints
            .iter()
            .map(|&joint| PartGpu {
                bounds_min: bounds.min,
                sections: src_gpu.animated_sections,
                bounds_max: bounds.max,
                joint,
            })
            .collect();
        let level0 = src_skin.map_or_else(Vec::new, |_| {
            edit::level0_clusters(&p.own, &stream.pages, &loaded.clusters)
        });

        // Its copied pages' clusters take its ids, page after page, its own mesh's first; the
        // rest of its pages are the source's, under the source's ids.
        let copied = std::iter::once((&p.own[..], &*stream)).chain(
            p.shapes
                .iter()
                .map(|s| (&s.own[..], &*sources[s.mesh as usize].source)),
        );
        let mut page_bases = Vec::with_capacity(loaded.addresses.len());
        let mut page_firsts = Vec::with_capacity(loaded.addresses.len());
        let mut refs: Vec<ClusterRef> = Vec::with_capacity(loaded.ids.count as usize);
        for (own, s) in copied {
            for &q in own {
                let address = loaded.addresses[page_bases.len()];
                let info = s.pages[q as usize];
                page_bases.push(base + refs.len() as u32);
                page_firsts.push(info.first);
                refs.extend((0..info.clusters).map(|local| ClusterRef {
                    // SAFETY: the page lives in the edit's block.
                    page: unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(address)) },
                    local,
                    mesh_cluster: info.first + local,
                }));
            }
        }
        // Each private shape mesh's pages follow the source's own in the edit's page order.
        let mut shape_flat = Vec::with_capacity(p.shapes.len());
        let mut flat = p.own.len();
        for s in &p.shapes {
            shape_flat.push(flat);
            flat += s.own.len();
        }

        // The rows of the elements it chose, which name their private shape meshes, then the
        // same as they stood before this frame; every other element keeps its source's row.
        let chosen: Vec<u32> = (0u32..)
            .zip(&elements.private)
            .filter_map(|(e, private)| private.map(|_| e))
            .collect();
        let rows_first = ids.rows.map_or(0, |(first, _)| first);
        let rows: Vec<ElementGpu> = (chosen.iter())
            .map(|&e| ElementGpu {
                mesh: ids.shapes[elements.private[e as usize].expect("chosen")].0,
                ..source.element_rows[e as usize]
            })
            .collect();
        if ids.rows.is_some() {
            w.put(
                self.elements.entry(rows_first),
                &[&rows[..], &rows[..]].concat(),
            )?;
        }
        let row_of = |e: u32| match chosen.binary_search(&e) {
            Ok(i) => rows_first + i as u32,
            Err(_) => src_gpu.elements + e,
        };

        // Placed element clusters: the chosen elements' at their private shape meshes' finest
        // level, then every other element's at a coarser one of its shared shape mesh
        // (`EditElements::placed`).
        let placed_base = base + refs.len() as u32;
        let animated = src_gpu.first_animated;
        let mut rest: Vec<RestCluster> = Vec::new();
        let micromap = |k: usize| {
            loaded.micromaps[k]
                .as_ref()
                .map_or_default(|(m, _)| m.address().0)
        };
        let mut placed_inputs = Vec::with_capacity(elements.placed.len());
        for (i, &(e, shape, c)) in elements.placed.iter().enumerate() {
            let s = &sources[shape as usize];
            let row = source.element_rows[e as usize];
            let q = s.shape_clusters[c as usize].page;
            let local = c - s.source.pages[q as usize].first;
            let (page, micromap, cluster) = match elements.private[e as usize] {
                Some(j) => {
                    let at = p.shapes[j]
                        .own
                        .binary_search(&q)
                        .expect("a private copy holds its finest level");
                    let k = shape_flat[j] + at;
                    (
                        loaded.addresses[k],
                        micromap(k),
                        &loaded.clusters[k][local as usize],
                    )
                }
                None => (
                    s.addresses[q as usize],
                    s.shape_micromaps[q as usize],
                    &s.shape_clusters[c as usize],
                ),
            };
            let section =
                source.shape_sections[(row.sections + u32::from(cluster.section)) as usize];
            if cluster.tri_count > 0 {
                rest.push(RestCluster {
                    id: placed_base + i as u32,
                    key: src_gpu.cluster_count + i as u32,
                    section: section as u16,
                    part: (row.part != Element::BODY && row.part >= animated)
                        .then(|| row.part - animated),
                });
            }
            refs.push(ClusterRef {
                // SAFETY: the page lives in the edit's block or in its shape mesh's mount.
                page: unsafe { GpuPtr::from_address(orr_gpu::GpuAddress(page)) },
                local,
                mesh_cluster: c,
            });
            placed_inputs.push(PlacedCluster {
                page,
                micromap,
                cluster,
                local,
                cluster_id: placed_base + i as u32,
                step: s.source.header.step(),
                non_opaque: stream.non_opaque[section as usize],
                geometry_base: src_model.section_count + row.sections,
                row: row_of(e),
                moving: i < elements.moving,
            });
        }

        // Its rest cut's own clusters: level 0 where it pins, and of a DAG mesh pinned around
        // spheres its coarsest geometry elsewhere.
        let mut own_rest = Vec::new();
        let mut take = |k: usize, local: u32| {
            let c = &loaded.clusters[k][local as usize];
            own_rest.push(RestCluster {
                id: page_bases[k] + local,
                key: page_firsts[k] + local,
                section: c.section,
                part: c.animated_part(animated),
            });
        };
        if stream.finest_level().is_some() {
            for (k, clusters) in loaded.clusters[..p.own.len()].iter().enumerate() {
                for (local, c) in (0u32..).zip(clusters) {
                    if c.self_error == 0.0 && c.tri_count > 0 && c.flags & Cluster::MERGED == 0 {
                        take(k, local);
                    }
                }
            }
        } else {
            for g in stream.groups.iter() {
                let Ok(k) = p.own.binary_search(&g.page) else {
                    continue;
                };
                let first = u32::from(g.first_cluster);
                for local in first..first + u32::from(g.cluster_count) {
                    let c = &loaded.clusters[k][local as usize];
                    if edit::rests_in(&stream.groups, g, c, p.spheres.as_deref()) {
                        take(k, local);
                    }
                }
            }
        }
        rest.splice(0..0, own_rest);
        // A skinned edit's copies trace the BLAS its skinning builds; its cluster table holds
        // templates.
        if src_skin.is_some() {
            rest.clear();
        }
        let placed_elements: Vec<u32> = elements.placed.iter().map(|&(e, ..)| e).collect();

        let mut groups: Vec<EditGroupGpu> = (p.groups.iter())
            .map(|g| EditGroupGpu { mesh, ..*g })
            .collect();
        let mut refit = Vec::new();
        for ((s, &(shape, ..)), &flat) in p.shapes.iter().zip(&ids.shapes).zip(&shape_flat) {
            let step = sources[s.mesh as usize].source.header.step();
            for g in &s.groups {
                groups.push(EditGroupGpu { mesh: shape, ..*g });
                let k = flat
                    + s.own
                        .binary_search(&g.page)
                        .expect("a group's page is copied");
                refit.extend(
                    (g.first_cluster..g.first_cluster + g.cluster_count).map(|local| EditJob {
                        // SAFETY: the page lives in the edit's block.
                        page: unsafe {
                            GpuPtr::from_address(orr_gpu::GpuAddress(loaded.addresses[k]))
                        },
                        local,
                        cluster_id: page_bases[k] + local,
                        step,
                        mesh_cluster: page_firsts[k] + local,
                    }),
                );
            }
        }
        let tables = EditTables::new(
            w.device,
            &EditTablesDesc {
                spheres: p.spheres.as_deref(),
                groups: &groups,
                own_groups: p.groups.len() as u32,
                placed_base,
                placed: &placed_elements,
                placed_moving: elements.moving as u32,
                chosen: &chosen,
                element_count: src_gpu.element_count,
                rows: rows_first,
                rest_clusters: rest.len() as u32,
                rest_hash: accel::cut_hash(&rest.iter().map(|c| c.key).collect::<Vec<_>>()),
                animated_parts: src_gpu.animated_parts,
                rest_parted: rest.iter().any(|c| c.part.is_some()),
                pages: (loaded.block.gpu(), loaded.pages_bytes),
                clusters: src_gpu.cluster_count,
                row: u32::from(stream.finest_level().is_none()),
                parts: &parts,
                skin: src_skin.map(|source| EditSkin {
                    source,
                    cut: &level0,
                }),
            },
        )?;

        // The source mesh's page table: its own pages' copies, else the source's.
        let own_count = p.own.len();
        let at_own = |q: u32| p.own.binary_search(&q).ok();
        let mut table = vec![0u64; page_count as usize];
        let mut bases = vec![0u32; page_count as usize];
        let mut own = vec![false; page_count as usize];
        for (q, info) in stream.pages.iter().enumerate() {
            let q32 = q as u32;
            (table[q], bases[q]) = match at_own(q32) {
                Some(k) => {
                    own[q] = true;
                    (loaded.addresses[k], page_bases[k])
                }
                None => match self.streaming.streamed_page(p.mount, p.mesh, q32) {
                    Some(Some(state)) => state,
                    Some(None) => (0, 0),
                    None => (source.addresses[q], source.cluster_base + info.first),
                },
            };
        }
        w.put(self.mesh_pages.table.entry(start), &table)?;
        w.put(self.mesh_pages.bases.entry(start), &bases)?;
        let clusters = self.accel.clusters.gpu().offset(base);
        clusters.put(w, &refs, &vec![0; refs.len()])?;

        // A private shape mesh holds its finest level only, all of it copied.
        let mut shape_gpus = Vec::with_capacity(p.shapes.len());
        for ((s, &(shape, at, pages)), &flat) in p.shapes.iter().zip(&ids.shapes).zip(&shape_flat) {
            let src = &sources[s.mesh as usize];
            let mut table = vec![0u64; pages as usize];
            let mut bases = vec![0u32; pages as usize];
            for (k, &q) in (flat..).zip(&s.own) {
                (table[q as usize], bases[q as usize]) = (loaded.addresses[k], page_bases[k]);
            }
            w.put(self.mesh_pages.table.entry(at), &table)?;
            w.put(self.mesh_pages.bases.entry(at), &bases)?;
            let gpu = MeshGpu {
                projections: GpuPtr::NULL,
                pages: at,
                node_pages: at + pages,
                level_count: 1,
                selectable: 1,
                rt_cuts: GpuPtr::NULL,
                rt_cut_count: 0,
                masks: GpuPtr::NULL,
                mask_count: 0,
                edit: tables.edit,
                fine_cuts: 0,
                ..src.gpu
            };
            w.put(self.meshes.entry(shape), &[gpu])?;
            shape_gpus.push(gpu);
        }

        let mut rest = EditRest::new(rest);
        rest.add(w.device, 0, tables.rest_slots())?;
        let clas = EditClas::new(
            w.device,
            &ClasInputs {
                pages: Vec::from_fn(own_count, |k| {
                    (loaded.addresses[k], micromap(k), &loaded.clusters[k][..])
                }),
                card_micromaps: &source.card_micromaps,
                cluster_bases: page_bases[..own_count].to_vec(),
                firsts: page_firsts[..own_count].to_vec(),
                header: &stream.header,
                bounds,
                non_opaque: &stream.non_opaque,
                whole: p.spheres.is_none(),
                clas_triangles: self.accel.limits.clas_triangles,
                templates: src_skin.map(|_| tables.templates),
                placed: placed_inputs,
                refit,
            },
            rest,
        )?;

        // The merged stage would bypass what the edit pins. Part BLAS are gathered with the cut,
        // and its placed element clusters go to their elements' parts'.
        let level_count = src_gpu.level_count.min(1);
        let gpu = MeshGpu {
            projections: GpuPtr::NULL,
            pages: start,
            merge_error: f32::INFINITY,
            root_count: src_gpu
                .root_count
                .min(src_gpu.part_count * src_gpu.section_count),
            level_count,
            element_levels: level_count,
            rt_cuts: tables.rt_cut,
            rt_cut_count: 1,
            selectable: 1,
            whole_cut: 0,
            parts: tables.parts,
            masks: GpuPtr::NULL,
            mask_count: 0,
            skin: tables.skin,
            edit: tables.edit,
            fine_cuts: 0,
            run_parts: src_gpu.animated_parts,
            ..src_gpu
        };
        w.put(self.meshes.entry(mesh), &[gpu])?;
        self.note_features(mesh, &gpu);
        for ((s, &(shape, at, pages)), gpu) in p.shapes.iter().zip(&ids.shapes).zip(&shape_gpus) {
            self.note_features(shape, gpu);
            self.entry_owners.insert(
                at,
                EntryOwner {
                    mount: p.mount,
                    mesh: s.mesh,
                    pages,
                    nodes: 0,
                },
            );
        }
        let source = w.model_cpu[p.model.0 as usize];
        // Its runs hold the elements it did not choose, beside a posed copy's parts.
        let run_elements = chosen.len() < src_gpu.element_count as usize;
        // An edit's copies gather the clusters it holds and the placed clusters of the elements
        // it chose, in one BLAS, or by part in a BLAS for its body, one per animated part and one
        // of the whole cut at rest.
        let parted = src_gpu.animated_parts > 0;
        let mut cpu = ModelCpu {
            edit: true,
            chained: false,
            elements: if run_elements { gpu.element_count } else { 0 },
            run_parts: gpu.run_parts,
            work: CopyWork {
                rt_clusters: source.work.clusters + elements.moving as u32,
                rt_blas: if parted {
                    2 + src_gpu.animated_parts
                } else {
                    1
                },
                ..source.work
            },
            ..source
        };
        cpu.set_runs(false, false);
        let record = ModelGpu {
            mesh,
            bounds_min: bounds.min,
            bounds_max: bounds.max,
            chain_count: 0,
            chain_flags: cpu.run_flags(),
            chain_traced: 0,
            stand_in: NO_MODEL,
            still_distance: 0.0,
            motion_pixels: 0.0,
            ..src_model
        };
        w.put(self.models.entry(model), &[record])?;
        let id = ModelId(model);
        let i = id.0 as usize;
        if w.model_cpu.len() <= i {
            w.model_cpu.resize(i + 1, ModelCpu::default());
        }
        if w.forms.len() <= i {
            w.forms.resize(i + 1, ModelForms::default());
        }
        w.model_cpu[i] = cpu;
        w.forms[i] = ModelForms::default();
        self.owners.insert(id, (p.mount, p.mesh));
        if let Some(row) = self.rows.get(&p.model).cloned() {
            self.put_row(id, row.materials, row.runs);
        }
        // As a mesh without entries, an edit of one owns none.
        if page_count > 0 {
            self.entry_owners.insert(
                start,
                EntryOwner {
                    mount: p.mount,
                    mesh: p.mesh,
                    pages: page_count,
                    nodes: 0,
                },
            );
        }
        let mirror = Arc::new(Mirror {
            entries: start,
            own,
        });
        self.streaming.add_mirror(p.mount, p.mesh, &mirror);
        Ok(EditLive {
            model: id,
            mesh,
            masks: MaskTable::default(),
            mount: p.mount,
            source_mesh: p.mesh,
            ids: ids.clone(),
            group_count: groups.len() as u32,
            tables,
            clas,
            dirty: false,
            without_motion: false,
            // Nothing has filled the copy of last frame's pages yet.
            stale: true,
            rebuilt: None,
            moved: false,
            parted,
            mirror,
            loaded,
            holds: p.holds.clone(),
        })
    }

    /// Opens the frame's edit budget of `triangles`.
    pub(crate) fn begin_edits(&mut self, triangles: u32) {
        self.edit_room = triangles;
        self.edit_first = true;
    }

    /// Whether an edit of `triangles` may rebuild this frame, within the frame's budget.
    fn admit_edit(room: &mut u32, first: &mut bool, triangles: u32) -> bool {
        if !*first && triangles > *room {
            return false;
        }
        *room = room.saturating_sub(triangles);
        *first = false;
        true
    }

    pub(crate) fn edit_dirty(&mut self, id: EditId, motion: bool) -> bool {
        let Some(Some(EditEntry::Live(e))) = self.edits.get_mut(id.0 as usize) else {
            return false;
        };
        if !e.clas.built {
            return false;
        }
        if !e.dirty {
            e.dirty = Self::admit_edit(&mut self.edit_room, &mut self.edit_first, e.clas.triangles);
        }
        e.without_motion = !motion;
        e.dirty
    }

    /// Whether a copy of an edit may gather one BLAS per animated part.
    pub(crate) fn has_parted_edit(&self) -> bool {
        self.edits
            .iter()
            .flatten()
            .any(|e| matches!(e, EditEntry::Live(e) if e.parted))
    }

    /// Brings the copy of last frame's pages up to date before the scene compute point, for
    /// each edit its kernels changed last frame.
    pub(crate) fn record_edit_history(&self, list: &mut orr_gpu::CommandList<'_>) {
        let mut copies = Vec::new();
        for e in self.edits.iter().flatten() {
            let EditEntry::Live(e) = e else { continue };
            if e.stale {
                e.history(&self.elements, &mut copies);
            }
        }
        record_page_copies(list, &copies);
    }

    /// Records this frame's edit rebuilds after the scene compute point: the dirty edits and
    /// those not yet built.
    pub(crate) fn record_edits(
        &mut self,
        device: &Device,
        window: &UploadWindow,
        list: &mut orr_gpu::CommandList<'_>,
    ) -> Result<()> {
        let (room, first) = (&mut self.edit_room, &mut self.edit_first);
        let mut todo: Vec<(&EditClas, bool)> = Vec::new();
        let mut without_motion = Vec::new();
        for e in self.edits.iter_mut().flatten() {
            let EditEntry::Live(e) = e else { continue };
            let build = if e.clas.built {
                let dirty = std::mem::take(&mut e.dirty);
                if dirty && e.without_motion {
                    e.history(&self.elements, &mut without_motion);
                }
                e.moved = dirty && !e.without_motion;
                dirty
            } else {
                Self::admit_edit(room, first, e.clas.triangles)
            };
            e.rebuilt = if build {
                Some(true)
            } else {
                (e.clas.built && e.clas.rest.unbuilt()).then_some(false)
            };
            todo.extend(e.rebuilt.map(|rebuild| (&e.clas, rebuild)));
        }
        if todo.is_empty() {
            return Ok(());
        }
        let recorder = EditRecorder {
            device,
            window,
            kernels: &self.accel.kernels,
            clas: self.accel.clusters.gpu().clas,
            elements: self.elements.gpu(),
        };
        list.begin_pass("edits", false);
        recorder.record(list, &todo, &mut self.edit_scratch)?;
        record_page_copies(list, &without_motion);
        list.end_pass();
        Ok(())
    }

    /// Ends an edit once `frame` has completed.
    pub(crate) fn destroy_edit(&mut self, id: EditId, frame: u64, forms: &mut [ModelForms]) {
        let Some(slot) = self.edits.get_mut(id.0 as usize) else {
            return;
        };
        match slot.take() {
            Some(EditEntry::Pending(p)) => p.cancel.store(true, Ordering::Relaxed),
            Some(EditEntry::Live(e)) => {
                if let Some(x) = forms.get_mut(e.model.0 as usize) {
                    *x = ModelForms::default();
                }
                self.streaming
                    .remove_mirror(e.mount, e.source_mesh, &e.mirror);
                self.streaming.release(&e.holds);
                self.owners.remove(&e.model);
                self.drop_row(e.model);
                self.mask_work.tables.remove(&e.mesh);
                self.retired_edits.push((frame, e));
            }
            Some(EditEntry::Failed(_)) | None => {}
        }
    }

    /// Gives `model` the row of its materials from entry `materials` with `runs`.
    fn put_row(&mut self, model: ModelId, materials: u32, runs: Arc<[RowRun]>) {
        self.rows_epoch += 1;
        let made = self.rows_epoch;
        self.rows.insert(
            model,
            ModelRow {
                materials,
                runs,
                made,
            },
        );
    }

    fn drop_row(&mut self, model: ModelId) {
        if self.rows.remove(&model).is_some() {
            self.rows_epoch += 1;
        }
    }

    pub(crate) fn source_mesh(&self, model: ModelId) -> &MeshHeader {
        let (mount, mesh) = self.owners[&model];
        let source =
            &self.resident(mount).expect("mounted mesh").edit_sources[mesh as usize].source;
        &source.header
    }

    /// Requests every streamed unit of `model`'s mesh for the next step 1.
    pub(crate) fn prefetch(&mut self, model: ModelId, cell_distance: u32) {
        if let Some(&(mount, mesh)) = self.owners.get(&model) {
            self.streaming.prefetch(mount, mesh, cell_distance);
        }
    }

    /// The prototypes of page `id`: their models looked up in the page's mount, then in the
    /// other ready mounts, and their overrides.
    pub(crate) fn page_prototypes(&self, id: PageId) -> Result<Vec<PagePrototype>> {
        let page = self.page(id).ok_or(Error::UnknownPage(id))?;
        let search = self.search_from(page.mount)?;
        page.info
            .prototypes
            .iter()
            .map(|p| {
                let missing = || Error::Missing {
                    mount: page.mount,
                    asset: p.model,
                };
                let (r, model) = search
                    .iter()
                    .find_map(|r| r.models.get(&p.model).map(|&m| (*r, m)))
                    .ok_or_else(missing)?;
                let overrides = page.info.sections_of(p);
                let mut mask = 0u16;
                let mut sets = None;
                let base = &r.model_materials[&model];
                if overrides.len() > base.len() {
                    return Err(Error::Pack(orr_pack::Error::Malformed(
                        "prototype overrides past its model's sections",
                    )));
                }
                for (s, o) in overrides.iter().enumerate() {
                    if o.hidden != 0 && s < 16 {
                        mask |= 1 << s;
                    }
                    if o.material != AssetId::NONE {
                        let m = search
                            .iter()
                            .find_map(|r| r.materials.get(&o.material))
                            .ok_or(Error::Missing {
                                mount: page.mount,
                                asset: o.material,
                            })?;
                        sets.get_or_insert_with(|| base.clone())[s] = *m;
                    }
                }
                let pose = u8::try_from(p.pose).map_err(|_| {
                    Error::Pack(orr_pack::Error::Malformed("prototype pose past 255"))
                })?;
                Ok(PagePrototype {
                    model,
                    records: u32::from(p.records),
                    sets,
                    mask,
                    pose,
                    flags: p.flags,
                })
            })
            .collect()
    }

    /// The slot of page `id`, unless its pack has gone.
    fn page_slot(&self, id: PageId) -> Option<usize> {
        let slot = id.slot as usize;
        (self.page_generations.get(slot) == Some(&id.generation)).then_some(slot)
    }

    /// Page `id`, while its pack holds it.
    pub(crate) fn page(&self, id: PageId) -> Option<&InstancePage> {
        self.pages[self.page_slot(id)?].as_ref()
    }

    pub(crate) fn page_mut(&mut self, id: PageId) -> Option<&mut InstancePage> {
        let slot = self.page_slot(id)?;
        self.pages[slot].as_mut()
    }

    /// The box of page `id` in world space, as a center and radius.
    pub(crate) fn page_sphere(&self, id: PageId, cell_log2: u32) -> Option<(DVec3, f64)> {
        let h = self.page(id)?.info.header;
        let cell = IVec3::from_array(h.cell).as_dvec3() * f64::from(1u32 << cell_log2);
        let half = Vec3::from_array(h.extent).as_dvec3() * 0.5;
        Some((
            cell + Vec3::from_array(h.origin).as_dvec3() + half,
            half.length(),
        ))
    }

    /// The bytes page `id`'s records and exact table take in the instance page pool.
    pub(crate) fn page_bytes(&self, id: PageId) -> u64 {
        self.page(id)
            .map_or_default(|p| u64::from(p.bytes).next_multiple_of(256))
    }

    /// The records unit of page `id`.
    pub(crate) fn page_key(&self, id: PageId) -> Option<Key> {
        self.page_keys[self.page_slot(id)?]
    }

    /// Requests the records of page `id` for the next step, from `source`.
    pub(crate) fn request_page(&mut self, id: PageId, cell_distance: u32, source: RequestSource) {
        if let Some(k) = self.page_key(id) {
            self.streaming.request_unit(k, cell_distance, source);
        }
    }

    /// The bytes window `window` of page `id`'s rows takes in the instance page pool.
    pub(crate) fn window_bytes(&self, id: PageId, window: u32) -> u64 {
        self.page(id).map_or_default(|p| {
            u64::from(p.info.header.motion_window_bytes(window)).next_multiple_of(256)
        })
    }

    /// Requests window `window` of page `id`'s rows for the next step, from `source`.
    pub(crate) fn request_window(
        &mut self,
        id: PageId,
        window: u32,
        cell_distance: u32,
        source: RequestSource,
    ) {
        if let Some(Key { mount, unit }) = self.page_key(id) {
            let unit = unit + 1 + window;
            self.streaming
                .request_unit(Key { mount, unit }, cell_distance, source);
        }
    }

    /// Requests what page `id` needs to stand where it starts: its records, and on an animated
    /// page the window of its start.
    pub(crate) fn prefetch_page(&mut self, id: PageId, cell_distance: u32) {
        self.request_page(id, cell_distance, RequestSource::Hints);
        let Some(p) = self.page(id) else {
            return;
        };
        if !p.info.motion_times.is_empty() {
            let h = p.info.header;
            let (k, _) = orr_pack::instance::motion_interval(&p.info.motion_times, h.motion_start);
            let window = k as u32 / h.motion_window;
            self.request_window(id, window, cell_distance, RequestSource::Hints);
        }
    }

    /// Requests the records of the pages meeting the sphere and every streamed unit of the
    /// models they place, nearer pages first, for the next step.
    pub(crate) fn prefetch_region(&mut self, center: DVec3, radius: f64, cell_log2: u32) {
        let edge = f64::from(1u32 << cell_log2);
        for slot in 0..self.pages.len() {
            let id = PageId {
                slot: slot as u32,
                generation: self.page_generations[slot],
            };
            let Some((c, r)) = self.page_sphere(id, cell_log2) else {
                continue;
            };
            let gap = (c.distance(center) - r - radius).max(0.0);
            if gap > 0.0 {
                continue;
            }
            let cells = (c.distance(center) / edge) as u32;
            self.prefetch_page(id, cells);
            let Ok(protos) = self.page_prototypes(id) else {
                continue;
            };
            for p in protos {
                self.prefetch(p.model, cells);
            }
        }
    }

    /// What the traversal needs of the resident meshes' hierarchies.
    pub(crate) fn hierarchy(&self) -> Hierarchy {
        let mut h = Hierarchy::default();
        for e in self.entries.iter().flatten() {
            let Entry::Ready(r) = e else { continue };
            for &depth in &r.hierarchy {
                h.depth = h.depth.max(depth.unwrap_or(PAGED_DEPTH));
            }
        }
        h
    }

    /// Clip `id` of mount `m`, read from its pack.
    pub(crate) fn decode_clip(&self, m: MountId, id: AssetId) -> Result<Clip> {
        self.lookup(m, id, |r| &r.clips)?;
        let a = &self.resident(m)?.source.archive;
        let entry = a.find(id).expect("a resident clip's entry");
        let read = |b: &Blob| {
            let mut bytes = vec![0; b.raw_len as usize];
            a.read(b, &mut bytes).map(|()| bytes)
        };
        let [head, samples] = a.blobs(entry) else {
            return Err(orr_pack::Error::Malformed("clip blobs").into());
        };
        Ok(Clip::parse(&read(head)?, &read(samples)?)?)
    }

    /// Queues blob `blob` of asset `id` of mount `m` into `target`.
    pub(crate) fn request_blob(
        &mut self,
        m: MountId,
        id: AssetId,
        blob: u32,
        target: crate::BlobTarget,
    ) -> Result<crate::BlobId> {
        let r = self.resident(m)?;
        let a = &r.source.archive;
        let missing = Error::Missing {
            mount: m,
            asset: id,
        };
        let e = a.find(id).ok_or(missing)?;
        let b = *a
            .blobs(e)
            .get(blob as usize)
            .ok_or(Error::Pack(orr_pack::Error::Malformed(
                "blob index outside its entry",
            )))?;
        let source = Arc::clone(&r.source);
        Ok(self.streaming.request_blob(&source, b, target))
    }

    /// Hands the traversal's page requests and reads of a completed frame to the residency
    /// step of `frame`.
    pub(crate) fn page_feedback(&mut self, feedback: &PageFeedback, frame: u64) {
        for &(entry, error) in &feedback.wanted {
            let owner = self.entry_owners.range(..=entry).next_back();
            if let Some((&start, &o)) = owner {
                o.feedback(&mut self.streaming, entry - start, Some(error), frame);
            }
        }
        // Touched entries rise, so the owner of each is the last range starting at or before it.
        let mut owners = self.entry_owners.iter().peekable();
        let mut owner: Option<(u32, EntryOwner)> = None;
        for (w, &word) in feedback.touched.iter().enumerate() {
            let mut bits = word;
            while let Some(bit) = bits.lowest_one() {
                let entry = 32 * w as u32 + bit;
                bits &= bits - 1;
                while let Some((&start, &o)) = owners.next_if(|&(&start, _)| start <= entry) {
                    owner = Some((start, o));
                }
                if let Some((start, o)) = owner {
                    o.feedback(&mut self.streaming, entry - start, None, frame);
                }
            }
        }
    }

    /// A new pending mount and the flag that cancels it.
    pub(crate) fn add(&mut self) -> (MountId, Arc<AtomicBool>) {
        let cancel = Arc::new(AtomicBool::new(false));
        self.entries.push(Some(Entry::Pending(Arc::clone(&cancel))));
        (MountId(self.entries.len() as u32 - 1), cancel)
    }

    pub(crate) fn state(&self, m: MountId) -> LoadState {
        match self.entries.get(m.0 as usize).and_then(Option::as_ref) {
            Some(Entry::Pending(_)) => LoadState::Pending,
            Some(Entry::Ready(_)) => LoadState::Ready,
            Some(Entry::Failed(e)) => LoadState::Failed(Arc::clone(e)),
            Some(Entry::Unmounted) | None => LoadState::Failed(Arc::new(Error::UnknownMount(m))),
        }
    }

    /// Ready mount `m`, then the other ready mounts: where what `m` names is found.
    pub(crate) fn search_from(&self, m: MountId) -> Result<Vec<&Resident>> {
        let home = self.resident(m)?;
        let others = self.ready().filter(|&(id, _)| id != m).map(|(_, r)| r);
        Ok(std::iter::once(home).chain(others).collect())
    }

    pub(crate) fn resident(&self, m: MountId) -> Result<&Resident> {
        match self.entries.get(m.0 as usize).and_then(Option::as_ref) {
            Some(Entry::Ready(r)) => Ok(r),
            Some(Entry::Pending(_)) => Err(Error::NotReady(m)),
            Some(Entry::Failed(_)) => Err(Error::MountFailed(m)),
            Some(Entry::Unmounted) | None => Err(Error::UnknownMount(m)),
        }
    }

    fn note_features(&mut self, mesh: u32, gpu: &MeshGpu) {
        let f = MeshFeatures {
            cards: gpu.attributes & u32::from(MeshHeader::CARDS) != 0,
            elements: gpu.element_count != 0,
        };
        if f.cards || f.elements {
            self.mesh_features.insert(mesh, f);
        }
    }

    /// Whether a mounted mesh holds clusters of cards.
    pub(crate) fn cards(&self) -> bool {
        self.mesh_features.values().any(|f| f.cards)
    }

    /// Whether a mounted mesh holds elements.
    pub(crate) fn elements(&self) -> bool {
        self.mesh_features.values().any(|f| f.elements)
    }

    /// Whether `model` with a mesh belongs to a ready mount or to a live edit of one.
    pub(crate) fn is_live(&self, model: ModelId) -> bool {
        self.owners
            .get(&model)
            .is_some_and(|&(m, _)| self.resident(m).is_ok())
    }

    /// The pages of ready mount `m`; none for other mounts.
    pub(crate) fn pages_of(&self, m: MountId) -> Vec<PageId> {
        self.resident(m)
            .map_or_default(|r| r.pages.values().copied().collect())
    }

    /// Ends every edit of mount `m`'s meshes with it.
    fn destroy_edits_of(&mut self, m: MountId, frame: u64, forms: &mut [ModelForms]) {
        let of: Vec<EditId> = (0..self.edits.len())
            .filter(|&i| match &self.edits[i] {
                Some(EditEntry::Pending(p)) => p.mount == m,
                Some(EditEntry::Live(e)) => e.mount == m,
                _ => false,
            })
            .map(|i| EditId(i as u32))
            .collect();
        for id in of {
            self.destroy_edit(id, frame, forms);
        }
    }

    /// What each table that all scenes read holds, but the materials'.
    pub(crate) fn table_fills(&self) -> [TableFill; 7] {
        [
            self.models.fill(None),
            self.meshes.fill(None),
            self.model_materials.fill(None),
            self.elements.fill(None),
            self.card_sets.fill(None),
            self.mesh_pages.table.fill(None),
            self.mesh_pages.bases.fill(None),
        ]
    }

    /// The models of ready mount `m`, and of the edits of its meshes; none for other mounts.
    pub(crate) fn models_of(&self, m: MountId) -> Vec<ModelId> {
        let own = self.resident(m).map(|r| r.models.values().copied());
        let edited = self.edits.iter().flatten().filter_map(|e| match e {
            EditEntry::Live(e) if e.mount == m => Some(e.model),
            _ => None,
        });
        own.into_iter().flatten().chain(edited).collect()
    }

    /// The model of live edit `id`.
    pub(crate) fn edit_model(&self, id: EditId) -> Option<ModelId> {
        match self.edits.get(id.0 as usize)? {
            Some(EditEntry::Live(e)) => Some(e.model),
            _ => None,
        }
    }

    pub(crate) fn lookup<T: Clone>(
        &self,
        m: MountId,
        id: AssetId,
        table: impl FnOnce(&Resident) -> &BTreeMap<AssetId, T>,
    ) -> Result<T> {
        table(self.resident(m)?)
            .get(&id)
            .cloned()
            .ok_or(Error::Missing {
                mount: m,
                asset: id,
            })
    }

    /// Unmounts `m`: a pending mount is canceled, a ready one is freed once `frame` has
    /// completed.
    pub(crate) fn unmount(&mut self, m: MountId, frame: u64, forms: &mut [ModelForms]) {
        self.destroy_edits_of(m, frame, forms);
        let Some(slot) = self.entries.get_mut(m.0 as usize) else {
            return;
        };
        match slot.take() {
            Some(Entry::Pending(cancel)) => {
                cancel.store(true, Ordering::Relaxed);
                self.streaming.placed().give_back(m);
                *slot = Some(Entry::Unmounted);
            }
            Some(Entry::Ready(r)) => {
                let mut r = *r;
                self.free_pages(&mut r);
                for id in r.models.values() {
                    if let Some(f) = forms.get_mut(id.0 as usize) {
                        *f = ModelForms::default();
                    }
                }
                self.streaming.unregister(m, frame);
                self.retired.push((frame, r));
            }
            Some(Entry::Unmounted) => *slot = Some(Entry::Unmounted),
            Some(Entry::Failed(_)) | None => {}
        }
    }

    /// The resident cluster table.
    pub(crate) fn clusters(&self) -> &crate::clusters::ClusterTable {
        &self.accel.clusters
    }

    /// Moves the model, mesh, section-material, element, card set and mesh page tables that grew
    /// since the last upload: see [`Table::land`].
    pub(crate) fn land(&self, to: &mut Landing<'_>) -> Result<()> {
        self.models.land(to)?;
        self.meshes.land(to)?;
        self.model_materials.land(to)?;
        self.elements.land(to)?;
        self.card_sets.land(to)?;
        self.mesh_pages.land(to)?;
        Ok(())
    }

    /// Frees the mounts unmounted at or before `completed`.
    pub(crate) fn retire(&mut self, completed: u64, materials: &MaterialTable) {
        let (done, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.retired)
            .into_iter()
            .partition(|(f, _)| *f <= completed);
        self.retired = keep;
        for (_, r) in done {
            self.release(r, materials);
        }
        self.retired_masks.retain(|(f, _)| *f > completed);
        let (done, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.retired_edits)
            .into_iter()
            .partition(|(f, _)| *f <= completed);
        self.retired_edits = keep;
        for (_, e) in done {
            if let Some(start) = e.ids.pages_at
                && e.ids.page_count > 0
            {
                self.entry_owners.remove(&start);
            }
            self.free_edit_ids(&e.ids);
        }
    }

    /// Ends the pages of `r` at once: nothing on the GPU follows a slot, and what a frame in
    /// flight reads of them lives in the stream pool.
    fn free_pages(&mut self, r: &mut Resident) {
        r.sources.clear();
        for id in std::mem::take(&mut r.pages).into_values() {
            let slot = id.slot as usize;
            self.pages[slot] = None;
            self.page_keys[slot] = None;
            self.page_generations[slot] += 1;
        }
    }

    fn release(&mut self, mut r: Resident, materials: &MaterialTable) {
        for id in r.models.values() {
            self.owners.remove(id);
            self.drop_row(*id);
            self.models.free(id.0, 1);
        }
        for &id in &r.meshes {
            self.meshes.free(id, 1);
            self.masks.remove(&id);
            self.mask_work.tables.remove(&id);
            self.mesh_features.remove(&id);
        }
        for &(s, n) in &r.page_ranges {
            self.entry_owners.remove(&s);
            self.mesh_pages.free(s, n);
        }
        for &(s, n) in &r.material_ranges {
            self.model_materials.free(s, n);
        }
        for &(s, n) in &r.element_ranges {
            self.elements.free(s, n);
        }
        for &(s, n) in &r.card_set_ranges {
            self.card_sets.free(s, n);
        }
        for id in r.materials.values() {
            materials.free(*id);
        }
        self.free_pages(&mut r);
        self.accel.clusters.free_all(&r.cluster_ranges);
    }

    /// Applies a batch the loading side finished: allocates its ids and table ranges and
    /// writes its table records, or drops it when the mount was unmounted.
    pub(crate) fn apply(&mut self, batch: Batch, w: &mut Apply<'_>) {
        let i = batch.mount.0 as usize;
        if !matches!(self.entries.get(i), Some(Some(Entry::Pending(_)))) {
            if let Ok(r) = batch.result {
                self.accel.clusters.free_all(&r.cluster_ranges);
            }
            if let Some(slot) = self.entries.get_mut(i) {
                *slot = None;
            }
            return;
        }
        let entry = match (batch.result, failure(w.device, &batch.points)) {
            (Err(e), _) => Entry::Failed(e),
            (Ok(r), Some(e)) => {
                self.accel.clusters.free_all(&r.cluster_ranges);
                Entry::Failed(Arc::new(e))
            }
            (Ok(r), None) => match self.place(batch.mount, r, w) {
                Ok(r) => Entry::Ready(Box::new(r)),
                Err(e) => Entry::Failed(Arc::new(e)),
            },
        };
        if let Entry::Failed(_) = entry {
            self.streaming.placed().give_back(batch.mount);
        }
        self.entries[i] = Some(entry);
    }

    fn place(&mut self, mount: MountId, r: Resolved, w: &mut Apply<'_>) -> Result<Resident> {
        let mut res = Resident {
            models: BTreeMap::new(),
            textures: r.textures.iter().map(|t| (t.id, t.slot.index)).collect(),
            texture_primaries: r.textures.iter().map(|t| (t.id, t.primaries)).collect(),
            materials: BTreeMap::new(),
            pages: BTreeMap::new(),
            skeletons: r.skeletons.into_iter().collect(),
            clips: r.clips.into_iter().collect(),
            volumes: r.volumes.into_iter().collect(),
            splats: r.fields,
            layouts: r.layouts.into_iter().collect(),
            sources: BTreeMap::new(),
            source: Arc::clone(&r.source),
            meshes: Vec::new(),
            rt: Vec::new(),
            hierarchy: Vec::new(),
            edit_sources: Vec::new(),
            shapes: Vec::new(),
            model_gpus: HashMap::new(),
            model_materials: HashMap::new(),
            page_ranges: Vec::new(),
            material_ranges: Vec::new(),
            element_ranges: Vec::new(),
            card_set_ranges: Vec::new(),
            card_set_bytes: r.card_sets.iter().map(|s| s.bytes).collect(),
            cluster_ranges: r.cluster_ranges,
            _blocks: r.blocks,
            _accel: r.accel,
            placed_textures: r.textures,
        };
        let resolved = (r.materials, r.meshes, r.models, r.pages, r.cages, r.grooms);
        for n in &r.neural {
            if let Err(e) = w.put(n.record, &[n.gpu]) {
                self.release(res, w.materials);
                return Err(e);
            }
        }
        for (table, words) in &r.tiles {
            if let Err(e) = w.put(*table, words) {
                self.release(res, w.materials);
                return Err(e);
            }
        }
        let result = self.fill(mount, &r.source, &mut res, resolved, w);
        match result {
            Ok(()) => Ok(res),
            Err(e) => {
                for id in res.models.values() {
                    if let Some(f) = w.forms.get_mut(id.0 as usize) {
                        *f = ModelForms::default();
                    }
                }
                self.streaming.unregister(mount, 0);
                self.release(res, w.materials);
                Err(e)
            }
        }
    }

    fn fill(
        &mut self,
        mount: MountId,
        source: &Arc<BlobSource>,
        res: &mut Resident,
        (materials, meshes, models, pages, cages, grooms): ResolvedTables,
        w: &mut Apply<'_>,
    ) -> Result<()> {
        let mut material_ids = Vec::with_capacity(materials.len());
        for (id, ..) in &materials {
            let mid = w.materials.alloc(w.device)?;
            res.materials.insert(*id, mid);
            material_ids.push(mid);
        }
        let mut records: Vec<MaterialGpu> = materials.iter().map(|m| m.1).collect();
        for (i, &(.., back)) in materials.iter().enumerate() {
            let Some(b) = back else { continue };
            records[i].back = material_ids[b].0;
            records[i].flags |= material_flags::HAS_BACK;
        }
        for (m, &mid) in records.iter().zip(&material_ids) {
            let record = w.materials.mount(mid, m)?;
            w.put(w.materials.table.entry(mid.0), &[record])?;
        }
        // Every id first, as a mesh's elements name their shape meshes'.
        for _ in &meshes {
            let id = self.meshes.alloc(w.device, 1)?;
            res.meshes.push(id);
        }
        let mesh_ids = res.meshes.clone();
        let mut entries = Vec::with_capacity(meshes.len());
        for (k, (m, &id)) in meshes.iter().zip(&mesh_ids).enumerate() {
            let n = m.page_addresses.len() as u32 + m.gpu.fine_cuts;
            let start = self.mesh_pages.alloc(w.device, n)?;
            // A mesh without entries owns none: its start names another mesh's.
            if n > 0 {
                res.page_ranges.push((start, n));
                self.entry_owners.insert(
                    start,
                    EntryOwner {
                        mount,
                        mesh: k as u32,
                        pages: m.gpu.page_count,
                        nodes: m.gpu.node_page_count,
                    },
                );
            }
            w.put(self.mesh_pages.table.entry(start), &m.page_addresses)?;
            entries.push(start);
            let shape = m.header.attributes & MeshHeader::SHAPE != 0;
            let pinned = &m.all_pages[..m.gpu.pinned_pages as usize];
            let firsts: Vec<u32> = pinned.iter().map(|p| m.cluster_base + p.first).collect();
            w.put(self.mesh_pages.bases.entry(start), &firsts)?;
            let rows: Vec<ElementGpu> = (m.elements.iter())
                .map(|e| ElementGpu {
                    placement: e.placement.rows,
                    mesh: mesh_ids[m.shape_meshes[e.shape as usize]],
                    sections: m.shapes[e.shape as usize].sections.first,
                    part: e.part,
                    scale: e.scale,
                })
                .collect();
            let elements = put_rows(&self.elements, &mut res.element_ranges, &rows, w)?;
            let card_sets = put_rows(&self.card_sets, &mut res.card_set_ranges, &m.card_rows, w)?;
            let gpu = MeshGpu {
                pages: start,
                node_pages: start + m.gpu.page_count,
                elements,
                card_sets,
                ..m.gpu
            };
            w.put(self.meshes.entry(id), &[gpu])?;
            self.note_features(id, &gpu);
            let clusters = self.accel.clusters.gpu().offset(m.cluster_base);
            clusters.put(w, &m.refs, &m.clas)?;
            res.rt.push(m.rt.clone());
            res.hierarchy.push(m.depth);
            res.edit_sources.push(EditMesh {
                gpu,
                addresses: m.page_addresses.clone(),
                cluster_base: m.cluster_base,
                source: Arc::new(EditSource {
                    entry: m.entry,
                    header: m.header,
                    groups: Arc::clone(&m.groups),
                    pages: m.all_pages.clone(),
                    non_opaque: m.non_opaque.clone(),
                    levels: m.levels.clone(),
                }),
                skin: m.skin_record,
                joints: m.parts[m.gpu.first_animated as usize..]
                    .iter()
                    .map(|p| u32::from(p.joint))
                    .collect(),
                element_rows: rows,
                element_shapes: (m.elements.iter())
                    .map(|e| m.shape_meshes[e.shape as usize] as u32)
                    .collect(),
                shape_sections: m.shape_sections.clone(),
                shape_clusters: if shape {
                    m.clusters.clone()
                } else {
                    Vec::new()
                },
                shape_micromaps: if shape {
                    m.page_micromaps.clone()
                } else {
                    Vec::new()
                },
                card_micromaps: m.card_micromaps.clone(),
            });
            res.shapes.push(
                (m.shapes.iter().zip(&m.shape_meshes))
                    .map(|(s, &k)| (k as u32, m.shape_sections[s.sections.range()].to_vec()))
                    .collect(),
            );
        }
        // Taken first: a model names its stand-in's.
        let mut model_ids = Vec::with_capacity(models.len());
        for m in &models {
            let id = ModelId(self.models.alloc(w.device, 1)?);
            res.models.insert(m.id, id);
            model_ids.push(id);
        }
        for (m, &id) in models.iter().zip(&model_ids) {
            let n = m.materials.len() as u32;
            let start = self.model_materials.alloc(w.device, n)?;
            res.material_ranges.push((start, n));
            let section_materials: Vec<MaterialId> =
                m.materials.iter().map(|&i| material_ids[i]).collect();
            let list = self.model_materials.entry(start);
            let raw: Vec<u32> = section_materials.iter().map(|id| id.0).collect();
            w.put(list, &raw)?;
            let cpu = match m.mesh.map(|k| &meshes[k]) {
                None => ModelCpu {
                    sections: n,
                    skeleton: m.skeleton,
                    joints: m.joints,
                    ..ModelCpu::default()
                },
                Some(mesh) => {
                    let skinned = mesh.header.attributes & MeshHeader::SKIN != 0;
                    let mut cpu = ModelCpu {
                        sections: n,
                        parts: mesh.gpu.part_count,
                        run_parts: mesh.gpu.run_parts,
                        elements: mesh.gpu.element_count,
                        skeleton: m.skeleton,
                        joints: m.joints,
                        skin: skinned.then(|| SkinShape {
                            vertices: mesh.clusters.iter().map(|c| c.vertex_count).sum(),
                            clusters: mesh.gpu.cluster_count,
                        }),
                        emissive_sections: mesh.gpu.emissive.count + mesh.gpu.casters.count,
                        emissive_stride: mesh.gpu.emissive.count + mesh.gpu.casters.count,
                        casts: mesh.gpu.casters.count > 0,
                        opaque_casts: mesh.opaque_casters,
                        work: mesh.copy_work(&meshes),
                        errors: StepErrors {
                            geometry: mesh.levels.first().map_or(0.0, |l| l.0),
                            motion: mesh.motion_levels.first().copied().unwrap_or(0.0),
                            still: mesh.header.still_arc,
                        },
                        ..ModelCpu::default()
                    };
                    cpu.set_runs(false, false);
                    cpu
                }
            };
            let gpu = ModelGpu {
                mesh: m.mesh.map_or(u32::MAX, |i| mesh_ids[i]),
                section_count: n,
                materials: start,
                bounds_min: m.bounds.min,
                bounds_max: m.bounds.max,
                chain_flags: cpu.run_flags(),
                stand_in: m.stand_in.map_or(NO_MODEL, |i| model_ids[i].0),
                ..bytemuck::Zeroable::zeroed()
            };
            w.put(self.models.entry(id.0), &[gpu])?;
            res.model_gpus.insert(id, gpu);
            res.model_materials.insert(id, section_materials.clone());
            let i = id.0 as usize;
            if w.model_cpu.len() <= i {
                w.model_cpu.resize(i + 1, ModelCpu::default());
            }
            if w.forms.len() <= i {
                w.forms.resize(i + 1, ModelForms::default());
            }
            let mesh_sections = m.mesh.map_or_default(|k| meshes[k].sections as usize);
            let (_, rest) = section_materials.split_at(mesh_sections);
            let cage_sections = m.cage.map_or_default(|k| cages[k].shape.sections as usize);
            let (cage_materials, groom_materials) = rest.split_at(cage_sections);
            w.forms[i] = ModelForms {
                cage: m.cage.map(|k| {
                    let c = &cages[k];
                    ModelCage {
                        cage: c.cage,
                        points: c.points,
                        shape: c.shape,
                        materials: cage_materials.to_vec(),
                    }
                }),
                groom: m.groom.map(|k| ModelGroom {
                    groom: grooms[k].groom.clone(),
                    materials: groom_materials.to_vec(),
                }),
            };
            w.model_cpu[i] = cpu;
            let Some(mesh_index) = m.mesh else {
                continue;
            };
            self.owners.insert(id, (mount, mesh_index as u32));
            let mesh = &meshes[mesh_index];
            let own = (0..n).map(|i| RowRun {
                section: i,
                cooked: mesh.section_flags.get(i as usize).copied().unwrap_or(0),
                attributes: mesh.header.attributes,
            });
            let shown = (mesh.shapes.iter().zip(&mesh.shape_meshes)).flat_map(|(s, &k)| {
                let shape = &meshes[k];
                mesh.shape_sections[s.sections.range()]
                    .iter()
                    .zip(&shape.section_flags)
                    .map(|(&section, &cooked)| RowRun {
                        section,
                        cooked,
                        attributes: shape.header.attributes,
                    })
            });
            self.put_row(id, start, own.chain(shown).collect());
        }
        let mut page_entries = Vec::with_capacity(pages.len());
        let mut i = 0;
        for p in &pages {
            // The slots before the last one taken stay taken.
            while self.pages.get(i).is_some_and(Option::is_some) {
                i += 1;
            }
            if i == self.pages.len() {
                self.pages.push(None);
                self.page_keys.push(None);
                self.page_generations.push(0);
            }
            self.pages[i] = Some(InstancePage {
                info: p.info.clone(),
                records: GpuPtr::NULL,
                windows: vec![0; p.info.header.motion_windows() as usize],
                bytes: p.bytes,
                mount,
            });
            let id = PageId {
                slot: i as u32,
                generation: self.page_generations[i],
            };
            res.pages.insert(p.id, id);
            page_entries.push((id, p));
        }
        let mut by_entry: Vec<_> = page_entries.iter().collect();
        by_entry.sort_unstable_by_key(|(_, p)| p.entry);
        for &(id, p) in by_entry {
            res.sources
                .entry(p.info.header.source)
                .or_default()
                .push(id);
        }
        let units = units(
            &meshes,
            &entries,
            self.accel.clusters.gpu(),
            &res.placed_textures,
            &res.card_set_bytes,
            &page_entries,
        )?;
        for (&(id, _), &unit) in page_entries.iter().zip(&units.page_units) {
            self.page_keys[id.slot as usize] = Some(Key { mount, unit });
        }
        let neural: Vec<(u32, &NeuralLink)> = res
            .placed_textures
            .iter()
            .filter_map(|t| Some((t.slot.index.0, t.neural.as_ref()?)))
            .collect();
        self.streaming
            .register(mount, Arc::clone(source), units, &neural, w)?;
        Ok(())
    }

    /// Counts the section masks a scene's copies have come to name, `added`, and those they no
    /// longer name, `gone`.
    pub(crate) fn count_masks(&mut self, added: &[MaskKey], gone: &[MaskKey]) {
        for &key in added {
            self.masks_changed |= self.copy_masks.hold(key, 1);
        }
        for &key in gone {
            self.masks_changed |= self.copy_masks.leave(key, 1);
        }
    }

    /// Whether [`Self::build_masks`] has work.
    pub(crate) fn masks_due(&self) -> bool {
        let w = &self.mask_work;
        self.masks_stale()
            || self.streaming.has_published()
            || !(w.tables.is_empty() && w.published.is_empty())
    }

    /// Whether the mask tables are to follow the section masks copies name: those have changed,
    /// or what is resident has since the tables last followed them.
    fn masks_stale(&self) -> bool {
        self.masks_changed
            || self.masks_lost
            || (!self.copy_masks.is_empty() && self.masks_epoch != self.rows_epoch)
    }

    /// The section masks each mesh's table is to hold for those copies name, with the mesh's
    /// mount and index, and those each edit's rest cut is to hold, by the edit's model.
    fn wanted_masks(&self) -> (WantedMasks, FxHashMap<ModelId, FxHashSet<u16>>) {
        let mut meshes = WantedMasks::new();
        let mut edits: FxHashMap<ModelId, FxHashSet<u16>> = FxHashMap::default();
        let edit_models: FxHashSet<ModelId> = (self.edits.iter().flatten())
            .filter_map(|e| match e {
                EditEntry::Live(e) => Some(e.model),
                _ => None,
            })
            .collect();
        for (model, mask) in self.copy_masks.keys() {
            // Copies of a model not resident draw nothing; its masks follow once it is.
            let Some(&(mount, mesh)) = self.owners.get(&model) else {
                continue;
            };
            let Ok(r) = self.resident(mount) else {
                continue;
            };
            // An edit's rest cut holds BLAS of its own under each mask, and its elements' shape
            // meshes are its source's.
            let edit = edit_models.contains(&model);
            if edit {
                edits.entry(model).or_default().insert(mask);
            }
            // Its elements' shape meshes trace under the sections of theirs that show hidden ones.
            let shapes = r.shapes[mesh as usize].iter().map(|(k, map)| {
                let hidden = (map.iter().enumerate())
                    .filter(|&(_, &own)| hides(mask, own as usize))
                    .fold(0u16, |m, (s, _)| m | 1 << s);
                (*k, hidden)
            });
            let own = (!edit).then_some((mesh, mask));
            for (mesh, mask) in own.into_iter().chain(shapes) {
                if mask == 0 || r.rt[mesh as usize].cuts.is_empty() {
                    continue;
                }
                let id = r.meshes[mesh as usize];
                let wanted = meshes.entry(id).or_insert((mount, mesh, BTreeSet::new()));
                wanted.2.insert(mask);
            }
        }
        (meshes, edits)
    }

    /// Makes every mesh's section-mask table, and every edit's rest cut and its table, hold the
    /// masks that copies name, when those or what is resident have changed: records on `list`
    /// the BLAS of the masks no frame has built, and the records of the tables. Records too the
    /// BLAS of the finer cuts published since the last call under every mask their meshes' tables
    /// hold. What no copy names any more is freed once the frame, submitted, has completed.
    pub(crate) fn build_masks(
        &mut self,
        device: &Device,
        window: &UploadWindow,
        list: &mut orr_gpu::CommandList<'_>,
        seq: &AtomicU64,
        records: &mut Vec<Record>,
    ) -> Result<()> {
        // What a frame never submitted built, no BLAS holds.
        for (id, mask) in std::mem::take(&mut self.mask_work.built) {
            if let Some(m) = self.masks.get_mut(&id) {
                m.release(
                    |m| m != mask,
                    &mut self.streaming,
                    &mut self.mask_work.retired,
                );
            }
        }
        self.streaming
            .publish(std::mem::take(&mut self.mask_work.published));
        let mut todo: Vec<(u32, u16)> = Vec::new();
        let mut places: Vec<(MountId, u32)> = Vec::new();
        if self.masks_stale() {
            let (wanted, edits) = self.wanted_masks();
            self.follow_edit_masks(device, &edits)?;
            for (&id, m) in &mut self.masks {
                let held = wanted.get(&id).map(|w| &w.2);
                let kept = held.filter(|_| !self.masks_lost);
                let keep = |mask| kept.is_some_and(|h| h.contains(&mask));
                if m.release(keep, &mut self.streaming, &mut self.mask_work.retired) {
                    self.mask_work.tables.insert(id);
                }
            }
            for (&id, (mount, mesh, masks)) in &wanted {
                let built = self.masks.get(&id).map_or_default(|m| &m.built[..]);
                for &mask in masks {
                    if !built.iter().any(|b| b.0 == mask) {
                        todo.push((id, mask));
                        places.push((*mount, *mesh));
                    }
                }
            }
            self.mask_work.epoch = Some(self.rows_epoch);
        }
        let published = self.streaming.take_published();
        let mut jobs: Vec<(&MeshRt, u16)> = Vec::new();
        // Each a finer cut and a mask to build it under.
        let mut finer: Vec<((MountId, u32, usize), u16)> = Vec::new();
        for (&(_, mask), &(mount, mesh)) in todo.iter().zip(&places) {
            jobs.push((&self.resident(mount)?.rt[mesh as usize], mask));
            let cuts = self.streaming.open_cuts(mount, mesh).into_iter();
            finer.extend(cuts.map(|k| ((mount, mesh, k), mask)));
        }
        for &cut in &published {
            let id = self.resident(cut.0)?.meshes[cut.1 as usize];
            let built = self.masks.get(&id).map_or_default(|m| &m.built[..]);
            finer.extend(built.iter().map(|b| (cut, b.0)));
        }
        let built = if jobs.is_empty() {
            Vec::new()
        } else {
            accel::build_masks(device, &self.accel.kernels, window, list, &jobs)?
        };
        drop(jobs);
        self.mask_work.published = published;
        for (((id, mask), (mount, mesh)), blas) in todo.into_iter().zip(places).zip(built) {
            let m = self.masks.entry(id).or_insert_with(|| MeshMasks {
                mount,
                mesh,
                table: MaskTable::default(),
                built: Vec::new(),
            });
            let at = m.built.partition_point(|b| b.0 < mask);
            m.built.insert(at, (mask, blas));
            self.mask_work.built.push((id, mask));
            self.mask_work.tables.insert(id);
        }
        self.write_mask_tables(device, window, seq, records)?;
        let next = |seq: &AtomicU64| seq.fetch_add(1, Ordering::Relaxed);
        let open = |s: &Streaming, (mount, mesh, k): (MountId, u32, usize)| {
            s.open_cut(mount, mesh, k).map(|c| c.clusters.len() as u32)
        };
        let clusters: Vec<u32> = (finer.iter())
            .map(|f| open(&self.streaming, f.0).expect("an open cut"))
            .collect();
        for run in accel::batches(&clusters, accel::BATCH_CLUSTERS as u32) {
            // A batch before this one may have withdrawn the cut.
            let batch: Vec<_> = (finer[run].iter().copied())
                .filter(|f| open(&self.streaming, f.0).is_some())
                .collect();
            match self.build_fine_masks(device, window, list, &batch) {
                Ok(block) => {
                    for ((cut, mask), block) in batch.into_iter().zip(block.iter().cycle()) {
                        self.streaming.hold_mask(cut, mask, block);
                    }
                }
                // Copies trace coarser cuts meanwhile, and ask for these again.
                Err(e) if e.is_out_of_memory() => {
                    self.streaming.out_of_memory(&e);
                    let mut cuts: Vec<_> = batch.into_iter().map(|f| f.0).collect();
                    cuts.sort_unstable();
                    cuts.dedup();
                    for cut in cuts {
                        let (at, empty) = self.streaming.withdraw(cut);
                        let empty = window.put(device, &empty)?;
                        records.push(Record::values(next(seq), at, empty, 1));
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Takes `frame`'s work as submitted.
    pub(crate) fn submitted(&mut self, frame: u64) {
        self.streaming.submitted();
        self.models.submitted();
        self.meshes.submitted();
        self.model_materials.submitted();
        self.elements.submitted();
        self.card_sets.submitted();
        self.mesh_pages.submitted();
        for e in self.edits.iter_mut().flatten() {
            let EditEntry::Live(e) = e else { continue };
            e.stale = std::mem::take(&mut e.moved);
            if let Some(rebuild) = e.rebuilt.take() {
                e.clas.built |= rebuild;
                for m in &mut e.clas.rest.masks {
                    m.built = true;
                }
            }
        }
        let work = std::mem::take(&mut self.mask_work);
        self.retired_masks.push((frame, work.retired));
        self.masks.retain(|_, m| !m.built.is_empty());
        if let Some(epoch) = work.epoch {
            self.masks_changed = false;
            self.masks_lost = false;
            self.masks_epoch = epoch;
        }
    }

    /// Has the next frame build the section masks and edits again, after one that did not run
    /// whole.
    pub(crate) fn remake(&mut self) {
        self.masks_lost = !self.masks.is_empty();
        for e in self.edits.iter_mut().flatten() {
            if let EditEntry::Live(e) = e
                && e.clas.built
            {
                e.without_motion |= !e.dirty;
                e.dirty = true;
            }
        }
    }

    /// Records the mask tables no submitted frame has written since they changed, as the built
    /// masks stand.
    fn write_mask_tables(
        &mut self,
        device: &Device,
        window: &UploadWindow,
        seq: &AtomicU64,
        records: &mut Vec<Record>,
    ) -> Result<()> {
        let work = &mut self.mask_work;
        for &id in &work.tables {
            let mesh = self.meshes.gpu().offset(u64::from(id)).address().0;
            let (table, entries) = match self.masks.get_mut(&id) {
                Some(m) => {
                    let entry = |(mask, blas): &(u16, MaskBlas)| MaskGpu {
                        mask: u32::from(*mask),
                        _pad: 0,
                        blas: blas.table.gpu(),
                    };
                    (&mut m.table, m.built.iter().map(entry).collect())
                }
                None => {
                    let edit = (self.edits.iter_mut().flatten()).find_map(|e| match e {
                        EditEntry::Live(e) if e.mesh == id => Some(e),
                        _ => None,
                    });
                    let e = edit.expect("a mesh with masks");
                    let entries = e.clas.rest.mask_table();
                    (&mut e.masks, entries)
                }
            };
            let left = table.write(device, window, seq, records, mesh, &entries)?;
            work.retired._tables.extend(left);
        }
        Ok(())
    }

    /// Makes each live edit's rest cut hold the section masks `wanted` names for its model, those
    /// it adds built with its next rebuild.
    fn follow_edit_masks(
        &mut self,
        device: &Device,
        wanted: &FxHashMap<ModelId, FxHashSet<u16>>,
    ) -> Result<()> {
        for e in self.edits.iter_mut().flatten() {
            let EditEntry::Live(e) = e else { continue };
            let want = wanted.get(&e.model);
            let gone = e
                .clas
                .rest
                .release(|m| want.is_some_and(|w| w.contains(&m)));
            if !gone.is_empty() {
                self.mask_work.tables.insert(e.mesh);
            }
            self.mask_work.retired._rests.extend(gone);
            for &mask in want.into_iter().flatten() {
                if !e.clas.rest.holds(mask) {
                    e.clas.rest.add_masked(device, mask)?;
                    self.mask_work.tables.insert(e.mesh);
                }
            }
        }
        Ok(())
    }

    /// Records on `list` the BLAS of each finer cut of `finer` under its mask, which its mesh's
    /// table holds. Returns the block they are in.
    fn build_fine_masks(
        &self,
        device: &Device,
        window: &UploadWindow,
        list: &mut orr_gpu::CommandList<'_>,
        finer: &[((MountId, u32, usize), u16)],
    ) -> Result<Option<Arc<Allocation<u8>>>> {
        let mut masks = Vec::with_capacity(finer.len());
        for &((mount, mesh, k), mask) in finer {
            let r = self.resident(mount)?;
            let built = &self.masks[&r.meshes[mesh as usize]].built;
            let blas = &built.iter().find(|b| b.0 == mask).expect("a built mask").1;
            let cuts = r.rt[mesh as usize].cuts.len();
            let cut = self.streaming.open_cut(mount, mesh, k);
            masks.push(accel::FineMask {
                cut: cut.expect("an open cut"),
                mask,
                slots: [k, cuts + k].map(|s| blas.table.gpu().offset(s as u64)),
            });
        }
        accel::build_fine_masks(device, &self.accel.kernels, window, list, &masks)
    }

    /// Frees every mount at once; the device is idle.
    pub(crate) fn clear(&mut self, materials: &MaterialTable) {
        for e in std::mem::take(&mut self.entries).into_iter().flatten() {
            if let Entry::Ready(r) = e {
                self.release(*r, materials);
            }
        }
        for (_, r) in std::mem::take(&mut self.retired) {
            self.release(r, materials);
        }
        self.mask_work = MaskWork::default();
        self.retired_masks.clear();
        self.edits.clear();
        self.retired_edits.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn fetch_at(range: Range<u64>, staged: u64) -> Fetch {
        Fetch {
            range,
            staged,
            metal_io: None,
            place: Box::new(|_, _| Ok(())),
        }
    }

    /// Small blobs that touch share reads of bounded length, and entries of the same content read
    /// it once, however long it is.
    #[test]
    fn reads_are_shared_by_neighbors_and_by_entries_of_the_same_content() {
        let reads = |blobs: &[(Range<u64>, u64)]| -> Vec<(Range<u64>, usize)> {
            let fetches = blobs.iter().map(|(r, staged)| fetch_at(r.clone(), *staged));
            let reads = shared_reads(fetches.collect()).into_iter();
            reads.map(|(r, shared)| (r, shared.len())).collect()
        };
        let small: Vec<_> = (0..40).map(|i| (i * 50_000..(i + 1) * 50_000, 0)).collect();
        let shared = reads(&small);
        assert_eq!(shared.len(), 2, "{shared:?}");
        assert!(shared.iter().all(|(r, _)| r.end - r.start <= MIB));
        assert_eq!(shared.iter().map(|(_, n)| n).sum::<usize>(), 40);

        let big = (8 * MIB)..(12 * MIB);
        assert_eq!(
            reads(&[(big.clone(), 0), (big.clone(), 0), (16 * MIB..17 * MIB, 0)]),
            [(big.clone(), 2), (16 * MIB..17 * MIB, 1)]
        );
        assert_eq!(reads(&[(big.clone(), 1), (big, 1)]).len(), 2);
    }

    /// A blob joins a read that is on its way, and the piece it took in once it ended.
    #[test]
    fn a_read_yet_to_end_takes_the_blobs_it_holds() {
        let mut reads = Reads::default();
        reads.joined.insert((0, MIB), Vec::new());
        reads.joined.insert((2 * MIB, 3 * MIB), Vec::new());
        assert!(reads.joined(&(MIB..MIB + 1)).is_none());
        let inside = 2 * MIB + 10..2 * MIB + 20;
        let joined = reads.joined(&inside).expect("a read that holds it");
        joined.push(fetch_at(inside.clone(), 0));

        let piece = Arc::new(Piece {
            at: 2 * MIB,
            bytes: AlignedBuf::new(0),
            _room: None,
        });
        assert_eq!(reads.ended(&(2 * MIB..3 * MIB), &piece).len(), 1);
        assert!(reads.joined(&inside).is_none());
        assert!(Arc::ptr_eq(&reads.pieces[0].upgrade().unwrap(), &piece));
    }
}
