//! `Scenes`, the frame and its fixed order.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use orr_color::Primaries;
use orr_gpu::{
    AddressMode, Allocation, ClearColor, ClearTarget, CommandList, ComputePipeline,
    DEFAULT_ENVIRONMENT, DEFAULT_MEDIUM, Device, DispatchArgs, Filter, GpuAddress, GpuPtr, Hazards,
    HitTable, KernelSet, LatencyMarker, LowLatency, MemoryKind, MeshPipeline, PassResult,
    QueueKind, RayPipeline, SamplerDesc, SamplerIndex, ShaderModule, SpecData, Stages,
    StorageImageIndex, TextureIndex, TimelinePoint,
};
use orr_math::{DVec3, IVec3, Quat, Vec3};
use orr_pack::AssetId;
use orr_pack::clip::Clip;
use orr_pack::groom::GroomSection;
use orr_pack::skeleton::SkeletonInfo;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::accel::{AccelKernels, AccelLimits, AccelShared};
use crate::arena::{ArenaReport, ArenaRequest, ViewArena, ViewStep};
use crate::awake::most_room;
use crate::clusters::ClusterTable;
use crate::decals::{self, build_bins};
use crate::detail::{Detail, Sample};
use crate::domes::{Dome, dome_gpu};
use crate::drawn::OpaqueHook;
use crate::features::SceneFeatures;
use crate::groom::{self, GroomKernels};
use crate::hits::HitGroups;
use crate::lights::LightTables;
use crate::loading::{self, Loading, Msg, Urgency, failure};
use crate::material::{MaterialId, MaterialTable, MaterialWriter};
use crate::medium_proxy::{ProxyBlas, VolumeRef};
use crate::memory::{PreprocessArenas, SceneMemory, UploadWindow};
use crate::mount::{
    Apply, ClipRef, InstancePage, LoadState, MountId, MountTask, Mounts, PackSource, PageId,
    SkeletonRef,
};
use crate::neural::{NeuralTextures, Precision};
use crate::order::SortKernels;
use crate::pipelines::{MeshPipelineId, MeshStages, PipelineId, Pipelines, ReloadReport};
use crate::producer::{
    self, Job, ModelForms, Producer, ProducerId, ProducerKernels, ProducerStats, ProducerUpdate,
    Readback,
};
use crate::producer_blocks::ClusterBlocks;
use crate::ptlas::{FrameInputs, PtlasPipelines, RtStats};
use crate::raster::{
    self, ListSizes, RasterPipelines, TargetSizes, ViewLists, ViewTargets, asks_for_turns,
    dispatch_grid, thread_grid,
};
#[cfg(feature = "hot-reload")]
use crate::reload::Reloader;
use crate::residency::{HOLD_FRAMES, RequestSource, ResidencyStats, response_period};
use crate::scene::{
    Expected, GroupWriter, InitialPlacements, ModelCpu, ModelId, Scene, SceneCpu, SceneDesc,
    SceneId, SceneWriter, Tables, page_records,
};
use crate::shaders::groom_strands::GroomRoot;
use crate::shaders::tables::{CHAIN_PIXELS, CHAIN_POSED, SLOT_BLOCK};
use crate::shaders::transparency::CompositeRoot;
use crate::shaders::{
    animation, emissive, group_shift, instance_page, page_motion, world as world_kernel,
};
use crate::skin::{SkinFrame, SkinKernels, SkinStats};
use crate::splats::SplatField;
use crate::stream::pool_block;
use crate::table::Landing;
use crate::tessellate::{self, Patterns, TessKernels, TessellationStats};
use crate::time::FrameTime;
use crate::transparency::TransparencyPass;
use crate::traverse::{CutInputs, CutPipelines, CutSizes, CutStats, Cuts, PageFeedback};
use crate::upload::{Record, scatter};
use crate::view::{
    EXPOSURE_SLOTS, RasterView, ViewDesc, ViewHistory, ViewHistoryId, view_constants,
};
use crate::work::{DetailTarget, Floors};
use crate::world::{WorldPos, needs_rebase, origin_for};
use orr_pack::AffineRows;
mod probe;

use crate::shaders::types::FocusGpu;
use crate::shaders::wind::WindRoot;
use crate::wind::{Ranges, Swaying, Wake};
use crate::{
    BlobId, BlobTarget, ClusterWork, DomeGpu, EditDesc, EditId, EditRef, Error, ExposureState,
    ProducerBatch, Result, SceneRoot, SeenView, TextureStreamEntry,
};

/// How long `d` may complete nothing before what it runs counts as stuck.
pub(crate) fn patience(d: &Device) -> Duration {
    d.caps().patience()
}

/// The size of a pool: bytes, or a share of the device-local heap its memory is on, which
/// [`Scenes::new`] resolves once from the heap's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolSize {
    /// Bytes.
    Bytes(u64),
    /// Percent of the heap.
    HeapPercent(u32),
}

impl PoolSize {
    /// Its bytes on a heap of `heap` bytes.
    pub fn bytes(self, heap: u64) -> u64 {
        match self {
            Self::Bytes(b) => b,
            Self::HeapPercent(p) => (u128::from(heap) * u128::from(p) / 100) as u64,
        }
    }
}

/// The bytes of the pools [`PoolSize`] gives, on the device.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PoolBytes {
    pub(crate) mesh: u64,
    pub(crate) textures: u64,
}

impl PoolBytes {
    fn new(device: &Device, b: &Budgets) -> Self {
        let heap = device.memory_report().heap_of(MemoryKind::DeviceLocal).size;
        Self {
            mesh: b.mesh_page_pool.bytes(heap),
            textures: b.texture_pool.bytes(heap),
        }
    }
}

/// Pool sizes and per-frame limits.
///
/// The per-frame work lists have no size here. A view's visible clusters, a scene's traversal
/// queues, the raster candidate cut it holds while views draw it in place of tracing their camera
/// rays, the tables of the ray-tracing cuts it builds and the records of texture feedback each
/// hold what the content can ask of them in a frame: the hierarchy nodes, cluster groups and
/// clusters of the scene's copies, the clusters its producers emit, the feedback cells of the
/// streamed textures. A scene that asks less than
/// its views are estimated to drops nothing from its first frame. Past the estimate a list
/// holds it at least, grows a few frames after a frame wanted more than it holds, and gives
/// back what it grew by after a long run of frames that want far less. The estimate takes a
/// cluster to cover the square of the error it is drawn at,
/// [`RendererDesc::raster_error_pixels`] on a side: a view's visible clusters over the pixels
/// of its render extent, `VISIBLE_DRAWN_MAX` at most, the clusters a visibility buffer word can name; a
/// scene's traversal over the pixels of the spheres of directions around its foci, each at its
/// own detail, since it chooses geometry whatever the views face, beside the roots
/// and the one candidate item every copy asks however coarse it draws; texture feedback a
/// raise for each pixel that reported in the frame before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Budgets {
    /// Bytes per upload block; a window that outgrows its blocks takes another.
    pub upload_block: u64,
    /// Mesh pages, hierarchy pages and finer cached cuts a scene's traversal asks the loading
    /// side for in a frame, at most: those of the largest projected errors. The others wait
    /// for a later frame.
    pub traversal_requests: u32,
    /// Render pixels, at the scene's detail and an error of one pixel, to each CLAS the
    /// tables of a scene's built ray-tracing cuts hold room for before the frames have told
    /// what they want, over the spheres of directions around its foci; a scene whose copies
    /// can gather fewer holds those. The BLAS they hold room for are the copies that tile
    /// those spheres at [`RendererDesc::rt_merge_pixels`], under which a copy gathers no cut.
    /// Above 0.
    ///
    /// The gathered cuts hold far fewer clusters than the raster's candidates, by a factor
    /// the scene sets and nothing the renderer holds gives: only copies near a focus gather,
    /// and copies with equal cuts share one. A CLAS and the BLAS over it take many times the
    /// device memory of a candidate, so the tables do not start at the raster's estimate of a
    /// cluster to the error's square either. This value stands in for that factor. Lower it
    /// where a scene's first frames or a camera cut leave copies tracing cached cuts
    /// ([`CutStats::rt_fallback`]) for want of CLAS ([`CutStats::rt_wanted_clas`] over
    /// [`rt_clas_capacity`](CutStats::rt_clas_capacity)).
    ///
    /// While a frame wants more than the tables hold, its cuts build nearest a focus first,
    /// up to the first whose CLAS or BLAS find no room left: the copies of that cut and of the
    /// cuts after it trace cached cuts. A copy is as far as its model's bounds, so every copy
    /// whose bounds hold a focus is at distance 0; cuts equally far go in the order of their
    /// first copies' instance slots. The same copies build every frame of a still view.
    pub rt_cut_pixels: f32,
    /// Device memory a scene's tables of built ray-tracing cuts and their BLAS arenas grow
    /// to at most, past what the content or [`rt_cut_pixels`](Budgets::rt_cut_pixels) gives them,
    /// which they take whatever it is. Past it the gathered cuts coarsen evenly until their CLAS
    /// fit ([`DetailStats::rt_scale`]), and builds past what fits leave the farthest copies their
    /// cached cuts.
    pub rt_cut_memory: PoolSize,
    /// Triangles of edited clusters whose CLAS rebuild in one frame, at most; a first edit
    /// past it still rebuilds alone.
    pub edit_triangles: u32,
    /// Triangles one CLAS build on the loading queue takes, at most. On 621.01 an implicit
    /// build of about 413k triangles in 3,875 clusters of up to 256 vertices faults the
    /// device while 270k builds, so the default stays under that.
    pub stream_clas_triangles: u32,
    /// Micromaps one loading-queue submit builds, at most.
    pub micromap_pages: u32,
    /// Per-frame PTLAS work beyond mandatory work, in rebuilt instances: the full instance
    /// count of every partition a change may write to plus one per update. What it bounds is
    /// copies crossing their `rt_range`, movers that come to rest, and changes of the cuts copies
    /// trace. Copies are always traced from the frame that places or moves them.
    pub ptlas_rebuilt: u32,
    /// Resident mesh pages, the CLAS and micromaps streamed pages build, which count at an
    /// estimate from their triangles until a page's first load has built them, and resident
    /// hierarchy pages, which a streamed page's groups need beside it. The CLAS pool's address
    /// range is as large, up to the 512 GiB its 32-bit unit indices name, and bound in pages
    /// as they need. The resident cluster table names an id for each 156-byte cluster record
    /// the pool can hold, 24 B each, bound as ids are taken. While the frames want more than
    /// the pool's budget holds, the error thresholds geometry is chosen by coarsen evenly until
    /// they want what it holds ([`DetailStats`]).
    pub mesh_page_pool: PoolSize,
    /// Resident textures: whole textures, streamed textures' mip tails and tiles.
    pub texture_pool: PoolSize,
    /// Bytes of resident instance pages.
    pub instance_page_pool: u64,
    /// Bytes of requested blobs loading or landed and not released.
    pub user_blob_pool: u64,
    /// Bytes loading at once: of streamed units and requested blobs from the step that starts
    /// their reads to the one their GPU work lands in, which hold staging and read buffers that
    /// long, and mounts' reads: their stored bytes, and the decoded bytes of those that stage
    /// writes, from the read's start until it is placed, then the bytes it staged until their
    /// copies complete. Loads start while fewer are in flight, so the last one started may
    /// pass it. Each [`RequestSource`], the requested blobs and the mounts share it equally
    /// while they all have loads waiting; a share one leaves unused goes to the others. A mount
    /// larger than it loads in pieces. Twice this sizes the arena archive reads and streamed
    /// units' staging take, which the system's ring registers and, where the device imports
    /// host memory, the GPU reads in place: room for the limit's worth of streamed units'
    /// staging and as much again of the stored bytes archive reads take. Reads and staging that
    /// find no room take memory of their own. Loads the GPU decompresses also take device-local
    /// scratch of up to twice their bytes until they land. Above 0.
    pub in_flight_bytes: u64,
    /// Bytes per block of the streamed pools and the resident cluster table, each block device
    /// memory of its own that goes back to the system once eviction empties it. Where the pools
    /// and the table at their full budgets would take more than a quarter of the device's
    /// `Limits::max_memory_allocations` in blocks this large, they take blocks of the next
    /// power of two that keeps them within it.
    pub stream_block: u64,
}

impl Default for Budgets {
    fn default() -> Self {
        Self {
            upload_block: 16 << 20,
            traversal_requests: 4096,
            rt_cut_pixels: 32.0,
            rt_cut_memory: PoolSize::HeapPercent(10),
            edit_triangles: 1 << 18,
            stream_clas_triangles: 1 << 18,
            micromap_pages: 64,
            ptlas_rebuilt: 250_000,
            mesh_page_pool: PoolSize::HeapPercent(40),
            texture_pool: PoolSize::HeapPercent(30),
            instance_page_pool: 256 << 20,
            user_blob_pool: 256 << 20,
            in_flight_bytes: 256 << 20,
            stream_block: 16 << 20,
        }
    }
}

/// Farther models a representation chain holds: the length of `ModelGpu::chain`.
pub(crate) const MAX_CHAIN: usize = 3;

/// How a chain switches, as `ModelGpu` holds it.
#[derive(Clone, Copy, Debug)]
struct ChainSwitch {
    /// `ModelGpu::chain_flags`.
    flags: u32,
    /// `ModelGpu::still_distance`.
    still: f32,
    /// `ModelGpu::motion_pixels`.
    motion_pixels: f32,
}

impl ChainSwitch {
    /// By distance from the focus.
    const DISTANCE: Self = Self {
        flags: 0,
        still: 0.0,
        motion_pixels: 0.0,
    };
}

/// The budgets a pixel chain ([`Scenes::set_pixel_chain`]) switches by, in pixels at the
/// focus's resolution and field of view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelSwitch {
    /// Geometric error a step may show.
    pub geometry: f32,
    /// Swing a step's merged joints may lose, and copies standing still.
    pub motion: f32,
    /// Steps with the model's parts take the copy's pose.
    pub posed: bool,
}

impl Default for PixelSwitch {
    fn default() -> Self {
        Self {
            geometry: 1.0,
            motion: 4.5,
            posed: true,
        }
    }
}

/// How [`Scenes::new`] sets up the renderer: budgets, frames in flight, the kernels it links and
/// the detail geometry is chosen at.
#[derive(Clone, Copy, Debug)]
pub struct RendererDesc {
    /// The streamed pools' and tables' budgets.
    pub budgets: Budgets,
    /// Frames the CPU records ahead of the GPU.
    pub frames_in_flight: u32,
    /// Consumer-linked kernels.
    pub kernels: &'static KernelSet,
    /// The first view history looks in the driver's cache, or Metal's pipeline store, for the
    /// lighting kernels that every view runs, on the calling thread, so a warm start waits only
    /// for the path pipelines its first view asks for, which come from there as jobs. Off, the
    /// calling thread never touches the driver for them: they always start as jobs too.
    pub try_cached_paths: bool,
    /// World cells are $2^{\mathit{cell\_log2}}\,\mathrm{m}$ on a side. A pack whose instance pages
    /// have cells of another size fails to mount ([`Error::CellSize`]).
    pub cell_log2: u32,
    /// Archive reads are positioned reads on workers even where the system's completion
    /// ring (IoRing, io_uring) is available.
    pub positioned_reads: bool,
    /// Raster LOD: the largest cluster error drawn, in render pixels at each focus, times
    /// [`DetailStats::visible_scale`].
    pub raster_error_pixels: f32,
    /// Ray-tracing LOD: the largest cluster error traced, in render pixels at each focus,
    /// times [`DetailStats::visible_scale`] and, in a gathered cut, its scene's
    /// [`DetailStats::rt_scale`].
    pub rt_error_pixels: f32,
    /// Where no view saw a group's bounds in its last render of the scene (outside its
    /// frustum or behind the depth it drew), raster and ray tracing take this many times
    /// their thresholds, times [`DetailStats::hidden_scale`]; so do the ray-tracing thresholds
    /// of copies no view drew last frame. A skinned copy has one cut for both, which takes this
    /// scale where no view saw the copy. At least 1.
    pub culled_error_scale: f32,
    /// How far the mesh page pool's detail scale ([`DetailStats::memory_scale`]) coarsens
    /// hidden geometry before visible geometry: hidden thresholds take up to this much of it
    /// ([`DetailStats::hidden_scale`]), visible ones the rest. At least 1; 1 coarsens both
    /// alike.
    pub hidden_detail_lead: f32,
    /// Copies whose bounding sphere projects to a radius under this many render pixels at the
    /// focus trace their model's merged cut: the finest cached cut any of them needs. 0 turns
    /// merging off.
    pub rt_merge_pixels: f32,
    /// Share the finest resident DAG cut when it replaces multiple uncached
    /// static builds with no more clusters. Each copy still requests pages at
    /// its own screen error. Ray tracing may see more detail than rasterization.
    pub rt_merge_resident: bool,
    /// Clusters whose screen rect's longer side is at most this many render pixels raster
    /// in compute, unless they cross the near plane; others take the mesh-shader path. 0
    /// turns the software raster off; values above 128 act as 128.
    pub software_raster_pixels: f32,
    /// A view's transient targets whose spans in the frame order do not overlap share
    /// memory ([`ViewArena`]), as do the records of its lighting passes.
    pub alias_view_targets: bool,
    /// The material resolve runs its surface bins as one device-generated command that
    /// skips empty bins, on devices with `Caps::generated_commands`; off, or without them,
    /// it records one indirect dispatch per bin.
    pub generated_resolve: bool,
    /// Tessellation: the longest generated edge, in render pixels at each focus.
    pub dice_pixels: f32,
    /// Whether textures that a pack's neural texture sets stand in for decode from the sets.
    pub neural_textures: NeuralTextures,
}

impl Default for RendererDesc {
    fn default() -> Self {
        Self {
            budgets: Budgets::default(),
            frames_in_flight: 2,
            kernels: &KernelSet::NONE,
            try_cached_paths: true,
            cell_log2: 8,
            positioned_reads: false,
            raster_error_pixels: 1.0,
            rt_error_pixels: 1.0,
            culled_error_scale: 2.0,
            hidden_detail_lead: 4.0,
            rt_merge_pixels: 32.0,
            rt_merge_resident: false,
            software_raster_pixels: 32.0,
            alias_view_targets: true,
            generated_resolve: true,
            dice_pixels: 2.0,
            neural_textures: NeuralTextures::Fastest,
        }
    }
}

/// What one frame renders.
#[derive(Clone, Copy)]
pub struct FrameDesc<'a> {
    /// The frame's time on the consumer's clock.
    pub time: FrameTime,
    /// Scenes updated this frame, in order. Others keep their tables and record nothing.
    pub scenes: &'a [SceneId],
    /// The display's Reflex handle while its low latency is on:
    /// [`begin_frame`](Scenes::begin_frame) sleeps on it and the frame sets its markers under
    /// [`Frame::id`].
    pub low_latency: Option<&'a LowLatency>,
}

/// The latency markers a consumer sets, on the render thread during the write phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsumerMarker {
    /// The simulation of the frame starts.
    SimulationStart,
    /// The simulation of the frame ends.
    SimulationEnd,
    /// The frame's input is sampled.
    InputSample,
}

/// Figures of the last frame whose GPU work has completed.
#[derive(Clone, Debug, Default)]
pub struct FrameStats {
    /// The frame these figures describe; 0 before any has completed.
    pub frame: u64,
    /// GPU passes of the frame's submits in order, consumer passes included; exactly timed in
    /// a frame begun with [`Scenes::set_exact_timing`] on.
    pub gpu: Vec<PassResult>,
    /// Render-thread time per step: `wait` (for the oldest frame in flight, the low latency sleep
    /// and the display), the rest of [`begin_frame`](Scenes::begin_frame), `write` (the consumer's
    /// write phase), [`update_scenes`](Frame::update_scenes), [`raster_view`](Frame::raster_view),
    /// [`end`](Frame::end).
    pub cpu: Vec<(&'static str, Duration)>,
    /// Upload-window bytes the frame used.
    pub upload_bytes: u64,
    /// Most upload-window bytes any frame has used.
    pub upload_high_water: u64,
    /// Records the scatter applied.
    pub scatter_records: u32,
    /// Words written by the scatter.
    pub scatter_words: u64,
    /// Scatter dispatches recorded.
    pub scatter_dispatches: u32,
    /// Scenes the frame listed.
    pub scenes_updated: u32,
    /// PTLAS work of the frame's scenes.
    pub rt: RtStats,
    /// Producer entries of the frame's scenes: emitted against capacity, drops, builds.
    pub producers: ProducerStats,
    /// The DAG traversals of the frame's scenes.
    pub cuts: CutStats,
    /// The skinning of the frame's scenes.
    pub skin: SkinStats,
    /// The tessellated producer entries of the frame's scenes.
    pub tessellation: TessellationStats,
    /// The detail the frame ran at.
    pub detail: DetailStats,
}

impl FrameStats {
    /// Render-thread time the frame's steps worked, without what it waited.
    pub fn cpu_work(&self) -> Duration {
        let work = self.cpu.iter().filter(|(step, _)| *step != "wait");
        work.map(|(_, d)| *d).sum()
    }
}

/// The detail a frame ran at: the scales of the error thresholds geometry is chosen by
/// ([`RendererDesc::raster_error_pixels`], [`RendererDesc::rt_error_pixels`]) that keep what
/// the frames want within the mesh page pool and the gathers' capacity.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DetailStats {
    /// The scale of both thresholds, from the mesh page pool's demand; 1 at the configured
    /// detail. It is [`Self::visible_scale`] times [`Self::hidden_scale`].
    pub memory_scale: f32,
    /// The part of [`Self::memory_scale`] every threshold takes, over visible geometry too.
    pub visible_scale: f32,
    /// The part of `memory_scale` only the thresholds of hidden geometry take: up to
    /// [`RendererDesc::hidden_detail_lead`].
    pub hidden_scale: f32,
    /// The largest further scale of the ray-tracing threshold of gathered cuts in its scenes,
    /// from the CLAS they wanted against what their tables hold once those can grow no
    /// further ([`Budgets::rt_cut_memory`]).
    pub rt_scale: f32,
    /// What the mesh page pool was asked for at the frame's detail: its pinned and locked
    /// pages, and those the frame read or requested with what they depend on, whether or not the
    /// budget took them. 0 when the frame updated no scene.
    pub mesh_demand: u64,
    /// The mesh page pool's budget when [`Self::mesh_demand`] was taken.
    pub mesh_budget: u64,
    /// The bytes beside `mesh_demand` of the resident pages that ray-tracing cuts, built or
    /// building, lock and the frame did not read, with what they depend on: they stay while
    /// copies trace the cuts, and leave the pool with the cuts.
    pub mesh_held: u64,
    /// The bytes of `mesh_demand` no detail sheds (pinned and locked pages and what they
    /// depend on) past [`Self::mesh_budget`]. While it is above 0 the scales rise only until the
    /// frames want nothing else, and the pool stays over its budget by this much.
    pub mesh_shortfall: u64,
}

/// A point a scene chooses geometry for, and the detail of the view there
/// ([`Frame::add_focus`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FocusPoint {
    /// In world space.
    pub position: DVec3,
    /// Render pixels per radian ([`crate::Projection::pixels_per_radian`]), above 0.
    pub pixels_per_radian: f32,
    /// Pixels per radian foliage pixel chains measure copies by
    /// ([`crate::Projection::foliage_pixels_per_radian`]), above 0.
    pub foliage_pixels_per_radian: f32,
}

impl FocusPoint {
    /// A focus at `position` whose foliage measures by its pixels per radian too.
    pub fn new(position: DVec3, pixels_per_radian: f32) -> Self {
        Self {
            position,
            pixels_per_radian,
            foliage_pixels_per_radian: pixels_per_radian,
        }
    }

    /// The focus of a view at `position` through `projection`, `height` render pixels high.
    pub fn view(position: DVec3, projection: crate::Projection, height: u32) -> Self {
        Self {
            position,
            pixels_per_radian: projection.pixels_per_radian(height),
            foliage_pixels_per_radian: projection.foliage_pixels_per_radian(height),
        }
    }
}

/// Where a focus added to a scene goes in the next update's set: a view's before the others,
/// and of each those added before that update before those added after the last.
pub(crate) fn focus_rank(view: bool, after_update: bool) -> u8 {
    u8::from(!view) * 2 + u8::from(after_update)
}

/// The focus set of the update of frame `frame` from `pending`: the foci that frame added
/// before it and the last frame after its own, older ones left out, in rank order. One focus
/// per position, at the most pixels per radian asked there, where its first stands: one at
/// less adds nothing to what the set chooses.
fn focus_set(pending: &[(u8, u64, FocusPoint)], clock: u64) -> Vec<FocusPoint> {
    let mut pending: Vec<_> = (pending.iter())
        .filter(|&&(_, added, _)| added + 1 >= clock)
        .collect();
    pending.sort_by_key(|&&(rank, ..)| rank);
    let mut foci: Vec<FocusPoint> = Vec::new();
    for &(.., f) in pending {
        match foci.iter_mut().find(|g| g.position == f.position) {
            Some(g) => {
                g.pixels_per_radian = g.pixels_per_radian.max(f.pixels_per_radian);
                g.foliage_pixels_per_radian =
                    g.foliage_pixels_per_radian.max(f.foliage_pixels_per_radian);
            }
            None => foci.push(f),
        }
    }
    foci
}

/// `foci` as kernels read them, with `largest` their largest pixels per radian, relative to a
/// render origin at `origin_cell`.
fn focus_gpu(
    foci: &[FocusPoint],
    largest: f32,
    origin_cell: IVec3,
    cell_log2: u32,
) -> Vec<FocusGpu> {
    foci.iter()
        .map(|f| {
            let w = WorldPos::new(f.position, cell_log2);
            let render = crate::world::render_position(f.position, origin_cell, cell_log2);
            FocusGpu {
                cell: w
                    .cell
                    .extend(f.foliage_pixels_per_radian.to_bits() as i32)
                    .to_array(),
                offset: w.offset.extend(f.pixels_per_radian).to_array(),
                render: render.extend(largest / f.pixels_per_radian).to_array(),
            }
        })
        .collect()
}

/// Scene compute: a listed scene's turn in [`update_scenes`](Frame::update_scenes), after its
/// uploads have landed and before its acceleration structures are built, so a kernel here cannot
/// trace the scene.
pub struct SceneCompute<'a, 'q> {
    /// The frame's list, at the scene compute point.
    pub cmd: &'a mut CommandList<'q>,
    /// The scene.
    pub scene: SceneId,
    /// The scene's root, as of this frame.
    pub root: GpuPtr<SceneRoot>,
    /// The scene's producer batches, by producer entry ([`Self::producer_entry`]).
    pub batches: GpuPtr<ProducerBatch>,
    /// The frame's time.
    pub time: FrameTime,
    /// The focus set this update chooses geometry for, the render origin's anchor first.
    pub foci: &'a [FocusPoint],
    /// What [`root`](SceneCompute::root) says the scene's light tables hold.
    pub light_tables: LightTables,
    /// What the scene may hold this frame.
    pub features: SceneFeatures,
    /// Each view's last render of the scene, and their count.
    views: (GpuPtr<SeenView>, u32),
    device: &'a Device,
    window: &'a UploadWindow,
    pipelines: &'a Pipelines,
    entries: &'a Scene,
}

impl<'a> SceneCompute<'a, '_> {
    /// The entry of the scene's producer table that producer `id` holds while it is set, as
    /// [`SceneWriter::producer_entry`] gives it.
    pub fn producer_entry(&self, id: ProducerId) -> Option<u32> {
        self.entries.producer_entry(id)
    }

    /// The current pipeline of `id`.
    pub fn pipeline(&self, id: PipelineId) -> &'a ComputePipeline {
        self.pipelines.get(id)
    }

    /// `value` in this frame's upload window, 16-byte aligned; the GPU can read it until
    /// the frame completes.
    pub fn put<T: bytemuck::Pod>(&self, value: &T) -> Result<GpuPtr<T>> {
        self.window.put(self.device, value)
    }

    /// `values` in this frame's upload window, one after another from a 16-byte aligned
    /// first; the GPU can read them until the frame completes.
    pub fn put_slice<T: bytemuck::Pod>(&self, values: &[T]) -> Result<GpuPtr<T>> {
        self.window.put_slice(self.device, values)
    }

    /// `root` in this frame's upload window at an address a dispatch can take as its root.
    pub fn put_root<T: bytemuck::Pod>(&self, root: &T) -> Result<GpuPtr<T>> {
        self.window.put_root(self.device, root)
    }

    /// Records orr's wind writer for `copies`: it writes the pose of every part of each copy whose
    /// model's joints sway ([`orr_pack::mesh::MeshHeader::joints`]) and which the scene may pose
    /// this frame. Each joint leans downwind and sways in a wave of its own, by the scene's wind
    /// ([`SceneWriter::set_wind`]) at the copy, a new one of which trees take up over a second or
    /// two; a copy takes the part level of its model at its
    /// distance, in finer ones where its joints turn past the angles the cook bounded them by,
    /// blending toward the next level, the next chain step's first, or rest where it stops swaying.
    /// `wake`, a body brushing through the copies, pushes the joints it meets aside. Copies of
    /// other models are left alone.
    ///
    /// One call for all of a scene's copies is one pass over the GPU; each further call has the GPU
    /// wait between them.
    pub fn sway(&mut self, copies: &[Swaying], wake: Option<&Wake>) -> Result<()> {
        let listed = Ranges::of(copies);
        let (Some(&slots), Some(&groups)) = (listed.slots_end.last(), listed.groups_end.last())
        else {
            return Ok(());
        };
        let origin = self.foci.first().map_or(DVec3::ZERO, |f| f.position);
        let wake = match wake.and_then(|w| w.gpu(origin)) {
            Some(w) => self.put(&w)?,
            None => GpuPtr::NULL,
        };
        let (views, view_count) = self.views;
        let air = self.entries.cpu.lock().unwrap().air;
        let root = self.put_root(&WindRoot {
            scene: self.root,
            air: self.put(&air.about(origin))?,
            views,
            wake,
            ranges: self.put_slice(&listed.ranges)?,
            slots_end: self.put_slice(&listed.slots_end)?,
            groups_end: self.put_slice(&listed.groups_end)?,
            range_count: listed.ranges.len() as u32,
            slots,
            groups,
            view_count,
            // The kernel's waves repeat every 1000 s.
            time: self.time.absolute.rem_euclid(1000.0) as f32,
            _pad0: 0,
        })?;
        self.cmd.begin_pass("wind", false);
        let own = &self.pipelines.own;
        let parts = dispatch_grid(groups);
        let between =
            |cmd: &mut CommandList| cmd.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        self.cmd.dispatch(
            self.pipelines.get(own.exceed),
            root,
            dispatch_grid(slots.div_ceil(64)),
        );
        between(self.cmd);
        self.cmd
            .dispatch(self.pipelines.get(own.exceed_joints), root, parts);
        between(self.cmd);
        self.cmd.dispatch(self.pipelines.get(own.sway), root, parts);
        self.cmd.end_pass();
        Ok(())
    }
}

/// A scene's animation pass.
struct Animated {
    root: GpuPtr<animation::AnimationRoot>,
    /// `root` with `last` set.
    last: GpuPtr<animation::AnimationRoot>,
    /// The grid over all its blocks of slots.
    blocks: [u32; 3],
    /// The grid over those the frame walks.
    awake: GpuPtr<DispatchArgs>,
    zones: bool,
    runs: bool,
}

/// A frame that has submitted work, from its first submit on.
struct InFlight {
    id: u64,
    /// The frame's submits in order; the last completes after the others.
    points: Vec<TimelinePoint>,
    /// None until its last list is submitted, and for good in a frame lost before that, whose
    /// views and feedback the GPU never saw.
    stats: Option<FrameStats>,
    /// Scenes whose PTLAS the frame built.
    traced: Vec<SceneId>,
    /// Scenes the frame updated.
    updated: Vec<SceneId>,
}

struct Core {
    /// The sampler domes read their maps through: bilinear, clamped to the edge.
    dome_sampler: SamplerIndex,
    fif: u32,
    cell_log2: u32,
    budgets: Budgets,
    raster_error_pixels: f32,
    rt_error_pixels: f32,
    culled_error_scale: f32,
    hidden_detail_lead: f32,
    /// The scale of both thresholds for the mesh page pool ([`DetailStats::memory_scale`]).
    memory: Detail,
    rt_merge_pixels: f32,
    rt_merge_resident: bool,
    software_raster_pixels: f32,
    alias_view_targets: bool,
    raster: RasterPipelines,
    /// A view's raster waits for the material resolve made for exactly its scene
    /// ([`Scenes::wait_resolves`]).
    wait_resolves: bool,
    cuts: CutPipelines,
    materials: MaterialTable,
    /// Sections and animated parts by `ModelId`.
    model_cpu: Vec<ModelCpu>,
    /// What producer entries draw of each model, by `ModelId`.
    forms: Vec<ModelForms>,
    /// The farther models of every model with a representation chain.
    chains: BTreeMap<ModelId, Vec<ModelId>>,
    /// A model has had a chain: a copy that fades between two steps is written with every
    /// triangle a candidate, and stays so until its instance is next written.
    chained: bool,
    /// The sizes of the runs copies of the live models may hold, and the pool's classes for them
    /// ([`crate::ptlas::run_classes`]).
    run_classes: (BTreeSet<u32>, Vec<u32>),
    /// `Mounts::rows_epoch` when `run_classes` was last made; none once a chain or a model that is
    /// live has changed since.
    run_classes_epoch: Option<u64>,
    /// A model has had a pixel chain: hits count the pixels of copies.
    pixel_chained: bool,
    /// Records outside any scene: materials, view-history initialization.
    global: Mutex<Vec<Record>>,
    scenes: Vec<Option<Scene>>,
    histories: Vec<Option<ViewHistory>>,
    windows: Vec<UploadWindow>,
    /// The window frames write into.
    window: usize,
    /// No frame has submitted what `window` holds. One that was dropped leaves it to the next,
    /// which goes on in the same window.
    window_open: bool,
    /// The frames that have submitted work, and one: which of them the next is. Unlike frame ids,
    /// it goes on by one from a frame to the next where one between them was lost.
    clock: u64,
    /// The last frame that submitted all its work.
    ended_frame: u64,
    /// Work of the loading side that the next submit waits for.
    loading: Vec<TimelinePoint>,
    preprocess: PreprocessArenas,
    seq: AtomicU64,
    next_frame: u64,
    completed_frame: u64,
    in_flight: VecDeque<InFlight>,
    /// The last output list submitted on the Compute queue.
    output: Option<TimelinePoint>,
    /// It times its passes exactly.
    exact_output: bool,
    stats: FrameStats,
    /// Of the frames the last `begin_frame` found completed.
    completed_stats: Vec<FrameStats>,
    high_water: u64,
    /// Frames begun now time their passes exactly.
    exact_timing: bool,
    mounts: Mounts,
    ptlas: PtlasPipelines,
    /// Scratch of every scene's PTLAS build; the builds of a frame run one after another.
    ptlas_scratch: Mutex<Option<Allocation<u8>>>,
    /// Made at the first traced frame with a medium proxy.
    proxy_blas: Option<ProxyBlas>,
    producers: ProducerKernels,
    skin: SkinKernels,
    /// Scratch of producer builds, grown to the largest frame's.
    producer_scratch: Mutex<Option<Allocation<u8>>>,
    patterns: Patterns,
    tess: TessKernels,
    grooms: GroomKernels,
    dice_pixels: f32,
    /// The pixel probe's pipelines, made at the first probe.
    probe: Option<[ComputePipeline; 3]>,
}

/// Global scene state, mounted packs and every resident scene. Render thread only.
pub struct Scenes {
    device: Device,
    kernels: &'static KernelSet,
    pipelines: Pipelines,
    #[cfg(feature = "hot-reload")]
    reloader: Reloader,
    core: Core,
    loading: Arc<Loading>,
    loading_thread: Option<JoinHandle<()>>,
    /// The sampler of neural sets' latents.
    sampler: SamplerIndex,
    /// The precision mounts decode neural texture sets at; none when they sample BC.
    neural: Option<Precision>,
}

/// Puts `value` in the first free entry of `slots` and returns its index.
pub(crate) fn insert<T>(slots: &mut Vec<Option<T>>, value: T) -> u32 {
    match slots.iter().position(Option::is_none) {
        Some(i) => {
            slots[i] = Some(value);
            i as u32
        }
        None => {
            slots.push(Some(value));
            (slots.len() - 1) as u32
        }
    }
}

impl Scenes {
    /// Queues orr_scene's pipelines as jobs on [`Scenes::loading`], from `desc.kernels`' module
    /// wherever it holds one for an orr_scene kernel, and starts the loading thread. A frame
    /// that needs a pipeline no worker has made yet makes it. With
    /// the `hot-reload` feature it watches the sources of every module it creates a
    /// pipeline from.
    pub fn new(device: &Device, desc: &RendererDesc) -> Result<Self> {
        assert!(desc.frames_in_flight >= 1, "frames_in_flight is at least 1");
        assert!(desc.cell_log2 <= 16, "cells of 2^{} m", desc.cell_log2);
        let b = &desc.budgets;
        assert!(b.in_flight_bytes > 0, "in_flight_bytes is above 0");
        assert!(b.rt_cut_pixels > 0.0, "rt_cut_pixels is above 0");
        assert!(
            desc.culled_error_scale >= 1.0 && desc.hidden_detail_lead >= 1.0,
            "culled_error_scale and hidden_detail_lead are at least 1"
        );
        let pools = PoolBytes::new(device, b);
        let in_flight = Arc::new(crate::residency::InFlight::new(b.in_flight_bytes));
        let loading = Arc::new(Loading::new(
            desc.positioned_reads,
            2 * b.in_flight_bytes,
            Some(device),
            Arc::clone(&in_flight),
        )?);
        let jobs = loading.pipeline_jobs(device, Urgency::Useful);
        let accel = Arc::new(AccelShared {
            kernels: AccelKernels::new(&jobs, desc.kernels)?,
            limits: AccelLimits {
                clas_triangles: b.stream_clas_triangles,
                micromaps: b.micromap_pages,
            },
            cell_log2: desc.cell_log2,
            clusters: ClusterTable::new(device, pools.mesh, pool_block(device, b, pools))?,
        });
        let materials = MaterialTable::new(device, desc.kernels.surface_declares)?;
        let mounts = Mounts::new(
            device,
            b,
            in_flight,
            pools,
            &accel,
            materials.streams.gpu(),
            desc.frames_in_flight,
        )?;
        let sampler = device.sampler(&SamplerDesc {
            max_anisotropy: 16.0,
            ..SamplerDesc::default()
        })?;
        let dome_sampler = device.sampler(&SamplerDesc {
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Linear,
            address: [AddressMode::ClampToEdge; 3],
            ..SamplerDesc::default()
        })?;
        let mut pipelines = Pipelines::new(device, desc.kernels, &loading)?;
        let generated = desc.generated_resolve && device.caps().generated_commands;
        let raster = RasterPipelines::new(device, desc.kernels, &mut pipelines, &jobs, generated)?;
        let ptlas = PtlasPipelines::new(device, desc.kernels, &mut pipelines)?;
        let sort = SortKernels::new(device, desc.kernels, &mut pipelines)?;
        let producers = ProducerKernels::new(device, desc.kernels, &mut pipelines, sort)?;
        let skin = SkinKernels::new(device, desc.kernels, &mut pipelines)?;
        let cuts = CutPipelines::new(
            device,
            desc.kernels,
            &mut pipelines,
            sort,
            desc.rt_merge_resident,
        )?;
        let tess = TessKernels::new(device, desc.kernels, &mut pipelines)?;
        let grooms = GroomKernels::new(device, desc.kernels, &mut pipelines)?;
        let patterns = Patterns::new(device)?;
        #[cfg(feature = "hot-reload")]
        let mut reloader = Reloader::new(device.caps().kernels);
        #[cfg(feature = "hot-reload")]
        for r in &pipelines.recipes {
            reloader.watch(r.module);
        }
        let streams = materials.streams.gpu().address().0;
        let words = (materials.streams.size() / 4) as u32;
        let global = vec![Record::fill(0, streams, words, 0)];
        // Last, so no failure after it leaves the thread running with no one to stop it.
        let thread = loading::spawn(&loading, device)?;
        Ok(Self {
            loading,
            loading_thread: Some(thread),
            sampler,
            neural: crate::neural::precision(device, desc.neural_textures),
            device: device.clone(),
            kernels: desc.kernels,
            pipelines,
            #[cfg(feature = "hot-reload")]
            reloader,
            core: Core {
                dome_sampler,
                fif: desc.frames_in_flight,
                cell_log2: desc.cell_log2,
                budgets: desc.budgets,
                raster_error_pixels: desc.raster_error_pixels,
                rt_error_pixels: desc.rt_error_pixels,
                culled_error_scale: desc.culled_error_scale,
                hidden_detail_lead: desc.hidden_detail_lead,
                memory: Detail::new(),
                rt_merge_pixels: desc.rt_merge_pixels,
                rt_merge_resident: desc.rt_merge_resident,
                software_raster_pixels: desc.software_raster_pixels,
                alias_view_targets: desc.alias_view_targets,
                wait_resolves: false,
                raster,
                cuts,
                materials,
                model_cpu: Vec::new(),
                forms: Vec::new(),
                chains: BTreeMap::new(),
                chained: false,
                run_classes: Default::default(),
                run_classes_epoch: None,
                pixel_chained: false,
                global: Mutex::new(global),
                scenes: Vec::new(),
                histories: Vec::new(),
                windows: (0..desc.frames_in_flight)
                    .map(|_| UploadWindow::new(desc.budgets.upload_block))
                    .collect(),
                window: 0,
                window_open: false,
                clock: 1,
                ended_frame: 0,
                loading: Vec::new(),
                preprocess: PreprocessArenas::new(desc.frames_in_flight),
                seq: AtomicU64::new(1),
                next_frame: 1,
                completed_frame: 0,
                in_flight: VecDeque::new(),
                output: None,
                exact_output: false,
                stats: FrameStats::default(),
                completed_stats: Vec::new(),
                high_water: 0,
                exact_timing: false,
                mounts,
                ptlas,
                ptlas_scratch: Mutex::new(None),
                proxy_blas: None,
                producers,
                skin,
                producer_scratch: Mutex::new(None),
                patterns,
                tess,
                grooms,
                dice_pixels: desc.dice_pixels,
                probe: None,
            },
        })
    }

    /// A compute pipeline of `module`'s `entry`, from the renderer's kernel set where it holds a
    /// module of the same kernel. A job on [`Self::loading`] makes it, or its first use; one that
    /// cannot be made fails the submit of each frame that runs it. With the
    /// `hot-reload` feature, editing the kernel's sources replaces the pipeline at a later
    /// step 1 ([`Frame::reloads`]); look it up each frame with [`Frame::pipeline`] or
    /// [`SceneCompute::pipeline`].
    pub fn compute_pipeline(
        &mut self,
        module: &'static ShaderModule,
        entry: &str,
        spec: SpecData<'_>,
    ) -> Result<PipelineId> {
        let id = self
            .pipelines
            .create(&self.device, self.kernels, module, entry, spec)?;
        #[cfg(feature = "hot-reload")]
        self.reloader
            .watch(self.pipelines.recipes.last().expect("just created").module);
        Ok(id)
    }

    /// A mesh pipeline of `module`'s `stages`, made as [`Self::compute_pipeline`] makes a compute
    /// one: hot reload replaces it with the
    /// module's other pipelines, so the stages of a drawn entry's draw change in the frame
    /// the resolve's linked geometry does. Look it up each frame with
    /// [`Frame::mesh_pipeline`].
    pub fn mesh_pipeline(
        &mut self,
        module: &'static ShaderModule,
        stages: &MeshStages<'_>,
    ) -> Result<MeshPipelineId> {
        let id = self
            .pipelines
            .create_mesh(&self.device, self.kernels, module, stages)?;
        #[cfg(feature = "hot-reload")]
        self.reloader
            .watch(self.pipelines.recipes.last().expect("just created").module);
        Ok(id)
    }

    /// From this call on a view's raster waits for the material resolve made for exactly what
    /// its scene may hold, which this thread makes unless another is making it, where it would
    /// otherwise run one made for more while that compiles. For tests and headless runs.
    pub fn wait_resolves(&mut self) {
        self.core.wait_resolves = true;
    }

    /// The loading side's job queue, for the threads the consumer lends to it.
    pub fn loading(&self) -> Arc<Loading> {
        Arc::clone(&self.loading)
    }

    /// What the loading side, the queues and the streamed pools hold, for reporting a mount or
    /// a load that does not land.
    pub fn loading_report(&self) -> String {
        use std::fmt::Write;
        let d = &self.device;
        let mut out = format!("device lost {}\n", d.is_lost());
        let kinds = [
            QueueKind::Render,
            QueueKind::Compute,
            QueueKind::Loading,
            QueueKind::Copy,
            QueueKind::Present,
        ];
        for kind in kinds {
            if let Some(q) = d.queue(kind) {
                let _ = writeln!(out, "{kind:?} queue completed {}", q.completed());
            }
        }
        out += &self.loading.report(d);
        let _ = writeln!(
            out,
            "resident cluster table: {}",
            self.core.mounts.clusters().report()
        );
        let _ = writeln!(out, "{:?}", self.residency());
        out
    }

    /// Mounts a pack. Returns at once: its index and every asset load on the loading side,
    /// and lookups fail with [`Error::NotReady`] until [`Scenes::mount_state`] is
    /// [`Ready`](LoadState::Ready).
    pub fn mount(&mut self, source: PackSource) -> MountId {
        let (id, cancel) = self.core.mounts.add();
        let task = MountTask::new(
            id,
            &self.loading,
            &self.device,
            self.sampler,
            self.neural,
            cancel,
            &self.core.mounts,
        );
        self.loading.send(Msg::Mount(Arc::new(task), source));
        id
    }

    /// The progress of mount `m`; `Failed` with [`Error::UnknownMount`] once unmounted.
    pub fn mount_state(&self, m: MountId) -> LoadState {
        self.core.mounts.state(m)
    }

    /// Unmounts a pack. A pending mount stops loading; a ready one's memory is freed once
    /// every frame submitted so far has completed. Copies of its models and their edits in every
    /// scene are gone from the next frame, placed by hand, on pages or as producer entries, and
    /// their [`InstanceRange`]s stay the consumer's; the [`ProducerId`] of a subdivision or groom
    /// copy, or of one of its splat fields, names nothing until it is set again. So are the decals of its materials, the domes of its
    /// textures, and the lights, decals, domes and splats of partitions placed from its layouts,
    /// whose ids stay with their holders.
    ///
    /// [`InstanceRange`]: crate::InstanceRange
    pub fn unmount(&mut self, m: MountId) {
        let frame = self.core.next_frame - 1;
        let core = &mut self.core;
        let gone: FxHashSet<ModelId> = core.mounts.models_of(m).into_iter().collect();
        let holds = |page: PageId| {
            let protos = core.mounts.page_prototypes(page);
            protos.is_ok_and(|p| p.iter().any(|q| gone.contains(&q.model)))
        };
        let materials: FxHashSet<u32> = core
            .mounts
            .resident(m)
            .map_or_default(|r| r.materials.values().map(|id| id.0).collect());
        let textures: FxHashSet<u32> = core
            .mounts
            .resident(m)
            .map_or_default(|r| r.textures.values().map(|t| t.0).collect());
        let splats: Vec<Arc<SplatField>> = core
            .mounts
            .resident(m)
            .map_or_default(|r| r.splats.values().cloned().collect());
        for scene in core.scenes.iter().flatten() {
            scene.empty_copies(&gone, holds, frame, &core.seq);
            scene.empty_mount(m, &materials, &textures, &splats, frame, &core.seq);
        }
        for page in core.mounts.pages_of(m) {
            core.land_page(page, 0);
        }
        core.mounts.unmount(m, frame, &mut core.forms);
        // Chains that name a model of the mount end; their copies take their model again.
        let ended: Vec<ModelId> = core
            .chains
            .iter()
            .filter(|(model, steps)| gone.contains(model) || steps.iter().any(|s| gone.contains(s)))
            .map(|(&model, _)| model)
            .collect();
        core.models_changed();
        for model in ended {
            core.chains.remove(&model);
            if !gone.contains(&model) {
                // New copies take entries for the model alone; live ones keep theirs.
                let m = &mut core.model_cpu[model.0 as usize];
                m.emissive_stride = m.emissive_sections;
                m.chained = false;
                m.set_runs(false, false);
                let switch = ChainSwitch {
                    flags: m.run_flags(),
                    ..ChainSwitch::DISTANCE
                };
                core.write_chain(model, &[], switch);
            }
        }
    }

    /// Starts an edit of a mesh: a new model the consumer's kernels change at the scene
    /// compute point (see [`EditRef`]). Its pages read on the loading side, and
    /// [`Scenes::edit`] succeeds once [`Scenes::edit_state`] is [`Ready`](LoadState::Ready).
    pub fn create_edit(&mut self, desc: &EditDesc<'_>) -> Result<EditId> {
        self.core.mounts.create_edit(desc, &self.loading)
    }

    /// The progress of an edit; `Failed` with [`Error::UnknownEdit`] once destroyed.
    pub fn edit_state(&self, id: EditId) -> LoadState {
        self.core.mounts.edit_state(id)
    }

    /// What kernels and instances need of a ready edit.
    pub fn edit(&self, id: EditId) -> Result<EditRef> {
        self.core.mounts.edit(id)
    }

    /// Ends an edit. Its copies in every scene are gone from the next frame, and their
    /// [`InstanceRange`]s stay the consumer's to remove; its memory is freed once every frame
    /// submitted so far has completed.
    ///
    /// [`InstanceRange`]: crate::InstanceRange
    pub fn destroy_edit(&mut self, id: EditId) {
        let frame = self.core.next_frame - 1;
        let core = &mut self.core;
        if let Some(model) = core.mounts.edit_model(id) {
            let gone = FxHashSet::from_iter([model]);
            for scene in core.scenes.iter().flatten() {
                scene.empty_copies(&gone, |_| false, frame, &core.seq);
            }
        }
        core.mounts.destroy_edit(id, frame, &mut core.forms);
        core.models_changed();
    }

    /// Gives every copy of `model` up to 3 farther models, each with the distance from the
    /// focus in m at which copies switch to it, non-decreasing; empty: the model at every
    /// distance. Copies take their step from the next frame on, and a copy that changes step
    /// cross-fades between the two over a few frames. Steps past the model itself draw and
    /// trace rigid, with their own materials, every section shown and no pose. A chain ends
    /// when a pack holding one of its models is unmounted. Each copy holds an emissive list
    /// entry per emissive section of its chain's most emissive model; a chain that needs more
    /// gives every copy of the model in every scene more, on pages too, and fails with
    /// [`Error::Capacity`], changing nothing, where a scene's list would pass what it can hold.
    pub fn set_chain(&mut self, model: ModelId, chain: &[(ModelId, f32)]) -> Result<()> {
        self.chain(model, chain, ChainSwitch::DISTANCE)
    }

    /// Gives every copy of `model` up to 3 farther models, ascending, each taken where its cooked
    /// error projects within `switch`'s budgets: a foliage model's cards model and then its proxy.
    /// A step's error is the geometric error of its single discrete level and the swing its first
    /// part level loses; a copy's projection is from its box at the focus that sees it largest,
    /// through [`FocusPoint::foliage_pixels_per_radian`], 8 times farther off where no view's
    /// frustum holds the box. Copies switch steps without a fade or hysteresis, and stop swaying
    /// where the swing the model loses standing still is within `switch.motion` pixels, 15% farther
    /// once swaying. With `switch.posed`, steps whose mesh has the model's parts take the copy's
    /// pose. Past the last step, an instance page's aggregate stands in for the page's copies past
    /// its cooked start. Before a scene's first focus its copies count as past every distance.
    /// Otherwise as [`Self::set_chain`].
    pub fn set_pixel_chain(
        &mut self,
        model: ModelId,
        steps: &[ModelId],
        switch: PixelSwitch,
    ) -> Result<()> {
        let invalid = |reason| Err(Error::InvalidChain { model, reason });
        let budgets = [switch.geometry, switch.motion];
        if !budgets.iter().all(|b| b.is_finite() && *b > 0.0) {
            return invalid("pixel budgets must be finite and positive");
        }
        let errors = |m: ModelId| {
            self.core
                .model_cpu
                .get(m.0 as usize)
                .map_or_default(|c| c.errors)
        };
        // A step whose errors are smaller than a nearer one's starts where that one does.
        let mut last = 0.0f32;
        let chain: Vec<(ModelId, f32)> = steps
            .iter()
            .map(|&m| {
                let e = errors(m);
                last = last.max((e.geometry / switch.geometry).max(e.motion / switch.motion));
                (m, last)
            })
            .collect();
        let flags = CHAIN_PIXELS | if switch.posed { CHAIN_POSED } else { 0 };
        // A model cooked without a still arc stops swaying only past its animation range.
        let still = errors(model).still;
        let still = if still > 0.0 {
            still / switch.motion
        } else {
            f32::MAX
        };
        let switch = ChainSwitch {
            flags,
            still,
            motion_pixels: switch.motion,
        };
        self.chain(model, &chain, switch)
    }

    /// Sets `model`'s chain, switching by `switch`.
    fn chain(
        &mut self,
        model: ModelId,
        chain: &[(ModelId, f32)],
        switch: ChainSwitch,
    ) -> Result<()> {
        let invalid = |reason| Err(Error::InvalidChain { model, reason });
        if !self.core.mounts.is_live(model) {
            return invalid("the model is not resident");
        }
        if chain.len() > MAX_CHAIN {
            return invalid("a chain holds at most 3 farther models");
        }
        let mut last = 0.0;
        for &(step, distance) in chain {
            if !self.core.mounts.is_live(step) {
                return invalid("a farther model is not resident");
            }
            let skinned = self
                .core
                .model_cpu
                .get(step.0 as usize)
                .is_some_and(|m| m.skin.is_some());
            if skinned {
                return invalid("a farther model is skinned");
            }
            let edit = self
                .core
                .model_cpu
                .get(step.0 as usize)
                .is_some_and(|m| m.edit);
            if edit {
                return invalid("a farther model is an edit");
            }
            if !(distance.is_finite() && distance > 0.0 && distance >= last) {
                return invalid("switch distances must be finite, positive and non-decreasing");
            }
            last = distance;
        }
        let core = &mut self.core;
        // A copy holds runs for what the step it traces holds beyond its own instance, and for the
        // farther step of a fade.
        let mut cpu = core.model_cpu[model.0 as usize];
        let held = (cpu.runs, cpu.still_runs);
        let fades = !chain.is_empty() && switch.flags & (CHAIN_PIXELS | CHAIN_POSED) == 0;
        let steps = || chain.iter().map(|&(m, _)| &core.model_cpu[m.0 as usize]);
        let parted = steps().any(ModelCpu::traces_runs);
        let placed = steps().any(|m| m.elements > 0);
        cpu.chained = !chain.is_empty();
        cpu.set_runs(parted, placed || fades);
        // Copies that may hold runs sit in the zone tree. Those that no longer may stay there, which
        // needs no room in cell partitions.
        let mut zoned = Vec::new();
        if (cpu.runs && !held.0) || (cpu.still_runs && !held.1) {
            for scene in core.scenes.iter().flatten() {
                let slots = scene.reserve_zone_copies(&self.device, model, &cpu)?;
                zoned.push((scene, slots));
            }
        }
        // Every copy holds an emissive list entry per section rank of its most emissive step.
        let ranks = |m: ModelId| {
            core.model_cpu
                .get(m.0 as usize)
                .map_or_default(|c| c.emissive_sections)
        };
        let stride = chain
            .iter()
            .map(|&(m, _)| ranks(m))
            .fold(ranks(model), u32::max);
        let held = core
            .model_cpu
            .get(model.0 as usize)
            .map_or_default(|c| c.emissive_stride);
        if stride > held {
            let frame = core.next_frame - 1;
            // A page's other prototypes keep what they hold.
            let page_strides = |page: PageId| {
                let protos = core.mounts.page_prototypes(page).ok()?;
                protos.iter().any(|p| p.model == model).then(|| {
                    protos
                        .iter()
                        .map(|p| if p.model == model { stride } else { 0 })
                        .collect()
                })
            };
            // Every scene's ranges first, so a scene without room changes none.
            let mut growths = Vec::new();
            for scene in core.scenes.iter().flatten() {
                match scene.reserve_entries(&self.device, model, stride, page_strides, frame) {
                    Ok(g) => growths.push((scene, g)),
                    Err(e) => {
                        for (scene, g) in growths {
                            scene.release_entries(g, frame);
                        }
                        return Err(e);
                    }
                }
            }
            for (scene, g) in growths {
                scene.grow_entries(g, frame, &core.seq);
            }
            cpu.emissive_stride = stride;
        }
        if chain.is_empty() {
            core.chains.remove(&model);
        } else {
            core.chains
                .insert(model, chain.iter().map(|&(m, _)| m).collect());
            core.chained = true;
        }
        // Copies of a pixel chain's model count their pixels whether it has steps or not.
        core.pixel_chained |= switch.flags & CHAIN_PIXELS != 0;
        let frame = core.next_frame - 1;
        for (scene, slots) in zoned {
            scene.zone_copies(&slots, frame, &core.seq);
        }
        core.models_changed();
        core.model_cpu[model.0 as usize] = cpu;
        let switch = ChainSwitch {
            flags: switch.flags | cpu.run_flags(),
            ..switch
        };
        core.write_chain(model, chain, switch);
        Ok(())
    }

    /// Gives rays another step of `model`'s chain than its copies draw: `traced[k]` is the step
    /// rays trace of a copy that draws step `k`, 0 the model itself, and a step past `traced`'s
    /// end traces as drawn, as every step does once [`Self::set_chain`] has set a chain. A
    /// step traced where another is drawn traces rigid, from a cut the scene keeps of its
    /// model, with that step's materials: far copies can show the raster a cheap form and rays
    /// one that needs no coverage, or the raster a detailed form and rays a coarse one. A view that
    /// traces its camera rays shows the step they trace. A
    /// posed step of a [`Self::set_pixel_chain`] traces with the copy's pose. A skinned
    /// model's copies and an edit's trace as drawn.
    pub fn set_chain_traced(&mut self, model: ModelId, traced: &[u8]) -> Result<()> {
        let invalid = |reason| Err(Error::InvalidChain { model, reason });
        if !self.core.mounts.is_live(model) {
            return invalid("the model is not resident");
        }
        let steps = 1 + self.core.chains.get(&model).map_or(0, Vec::len);
        if traced.len() > steps || traced.iter().any(|&t| usize::from(t) >= steps) {
            return invalid("a traced step is past the chain's end");
        }
        let word = traced.iter().enumerate().fold(0u32, |w, (k, &t)| {
            w | ((u32::from(t) ^ k as u32) << (2 * k))
        });
        let cpu = self.core.model_cpu.get(model.0 as usize);
        if word != 0 && cpu.is_some_and(|m| m.skin.is_some() || m.edit) {
            return invalid("a skinned or edited model traces as drawn");
        }
        let core = &mut self.core;
        let at = core
            .mounts
            .models
            .gpu()
            .offset(u64::from(model.0))
            .address()
            .0
            + std::mem::offset_of!(crate::ModelGpu, chain_traced) as u64;
        let seq = core.next_seq();
        core.global
            .get_mut()
            .unwrap()
            .push(Record::fill(seq, at, 1, word));
        Ok(())
    }

    /// The model `id` of mount `m`.
    pub fn model(&self, m: MountId, id: AssetId) -> Result<ModelId> {
        self.core.mounts.lookup(m, id, |r| &r.models)
    }

    /// The transforms in a pose block of `model` ([`Pose`](crate::Pose)): its mesh's parts, at
    /// least 1, or 0 for a model without a mesh.
    pub fn pose_block(&self, model: ModelId) -> Result<u32> {
        Ok(self.mounted(model)?.parts)
    }

    /// The sections of `model`'s groom, each of which a copy of its own draws
    /// ([`SceneWriter::set_groom`]).
    pub fn groom_sections(&self, model: ModelId) -> Result<&[GroomSection]> {
        self.mounted(model)?;
        let groom = self.core.forms[model.0 as usize].groom.as_ref();
        Ok(&groom.ok_or(Error::NoGroom(model))?.groom.sections)
    }

    /// `model`, which can have no mesh.
    fn mounted(&self, model: ModelId) -> Result<&ModelCpu> {
        let i = model.0 as usize;
        let formed = || self.core.forms.get(i).is_some_and(ModelForms::any);
        if !self.core.mounts.is_live(model) && !formed() {
            return Err(Error::NotResident(model));
        }
        Ok(&self.core.model_cpu[i])
    }

    /// The volume `id` of mount `m`, for medium proxies and kernels that sample it through
    /// `orr_pack.volume`.
    pub fn volume(&self, m: MountId, id: AssetId) -> Result<VolumeRef> {
        self.core.mounts.lookup(m, id, |r| &r.volumes)
    }

    /// The skeleton `model` was cooked with, of the mount that holds the model; none for a model
    /// that nothing poses.
    pub fn model_skeleton(&self, model: ModelId) -> Result<Option<AssetId>> {
        Ok(self.mounted(model)?.skeleton)
    }

    /// The skeleton `id` of mount `m`, for pose kernels that fill skinned palettes.
    pub fn skeleton(&self, m: MountId, id: AssetId) -> Result<SkeletonRef> {
        let skeleton = self.core.mounts.lookup(m, id, |r| &r.skeletons)?;
        Ok(skeleton.resident)
    }

    /// The joints of skeleton `id` of mount `m`, for code that poses it on the CPU.
    pub fn skeleton_info(&self, m: MountId, id: AssetId) -> Result<Arc<SkeletonInfo>> {
        Ok(self.core.mounts.lookup(m, id, |r| &r.skeletons)?.info)
    }

    /// The clip `id` of mount `m`, for pose kernels that sample it.
    pub fn clip(&self, m: MountId, id: AssetId) -> Result<ClipRef> {
        self.core.mounts.lookup(m, id, |r| &r.clips)
    }

    /// Decodes the clip `id` of mount `m`, for code that samples it on the CPU. The mount keeps
    /// clips on the GPU alone: each call reads the samples from the pack on this thread, so call
    /// it while loading and keep what it returns.
    pub fn decode_clip(&self, m: MountId, id: AssetId) -> Result<Clip> {
        self.core.mounts.decode_clip(m, id)
    }

    /// The instance page `id` of mount `m`.
    pub fn instance_page(&self, m: MountId, id: AssetId) -> Result<PageId> {
        self.core.mounts.lookup(m, id, |r| &r.pages)
    }

    /// The cooked texture `id` of mount `m`, for consumer data that samples it. A texture the
    /// pack's materials bind streams by tile: sample it through `texture_footprint` with
    /// [`Scenes::texture_streams`], which never reads a tile that is not resident. A texture
    /// a neural set stands in for reads its own texels, and decodes from the set in kernels
    /// that prepare it (`texture_prepare`).
    pub fn texture(&self, m: MountId, id: AssetId) -> Result<TextureIndex> {
        self.core.mounts.lookup(m, id, |r| &r.textures)
    }

    /// The primaries the cooked texture `id` of mount `m` holds its colors in: what its header
    /// states, which a kernel converting its texels to render primaries reads. `None` for a
    /// neural set's latents, which hold no color.
    pub fn texture_primaries(&self, m: MountId, id: AssetId) -> Result<Option<Primaries>> {
        let id = self.core.mounts.lookup(m, id, |r| &r.texture_primaries)?;
        Ok(Primaries::from_id(id))
    }

    /// A dome of the cooked environment map `id` of mount `m` as it stands, for
    /// [`SceneWriter::add_dome`]: unturned, in the primaries its header states.
    pub fn dome(&self, m: MountId, id: AssetId) -> Result<Dome> {
        Ok(Dome {
            map: self.texture(m, id)?,
            primaries: self.core.mounts.lookup(m, id, |r| &r.texture_primaries)?,
            rotation: Quat::IDENTITY,
            color: Vec3::ONE,
        })
    }

    /// The cooked material `id` of mount `m`, for consumer data and [`MaterialWriter`] edits.
    pub fn material(&self, m: MountId, id: AssetId) -> Result<MaterialId> {
        self.core.mounts.lookup(m, id, |r| &r.materials)
    }

    /// Layout `id` of ready mount `m`, resolved: its pages in `m`, its posed models, decal
    /// materials and environment textures in `m` and then in the other ready mounts.
    pub fn layout(&self, m: MountId, id: AssetId) -> Result<crate::Layout> {
        self.core.mounts.layout(m, id)
    }

    /// Wants every streamed unit of `model` resident from the next step 1 on, `cell_distance`
    /// world cells from the nearest focus. Requests last one step: call it every frame while the
    /// model should load or stay.
    pub fn prefetch(&mut self, model: ModelId, cell_distance: u32) {
        self.core.mounts.prefetch(model, cell_distance);
    }

    /// Wants every tile of mips `finest..` of the cooked texture `texture` of mount `m`
    /// resident from the next step 1 on. Requests last one step: call it every frame while
    /// the tiles should load or stay. Textures that do not stream are always resident.
    pub fn prefetch_texture(&mut self, m: MountId, texture: TextureIndex, finest: u32) {
        self.core
            .mounts
            .streaming
            .prefetch_texture(m, texture.0, finest);
    }

    /// Wants the records of instance page `id`, and on an animated page the rows of its start,
    /// resident from the next frame on. Requests last one frame.
    pub fn prefetch_page(&mut self, id: PageId, cell_distance: u32) {
        self.core.mounts.prefetch_page(id, cell_distance);
    }

    /// Wants the records of every mounted instance page meeting the sphere, and the streamed
    /// units of the models they place, resident from the next frame on, nearer first. Requests
    /// last one frame and rank after what the frames' traversals request.
    pub fn prefetch_region(&mut self, center: DVec3, radius: f32) {
        let log2 = self.core.cell_log2;
        self.core
            .mounts
            .prefetch_region(center, f64::from(radius), log2);
    }

    /// The stream table `MaterialGpu::texture_streams` points at, for kernels that sample
    /// looked-up textures through `texture_footprint`; it lives as long as `self`.
    pub fn texture_streams(&self) -> GpuPtr<TextureStreamEntry> {
        self.core.materials.streams.gpu()
    }

    /// Streams blob `blob` of asset `id` of mount `m` into `target` through the loading
    /// side, under the user blob budget. Poll [`Scenes::blob_state`]; the data is there for
    /// frames that begin after it reads [`Ready`](LoadState::Ready).
    pub fn request_blob(
        &mut self,
        m: MountId,
        id: AssetId,
        blob: u32,
        target: BlobTarget,
    ) -> Result<BlobId> {
        self.core.mounts.request_blob(m, id, blob, target)
    }

    /// The progress of a requested blob; `Failed` with [`Error::UnknownBlob`] once released.
    pub fn blob_state(&self, id: BlobId) -> LoadState {
        self.core.mounts.streaming.blob_state(id)
    }

    /// Returns a requested blob's bytes to the user blob budget; its target is the
    /// consumer's again once the blob is not loading.
    pub fn release_blob(&mut self, id: BlobId) {
        self.core.mounts.streaming.release_blob(id);
    }

    /// Residency figures of the latest step 1.
    pub fn residency(&self) -> &ResidencyStats {
        self.core.mounts.streaming.stats()
    }

    /// Lowers the budget of `class`'s streamed units to `bytes`, at most what it is: the
    /// next step 1 evicts down to it, and the pools give back the blocks that empties.
    pub fn lower_budget(&mut self, class: crate::ResidencyClass, bytes: u64) {
        self.core.mounts.streaming.lower_budget(class, bytes);
    }

    /// What the streamed pools, the CLAS pool, the frames' upload windows and the scenes' tables
    /// hold, gathered on demand; it can wait for a streamed CLAS build to submit.
    pub fn memory(&self) -> SceneMemory {
        let mut out = SceneMemory {
            windows: self.core.windows.iter().map(UploadWindow::fill).collect(),
            ..SceneMemory::default()
        };
        self.core.mounts.streaming.memory(&mut out);
        out.pools.push(self.core.mounts.clusters().fill());
        out.tables.extend(self.core.mounts.table_fills());
        out.tables.push(self.core.materials.table.fill(None));
        for (i, scene) in self.core.scenes.iter().enumerate() {
            let Some(scene) = scene else { continue };
            let id = Some(SceneId(i as u32));
            out.tables.extend(scene.tables.fills(id));
            out.tables
                .extend(scene.cpu.lock().unwrap().ptlas.table_fills(id));
        }
        out
    }

    /// Instance page `id` while its mount holds it, with null records until they are resident.
    pub fn page(&self, id: PageId) -> Option<&InstancePage> {
        self.core.mounts.page(id)
    }

    /// The entry of `scene`'s producer table that producer `id` holds while it is set, as
    /// [`SceneWriter::producer_entry`] gives it.
    pub fn producer_entry(&self, scene: SceneId, id: ProducerId) -> Result<Option<u32>> {
        Ok(self.core.scene(scene)?.producer_entry(id))
    }

    /// The device the scenes are on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// A new scene with empty tables.
    pub fn create_scene(&mut self, desc: &SceneDesc) -> Result<SceneId> {
        let seq = self.core.next_seq();
        let scene = Scene::new(&self.device, desc, seq)?;
        Ok(SceneId(insert(&mut self.core.scenes, scene)))
    }

    /// Destroys a scene; its memory is freed once every submitted frame has completed.
    pub fn destroy_scene(&mut self, id: SceneId) {
        if let Some(s) = self.core.scenes.get_mut(id.0 as usize)
            && let Some(scene) = s.take()
        {
            let counted = std::mem::take(&mut scene.cpu.lock().unwrap().masks_counted);
            let counted: Vec<_> = counted.into_iter().collect();
            self.core.mounts.count_masks(&[], &counted);
        }
    }

    /// The froxel depth every view of the scene uses, in m ([`SceneRoot::near_range`]).
    pub fn set_near_range(&mut self, id: SceneId, near_range: f32) -> Result<()> {
        self.core.scene(id)?.cpu.lock().unwrap().near_range = near_range;
        Ok(())
    }

    /// History for one persistent camera.
    pub fn create_view_history(&mut self) -> Result<ViewHistoryId> {
        let exposure = self.device.gpu_malloc::<ExposureState>(
            MemoryKind::DeviceLocal,
            EXPOSURE_SLOTS,
            "exposure",
        )?;
        // Every slot starts with pre-exposure 1 and `initialized` 0.
        let base = exposure.gpu().address().0;
        let words = (size_of::<ExposureState>() / 4) as u32;
        let one = 1.0f32.to_bits();
        self.core
            .global
            .get_mut()
            .unwrap()
            .extend((0..EXPOSURE_SLOTS).flat_map(|slot| {
                let at = base + slot * size_of::<ExposureState>() as u64;
                [
                    Record::fill(0, at, 2, one),
                    Record::fill(0, at + 8, words - 2, 0),
                ]
            }));
        let arena = ViewArena::new(&self.device, self.core.alias_view_targets);
        let readback = self.device.gpu_malloc(
            MemoryKind::Readback,
            u64::from(self.core.fif),
            "visible cluster readback",
        )?;
        let delayed = overlaps_paths(&self.device);
        let history = ViewHistory::new(exposure, delayed, arena, readback);
        Ok(ViewHistoryId(insert(&mut self.core.histories, history)))
    }

    /// What the arena of view `history` holds, as its last render laid it out.
    pub fn view_arena_report(&self, history: ViewHistoryId) -> Option<ArenaReport> {
        self.core
            .histories
            .get(history.0 as usize)
            .and_then(Option::as_ref)
            .map(|h| h.arena.report())
    }

    /// Destroys view history `id` and its arena; its id may be handed out again. Does nothing for
    /// an id that does not exist.
    pub fn destroy_view_history(&mut self, id: ViewHistoryId) {
        let Some(h) = self
            .core
            .histories
            .get_mut(id.0 as usize)
            .and_then(Option::take)
        else {
            return;
        };
        // A later history may take its id.
        for scene in self.core.scenes.iter().flatten() {
            scene
                .cpu
                .lock()
                .unwrap()
                .seen_by
                .retain(|s| s.history != id);
        }
        // Its slots' initialization may not have been applied yet.
        let base = h.exposure.gpu().address().0;
        let end = base + h.exposure.size();
        self.core
            .global
            .get_mut()
            .unwrap()
            .retain(|r| !(base..end).contains(&r.dst));
    }

    /// Figures of the last completed frame.
    pub fn stats(&self) -> &FrameStats {
        &self.core.stats
    }

    /// Figures of every frame the last [`begin_frame`](Self::begin_frame) found completed, oldest
    /// first: none, one or several, and over all calls each frame once.
    pub fn completed_stats(&self) -> &[FrameStats] {
        &self.core.completed_stats
    }

    /// Times every pass of the frames begun from now on exactly while `exact`, on every queue
    /// they use ([`orr_gpu::CommandList::set_exact_timing`]): their passes stop overlapping
    /// one another and the frames before and after, so such a frame takes longer, and each
    /// pass's time in [`FrameStats::gpu`] is its own, with [`orr_gpu::PassResult::exact`] set.
    /// Only loading and presenting still run beside it.
    pub fn set_exact_timing(&mut self, exact: bool) {
        self.core.exact_timing = exact;
    }

    /// Step 1: waits until frame N - frames_in_flight has completed, for as long as the render
    /// queue goes on completing work (an error once it completes nothing for 10 s), sleeps on
    /// the low latency handle when one is given, recycles the upload window and the slots
    /// freed before it, swaps in hot-reloaded pipelines, and opens frame N. Fails without opening
    /// it when an earlier frame turns out not to have run whole
    /// ([`orr_gpu::Device::failure`]), once for each time. Raises a panic of the loading thread.
    pub fn begin_frame(&mut self, desc: &FrameDesc<'_>) -> Result<Frame<'_>> {
        let started = Instant::now();
        let mut waited = Duration::ZERO;
        // The loading thread ends only at `Msg::Stop`, so one that has ended panicked, and
        // nothing would load again.
        if self
            .loading_thread
            .as_ref()
            .is_some_and(JoinHandle::is_finished)
        {
            let thread = self.loading_thread.take().expect("a loading thread");
            if let Err(panic) = thread.join() {
                std::panic::resume_unwind(panic);
            }
        }
        let core = &mut self.core;
        for (i, id) in desc.scenes.iter().enumerate() {
            core.scene(*id)?;
            assert!(!desc.scenes[..i].contains(id), "{id:?} listed twice");
        }
        core.completed_stats.clear();
        let frame = core.next_frame;
        let render = self.device.queue(QueueKind::Render).expect("render queue");
        let mut failed = None;
        while let Some(f) = core.in_flight.front() {
            let due = f.id + u64::from(core.fif) <= frame;
            let last = *f.points.last().expect("a frame submits");
            if !due && !self.device.is_complete(last) {
                break;
            }
            let wait = orr_gpu::zone!("wait for frame");
            let from = Instant::now();
            match render.wait_while_completing(last, patience(&self.device)) {
                // The frame did not run whole, which its points tell below.
                Err(_) if self.device.is_complete(last) => {}
                done => done?,
            }
            waited += from.elapsed();
            drop(wait);
            let _zone = orr_gpu::zone!("read frame results");
            let f = core.in_flight.pop_front().unwrap();
            let failure = failure(&self.device, &f.points);
            let whole = failure.is_none();
            failed = failed.or(failure);
            let gpu = f
                .points
                .iter()
                .flat_map(|p| self.device.pass_results(*p).unwrap_or_default())
                .collect();
            let ended = f.stats.is_some();
            let mut stats = FrameStats {
                gpu,
                ..f.stats.unwrap_or_default()
            };
            let slot = (f.id % u64::from(core.fif)) as usize;
            // A scene's readers may have been made, or its id taken by a new scene, after `f`
            // recorded: each answers only for the frames that wrote its readback.
            for id in &f.traced {
                let Ok(scene) = core.scene(*id) else { continue };
                let mut cpu = scene.cpu.lock().unwrap();
                if let Some(figures) = cpu.ptlas.figures(f.id) {
                    cpu.ptlas.steer(&figures);
                    stats.rt.add(&figures);
                }
            }
            let mut feedback = PageFeedback::default();
            // A frame no scene's cuts traversed read nothing, so it says nothing of what one
            // wants.
            let mut sampled = false;
            for id in &f.updated {
                let Ok(scene) = core.scene(*id) else { continue };
                let mut cpu = scene.cpu.lock().unwrap();
                if let Some((producers, tessellation)) =
                    cpu.producer_readback.as_ref().and_then(|r| r.figures(f.id))
                {
                    stats.producers.add(&producers);
                    stats.tessellation.add(&tessellation);
                }
                let cpu = &mut *cpu;
                if whole && let Some(seen) = cpu.grooms_seen.as_ref().and_then(|s| s.answer(f.id)) {
                    for (p, &seen) in cpu.producers.iter_mut().zip(seen) {
                        if let Some(p) = p {
                            p.rest.answer(&seen);
                        }
                    }
                }
                if ended
                    && let Some(cuts) = &mut cpu.cuts
                    && let Some(scale) = cuts.read(f.id, &mut stats.cuts, &mut feedback)
                {
                    sampled = true;
                    let rt = &mut stats.detail.rt_scale;
                    *rt = rt.max(scale);
                    // A frame that did not run whole may not have written its count, and the
                    // tables need room for every awake block.
                    if whole && let Some((awake, asked)) = cuts.awake(f.id) {
                        cpu.awake.read(f.id, awake, asked);
                    }
                }
                if let Some(skin) = cpu.skin_frame.as_mut().and_then(|s| s.figures(f.id)) {
                    stats.skin.add(&skin);
                }
            }
            core.completed_frame = f.id;
            if !ended {
                continue;
            }
            for h in core.histories.iter_mut().flatten() {
                if let Some(slot) = h.rendered.get(f.id) {
                    let wanted = h.readback.as_slice().expect("readback is mapped")[slot];
                    h.listed.observe(wanted.saturating_sub(h.owned[slot]));
                }
            }
            if sampled {
                core.mounts.streaming.begin_sample();
            }
            core.mounts.page_feedback(&feedback, frame);
            core.mounts.streaming.texture_feedback(slot, f.id);
            if sampled {
                let mesh = core.mounts.streaming.end_sample();
                core.memory.step(Sample {
                    scale: stats.detail.memory_scale,
                    demand: mesh.bytes,
                    capacity: mesh.budget,
                    sheddable: mesh.streamed > 0,
                    whole: mesh.absent == 0,
                });
                stats.detail.mesh_demand = mesh.bytes;
                stats.detail.mesh_budget = mesh.budget;
                stats.detail.mesh_held = mesh.held;
                stats.detail.mesh_shortfall =
                    (mesh.bytes - mesh.streamed).saturating_sub(mesh.budget);
            }
            core.completed_stats.push(stats);
        }
        if let Some(newest) = core.completed_stats.last() {
            core.stats.clone_from(newest);
        }
        if let Some(e) = failed {
            core.mounts.streaming.out_of_memory(&e);
            core.remake();
            return Err(e);
        }
        if let Some(latency) = desc.low_latency {
            let _zone = orr_gpu::zone!("low latency sleep");
            let from = Instant::now();
            latency.sleep();
            waited += from.elapsed();
        }
        core.next_frame += 1;
        let completed = core.completed_frame;
        let retire = orr_gpu::zone!("retire");
        for scene in core.scenes.iter().flatten() {
            let cpu = &mut *scene.cpu.lock().unwrap();
            cpu.removed.retain(|&(frame, range)| {
                let done = frame <= completed;
                if done {
                    cpu.slots.free(range.first, range.count);
                }
                !done
            });
            cpu.emissive_removed.retain(|&(frame, first, count)| {
                let done = frame <= completed;
                if done {
                    cpu.emissive.free(first, count);
                }
                !done
            });
            let removed = std::mem::take(&mut cpu.producers_removed);
            for (frame, first, count) in removed {
                if frame <= completed {
                    scene.free_producers(cpu, first, count);
                } else {
                    cpu.producers_removed.push((frame, first, count));
                }
            }
            cpu.light_ids.retire(completed);
            cpu.decal_ids.retire(completed);
            cpu.dome_ids.retire(completed);
            cpu.retired.retain(|(frame, _)| *frame > completed);
            cpu.groups_removed.retain(|(frame, _)| *frame > completed);
            cpu.retire_choices(&scene.tables.choices, core.next_frame - 1, completed);
            cpu.placed.retire(&scene.tables.placed, completed);
            let sets = &scene.tables.page_sets;
            cpu.pages_removed.retain(|(frame, p)| {
                let done = *frame <= completed;
                if done {
                    sets.free(p.sets.0, p.sets.1);
                }
                !done
            });
            cpu.skinned_sets_removed.retain(|&(frame, (first, count))| {
                let done = frame <= completed;
                if done {
                    sets.free(first, count);
                }
                !done
            });
            let mut freed = Vec::new();
            cpu.skins_removed.retain(|&(frame, first, count, _)| {
                let done = frame <= completed;
                if done {
                    freed.push((first, count));
                }
                !done
            });
            for (first, count) in freed {
                scene.free_skinned(cpu, first, count);
            }
            cpu.ptlas.retire(completed);
            cpu.air.wait(desc.time.delta);
        }
        core.mounts.retire(completed, &core.materials);
        core.mounts.streaming.retire(completed);
        drop(retire);
        self.device.collect_garbage();
        if !core.window_open {
            core.window = (core.window + 1) % core.windows.len();
            core.windows[core.window].reset();
            core.window_open = true;
        }
        core.request_pages();
        // Scenes report what they hold in their updates; a skipped scene's last one bounds it.
        let settled = core
            .scenes
            .iter()
            .flatten()
            .filter_map(|s| {
                let cpu = s.cpu.lock().unwrap();
                (cpu.ptlas.high_water > 0).then_some(cpu.last_update)
            })
            .min()
            .unwrap_or(frame);
        // The views of the last frame that ended, whose pixels report texture feedback.
        let last = core.ended_frame;
        let pixels = core
            .histories
            .iter()
            .flatten()
            .filter(|h| h.rendered.get(last).is_some())
            .filter_map(|h| h.previous)
            .map(|v| u64::from(v.render_extent.x) * u64::from(v.render_extent.y))
            .sum();
        let mut apply = Apply {
            device: &self.device,
            window: &core.windows[core.window],
            seq: &core.seq,
            records: core.global.get_mut().unwrap(),
            materials: &core.materials,
            model_cpu: &mut core.model_cpu,
            forms: &mut core.forms,
        };
        let landing = orr_gpu::zone!("land loading batches");
        for batch in self.loading.take_batches(&self.device) {
            core.loading.extend(batch.points.iter().copied());
            core.mounts.apply(batch, &mut apply);
        }
        for batch in self.loading.take_edits(&self.device) {
            core.loading.extend(batch.points.iter().copied());
            core.mounts.land_edit(&self.device, batch);
        }
        core.mounts.step_edits(&mut apply);
        drop(landing);
        let streaming = orr_gpu::zone!("streaming step");
        core.loading.extend(core.mounts.streaming.step(
            frame,
            settled,
            core.memory.scale() > 1.0,
            pixels,
            core.output,
            &self.loading,
            &mut apply,
        )?);
        drop(streaming);
        let binding = orr_gpu::zone!("bind clusters");
        core.loading
            .extend(core.mounts.clusters().bind(&self.device)?);
        drop(binding);
        core.mounts.begin_edits(core.budgets.edit_triangles);
        let events = core.mounts.streaming.take_page_events();
        for (page, records) in events {
            core.land_page(page, records);
        }
        for (page, window, at) in core.mounts.streaming.take_window_events() {
            if let Some(p) = core.mounts.page_mut(page) {
                p.windows[window as usize] = at;
            }
        }
        #[cfg(feature = "hot-reload")]
        let reloads = {
            let _zone = orr_gpu::zone!("hot reload");
            self.reloader
                .poll(&mut self.pipelines, &self.loading, &self.device)
        };
        #[cfg(not(feature = "hot-reload"))]
        let reloads = Vec::new();
        let moves = orr_gpu::zone!("record moves");
        let mut list = frame_list(render, core.exact_timing)?;
        for (i, moves) in core.mounts.streaming.moves().iter().enumerate() {
            // A later step's copies may read what an earlier step's wrote.
            if i > 0 {
                list.barrier(Stages::TRANSFER, Stages::TRANSFER, Hazards::empty());
            }
            for m in &moves.units {
                // SAFETY: both slots are the streamed pools', held until this frame has
                // completed.
                let (dst, src) = unsafe {
                    (
                        GpuPtr::from_address(GpuAddress(m.dst)),
                        GpuPtr::from_address(GpuAddress(m.src)),
                    )
                };
                list.copy(dst, src, m.bytes);
            }
            for t in &moves.tiles {
                let s = &t.stream;
                let tile = s.grid.tile(t.tile);
                let region = s
                    .layout
                    .tile_region(s.texture.desc(), tile.mip, tile.layer, tile.xy);
                // SAFETY: the tile's place in the scratch its move holds until this frame has
                // completed.
                let at = unsafe { GpuPtr::from_address(GpuAddress(t.at)) };
                if t.out {
                    list.copy_from_texture(at, &s.texture, &region);
                } else {
                    list.copy_to_texture(&s.texture, &region, at);
                }
            }
            list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        }
        drop(moves);
        let now = Instant::now();
        let clock = core.clock;
        Ok(Frame {
            device: &self.device,
            kernels: self.kernels,
            pipelines: &self.pipelines,
            jobs: &self.loading,
            core: &mut self.core,
            id: frame,
            time: desc.time,
            listed: desc.scenes.to_vec(),
            placements: desc
                .scenes
                .iter()
                .map(|_| InitialPlacements::default())
                .collect(),
            list: Some(list),
            output: None,
            clock,
            after_output: None,
            copies: Vec::new(),
            exclusive: false,
            updated: false,
            cpu: vec![("wait", waited), ("begin_frame", now - started - waited)],
            step_start: now,
            scatter: Default::default(),
            latency: desc.low_latency.cloned(),
            reloads,
            traced: Vec::new(),
        })
    }
}

impl Core {
    /// Has the next frame build again what is built once, after one that did not run whole, whose
    /// builds may have left nothing to trace.
    fn remake(&mut self) {
        self.mounts.remake();
        for scene in self.scenes.iter().flatten() {
            let cpu = &mut *scene.cpu.lock().unwrap();
            for p in cpu.producers.iter_mut().flatten() {
                p.updated = false;
            }
        }
    }

    /// Takes the update of `frame`, of the scenes `updated`, as done: `point` signals its list,
    /// which built the PTLAS of the scenes `traced`. Until then a dropped frame leaves the GPU's
    /// scenes as they were, and [`Self::lost`] the CPU's.
    fn submitted(
        &mut self,
        frame: u64,
        point: TimelinePoint,
        updated: &[SceneId],
        traced: Vec<SceneId>,
    ) {
        self.window_open = false;
        self.clock += 1;
        self.in_flight.push_back(InFlight {
            id: frame,
            points: vec![point],
            stats: None,
            traced,
            updated: updated.to_vec(),
        });
        self.loading.clear();
        *self.global.get_mut().unwrap() = Vec::new();
        self.materials.table.submitted();
        self.mounts.submitted(frame);
        self.patterns.submitted();
        if let Some(blas) = &mut self.proxy_blas {
            blas.submitted();
        }
        for &id in updated {
            let scene = self.scenes[id.0 as usize].as_mut().expect("listed scene");
            scene.submitted(frame);
        }
    }

    /// Takes back what `frame`, the `clock`th, dropped before its last submit, did past its writes.
    /// The next frame does the update of one that submitted nothing again, and what a view had
    /// rendered goes.
    fn lost(&mut self, frame: u64, clock: u64) {
        let submitted = !self.window_open;
        for scene in self.scenes.iter_mut().flatten() {
            // A consumer's panic may have left it locked.
            if let Ok(cpu) = scene.cpu.get_mut() {
                cpu.lost(frame, clock);
            }
        }
        for history in self.histories.iter_mut().flatten() {
            history.lost(frame, submitted);
        }
        if !submitted {
            self.patterns.lost();
            // One whose build was lost is made again.
            self.proxy_blas.take_if(|b| !b.built());
        }
    }

    /// Puts the transforms and partitions of the CPU groups that a frame of the scenes `listed` has
    /// written in the window.
    fn finish_placements(
        &mut self,
        device: &Device,
        listed: &[SceneId],
        placements: &mut [InitialPlacements],
    ) {
        for (id, placements) in listed.iter().zip(placements) {
            let scene = self.scenes[id.0 as usize].as_ref().expect("listed scene");
            // A consumer's panic may have left it locked.
            if !scene.cpu.is_poisoned() {
                let window = &mut self.windows[self.window];
                placements.finish(scene, &self.mounts, device, window, &self.seq);
            }
        }
    }

    /// The last frame that submitted work.
    fn last_in_flight(&mut self) -> &mut InFlight {
        self.in_flight.back_mut().expect("the frame has submitted")
    }

    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed)
    }

    /// A chain or the models that are live have changed.
    fn models_changed(&mut self) {
        self.run_classes_epoch = None;
        for scene in self.scenes.iter().flatten() {
            scene.cpu.lock().unwrap().models_changed();
        }
    }

    /// Sizes the pools' classes for the runs copies of the live models may hold: a near run of a
    /// mesh's elements, then with a pose its animated parts; a far run of a chained model's or
    /// step's body and elements. A far step's copies never take a pose: a chain that poses its
    /// steps switches without a fade.
    fn follow_run_classes(&mut self) {
        let epoch = Some(self.mounts.rows_epoch);
        if self.run_classes_epoch == epoch {
            return;
        }
        self.run_classes_epoch = epoch;
        let mut sizes = BTreeSet::new();
        for (i, m) in self.model_cpu.iter().enumerate() {
            if !self.mounts.is_live(ModelId(i as u32)) {
                continue;
            }
            if m.elements > 0 {
                sizes.insert(m.elements);
            }
            if m.run_parts > 0 {
                sizes.insert(m.elements + m.run_parts);
            }
        }
        for (model, steps) in &self.chains {
            for step in std::iter::once(model).chain(steps) {
                if let Some(m) = self.model_cpu.get(step.0 as usize) {
                    sizes.insert(1 + m.elements);
                }
            }
        }
        if sizes != self.run_classes.0 {
            let classes = crate::ptlas::run_classes(&sizes);
            self.run_classes = (sizes, classes);
        }
    }

    /// What any scene may hold by the tables every scene shares: what a material may show,
    /// candidates on every triangle of a copy fading between the steps of a chain, textures
    /// that have streamed and neural sets that have stood in for textures.
    fn features(&self) -> SceneFeatures {
        let fades = if self.chained {
            SceneFeatures::COVERAGE
        } else {
            SceneFeatures::NONE
        };
        let streams = if self.mounts.streaming.streamed() {
            SceneFeatures::STREAMED_TEXTURES
        } else {
            SceneFeatures::NONE
        };
        let neural = if self.mounts.streaming.neural() {
            SceneFeatures::NEURAL_TEXTURES
        } else {
            SceneFeatures::NONE
        };
        // A card's occlusion ratio rides in the extended targets, and without micromaps in
        // clusters its triangles are candidates whose handler tests it.
        let cards = if self.mounts.cards() {
            SceneFeatures::CARDS | SceneFeatures::EXTENDED | SceneFeatures::COVERAGE
        } else {
            SceneFeatures::NONE
        };
        let pixels = if self.pixel_chained {
            SceneFeatures::PIXEL_CHAINS
        } else {
            SceneFeatures::NONE
        };
        let elements = if self.mounts.elements() {
            SceneFeatures::ELEMENTS
        } else {
            SceneFeatures::NONE
        };
        self.materials.features() | fades | streams | neural | cards | pixels | elements
    }

    /// What the scene of `cpu` may hold now, under kernels that link `environment`: what any
    /// scene may, what it holds itself, and what the two decide together.
    fn scene_features(&self, cpu: &mut SceneCpu, environment: &str) -> SceneFeatures {
        let mut features = self.features() | cpu.features();
        // A decal can add emission at a hit. Light sampling selects the side by its
        // material's emission before applying decals.
        if !cpu.emission_decals.is_empty() && self.materials.any_emits(cpu.emission_decals.values())
        {
            features |= SceneFeatures::EMISSIVE_DECALS;
        }
        let work = cpu.work(&self.model_cpu, &self.chains);
        // A replaced entry's geometry stays until its frame has completed.
        let traced = || {
            let retired = cpu.retired.iter().map(|(_, p)| p);
            let entries = cpu.producers.iter().flatten().chain(retired);
            entries.flat_map(|p| &p.traced_materials)
        };
        if work.caster_copies > 0 || self.materials.any_casts(traced()) {
            features |= SceneFeatures::CASTERS;
        }
        let opaque_producer = self.materials.any_casts(
            cpu.producers
                .iter()
                .flatten()
                .flat_map(|p| &p.opaque_materials),
        );
        if work.opaque_caster_copies > 0 || opaque_producer {
            features |= SceneFeatures::OPAQUE_CASTERS;
        }
        if work.run_copies > 0 || cpu.ptlas.has_zones() {
            features |= SceneFeatures::ZONES;
        }
        if cpu.hides_sections() {
            features |= SceneFeatures::SECTION_MASKS;
        }
        // The default map without data is black.
        if environment != DEFAULT_ENVIRONMENT || cpu.environment.is_some_and(|data| data != 0) {
            features |= SceneFeatures::ENVIRONMENT;
        }
        if cpu.environment_drawn {
            features |= SceneFeatures::DRAWN_ENVIRONMENT;
        }
        features
    }

    /// The memory scale's parts ([`DetailStats::visible_scale`], `hidden_scale`): hidden
    /// geometry takes up to the lead first.
    fn detail_scales(&self) -> (f32, f32) {
        let m = self.memory.scale();
        let hidden = m.min(self.hidden_detail_lead);
        (m / hidden, hidden)
    }

    /// What the traversals of `frame` read of the scene of root `scene`, which holds `slots`
    /// instance slots and whose `views` the hidden test reads.
    fn cut_inputs(
        &self,
        tables: &Tables,
        slots: u32,
        views: (GpuPtr<SeenView>, u32),
        frame: u64,
    ) -> CutInputs {
        let (visible, hidden) = self.detail_scales();
        CutInputs {
            scene: tables.root.gpu(),
            awake: tables.awake(),
            raster_pixels: self.raster_error_pixels * visible,
            rt_pixels: self.rt_error_pixels * visible,
            visible_scale: visible,
            culled_scale: self.culled_error_scale * hidden,
            views: views.0,
            view_count: views.1,
            merge_pixels: self.rt_merge_pixels,
            slots,
            passes: self.mounts.hierarchy().depth,
            parted_edits: self.mounts.has_parted_edit(),
            elements: self.mounts.elements(),
            frame,
        }
    }

    /// Writes `model`'s chain, its flags and its still distance into its `ModelGpu` with the
    /// next frame's records.
    fn write_chain(&mut self, model: ModelId, chain: &[(ModelId, f32)], switch: ChainSwitch) {
        // The word past the distances is the steps rays trace: a new chain traces as drawn.
        let mut words = [0u32; 4 + 2 * MAX_CHAIN];
        words[0] = chain.len() as u32;
        for (i, &(m, distance)) in chain.iter().enumerate() {
            words[1 + i] = m.0;
            words[1 + MAX_CHAIN + i] = distance.to_bits();
        }
        words[2 + 2 * MAX_CHAIN] = switch.still.to_bits();
        words[3 + 2 * MAX_CHAIN] = switch.motion_pixels.to_bits();
        let base = self
            .mounts
            .models
            .gpu()
            .offset(u64::from(model.0))
            .address()
            .0;
        let at = base + std::mem::offset_of!(crate::ModelGpu, chain_count) as u64;
        let seq = self.next_seq();
        let records = self.global.get_mut().unwrap();
        for (i, &w) in words.iter().enumerate() {
            records.push(Record::fill(seq, at + 4 * i as u64, 1, w));
        }
        let flags_at = base + std::mem::offset_of!(crate::ModelGpu, chain_flags) as u64;
        records.push(Record::fill(seq, flags_at, 1, switch.flags));
    }

    /// Wants the records of every placed page and the windows of rows its clock needs for this
    /// step, nearest a focus first, as far as the instance page budget holds them; the others
    /// are left to leave after their hold.
    fn request_pages(&mut self) {
        let mut wanted: FxHashMap<PageId, f64> = FxHashMap::default();
        let edge = f64::from(1u32 << self.cell_log2);
        let mut windows: FxHashMap<(PageId, u32), f64> = FxHashMap::default();
        for scene in self.scenes.iter().flatten() {
            let cpu = scene.cpu.lock().unwrap();
            let skinned = cpu.skinned_pages.iter().map(|p| (p.page, p.group));
            for (page, group) in cpu.pages.iter().map(|p| (p.page, p.group)).chain(skinned) {
                let Some((center, radius)) = self.mounts.page_sphere(page, self.cell_log2) else {
                    continue;
                };
                // The sphere is the rest pose: only the GPU knows where a joint has a page now.
                let moves = self
                    .mounts
                    .page(page)
                    .is_some_and(|p| !p.info.motion_times.is_empty());
                let hung = moves
                    || cpu.groups[group.0 as usize]
                        .as_ref()
                        .is_some_and(|g| g.frame.is_some());
                let distance = if hung {
                    0.0
                } else {
                    cpu.foci
                        .iter()
                        .map(|f| (f.position.distance(center) - radius).max(0.0))
                        .reduce(f64::min)
                        .unwrap_or(0.0)
                };
                let e = wanted.entry(page).or_insert(f64::INFINITY);
                *e = e.min(distance / edge);
            }
            for m in &cpu.page_motions {
                let Some(p) = self.mounts.page(m.page) else {
                    continue;
                };
                for (window, rank) in m.windows(p.info.header.motion_window) {
                    let e = windows.entry((m.page, window)).or_insert(f64::INFINITY);
                    *e = e.min(rank);
                }
            }
        }
        // Records and windows in one order: what stands now comes before what lies ahead.
        let records = wanted.into_iter().map(|(page, at)| (at, page, None));
        let rows = windows
            .into_iter()
            .map(|((page, window), rank)| (rank, page, Some(window)));
        let mut units: Vec<(f64, PageId, Option<u32>)> = records.chain(rows).collect();
        units.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        let budget = self.mounts.streaming.instance_page_budget();
        let mut bytes = 0;
        let mut over = 0;
        let source = RequestSource::InstancePages;
        for (at, page, window) in units {
            let size = match window {
                Some(w) => self.mounts.window_bytes(page, w),
                None => self.mounts.page_bytes(page),
            };
            if bytes + size > budget {
                over += u32::from(window.is_none() || at == 0.0);
                continue;
            }
            bytes += size;
            match window {
                Some(w) => self.mounts.request_window(page, w, at as u32, source),
                None => self.mounts.request_page(page, at as u32, source),
            }
        }
        self.mounts.streaming.note_pages_over_budget(over);
    }

    /// Points the page groups of `page` in every scene at its records, or hides their copies.
    /// An event that outlived the page's pack names memory already given back.
    fn land_page(&mut self, page: PageId, records: u64) {
        let Some(p) = self.mounts.page_mut(page) else {
            return;
        };
        // SAFETY: the records stay resident until the event that writes this null.
        p.records = unsafe { GpuPtr::from_address(GpuAddress(records)) };
        for scene in self.scenes.iter().flatten() {
            let mut cpu = scene.cpu.lock().unwrap();
            for g in cpu.groups.iter_mut().flatten() {
                if let Some(q) = &mut g.page
                    && q.page == page
                {
                    q.records = records;
                    q.changed = true;
                }
            }
        }
    }

    /// Brings up the tables that grew since the last upload, those of the scenes `listed` with them:
    /// see [`Column::land`](crate::table::Column::land).
    fn land(&self, listed: &[SceneId], to: &mut Landing<'_>) -> Result<()> {
        self.materials.table.land(to)?;
        self.mounts.land(to)?;
        for &id in listed {
            let scene = self.scene(id)?;
            let cpu = scene.cpu.lock().unwrap();
            scene.land(&cpu, to)?;
        }
        Ok(())
    }

    fn scene(&self, id: SceneId) -> Result<&Scene> {
        self.scenes
            .get(id.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::UnknownScene(id))
    }
}

/// Whether a frame's output list may run beside the paths of the next frame's view. Its short
/// passes need priority over those paths, which otherwise hold them up on some frames and not on
/// others, and frames finish unevenly.
fn overlaps_paths(device: &Device) -> bool {
    device.caps().occupancy_priority && device.queue(QueueKind::Compute).is_some()
}

/// How a view finds what its camera sees.
#[derive(Clone, Copy)]
enum ViewKind {
    /// By culling and raster.
    Drawn,
    /// By its camera rays, `overlaps` as [`Frame::traced_view`] takes it.
    Traced { overlaps: bool },
}

/// One frame, from [`begin_frame`](Scenes::begin_frame) to [`end`](Frame::end). Steps run in the
/// fixed order: writes, then [`update_scenes`](Frame::update_scenes), then views, then
/// [`end`](Frame::end). One that fails or is dropped leaves its writes to the next frame, which
/// updates the scenes with them as if it had not been, unless it had submitted its update already.
/// What its views rendered is lost: each goes on from its last render where nothing of the frame
/// was submitted, and else starts over, as at a camera cut. What the consumer's own passes and
/// kernels recorded into it never runs.
pub struct Frame<'a> {
    device: &'a Device,
    kernels: &'static KernelSet,
    pipelines: &'a Pipelines,
    /// The loading side, where the material resolves made per mask compile.
    jobs: &'a Loading,
    core: &'a mut Core,
    id: u64,
    time: FrameTime,
    listed: Vec<SceneId>,
    placements: Vec<InitialPlacements>,
    list: Option<CommandList<'a>>,
    /// The output list on the Compute queue, once the frame records into it.
    output: Option<CommandList<'a>>,
    /// [`Core::clock`] as it began.
    clock: u64,
    /// The previous frame's output submit, which the frame's render work after
    /// [`update_scenes`](Frame::update_scenes) waits for.
    after_output: Option<TimelinePoint>,
    /// The output submits that last read the copies of targets the frame's overlapping views
    /// write.
    copies: Vec<TimelinePoint>,
    /// The list holds work that must wait for [`Self::after_output`].
    exclusive: bool,
    updated: bool,
    cpu: Vec<(&'static str, Duration)>,
    step_start: Instant,
    scatter: crate::upload::ScatterTotals,
    latency: Option<LowLatency>,
    reloads: Vec<ReloadReport>,
    /// Scenes whose PTLAS this frame builds.
    traced: Vec<SceneId>,
}

impl<'a> Frame<'a> {
    /// orr's frame id: strictly increasing from 1.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The frame's time, from its [`FrameDesc`].
    pub fn time(&self) -> FrameTime {
        self.time
    }

    /// The newest frame whose work had completed when this one began.
    pub fn completed(&self) -> u64 {
        self.core.completed_frame
    }

    /// The frame times its passes exactly ([`Scenes::set_exact_timing`]).
    pub fn exact_timing(&self) -> bool {
        self.core.exact_timing
    }

    /// The current pipeline of `id`.
    pub fn pipeline(&self, id: PipelineId) -> &'a ComputePipeline {
        self.pipelines.get(id)
    }

    /// The current mesh pipeline of `id`.
    pub fn mesh_pipeline(&self, id: MeshPipelineId) -> &'a MeshPipeline {
        self.pipelines.mesh(id)
    }

    /// Tells orr that kernels change edit `id` at this frame's scene compute point, so its
    /// clusters' culling data and CLAS rebuild right after it. False, with nothing to
    /// rebuild: the frame's [`Budgets::edit_triangles`] is spent or the edit is not ready,
    /// and the kernels must leave the edit unchanged this frame so that raster and ray
    /// tracing keep agreeing. Vertices they move take motion from where they were the frame
    /// before. Call it before [`Frame::update_scenes`].
    pub fn edit_dirty(&mut self, id: EditId) -> bool {
        assert!(!self.updated, "edits are marked before update_scenes");
        self.core.mounts.edit_dirty(id, true)
    }

    /// Like [`edit_dirty`](Self::edit_dirty), but what kernels change has no motion this
    /// frame: a vertex that jumps leaves no history to smear.
    pub fn edit_dirty_without_motion(&mut self, id: EditId) -> bool {
        assert!(!self.updated, "edits are marked before update_scenes");
        self.core.mounts.edit_dirty(id, false)
    }

    /// What hot reload applied at this frame's step 1; always empty without the
    /// `hot-reload` feature.
    pub fn reloads(&self) -> &[ReloadReport] {
        &self.reloads
    }

    /// Adds `focus` to the set of points [`update_scenes`](Frame::update_scenes) chooses listed
    /// scene `id`'s geometry for; once this frame's update has run, to the next frame's set. Every
    /// choice takes the finest result over the set: an error test its largest projected error, a
    /// range its nearest focus. The first focus of a set anchors the render origin, so a view far
    /// from it traces with coarser float steps; a second scene holds such a view at full precision.
    /// A set takes the views' foci ([`Self::add_view_focus`]) first, then the others, each in
    /// the order added, those before its update ahead of those after the last; foci added
    /// earlier are dropped. An update without a focus keeps the set of the one before it. A set
    /// holds one focus per position, at the most pixels per radian asked there.
    pub fn add_focus(&self, id: SceneId, focus: FocusPoint) -> Result<()> {
        self.push_focus(id, focus, false)
    }

    /// [`Self::add_focus`] for a view's own focus, which comes before the others in the set,
    /// so a view rather than another focus anchors the render origin.
    pub fn add_view_focus(&self, id: SceneId, focus: FocusPoint) -> Result<()> {
        self.push_focus(id, focus, true)
    }

    /// Tells the scene where `view` renders it from, before [`Self::update_scenes`]. Skinned copies
    /// and hair that no view showed and no ray hit for a while are left out of most updates
    /// ([`SkinnedDesc`](crate::SkinnedDesc), [`GroomDesc::pose`](crate::GroomDesc::pose)). This
    /// brings back in the same update those that the view turns to, and all of them where its render
    /// is a cut or its first of the scene, or `all` is set. Where something that hid them goes at
    /// once, as a wall that is removed, they are back a frame later without `all`. After the update
    /// it counts for the next one.
    pub fn expect_view(&self, view: &ViewDesc, all: bool) -> Result<()> {
        let id = view.scene;
        if !self.listed.contains(&id) {
            return Err(Error::NotListed(id));
        }
        let cpu = &mut *self.core.scene(id)?.cpu.lock().unwrap();
        let last = cpu.expected.iter().find(|e| e.history == view.history);
        let expected = Expected {
            clock: self.clock,
            before: last.and_then(|e| {
                if e.clock < self.clock {
                    Some(e.camera)
                } else {
                    e.before
                }
            }),
            history: view.history,
            camera: crate::view::camera_constants(view, self.core.cell_log2),
            all: all || view.camera_cut,
        };
        cpu.expected.retain(|e| e.history != view.history);
        cpu.expected.push(expected);
        Ok(())
    }

    fn push_focus(&self, id: SceneId, focus: FocusPoint, view: bool) -> Result<()> {
        if !self.listed.contains(&id) {
            return Err(Error::NotListed(id));
        }
        let valid = |d: f32| d.is_finite() && d > 0.0;
        if !(focus.position.is_finite()
            && valid(focus.pixels_per_radian)
            && valid(focus.foliage_pixels_per_radian))
        {
            return Err(Error::InvalidFocus(focus));
        }
        let scene = self.core.scene(id)?;
        let rank = focus_rank(view, self.updated);
        scene
            .cpu
            .lock()
            .unwrap()
            .pending_foci
            .push((rank, self.clock, focus));
        Ok(())
    }

    /// Step 2: the writer of listed scene `id`. One writer per scene at a time.
    pub fn scene(&self, id: SceneId) -> Result<SceneWriter<'_>> {
        let index = self
            .listed
            .iter()
            .position(|&s| s == id)
            .ok_or(Error::NotListed(id))?;
        assert!(!self.updated, "scene writes after update_scenes");
        let scene = self.core.scene(id)?;
        if scene.writing.swap(true, Ordering::Acquire) {
            return Err(Error::WriterTaken(id));
        }
        Ok(SceneWriter {
            scene,
            placements: &self.placements[index],
            device: self.device,
            kernels: self.kernels,
            window: &self.core.windows[self.core.window],
            seq: &self.core.seq,
            frame: self.id,
            time: self.time,
            cell_log2: self.core.cell_log2,
            model_cpu: &self.core.model_cpu,
            forms: &self.core.forms,
            patterns: &self.core.patterns,
            mounts: &self.core.mounts,
            materials: &self.core.materials,
        })
    }

    /// Step 2: the material writer. Any number, on any threads.
    pub fn materials(&self) -> MaterialWriter<'_> {
        assert!(!self.updated, "material writes after update_scenes");
        MaterialWriter {
            device: self.device,
            table: &self.core.materials,
            window: &self.core.windows[self.core.window],
            seq: &self.core.seq,
            records: &self.core.global,
        }
    }

    /// Sets `marker` under this frame's id when the frame has a low latency handle. Call on
    /// the render thread.
    pub fn latency_marker(&self, marker: ConsumerMarker) {
        self.marker(match marker {
            ConsumerMarker::SimulationStart => LatencyMarker::SimulationStart,
            ConsumerMarker::SimulationEnd => LatencyMarker::SimulationEnd,
            ConsumerMarker::InputSample => LatencyMarker::InputSample,
        });
    }

    fn marker(&self, marker: LatencyMarker) {
        if let Some(latency) = &self.latency {
            latency.marker(self.id, marker);
        }
    }

    /// Counts `waited`, which ended now, as waiting instead of as the step that is under way.
    pub fn count_wait(&mut self, waited: Duration) {
        self.cpu[0].1 += waited;
        self.step_start += waited;
    }

    fn step(&mut self, name: &'static str) {
        let now = Instant::now();
        self.cpu.push((name, now - self.step_start));
        self.step_start = now;
    }

    /// Step 3: applies every write of this frame, then gives each listed scene, in order,
    /// to `compute` with the frame's command list. Panics if a listed scene never set the data
    /// of an environment or medium its kernels link.
    pub fn update_scenes(
        &mut self,
        compute: &mut dyn FnMut(&mut SceneCompute<'_, 'a>),
    ) -> Result<()> {
        assert!(!self.updated, "update_scenes runs once a frame");
        self.step("write");
        let _zone = orr_gpu::zone!("update_scenes");
        self.marker(LatencyMarker::RenderSubmitStart);
        self.updated = true;
        let device = self.device;
        let core = &mut *self.core;
        core.follow_run_classes();
        core.finish_placements(device, &self.listed, &mut self.placements);
        let window = &core.windows[core.window];
        let mut list = self.list.take().expect("frame list");
        let mut records = core.global.lock().unwrap().clone();
        let mut copies = Vec::new();
        let mut shifts = Vec::new();
        // Each scene's air now, and how its wind field's cells are filled.
        let mut airs = Vec::new();
        // Entries written without motion: their final transforms, copied to the previous
        // buffer after the frame's writes and a move's shift.
        let mut stills = Vec::new();
        let mut rebased = Vec::new();
        let mut roots = Vec::new();
        let mut traced = Vec::new();
        // Cut tables that found no memory to grow.
        let mut short = Vec::new();
        let tables = orr_gpu::zone!("scene tables");
        for &id in &self.listed {
            let scene = core.scene(id)?;
            let cpu = &mut *scene.cpu.lock().unwrap();
            assert!(
                cpu.environment.is_some() || self.kernels.environment == DEFAULT_ENVIRONMENT,
                "{id:?} has no data for the environment its kernels link: call set_environment"
            );
            assert!(
                cpu.medium.is_some() || self.kernels.medium == DEFAULT_MEDIUM,
                "{id:?} has no data for the medium its kernels link: call set_medium"
            );
            retain_seen(&core.histories, id, &mut cpu.seen_by, self.id);
            cpu.expected.retain(|e| e.clock + 1 >= self.clock);
            let all = cpu.expects_all();
            cpu.begin_update();
            scene.sync_model_rows(cpu, device, window, &core.seq, &core.mounts)?;
            cpu.hits.retire(self.id);
            let update = cpu.update.as_mut().expect("begun above");
            records.extend_from_slice(&cpu.records);
            for (first, placed) in cpu.placed.fresh() {
                let src = window.put_slice(device, &placed)?;
                let at = scene.tables.placed.entry(first);
                records.push(Record::values(
                    core.next_seq(),
                    at,
                    src,
                    placed.len() as u32,
                ));
            }
            for (i, p) in cpu.producers.iter_mut().enumerate() {
                let Some(p) = p else { continue };
                if p.posed_groom() {
                    let sphere = p.rest.sphere.as_ref();
                    let turned = sphere.is_some_and(|s| cpu.expected.iter().any(|e| e.turns_to(s)));
                    p.rest.decide(i as u32, all || turned || !p.updated);
                }
                if p.update == ProducerUpdate::EveryFrame && p.rest.now.moves() {
                    let at = p.emit_counts.address().0;
                    records.push(Record::fill(core.next_seq(), at, 4, 0));
                }
            }
            update.foci = cpu.pending_foci.len();
            let foci = focus_set(&cpu.pending_foci, self.clock);
            if !foci.is_empty() {
                update.focused = Some(std::mem::replace(&mut cpu.foci, foci));
            }
            let mut rebase = false;
            if let Some(first) = cpu.foci.first()
                && needs_rebase(cpu.origin_cell, first.position, core.cell_log2)
            {
                cpu.origin_cell = origin_for(first.position, core.cell_log2);
                rebased.push((scene.tables.root.gpu(), scene.tables.lights.capacity()));
                rebase = true;
            }
            let producers = cpu.producers.iter().any(Option::is_some);
            let work = cpu.work(&core.model_cpu, &core.chains);
            let run_copies = u32::try_from(work.run_copies).unwrap_or(u32::MAX);
            let period = response_period(core.fif);
            cpu.ptlas.set_classes(&core.run_classes.1);
            match (cpu.ptlas).follow_copies(device, run_copies, self.id, period) {
                Err(e) if e.is_out_of_memory() => short.push(e),
                r => r?,
            }
            let tlas = cpu.ptlas.tlas(device, core.fif, producers)?;
            let layout = cpu.ptlas.layout();
            let detail = DetailTarget {
                sphere_pixels: DetailTarget::spheres(cpu.detail()),
                raster_pixels: core.raster_error_pixels,
                rt_pixels: core.rt_error_pixels,
                merge_pixels: core.rt_merge_pixels,
                rt_cut_pixels: core.budgets.rt_cut_pixels,
            };
            cpu.sized = Some((work, detail));
            let floors = detail.floors(&work);
            let mut table_size = core.mounts.models.capacity();
            if core.rt_merge_resident {
                table_size = table_size.max(core.mounts.meshes.capacity());
            }
            if cpu.cuts.is_none() {
                let heap = device.memory_report().heap_of(MemoryKind::DeviceLocal).size;
                let sizes = CutSizes {
                    merge_resident: core.rt_merge_resident,
                    rt_bytes: core.budgets.rt_cut_memory.bytes(heap),
                    models: table_size,
                    entries: core.mounts.mesh_pages.entries(),
                    requests: core.budgets.traversal_requests,
                };
                // Lists of nothing where the device lacks the memory: `fit` says so and tries
                // again.
                let cuts = match Cuts::new(device, sizes, core.fif, floors) {
                    Err(e) if e.is_out_of_memory() => {
                        Cuts::new(device, sizes, core.fif, Floors::default())?
                    }
                    cuts => cuts?,
                };
                cpu.cuts = Some(cuts);
            }
            short.extend(cpu.wake_landed(device, self.id, period)?);
            let cuts = cpu.cuts.as_mut().expect("made above");
            cpu.ptlas.fit_list(device, cuts.blocks())?;
            cuts.follow_models(device, table_size)?;
            cuts.follow_entries(device, core.mounts.mesh_pages.entries())?;
            match cuts.fit(device, self.id, period, floors) {
                Err(e) if e.is_out_of_memory() => short.push(e),
                r => r?,
            }
            let cut = cuts.gpu();
            if cpu.skinned_high_water > 0 && cpu.skin_frame.is_none() {
                cpu.skin_frame = Some(SkinFrame::new(
                    device,
                    scene.desc.skinned_clusters,
                    scene.tables.skinned.capacity(),
                    cpu.skinned_sections,
                    core.fif,
                )?);
            }
            if let Some(frame) = &mut cpu.skin_frame {
                frame.follow_sections(device, cpu.skinned_sections)?;
                frame.follow_asked(device)?;
            }
            let skin_work = cpu.skin_frame.as_ref().map(|f| f.work);
            records.append(&mut cpu.ptlas.partition_records(device, window, &core.seq)?);
            for (index, g) in cpu.groups.iter_mut().enumerate() {
                let Some(g) = g else { continue };
                if !g.turns() {
                    continue;
                }
                let before = g.record(index as u32);
                let update = cpu.update.as_mut().expect("begun above");
                update.groups.push(g.before_turn(index as u32));
                let fresh = g.fresh;
                // `before` already holds a move's new anchor: a moved group's record goes up
                // whatever the comparison below finds.
                let moved_from = g.moved_from;
                // Last frame's transforms, relative to the anchor before a move this frame; a
                // group made this frame has none.
                let moved = moved_from.filter(|&from| from != g.anchor && !fresh);
                let written = match g.writer {
                    GroupWriter::Cpu => (g.written || moved.is_some()) && !fresh,
                    GroupWriter::Gpu => !fresh,
                    GroupWriter::Page => false,
                };
                let mut changes = written;
                if written && !g.has_previous() {
                    changes = self.id >= g.motion_retry
                        && match g.make_previous(device) {
                            Err(e) if e.is_out_of_memory() => {
                                short.push(e);
                                g.motion_retry = self.id + period;
                                false
                            }
                            r => r.map(|()| true)?,
                        };
                }
                // Without the memory it shows no motion this frame.
                g.anew = written && !changes;
                if cpu.keeps_before && changes {
                    match g.keep_before(device) {
                        Ok(Some((at, words))) => {
                            records.push(Record::fill(core.next_seq(), at.address().0, words, 0));
                        }
                        Ok(None) => {}
                        // Without the room, motion blur takes its pivots from two frames.
                        Err(e) if e.is_out_of_memory() => {}
                        Err(e) => return Err(e),
                    }
                }
                match g.writer {
                    GroupWriter::Cpu => {
                        // A moved group's previous transforms are last frame's, shifted.
                        g.step_cpu(changes);
                        if changes {
                            let current = &g.buffers[g.order.current];
                            copies.push((g.previous().gpu(), current.gpu(), current.size()));
                            let entry = size_of::<AffineRows>() as u64;
                            for &(first, count) in &g.still {
                                let at = u64::from(first) * entry;
                                stills.push((
                                    g.previous().gpu().offset(at),
                                    current.gpu().offset(at),
                                    u64::from(count) * entry,
                                ));
                            }
                        }
                    }
                    GroupWriter::Gpu if changes => g.step_gpu(),
                    GroupWriter::Page | GroupWriter::Gpu => {}
                }
                if let Some(from) = moved.filter(|_| changes && g.count > 0) {
                    let to = g.anchor;
                    for earlier in [Some(g.previous()), g.before()].into_iter().flatten() {
                        shifts.push(group_shift::Root {
                            entries: earlier.gpu().cast(),
                            count: g.count,
                            _pad0: 0,
                            cells: (from.cell - to.cell)
                                .extend(core.cell_log2 as i32)
                                .to_array(),
                            from: from.offset.extend(0.0).to_array(),
                            to: to.offset.extend(0.0).to_array(),
                        });
                    }
                }
                let after = g.record(index as u32);
                let changed = bytemuck::bytes_of(&before) != bytemuck::bytes_of(&after);
                if g.page_changed() || moved_from.is_some() || changed {
                    let src = window.put(device, &after)?;
                    let dst = scene.tables.groups.entry(index as u32);
                    records.push(Record::values(core.next_seq(), dst, src, 1));
                }
            }
            let t = &scene.tables;
            if cpu.decals_changed {
                let bins = build_bins(&cpu.decals);
                let slots: &[u32] = bytemuck::cast_slice(&bins.slots);
                // Window room and then the tables' come first, so a failure leaves the bins
                // the kernels read as they were.
                let (slots_src, slots_out) = window.slice::<u32>(device, slots.len() as u32)?;
                let (refs_src, refs_out) = window.slice::<u32>(device, bins.refs.len() as u32)?;
                cpu.fit_decal_bins(device, &bins)?;
                slots_out.copy_from_slice(slots);
                refs_out.copy_from_slice(&bins.refs);
                for (dst, src, n) in [
                    (cpu.decal_bins.gpu().cast::<u32>(), slots_src, slots.len()),
                    (cpu.decal_refs.gpu(), refs_src, bins.refs.len()),
                ] {
                    records.push(Record::values(core.next_seq(), dst, src, n as u32));
                }
                cpu.decal_bin_slots = bins.slots.len() as u32;
                cpu.decal_globals = bins.globals;
            }
            let foci = focus_gpu(
                &cpu.foci,
                cpu.pixels_per_radian(),
                cpu.origin_cell,
                core.cell_log2,
            );
            if !foci.is_empty() {
                // As the bins: window room, then the table's.
                let (src, out) = window.slice::<FocusGpu>(device, foci.len() as u32)?;
                cpu.fit_foci(device, foci.len())?;
                out.copy_from_slice(&foci);
                let dst = cpu.focus_table.gpu();
                records.push(Record::values(core.next_seq(), dst, src, foci.len() as u32));
            }
            if cpu.domes_changed {
                let domes: Vec<DomeGpu> = cpu
                    .domes
                    .iter()
                    .flatten()
                    .map(|d| dome_gpu(d, core.dome_sampler))
                    .collect();
                if !domes.is_empty() {
                    // As the bins: window room, then the table's.
                    let (src, out) = window.slice::<DomeGpu>(device, domes.len() as u32)?;
                    cpu.fit_domes(device, domes.len())?;
                    out.copy_from_slice(&domes);
                    let dst = cpu.dome_table.gpu();
                    records.push(Record::values(
                        core.next_seq(),
                        dst,
                        src,
                        domes.len() as u32,
                    ));
                }
                cpu.dome_count = domes.len() as u32;
            }
            let (run_states, run_state_free, run_state_released, run_state_capacity) =
                cpu.ptlas.run_state_tables();
            let part_poses_before = match cpu.keeps_before {
                false => GpuPtr::NULL,
                // As a group without the room (`Group::keep_before`).
                true => match cpu.ptlas.part_poses_before(device) {
                    Err(e) if e.is_out_of_memory() => GpuPtr::NULL,
                    at => at?,
                },
            };
            let origin = crate::world::render_origin(cpu.origin_cell, core.cell_log2);
            let air = cpu.air.updated(device, &mut cpu.air_cells)?;
            let air_now = window.put(device, &air.about(origin))?;
            let shown = cpu.air_shown.map(|a| window.put(device, &a.about(origin)));
            let shown = shown.transpose()?;
            airs.push((air, air.carry(air_now, &cpu.air, shown)));
            cpu.air = air;
            let clusters = core.mounts.clusters().gpu();
            let root = SceneRoot {
                copies: t.copies.gpu(),
                placed: t.placed.gpu(),
                slot_state: t.slot_state.gpu(),
                slot_ptlas: t.slot_ptlas.gpu(),
                groups: t.groups.gpu(),
                models: core.mounts.models.gpu(),
                meshes: core.mounts.meshes.gpu(),
                materials: core.materials.table.gpu(),
                clusters: clusters.refs,
                cluster_clas: clusters.clas,
                mesh_pages: core.mounts.mesh_pages.table.gpu(),
                mesh_page_bases: core.mounts.mesh_pages.bases.gpu(),
                model_materials: core.mounts.model_materials.gpu(),
                elements: core.mounts.elements.gpu(),
                card_sets: core.mounts.card_sets.gpu(),
                material_sets: t.material_sets.gpu().cast(),
                page_material_sets: t.page_sets.gpu().cast(),
                choices: t.choices.gpu().cast(),
                lights: t.lights.gpu(),
                emissive: t.emissive.gpu(),
                producers: t.producers.gpu(),
                batches: t.batches.gpu(),
                patches: t.patches.gpu(),
                producer_state: t.producer_state.gpu(),
                tess_state: t.tess_state.gpu(),
                sky_stats: t.sky_stats.gpu().offset(self.clock % 2),
                interior: t.interior.gpu(),
                environment: cpu.environment.unwrap_or(0),
                medium: cpu.medium.unwrap_or(0),
                surface_data: cpu.surface_data,
                air: air_now,
                air_before: shown.unwrap_or(air_now),
                tlas: tlas.unwrap_or_else(|| device.empty_tlas()),
                part_slots: cpu.ptlas.part_slots(),
                part_pixels: cpu.ptlas.part_pixels(),
                part_poses: cpu.ptlas.part_poses(),
                part_poses_before: part_poses_before.cast(),
                zone_frames: cpu.ptlas.zone_frames(),
                origin_cell: cpu.origin_cell.extend(core.cell_log2 as i32).to_array(),
                delta_time: self.time.delta,
                frame_index: self.clock as u32,
                skinned_capacity: t.skinned.capacity(),
                light_capacity: t.lights.capacity(),
                producer_capacity: t.producers.capacity(),
                emissive_capacity: t.emissive.capacity(),
                near_range: cpu.near_range,
                part_base: layout.slots,
                part_capacity: layout.parts,
                producer_base: layout.slots + layout.parts,
                cut,
                skinned: t.skinned.gpu(),
                skin_state: t.skin_state.gpu(),
                skin_work: skin_work.unwrap_or(GpuPtr::NULL).cast(),
                decals: t.decals.gpu(),
                decal_bins: cpu.decal_bins.gpu(),
                decal_refs: cpu.decal_refs.gpu(),
                decal_globals: cpu.decal_globals,
                decal_bin_slots: cpu.decal_bin_slots,
                decal_bin_log2: decals::bin_log2(core.cell_log2),
                proxy_base: layout.slots + layout.parts + cpu.ptlas.producer_entries(),
                proxies: t.proxies.gpu(),
                proxy_capacity: t.proxies.capacity(),
                light_base: layout.slots
                    + layout.parts
                    + cpu.ptlas.producer_entries()
                    + cpu.ptlas.proxy_entries(),
                emissive_lists: t.emissive_lists.gpu().cast(),
                runs: t.runs.gpu(),
                model_runs: t.model_runs.gpu(),
                domes: cpu.dome_table.gpu(),
                dome_count: cpu.dome_count,
                focus_count: foci.len() as u32,
                foci: cpu.focus_table.gpu(),
                focus_pixels: cpu.pixels_per_radian(),
                part_throttle: cpu.ptlas.throttle(),
                run_states,
                run_state_free,
                run_state_released,
                run_state_capacity,
                spins: cpu.spins.into(),
                blocks: t.blocks.gpu(),
                met: match cpu.unseen() {
                    false => GpuPtr::NULL,
                    true => cpu.ptlas.met(),
                },
            };
            let src = window.put(device, &root)?;
            records.push(Record::values(core.next_seq(), t.root.gpu(), src, 1));
            if tlas.is_some() {
                traced.push((id, rebase));
            }
            // What the traversal's hidden test and the tessellator's seen test read.
            let views = seen_views(
                device,
                &core.histories,
                window,
                id,
                &cpu.seen_by,
                &cpu.expected,
                self.id,
            )?;
            cpu.lights.brightness.advance(&cpu.foci, self.time.delta);
            roots.push((
                id,
                t.root.gpu(),
                t.batches.gpu(),
                cpu.foci.clone(),
                scene.light_tables(cpu),
                core.scene_features(cpu, self.kernels.environment),
                views,
            ));
        }
        for e in &short {
            core.mounts.streaming.out_of_memory(e);
        }
        drop(tables);

        for &id in &self.listed {
            let scene = core.scenes[id.0 as usize].as_ref().expect("listed scene");
            let (added, gone) = scene.cpu.lock().unwrap().take_mask_changes();
            core.mounts.count_masks(&added, &gone);
        }
        if core.mounts.masks_due() {
            let _zone = orr_gpu::zone!("masks");
            list.begin_pass("masks", false);
            core.mounts
                .build_masks(device, window, &mut list, &core.seq, &mut records)?;
            list.end_pass();
        }
        let upload = orr_gpu::zone!("upload");
        list.begin_pass("upload", true);
        // Tables that grew move before the records that write them.
        let mut landing = Landing {
            device,
            copies: Vec::new(),
            records: &mut records,
            binds: Vec::new(),
        };
        let landed = core.land(&self.listed, &mut landing);
        let Landing {
            copies: moves,
            binds,
            ..
        } = landing;
        // The next submit waits for the binds even where this frame fails.
        core.loading.extend(binds);
        landed?;
        if !moves.is_empty() {
            list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        }
        for &(dst, src, bytes) in &moves {
            list.copy(dst, src, bytes);
        }
        for &(dst, src, bytes) in &copies {
            list.copy(dst, src, bytes);
        }
        if !copies.is_empty() || !moves.is_empty() {
            list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
        }
        let own = &self.pipelines.own;
        // Moved groups' previous transforms, before the scatter writes entries over them.
        for r in &shifts {
            let ptr = window.put_root(device, r)?;
            list.dispatch(
                self.pipelines.get(own.shift_group),
                ptr,
                thread_grid(r.count),
            );
        }
        if !shifts.is_empty() {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        let scatter_pipeline = self.pipelines.get(own.scatter);
        self.scatter = scatter(device, window, &mut list, scatter_pipeline, records)?;
        if !stills.is_empty() {
            let scattered = Stages::COMPUTE | Stages::TRANSFER;
            list.barrier(scattered, Stages::TRANSFER, Hazards::empty());
            for &(dst, src, bytes) in &stills {
                list.copy(dst, src, bytes);
            }
        }
        list.end_pass();
        drop(upload);
        list.barrier(
            Stages::COMPUTE | Stages::TRANSFER,
            Stages::ALL,
            Hazards::empty(),
        );
        if !rebased.is_empty() {
            list.begin_pass("rebase", false);
            // A scene without lights has none to move.
            for &(root, lights) in rebased.iter().filter(|r| r.1 > 0) {
                let r = world_kernel::Root {
                    scene: root,
                    _pad0: 0,
                    _pad1: 0,
                };
                let ptr = window.put_root(device, &r)?;
                let p = self.pipelines.get(own.rebase);
                list.dispatch(p, ptr, [lights.div_ceil(64), 1, 1]);
            }
            list.end_pass();
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        }
        if airs.iter().any(|(air, _)| air.cell_count() > 0) {
            list.begin_pass("gusts", false);
            for (air, r) in airs.iter().filter(|(air, _)| air.cell_count() > 0) {
                let ptr = window.put_root(device, r)?;
                let p = self.pipelines.get(own.carry_gusts);
                list.dispatch(p, ptr, thread_grid(air.cell_count()));
            }
            list.end_pass();
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        }
        let pages = orr_gpu::zone!("instance pages");
        let mut expansions = Vec::new();
        let mut entry_jobs = Vec::new();
        for &id in &self.listed {
            let scene = core.scene(id)?;
            let root = scene.tables.root.gpu();
            let mut cpu = scene.cpu.lock().unwrap();
            let cpu = &mut *cpu;
            let update = cpu.update.as_mut().expect("the scene's update is open");
            for (index, p) in cpu.pages.iter().enumerate() {
                if p.expanded {
                    continue;
                }
                let records = page_records(&cpu.groups, p);
                if records == 0 || p.waits {
                    continue;
                }
                update.pages.push(index as u32);
                expansions.push(instance_page::PageExpandRoot {
                    scene: root,
                    // SAFETY: the records stay resident through this frame: their eviction is
                    // written at step 1 before the event that hides them.
                    records: unsafe { GpuPtr::from_address(GpuAddress(records)) },
                    prototypes: p.prototypes.gpu().cast(),
                    first_slot: p.range.first,
                    count: p.range.count,
                    prototype_count: p.prototype_count,
                    exact_rows: p.exact_rows,
                    _pad: 0,
                });
            }
            if !cpu.entry_jobs.is_empty() {
                let first: Vec<u32> = cpu.entry_jobs.iter().map(|r| r.first).collect();
                let ends: Vec<u32> = (cpu.entry_jobs.iter())
                    .scan(0, |end, r| {
                        *end += r.count;
                        Some(*end)
                    })
                    .collect();
                entry_jobs.push(emissive::Root {
                    scene: root,
                    jobs: window.put_slice(device, &first)?,
                    job_ends: window.put_slice(device, &ends)?,
                    job_count: ends.len() as u32,
                    job_threads: ends[ends.len() - 1],
                    block_layout: GpuPtr::NULL,
                    blocks: GpuPtr::NULL,
                });
            }
        }
        let mut motions = Vec::new();
        for &id in &self.listed {
            let scene = core.scene(id)?;
            let cpu = &mut *scene.cpu.lock().unwrap();
            for m in &mut cpu.page_motions {
                let records = cpu.groups[m.records.0 as usize]
                    .as_ref()
                    .and_then(|g| g.page.as_ref())
                    .map_or_default(|g| g.records);
                let page = core.mounts.page(m.page);
                let row_size = size_of::<orr_pack::instance::MotionRow>() as u64;
                // The address of interval `k`'s rows, 0 while its window is not resident.
                let row_at = |k: u32| {
                    let p = page.filter(|_| records != 0)?;
                    let per_window = p.info.header.motion_window;
                    let at = *p.windows.get((k / per_window) as usize)?;
                    let k = u64::from(k % per_window);
                    (at != 0).then(|| at + k * u64::from(m.count) * row_size)
                };
                let (k, dt) = orr_pack::instance::motion_interval(&m.times, m.time);
                let now = (k as u32, dt);
                if row_at(now.0).is_some() {
                    m.held = Some(now);
                }
                let (rows, dt) = match m.held.and_then(|h| Some((row_at(h.0)?, h.1))) {
                    // SAFETY: an evicted window stays alive through this frame, as records do for
                    // the expansions above.
                    Some((at, dt)) => (unsafe { GpuPtr::from_address(GpuAddress(at)) }, dt),
                    None => (GpuPtr::NULL, 0.0),
                };
                let dt = orr_pack::instance::motion_dt(dt);
                motions.push(page_motion::PageMotionRoot {
                    scene: scene.tables.root.gpu(),
                    rows,
                    left0: m.left[0],
                    left1: m.left[1],
                    left2: m.left[2],
                    right0: m.right[0],
                    right1: m.right[1],
                    right2: m.right[2],
                    group: m.group.0,
                    count: m.count,
                    dt: dt[0],
                    dt_lo: dt[1],
                });
            }
        }
        if !expansions.is_empty() || !motions.is_empty() || !entry_jobs.is_empty() {
            list.begin_pass("instance pages", false);
            for r in &entry_jobs {
                let ptr = window.put_root(device, r)?;
                let p = self.pipelines.get(own.emissive_entries);
                list.dispatch(p, ptr, thread_grid(r.job_threads));
            }
            for r in &expansions {
                let ptr = window.put_root(device, r)?;
                let p = self.pipelines.get(own.expand_page);
                list.dispatch(p, ptr, thread_grid(r.count));
            }
            for r in &motions {
                let ptr = window.put_root(device, r)?;
                let p = self.pipelines.get(own.page_motion);
                list.dispatch(p, ptr, thread_grid(r.count));
            }
            list.end_pass();
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        }
        drop(pages);
        core.mounts.record_edit_history(&mut list);
        for &(scene, root, batches, ref foci, light_tables, features, views) in &roots {
            let entries = core.scene(scene)?;
            let mut sc = SceneCompute {
                cmd: &mut list,
                scene,
                root,
                batches,
                time: self.time,
                foci,
                light_tables,
                features,
                views,
                device,
                window,
                pipelines: self.pipelines,
                entries,
            };
            let consumer = orr_gpu::zone!("scene compute");
            compute(&mut sc);
            drop(consumer);
            list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        }
        let edits = orr_gpu::zone!("edits and producers");
        core.mounts.record_edits(device, window, &mut list)?;
        let views: Vec<_> = roots.iter().map(|r| (r.0, r.6)).collect();
        record_producers(
            device,
            core,
            &views,
            window,
            &mut list,
            self.pipelines,
            self.id,
        )?;
        drop(edits);
        let animate = orr_gpu::zone!("animate and skin");
        list.begin_pass("animate", false);
        let mut animated = Vec::with_capacity(roots.len());
        for &(id, root, .., (views, view_count)) in &roots {
            let (slots, zones, runs, room, open) = {
                let cpu = &mut *core.scene(id)?.cpu.lock().unwrap();
                let held = cpu.cuts.as_ref().expect("made with the root").blocks();
                let open = cpu.awake.open(self.id, held, cpu.most_room());
                let room = cpu.awake.most().min(held);
                let ptlas = &cpu.ptlas;
                let (zones, runs) = (ptlas.has_zones(), ptlas.holds_runs());
                (ptlas.high_water, zones, runs, room, open)
            };
            if slots == 0 {
                continue;
            }
            let r = |last| animation::AnimationRoot {
                scene: root,
                views,
                slots,
                view_count,
                last,
                room,
                open,
                most: most_room(slots),
                _pad1: 0,
            };
            animated.push(Animated {
                root: window.put_root(device, &r(0))?,
                last: window.put_root(device, &r(1))?,
                blocks: thread_grid(slots.div_ceil(SLOT_BLOCK)),
                awake: core.scene(id)?.tables.awake(),
                zones,
                runs,
            });
        }
        // Page aggregates, which are always walked, decide before the decision wakes the blocks of
        // their copies and those read it.
        for a in &animated {
            list.dispatch(self.pipelines.get(own.awake_blocks), a.root, a.blocks);
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        for a in &animated {
            list.dispatch(self.pipelines.get(own.size_blocks), a.root, [1, 1, 1]);
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        for a in &animated {
            list.dispatch_indirect(self.pipelines.get(own.aggregates), a.root, a.awake);
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        for a in &animated {
            list.dispatch(self.pipelines.get(own.wake_blocks), a.root, a.blocks);
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        for a in &animated {
            list.dispatch(self.pipelines.get(own.size_blocks), a.last, [1, 1, 1]);
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        for a in &animated {
            let animate = if a.zones {
                own.animate
            } else {
                own.animate_zoneless
            };
            list.dispatch_indirect(self.pipelines.get(animate), a.root, a.awake);
        }
        if animated.iter().any(|a| a.runs) {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            for a in animated.iter().filter(|a| a.runs) {
                let recycle = self.pipelines.get(own.recycle_run_states);
                list.dispatch(recycle, a.root, [1, 1, 1]);
            }
        }
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        for &(id, .., views) in &roots {
            let scene = core.scene(id)?;
            let cpu = &mut *scene.cpu.lock().unwrap();
            let inputs = core.cut_inputs(&scene.tables, cpu.ptlas.high_water, views, self.id);
            let all = cpu.expects_all();
            let Some(skin) = &mut cpu.skin_frame else {
                continue;
            };
            skin.record(
                device,
                window,
                &mut list,
                self.pipelines,
                &core.skin,
                &inputs,
                cpu.skinned_high_water,
                all,
            )?;
        }
        drop(animate);
        let cuts = orr_gpu::zone!("cuts");
        for &(id, .., views) in &roots {
            let scene = core.scene(id)?;
            let cpu = &mut *scene.cpu.lock().unwrap();
            let inputs = core.cut_inputs(&scene.tables, cpu.ptlas.high_water, views, self.id);
            let cuts = cpu.cuts.as_mut().expect("made with the root");
            cuts.record(
                device,
                window,
                &mut list,
                self.pipelines,
                &core.cuts,
                &inputs,
            )?;
        }
        drop(cuts);
        if !traced.is_empty() {
            let _zone = orr_gpu::zone!("ptlas");
            let proxies = traced.iter().any(|&(id, _)| {
                core.scene(id)
                    .is_ok_and(|s| s.cpu.lock().unwrap().ptlas.has_proxy_work())
            });
            if proxies && core.proxy_blas.is_none() {
                core.proxy_blas = Some(ProxyBlas::new(device)?);
            }
            let proxy_blas = core
                .proxy_blas
                .as_ref()
                .map_or(GpuAddress(0), |b| b.record(&mut list));
            let mut scratch = core.ptlas_scratch.lock().unwrap();
            let need = traced
                .iter()
                .filter_map(|&(id, _)| core.scene(id).ok())
                .map(|s| s.cpu.lock().unwrap().ptlas.scratch_bytes(device))
                .max()
                .unwrap_or(0);
            if scratch.as_ref().is_none_or(|a| a.size() < need) {
                *scratch = Some(device.gpu_malloc::<u8>(
                    MemoryKind::DeviceLocal,
                    need.max(256),
                    "PTLAS scratch",
                )?);
            }
            let scratch = scratch.as_ref().expect("made above").gpu().address();
            for &(id, rebased) in &traced {
                let scene = core.scene(id)?;
                let cpu = &mut *scene.cpu.lock().unwrap();
                let inputs = FrameInputs {
                    scene: scene.tables.root.gpu(),
                    awake: scene.tables.awake(),
                    pending: cpu.cuts.as_ref().expect("made with the root").pending(),
                    origin_cell: cpu.origin_cell,
                    cell_log2: core.cell_log2,
                    rebased,
                    producers: scene.tables.producers.capacity(),
                    budget: core.budgets.ptlas_rebuilt,
                    masked: cpu.hides_sections(),
                    proxy_blas,
                    frame: self.id,
                };
                let kernels = &core.ptlas;
                cpu.ptlas.record(
                    device,
                    window,
                    &mut list,
                    self.pipelines,
                    kernels,
                    &inputs,
                    scratch,
                )?;
            }
        }
        self.traced = traced.iter().map(|&(id, _)| id).collect();
        if !roots.is_empty() {
            // The PTLAS kernels write the cuts this pass reads.
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            let _zone = orr_gpu::zone!("emissive");
            list.begin_pass("emissive", false);
            let mut producers = Vec::new();
            for &(id, scene, _, _, tables, ..) in &roots {
                let mut r = emissive::Root {
                    scene,
                    jobs: GpuPtr::NULL,
                    job_ends: GpuPtr::NULL,
                    job_count: 0,
                    job_threads: 0,
                    block_layout: GpuPtr::NULL,
                    blocks: GpuPtr::NULL,
                };
                let mut groups = None;
                if tables.producers > 0 {
                    let held = core.scene(id)?;
                    let cpu = &mut *held.cpu.lock().unwrap();
                    let (producers, clusters) = (tables.producers, tables.producer_clusters);
                    if !cpu.emissive_blocks.holds(producers, clusters) {
                        cpu.emissive_blocks = ClusterBlocks::new(
                            device,
                            producers,
                            clusters,
                            "emissive cluster blocks",
                        )?;
                    }
                    r.block_layout = cpu.emissive_blocks.layout();
                    r.blocks = cpu.emissive_blocks.records();
                    groups = Some(cpu.emissive_blocks.groups());
                }
                let ptr = window.put_root(device, &r)?;
                if let Some(groups) = groups {
                    list.dispatch(self.pipelines.get(own.emissive_layout), ptr, [1, 1, 1]);
                    producers.push((ptr, groups, tables.producers));
                }
                if tables.entries > 0 {
                    let groups = thread_grid(tables.entries);
                    let p = self.pipelines.get(own.emissive_instances);
                    list.dispatch(p, ptr, groups);
                }
            }
            // Each scene's layout before its blocks, and its blocks before their sums.
            if !producers.is_empty() {
                list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
                for &(ptr, groups, _) in &producers {
                    list.dispatch_indirect(self.pipelines.get(own.emissive_blocks), ptr, groups);
                }
                list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
                for &(ptr, _, n) in &producers {
                    let p = self.pipelines.get(own.emissive_producers);
                    list.dispatch(p, ptr, dispatch_grid(n));
                }
            }
            list.end_pass();
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        }
        self.list = Some(list);
        self.overlap_output()?;
        self.step("update_scenes");
        Ok(())
    }

    /// While the previous frame's output list may still run on the Compute queue, submits
    /// the scene update so it overlaps that work, and has the rest of the frame's render
    /// work, which overwrites the targets the output passes read, wait for it. Where either
    /// frame is timed exactly, the scene update waits too.
    fn overlap_output(&mut self) -> Result<()> {
        let Some(previous) = self.core.output.filter(|p| !self.device.is_complete(*p)) else {
            return Ok(());
        };
        self.after_output = Some(previous);
        if self.core.exact_timing || self.core.exact_output {
            self.exclusive = true;
            return Ok(());
        }
        let _zone = orr_gpu::zone!("submit scene update");
        self.submit_so_far(Vec::new())?;
        Ok(())
    }

    /// Submits the render work recorded so far to run beside the previous frame's output list,
    /// and has what follows wait for that list. Call it where a view [`Self::traced_view`] made
    /// to overlap comes to write what that list reads. Does nothing where the list has completed
    /// or work recorded since the scene update must wait for it.
    pub fn overlap_views(&mut self) -> Result<()> {
        if self.exclusive || self.after_output.is_none() {
            return Ok(());
        }
        let _zone = orr_gpu::zone!("submit overlapping views");
        let copies = std::mem::take(&mut self.copies);
        self.submit_so_far(copies)?;
        self.exclusive = true;
        Ok(())
    }

    /// Submits the render work recorded so far, after `waits`, and begins a list for the rest.
    fn submit_so_far(&mut self, waits: Vec<TimelinePoint>) -> Result<()> {
        self.submit_render(waits)?;
        let render = self.device.queue(QueueKind::Render).expect("render queue");
        self.list = Some(frame_list(render, self.core.exact_timing)?);
        Ok(())
    }

    /// Submits the frame's render list after `waits` and the loading work it reads.
    fn submit_render(&mut self, mut waits: Vec<TimelinePoint>) -> Result<TimelinePoint> {
        let render = self.device.queue(QueueKind::Render).expect("render queue");
        let list = self.list.take().expect("frame list");
        waits.extend(&self.core.loading);
        let point = render.submit(vec![list], &waits)?;
        // The frame's first submit closes the window.
        if !self.core.window_open {
            self.core.last_in_flight().points.push(point);
        } else {
            let traced = std::mem::take(&mut self.traced);
            self.core.submitted(self.id, point, &self.listed, traced);
        }
        Ok(point)
    }

    /// Whether [`Self::output_list`] may run beside the paths of the next frame's view, as it may on
    /// a device with a Compute queue and
    /// [`Caps::occupancy_priority`](orr_gpu::Caps::occupancy_priority). Every view's radiance is
    /// then stored at the pre-exposure the render two before it left
    /// ([`exposure_slot`](crate::view::ViewConstants::exposure_slot)).
    pub fn output_overlaps_paths(&self) -> bool {
        overlaps_paths(self.device)
    }

    fn ensure_updated(&mut self) -> Result<()> {
        if !self.updated {
            self.update_scenes(&mut |_| {})?;
        }
        Ok(())
    }

    /// The frame's command list on the Render queue, for the steps after
    /// [`update_scenes`](Frame::update_scenes) (views, lighting, UI); runs
    /// [`update_scenes`](Frame::update_scenes) first when the consumer did not. What is recorded
    /// into it runs after the previous frame's [`Frame::output_list`].
    pub fn list(&mut self) -> Result<&mut CommandList<'a>> {
        self.ensure_updated()?;
        self.exclusive = true;
        Ok(self.list.as_mut().expect("frame list"))
    }

    /// The list for ray reconstruction and the output passes after it: compute work only.
    /// On a device with a Compute queue it records there and runs after everything in
    /// [`Frame::list`], whatever the recording order, overlapping the next frame's
    /// [`update_scenes`](Frame::update_scenes) and, where [`Self::output_overlaps_paths`] and
    /// [`Self::traced_view`] made its first view to overlap, that view's paths; without one it is
    /// [`Frame::list`].
    pub fn output_list(&mut self) -> Result<&mut CommandList<'a>> {
        self.ensure_updated()?;
        let Some(compute) = self.device.queue(QueueKind::Compute) else {
            return Ok(self.list.as_mut().expect("frame list"));
        };
        if self.output.is_none() {
            self.output = Some(frame_list(compute, self.core.exact_timing)?);
        }
        Ok(self.output.as_mut().expect("output list"))
    }

    /// Whether the frame has recorded into an output list of its own on the Compute queue.
    pub fn has_output_list(&self) -> bool {
        self.output.is_some()
    }

    /// Starts the exposure state of view `history` over at `start`, in every slot. Call it
    /// before the view's [`Self::raster_view`] of this frame, which then reads it. `start`
    /// replaces [`prev_pre_exposure`](ExposureState::prev_pre_exposure) too, so a history in
    /// pre-exposed units cannot rescale across the restart and has to start over on the same frame.
    pub fn restart_exposure(&mut self, history: ViewHistoryId, start: ExposureState) -> Result<()> {
        self.ensure_updated()?;
        self.exclusive = true;
        let history = self
            .core
            .histories
            .get(history.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::UnknownViewHistory(history))?;
        let window = &self.core.windows[self.core.window];
        let source = window.put(self.device, &[start; EXPOSURE_SLOTS as usize])?;
        let list = self.list.as_mut().expect("frame list");
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        list.copy(
            history.exposure.gpu().cast(),
            source.cast(),
            history.exposure.size(),
        );
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        Ok(())
    }

    /// Step 4, the raster half of a view: writes its `ViewConstants`, culls and rasters the
    /// scene into the visibility buffer, resolves the G-buffer, depth, motion and HZB, and
    /// moves its history on. Lays out the view's arena with the raster's transient targets
    /// alone and enters [`ViewStep::Raster`].
    pub fn raster_view(&mut self, view: &ViewDesc) -> Result<RasterView> {
        self.raster_view_with(view, &[], None)
    }

    /// The entry of `scene`'s producer table that producer `id` holds while it is set, as
    /// [`SceneWriter::producer_entry`] gives it.
    pub fn producer_entry(&self, scene: SceneId, id: ProducerId) -> Result<Option<u32>> {
        Ok(self.core.scene(scene)?.producer_entry(id))
    }

    /// Says that an allocation made for the frame beside the scenes' own found no device
    /// memory with `e`, as one of a scene's lighting does: the mesh and texture budgets then
    /// make room where they govern its kind, as they do for the scenes' own.
    pub fn out_of_memory(&mut self, e: &orr_gpu::Error) {
        self.core.mounts.streaming.device_out_of_memory(e);
    }

    /// `scene`'s hit table for ray tracing pipeline `pipeline`, its records naming `groups`, as
    /// [`HitTableWriter::table`] writes it into the frame's list. Runs
    /// [`update_scenes`](Frame::update_scenes) first when the consumer did not. Fails with
    /// [`Error::NotListed`] for a scene the frame does not list.
    pub fn hit_table(
        &mut self,
        scene: SceneId,
        pipeline: &RayPipeline,
        groups: &HitGroups,
    ) -> Result<HitTable> {
        let (list, hits) = self.list_and_hits(scene)?;
        hits.table(list, pipeline, groups)
    }

    /// The frame's command list, and what writes `scene`'s hit tables into it for the
    /// pipelines its paths come to trace through. Runs [`update_scenes`](Frame::update_scenes)
    /// first when the consumer did not. Fails with [`Error::NotListed`] for a scene the frame does
    /// not list, whose root and run layout this frame does not write.
    pub fn list_and_hits(
        &mut self,
        scene: SceneId,
    ) -> Result<(&mut CommandList<'a>, HitTableWriter<'_>)> {
        self.ensure_updated()?;
        let Self {
            device,
            pipelines,
            core,
            id,
            listed,
            list,
            ..
        } = self;
        let hits = HitTableWriter::new(
            device,
            pipelines,
            &core.scenes,
            &core.windows[core.window],
            &core.materials,
            *id,
            listed,
            scene,
        )?;
        Ok((list.as_mut().expect("frame list"), hits))
    }

    /// [`Self::list_and_arena`] of view `history`, and what writes the hit tables of `scene`,
    /// the view's, into the list ([`Self::list_and_hits`]).
    pub fn list_arena_and_hits(
        &mut self,
        history: ViewHistoryId,
        scene: SceneId,
    ) -> Result<(&mut CommandList<'a>, &mut ViewArena, HitTableWriter<'_>)> {
        self.ensure_updated()?;
        let Self {
            device,
            pipelines,
            core,
            id,
            listed,
            list,
            ..
        } = self;
        let core: &mut Core = core;
        let arena = &mut core
            .histories
            .get_mut(history.0 as usize)
            .and_then(Option::as_mut)
            .ok_or(Error::UnknownViewHistory(history))?
            .arena;
        let hits = HitTableWriter::new(
            device,
            pipelines,
            &core.scenes,
            &core.windows[core.window],
            &core.materials,
            *id,
            listed,
            scene,
        )?;
        Ok((list.as_mut().expect("frame list"), arena, hits))
    }

    /// What `scene` may hold now: [`RasterView::features`] before the view is rastered.
    pub fn scene_features(&self, scene: SceneId) -> Result<SceneFeatures> {
        let cpu = &mut *self.core.scene(scene)?.cpu.lock().unwrap();
        Ok(self.core.scene_features(cpu, self.kernels.environment))
    }

    /// [`Self::raster_view`], with `requests`, the transient targets of the passes that
    /// follow it, laid out in the view's arena beside the raster's, and with `opaque`
    /// drawing the scene's drawn producer entries in each pass of the raster.
    pub fn raster_view_with(
        &mut self,
        view: &ViewDesc,
        requests: &[ArenaRequest],
        opaque: Option<&mut OpaqueHook<'_>>,
    ) -> Result<RasterView> {
        self.view_with(view, requests, opaque, ViewKind::Drawn)
    }

    /// [`Self::raster_view_with`] of a view that sees by its camera rays: they trace the
    /// scene's ray tracing geometry in place of the cull and the raster, and everything after,
    /// `opaque` among it, takes what they find as it takes a raster.
    ///
    /// With `overlaps`, the view's output passes read nothing it writes before
    /// [`ViewStep::Guides`] but arena targets, and [`Self::overlap_views`] follows its last step
    /// before that one: where [`Self::output_overlaps_paths`], those steps may run beside the output
    /// passes of the frame before. They wait for those passes in a frame that made a view or took
    /// [`Self::list`] before. The view holds a second copy of the arena targets that ray
    /// reconstruction reads, and its targets share less memory.
    pub fn traced_view(
        &mut self,
        view: &ViewDesc,
        requests: &[ArenaRequest],
        opaque: Option<&mut OpaqueHook<'_>>,
        overlaps: bool,
    ) -> Result<RasterView> {
        self.view_with(view, requests, opaque, ViewKind::Traced { overlaps })
    }

    /// The raster candidate cut of scene `id` and the items it holds at most, recorded here unless
    /// a view has drawn the scene in this frame before.
    fn draw_candidates(&mut self, id: SceneId) -> Result<(GpuPtr<ClusterWork>, u32)> {
        let device = self.device;
        let core = &mut *self.core;
        let scene = core.scene(id)?;
        let mut held = scene.cpu.lock().unwrap();
        let cpu = &mut *held;
        let cuts = cpu.cuts.as_mut().expect("an updated scene has cut tables");
        if cuts.drawn(self.id) {
            return Ok(cuts.candidates());
        }
        let short = match cuts.fit_raster(device, self.id, response_period(core.fif)) {
            // The cut keeps the size it has while the streaming budgets make room.
            Err(e) if e.is_out_of_memory() => Some(e),
            r => r.map(|()| None)?,
        };
        let window = &core.windows[core.window];
        retain_seen(&core.histories, id, &mut cpu.seen_by, self.id);
        let views = seen_views(
            device,
            &core.histories,
            window,
            id,
            &cpu.seen_by,
            &[],
            self.id,
        )?;
        let slots = cpu.ptlas.high_water;
        let inputs = core.cut_inputs(&scene.tables, slots, views, self.id);
        let list = self.list.as_mut().expect("frame list");
        cuts.draw(device, window, list, self.pipelines, &core.cuts, &inputs)?;
        let candidates = cuts.candidates();
        drop(held);
        if let Some(e) = short {
            core.mounts.streaming.out_of_memory(&e);
        }
        Ok(candidates)
    }

    fn view_with(
        &mut self,
        view: &ViewDesc,
        requests: &[ArenaRequest],
        opaque: Option<&mut OpaqueHook<'_>>,
        kind: ViewKind,
    ) -> Result<RasterView> {
        let rendered = self.render(view, requests, opaque, kind);
        if rendered.is_err() {
            self.lose_view(view.history);
        }
        rendered
    }

    /// Takes back this frame's renders of view `id`, one of which failed: its next render starts
    /// over, at the exposure it had.
    #[doc(hidden)]
    pub fn lose_view(&mut self, id: ViewHistoryId) {
        let history = self.core.histories.get_mut(id.0 as usize);
        if let Some(history) = history.and_then(Option::as_mut) {
            history.lost(self.id, true);
        }
    }

    fn render(
        &mut self,
        view: &ViewDesc,
        requests: &[ArenaRequest],
        opaque: Option<&mut OpaqueHook<'_>>,
        kind: ViewKind,
    ) -> Result<RasterView> {
        self.ensure_updated()?;
        let traced = matches!(kind, ViewKind::Traced { .. });
        let overlaps =
            overlaps_paths(self.device) && matches!(kind, ViewKind::Traced { overlaps: true });
        self.exclusive |= !overlaps;
        let _zone = orr_gpu::zone!("raster_view");
        if !self.listed.contains(&view.scene) {
            return Err(Error::NotListed(view.scene));
        }
        view.projection.check()?;
        let candidates = if traced {
            (GpuPtr::NULL, 0)
        } else {
            self.draw_candidates(view.scene)?
        };
        let device = self.device;
        let core = &mut *self.core;
        let scene = core.scene(view.scene)?;
        let (origin, focus) = {
            let cpu = scene.cpu.lock().unwrap();
            let first = cpu.foci.first().map(|f| f.position);
            (cpu.origin_cell, first.unwrap_or(view.position))
        };
        let root = scene.tables.root.gpu();
        let awake = scene.tables.awake();
        let sky_stats = scene.tables.sky_stats.gpu().offset(self.clock % 2);
        let focus = WorldPos::new(focus, core.cell_log2)
            .relative_to(
                WorldPos {
                    cell: origin,
                    offset: Vec3::ZERO,
                },
                core.cell_log2,
            )
            .to_array();
        let (slots, slot_capacity, smoke, features, light_tables, [producers, particles], sized) = {
            let cpu = &mut *scene.cpu.lock().unwrap();
            cpu.keeps_before |= asks_for_turns(requests);
            let features = core.scene_features(cpu, self.kernels.environment);
            let smoke = features.contains(SceneFeatures::SMOKE);
            let mut producers = [Vec::new(), Vec::new()];
            for (entry, p) in (0..).zip(&cpu.producers) {
                // Camera rays find the clusters of the other entries themselves.
                if let Some(p) = p
                    && p.raster_clusters > 0
                    && (p.particle || !traced)
                {
                    producers[usize::from(p.particle)].push((entry, p.raster_clusters));
                }
            }
            (
                cpu.ptlas.high_water,
                cpu.slot_capacity(),
                smoke,
                features,
                scene.light_tables(cpu),
                producers,
                cpu.sized.expect("an updated scene has sized its lists"),
            )
        };
        let sizes = TargetSizes {
            extent: view.render_extent.to_array(),
            extended: features.contains(SceneFeatures::EXTENDED),
            bins: core.raster.bins,
        };
        let may = features.surface_may();
        core.raster.ask(
            device,
            self.pipelines,
            self.jobs,
            may,
            traced,
            core.wait_resolves,
        );
        let run = core.raster.resolve_run(self.pipelines, may);
        let rays = traced.then(|| core.raster.camera_rays(self.pipelines, may));
        let preprocess = match run.preprocess_layout(core.raster.bins)? {
            Some(layout) => {
                let memory = core.preprocess.allocate(device, layout);
                if let Err(e) = &memory {
                    core.mounts.streaming.out_of_memory(e);
                }
                Some(memory?)
            }
            None => None,
        };
        let history = core
            .histories
            .get_mut(view.history.0 as usize)
            .and_then(Option::as_mut)
            .ok_or(Error::UnknownViewHistory(view.history))?;
        history.begin_render(self.id);
        let constants = view_constants(
            view,
            history,
            origin,
            core.cell_log2,
            self.id,
            self.time.delta,
            opaque.is_some(),
        );
        let exposure = constants.exposure.offset(constants.exposure_slot.into());
        let window = &core.windows[core.window];
        let list = self.list.as_mut().expect("frame list");
        let mut all = ViewTargets::requests(&sizes);
        all.extend_from_slice(requests);
        // The output passes of a render laid out otherwise, before a frame that ended with this
        // layout, may read the depth and motion targets, which the view keeps across layouts.
        if history.arena.layout(&all, overlaps, list)? {
            history.laid_out = self.id;
        }
        self.exclusive |= history.laid_out > core.ended_frame;
        self.copies.extend(history.arena.copies_read());
        let produced = producers
            .iter()
            .chain(&particles)
            .map(|&(_, n)| u64::from(n))
            .sum();
        let pixels = u64::from(view.render_extent.x) * u64::from(view.render_extent.y);
        // A traced view's pixels each name a visible cluster of their own, which no list holds.
        let own = if traced { pixels as u32 } else { 0 };
        history.listed.floor(if traced {
            u32::try_from(produced).unwrap_or(u32::MAX)
        } else {
            sized.1.visible(&sized.0, produced, pixels)
        });
        let listed = history.listed.wanted();
        let want = ListSizes {
            visible_clusters: own + listed,
            listed,
            // The second culling pass takes at most one work item per candidate item.
            work: candidates.1,
        };
        let mut short = None;
        if history.lists.is_none() {
            // Lists of nothing where the device lacks the memory: the resize below says so and
            // tries again.
            let made = match ViewLists::new(device, want) {
                Err(e) if e.is_out_of_memory() => {
                    let none = ListSizes {
                        visible_clusters: 0,
                        listed: 0,
                        work: 0,
                    };
                    ViewLists::new(device, none)?
                }
                made => made?,
            };
            history.lists = Some(made);
        }
        let lists = history.lists.as_mut().expect("lists made above");
        if lists.sizes() != want && self.id >= history.lists_retry {
            match lists.resize(device, want) {
                Ok(()) => {}
                // The view keeps the lists it has while the streaming budgets make room.
                Err(e) if e.is_out_of_memory() => {
                    history.lists_retry = self.id + response_period(core.fif);
                    short = Some(e);
                }
                Err(e) => return Err(e),
            }
        }
        history.listed.set(lists.sizes().listed);
        history.arena.enter(ViewStep::Raster, list);
        match &mut history.targets {
            Some(t) if t.sizes == sizes => t.bind(&history.arena),
            t => {
                let new = ViewTargets::new(device, sizes, &history.arena, list)?;
                *t = Some(new);
                // They hold no render before this one to go back to.
                if let Some(r) = &mut history.rendering {
                    r.hzb_view = None;
                }
            }
        }
        let lists = history.lists.as_ref().expect("lists made above");
        let targets = history.targets.as_mut().expect("view targets");
        targets.follow_slots(device, if traced { 0 } else { slot_capacity }, self.id)?;
        let hzb_view = (view.scene, view.output_extent.to_array());
        let occlusion = targets.hzb_view.replace(hzb_view) == Some(hzb_view) && !view.camera_cut;
        let targets = &*targets;
        let seen = constants;
        let constants = window.put(device, &constants)?;
        let record = orr_gpu::zone!("record raster");
        let draws = raster::record(
            device,
            &core.raster,
            self.pipelines,
            run,
            window,
            list,
            targets,
            lists,
            root,
            slots,
            awake,
            candidates,
            &producers,
            &particles,
            features,
            constants,
            core.software_raster_pixels,
            occlusion,
            preprocess,
            opaque,
            rays,
        )?;
        drop(record);
        let raster = draws[0];
        let slot = history.rendered.slot(self.id);
        let wanted = history.readback.gpu().offset(slot as u64);
        list.copy(wanted.cast(), targets.counts().cast(), 4);
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        history.owned[slot] = own;
        history.rendered.set(self.id);
        let (gbuf_a, gbuf_b, gbuf_x, gbuf_y) = targets.gbuffer_textures();
        let out = RasterView {
            view: constants,
            scene: root,
            gbuffer: raster.cast(),
            targets: targets.gbuffer(lists, traced),
            depth: Arc::clone(&targets.depth.texture),
            motion: Arc::clone(&targets.motion.texture),
            gbuf_a,
            gbuf_b,
            gbuf_x,
            gbuf_y,
            hzb: Arc::clone(&targets.hzb.texture),
            counts: targets.counts(),
            raster,
            smoke_args: smoke.then(|| targets.smoke_args()),
            features,
            history: view.history,
            sky_stats,
            exposure,
            focus,
            light_tables,
        };
        history.draws = draws;
        if let Some(e) = short {
            core.mounts.streaming.out_of_memory(&e);
        }
        let mut cpu = core.scene(view.scene)?.cpu.lock().unwrap();
        let last = crate::scene::LastView {
            history: view.history,
            frame: self.id,
            constants: seen,
        };
        // The views stay in the order of their last renders; a second render in one frame
        // keeps its place, its constants those of the render the HZB holds.
        cpu.begin_seen(self.id);
        let views = &mut cpu.seen_by;
        match views.iter().position(|s| s.history == view.history) {
            Some(i) if views[i].frame == self.id => views[i] = last,
            Some(i) => {
                views.remove(i);
                views.push(last);
            }
            None => views.push(last),
        }
        drop(cpu);
        self.step("raster_view");
        Ok(out)
    }

    /// Step 5's transparency point for a view [`raster_view`](Frame::raster_view) rendered this
    /// frame: enters [`ViewStep::Transparency`], runs `hook` to draw into the view's overlay (whose
    /// first render pass clears it to 0), and when the hook drew to the overlay composites it over
    /// `radiance` (RGBA16F or RGBA32F at the render extent, pre-exposed) in place. Returns the
    /// overlay and its sampled view when written, premultiplied with coverage in alpha, holding
    /// its contents through [`ViewStep::Transparency`]; returns `None` when nothing drew.
    pub fn transparency(
        &mut self,
        view: &RasterView,
        radiance: StorageImageIndex,
        hook: &mut dyn FnMut(&mut TransparencyPass<'_, '_>),
    ) -> Result<Option<(Arc<orr_gpu::Texture>, TextureIndex)>> {
        let (overlay, written) = self.transparency_point(view, Some(radiance), hook)?;
        Ok(written.then_some(overlay))
    }

    /// [`Self::transparency`] without the composite: the overlay, RGBA16F at the render extent,
    /// is for ray reconstruction to composite after denoising, and holds its contents through
    /// [`ViewStep::Exposure`]. Always returns an initialized overlay (clearing it if `hook` drew
    /// nothing) so reconstruction's input set stays steady across frames.
    pub fn transparency_overlay(
        &mut self,
        view: &RasterView,
        hook: &mut dyn FnMut(&mut TransparencyPass<'_, '_>),
    ) -> Result<(Arc<orr_gpu::Texture>, TextureIndex)> {
        let (overlay, _) = self.transparency_point(view, None, hook)?;
        Ok(overlay)
    }

    fn transparency_point(
        &mut self,
        view: &RasterView,
        radiance: Option<StorageImageIndex>,
        hook: &mut dyn FnMut(&mut TransparencyPass<'_, '_>),
    ) -> Result<((Arc<orr_gpu::Texture>, TextureIndex), bool)> {
        self.ensure_updated()?;
        let _zone = orr_gpu::zone!("transparency");
        let device = self.device;
        let composite = self.pipelines.get(self.pipelines.own.composite);
        let core = &mut *self.core;
        let window = &core.windows[core.window];
        let list = self.list.as_mut().expect("frame list");
        let history = core
            .histories
            .get_mut(view.history.0 as usize)
            .and_then(Option::as_mut)
            .filter(|h| h.targets.is_some())
            .ok_or(Error::UnknownViewHistory(view.history))?;
        history.arena.enter(ViewStep::Transparency, list);
        let targets = history.targets.as_ref().expect("view targets");
        let extent = targets.sizes.extent;
        let lists = history.lists.as_ref().expect("lists of the view's raster");
        let particle_draws = targets.particle_draws(lists, &history.draws);
        let depth = Arc::clone(&targets.depth.texture);
        let depth_index = targets.depth.sampled;
        let overlay = targets.overlay();
        let (overlay_texture, overlay_index) = (Arc::clone(overlay.texture()), overlay.sampled());
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        let consumer = orr_gpu::zone!("transparency hook");
        let mut pass = TransparencyPass {
            cmd: list,
            overlay: ClearTarget::new(&overlay_texture, ClearColor::Float([0.0; 4])),
            depth: &depth,
            depth_index,
            extent,
            view: view.view,
            scene: view.scene,
            raster: view.raster,
            particle_draws,
            device,
            window,
        };
        hook(&mut pass);
        drop(consumer);
        let written = pass.overlay.is_written();
        if radiance.is_none() {
            pass.overlay.clear(pass.cmd);
        }
        drop(pass);
        if let Some(radiance) = radiance {
            if written {
                list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
                let root = window.put_root(
                    device,
                    &CompositeRoot {
                        overlay: overlay_index,
                        radiance,
                        width: extent[0],
                        height: extent[1],
                    },
                )?;
                list.dispatch(
                    composite,
                    root,
                    [extent[0].div_ceil(8), extent[1].div_ceil(8), 1],
                );
                list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
            } else {
                list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
            }
        } else {
            list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        }
        self.step("transparency");
        Ok(((overlay_texture, overlay_index), written))
    }

    /// The frame's command list and the arena of view `history`, as its last
    /// [`raster_view_with`](Frame::raster_view_with) laid it out, for the passes of the view's
    /// render after its raster half: they enter their steps ([`ViewArena::enter`]) and take their
    /// targets from it.
    pub fn list_and_arena(
        &mut self,
        history: ViewHistoryId,
    ) -> Result<(&mut CommandList<'a>, &mut ViewArena)> {
        self.ensure_updated()?;
        let arena = &mut self
            .core
            .histories
            .get_mut(history.0 as usize)
            .and_then(Option::as_mut)
            .ok_or(Error::UnknownViewHistory(history))?
            .arena;
        Ok((self.list.as_mut().expect("frame list"), arena))
    }

    /// [`Self::list_and_arena`] with [`Frame::output_list`] in place of the frame's list, for
    /// the view's passes from ray reconstruction on.
    pub fn output_list_and_arena(
        &mut self,
        history: ViewHistoryId,
    ) -> Result<(&mut CommandList<'a>, &mut ViewArena)> {
        self.output_list()?;
        let arena = &mut self
            .core
            .histories
            .get_mut(history.0 as usize)
            .and_then(Option::as_mut)
            .ok_or(Error::UnknownViewHistory(history))?
            .arena;
        let list = match self.output.as_mut() {
            Some(output) => output,
            None => self.list.as_mut().expect("frame list"),
        };
        Ok((list, arena))
    }

    /// Step 6: submits the frame, its render work after `wait` and then its output list, and
    /// returns the point its work signals.
    pub fn end(mut self, wait: &[TimelinePoint]) -> Result<TimelinePoint> {
        let points = self.end_submits(wait)?;
        Ok(*points.last().expect("a frame submits"))
    }

    /// Whether [`Self::end_submits`] submitted all the frame's work, failed after it or not.
    #[doc(hidden)]
    pub fn ended(&self) -> bool {
        self.core.ended_frame == self.id
    }

    /// [`Frame::end`], returning every submit of the frame in order; the last completes
    /// after the others. Records and submits nothing after it.
    pub fn end_submits(&mut self, wait: &[TimelinePoint]) -> Result<Vec<TimelinePoint>> {
        self.ensure_updated()?;
        let _zone = orr_gpu::zone!("submit frame");
        let list = self.list.as_mut().expect("frame list");
        let core = &*self.core;
        for &id in &self.listed {
            let cpu = &*core.scene(id)?.cpu.lock().unwrap();
            let cuts = cpu.cuts.as_ref().expect("an updated scene has cut tables");
            cuts.record_feedback(list, self.pipelines, &core.cuts, self.id);
        }
        core.record_probe_requests(list, self.id);
        core.mounts.streaming.record_feedback(list, self.id);
        let mut waits = wait.to_vec();
        waits.extend(self.after_output);
        let mut last = self.submit_render(waits)?;
        for &id in &self.listed {
            let cpu = &mut *self.core.scene(id)?.cpu.lock().unwrap();
            let cuts = cpu.cuts.as_mut().expect("an updated scene has cut tables");
            cuts.fed_back();
        }
        if let Some(output) = self.output.take() {
            let compute = self
                .device
                .queue(QueueKind::Compute)
                .expect("compute queue");
            last = compute.submit(vec![output], &[last])?;
            self.core.last_in_flight().points.push(last);
            self.core.output = Some(last);
            self.core.exact_output = self.core.exact_timing;
            for h in self.core.histories.iter_mut().flatten() {
                h.output_submitted(self.id, last);
            }
        }
        self.marker(LatencyMarker::RenderSubmitEnd);
        self.step("end");
        let used = self.core.windows[self.core.window].used();
        orr_gpu::plot!("orr upload bytes", used as f64);
        self.core.high_water = self.core.high_water.max(used);
        let stats = FrameStats {
            frame: self.id,
            gpu: Vec::new(),
            cpu: std::mem::take(&mut self.cpu),
            upload_bytes: used,
            upload_high_water: self.core.high_water,
            scatter_records: self.scatter.records,
            scatter_words: self.scatter.words,
            scatter_dispatches: self.scatter.dispatches,
            scenes_updated: self.listed.len() as u32,
            rt: RtStats::default(),
            producers: ProducerStats::default(),
            cuts: CutStats::default(),
            skin: SkinStats::default(),
            tessellation: TessellationStats::default(),
            // `begin_frame` alone steps the scale, so it is the one this frame recorded at.
            detail: DetailStats {
                memory_scale: self.core.memory.scale(),
                visible_scale: self.core.detail_scales().0,
                hidden_scale: self.core.detail_scales().1,
                rt_scale: 1.0,
                ..DetailStats::default()
            },
        };
        let frame = self.core.last_in_flight();
        frame.stats = Some(stats);
        let points = frame.points.clone();
        self.core.ended_frame = self.id;
        // What fails from here on loses nothing the frame did ([`Self::ended`]).
        self.core.preprocess.end_frame(last)?;
        let render = self.device.queue(QueueKind::Render).expect("render queue");
        render.mark_frame_end(self.id)?;
        Ok(points)
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        if !self.ended() {
            if !self.updated {
                (self.core).finish_placements(self.device, &self.listed, &mut self.placements);
            }
            self.core.lost(self.id, self.clock);
        }
    }
}

/// A list of a frame on `queue`, whose writes wait for the queue's earlier work, from earlier
/// frames included, and whose passes are timed exactly when `exact`.
fn frame_list(queue: &orr_gpu::Queue, exact: bool) -> Result<CommandList<'_>> {
    let mut list = queue.command_list()?;
    list.set_exact_timing(exact);
    list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
    Ok(list)
}

/// Builds the producer entries that build this frame of the listed scenes, each with the
/// views its traversal tests, then sums each scene's producer figures and copies them back for
/// [`FrameStats::producers`].
fn record_producers(
    device: &Device,
    core: &Core,
    listed: &[(SceneId, (GpuPtr<SeenView>, u32))],
    window: &UploadWindow,
    list: &mut CommandList<'_>,
    pipelines: &Pipelines,
    frame: u64,
) -> Result<()> {
    let mut scenes = Vec::with_capacity(listed.len());
    for &(id, views) in listed {
        let scene = core.scene(id)?;
        scenes.push((views, scene, scene.cpu.lock().unwrap()));
    }
    let grooms: Vec<GroomRoot> = scenes
        .iter()
        .flat_map(|(_, scene, cpu)| {
            let entries = cpu.producers.iter().enumerate();
            entries.filter_map(|(i, p)| {
                let p = p.as_ref()?;
                let fresh = !p.updated;
                (fresh || p.update == ProducerUpdate::EveryFrame).then_some(())?;
                Some(GroomRoot {
                    scene: scene.tables.root.gpu(),
                    entry: i as u32,
                    fresh: fresh.into(),
                    motion: p.rest.now.gpu(),
                    ..p.groom?
                })
            })
        })
        .collect();
    if !grooms.is_empty() {
        groom::record(device, window, list, pipelines, &core.grooms, &grooms)?;
    }
    let mut tess_jobs = Vec::new();
    for &(views, scene, ref cpu) in &scenes {
        if !cpu.producers.iter().flatten().any(|p| p.tess.is_some()) {
            continue;
        }
        for (i, p) in cpu.producers.iter().enumerate() {
            let Some(tess) = p.as_ref().and_then(|p| p.tess) else {
                continue;
            };
            tess_jobs.push(tessellate::Job {
                scene: scene.tables.root.gpu(),
                entry: i as u32,
                tess,
                state: scene.tables.tess_state.entry(i as u32),
                views,
                subd: p.as_ref().and_then(|p| p.subd),
            });
        }
    }
    let jobs: Vec<Job<'_>> = scenes
        .iter()
        .flat_map(|(_, scene, cpu)| {
            cpu.producers
                .iter()
                .enumerate()
                .filter_map(|(i, p)| p.as_ref().map(|p| (i, p)))
                .filter(|(_, p)| p.due())
                .map(|(i, producer)| Job {
                    scene: scene.tables.root.gpu(),
                    entry: i as u32,
                    producer,
                })
        })
        .collect();
    if !tess_jobs.is_empty() || !jobs.is_empty() {
        // One scratch for the frame: a block replaced while this list records would be
        // freed before the list runs.
        let templates = if tess_jobs.is_empty() {
            0
        } else {
            core.patterns.scratch(device)
        };
        let need = producer::scratch_bytes(device, &jobs)
            .max(templates)
            .max(256);
        let mut held = core.producer_scratch.lock().unwrap();
        if held.as_ref().is_none_or(|a| a.size() < need) {
            *held =
                Some(device.gpu_malloc::<u8>(MemoryKind::DeviceLocal, need, "producer scratch")?);
        }
        let scratch = held.as_ref().expect("made above").gpu().address();
        tessellate::record(
            device,
            window,
            list,
            pipelines,
            &core.tess,
            &core.patterns,
            &tess_jobs,
            core.dice_pixels,
            scratch,
        )?;
        if !jobs.is_empty() {
            producer::record(
                device,
                window,
                list,
                pipelines,
                &core.producers,
                &jobs,
                scratch,
            )?;
        }
    }
    drop(jobs);
    let mut summed = Vec::new();
    let mut looked = Vec::new();
    for (views, scene, cpu) in &mut scenes {
        let entries = scene.tables.producers.capacity();
        if entries == 0 {
            continue;
        }
        let cpu = &mut **cpu;
        if cpu.producers.iter().flatten().any(Producer::posed_groom) {
            if cpu
                .grooms_seen
                .as_ref()
                .is_none_or(|s| s.entries() != entries)
            {
                cpu.grooms_seen = Some(groom::Seen::new(device, entries, core.fif)?);
            }
            let seen = cpu.grooms_seen.as_mut().expect("made above");
            looked.push((seen, scene.tables.root.gpu(), *views));
        }
        let readback = match &mut cpu.producer_readback {
            Some(readback) => readback,
            none => none.insert(Readback::new(device, core.fif)?),
        };
        summed.push((readback, scene.tables.root.gpu()));
    }
    if !summed.is_empty() {
        list.begin_pass("producer figures", false);
        for (readback, scene) in &summed {
            readback.sum(device, window, list, pipelines, &core.producers, *scene)?;
        }
        for (seen, scene, views) in &looked {
            let kernel = pipelines.get(core.grooms.look);
            seen.look(device, window, list, kernel, *scene, *views)?;
        }
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        for (readback, _) in summed {
            readback.copy(list, frame);
        }
        for (seen, ..) in looked {
            seen.copy(list, frame);
        }
    }
    list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
    Ok(())
}

/// A render of scene `id` as kernels of `frame` that test what it saw read it, from `seen`: its
/// constants and, while its history's HZB still holds that render, the HZB. None once the
/// history is gone.
fn seen_view(
    device: &Device,
    histories: &[Option<ViewHistory>],
    window: &UploadWindow,
    id: SceneId,
    seen: &crate::scene::LastView,
    expected: &[Expected],
    frame: u64,
) -> Result<Option<SeenView>> {
    let Some(history) = histories
        .get(seen.history.0 as usize)
        .and_then(Option::as_ref)
    else {
        return Ok(None);
    };
    let hzb = history.targets.as_ref().filter(|t| {
        t.hzb_view.is_some_and(|(scene, _)| scene == id) && t.sizes.extent == seen.constants.extent
    });
    let next = expected.iter().find(|e| e.history == seen.history);
    let next = next.map(|e| window.put(device, &e.camera)).transpose()?;
    Ok(Some(SeenView {
        view: window.put(device, &seen.constants)?,
        hzb: hzb.map_or_else(bytemuck::Zeroable::zeroed, ViewTargets::hzb),
        current: u32::from(seen.frame == frame),
        _pad: 0,
        next: next.unwrap_or(GpuPtr::NULL),
    }))
}

/// Drops from `seen` the renders of scene `id` by histories that are gone or have rendered another
/// scene since, and those older than the page hold: a view that renders the scene now and then
/// keeps its place between its renders.
fn retain_seen(
    histories: &[Option<ViewHistory>],
    id: SceneId,
    seen: &mut Vec<crate::scene::LastView>,
    frame: u64,
) {
    seen.retain(|s| {
        let Some(h) = histories.get(s.history.0 as usize).and_then(Option::as_ref) else {
            return false;
        };
        let other = h
            .targets
            .as_ref()
            .and_then(|t| t.hzb_view)
            .is_some_and(|(scene, _)| scene != id);
        !other && s.frame + HOLD_FRAMES >= frame
    });
}

/// The views a traversal of scene `id` at frame `frame` tests, each history's last render of
/// the scene ([`seen_view`]), and their count. `seen` is as [`retain_seen`] leaves it.
fn seen_views(
    device: &Device,
    histories: &[Option<ViewHistory>],
    window: &UploadWindow,
    id: SceneId,
    seen: &[crate::scene::LastView],
    expected: &[Expected],
    frame: u64,
) -> Result<(GpuPtr<SeenView>, u32)> {
    let mut views = Vec::with_capacity(seen.len());
    for s in seen.iter() {
        views.extend(seen_view(
            device, histories, window, id, s, expected, frame,
        )?);
    }
    if views.is_empty() {
        return Ok((GpuPtr::NULL, 0));
    }
    Ok((window.put_slice(device, &views)?, views.len() as u32))
}

impl Drop for Scenes {
    fn drop(&mut self) {
        self.loading.send(Msg::Stop);
        self.loading.stop_workers();
        let ended = self.loading_thread.take().map(JoinHandle::join);
        self.core.mounts.clear(&self.core.materials);
        // A panic of the loading thread is the scenes'. Raising it while another unwinds would
        // abort, and the panic hook printed it when it happened.
        if let Some(Err(panic)) = ended
            && !std::thread::panicking()
        {
            std::panic::resume_unwind(panic);
        }
    }
}

/// Writes one listed scene's hit tables into a frame's list ([`Frame::list_and_hits`]): per
/// run of the scene's material rows (a section of a model's materials, of a material set or of
/// a producer entry's materials, and the medium and light proxies' runs) a record per ray type,
/// the group's handle and the run's `HitData`.
pub struct HitTableWriter<'f> {
    device: &'f Device,
    kernel: &'f ComputePipeline,
    scene: &'f Scene,
    window: &'f UploadWindow,
    epoch: u64,
    frame: u64,
}

impl<'f> HitTableWriter<'f> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &'f Device,
        pipelines: &'f Pipelines,
        scenes: &'f [Option<Scene>],
        window: &'f UploadWindow,
        materials: &MaterialTable,
        frame: u64,
        listed: &[SceneId],
        scene: SceneId,
    ) -> Result<Self> {
        if !listed.contains(&scene) {
            return Err(Error::NotListed(scene));
        }
        let s = scenes
            .get(scene.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::UnknownScene(scene))?;
        Ok(Self {
            device,
            kernel: pipelines.get(pipelines.own.hit_runs),
            scene: s,
            window,
            epoch: materials.hit_epoch(),
            frame,
        })
    }

    /// The scene's hit table for ray tracing pipeline `pipeline`, its records naming `groups`.
    /// Its instances' contributions select the runs of the rows they show, and a hit's geometry
    /// index the run of its section. `list`, the frame's, writes the records that changed since
    /// the table last served a frame, after the traces recorded before the call, so a second
    /// call in a frame writes nothing; a trace recorded after it reads this frame's rows and
    /// materials.
    pub fn table(
        &self,
        list: &mut CommandList<'_>,
        pipeline: &RayPipeline,
        groups: &HitGroups,
    ) -> Result<HitTable> {
        let s = self.scene;
        s.cpu.lock().unwrap().hits.table(
            self.device,
            list,
            self.window,
            self.kernel,
            s.tables.root.gpu(),
            s.tables.runs.capacity(),
            self.epoch,
            pipeline,
            groups,
            self.frame,
        )
    }
}
