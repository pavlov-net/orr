//! Scenes for orr: global asset state and any number of resident scenes, their GPU tables,
//! the per-frame upload windows consumers write through, views, and the frame skeleton.
//! `orr_scene` draws each view's geometry into a G-buffer; lighting (`orr_lighting`) and output
//! (`orr_output`) are separate crates' passes over the [`RasterView`] it hands back. Applications
//! rendering through `orr` reach this crate as `orr::scene`.
//!
//! # Main types
//!
//! - [`Scenes`] owns everything: the [`orr_gpu::Device`]'s scene tables, mounted packs
//!   ([`MountId`]), the global material table, view histories ([`ViewHistoryId`]) and the loading
//!   side. It is made once from a [`RendererDesc`] and starts each frame.
//! - [`Frame`] is one frame in flight, from [`Scenes::begin_frame`] to [`Frame::end`].
//! - [`SceneWriter`] changes one scene ([`SceneId`]) in a frame: transform groups
//!   ([`TransformGroupId`]), copies of cooked models ([`ModelId`], [`InstancesDesc`],
//!   [`SkinnedDesc`]), instance pages ([`InstancePageRef`]), producer entries
//!   ([`ProducerDesc`]), fields of Gaussian splats ([`SplatField`]), lights ([`Light`]), decals
//!   ([`Decal`]), domes ([`Dome`]) and medium proxies ([`MediumProxy`]). [`MaterialWriter`] changes
//!   the global material table ([`MaterialId`]).
//! - [`ViewDesc`] is one camera rendering one scene; [`Frame::raster_view`] or [`Frame::traced_view`]
//!   returns its [`RasterView`], whose transient targets live in the view's [`ViewArena`].
//! - [`SceneRoot`] and the other `*Gpu` types are the tables as kernels read them, from the
//!   [Slang](https://shader-slang.org/) module `orr_scene`.
//!
//! # Frames
//!
//! A frame runs in a fixed order on the render thread: [`Scenes::begin_frame`], writes
//! through [`SceneWriter`] and [`MaterialWriter`] (from any threads), one
//! [`Frame::update_scenes`], a raster half per view, then [`Frame::end`].
//! [`update_scenes`](Frame::update_scenes) traverses each scene's cluster DAGs once for its focus
//! set, choosing the clusters every view culls and rasters and the ones each traced copy's BLAS
//! holds. A view's raster half finds what each pixel sees, by the view's camera rays
//! ([`Frame::traced_view`]) or by culling and drawing the scene's clusters in two passes around an
//! HZB, writes it into a visibility buffer, and resolves each pixel's surface into the G-buffer
//! that later passes read through `load_gsurface`.
//! Writers put data straight into mapped upload memory and [`update_scenes`](Frame::update_scenes)
//! applies every write with one scatter dispatch; orr keeps no CPU copy of GPU tables. Every pass
//! reads a scene through its [`SceneRoot`].
//!
//! # Streaming
//!
//! Cooked [`orr_pack`] archives mount from a file or from memory ([`Scenes::mount`]). Their reads,
//! decodes and copies run on the loading side ([`Loading`]): orr's loading thread and the threads
//! the consumer lends to [`Loading::run_worker`]. The render thread only polls. Hierarchy pages
//! below a mesh's top page stream on request ([`Scenes::prefetch`]) and on the traversal's
//! requests, and the tiles of material textures stream on the texture feedback of the
//! frames' taps ([`Scenes::prefetch_texture`]), all under the pool budgets of [`Budgets`];
//! [`Scenes::residency`] reports what is resident. While the frames want more mesh pages
//! than their budget holds, the error thresholds geometry is chosen by coarsen evenly until
//! what they want fits ([`DetailStats`]). Consumers stream their own blobs into their own
//! memory with [`Scenes::request_blob`].
//!
//! # Instance pages, edits and subdivision
//!
//! A cooked instance page is placed with [`SceneWriter::add_instance_page`]; its records
//! stream as well, nearest a scene's foci first, and its copies are hidden while they are not
//! resident. [`Scenes::prefetch_region`] asks ahead for what a region holds. An animated page's
//! copies stand where a kernel puts them from its rows at the clock of
//! [`SceneWriter::set_page_time`]. Those rows stream by that clock, a window of intervals at a
//! time and ahead of it, however long the animation; a copy holds its last pose while the window
//! it has reached is on its way.
//!
//! An edit ([`Scenes::create_edit`], [`EditId`]) is a model of its own over pages of its own,
//! which consumer kernels change at the scene compute point: its triangles and positions, split by
//! fracture or moved by damage, for raster and ray tracing alike. Mark it with
//! [`Frame::edit_dirty`] in the frames that change it.
//!
//! A model's subdivision cage is placed copy by copy as a tessellated producer entry
//! ([`SceneWriter::set_subd`], [`SubdDesc`]): every frame the tessellator dices its limit surface
//! at rates from the scene's foci, for raster and ray tracing alike.
//!
//! A model's groom is placed copy by copy as well, a strand producer entry for each of its sections
//! ([`SceneWriter::set_groom`], [`GroomDesc`]), at rest, following a skeleton or where the consumer
//! has its strands.

mod accel;
mod air;
mod arena;
mod awake;
mod brightness;
mod capacity;
mod clas_pool;
mod clusters;
mod decals;
mod detail;
mod domes;
mod drawn;
mod edit;
mod features;
mod groom;
mod hits;
mod lights;
mod loading;
mod material;
mod medium_proxy;
pub mod memory;
mod mount;
mod neural;
mod order;
mod partition;
mod pattern;
mod pieces;
mod pipelines;
mod probe;
mod producer;
mod producer_blocks;
mod ptlas;
mod raster;
#[cfg(feature = "hot-reload")]
mod reload;
mod residency;
mod scene;
mod scenes;
mod shares;
mod skin;
mod sound;
mod splats;
mod stream;
mod subd;
mod table;
mod tessellate;
mod tiles;
mod time;
mod transparency;
mod traverse;
mod upload;
mod view;
mod wanted_pages;
mod wind;
mod work;
mod world;

pub use air::{Wind, WindField};
pub use arena::{ArenaReport, ArenaRequest, ArenaTarget, ArenaTexture, Span, ViewArena, ViewStep};
pub use decals::{Decal, DecalChannels, DecalId};
pub use domes::{Dome, DomeId};
pub use drawn::{OpaqueHook, OpaquePass};
pub use edit::{EditDesc, EditId, EditRef};
pub use features::{SceneFeatures, stage_may};
pub use groom::{GroomDesc, GroomPose};
pub use hits::HitGroups;
pub use lights::{DirectionalLight, DiscProfile, Light, LightId, LightTables, Shaping};
pub use loading::{JobResult, Loading, Urgency};
pub use material::{
    BoundTexture, MaterialId, MaterialWriter, binding_sampler, material_flags, material_lobes,
};
pub use medium_proxy::{MediumProxy, MediumProxyId, ProxyDensity, VolumeRef};
pub use memory::{ClasPages, PoolFill, SceneMemory, TableFill, WindowFill};
pub use mount::{ClipRef, InstancePage, LoadState, MountId, PackSource, PageId, SkeletonRef};
pub use neural::NeuralTextures;
pub use partition::{
    Layout, Partition, PartitionId, PartitionLight, PartitionRef, PartitionSplats,
};
pub use pipelines::{MeshPipelineId, MeshStages, PipelineId, ReloadReport};
pub use probe::{
    PixelProbe, PlanOutcome, ProbeSettings, ProbeTap, ProbeTile, ProbeView, UnitState, UnitStatus,
};
pub use producer::{
    ClusterTopology, Opacity, OriginPolicy, ProducerDesc, ProducerId, ProducerStats, ProducerUpdate,
};
pub use producer_blocks::{BLOCK_CLUSTERS, ClusterBlocks};
pub use ptlas::RtStats;
pub use raster::{DEPTH_CHANGE, turn_requests, turns_index};
pub use residency::{ClassStats, RequestSource, ResidencyClass, ResidencyStats};
pub use scene::{
    ChosenInstancesDesc, CopyVariant, DebugLod, EnvironmentData, GroupKind, GroupWriter,
    InstanceFlags, InstancePageRef, InstanceRange, InstancesDesc, MediumData, ModelId, Pose,
    SceneDesc, SceneId, SceneWriter, SkinnedPageRef, TransformGroupDesc, TransformGroupId,
};
pub use scenes::{
    Budgets, ConsumerMarker, DetailStats, FocusPoint, Frame, FrameDesc, FrameStats, HitTableWriter,
    PixelSwitch, PoolSize, RendererDesc, SceneCompute, Scenes,
};
pub use shaders::pixel_probe::{ProbeGpu, ProbeTexture};
pub use shaders::types::*;
pub use skin::{SkinStats, SkinnedDesc};
pub use sound::{
    Heard, HeardSource, ListenerDesc, ListenerId, SoundAround, SoundEcho, SoundSource,
};
pub use splats::{SplatField, SplatsDesc};
pub use stream::{BlobId, BlobTarget};
pub use subd::SubdDesc;
pub use tessellate::TessellationStats;
pub use time::FrameTime;
pub use transparency::TransparencyPass;
pub use traverse::CutStats;
pub use view::{
    DepthOfField, ExposureState, Focus, Glare, GlowRange, Lens, LensDistortion, Projection,
    RasterView, TextureFilter, ViewConstants, ViewDesc, ViewHistoryId,
};
pub use wind::{Swaying, Wake};
pub use world::WorldPos;

/// The tessellation pattern table that a generated cluster's [`ProducerClusterGpu::topology`]
/// indexes, where it is not [`DIRECT_CLUSTER`](tessellation::DIRECT_CLUSTER): a batch of whole
/// patch triangles.
pub mod tessellation {
    /// [`ProducerClusterGpu::topology`](crate::ProducerClusterGpu::topology) of a cluster built
    /// from its own triangles.
    pub const DIRECT_CLUSTER: u16 = crate::shaders::producer::DIRECT_CLUSTER as u16;
    /// Where a batched cluster's patch triangles' packed edge factors start, in bytes past its
    /// [`ProducerClusterGpu::triangles`](crate::ProducerClusterGpu::triangles), one per triangle
    /// of its patch cluster.
    pub const BATCH_FACTORS: u64 = crate::shaders::tessellation::TESS_BATCH_FACTORS as u64;
    pub use crate::tessellate::{
        BARY_ONE, MAX_VERTICES, Pattern, factor_pattern, pattern, unpack_factors,
    };
}

/// `scene_may.slang`'s bits of `path_may2`, what a path pipeline's surface evaluations and hit
/// reconstructions may meet, which the second word of `orr_lighting::PathsRan`'s masks holds.
pub mod path_may2 {
    pub use crate::shaders::scene_may::*;
}

/// As [`path_may2`], the bits of `path_may3`, which the third word holds.
pub mod path_may3 {
    pub use crate::shaders::scene_may::{
        MAY3_LEARNED_LIGHT, MAY3_MEDIUM_LAYER, MAY3_PRIORITIES, MAY3_SECOND_UVS,
    };
}

/// The order the CLAS pool's `allocate` kernel places a batch's CLAS in, and its placement.
pub use clas_pool::ClasOrder;
/// orr_scene's compiled-in kernel modules.
pub use shaders::MODULES;
/// The root of the CLAS pool's `allocate` kernel.
pub use shaders::clas_pool::PoolRoot;
/// The root of the kernels that choose the traversal's requests.
pub use shaders::feedback::FeedbackRoot;

/// orr_scene's compiled kernels and the Rust types of its Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

/// What a call of orr_scene can fail with.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A GPU call failed.
    #[error(transparent)]
    Gpu(#[from] orr_gpu::Error),
    /// No scene has this id.
    #[error("{0:?} does not exist")]
    UnknownScene(SceneId),
    /// The frame does not list the scene ([`FrameDesc::scenes`]).
    #[error("{0:?} is not listed in this frame")]
    NotListed(SceneId),
    /// A focus whose position is not finite, or whose pixels per radian is not finite and
    /// above 0.
    #[error("{0:?} is not a focus")]
    InvalidFocus(FocusPoint),
    /// A projection that shows nothing: its near plane is not finite and above 0, its field of view
    /// is not between 0° and 180°, or its left or bottom edge is not below the other.
    #[error("{0:?} shows nothing")]
    InvalidProjection(Projection),
    /// A [`SceneWriter`] of the scene is already out this frame.
    #[error("{0:?} already has a writer this frame")]
    WriterTaken(SceneId),
    /// No view history has this id.
    #[error("{0:?} does not exist")]
    UnknownViewHistory(ViewHistoryId),
    /// No listener has this id.
    #[error("{0:?} does not exist")]
    UnknownListener(ListenerId),
    /// A table has no room left.
    #[error("{what}: all {capacity} entries are in use")]
    Capacity {
        /// The table.
        what: &'static str,
        /// The entries it holds at most.
        capacity: u32,
    },
    /// A linked kernel module was built against other sources than the compiled-in one.
    #[error(transparent)]
    Kernels(#[from] orr_shaders::KernelMismatch),
    /// A pack is not valid.
    #[error(transparent)]
    Pack(#[from] orr_pack::Error),
    /// Reading a pack failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// No mount has this id.
    #[error("{0:?} does not exist")]
    UnknownMount(MountId),
    /// The mount is still loading ([`LoadState::Pending`]).
    #[error("{0:?} is still loading")]
    NotReady(MountId),
    /// The mount failed to load ([`LoadState::Failed`]).
    #[error("{0:?} failed to load")]
    MountFailed(MountId),
    /// What a mount pins does not fit a pool's budget.
    #[error("{pool}: over its budget of {budget} bytes")]
    Budget {
        /// The pool.
        pool: &'static str,
        /// Its budget in bytes.
        budget: u64,
    },
    /// An instance page is cooked for world cells of another size than
    /// [`RendererDesc::cell_log2`].
    #[error("instance page {page}: world cells of 2^{found} m, the renderer's are 2^{expected} m")]
    CellSize {
        /// The page.
        page: orr_pack::AssetId,
        /// Its `cell_log2`.
        found: u32,
        /// The renderer's.
        expected: u32,
    },
    /// The mount was unmounted before its load finished.
    #[error("{0:?} was unmounted while loading")]
    Unmounted(MountId),
    /// The mount holds no asset of the class looked up under this id.
    #[error("{asset} is not an asset of this class in {mount:?}")]
    Missing {
        /// The mount looked in.
        mount: MountId,
        /// The asset looked for.
        asset: orr_pack::AssetId,
    },
    /// No requested blob has this id.
    #[error("{0:?} does not exist")]
    UnknownBlob(BlobId),
    /// A cooked texture's Vulkan format has no [`orr_gpu`] format.
    #[error("texture format {0} has no GPU format")]
    TextureFormat(u32),
    /// A texture's extent or layers are past what the device creates: its 2D or cube extent
    /// limit, or its array layer limit.
    #[error(
        "texture {entry} of {width} x {height} with {layers} layers is past the device's {limit}"
    )]
    TextureLimit {
        /// The texture's entry in its pack.
        entry: String,
        /// Its width in texels.
        width: u32,
        /// Its height in texels.
        height: u32,
        /// Its array layers.
        layers: u32,
        /// The device limit it passes.
        limit: String,
    },
    /// Instances draw a model's mesh; a subdivision cage and a groom are drawn by producer
    /// entries.
    #[error("{0:?} has no mesh")]
    NoMesh(ModelId),
    /// No ready mount or live edit holds the model, so the model table holds no record of it,
    /// or the stale one of an unmounted pack's model.
    #[error("{0:?} is not resident")]
    NotResident(ModelId),
    /// The model has no subdivision cage.
    #[error("{0:?} has no subdivision cage")]
    NoCage(ModelId),
    /// The model has no groom.
    #[error("{0:?} has no groom")]
    NoGroom(ModelId),
    /// No edit has this id, or it was destroyed.
    #[error("{0:?} does not exist")]
    UnknownEdit(EditId),
    /// No mounted instance page has this id.
    #[error("{0:?} does not exist")]
    UnknownPage(PageId),
    /// The layout has no partition of this index ([`PartitionRef::partition`]).
    #[error("the layout has no partition {0}")]
    UnknownPartition(usize),
    /// No placed partition has this id, or it was removed.
    #[error("{0:?} does not exist")]
    UnknownPlacedPartition(PartitionId),
    /// The scene did not hand the light id out, or it was removed.
    #[error("{0:?} does not exist")]
    UnknownLight(LightId),
    /// The scene did not hand the decal id out, or it was removed.
    #[error("{0:?} does not exist")]
    UnknownDecal(DecalId),
    /// The scene did not hand the dome id out, or it was removed.
    #[error("{0:?} does not exist")]
    UnknownDome(DomeId),
    /// A material's back is of another surface id than its own, and neither linked surface
    /// type has `ISurface.other_side`: hit shaders made for one type shade no triangle of two.
    #[error(
        "{front:?} has {back:?} of another surface id as its back, which neither linked surface type declares"
    )]
    UndeclaredOtherSide {
        /// The material.
        front: MaterialId,
        /// Its back.
        back: MaterialId,
    },
    /// The material's surface was given others to pick, and its linked surface type has no
    /// `ISurface.pick`, or it does not exist.
    #[error("{0:?} is of no linked surface type that picks materials")]
    UndeclaredPick(MaterialId),
    /// The material table did not hand the material id out, or it was freed.
    #[error("{0:?} does not exist")]
    UnknownMaterial(MaterialId),
    /// A linked surface would show a dielectric at hits on a material that is none, which let no
    /// light through.
    #[error("{by:?} may pick {picked:?}, a dielectric, and is none itself")]
    PickedDielectric {
        /// The material whose surface picks.
        by: MaterialId,
        /// The dielectric.
        picked: MaterialId,
    },
    /// A page hangs from an entry of a transform group that is not a page's.
    #[error("{0:?} holds no palette entry {1}")]
    NoFrameJoint(TransformGroupId, u32),
    /// [`SceneWriter::add_instance_page`] draws no pose, and a skinned copy needs one:
    /// [`SceneWriter::add_skinned_page`] places such a page.
    #[error("{0:?} is skinned: its page takes add_skinned_page")]
    SkinnedPage(ModelId),
    /// Its copies must all be of one skinned model with a skeleton.
    #[error("{0:?} holds something other than one skinned model with a skeleton")]
    NotSkinnedPage(PageId),
    /// An edit cannot be edited, nor a model without a mesh.
    #[error("{model:?} cannot be edited: {reason}")]
    NotEditable {
        /// The model.
        model: ModelId,
        /// Why.
        reason: &'static str,
    },
    /// A chain of farther models ([`Scenes::set_chain`], [`Scenes::set_chain_traced`]) that
    /// cannot be set.
    #[error("chain of {model:?}: {reason}")]
    InvalidChain {
        /// The model the chain is of.
        model: ModelId,
        /// Why.
        reason: &'static str,
    },
}

impl Error {
    /// The device or host had no memory for the call, which may succeed once memory frees.
    pub(crate) fn is_out_of_memory(&self) -> bool {
        matches!(self, Error::Gpu(orr_gpu::Error::OutOfMemory { .. }))
    }
}

/// orr_scene's result, failing with [`Error`] by default.
pub type Result<T, E = Error> = std::result::Result<T, E>;
