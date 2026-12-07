//! Scenes for orr: global asset state and any number of resident scenes, their GPU tables,
//! the per-frame upload windows consumers write through, views, and the frame skeleton.
//!
//! A frame runs in a fixed order on the render thread: [`Scenes::begin_frame`], writes
//! through [`SceneWriter`] and [`MaterialWriter`] (from any threads), one
//! [`Frame::update_scenes`], one [`Frame::raster_view`] per view, then [`Frame::end`].
//! `update_scenes` traverses each scene's cluster DAGs once for its focus set, choosing the
//! clusters every view culls and rasters and the ones each traced copy's BLAS holds. A
//! view's raster half culls and draws the scene's clusters into a visibility buffer in two
//! passes around an HZB and resolves each pixel's surface into the G-buffer that later
//! passes read through `load_gsurface`.
//! Writers put data straight into mapped upload memory and `update_scenes` applies every
//! write with one scatter dispatch; orr keeps no CPU copy of GPU tables. Every pass reads
//! a scene through its [`SceneRoot`].
//!
//! Packs mount from a file or from memory ([`Scenes::mount`]). Their reads, decodes and
//! copies run on the loading side ([`Loading`]): orr's loading thread and the threads the
//! consumer lends to [`Loading::run_worker`]. The render thread only polls. Hierarchy pages
//! below a mesh's top page stream on request ([`Scenes::prefetch`]) and on the traversal's
//! requests, and the tiles of material textures stream on the texture feedback of the
//! frames' taps ([`Scenes::prefetch_texture`]), all under the pool budgets of [`Budgets`];
//! [`Scenes::residency`] reports what is resident. While the frames want more mesh pages
//! than their budget holds, the error thresholds geometry is chosen by coarsen evenly until
//! what they want fits ([`DetailStats`]). Consumers stream their own blobs into their own
//! memory with [`Scenes::request_blob`].
//!
//! A cooked instance page is placed with [`SceneWriter::add_instance_page`]; its records
//! stream as well, nearest a scene's foci first, and its copies are hidden while they are not
//! resident. [`Scenes::prefetch_region`] asks ahead for what a region holds. An animated page's
//! copies stand where a kernel puts them from its rows at the clock of
//! [`SceneWriter::set_page_time`]. Those rows stream by that clock, a window of intervals at a
//! time and ahead of it, however long the animation; a copy holds its last pose while the window
//! it has reached is on its way.
//!
//! An edit ([`Scenes::create_edit`]) is a model of its own over pages of its own, which
//! consumer kernels change at the scene compute point: its triangles and positions, split by
//! fracture or moved by damage, for raster and ray tracing alike. Mark it with
//! [`Frame::edit_dirty`] in the frames that change it.
//!
//! A model's subdivision cage is placed copy by copy as a tessellated producer entry
//! ([`SceneWriter::set_subd`]): every frame the tessellator dices its limit surface at
//! rates from the scene's foci, for raster and ray tracing alike.

mod accel;
mod arena;
mod capacity;
mod clas_pool;
mod clusters;
mod decals;
mod detail;
mod domes;
mod drawn;
mod edit;
mod features;
mod hits;
mod lights;
mod loading;
mod material;
mod medium_proxy;
pub mod memory;
mod mount;
mod neural;
mod partition;
mod pattern;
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
mod stream;
mod subd;
mod table;
mod tessellate;
#[cfg(feature = "testing")]
pub mod testing;
mod tiles;
mod time;
mod transparency;
mod traverse;
mod upload;
mod view;
mod work;
mod world;

pub use orr_gpu;
pub use orr_math::DVec3;
pub use orr_pack;
pub use orr_pack::volume::{VolumeGpu, VolumeGridGpu};
pub use orr_shaders::abi;

pub use arena::{ArenaReport, ArenaRequest, ArenaTarget, ArenaTexture, Span, ViewArena, ViewStep};
pub use decals::{Decal, DecalChannels, DecalId};
pub use domes::{Dome, DomeId};
pub use drawn::{OpaqueHook, OpaquePass};
pub use edit::{EditDesc, EditId, EditRef};
pub use features::SceneFeatures;
pub use hits::HitGroups;
pub use lights::{DirectionalLight, DiscProfile, Light, LightId, LightTables, Shaping};
pub use loading::{JobResult, Loading, ReadArenaStats, Urgency};
pub use material::{
    BoundTexture, MaterialId, MaterialWriter, binding_sampler, material_flags, material_lobes,
};
pub use medium_proxy::{MediumProxy, MediumProxyId, ProxyDensity, VolumeRef};
pub use memory::{ClasPages, PoolFill, SceneMemory, WindowFill};
pub use mount::{ClipRef, InstancePage, LoadState, MountId, PackSource, PageId, SkeletonRef};
pub use neural::NeuralTextures;
pub use partition::{Layout, Partition, PartitionId, PartitionLight, PartitionRef};
pub use pipelines::{MeshPipelineId, MeshStages, PipelineId, ReloadReport};
pub use probe::{
    PixelProbe, PlanOutcome, ProbeSettings, ProbeTap, ProbeTile, ProbeView, UnitState, UnitStatus,
};
pub use producer::{
    ClusterTopology, Opacity, OriginPolicy, ProducerDesc, ProducerId, ProducerStats, ProducerUpdate,
};
pub use producer_blocks::{BLOCK_CLUSTERS, ClusterBlocks};
pub use ptlas::RtStats;
pub use residency::{ClassStats, RequestSource, ResidencyClass, ResidencyStats};
pub use scene::{
    AffineRows, CopyVariant, DebugLod, EnvironmentData, GroupKind, GroupWriter, InstanceFlags,
    InstancePageRef, InstanceRange, InstancesDesc, MediumData, ModelId, Pose, SceneDesc, SceneId,
    SceneWriter, SkinnedPageRef, TransformGroupDesc, TransformGroupId,
};
pub use scenes::{
    Budgets, ConsumerMarker, DetailStats, FocusPoint, Frame, FrameDesc, FrameStats, HitTableWriter,
    PoolSize, RendererDesc, SceneCompute, Scenes,
};
pub use shaders::pixel_probe::{ProbeGpu, ProbeTexture};
pub(crate) use shaders::types::{
    BlasJob, CutKey, DecalBinGpu, EditGpu, FeedbackGpu, GroupGpu, MaskGpu, MediumProxyGpu,
    NeuralMipGpu, NeuralSetGpu, NeuralTextureGpu, NodeItem, PartGpu, PartListGpu, ProducerGpu,
    RasterRoot, SeenView, SetTablesGpu, SkinMeshGpu, TessStateGpu, TextureFeedbackGpu, TopologyGpu,
};
pub use shaders::types::{
    ClusterRef, ClusterWork, CutGpu, DecalGpu, DomeGpu, EditGroupGpu, EmissiveGpu, GBufferGpu,
    GeneratedClusterGpu, InstanceGpu, LightGpu, MaterialGpu, MeshGpu, ModelGpu, ProducerBatch,
    ProducerClusterGpu, ProducerStateGpu, RasterGpu, RtCutGpu, SceneRoot, SkinStateGpu, SkinnedGpu,
    SkyStats, SlotCutGpu, SlotStateGpu, TextureSamplerGpu, TextureStreamGpu, VisibleCluster,
};
pub use skin::{SkinStats, SkinnedDesc};
pub use stream::{BlobId, BlobTarget};
pub use subd::SubdDesc;
pub use tessellate::TessellationStats;
pub use time::FrameTime;
pub use transparency::TransparencyPass;
pub use traverse::CutStats;
pub use view::{
    DepthOfField, ExposureState, Focus, Glare, Lens, LensDistortion, Projection, RasterView,
    TextureFilter, ViewConstants, ViewDesc, ViewHistoryId,
};
pub use world::WorldPos;

/// The tessellation pattern table that a generated cluster's `ProducerClusterGpu::topology`
/// indexes.
pub mod tessellation {
    pub use crate::tessellate::{BARY_ONE, Pattern, pattern, unpack_factors};
}

/// `scene_may.slang`'s bits of `path_may2`, what a path pipeline's surface evaluations and hit
/// reconstructions may meet, which the high word of `orr_lighting::PathsRan`'s masks holds.
pub mod path_may2 {
    pub use crate::shaders::consts::{
        MAY2_COATED_EMITTERS, MAY2_DECALS, MAY2_DOMES, MAY2_EMISSION_FACTORS, MAY2_LINKED,
        MAY2_LINKED_EMISSION_FACTORS, MAY2_LINKED_LOBE_FACTORS, MAY2_LINKED_TRANSMISSION_FACTORS,
        MAY2_LOBE_FACTORS, MAY2_MANIFOLDS, MAY2_NEURAL_TEXTURES, MAY2_POINTS, MAY2_PRODUCERS,
        MAY2_SHAPED_LIGHTS, MAY2_SKINNING, MAY2_STRANDS, MAY2_STREAMS, MAY2_THIN_DIELECTRICS,
        MAY2_TILES, MAY2_UNSHADOWED_LIGHTS, MAY2_VERTEX_COLORS,
    };
}

/// The Rust type of every Slang struct under orr_scene's shader root, for the code that dependents'
/// shader builds generate.
pub mod types {
    pub use crate::shaders::types::*;
    pub use crate::{ExposureState, ViewConstants, VolumeGpu, VolumeGridGpu};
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

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gpu(#[from] orr_gpu::Error),
    #[error("{0:?} does not exist")]
    UnknownScene(SceneId),
    #[error("{0:?} is not listed in this frame")]
    NotListed(SceneId),
    /// A focus whose position is not finite, or whose pixels per radian is not finite and
    /// above 0.
    #[error("{0:?} is not a focus")]
    InvalidFocus(FocusPoint),
    #[error("{0:?} already has a writer this frame")]
    WriterTaken(SceneId),
    #[error("{0:?} does not exist")]
    UnknownViewHistory(ViewHistoryId),
    #[error("{what}: all {capacity} entries are in use")]
    Capacity { what: &'static str, capacity: u32 },
    #[error(transparent)]
    Kernels(#[from] orr_shaders::KernelMismatch),
    #[error(transparent)]
    Pack(#[from] orr_pack::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0:?} does not exist")]
    UnknownMount(MountId),
    #[error("{0:?} is still loading")]
    NotReady(MountId),
    #[error("{0:?} failed to load")]
    MountFailed(MountId),
    #[error("{pool}: over its budget of {budget} bytes")]
    Budget { pool: &'static str, budget: u64 },
    #[error("{0:?} was unmounted while loading")]
    Unmounted(MountId),
    #[error("{asset} is not an asset of this class in {mount:?}")]
    Missing {
        mount: MountId,
        asset: orr_pack::AssetId,
    },
    #[error("{0:?} does not exist")]
    UnknownBlob(BlobId),
    #[error("texture format {0} has no GPU format")]
    TextureFormat(u32),
    /// A texture's extent or layers are past what the device creates: its 2D or cube extent
    /// limit, or its array layer limit.
    #[error(
        "texture {entry} of {width} x {height} with {layers} layers is past the device's {limit}"
    )]
    TextureLimit {
        entry: String,
        width: u32,
        height: u32,
        layers: u32,
        limit: String,
    },
    /// Cage-only models have no mesh for instances to draw; their copies are
    /// subdivision entries.
    #[error("{0:?} has no mesh")]
    NoMesh(ModelId),
    /// No ready mount or live edit holds the model, so the model table holds no record of it,
    /// or the stale one of an unmounted pack's model.
    #[error("{0:?} is not resident")]
    NotResident(ModelId),
    #[error("{0:?} has no subdivision cage")]
    NoCage(ModelId),
    #[error("{0:?} does not exist")]
    UnknownEdit(EditId),
    #[error("{0:?} does not exist")]
    UnknownPage(PageId),
    #[error("the layout has no partition {0}")]
    UnknownPartition(usize),
    #[error("{0:?} does not exist")]
    UnknownPlacedPartition(PartitionId),
    /// The scene did not hand the light id out, or it was removed.
    #[error("{0:?} does not exist")]
    UnknownLight(LightId),
    #[error("{0:?} does not exist")]
    UnknownDecal(DecalId),
    #[error("{0:?} does not exist")]
    UnknownDome(DomeId),
    /// A material's back is of another surface id than its own, and neither linked surface
    /// type has `ISurface.other_side`: hit shaders made for one type shade no triangle of two.
    #[error(
        "{front:?} has {back:?} of another surface id as its back, which neither linked surface type declares"
    )]
    UndeclaredOtherSide { front: MaterialId, back: MaterialId },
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
        model: ModelId,
        reason: &'static str,
    },
    #[error("chain of {model:?}: {reason}")]
    InvalidChain {
        model: ModelId,
        reason: &'static str,
    },
}

impl Error {
    /// The device or host had no memory for the call, which may succeed once memory frees.
    pub(crate) fn is_out_of_memory(&self) -> bool {
        matches!(self, Error::Gpu(orr_gpu::Error::OutOfMemory { .. }))
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
