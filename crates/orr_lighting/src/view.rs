//! Per-view lighting: the settings of one `render_view` call, the view's lighting targets and
//! history, the layer guides, the world cache's update paths, the view dispatch
//! and the guide resolve.

use std::sync::Arc;

use orr_gpu::{
    self, Allocation, CommandList, ComputePipeline, Device, DispatchArgs, Format, GpuPtr, Hazards,
    HitTable, ImageSlots, MemoryKind, Stages, StorageImageIndex, Texture, TextureDesc,
    TextureIndex, TextureMemory, TextureUsage,
};
use orr_scene::{
    ArenaRequest, ArenaTexture, DEPTH_CHANGE, GBufferGpu, GlowRange, HitTableWriter, JobResult,
    LightTables, Loading, MaterialId, RasterGpu, SceneFeatures, SceneRoot, Span, Urgency,
    ViewArena, ViewConstants, ViewDesc, ViewStep,
};

use crate::caustics::PhotonMap;
use crate::launch::{
    LaunchMemory, ListedLaunches, PathPipeline, PathPipelines, SlotLayout, SlotParts, SourceMemory,
    full_paths, full_slot_bytes, path_block, range_bytes, view_slot_bytes,
};
use crate::learned_light::LearnedLight;
use crate::mask_sets::{MaskSet, MaskSets};
use crate::media::{
    FroxelWalks, MediaKernels, MediaSettings, MediaStats, MediaView, fogged, links_medium, readers,
    shows_media,
};
use crate::scene::{FRAME_SLOTS, Ring, device_local};
use crate::scratch::{LightingScratch, Range, Scratch, Tenant};
use crate::shaders::dielectric::tiles;
use crate::shaders::guides::{frost, overlay_front};
use crate::shaders::light_sampling::local;
use crate::shaders::types::{
    CausticsGpu, FirstLight, FrostRoot, GuideRoot, LayerGuide, LayerTilesRoot, LocalLights,
    OverlayFrontRoot, ParticleLighting, PathRoot, Reservoir, RestirRoot, SurfaceRecord,
};
use crate::shaders::{
    path::block_light,
    path::common::{
        COMPANIONS_NONE, COMPANIONS_RUN, PATH_SOURCE_BACKGROUND, PATH_SOURCE_FROXEL,
        PATH_SOURCE_PHOTON, PATH_SOURCE_UPDATE, PATH_SOURCE_VIEW,
    },
    path::state::{
        COLD_BASE_WORDS, COLD_MEDIUM_WORDS, COLD_SCATTERING_WORDS, COLD_SUBSURFACE_WORDS,
        HOT_DEPTH_MASK, INTERIOR_POINT_WORDS, MANIFOLD_BASE_WORDS,
    },
    path::{
        CACHE_SPARSE, CACHE_TERMINATE, LIGHT_ENVIRONMENT_BY_RAYS, LIGHT_FEEDBACK_COUNT,
        LIGHT_FULL_PATHS, LIGHT_REPLAYS, LIGHT_WALKS_APART, SSS_FIRST_ONLY, SSS_PRIMARY_ONLY,
    },
    restir::{RESTIR_DROPS_BLOCKED, RESTIR_HISTORY, RESTIR_MAX_NEIGHBORS},
};
use crate::specialize::{
    MAY_ALL, MAY_ANISOTROPY, MAY_BACKGROUND, MAY_CACHE, MAY_CAUSTICS, MAY_COAT, MAY_COVERAGE,
    MAY_DEBUG, MAY_DIRECTIONAL, MAY_DISPERSION, MAY_EMISSIVE, MAY_FILM, MAY_FIRST_LIGHTS,
    MAY_FROST, MAY_FROXELS, MAY_FUZZ, MAY_INTERIORS, MAY_LAYERS, MAY_LEARNED_LIGHT, MAY_LOCAL,
    MAY_LOCAL_LIGHTS, MAY_MEDIUM, MAY_PARTICLES, MAY_PHOTON, MAY_PROXIES, MAY_REFERENCE,
    MAY_SCATTERING, MAY_SMOKE, MAY_SPARSE_PATHS, MAY_STAGES, MAY_SUBSURFACE, MAY_UPDATE, MAY_VIEW,
    MAY_WALK, may_manifolds, packs_paths, scene_bit, scene_words, splits_bounce,
};
use crate::subsurface::{SubsurfaceDepth, SubsurfaceTable};
use crate::support::{LEARNED_LIGHT, Masked, MaskedFrame, MaskedSupport, Runs};
use crate::{BsdfTables, CompilePipeline, Error, KernelSet, SceneLighting, pipeline};

/// Lighting settings of one view, passed with every render of it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ViewLighting {
    /// Light candidates resampled at a path's first vertex beside one of its directional lights, at
    /// most [`MAX_DI_CANDIDATES`].
    pub primary_di_candidates: u32,
    /// Light candidates resampled at its later vertices, at most [`MAX_DI_CANDIDATES`].
    pub bounce_di_candidates: u32,
    /// Share of the first vertex's candidates drawn from the lights that the pixels of a screen
    /// tile near it found in the view's last frame, at most [`MAX_LOCAL_LIGHT_SHARE`]; the rest
    /// come from the scene's light selection. 0 turns the local samplers off, by which the vertex
    /// also knows how much of the directional light reached its own tile.
    pub local_light_share: f32,
    /// BSDF bounces after the first vertex's, at most [`MAX_BOUNCES`]; the last bounce still adds
    /// the emission and sky its ray reaches. Dielectric vertices do not count: a path through
    /// dielectrics has this many bounces after its first opaque vertex or interior scatter. In real
    /// time a path ends at the first strand of hair it reaches from another, in the world cache's
    /// light there. Where the cache has too little of it, and on the paths that fill the cache, a path
    /// among strands, or at the skin under them, goes on for up to [`Self::dielectric_depth`] more
    /// bounces, and ends at the next interior scatter, or the next opaque surface that it doesn't
    /// reach from hair.
    pub max_bounces: u32,
    /// Dielectric and presence vertices a path scatters at, its first included, at least 64 under
    /// the reference. In real time a path has 8 at most at solid glass once it has scattered off a
    /// matte surface. Past them it goes straight on through glass, taking the light the glass
    /// reflects and transmits together, or at a smooth thin wall what it transmits alone, and ends
    /// at any other layer in the world cache's light at that point, where a cell covers it.
    /// In real time also the bounces a path has among strands of hair past [`Self::max_bounces`].
    pub dielectric_depth: u32,
    /// Whether dielectrics with a dispersion (an Abbe number and a dispersion scale above 0)
    /// split light by wavelength. Off, they refract at their IOR at 587.6 nm.
    pub dispersion: bool,
    /// Steps of a walk through a subsurface material or a dense dielectric interior before it
    /// stops and keeps the share it would yet carry out, from 1 to 65,536. The reference walks up
    /// to 65,536 steps and ends a path whose walk reaches them, counting it in
    /// [`LightingStats::capped_walks`](crate::LightingStats::capped_walks).
    pub sss_max_steps: u32,
    /// Which subsurface vertices of a path walk; under the reference, every one.
    pub sss_depth: SubsurfaceDepth,
    /// Share of surface pixels with no layer in front whose path runs, clamped to
    /// [[`MIN_PIXEL_FRACTION`], 1]. Each frame every surface pixel runs its path with this
    /// probability, chosen independently per pixel, and divides the path's estimate by it;
    /// the others keep their emission and add no path. Sky pixels, pixels behind a layer or
    /// in an interior, and the media and guide passes run on every pixel.
    pub pixel_fraction: f32,
    /// Real time only: one pixel of each 4 x 4 block, in an order drawn anew once each has had its
    /// turn, runs its full path each frame, and every other pixel's path ends where its first
    /// bounce ray meets an opaque surface whose world cache cell, or one of the two cells above it,
    /// holds 8 samples of light, taking that light without shading the surface. That surface's own
    /// texture, normal map and glossy light then show only as the cell's mean. A path goes on as
    /// before past a surface that emits, is unlit, may scatter light under it (subsurface) or is a
    /// foliage card, in an interior, and where none of those cells holds as many yet, to which it
    /// then adds its light unless light may reach it through the surfaces of solid glass. A glossy
    /// reflection narrower than the cell goes on too, more often the smoother the surface it left
    /// and the nearer what it meets: always from a mirror, and from roughness 0.5 up only within
    /// three of the cell's edges.
    ///
    /// The full paths fill the cache in place of the update paths: each adds the light it gathers
    /// to the cells of its first four opaque surfaces and the two cells above each, and ends in
    /// the cache at its third surface at the earliest. Update paths still run where
    /// [`Self::pixel_fraction`] is below 1, in scenes with hair or an interior that scatters, or
    /// where paths may split by wavelength, since a path that adds to a cell doesn't split past it
    /// and one that split adds to none. Where light may reach a path through the surfaces of solid glass, one pixel of each
    /// 2 x 2 block takes that light for the block, and one in four of those runs its full path.
    ///
    /// Pixels that report texture footprints and the extra wavelengths of a split path run as
    /// without it, and so does every path under a debug view of the paths, in a scene that may
    /// hold a projected emitter, and until the scene's world cache keeps its light premultiplied
    /// by albedo beside its own. It does from the scene pass after a view first asks for it, for
    /// the scene's life: 24 B more a cell, in a cache made anew, empty.
    pub sparse_paths: bool,
    /// Real time only: a small network that learns while the view renders gives most of its pixels
    /// the light their first surfaces take from others. One pixel of each 4 x 4 block, in an order
    /// drawn anew once each has had its turn, runs its whole path and teaches it; the paths of the
    /// others end past the shadow rays of their first surface. Shadows, emitters and light through
    /// the surfaces of solid glass onto what the camera sees stay the paths' own, as do the
    /// reflections of surfaces under a roughness of 0.3. Metals, hair, what light scatters under
    /// (subsurface) and what the camera sees through a layer run whole paths in every pixel.
    ///
    /// It pays where paths are dear, as among foliage: elsewhere its passes can take longer than the
    /// paths they save. Bounced light then lags a change by some frames, so caustics and soft shadows
    /// of light past the first surface blur where what casts them moves. In the first 64 frames and
    /// after a camera cut every path runs whole while the network learns the view, whose memory takes
    /// about 100 MB and 48 B a pixel. A view that sets it runs without [`Self::sparse_paths`], and
    /// without it under a debug view of the paths.
    pub learned_light: bool,
    /// The dielectric whose interior holds the eye; each pixel flips it at every dielectric
    /// surface between the eye and its near-plane point, so a near plane straddling the
    /// surface works. The froxels then hold its absorption and scattering in place of the
    /// scene's medium up to the surface leaving it.
    pub camera_medium: Option<MaterialId>,
    /// How the view's media are integrated.
    pub media: MediaSettings,
    /// How the ray reconstruction guides are written.
    pub guides: GuideSettings,
    /// What the view's radiance target shows.
    pub debug_view: LightingDebugView,
    /// Accumulation reference instead of the real-time path. Its view's radiance target is at
    /// [`LightingView::radiance_format`]`(true)`. Its paths trace camera rays of their own.
    pub reference: Option<ReferenceSettings>,
    /// The sample set the view's draws come from: renders that differ only in their seed show
    /// independent noise of the same image, but for the scene's light tiles and other draws its
    /// views share, which follow the scene's frame. The scene's light feedback and caustic photon
    /// weights adapt over its frames whatever the seed, so independent runs of one scene call
    /// [`crate::SceneLighting::reset_history`] between them.
    pub seed: u32,
    /// Whether the path kernels are compiled for what the scene and these settings may meet,
    /// which changes no result. Each new mix of features compiles its own pipelines, for
    /// seconds on a first run; `false` runs the pipelines that hold every feature, which a run
    /// over many small scenes compiles once.
    pub specialize: bool,
    /// Whether each source's path launches ("view paths", "full paths", those of the view's that
    /// run for a whole block of pixels, "update paths", "replayed paths", those of the view's that run
    /// again, "caustic photons"), the caustic resolve,
    /// each froxel kernel ("froxel trace" and so on) and each light reuse kernel ("light reuse
    /// initial" and so on) record in a pass of their own, so pass timings tell them apart.
    pub stage_passes: bool,
    /// The view sees by its camera rays ([`orr_scene::Frame::traced_view`]), which find the
    /// surfaces its paths start on in the scene's ray tracing geometry; else by a raster of the
    /// scene ([`orr_scene::Frame::raster_view_with`]).
    pub traced_primary: bool,
    /// Reuse of light samples at the paths' first vertices across pixels and frames; `None`
    /// draws each vertex's [`Self::primary_di_candidates`] afresh. Real-time paths that start
    /// on the G-buffer take it, but the full paths of [`Self::sparse_paths`], which fill the
    /// world cache.
    pub light_reuse: Option<LightReuse>,
}

/// How a real-time view's first vertices reuse light samples (ReSTIR DI): each G-buffer pixel
/// keeps a reservoir of the light it resamples from its own [`Self::candidates`], the reservoir
/// its surface held last frame and its neighbors', and its path's first vertex takes the
/// reservoir's sample as its lone candidate in place of drawing
/// [`ViewLighting::primary_di_candidates`]. Directional lights stay out of it.
///
/// Raw frames lose much of their noise to it. After a denoiser it pays for its time where
/// thousands of small lights light the view; with a few hundred, fresh candidates alone come out as
/// well and follow changes in the light sooner.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LightReuse {
    /// Light candidates each pixel draws afresh each frame, from 1 to [`MAX_DI_CANDIDATES`].
    pub candidates: u32,
    /// Whether a pixel resamples with the reservoir its surface held last frame.
    pub temporal: bool,
    /// Neighbors a pixel resamples with, at most [`MAX_REUSE_NEIGHBORS`], which a pixel without
    /// history takes; 0 for none.
    pub neighbors: u32,
    /// How far in pixels a pixel's neighbors lie at most.
    pub radius: f32,
    /// Most samples' worth of confidence a reservoir carries into the next frame.
    pub confidence_cap: f32,
    /// Whether a pixel's reservoir drops its sample where the path's own shadow ray finds it
    /// blocked, so that later frames and neighbors do not take it again. It costs no rays. Without
    /// it the reuse is unbiased, and noisier near shadows, where blocked samples repeat over
    /// frames. With it the lit side of shadow edges darkens a little: the weights that share a
    /// sample out among the pixels that could have drawn it see no shadows. A light that an
    /// occluder uncovers also takes some frames to come back in full, more for a larger
    /// [`Self::confidence_cap`].
    pub drop_blocked: bool,
    /// Most chance, reached at [`Self::confidence_cap`], that a pixel's path takes the sample its
    /// own candidates gave this frame in place of the reused one, which breaks up the patterns
    /// reuse repeats across pixels and frames for a denoiser to tell from the image. The default
    /// suits MetalFX. DLSS Ray Reconstruction, which keeps such patterns for longer, does better
    /// with about 0.6.
    pub decorrelation: f32,
}

/// Most neighbors [`LightReuse::neighbors`] takes.
pub const MAX_REUSE_NEIGHBORS: u32 = RESTIR_MAX_NEIGHBORS;

impl Default for LightReuse {
    fn default() -> Self {
        Self {
            candidates: 4,
            temporal: true,
            neighbors: 1,
            radius: 10.0,
            confidence_cap: 10.0,
            drop_blocked: true,
            decorrelation: 0.1,
        }
    }
}

impl ViewLighting {
    /// Whether the reference's camera rays each draw their own point of their pixel, through a
    /// [`ThinLens`] with an aperture. A pinhole's pass through the point the raster's jitter
    /// samples, from the near plane, as the G-buffer's do.
    pub fn traces_lens(&self) -> bool {
        self.reference
            .and_then(|r| r.lens)
            .is_some_and(|l| l.aperture_radius > 0.0)
    }

    /// An error where the reference's lens's focus distance is not finite and above 0 or its
    /// aperture radius not finite and at least 0.
    pub fn check_reference(&self) -> Result<(), Error> {
        let Some(reference) = self.reference else {
            return Ok(());
        };
        if reference.lens.is_some_and(|l| {
            !l.focus_distance.is_finite()
                || l.focus_distance <= 0.0
                || !l.aperture_radius.is_finite()
                || l.aperture_radius < 0.0
        }) {
            return Err(Error::Settings(
                "a thin lens takes a finite focus_distance above 0 and a finite aperture_radius of at least 0",
            ));
        }
        Ok(())
    }
}

impl Default for ViewLighting {
    fn default() -> Self {
        Self {
            primary_di_candidates: 8,
            bounce_di_candidates: 4,
            local_light_share: 0.5,
            max_bounces: 3,
            dielectric_depth: 16,
            dispersion: true,
            sss_max_steps: 64,
            sss_depth: SubsurfaceDepth::Every,
            pixel_fraction: 1.0,
            sparse_paths: false,
            learned_light: false,
            camera_medium: None,
            media: MediaSettings::default(),
            guides: GuideSettings::default(),
            debug_view: LightingDebugView::None,
            reference: None,
            seed: 0,
            specialize: true,
            stage_passes: false,
            traced_primary: true,
            light_reuse: None,
        }
    }
}

/// How a view writes its ray reconstruction guides.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct GuideSettings {
    /// Pixels with a linear roughness below this take the motion of their mirror reflection
    /// in [`LightingView::specular_motion`]; others take their surface's motion.
    pub specular_motion_roughness: f32,
}

impl Default for GuideSettings {
    fn default() -> Self {
        Self {
            specular_motion_roughness: 0.25,
        }
    }
}

/// What a view's radiance target shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LightingDebugView {
    /// The view's radiance.
    #[default]
    None,
    /// Light reaching the first vertex directly: its emission, next-event estimation there
    /// and the emission and sky its BSDF ray reaches.
    DirectOnly,
    /// Everything [`DirectOnly`](Self::DirectOnly) leaves out.
    IndirectOnly,
    /// Light through next-event estimation alone, unweighted.
    NeeOnly,
    /// Light through BSDF rays alone, unweighted.
    BsdfOnly,
    /// Rays traced per pixel in red, and 1 in green where the path's radiance was not
    /// finite.
    RaysPerPixel,
    /// The first vertex's ray origin offset in m, in red.
    RayOriginBias,
    /// The world cache's radiance at the first vertex, as a path ending there would add it;
    /// 0 where no resolved cell covers it.
    WorldCache,
    /// The first vertex's world cache level in red, 1 in green where a resolved cell covers
    /// it, and a hash of its cell in blue.
    WorldCacheLod,
    /// A ray reconstruction guide as the guide resolve computed it, before its target's
    /// quantization; alpha is 1 on surfaces.
    Guide(GuideKind),
    /// On pixels whose first layer is a dielectric: its reflection's share of the layer's
    /// albedo in red, its transmission's in green, and the path's dielectric vertices over
    /// [`dielectric_depth`](ViewLighting::dielectric_depth) in blue.
    DielectricLayer,
    /// The media's in-scatter over each pixel's camera segment alone. Under the reference, whose
    /// paths take the linked medium's in-scatter themselves, the linked medium's is its single
    /// scattering, marched per pixel with next-event estimation.
    Media,
    /// The froxel volume: each pixel's media transmittance in red, its depth as a share of
    /// the froxel slices in green, and a checker of the froxel columns in blue.
    Froxels,
    /// Light leaving through walks of subsurface materials and dielectric interiors: what each
    /// walk's exit and the path after it add.
    Subsurface,
    /// What the first vertex gathers of the caustic photons' light, from the scene's grid or a
    /// reference view's map.
    Caustics,
    /// Each pixel's camera ray traced against the scene's acceleration structure as the path
    /// rays meet it, in place of the radiance; the paths run as without a debug view.
    Traced(TracedKind),
}

/// What a [`LightingDebugView::Traced`] view shows of each pixel's traced camera ray, which
/// meets opaque, alpha-tested and dielectric geometry unless its kind says otherwise.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TracedKind {
    /// Gray falling with the hit's distance, blue where the ray leaves the scene.
    Distance,
    /// The hit's geometric normal, `0.5 n + 0.5`.
    Normal,
    /// Red where the traced hit lies nearer than the drawn surface by more than the first
    /// vertex's ray origin offset, green where it lies farther, magenta where the ray leaves
    /// where the G-buffer has a surface, cyan where it hits where the G-buffer has none; dark gray
    /// where they agree.
    Disagreement,
    /// The drawn first vertex's ray toward the scene's first directional light, from the origin
    /// the paths give it, against opaque and alpha-tested geometry: white by the cosine where it
    /// leaves the scene, dark red where something blocks it, dark blue on faces turned away.
    Sun,
    /// How much of each pixel the edges of the structure's own triangles cover, from 0 to 1, to lay
    /// over [`Lit`](Self::Lit) or the view's image. The edges of triangles too small to tell apart
    /// fade.
    Wireframe,
    /// The structure's triangles as gray surfaces that a white sky lights evenly, from 0 to 1. Its
    /// paths differ every frame, so frames of a still view average to a smooth one.
    Lit,
    /// A flat color per cluster of the structure, which it keeps from frame to frame. A pixel is the
    /// mean of several rays, as in the kinds below, and the sky is [`Lit`](Self::Lit)'s.
    Clusters,
    /// The hit's shading normal with its maps in the view's axes, x right, y up and z toward the
    /// viewer: `0.5 n + 0.5` as linear Rec. 709.
    ViewNormal,
    /// The hit's base color, a metal's too, without light. Rays pass through dielectrics to the
    /// surface behind them.
    BaseColor,
}

/// Whether the paths run a debug view of their own.
fn path_debug(view: LightingDebugView) -> bool {
    !matches!(view, LightingDebugView::None | LightingDebugView::Traced(_))
}

/// A ray reconstruction guide, as [`LightingDebugView::Guide`] shows it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GuideKind {
    /// Diffuse albedo, subsurface included ([`LightingView::diffuse_albedo`]).
    DiffuseAlbedo,
    /// Specular albedo ([`LightingView::specular_albedo`]).
    SpecularAlbedo,
    /// $0.5 n + 0.5$.
    Normal,
    /// Linear roughness in every channel.
    Roughness,
    /// Previous uv minus current uv in red and green.
    SpecularMotion,
}

/// The accumulation reference: no world cache, no Russian roulette before 64 bounces nor in the
/// searches for light through solid glass, a walk at every subsurface vertex of up to the most
/// steps, light leaving a dense interior by its way out's ray alone, and camera rays traced through
/// a pinhole, or a thin lens for depth-of-field references, in place of the G-buffer's first
/// vertex, whose surface and emission the raster packs. Its paths fly through the linked medium and
/// scatter in it as often as it scatters them, to each ray's hit or, where a ray escapes, to the
/// scene's [`near_range`](crate::SceneLightingSettings::near_range), and take the environment by
/// their rays alone, at its exact radiance (`IEnvironment::reference_radiance`), which an
/// atmosphere draws by path tracing its own medium. Of an environment that holds the medium an
/// escaping ray takes out the share that the scene's geometry blocks within 32 km, by shadow rays
/// that follow its light back through its scatterings; light the geometry reflects into the medium
/// there is left out. Each frame the view traces caustic photons of
/// its own into a map that holds that frame's alone, gathered within a radius that shrinks every
/// frame as progressive photon mapping's.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ReferenceSettings {
    /// The lens the camera rays are traced through; [`None`] is a pinhole.
    pub lens: Option<ThinLens>,
    /// Photons each frame, at most [`crate::MAX_PHOTONS`]; 0 leaves caustics to BSDF rays, as
    /// does a scene whose [`crate::CausticSettings::photons`] is 0, since its scene pass weighs
    /// where the photons start.
    pub photons: u32,
    /// The gather radius of the first frame after a history reset or a move of the camera, m.
    pub photon_radius: f32,
}

impl Default for ReferenceSettings {
    fn default() -> Self {
        Self {
            lens: None,
            photons: 1 << 20,
            photon_radius: 0.008,
        }
    }
}

/// A thin lens at the eye. Each frame traces every pixel's first ray from a point of the
/// aperture disc through a jittered point of the pixel on the focal plane, which stays
/// fixed. An aperture of 0 is a pinhole, whose rays start at the near plane and pass through
/// the point of the pixel the raster's jitter samples.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ThinLens {
    /// m.
    pub aperture_radius: f32,
    /// m along the view axis, above 0.
    pub focus_distance: f32,
}

/// The lens of a reference with no [`ThinLens`]: a pinhole, whose rays pass any focal plane in
/// front of the eye alike.
const PINHOLE: ThinLens = ThinLens {
    aperture_radius: 0.0,
    focus_distance: 1.0,
};

/// Largest [`ViewLighting::local_light_share`]: the scene's selection keeps a share, so every
/// light stays reachable.
pub const MAX_LOCAL_LIGHT_SHARE: f32 = 0.9;

/// Smallest [`ViewLighting::pixel_fraction`].
pub const MIN_PIXEL_FRACTION: f32 = 1.0 / 16.0;

/// Largest [`ViewLighting::max_bounces`]: the vertices a path's state counts, less its first and
/// the last bounce's hit, which scatters nothing and must count past the others to end the path.
pub const MAX_BOUNCES: u32 = HOT_DEPTH_MASK - 2;

/// Most light candidates [`ViewLighting::primary_di_candidates`] and
/// [`ViewLighting::bounce_di_candidates`] may ask for.
pub const MAX_DI_CANDIDATES: u32 = 0xffff;

/// Pixels per side of the screen tiles that share a local light sampler (`light_sampling`'s
/// `LOCAL_TILE`).
const LOCAL_TILE: u32 = 16;

/// Bounces from which Russian roulette may end a path: after the first, or 64 in the
/// reference.
const ROULETTE_DEPTH: u32 = 1;
const REFERENCE_ROULETTE_DEPTH: u32 = 64;

/// The update paths a view of a scene with hair traces at least, in its scene's first view of a frame:
/// view paths end deep in hair in light that only these find (`cache_deep_normal`). A cell there covers
/// about the same part of the picture whatever the view's pixels, so a small view needs as many paths
/// as a large one. With half as many a coat of fur came out up to 2.2% too dark, with an eighth 3.5%.
const HAIR_UPDATE_PATHS: u32 = 32_000;

/// The layer vertices a reference path takes at least: a ray through a solid can take many.
const REFERENCE_DIELECTRIC_DEPTH: u32 = 64;

/// The steps a reference walk takes at most. The reference ends a path whose walk reaches them
/// instead of keeping the subsurface table's share, and its walks end by Russian roulette on
/// their throughput, so only a medium that absorbs nothing walks this far.
const REFERENCE_SSS_STEPS: u32 = 1 << 16;

/// The layer vertices `lighting`'s paths and dielectric guides take.
fn dielectric_depth(lighting: &ViewLighting) -> u32 {
    if lighting.reference.is_some() {
        lighting.dielectric_depth.max(REFERENCE_DIELECTRIC_DEPTH)
    } else {
        lighting.dielectric_depth
    }
}

/// `PathRoot::bounces` of `lighting`'s paths in a scene that may hold `features`: in real time more
/// among strands of hair, since light in fur scatters off many of them before it leaves.
fn path_bounces(lighting: &ViewLighting, features: SceneFeatures) -> u32 {
    let more = if lighting.reference.is_none() && features.contains(SceneFeatures::HAIR) {
        lighting.dielectric_depth
    } else {
        0
    };
    let strands = lighting.max_bounces.saturating_add(more).min(MAX_BOUNCES);
    lighting.max_bounces | strands << 16
}

/// `path`'s `DIELECTRIC_REFERENCE`, `DIELECTRIC_DEBUG_LAYER`, `DIELECTRIC_DISPERSION` and
/// `DIELECTRIC_FROST`.
const DIELECTRIC_REFERENCE: u32 = 1;
const DIELECTRIC_DEBUG_LAYER: u32 = 2;
const DIELECTRIC_DISPERSION: u32 = 4;
const DIELECTRIC_FROST: u32 = 8;
/// `path`'s `DIELECTRIC_LINKED_MEDIUM`.
const DIELECTRIC_LINKED_MEDIUM: u32 = 16;

/// Opaque vertices a photon goes on from at most, the mirrors of its chain: as a path's bounces,
/// it meets one more, the surface after them (`iteration_runs`).
const PHOTON_BOUNCES: u32 = 16;

/// `PathRoot::bounces` of the photons in a scene that may hold `features`: none where no caster
/// lies at an opaque vertex, so a photon meets only the surface after its chain.
fn photon_bounces(features: SceneFeatures) -> u32 {
    if features.contains(SceneFeatures::OPAQUE_CASTERS) {
        PHOTON_BOUNCES | PHOTON_BOUNCES << 16
    } else {
        0
    }
}

/// The reference photon map's cell offset in frame `index` of sample set `seed`, in $[0, 1)^3$ of
/// a cell.
fn photon_offset(index: u32, seed: u32) -> [f32; 3] {
    let mix = |mut h: u32| {
        h ^= h >> 16;
        h = h.wrapping_mul(0x7FEB_352D);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846C_A68B);
        h ^ (h >> 16)
    };
    // Hashed before the seed joins, so nearby frames and seeds do not repeat each other's offsets.
    let mut h = mix(index) ^ seed.wrapping_mul(0x85EB_CA6B);
    [0u32; 3].map(|_| {
        h = mix(h);
        (h >> 8) as f32 / (1u32 << 24) as f32
    })
}

/// `MATERIAL_NONE`.
pub(crate) const NO_MATERIAL: u32 = u32::MAX;

/// A [`LightingView`] target and its storage view.
struct Target {
    texture: Texture,
    store: StorageImageIndex,
}

/// A frame's light feedback: written by its view dispatch, read by the next frame's local
/// samplers.
struct Feedback {
    target: Target,
    sampled: TextureIndex,
    /// The scene's light tables when the feedback was written, which its ids of emissive
    /// entries and of the environment follow.
    tables: LightTables,
}

/// A target the view holds only while a feature is on, with its own image slots.
struct OptionalTarget {
    texture: Texture,
    store: StorageImageIndex,
    sampled: TextureIndex,
    _slots: ImageSlots,
}

impl OptionalTarget {
    fn new(device: &Device, format: Format, extent: [u32; 2], name: &str) -> Result<Self, Error> {
        let desc = TextureDesc::d2(
            format,
            extent[0],
            extent[1],
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        );
        let texture = device.create_texture(&desc, TextureMemory::Dedicated, name)?;
        let view = orr_gpu::ViewDesc::default();
        let mut slots = ImageSlots::new(device);
        Ok(Self {
            store: slots.storage(&texture, &view)?,
            sampled: slots.sampled(&texture, &view)?,
            texture,
            _slots: slots,
        })
    }
}

/// The background layer behind out-of-focus foreground and the frame the background dispatch
/// last wrote it.
struct DofLayer {
    target: OptionalTarget,
    frame: u64,
}

/// A pixel's front layer over the G-buffer: one 64-bit word per pixel, so that a fragment's
/// depth and motion enter together and overlapping fragments in any order leave the nearest,
/// and the targets the words resolve into.
struct OverlayFront {
    words: Allocation<u64>,
    depth: OptionalTarget,
    motion: OptionalTarget,
    weight: OptionalTarget,
    roots: Ring<OverlayFrontRoot>,
    frame: u64,
}

impl OverlayFront {
    fn new(device: &Device, extent: [u32; 2]) -> Result<Self, Error> {
        let words = device_local(
            device,
            u64::from(extent[0]) * u64::from(extent[1]),
            "overlay front words",
        )?;
        let depth = OptionalTarget::new(device, Format::R32Float, extent, "overlay depth")?;
        let motion = OptionalTarget::new(device, Format::Rg16Float, extent, "overlay motion")?;
        let weight = OptionalTarget::new(device, Format::R16Float, extent, "overlay weight")?;
        Ok(Self {
            words,
            depth,
            motion,
            weight,
            roots: Ring::new(device, "overlay front roots")?,
            frame: 0,
        })
    }

    fn dispatch(
        &mut self,
        list: &mut CommandList<'_>,
        pipeline: &ComputePipeline,
        name: &'static str,
        [w, h]: [u32; 2],
        overlay: TextureIndex,
        turning: GpuPtr<u32>,
    ) {
        // The frame's clear and resolve share a root: the clear reads nothing the resolve changes.
        let root = self.roots.write(
            (self.frame % FRAME_SLOTS as u64) as usize,
            OverlayFrontRoot {
                words: self.words.gpu(),
                depth: self.depth.store,
                motion: self.motion.store,
                weight: self.weight.store,
                overlay,
                width: w,
                height: h,
                turning,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let [gx, gy, _] = pipeline.workgroup();
        list.begin_pass(name, false);
        list.dispatch(pipeline, root, [w.div_ceil(gx), h.div_ceil(gy), 1]);
        list.end_pass();
    }
}

/// Arena names of a [`LightingView`]'s targets.
const RADIANCE: &str = "radiance";
const DIFFUSE_ALBEDO: &str = "diffuse albedo";
const SPECULAR_ALBEDO: &str = "specular albedo";
const NORMAL_ROUGHNESS: &str = "normal roughness";
const SPECULAR_MOTION: &str = "specular motion";
const RR_DEPTH: &str = "rr depth";
const RR_MOTION: &str = "rr motion";
const DOF_GUIDE: &str = "dof guide";
const ROUGHNESS: &str = "roughness";
const SPECULAR_HIT_DISTANCE: &str = "specular hit distance";
const MEDIUM_GUIDE: &str = "medium guide";

/// Extra targets for a view's ray reconstruction guides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtraGuides {
    /// Linear roughness on its own, apart from the normal.
    pub roughness: bool,
    /// The distance to each pixel's mirror reflection.
    pub specular_hit_distance: bool,
    /// How much each pixel's radiance changed in ways the other guides don't show.
    pub depth_of_field: bool,
    /// How much farther each pixel's surface was in the last frame.
    pub depth_change: bool,
    /// The medium's contribution to the guides, for reconstruction or a guide debug view
    /// with [`SceneFeatures::MEDIUM_LAYER`].
    pub medium_layer: bool,
}

/// What the passes after ray reconstruction and the consumer read.
const RADIANCE_TO_FRAME_END: Span = Span::new(ViewStep::Lighting, ViewStep::After);
const GUIDE_TO_FRAME_END: Span = Span::new(ViewStep::Guides, ViewStep::After);
/// Ray reconstruction reads it, and then the exposure meter, for where the sky is black.
const RADIANCE_TO_METER: Span = Span::new(ViewStep::Lighting, ViewStep::Exposure);
/// What only ray reconstruction reads.
const GUIDE_TO_RECONSTRUCTION: Span = Span::new(ViewStep::Guides, ViewStep::Rr);

/// The view's targets in its arena, taken at one layout.
struct Targets {
    generation: u64,
    radiance: ArenaTexture,
    diffuse_albedo: ArenaTexture,
    specular_albedo: ArenaTexture,
    normal_roughness: ArenaTexture,
    specular_motion: ArenaTexture,
    depth: ArenaTexture,
    motion: ArenaTexture,
    /// Held for a reconstruction that reads them ([`ExtraGuides`]).
    dof_guide: Option<ArenaTexture>,
    roughness: Option<ArenaTexture>,
    specular_hit_distance: Option<ArenaTexture>,
    depth_change: Option<ArenaTexture>,
    /// Held for ray reconstruction of a scene whose medium has a layer of its own.
    medium_guide: Option<ArenaTexture>,
}

impl Targets {
    fn take(arena: &ViewArena) -> Result<Self, Error> {
        let get = |name| {
            arena.texture(name).cloned().ok_or_else(|| {
                Error::Gpu(orr_gpu::Error::Invalid(format!(
                    "the view's arena holds no {name} target"
                )))
            })
        };
        Ok(Self {
            generation: arena.generation(),
            radiance: get(RADIANCE)?,
            diffuse_albedo: get(DIFFUSE_ALBEDO)?,
            specular_albedo: get(SPECULAR_ALBEDO)?,
            normal_roughness: get(NORMAL_ROUGHNESS)?,
            specular_motion: get(SPECULAR_MOTION)?,
            depth: get(RR_DEPTH)?,
            motion: get(RR_MOTION)?,
            dof_guide: arena.texture(DOF_GUIDE).cloned(),
            roughness: arena.texture(ROUGHNESS).cloned(),
            specular_hit_distance: arena.texture(SPECULAR_HIT_DISTANCE).cloned(),
            depth_change: arena.texture(DEPTH_CHANGE).cloned(),
            medium_guide: arena.texture(MEDIUM_GUIDE).cloned(),
        })
    }
}

/// One view's lighting targets at its render extent, which are ray reconstruction's inputs
/// and live in the view's arena, and its history; kept with the view's history.
pub struct LightingView {
    device: Device,
    extent: [u32; 2],
    targets: Targets,
    feedback: [Feedback; 2],
    /// The feedback the next view dispatch writes; the other holds the last frame's.
    feedback_index: usize,
    /// No dispatch has used the feedback yet.
    feedback_new: bool,
    local: Allocation<LocalLights>,
    local_tiles: [u32; 2],
    _slots: ImageSlots,
    /// What the froxel light pass and the paths take in turn, and the views beside this one.
    pub(crate) scratch: Scratch,
    /// The last frame's layer guides, where it ran them.
    layers: Option<Layers>,
    layer_tile_roots: Ring<LayerTilesRoot>,
    local_roots: Ring<local::Root>,
    guide_roots: Ring<GuideRoot>,
    frost_roots: Ring<FrostRoot>,
    /// The last frame that ran update paths.
    fed: Option<u64>,
    previous: Option<ViewDesc>,
    /// [`SceneLighting::resets`] at the last [`Self::begin`].
    scene_resets: u64,
    history_reset: bool,
    /// The camera's pose or projection changed at the last [`Self::begin`], which starts a
    /// reference's photon map over.
    camera_moved: bool,
    pub(crate) media: MediaView,
    dof: Option<DofLayer>,
    overlay_front: Option<OverlayFront>,
    /// The reference's photon map, while the view traces one.
    photon_map: Option<PhotonMap>,
    /// What the view's paths keep in the pipeline, made at their first frame.
    launched: LaunchMemory,
    /// The pipelines the view's last frame launched paths through, kept until its next.
    launched_ran: LaunchedRan,
    /// The pipeline the view's last frame walked its froxels' jobs through, kept until its next.
    froxels_walked: Option<Arc<MaskSet<PathPipeline>>>,
    /// What the view's light reuse keeps, while it runs ([`reuses_lights`]).
    reuse: Option<ReuseMemory>,
    /// What the view's learned light keeps, while it runs ([`learned_light`]).
    learned: Option<LearnedLight>,
    /// The view's history started over at the last [`Self::begin`], but for a camera cut alone.
    started_over: bool,
}

/// What a view's light reuse ([`LightReuse`]) keeps per pixel: the reservoirs each frame leaves
/// for the next and the initial pass's, which the spatial pass reads, the surface records of
/// this frame and the last, which take turns, and the first lights the paths take.
struct ReuseMemory {
    temporal: Allocation<Reservoir>,
    surfaces: [Allocation<SurfaceRecord>; 2],
    /// Each pixel's first light, which its path's first vertex takes, then the reservoirs the
    /// frame leaves for the next, which the paths' shadow rays empty (`kept_reservoirs`).
    first_lights: Allocation<FirstLight>,
    /// The record this frame writes.
    current: usize,
}

impl ReuseMemory {
    fn new(device: &Device, pixels: u64) -> Result<Self, Error> {
        Ok(Self {
            temporal: device_local(device, pixels, "reuse reservoirs")?,
            surfaces: [
                device_local(device, pixels, "reuse surfaces")?,
                device_local(device, pixels, "reuse surfaces")?,
            ],
            first_lights: device_local(
                device,
                pixels
                    + (pixels * size_of::<Reservoir>() as u64)
                        .div_ceil(size_of::<FirstLight>() as u64),
                "first lights",
            )?,
            current: 0,
        })
    }
}

/// The pipelines a view's frame launched its sources' paths through: what the view asked them
/// to hold, and each one it ran, held until the view's next frame so that it outlives the
/// commands that run it.
#[derive(Default)]
struct LaunchedRan {
    asked: u128,
    held: Vec<Arc<MaskSet<PathPipeline>>>,
}

impl LightingView {
    /// The targets a view's arena holds for its [`LightingView`] at `extent`. With
    /// `reconstructed`, ray reconstruction's output replaces the radiance after it for all but the
    /// exposure meter, later passes read lighting's depth and motion, and the view holds the `extra`
    /// guides. A guide debug view also takes [`ExtraGuides::medium_layer`] where the scene has
    /// that layer. A view whose paths are the accumulation reference
    /// ([`ViewLighting::reference`]) holds its radiance at [`Self::radiance_format`]`(true)`.
    pub fn requests(
        extent: [u32; 2],
        reconstructed: bool,
        reference: bool,
        extra: ExtraGuides,
    ) -> Vec<ArenaRequest> {
        let (radiance, surface) = if reconstructed {
            (RADIANCE_TO_METER, GUIDE_TO_FRAME_END)
        } else {
            (RADIANCE_TO_FRAME_END, GUIDE_TO_RECONSTRUCTION)
        };
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let d2 = |format| TextureDesc::d2(format, extent[0], extent[1], usage);
        let guide = |name, format| ArenaRequest::texture(name, d2(format), GUIDE_TO_RECONSTRUCTION);
        let mut requests = vec![
            ArenaRequest::texture(RADIANCE, d2(Self::radiance_format(reference)), radiance),
            guide(DIFFUSE_ALBEDO, Format::Rgba16Float),
            guide(SPECULAR_ALBEDO, Format::Rgba16Float),
            guide(NORMAL_ROUGHNESS, Format::Rgba16Float),
            guide(SPECULAR_MOTION, Format::Rg16Float),
            ArenaRequest::texture(RR_DEPTH, d2(Format::R32Float), surface),
            ArenaRequest::texture(RR_MOTION, d2(Format::Rg16Float), surface),
        ];
        if reconstructed {
            if extra.depth_of_field {
                requests.push(guide(DOF_GUIDE, Format::R16Float));
            }
            if extra.roughness {
                requests.push(guide(ROUGHNESS, Format::R16Float));
            }
            if extra.specular_hit_distance {
                requests.push(guide(SPECULAR_HIT_DISTANCE, Format::R16Float));
            }
            if extra.depth_change {
                let span = Span::new(ViewStep::Raster, ViewStep::Rr);
                requests.push(ArenaRequest::texture(
                    DEPTH_CHANGE,
                    d2(Format::R16Float),
                    span,
                ));
            }
        }
        if extra.medium_layer {
            requests.push(ArenaRequest::texture(
                MEDIUM_GUIDE,
                d2(Format::Rgba32Float),
                Span::new(ViewStep::Lighting, ViewStep::Guides),
            ));
        }
        requests
    }

    /// A view over the targets `arena` holds from [`Self::requests`], at their extent, whose passes
    /// take `scratch` in turn with those of the other views made over it.
    pub fn new(
        device: &Device,
        arena: &ViewArena,
        scratch: &LightingScratch,
    ) -> Result<Self, Error> {
        let targets = Targets::take(arena)?;
        let [w, h, _] = targets.radiance.texture().desc().extent;
        let extent = [w, h];
        let mut slots = ImageSlots::new(device);
        let mut target = |format, name: &str| -> Result<Target, Error> {
            let desc = TextureDesc::d2(
                format,
                extent[0],
                extent[1],
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            );
            let texture = device.create_texture(&desc, TextureMemory::Dedicated, name)?;
            let store = slots.storage(&texture, &orr_gpu::ViewDesc::default())?;
            Ok(Target { texture, store })
        };
        let feedback_targets = [
            target(Format::Rg32Uint, "light feedback")?,
            target(Format::Rg32Uint, "light feedback")?,
        ];
        let mut sampled_view = |texture: &Texture| -> Result<TextureIndex, Error> {
            Ok(slots.sampled(texture, &orr_gpu::ViewDesc::default())?)
        };
        let [a, b] = feedback_targets;
        let feedback = [
            Feedback {
                sampled: sampled_view(&a.texture)?,
                target: a,
                tables: LightTables::default(),
            },
            Feedback {
                sampled: sampled_view(&b.texture)?,
                target: b,
                tables: LightTables::default(),
            },
        ];
        // The tile grid moves by up to a tile each frame, so it spans one tile more each way.
        let local_tiles = extent.map(|e| e.div_ceil(LOCAL_TILE) + 1);
        let local = device_local(
            device,
            u64::from(local_tiles[0]) * u64::from(local_tiles[1]),
            "local light samplers",
        )?;
        Ok(Self {
            device: device.clone(),
            extent,
            targets,
            feedback,
            feedback_index: 0,
            feedback_new: true,
            fed: None,
            local,
            local_tiles,
            _slots: slots,
            scratch: Scratch::new(device, scratch),
            layers: None,
            layer_tile_roots: Ring::new(device, "layer tile roots")?,
            local_roots: Ring::new(device, "local light sampler roots")?,
            guide_roots: Ring::new(device, "guide roots")?,
            frost_roots: Ring::new(device, "frosted glass roots")?,
            previous: None,
            scene_resets: 0,
            history_reset: true,
            camera_moved: false,
            launched: LaunchMemory::default(),
            launched_ran: LaunchedRan::default(),
            froxels_walked: None,
            reuse: None,
            learned: None,
            started_over: true,
            media: MediaView::new(device)?,
            dof: None,
            overlay_front: None,
            photon_map: None,
        })
    }

    /// Takes the targets again after `arena` was laid out anew, at the view's extent.
    pub fn bind(&mut self, arena: &ViewArena) -> Result<(), Error> {
        if self.targets.generation != arena.generation() {
            self.targets = Targets::take(arena)?;
        }
        Ok(())
    }

    /// The render extent of the view's targets, in pixels.
    pub fn extent(&self) -> [u32; 2] {
        self.extent
    }

    /// Starts the view's frame and settles its history reset. A camera cut
    /// ([`camera_cut`](orr_scene::ViewDesc::camera_cut)), a change of scene or output extent, the
    /// view's first frame and [`SceneLighting::reset_history`] since the view's last frame each
    /// set it. A camera that moves without a cut, however far, keeps the history: what reads it
    /// reprojects through the last frame's camera and drops what no longer lines up. A camera cut
    /// also starts exposure over, and ray reconstruction's history is in pre-exposed units. Call
    /// once per frame, after the scene's [`SceneLighting::record`] and before the view's lighting
    /// records; returns [`Self::history_reset`].
    pub fn begin(&mut self, scene: &SceneLighting, desc: &ViewDesc) -> bool {
        let continues = self
            .previous
            .is_some_and(|p| p.scene == desc.scene && p.output_extent == desc.output_extent);
        let scene_resets = scene.resets();
        self.started_over = !continues || scene_resets != self.scene_resets;
        self.history_reset = self.started_over || desc.camera_cut;
        self.camera_moved = self.previous.is_some_and(|p| {
            p.position != desc.position
                || p.rotation != desc.rotation
                || p.projection != desc.projection
        });
        self.scene_resets = scene_resets;
        self.previous = Some(*desc);
        self.history_reset
    }

    /// Has the view's next frame reset its history: the work of `frame`, its last, was never
    /// submitted, or not whole.
    pub fn lost(&mut self, frame: u64) {
        self.previous = None;
        self.fed.take_if(|fed| *fed == frame);
        self.media.lost(frame);
    }

    /// Whether ray reconstruction drops its history this frame (its `InReset`), as
    /// [`Self::begin`] settled it.
    pub fn history_reset(&self) -> bool {
        self.history_reset
    }

    /// The view's local light samplers as its last paths built them, one per screen tile row
    /// by row, and the tiles in a row and the rows.
    #[doc(hidden)]
    pub fn local_lights(&self) -> (GpuPtr<LocalLights>, [u32; 2]) {
        (self.local.gpu(), self.local_tiles)
    }

    /// The radiance's format: RGBA16F, which the HDR ceiling keeps every value under, or for
    /// the accumulation reference RGBA32F, whose paths write their samples without the ceiling,
    /// so a sample above it, an infinite one and a NaN reach the image as they are.
    pub fn radiance_format(reference: bool) -> Format {
        if reference {
            Format::Rgba32Float
        } else {
            Format::Rgba16Float
        }
    }

    /// Pre-exposed noisy radiance at [`Self::radiance_format`]; alpha is 1 where the G-buffer
    /// holds a surface.
    pub fn radiance(&self) -> &Texture {
        self.targets.radiance.texture()
    }

    /// The sampled view of [`Self::radiance`].
    pub fn radiance_index(&self) -> TextureIndex {
        self.targets.radiance.sampled()
    }

    /// The radiance's storage view, for passes that draw over it after lighting.
    pub fn radiance_storage(&self) -> StorageImageIndex {
        self.targets.radiance.storage(0)
    }

    /// RGBA16F: diffuse albedo, subsurface included; 0.5 on sky pixels.
    pub fn diffuse_albedo(&self) -> &Texture {
        self.targets.diffuse_albedo.texture()
    }

    /// RGBA16F: specular albedo; 0 on sky pixels.
    pub fn specular_albedo(&self) -> &Texture {
        self.targets.specular_albedo.texture()
    }

    /// RGBA16F: world normal in RGB and linear roughness in A; 0 on sky pixels.
    pub fn normal_roughness(&self) -> &Texture {
        self.targets.normal_roughness.texture()
    }

    /// RG16F, previous uv minus current uv: the mirror reflection's motion on smooth pixels,
    /// the surface's elsewhere.
    pub fn specular_motion(&self) -> &Texture {
        self.targets.specular_motion.texture()
    }

    /// R16F, ray reconstruction's depth-of-field guide, held where [`Self::requests`] asked for
    /// it: per pixel `guide_luminance(after - before)` ($(r + 2g + b) / 4$) of
    /// what changed the radiance from what the other guides show. The guide resolve given the
    /// target clears it, and [`LightingKernels::record_frosted_glass`] adds the frosted-glass
    /// term.
    pub fn depth_of_field_guide(&self) -> Option<&Texture> {
        self.targets.dof_guide.as_ref().map(|t| &**t.texture())
    }

    /// R16F linear roughness, held where [`Self::requests`] asked for it.
    pub fn roughness(&self) -> Option<&Texture> {
        self.targets.roughness.as_ref().map(|t| &**t.texture())
    }

    /// R16F m from each pixel's surface to what its mirror reflection hits, where the guides
    /// follow the reflection (below the specular motion roughness, or on a dominant layer);
    /// infinite toward the sky, 0 elsewhere and on sky pixels. Held where [`Self::requests`]
    /// asked for it.
    pub fn specular_hit_distance(&self) -> Option<&Texture> {
        self.targets
            .specular_hit_distance
            .as_ref()
            .map(|t| &**t.texture())
    }

    /// R16F: the linear depth in m that what each pixel shows had in the last frame's view, less
    /// its depth now; 0 on sky pixels. Held where [`Self::requests`] asked for it.
    pub fn depth_change(&self) -> Option<&Texture> {
        self.targets.depth_change.as_ref().map(|t| &**t.texture())
    }

    /// Where media apply leaves the guide resolve what each pixel shows of the medium's layer.
    pub(crate) fn medium_guide_storage(&self) -> Option<StorageImageIndex> {
        self.targets.medium_guide.as_ref().map(|t| t.storage(0))
    }

    /// The storage view of [`Self::depth_of_field_guide`].
    pub fn depth_of_field_guide_storage(&self) -> Option<StorageImageIndex> {
        self.targets.dof_guide.as_ref().map(|t| t.storage(0))
    }

    /// R32F reverse-Z device depth, 0 on sky pixels.
    pub fn depth(&self) -> &Arc<Texture> {
        self.targets.depth.texture()
    }

    /// The sampled view of [`Self::depth`].
    pub fn depth_index(&self) -> TextureIndex {
        self.targets.depth.sampled()
    }

    /// RG16F, previous uv minus current uv, unjittered.
    pub fn motion(&self) -> &Arc<Texture> {
        self.targets.motion.texture()
    }

    /// The sampled view of [`Self::motion`].
    pub fn motion_index(&self) -> TextureIndex {
        self.targets.motion.sampled()
    }

    /// The sampled view of the RGBA16F background layer behind out-of-focus foreground, as the
    /// last [`LightingKernels::record_paths`] given a [`DofBackgroundPass`] wrote it: on each
    /// marked pixel, the pre-exposed radiance its lens ray reaches past the mask's depth in RGB
    /// (with the camera segment's media where media apply ran) and that hit's reverse-Z device
    /// depth in A, 0 for sky; (0, 0, 0, -1) on unmarked pixels. [`None`] once a call runs without
    /// one.
    pub fn dof_background_index(&self) -> Option<TextureIndex> {
        self.dof.as_ref().map(|l| l.target.sampled)
    }

    /// R32F reverse-Z device depth of each pixel's front layer as
    /// [`LightingKernels::record_overlay_front`] last wrote it: the nearest of the first
    /// dielectric or presence layer, and overlay
    /// fragments above 0.1 coverage; 0 on pixels with no such layer. [`None`] once an opaque
    /// dispatch runs without [`ViewPass::overlay_front`].
    pub fn overlay_depth(&self) -> Option<&Texture> {
        self.overlay_front.as_ref().map(|f| &f.depth.texture)
    }

    /// RG16F, previous uv minus current uv, unjittered, of [`Self::overlay_depth`]'s layer; 0 on
    /// pixels without one.
    pub fn overlay_motion(&self) -> Option<&Texture> {
        self.overlay_front.as_ref().map(|f| &f.motion.texture)
    }

    /// R16F, the share of each pixel that [`Self::overlay_depth`]'s layer takes from what lies
    /// behind it, from the overlay's coverage and a see-through layer's share of the
    /// pixel's light; 0 on pixels without one.
    pub fn overlay_weight(&self) -> Option<&Texture> {
        self.overlay_front.as_ref().map(|f| &f.weight.texture)
    }

    /// The sampled views of [`Self::overlay_depth`], [`Self::overlay_motion`] and
    /// [`Self::overlay_weight`].
    pub fn overlay_front_indices(&self) -> Option<[TextureIndex; 3]> {
        self.overlay_front
            .as_ref()
            .map(|f| [f.depth.sampled, f.motion.sampled, f.weight.sampled])
    }
}

impl LightingView {
    /// The layer guides of `frame`; null when it ran none.
    pub(crate) fn layer_guides(&self, frame: u64) -> GpuPtr<LayerGuide> {
        self.layers
            .as_ref()
            .filter(|l| l.frame == frame)
            .map_or(GpuPtr::NULL, |l| l.memory[0].gpu())
    }

    /// The background layer's storage view when the background dispatch of `frame` wrote it.
    pub(crate) fn dof_background_store(&self, frame: u64) -> StorageImageIndex {
        self.dof
            .as_ref()
            .filter(|l| l.frame == frame)
            .map_or(StorageImageIndex::NONE, |l| l.target.store)
    }

    /// The overlay front words when the paths of `frame` cleared them.
    pub(crate) fn overlay_front_words(&self, frame: u64) -> GpuPtr<u64> {
        self.overlay_front
            .as_ref()
            .filter(|f| f.frame == frame)
            .map_or(GpuPtr::NULL, |f| f.words.gpu())
    }

    /// The froxel counts of `frame`, once its submit has completed; `None` when
    /// [`LightingKernels::record_media`] did not run in that frame or its slot holds a later
    /// frame.
    pub fn media_stats(&self, frame: u64) -> Option<MediaStats> {
        self.media.stats(frame)
    }

    /// The path pipelines the view's last [`LightingKernels::record_paths`] ran.
    pub fn paths_ran(&self) -> Option<PathsRan> {
        self.launched.launched().then(|| PathsRan {
            asked: self.launched_ran.asked,
            ran: self.launched_ran.held.iter().map(|s| s.may()).collect(),
        })
    }

    /// The light and fog transparency hooks of `frame` shade particles with, through
    /// [`crate::ParticleDraw`] or their own `particle_shade`; written by
    /// [`LightingKernels::record_media_apply`], null when that frame recorded none or its
    /// [`ViewPass::particle_lighting`] was not set.
    pub fn particle_lighting(&self, frame: u64) -> GpuPtr<ParticleLighting> {
        self.media.particle_lighting(frame)
    }
}

/// The layer guides of a view's frame.
struct Layers {
    frame: u64,
    /// The frame keeps the frosted-glass term's inputs.
    frosts: bool,
    /// [`LayerMemory`] in the view's scratch.
    memory: Arc<[Range]>,
}

/// Where the parts of a view's layer memory lie: each pixel's first layer for the guide resolve,
/// the traced tiles and their arguments (`layer_tile_bits` in `path.slang`), then the frosted-glass
/// term's backgrounds where the frame takes that term.
struct LayerMemory {
    /// Bytes from its start to the tile count, then the workgroups of the layer guides'
    /// dispatch over the listed tiles.
    args: u64,
    /// Bytes from its start to the backgrounds, and past them.
    backgrounds: u64,
    end: u64,
}

impl LayerMemory {
    fn new([w, h]: [u32; 2]) -> Self {
        let pixels = u64::from(w) * u64::from(h);
        let tiles = u64::from(w.div_ceil(LAYER_TILE)) * u64::from(h.div_ceil(LAYER_TILE));
        let guide = size_of::<LayerGuide>() as u64;
        let args = guide * pixels + 8 * tiles;
        let backgrounds = args + 4 * 4;
        Self {
            args,
            backgrounds,
            end: backgrounds + 4 * pixels,
        }
    }
}

/// The bytes of layer memory a frame of `pass` that runs `runs` takes in a view of `extent`.
fn layer_bytes(extent: [u32; 2], pass: &ViewPass, runs: Runs) -> u64 {
    let memory = LayerMemory::new(extent);
    match (
        runs.layer_guides,
        frosts(pass.frosted_glass, pass.scene_features),
    ) {
        (false, _) => 0,
        (true, false) => memory.backgrounds,
        (true, true) => memory.end,
    }
}

/// Pixels per side of a tile of the layer guides (`LAYER_TILE`).
const LAYER_TILE: u32 = 8;

/// `LayerTilesRoot.flags` (`dielectric.slang`).
const LAYER_TILES_EVERYWHERE: u32 = 1 << 0;

/// What the view's paths and the guide resolve read for one view and frame.
#[derive(Clone, Copy, Debug)]
pub struct ViewPass {
    /// The frame, as [`ScenePass::frame`](crate::ScenePass::frame) names it.
    pub frame: u64,
    /// The scene's root after this frame's [`update_scenes`](orr_scene::Frame::update_scenes).
    pub scene: GpuPtr<SceneRoot>,
    /// The view's constants for this frame.
    pub view: GpuPtr<ViewConstants>,
    /// The view's G-buffer at the [`LightingView`]'s extent.
    pub gbuffer: GpuPtr<GBufferGpu>,
    /// The view's raster state, whose smoke list the froxels read.
    pub raster: GpuPtr<RasterGpu>,
    /// [`orr_scene::RasterView::smoke_args`]; the view keeps the memory smoke takes only while
    /// this is set.
    pub smoke_args: Option<GpuPtr<DispatchArgs>>,
    /// The frame's index in every pixel's sample sequence; consecutive frames take
    /// consecutive indices.
    pub sample_index: u32,
    /// Separates sample sets of the same pixels and sample index.
    pub seed: u32,
    /// A dispatch beside the view's traces its background layer
    /// ([`LightingView::dof_background_index`]); [`None`] frees it.
    pub dof_background: Option<DofBackgroundPass>,
    /// Ray reconstruction reads a depth-of-field guide, which
    /// [`LightingKernels::record_frosted_glass`] adds to: the view dispatch keeps what it reads
    /// where the scene may hold a layer, the one thing rough transmission can lie on.
    pub frosted_glass: bool,
    /// The range [`LightingKernels::record_guides`] fits the albedo guides and the radiance of
    /// surfaces that glow into; [`None`] leaves the radiance and stops the albedos at 1.
    pub glow: Option<GlowRange>,
    /// The view keeps a front layer for each pixel ([`LightingView::overlay_depth`]), which
    /// [`LightingKernels::record_overlay_front`] resolves: set while output's
    /// transparency-aware circle of confusion and velocity are on. `false` frees it.
    pub overlay_front: bool,
    /// [`orr_scene::RasterView::features`].
    pub scene_features: SceneFeatures,
    /// Something reads the frame's [`LightingView::particle_lighting`], as a transparency hook
    /// that shades particles does; `false` leaves it null.
    pub particle_lighting: bool,
}

impl ViewPass {
    /// What decides the frame's path pipelines.
    fn path_needs(&self) -> PathNeeds {
        PathNeeds {
            features: self.scene_features,
            frosted_glass: self.frosted_glass,
            dof_background: self.dof_background.is_some(),
            particle_lighting: self.particle_lighting,
        }
    }
}

/// What the background layer behind out-of-focus foreground reads in one frame. Each marked
/// pixel traces a second camera ray from a point of the lens's aperture disc through a
/// jittered point of the pixel on the focal plane, starting past the mask's depth, and the
/// path from its hit at the view path's settings, which meets dielectric and presence layers
/// as any path does.
#[derive(Clone, Copy, Debug)]
pub struct DofBackgroundPass {
    /// Float image at the view's extent, read from its red channel: per pixel, the reverse-Z
    /// device depth past which its ray starts; 0 leaves the pixel unmarked.
    pub mask: TextureIndex,
    /// m.
    pub aperture_radius: f32,
    /// The focus distance in m along the view axis, read on the GPU by the dispatch.
    pub focus_distance: GpuPtr<f32>,
}

/// The kernels beside the path kernels, each compiled as a job of its own, and the small tables
/// they use.
struct SupportKernels {
    layer_tiles: ComputePipeline,
    layer_args: ComputePipeline,
    /// A zero word that starts each frame's tile count.
    zero: Allocation<u32>,
    frost: ComputePipeline,
    overlay_clear: ComputePipeline,
    overlay_resolve: ComputePipeline,
    local: ComputePipeline,
    refine: ComputePipeline,
    presample: ComputePipeline,
    block_light: ComputePipeline,
    media: MediaKernels,
    /// The guide resolve, the layer guides, the froxels' light pass and media apply, made for
    /// what a scene may hold when a view first runs them.
    masked: Arc<MaskedSupport>,
    subsurface_table: SubsurfaceTable,
}

impl SupportKernels {
    /// Its own pipelines that every scene runs alike, in the order [`Self::assemble`] takes
    /// them; [`MediaKernels`]' follow.
    const PIPELINES: [CompilePipeline; 9] = [
        |d, k| pipeline(d, k, &tiles::MODULE, "tiles"),
        |d, k| pipeline(d, k, &tiles::MODULE, "args"),
        |d, k| pipeline(d, k, &frost::MODULE, "main"),
        |d, k| pipeline(d, k, &overlay_front::MODULE, "clear"),
        |d, k| pipeline(d, k, &overlay_front::MODULE, "resolve"),
        |d, k| pipeline(d, k, &local::MODULE, "main"),
        |d, k| pipeline(d, k, &local::MODULE, "refine"),
        |d, k| pipeline(d, k, &local::MODULE, "presample"),
        |d, k| pipeline(d, k, &block_light::MODULE, "main"),
    ];

    /// Every pipeline of the support kernels.
    fn pipelines() -> impl Iterator<Item = CompilePipeline> {
        Self::PIPELINES.into_iter().chain(MediaKernels::PIPELINES)
    }

    /// The kernels over `pipelines`, which [`Self::pipelines`] compiled from `kernels` in its
    /// order, and `masked`.
    fn assemble(
        device: &Device,
        kernels: &KernelSet,
        pipelines: Vec<ComputePipeline>,
        masked: Arc<MaskedSupport>,
    ) -> Result<Self, Error> {
        let mut pipelines = pipelines.into_iter();
        let mut next = || pipelines.next().expect("a pipeline per entry");
        let mut zero = device.gpu_malloc::<u32>(MemoryKind::Upload, 1, "zero")?;
        zero.as_mut_slice().expect("mapped")[0] = 0;
        Ok(Self {
            layer_tiles: next(),
            layer_args: next(),
            zero,
            frost: next(),
            overlay_clear: next(),
            overlay_resolve: next(),
            local: next(),
            refine: next(),
            presample: next(),
            block_light: next(),
            media: MediaKernels::new(device, kernels, &mut pipelines)?,
            masked,
            subsurface_table: SubsurfaceTable::new(device)?,
        })
    }

    /// Compiles the pipelines every scene runs alike one after another on the calling thread.
    fn new(device: &Device, kernels: &KernelSet) -> Result<Self, Error> {
        let pipelines = Self::pipelines()
            .map(|compile| compile(device, kernels))
            .collect::<Result<Vec<_>, _>>()?;
        let masked = Arc::new(MaskedSupport::new(device, kernels));
        Self::assemble(device, kernels, pipelines, masked)
    }
}

/// Slots a view keeps for the scene's photons at most. More photons than that run in slices of as
/// many, each by its extent in [`Caustics::launches`].
pub(crate) const PHOTON_SLOTS: u32 = 1 << 18;

const SUPPORT: &str = "lighting compute kernels";

/// A compile job's result, or how it failed. Call once it finished.
fn compiled<T>(job: &JobResult<Result<T, Error>>, kernel: &'static str) -> Result<T, Error> {
    match job.take().expect("the job has finished") {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(e)) => Err(Error::Compile {
            kernel,
            source: Box::new(e),
        }),
        Err(message) => Err(Error::CompilePanicked { kernel, message }),
    }
}

/// [`LightingKernels`] compiling as jobs on the loading side, from
/// [`LightingKernels::spawn`]. Dropping it cancels the jobs no thread has started; one
/// already compiling finishes on its thread, since the driver cannot be interrupted.
pub struct CompilingKernels {
    device: Device,
    kernels: &'static KernelSet,
    loading: Arc<Loading>,
    /// The path pipelines compile when paths first ask for them, which a view may while the
    /// other kernels compile.
    paths: Arc<Paths>,
    /// One job per support pipeline, in [`SupportKernels::pipelines`]' order.
    support: Vec<JobResult<Result<ComputePipeline, Error>>>,
    /// The support kernels made per mask, which a view asks for as it does its path pipelines.
    masked: Arc<MaskedSupport>,
    tables: BsdfTables,
}

impl CompilingKernels {
    fn jobs(&self) -> Vec<&dyn JobState> {
        self.support.iter().map(|j| j as &dyn JobState).collect()
    }

    /// How many jobs have not finished.
    pub fn outstanding(&self) -> u32 {
        self.jobs().iter().filter(|job| !job.finished()).count() as u32
    }

    /// Asks for the path pipelines a view's frame with `needs` takes under `lighting`, as
    /// [`LightingKernels::prepare_paths`] does once the kernels are ready: asked for here,
    /// they compile beside the kernels and not after them. The pipelines paths do without
    /// wait until a view renders. An error where one of them failed to compile.
    pub fn prepare_paths(
        &self,
        scene: &SceneLighting,
        needs: PathNeeds,
        lighting: &ViewLighting,
    ) -> Result<(), Error> {
        self.paths.ask(scene, needs, lighting)?;
        ask_support(&self.masked, needs, lighting)?;
        Ok(())
    }

    /// How many pipelines asked for through [`Self::prepare_paths`] that a frame or a caller
    /// waits for are still compiling ([`LightingKernels::outstanding`]).
    pub fn paths_outstanding(&self, exact: bool) -> u32 {
        self.paths.outstanding(exact) + self.masked.outstanding(exact)
    }

    /// Whether a thread has started any job.
    pub fn started(&self) -> bool {
        self.jobs().iter().any(|job| job.started())
    }

    /// Blocks until every job has finished, running queued jobs on the calling thread meanwhile,
    /// so it finishes with no workers. `loading` is the side the jobs were queued on.
    pub fn wait(&self, loading: &Loading) {
        for job in self.jobs() {
            job.wait(loading);
        }
    }

    /// The kernels, or the first failure, once [`Self::outstanding`] is 0.
    pub fn finish(&self) -> Result<LightingKernels, Error> {
        assert_eq!(self.outstanding(), 0, "kernels are still compiling");
        let mut support = Vec::new();
        for job in &self.support {
            support.push(compiled(job, SUPPORT)?);
        }
        let out = LightingKernels {
            paths: Arc::clone(&self.paths),
            support: SupportKernels::assemble(
                &self.device,
                self.kernels,
                support,
                Arc::clone(&self.masked),
            )?,
            _tables: self.tables.clone(),
        };
        out.attach(&self.device, &self.loading);
        Ok(out)
    }
}

/// A compile job, whatever it makes.
trait JobState {
    fn finished(&self) -> bool;
    fn started(&self) -> bool;
    fn wait(&self, loading: &Loading);
}

impl<T: Send + 'static> JobState for JobResult<T> {
    fn finished(&self) -> bool {
        JobResult::finished(self)
    }
    fn started(&self) -> bool {
        JobResult::started(self)
    }
    fn wait(&self, loading: &Loading) {
        JobResult::wait(self, loading);
    }
}

/// The path pipelines a view's frame ran, by what they hold, in words of 32 bits:
/// [`path_may`](crate::path_may)'s bits in the lowest, then [`orr_scene::path_may2`]'s, then
/// [`orr_scene::path_may3`]'s and [`orr_scene::stage_may`]'s in words of their own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathsRan {
    /// What the view asked its pipelines to hold: what its scene and settings say its paths
    /// may meet, or everything without [`ViewLighting::specialize`].
    pub asked: u128,
    /// What the pipelines each of its sources ran were made to hold.
    pub ran: Vec<u128>,
}

impl PathsRan {
    /// No source ran pipelines that hold more than the view asked for, as it does while the
    /// ones made for it compile. A source may run ones that hold less: those made for it alone,
    /// where the view asked for several sources' together.
    pub fn exact(&self) -> bool {
        self.ran.iter().all(|&made| made & !self.asked == 0)
    }
}

/// The path pipelines [`LightingKernels::wait_paths`] waited for, which stay while this does.
#[must_use = "the pipelines waited for stay only while this is held"]
pub struct WaitedPaths {
    _pipelines: Vec<Arc<MaskSet<PathPipeline>>>,
}

/// What decides the path pipelines of a view's frame, known before the view is rastered.
#[derive(Clone, Copy, Debug)]
pub struct PathNeeds {
    /// [`orr_scene::Frame::scene_features`]: [`ViewPass::scene_features`] to be.
    pub features: SceneFeatures,
    /// [`ViewPass::frosted_glass`] to be.
    pub frosted_glass: bool,
    /// Whether [`ViewPass::dof_background`] will be set.
    pub dof_background: bool,
    /// [`ViewPass::particle_lighting`] to be: the froxels' light pass is then among the kernels
    /// asked for. A caller that cannot tell says false; once a pass has declared it, it is
    /// asked for whatever this says.
    pub particle_lighting: bool,
}

/// What each source's paths may meet in a frame (`specialize.slang`'s bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PathMay {
    view: u128,
    background: u128,
    update: u128,
    photons: u128,
}

impl PathMay {
    const ALL: Self = Self {
        view: MAY_ALL,
        background: MAY_ALL,
        update: MAY_ALL,
        photons: MAY_ALL,
    };
}

/// Whether a frame with [`ViewPass::frosted_glass`] as `frosted_glass` takes the frosted-glass term
/// in a scene that may hold `features`.
fn frosts(frosted_glass: bool, features: SceneFeatures) -> bool {
    frosted_glass && features.contains(SceneFeatures::LAYERS)
}

fn bit(on: bool, bit: u128) -> u128 {
    if on { bit } else { 0 }
}

/// What a view's paths under `lighting` may meet in a scene that may hold `features` of what their
/// slots keep: a subsurface walk an opaque vertex starts, wavelengths and the interiors they lie
/// in.
fn state_may(features: SceneFeatures, lighting: &ViewLighting) -> u128 {
    // The eye's interior is one whatever the materials say.
    let interiors = features.contains(SceneFeatures::INTERIORS) || lighting.camera_medium.is_some();
    let walk =
        features.contains(SceneFeatures::WALKING) && features.contains(SceneFeatures::SUBSURFACE);
    bit(walk, MAY_WALK)
        | bit(disperses(features, lighting), MAY_DISPERSION)
        | bit(interiors, MAY_INTERIORS)
}

/// `PathRoot::width_multiplier` for a view `width` pixels wide: $2^{\mathit{shift}} /
/// \mathit{width}$ rounded up, with the shift 30 plus the width's bit length, as `item_pixel`
/// takes it. With them a multiply and a shift divide any index below $2^{30}$, such as a path's
/// item index below the view's pixel count, by the width exactly.
fn pixel_divisor(width: u32) -> u32 {
    let multiplier = (1u64 << pixel_shift(width)).div_ceil(u64::from(width));
    u32::try_from(multiplier).expect("the width is at least half of 2^(its bit length)")
}

/// The shift of [`pixel_divisor`].
fn pixel_shift(width: u32) -> u32 {
    30 + (32 - width.leading_zeros())
}

/// The root of the froxel source's walks of `pass` under `lighting` in a view of `extent`, which
/// read the view's scene, light set and frame, whether its paths split by wavelength and its
/// pixels, and no other part of a view's paths. The froxels' root and the launch's slots come
/// with each launch.
fn froxel_walk_root(
    scene: &SceneLighting,
    pass: &ViewPass,
    lighting: &ViewLighting,
    extent: [u32; 2],
) -> PathRoot {
    PathRoot {
        scene: pass.scene,
        view: pass.view,
        gbuffer: pass.gbuffer,
        set: scene.light_set(),
        cache: GpuPtr::NULL,
        local: GpuPtr::NULL,
        radiance: StorageImageIndex::NONE,
        candidates: 0,
        first_lights: GpuPtr::NULL,
        bounces: 0,
        roulette_depth: 0,
        mode: 0,
        frame: pass.sample_index,
        seed: pass.seed,
        segment_steps: 0,
        aperture_radius: 0.0,
        focus_distance: 0.0,
        cache_flags: 0,
        block: 1,
        feedback: StorageImageIndex::NONE,
        local_columns: 0,
        light_flags: 0,
        layers: GpuPtr::NULL,
        froxels: GpuPtr::NULL,
        dielectric_depth: 0,
        camera_medium: NO_MATERIAL,
        dielectric_flags: if lighting.dispersion {
            DIELECTRIC_DISPERSION
        } else {
            0
        },
        sss_max_steps: 0,
        subsurface_table: GpuPtr::NULL,
        sss_flags: 0,
        pixel_fraction: 1.0,
        dof_background: StorageImageIndex::NONE,
        dof_mask: TextureIndex::NONE,
        dof_focus: GpuPtr::NULL,
        dof_aperture: 0.0,
        source: PATH_SOURCE_FROXEL,
        overlay_front: GpuPtr::NULL,
        caustics: GpuPtr::NULL,
        slice_base: 0,
        slice_count: 0,
        source_data: GpuPtr::NULL,
        launch: GpuPtr::NULL,
        width: extent[0],
        width_multiplier: pixel_divisor(extent[0]),
        launched: COMPANIONS_NONE,
    }
}

/// The root of the update paths of the view of `root`, one of each block `block` pixels on a side.
fn update_root(root: &PathRoot, block: u32) -> PathRoot {
    PathRoot {
        block,
        source: PATH_SOURCE_UPDATE,
        mode: 0,
        local: GpuPtr::NULL,
        first_lights: GpuPtr::NULL,
        source_data: GpuPtr::NULL,
        light_flags: 0,
        dof_background: StorageImageIndex::NONE,
        dielectric_flags: root.dielectric_flags & DIELECTRIC_DISPERSION,
        pixel_fraction: 1.0,
        cache_flags: root.cache_flags & !CACHE_SPARSE,
        ..*root
    }
}

/// What the paths of a scene that may hold `features` may meet, beyond what their roots say:
/// the low word's bits the scene decides, and the words it decides alone.
fn scene_may(features: SceneFeatures) -> u128 {
    // No path or support kernel decodes neural textures, so their masks keep that bit set rather
    // than make new pipelines of the same code when a scene gains one.
    (scene_words(features | SceneFeatures::NEURAL_TEXTURES)
        & !(MAY_SPARSE_PATHS | MAY_LEARNED_LIGHT))
        | bit(features.contains(SceneFeatures::COAT), MAY_COAT)
        | bit(features.contains(SceneFeatures::FUZZ), MAY_FUZZ)
        | bit(features.contains(SceneFeatures::THIN_FILM), MAY_FILM)
        | bit(features.contains(SceneFeatures::SUBSURFACE), MAY_SUBSURFACE)
        | bit(features.contains(SceneFeatures::ANISOTROPY), MAY_ANISOTROPY)
        | bit(features.contains(SceneFeatures::LAYERS), MAY_LAYERS)
        | bit(features.contains(SceneFeatures::COVERAGE), MAY_COVERAGE)
        | bit(features.contains(SceneFeatures::PARTICLES), MAY_PARTICLES)
        | bit(
            features.contains(SceneFeatures::LOCAL_LIGHTS),
            MAY_LOCAL_LIGHTS,
        )
        | bit(
            features.contains(SceneFeatures::DIRECTIONAL_LIGHTS),
            MAY_DIRECTIONAL,
        )
        | bit(features.contains(SceneFeatures::EMISSIVE), MAY_EMISSIVE)
        | bit(
            features.contains(SceneFeatures::MEDIUM_PROXIES),
            MAY_PROXIES,
        )
        | bit(features.contains(SceneFeatures::SMOKE), MAY_SMOKE)
        | bit(
            features.contains(SceneFeatures::SCATTERING_INTERIORS),
            MAY_SCATTERING,
        )
}

/// What `root` says its paths may meet: the bits of `specialize.slang` a root decides.
fn root_may(root: &PathRoot) -> u128 {
    let flag = |f: u32| root.dielectric_flags & f != 0;
    bit(root.caustics != GpuPtr::NULL, MAY_CAUSTICS)
        | bit(root.mode != 0 || flag(DIELECTRIC_DEBUG_LAYER), MAY_DEBUG)
        | bit(flag(DIELECTRIC_REFERENCE), MAY_REFERENCE)
        | bit(flag(DIELECTRIC_FROST), MAY_FROST)
        | bit(root.local != GpuPtr::NULL, MAY_LOCAL)
        | bit(root.first_lights != GpuPtr::NULL, MAY_FIRST_LIGHTS)
        | bit(root.froxels != GpuPtr::NULL, MAY_FROXELS)
        | bit(root.cache_flags & CACHE_TERMINATE != 0, MAY_CACHE)
        | bit(root.cache_flags & CACHE_SPARSE != 0, MAY_SPARSE_PATHS)
        | bit(root.source_data != GpuPtr::NULL, MAY_LEARNED_LIGHT)
}

/// Whether a view's paths under `lighting` in a scene that may hold `features` run sparse paths
/// ([`ViewLighting::sparse_paths`]) once the scene's world cache keeps premultiplied light, which
/// this asks its next scene pass for: in real time, where no projected emitter may light a hit and
/// the paths show all of the light.
fn sparse_paths(scene: &SceneLighting, features: SceneFeatures, lighting: &ViewLighting) -> bool {
    let sparse = lighting.sparse_paths
        && !learned_light(lighting)
        && lighting.reference.is_none()
        && path_mode(lighting) == 0
        && !features.contains(SceneFeatures::EMISSIVE_DECALS);
    if sparse {
        scene.ask_premultiplied_cache();
    }
    sparse
}

/// Whether a view's paths under `lighting` leave light to a network
/// ([`ViewLighting::learned_light`]): in real time, where the paths show all of the light.
fn learned_light(lighting: &ViewLighting) -> bool {
    lighting.learned_light && lighting.reference.is_none() && path_mode(lighting) == 0
}

/// Whether a frame traces [`sparse_paths`]: once the cache is one they read.
fn traces_sparse_paths(
    scene: &SceneLighting,
    features: SceneFeatures,
    lighting: &ViewLighting,
) -> bool {
    sparse_paths(scene, features, lighting) && scene.premultiplied_cache()
}

/// `PathRoot.mode` of a view under `lighting`.
fn path_mode(lighting: &ViewLighting) -> u32 {
    match lighting.debug_view {
        LightingDebugView::None
        | LightingDebugView::Guide(_)
        | LightingDebugView::DielectricLayer
        | LightingDebugView::Media
        | LightingDebugView::Froxels
        | LightingDebugView::Traced(_) => 0,
        LightingDebugView::DirectOnly => 1,
        LightingDebugView::IndirectOnly => 2,
        LightingDebugView::NeeOnly => 3,
        LightingDebugView::BsdfOnly => 4,
        LightingDebugView::RaysPerPixel => 5,
        LightingDebugView::RayOriginBias => 6,
        LightingDebugView::WorldCache => 7,
        LightingDebugView::WorldCacheLod => 8,
        LightingDebugView::Subsurface => 9,
        LightingDebugView::Caustics => 10,
    }
}

/// The share of a view's first-vertex candidates its local light samplers draw: 0 under the
/// reference, which has none.
fn local_share(lighting: &ViewLighting) -> f32 {
    if lighting.reference.is_some() {
        0.0
    } else {
        lighting.local_light_share.clamp(0.0, MAX_LOCAL_LIGHT_SHARE)
    }
}

/// The pixels per side one update path of a scene's first view covers where the scene asks for `block`.
/// A view of a scene with hair traces [`HAIR_UPDATE_PATHS`] or more.
fn update_block(block: u32, extent: [u32; 2], features: SceneFeatures) -> u32 {
    let mut block = block;
    while features.contains(SceneFeatures::HAIR)
        && block > 1
        && full_paths(extent, block) < HAIR_UPDATE_PATHS
    {
        block /= 2;
    }
    block
}

/// The share of its pixels that a frame of a view under `lighting` traces.
fn pixel_fraction(lighting: &ViewLighting) -> f32 {
    lighting.pixel_fraction.clamp(MIN_PIXEL_FRACTION, 1.0)
}

/// Whether a view of a scene with `features` runs update paths in the frames that update the world
/// cache, where its own paths are `sparse` ones or not. The full paths of sparse paths feed the
/// cache as update paths do, but where only some run or a layer before the first surface may split
/// them by wavelength, and not deep in hair, where only update paths do. The light in an interior
/// that scatters comes from update paths alone, and any pixel's near-plane point may lie in one,
/// whatever holds the eye.
fn runs_updates(features: SceneFeatures, lighting: &ViewLighting, sparse: bool) -> bool {
    lighting.reference.is_none()
        && !(sparse
            && pixel_fraction(lighting) >= 1.0
            && !features.contains(SceneFeatures::HAIR)
            && !features.contains(SceneFeatures::SCATTERING_INTERIORS)
            && !disperses(features, lighting))
}

/// Whether a view's paths may split by wavelength.
fn disperses(features: SceneFeatures, lighting: &ViewLighting) -> bool {
    lighting.dispersion && features.contains(SceneFeatures::DISPERSIVE)
}

/// Whether the paths of a view with `lighting` read `scene`'s caustics in a frame the scene may
/// hold `features`, once the scene's pass has recorded them: it records them where the scene
/// may hold a caster.
fn gathers_caustics(
    scene: &SceneLighting,
    features: SceneFeatures,
    lighting: &ViewLighting,
) -> bool {
    features.contains(SceneFeatures::CASTERS)
        && scene.caustics().photons() > 0
        && lighting.reference.is_none_or(|r| r.photons > 0)
}

/// What the masked support kernels of a view's frame may meet (a mask as the path pipelines'),
/// under kernels that link a medium where `linked_medium`: what the scene's features, the view's
/// settings and `frosted_glass` ([`ViewPass::frosted_glass`]) rule in. The layer guides run under
/// the view's path root, which asks nothing beyond it. The bits no input here decides stay set.
fn support_may(
    linked_medium: bool,
    features: SceneFeatures,
    frosted_glass: bool,
    lighting: &ViewLighting,
) -> u128 {
    if !lighting.specialize {
        return MAY_ALL;
    }
    const DECIDED: u128 = MAY_COAT
        | MAY_FUZZ
        | MAY_FILM
        | MAY_SUBSURFACE
        | MAY_ANISOTROPY
        | MAY_LAYERS
        | MAY_COVERAGE
        | MAY_PARTICLES
        | MAY_LOCAL_LIGHTS
        | MAY_DIRECTIONAL
        | MAY_EMISSIVE
        | MAY_PROXIES
        | MAY_SMOKE
        | MAY_WALK
        | MAY_DISPERSION
        | MAY_INTERIORS
        | MAY_FROXELS
        | MAY_DEBUG
        | MAY_REFERENCE
        | MAY_FROST
        | MAY_LOCAL
        | MAY_CACHE;
    let reference = lighting.reference.is_some();
    let froxels = !reference && fogged(linked_medium, features, lighting);
    // The scene decides `path_may2` and `path_may3` whole. No support kernel has hit groups.
    (u128::from(u32::MAX) & !DECIDED)
        | MAY_STAGES
        | scene_may(features)
        | state_may(features, lighting)
        | bit(froxels, MAY_FROXELS)
        | bit(path_debug(lighting.debug_view), MAY_DEBUG)
        | bit(reference, MAY_REFERENCE)
        | bit(frosts(frosted_glass, features), MAY_FROST)
        | bit(local_share(lighting) > 0.0, MAY_LOCAL)
        | bit(!reference, MAY_CACHE)
}

/// Which masked support kernels a frame of a scene that may hold `features` runs under
/// `lighting`, with [`ViewPass::particle_lighting`] as `particle_lighting`: what a view asks for
/// ahead and what its frame's records take. The layer guides run where a tile can be listed:
/// the scene may hold a layer, the view names the eye's interior or the reference may cross
/// an interior near the eye.
fn support_runs(
    masked: &MaskedSupport,
    features: SceneFeatures,
    particle_lighting: bool,
    lighting: &ViewLighting,
) -> Runs {
    let reference = lighting.reference.is_some();
    let readers = readers(
        masked.linked_medium(),
        features,
        particle_lighting,
        lighting,
    );
    let shows = readers.fogged && shows_media(lighting, features);
    Runs {
        layer_guides: features.contains(SceneFeatures::LAYERS)
            || lighting.camera_medium.is_some()
            || reference && features.contains(SceneFeatures::INTERIORS),
        froxel_smoke: readers.fogged && features.contains(SceneFeatures::SMOKE),
        froxel_light: readers.lit,
        far_shadow: masked.linked_medium()
            && !reference
            && lighting.media.froxel_shadowed_lights > 0
            && lighting.media.shadow_range > 0.0,
        media_apply: shows && !reference,
        media_reference: shows && reference,
        companions: disperses(features, lighting) && !reference,
        light_reuse: reuses_lights(lighting).is_some(),
        learned_light: learned_light(lighting),
    }
}

/// The light reuse of a view's paths under `lighting`, which their first vertices take their
/// lights from: real-time paths that start on the G-buffer take it.
fn reuses_lights(lighting: &ViewLighting) -> Option<LightReuse> {
    lighting
        .light_reuse
        .filter(|_| lighting.reference.is_none())
}

/// Asks for the masked support kernels a view's frame with `needs` runs under `lighting`, and
/// says whether they are ready.
fn ask_support(
    masked: &MaskedSupport,
    needs: PathNeeds,
    lighting: &ViewLighting,
) -> Result<bool, Error> {
    let may = support_may(
        masked.linked_medium(),
        needs.features,
        needs.frosted_glass,
        lighting,
    );
    let particle_lighting = needs.particle_lighting || masked.particle_lighting();
    let runs = support_runs(masked, needs.features, particle_lighting, lighting);
    masked.ask(may, runs, lighting.specialize)
}

/// What the paths of a frame with `needs` under `lighting`, under kernels that link a medium where
/// `linked_medium`, may meet: what a view asks pipelines for, and what
/// [`LightingKernels::record_paths`] runs each of its sources with.
fn predict(
    linked_medium: bool,
    scene: &SceneLighting,
    needs: PathNeeds,
    lighting: &ViewLighting,
) -> PathMay {
    if !lighting.specialize {
        return PathMay::ALL;
    }
    let features = needs.features;
    let reference = lighting.reference.is_some();
    let froxels = !reference && fogged(linked_medium, features, lighting);
    let state = state_may(features, lighting);
    let shared = scene_may(features)
        | bit(gathers_caustics(scene, features, lighting), MAY_CAUSTICS)
        | bit(froxels, MAY_FROXELS)
        | bit(linked_medium, MAY_MEDIUM);
    let layer = lighting.debug_view == LightingDebugView::DielectricLayer;
    let background = shared
        | state
        | bit(layer, MAY_DEBUG)
        | bit(reference, MAY_REFERENCE)
        | bit(frosts(needs.frosted_glass, features), MAY_FROST)
        | bit(local_share(lighting) > 0.0, MAY_LOCAL)
        | bit(!reference, MAY_CACHE);
    // Sparse paths' update paths add the premultiplied light their view's read. The scene pass
    // between a view's asking for its pipelines and its paths makes the cache that keeps it, so
    // the pipelines hold them before it does.
    let sparse = bit(sparse_paths(scene, features, lighting), MAY_SPARSE_PATHS);
    PathMay {
        view: background
            | bit(path_mode(lighting) != 0, MAY_DEBUG)
            | bit(reuses_lights(lighting).is_some(), MAY_FIRST_LIGHTS)
            | bit(learned_light(lighting), MAY_LEARNED_LIGHT)
            | sparse,
        background,
        // Update paths run outside the reference, end in the cache and neither walk nor split
        // by wavelength. Photons do not walk.
        update: shared | (state & MAY_INTERIORS) | MAY_CACHE | sparse,
        photons: shared | (state & !MAY_WALK) | bit(reference, MAY_REFERENCE),
    }
}

/// What a view asks the pipelines of a frame's paths to hold ([`Paths::wanted`]).
struct WantedPaths {
    /// The view's paths and every other source's but the photons, or where [`Self::plain`] is
    /// there the view's full paths, those that run again and those sources'. It can run what the
    /// others are for.
    paths: u128,
    /// The view's paths that leave the light through the surfaces of solid glass to its full ones
    /// (`LIGHT_WALKS_APART`), where any does: in real time, where such light may reach them.
    plain: Option<u128>,
    /// The frame's caustic photons.
    photons: Option<u128>,
}

/// The pipelines a frame's paths run through, each holding at least what [`WantedPaths`] asks.
struct FrameSets {
    paths: Arc<MaskSet<PathPipeline>>,
    /// Whether the view's paths leave the light through solid glass to full ones
    /// ([`WantedPaths::plain`]), and the pipeline that runs them: [`Self::paths`] where not.
    apart: bool,
    plain: Arc<MaskSet<PathPipeline>>,
    /// That of the caustic photons, once it is ready: the view's paths gather none until then.
    photons: Option<Arc<MaskSet<PathPipeline>>>,
}

impl WantedPaths {
    fn all(&self) -> impl Iterator<Item = u128> {
        [Some(self.paths), self.plain, self.photons]
            .into_iter()
            .flatten()
    }

    /// What any of them may meet.
    fn union(&self) -> u128 {
        self.all().fold(0, |all, may| all | may)
    }
}

/// [`Paths::wanted`] for kernels that link a medium where `linked_medium`.
fn wanted(
    linked_medium: bool,
    scene: &SceneLighting,
    needs: PathNeeds,
    lighting: &ViewLighting,
) -> WantedPaths {
    let may = predict(linked_medium, scene, needs, lighting);
    let mut paths = may.view | MAY_VIEW;
    if needs.dof_background {
        paths |= may.background | MAY_BACKGROUND;
    }
    if lighting.reference.is_none() {
        paths |= may.update | MAY_UPDATE;
    }
    let apart = lighting.reference.is_none() && scene_may(needs.features) & may_manifolds() != 0;
    let plain = if lighting.specialize {
        (may.view & !may_manifolds()) | MAY_VIEW
    } else {
        paths
    };
    WantedPaths {
        paths,
        plain: apart.then_some(plain),
        photons: gathers_caustics(scene, needs.features, lighting)
            .then_some(may.photons | MAY_PHOTON),
    }
}

/// What the path pipelines of a frame of `kernels` with `needs` under `lighting` with
/// [`ViewLighting::specialize`] set, whatever `lighting` says, are asked to hold:
/// [`PathsRan::asked`] of such a frame. It compiles nothing and needs no compiled kernels.
pub fn path_mask(
    kernels: &KernelSet,
    scene: &SceneLighting,
    needs: PathNeeds,
    lighting: &ViewLighting,
) -> u128 {
    let lighting = ViewLighting {
        specialize: true,
        ..*lighting
    };
    wanted(links_medium(kernels), scene, needs, &lighting).union()
}

/// The parts beside their hot words the slots of the pipeline's paths that may meet `may` hold:
/// the interiors they lie in, where they may meet a layer or an interior, and the walk a vertex
/// starts, where they may walk; the words of manifold next-event estimation, where a directional
/// light may reach them through the surfaces of solid glass; the light they find past chain
/// vertices, where they may gather caustic photons; their wavelengths, where they may split by
/// wavelength; what a debug view shows of their first vertex, where they may show one; their
/// bounces, where launches of their own run them; and what a raygen holds of them, where one launch
/// may leave them for another.
fn slot_parts(may: u128) -> SlotParts {
    // The stride follows the selected pipeline's mask, including when it covers a narrower
    // request. All stages address the same slots with `path_cold_words`.
    let points = if may & scene_bit(SceneFeatures::MEDIUM_TEXTURES) != 0 {
        INTERIOR_POINT_WORDS
    } else {
        0
    };
    let scattering = may & MAY_SCATTERING != 0;
    let start = points
        + if scattering {
            COLD_MEDIUM_WORDS
        } else {
            COLD_BASE_WORDS
        };
    let cold_words = if may & MAY_WALK != 0 {
        start + COLD_SUBSURFACE_WORDS
    } else if scattering {
        start + COLD_SCATTERING_WORDS
    } else if may & (MAY_LAYERS | MAY_INTERIORS) != 0 {
        start
    } else {
        0
    };
    let manifold_words = if may & may_manifolds() != 0 {
        MANIFOLD_BASE_WORDS + 2 * points
    } else {
        0
    };
    SlotParts {
        cold_words,
        manifold_words,
        chain: may & MAY_CAUSTICS != 0,
        spectral: may & MAY_DISPERSION != 0,
        debug: may & MAY_DEBUG != 0,
        bounces: splits_bounce(may),
        packs: packs_paths(may),
        companions: false,
    }
}

/// `parts` of a frame that runs `runs`: a view's paths that may split by wavelength list their
/// companions, which run after them.
fn lists_companions(parts: SlotParts, runs: Runs) -> SlotParts {
    SlotParts {
        companions: parts.spectral && runs.companions,
        ..parts
    }
}

/// What the slots of update paths hold of `parts`, those of the pipeline that runs them. Neither
/// path_disperses nor path_layer_view can hold for an update source.
fn update_parts(parts: SlotParts) -> SlotParts {
    SlotParts {
        spectral: false,
        debug: false,
        bounces: false,
        packs: false,
        ..parts
    }
}

/// What the slots of caustic photons hold, which run through `set`.
fn photon_parts(set: &MaskSet<PathPipeline>) -> SlotParts {
    SlotParts {
        chain: false,
        debug: false,
        bounces: false,
        packs: false,
        ..slot_parts(set.may())
    }
}

/// What the slots of a view's own paths hold in a frame that runs `runs`, whose full paths walk to
/// the light through solid glass for them where `apart`.
fn view_parts(set: &MaskSet<PathPipeline>, apart: bool, runs: Runs) -> SlotParts {
    let mut parts = lists_companions(slot_parts(set.may()), runs);
    if apart {
        parts.manifold_words = 0;
    }
    parts
}

/// The bytes of the ranges that the paths of `pass`, whose frame runs `runs` and the pipelines
/// of `sets`, take of the scratch of a view of `extent`.
fn path_ranges(
    scene: &SceneLighting,
    extent: [u32; 2],
    pass: &ViewPass,
    lighting: &ViewLighting,
    runs: Runs,
    FrameSets {
        paths: set,
        apart,
        plain,
        photons,
    }: &FrameSets,
) -> [(Tenant, Vec<u64>); 5] {
    let features = pass.scene_features;
    let apart = *apart;
    let parts = slot_parts(set.may());
    let sparse = traces_sparse_paths(scene, features, lighting);
    let full = if apart || sparse {
        let block = path_block(apart, learned_light(lighting));
        full_slot_bytes(extent, block, parts, runs_sparse(set)).to_vec()
    } else {
        Vec::new()
    };
    // Also where another view of the scene runs the frame's photons.
    let photons = photons.as_ref().map_or_default(|set| {
        let photons = match lighting.reference {
            Some(r) => r.photons,
            None => scene.caustics().photons(),
        };
        let slots = photons.min(PHOTON_SLOTS);
        range_bytes(slots, SlotLayout::photon(), photon_parts(set)).to_vec()
    });
    let update = if runs_updates(features, lighting, sparse) {
        // As many as the scene's first view runs, whichever of its views that is in a frame.
        let block = update_block(scene.world_cache_settings().update_block, extent, features);
        let paths = full_paths(extent, block);
        range_bytes(paths, SlotLayout::update(), update_parts(parts)).to_vec()
    } else {
        Vec::new()
    };
    [
        (Tenant::FullPaths, full),
        (Tenant::Photons, photons),
        (Tenant::LayerGuides, vec![layer_bytes(extent, pass, runs)]),
        (
            Tenant::ViewPaths,
            view_slot_bytes(extent, view_parts(plain, apart, runs), runs_sparse(plain)).to_vec(),
        ),
        (Tenant::UpdatePaths, update),
    ]
}

/// The pipeline of `sets` whose froxel source walks the froxels' jobs of a frame: the one the view's
/// full paths run through, where the froxels' light pass runs (`runs`) and that pipeline holds the
/// source, which it does where the froxels' light may come through the surfaces of solid glass.
fn froxel_walk_set(sets: &FrameSets, runs: Runs) -> Option<Arc<MaskSet<PathPipeline>>> {
    if !runs.froxel_light || !sets.apart {
        return None;
    }
    let launch = sets.paths.member(0).get();
    let launch = launch.expect("the set's pipeline is ready");
    (launch.raygen(PATH_SOURCE_FROXEL)).then(|| Arc::clone(&sets.paths))
}

/// Whether pipeline `set` may run sparse paths.
fn runs_sparse(set: &MaskSet<PathPipeline>) -> bool {
    set.may() & MAY_SPARSE_PATHS != 0
}

/// The path tracer's pipelines: for each source a frame runs, one made for what its paths may
/// meet, which runs that source's paths alone; and behind those the one that may meet everything,
/// which runs any source while a source's own compiles.
struct Paths {
    sets: MaskSets<PathPipelines>,
    linked_medium: bool,
}

/// The one member of a [`PathPipelines`] set.
const PIPELINE: [usize; 1] = [0];

impl Paths {
    fn new(device: &Device, kernels: &KernelSet) -> Self {
        Self {
            sets: MaskSets::new(device, PathPipelines { kernels: *kernels }),
            linked_medium: links_medium(kernels),
        }
    }

    /// How many of the pipelines that a frame or a caller waits for are still compiling.
    fn outstanding(&self, exact: bool) -> u32 {
        self.sets.outstanding(exact)
    }

    /// Makes later pipelines on `device` as jobs on `loading`.
    fn attach(&self, device: &Device, loading: &Arc<Loading>) {
        self.sets.attach(device, loading);
    }

    /// Queues, behind the pipelines a view cannot render without and ahead of mounts, the one
    /// that may meet everything: it runs a scene that comes to hold more than its own were made
    /// for, which would wait in black for new ones otherwise.
    fn start_general(&self) {
        self.sets.start_general(&PIPELINE);
    }

    /// What the pipelines a frame with `needs` takes under `lighting` may meet: the bits of the
    /// sources each runs and what their paths may meet. One pipeline runs the view's paths,
    /// outside the reference its update paths and its background layer's, a raygen each, over one
    /// set of hit groups. Where light may reach a real-time view's paths through the surfaces of
    /// solid glass that one runs its full paths and those that run again, and a second, which holds
    /// nothing of the walks that find that light, the others; where the paths gather caustic photons
    /// one more runs the photons, whose stages hold nothing of a view's paths.
    fn wanted(
        &self,
        scene: &SceneLighting,
        needs: PathNeeds,
        lighting: &ViewLighting,
    ) -> WantedPaths {
        wanted(self.linked_medium, scene, needs, lighting)
    }

    /// Asks for the pipelines a view's frame with `needs` takes under `lighting`, and says whether
    /// some are ready for the view's paths. The others compile once that one is ready, and take no
    /// driver thread from it: until then it runs all of the view's paths, at a cost that has the
    /// one for most of them compile ahead of mounts, and a frame runs no photons, whose caustics
    /// its paths carry by their own rays.
    fn ask(
        &self,
        scene: &SceneLighting,
        needs: PathNeeds,
        lighting: &ViewLighting,
    ) -> Result<bool, Error> {
        self.ask_wanted(&self.wanted(scene, needs, lighting), lighting)
    }

    /// [`Self::ask`] for the pipelines that hold `wanted`, as [`Self::wanted`] gives them.
    fn ask_wanted(&self, wanted: &WantedPaths, lighting: &ViewLighting) -> Result<bool, Error> {
        let ready = self.sets.prepare(wanted.paths, &PIPELINE, Urgency::Idle)?;
        if ready {
            for (may, covered) in [
                (wanted.plain, Urgency::Useful),
                (wanted.photons, Urgency::Idle),
            ] {
                if let Some(may) = may {
                    self.sets.prepare(may, &PIPELINE, covered)?;
                }
            }
        }
        // The pipeline that may meet everything is for what the scene comes to hold later: it
        // compiles once the view's own are ready, and takes no driver thread from them.
        if lighting.specialize && ready {
            self.start_general();
        }
        Ok(ready)
    }

    /// Waits for the pipelines made for exactly what a view's frame with `needs` takes under
    /// `lighting`.
    fn wait_exact(
        &self,
        scene: &SceneLighting,
        needs: PathNeeds,
        lighting: &ViewLighting,
    ) -> Result<WaitedPaths, Error> {
        let pipelines = self
            .wanted(scene, needs, lighting)
            .all()
            .map(|may| self.sets.wait_exact(may, &PIPELINE))
            .collect::<Result<_, _>>()?;
        Ok(WaitedPaths {
            _pipelines: pipelines,
        })
    }

    /// The pipeline the paths that may meet `may` run through: the one made for it, or the ready
    /// one that holds the least beyond it, after waiting for it where none is ready. Their slots
    /// hold the parts of what its mask may meet ([`slot_parts`]), which its stages reach.
    fn set(&self, may: u128) -> Result<Arc<MaskSet<PathPipeline>>, Error> {
        self.sets.wait(may, may, &PIPELINE)
    }

    /// The pipelines that run what `wanted` asks for.
    fn frame_sets(&self, wanted: &WantedPaths) -> Result<FrameSets, Error> {
        let paths = self.set(wanted.paths)?;
        let plain = match wanted.plain {
            Some(may) => self.set(may)?,
            None => Arc::clone(&paths),
        };
        let photons = wanted
            .photons
            .and_then(|may| self.sets.ready(may, &PIPELINE));
        Ok(FrameSets {
            paths,
            apart: wanted.plain.is_some(),
            plain,
            photons,
        })
    }

    /// Records `items` paths of `root`'s source, which may meet `may`, in slices of `memory`'s
    /// slots through pipeline `set` ([`Self::set`]); its hit table, which `hits` writes, before
    /// them. The pipeline joins `ran`.
    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        list: &mut CommandList<'_>,
        hits: &HitTableWriter<'_>,
        ran: &mut LaunchedRan,
        features: SceneFeatures,
        root: &PathRoot,
        may: u128,
        set: &Arc<MaskSet<PathPipeline>>,
        memory: &SourceMemory,
        items: u32,
    ) -> Result<(), Error> {
        self.launch(
            list,
            hits,
            ran,
            features,
            root,
            may,
            set,
            |launch, list, table| {
                launch.record(list, table, root, memory, items);
            },
        )
    }

    /// Records `root`'s paths as `record` launches them through pipeline `set`, as
    /// [`Self::record`] does.
    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        list: &mut CommandList<'_>,
        hits: &HitTableWriter<'_>,
        ran: &mut LaunchedRan,
        features: SceneFeatures,
        root: &PathRoot,
        may: u128,
        set: &Arc<MaskSet<PathPipeline>>,
        record: impl FnOnce(&PathPipeline, &mut CommandList<'_>, &HitTable),
    ) -> Result<(), Error> {
        // A pipeline leaves out what its mask rules out whatever a root says.
        let mut asks = scene_may(features) | root_may(root);
        let apart = LIGHT_WALKS_APART | LIGHT_FULL_PATHS | LIGHT_REPLAYS;
        if root.light_flags & apart == LIGHT_WALKS_APART {
            asks &= !may_manifolds();
        }
        assert!(
            asks & !may == 0,
            "a path root asks for {asks:#x}, beyond the {may:#x} its pipeline holds"
        );
        let launch = set.member(0).get().expect("the set's pipeline is ready");
        assert!(
            launch.has_first_vertex || root.dielectric_flags & DIELECTRIC_REFERENCE != 0,
            "a real-time view requires the first vertex callable"
        );
        let table = self.table(list, hits, set)?;
        record(launch, list, &table);
        ran.held.push(Arc::clone(set));
        Ok(())
    }

    /// As [`Self::record`], for the launches over a list that `listed` says.
    #[allow(clippy::too_many_arguments)]
    fn record_listed(
        &self,
        list: &mut CommandList<'_>,
        hits: &HitTableWriter<'_>,
        ran: &mut LaunchedRan,
        features: SceneFeatures,
        root: &PathRoot,
        may: u128,
        set: &Arc<MaskSet<PathPipeline>>,
        listed: &ListedLaunches,
    ) -> Result<(), Error> {
        self.launch(
            list,
            hits,
            ran,
            features,
            root,
            may,
            set,
            |launch, list, table| launch.record_indirect(list, table, root, listed),
        )
    }

    /// The scene's hit table of pipeline `set`, which `hits` writes where the frame has not yet.
    fn table(
        &self,
        list: &mut CommandList<'_>,
        hits: &HitTableWriter<'_>,
        set: &MaskSet<PathPipeline>,
    ) -> Result<HitTable, Error> {
        let launch = set.member(0).get().expect("the set's pipeline is ready");
        let (pipeline, groups) = launch.hit_pipeline();
        Ok(hits.table(list, pipeline, groups)?)
    }
}

/// A launch of a view's paths: its root, what they may meet, the pipeline they run through,
/// whether they list companion wavelengths and how many they are.
struct ViewLaunch {
    root: PathRoot,
    may: u128,
    set: Arc<MaskSet<PathPipeline>>,
    companions: bool,
    items: u32,
}

/// The per-view lighting kernels of one device.
pub struct LightingKernels {
    paths: Arc<Paths>,
    support: SupportKernels,
    _tables: BsdfTables,
}

impl LightingKernels {
    /// Compiles the kernels every scene runs alike one after another on the calling thread.
    /// `kernels` replaces modules as [`SceneLighting::new`] does. The kernels read `tables` and
    /// keep them alive. The path pipelines, the guide resolve, the layer guides, the froxels'
    /// light pass, media apply and the companion wavelengths' resolve compile for what a scene
    /// may hold when a view first asks for them ([`Self::prepare_paths`]).
    pub fn new(device: &Device, kernels: &KernelSet, tables: &BsdfTables) -> Result<Self, Error> {
        Ok(Self {
            paths: Arc::new(Paths::new(device, kernels)),
            support: SupportKernels::new(device, kernels)?,
            _tables: tables.clone(),
        })
    }

    /// [`Self::new`] as jobs on `loading`, one per pipeline. Returns at once; a job that fails or
    /// panics reports it through [`CompilingKernels::finish`].
    pub fn spawn(
        device: &Device,
        kernels: &'static KernelSet,
        tables: &BsdfTables,
        loading: &Arc<Loading>,
    ) -> CompilingKernels {
        let masked = Arc::new(MaskedSupport::new(device, kernels));
        masked.attach(device, loading);
        let paths = Arc::new(Paths::new(device, kernels));
        paths.attach(device, loading);
        let variant = device.caps().kernels;
        loading.spawn(move || crate::launch::ready_common_code(kernels, variant));
        CompilingKernels {
            device: device.clone(),
            kernels,
            loading: Arc::clone(loading),
            paths,
            masked,
            support: SupportKernels::pipelines()
                .map(|compile| {
                    let device = device.clone();
                    loading.spawn_result_at(Urgency::Needed, move || compile(&device, kernels))
                })
                .collect(),
            tables: tables.clone(),
        }
    }

    /// Compiles the path kernels' later pipelines on `device` as jobs on `loading` from here on,
    /// whatever device the kernels were made on (one that only reads its caches, say).
    /// [`CompilingKernels::finish`] calls it; kernels from [`Self::new`] compile their later
    /// pipelines on the calling thread until this call.
    pub fn attach(&self, device: &Device, loading: &Arc<Loading>) {
        self.paths.attach(device, loading);
        self.support.masked.attach(device, loading);
    }

    /// Queues every path pipeline no view has asked for yet: what [`Self::prepare_paths`] queues
    /// behind a view's own. A caller that compiles ahead of its first frame calls this
    /// and runs the loading side's jobs.
    pub fn compile_rest(&self) {
        self.paths.start_general();
        self.support.masked.start_general();
    }

    /// The masked support kernels with the mask of `pass`'s frame under `lighting`, and
    /// which of them the frame runs.
    fn masked_frame(&self, pass: &ViewPass, lighting: &ViewLighting) -> MaskedFrame<'_> {
        let kernels = &*self.support.masked;
        MaskedFrame {
            kernels,
            may: support_may(
                kernels.linked_medium(),
                pass.scene_features,
                pass.frosted_glass,
                lighting,
            ),
            runs: support_runs(
                kernels,
                pass.scene_features,
                pass.particle_lighting,
                lighting,
            ),
        }
    }

    /// Asks for the path pipelines and the masked support kernels a view's frame with `needs`
    /// takes under `lighting`, and says whether they are ready. The frame's record calls wait
    /// for them otherwise, so a caller that would rather show a frame without paths asks here
    /// first. An error where one of them failed to compile.
    pub fn prepare_paths(
        &self,
        scene: &SceneLighting,
        needs: PathNeeds,
        lighting: &ViewLighting,
    ) -> Result<bool, Error> {
        let support = ask_support(&self.support.masked, needs, lighting)?;
        Ok(self.paths.ask(scene, needs, lighting)? && support)
    }

    /// Waits for the kernels paths do without until they are ready and then for the pipelines
    /// made for exactly what a view's frame with `needs` takes under `lighting`, running queued
    /// loading jobs on this thread meanwhile: the frame then runs what it would once every
    /// compile had finished, whatever else is ready. The caller keeps what this returns until
    /// [`Self::record_paths`] has recorded that frame: the pipelines stay for it meanwhile.
    pub fn wait_paths(
        &self,
        scene: &SceneLighting,
        needs: PathNeeds,
        lighting: &ViewLighting,
    ) -> Result<WaitedPaths, Error> {
        let _zone = orr_gpu::zone!("wait for path pipelines");
        // The masked support kernels compile beside the path pipelines waited for first.
        ask_support(&self.support.masked, needs, lighting)?;
        let waited = self.paths.wait_exact(scene, needs, lighting)?;
        let masked = &self.support.masked;
        let may = support_may(
            masked.linked_medium(),
            needs.features,
            needs.frosted_glass,
            lighting,
        );
        let particle_lighting = needs.particle_lighting || masked.particle_lighting();
        let runs = support_runs(masked, needs.features, particle_lighting, lighting);
        masked.wait_exact(may, runs)?;
        Ok(waited)
    }

    /// How many pipelines a frame or a caller waits for are still compiling: not those made for
    /// exactly a view's mask while ones that hold more stand in for them, which only save time
    /// later, but where `exact`, which says the caller takes those made for exactly its view
    /// ([`Self::wait_paths`]).
    pub fn outstanding(&self, exact: bool) -> u32 {
        self.paths.outstanding(exact) + self.support.masked.outstanding(exact)
    }

    /// Records the froxel passes of `pass` after the scene's [`SceneLighting::record`], the view's
    /// raster half and [`LightingView::begin`]: picks the shadowed directional lights, writes the
    /// linked medium into the froxels, the light reaching those in front of the view's surfaces
    /// (blended with their reprojected history) and each column's in-scatter and transmittance,
    /// then the aerial-perspective LUT from
    /// [`near_range`](crate::SceneLightingSettings::near_range) to [`MediaSettings::ap_range`],
    /// and, where the kernels link a medium, what the scene's geometry blocks of the light past it
    /// to [`MediaSettings::shadow_range`]. The outputs are visible to later compute and ray stages.
    /// Makes the view's froxel targets at its first call and when the extent or the media settings
    /// that shape them change; a history reset, a new `near_range` and new targets restart the
    /// froxel history.
    ///
    /// A pass runs only where something reads what it writes. A camera segment can hold a medium,
    /// which the froxels' medium, their integration, the aerial-perspective LUT and media apply
    /// serve, while the kernels link one, the scene holds a medium proxy, a smoke entry or a
    /// material that bounds an interior, or [`ViewLighting::camera_medium`] is set. The froxels'
    /// light has a reader while the kernels link a medium, the scene holds a medium proxy, a smoke
    /// entry or an interior that scatters, [`camera_medium`](ViewLighting::camera_medium) is set or
    /// [`ViewPass::particle_lighting`] is. [`LightingDebugView::Media`] and
    /// [`LightingDebugView::Froxels`] read everything. With neither kind of reader the view frees
    /// its froxel targets and only the shadowed lights are picked. The froxel history starts over
    /// when the light gets a reader again.
    ///
    /// Where the light pass runs and a light may reach its froxels through the surfaces of solid
    /// glass, the view's path pipeline walks that light's chains (`hits` writes its hit table),
    /// in the slots the view's full paths take later: the shadowed directional lights' from inside
    /// an interior, and any other whose shadow ray meets solid glass.
    pub fn record_media(
        &self,
        list: &mut CommandList<'_>,
        scene: &SceneLighting,
        view: &mut LightingView,
        pass: &ViewPass,
        lighting: &ViewLighting,
        hits: &HitTableWriter<'_>,
    ) -> Result<(), Error> {
        let _zone = orr_gpu::zone!("record media");
        let masked = self.masked_frame(pass, lighting);
        let paths = &*self.paths;
        let wanted = paths.wanted(scene, pass.path_needs(), lighting);
        paths.ask_wanted(&wanted, lighting)?;
        // What the frame's paths take of the scratch, beside which the froxels' light pass places
        // its records.
        let sets = paths.frame_sets(&wanted)?;
        for (tenant, bytes) in path_ranges(scene, view.extent, pass, lighting, masked.runs, &sets) {
            view.scratch.ask(tenant, &bytes);
        }
        let set = froxel_walk_set(&sets, masked.runs);
        let walks = match &set {
            Some(set) => {
                let launch = set.member(0).get().expect("the set's pipeline is ready");
                let (pipeline, groups) = launch.hit_pipeline();
                let table = hits.table(list, pipeline, groups)?;
                let (parts, sparse) = (slot_parts(set.may()), runs_sparse(set));
                let block = path_block(true, learned_light(lighting));
                let words = view.scratch.placed(Tenant::FullPaths)?;
                let memory = view.launched.full(
                    &view.device,
                    &words,
                    view.extent,
                    block,
                    true,
                    parts,
                    sparse,
                )?;
                Some(FroxelWalks {
                    pipeline: launch,
                    table,
                    root: froxel_walk_root(scene, pass, lighting, view.extent),
                    header: memory.header(),
                    slots: memory.slots(),
                })
            }
            None => None,
        };
        self.support
            .media
            .record(list, scene, view, pass, lighting, masked, walks)?;
        view.froxels_walked = set;
        Ok(())
    }

    /// Records media apply into `view`'s radiance after [`Self::record_media`] and the paths that
    /// wrote the radiance: each pixel's radiance $\times$ the transmittance over its camera segment
    /// to its surface, plus the in-scatter over it, from the froxels to the scene's
    /// [`near_range`](crate::SceneLightingSettings::near_range), the aerial-perspective LUT to
    /// [`MediaSettings::ap_range`] and a march past it, less what the far shadows block. Sky pixels
    /// take the froxels' whole range; the environment carries the medium beyond, and loses what the
    /// far shadows block of it. Medium proxies the camera ray crosses, at most
    /// the nearest 4 per pixel, are marched per pixel at their voxel spacing, lit by the froxels'
    /// isotropic light and [`MediaSettings::proxy_shadow_rays`] shadow rays. Smoke producers come
    /// through the froxels inside `near_range` and as one lit layer per pixel past it. The
    /// reference's paths take the linked medium themselves, and it marches the proxies and smoke
    /// per pixel. Where no camera segment can hold a medium ([`Self::record_media`]) the radiance
    /// stays as the paths wrote it. Also writes the frame's [`LightingView::particle_lighting`] for
    /// the transparency hook after it. Orders nothing after it. Waits for media apply's pipeline
    /// where no view asked for it ahead ([`Self::prepare_paths`]); an error where it failed to
    /// compile.
    pub fn record_media_apply(
        &self,
        list: &mut CommandList<'_>,
        scene: &SceneLighting,
        view: &mut LightingView,
        pass: &ViewPass,
        lighting: &ViewLighting,
    ) -> Result<(), Error> {
        let _zone = orr_gpu::zone!("record media apply");
        let masked = self.masked_frame(pass, lighting);
        self.support
            .media
            .record_apply(list, scene, view, pass, lighting, masked)
    }

    /// Records the view's paths of `pass` into `view`'s radiance and light feedback after the
    /// scene's [`SceneLighting::record`], the view's raster half in the same or an earlier list and
    /// [`Self::record_media`] where that runs in the frame: its local light samplers, its layer
    /// guides, the world cache's update paths and the view dispatch; orders nothing after it. The
    /// layer guides cover the $8 \times 8$ tiles the G-buffer's layer tiles mark and the tiles
    /// beside them, where a camera ray up to the opaque depth finds each pixel's first dielectric
    /// or presence layer and leaves its guide for [`Self::record_guides`]. Every tile counts while
    /// a layer may lie before the near plane, while [`ViewLighting::camera_medium`] is set and when
    /// the G-buffer has no layer tiles. The scene's first real-time view of a frame then traces the
    /// caustic photons the frame launches ([`crate::CausticSettings`]) and resolves the scene's
    /// grid, which every view's paths of the frame gather from; the reference traces photons of its
    /// own each frame into the view's map ([`ReferenceSettings::photons`]). One path per pixel
    /// follows, in a launch per slice of the view's paths, from the first layer on those tiles and
    /// elsewhere from the G-buffer's surface. Outside the reference, segments between layers read
    /// the froxels of [`Self::record_media`] of the same frame where it ran, and those froxels hold
    /// the camera segment through an interior, which media apply adds; without them the path
    /// samples it. In a frame that updates the world cache, the scene's first view traces one
    /// update path per [`update_block`](crate::WorldCacheSettings::update_block)$^2$ pixels, more
    /// where the scene has hair and the view few pixels, its later views one per four times as
    /// many; a view under [`ViewLighting::sparse_paths`] may trace none. The reference traces none,
    /// never reads the cache, builds no local samplers and adds nothing to the scene's light
    /// feedback; it traces its camera rays through its lens in the same paths. With
    /// [`ViewPass::dof_background`] a dispatch of its own writes the view's background layer, made
    /// at the first such call; without it the layer is freed. [`ViewPass::overlay_front`] clears
    /// the view's front layer the same way, and pixels with layers take the first as their front
    /// layer. With [`ViewPass::frosted_glass`] the view keeps each pixel's background and
    /// rough-transmission blur for [`Self::record_frosted_glass`]. `hits` writes the scene's hit
    /// table of each pipeline the frame's paths run through.
    ///
    /// An error where `lighting` asks for more bounces than a path counts, which is
    /// [`MAX_BOUNCES`], or more light candidates than [`MAX_DI_CANDIDATES`], fails
    /// [`ViewLighting::check_reference`], or asks for a reference with
    /// [`ViewPass::frosted_glass`].
    #[allow(clippy::too_many_arguments)]
    pub fn record_paths(
        &self,
        list: &mut CommandList<'_>,
        scene: &SceneLighting,
        view: &mut LightingView,
        pass: &ViewPass,
        lighting: &ViewLighting,
        hits: &HitTableWriter<'_>,
    ) -> Result<(), Error> {
        let _zone = orr_gpu::zone!("record paths");
        if lighting.max_bounces > MAX_BOUNCES {
            return Err(Error::Settings("max_bounces must be at most MAX_BOUNCES"));
        }
        if lighting
            .primary_di_candidates
            .max(lighting.bounce_di_candidates)
            > MAX_DI_CANDIDATES
        {
            return Err(Error::Settings(
                "primary_di_candidates and bounce_di_candidates must be at most MAX_DI_CANDIDATES",
            ));
        }
        let reference = lighting.reference.is_some();
        if view.radiance().desc().format != LightingView::radiance_format(reference) {
            return Err(Error::Settings(
                "the view's radiance target is not at the radiance format of its settings",
            ));
        }
        lighting.check_reference()?;
        if reference && pass.frosted_glass {
            return Err(Error::Settings(
                "the reference traces rough glass itself and takes no frosted-glass pass",
            ));
        }
        let (roulette_depth, lens) = match lighting.reference {
            Some(r) => (REFERENCE_ROULETTE_DEPTH, Some(r.lens.unwrap_or(PINHOLE))),
            None => (ROULETTE_DEPTH, None),
        };
        let mode = path_mode(lighting);
        let sparse_paths = traces_sparse_paths(scene, pass.scene_features, lighting);
        let updates = runs_updates(pass.scene_features, lighting, sparse_paths)
            && scene.updates_cache(view.fed);
        if updates {
            view.fed = Some(pass.frame);
        }
        let first = updates && scene.first_view(pass.frame);
        let update_block = update_block(
            scene.world_cache_settings().update_block,
            view.extent,
            pass.scene_features,
        ) * if first { 1 } else { 2 };
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        let local_share = local_share(lighting);
        let local = local_share > 0.0;
        if std::mem::take(&mut view.feedback_new) {
            for feedback in &view.feedback {
                list.discard(&feedback.target.texture);
            }
        }
        let written = view.feedback_index;
        view.feedback_index = 1 - written;
        view.feedback[written].tables = scene.light_tables();
        if local {
            let root = view.local_roots.write(
                slot,
                local::Root {
                    scene: pass.scene,
                    view: pass.view,
                    gbuffer: pass.gbuffer,
                    set: scene.light_set(),
                    local: view.local.gpu(),
                    previous: view.feedback[1 - written].sampled,
                    columns: view.local_tiles[0],
                    share: local_share,
                    reset: u32::from(view.history_reset),
                    frame: pass.sample_index,
                    seed: pass.seed,
                    fed_lights: view.feedback[1 - written].tables.lights,
                    fed_entries: view.feedback[1 - written].tables.entries,
                    _pad0: 0,
                    _pad1: 0,
                },
            );
            let [w, h] = view.local_tiles;
            list.begin_pass("local light samplers", false);
            list.dispatch(&self.support.local, root, [w, h, 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch(&self.support.refine, root, [w, h, 1]);
            // The first vertices read the samples of each sampler's mixture ready drawn.
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch(&self.support.presample, root, [w, h, 1]);
            list.end_pass();
            list.barrier(
                Stages::COMPUTE,
                Stages::COMPUTE | Stages::RAY,
                Hazards::empty(),
            );
        }
        if pass.dof_background.is_none() {
            view.dof = None;
        } else if view.dof.is_none() {
            let target = OptionalTarget::new(
                &view.device,
                Format::Rgba16Float,
                view.extent,
                "dof background",
            )?;
            list.discard(&target.texture);
            view.dof = Some(DofLayer { target, frame: 0 });
        }
        if !pass.overlay_front {
            view.overlay_front = None;
        } else {
            if view.overlay_front.is_none() {
                let front = OverlayFront::new(&view.device, view.extent)?;
                list.discard(&front.depth.texture);
                list.discard(&front.motion.texture);
                list.discard(&front.weight.texture);
                view.overlay_front = Some(front);
            }
            let front = view.overlay_front.as_mut().expect("made above");
            front.frame = pass.frame;
            front.dispatch(
                list,
                &self.support.overlay_clear,
                "overlay front clear",
                view.extent,
                TextureIndex::NONE,
                GpuPtr::NULL,
            );
        }
        let (dof_background, dof_mask, dof_focus, dof_aperture) =
            match (pass.dof_background, view.dof.as_mut()) {
                (Some(d), Some(layer)) => {
                    layer.frame = pass.frame;
                    (
                        layer.target.store,
                        d.mask,
                        d.focus_distance,
                        d.aperture_radius,
                    )
                }
                _ => (
                    StorageImageIndex::NONE,
                    TextureIndex::NONE,
                    GpuPtr::NULL,
                    0.0,
                ),
            };
        let reuse = reuses_lights(lighting);
        // Light reuse's memory, made where it starts and dropped where it stops, so that a view
        // that takes it up again starts without history.
        let fresh = reuse.is_some() && view.reuse.is_none();
        if let Some(settings) = reuse {
            if settings.neighbors > MAX_REUSE_NEIGHBORS {
                return Err(Error::Settings(
                    "light_reuse.neighbors must be at most MAX_REUSE_NEIGHBORS",
                ));
            }
            if settings.candidates == 0 || settings.candidates > MAX_DI_CANDIDATES {
                return Err(Error::Settings(
                    "light_reuse.candidates must be from 1 to MAX_DI_CANDIDATES",
                ));
            }
            if fresh {
                let pixels = u64::from(view.extent[0]) * u64::from(view.extent[1]);
                view.reuse = Some(ReuseMemory::new(&view.device, pixels)?);
            }
        } else {
            view.reuse = None;
        }
        let first_lights = view
            .reuse
            .as_ref()
            .map_or(GpuPtr::NULL, |m| m.first_lights.gpu());
        let mut flags = 0;
        let mut froxels = view.media.volume(pass.frame);
        if reference {
            flags |= DIELECTRIC_REFERENCE;
            froxels = GpuPtr::NULL;
            if self.support.masked.linked_medium() {
                flags |= DIELECTRIC_LINKED_MEDIUM;
            }
        }
        if lighting.debug_view == LightingDebugView::DielectricLayer {
            flags |= DIELECTRIC_DEBUG_LAYER;
        }
        if lighting.dispersion {
            flags |= DIELECTRIC_DISPERSION;
        }
        let frosts = frosts(pass.frosted_glass, pass.scene_features);
        if frosts {
            flags |= DIELECTRIC_FROST;
        }
        let runs = self.masked_frame(pass, lighting).runs;
        let paths = &*self.paths;
        let wanted = paths.wanted(scene, pass.path_needs(), lighting);
        paths.ask_wanted(&wanted, lighting)?;
        let may = wanted.paths;
        // A pipeline holding more than the frame asked may run it, and its slots hold what that
        // one's stages reach. Where the paths of a real-time view may walk to the light behind
        // solid glass, its full paths do for their blocks, and the others run through a pipeline
        // that holds no walk.
        let sets = paths.frame_sets(&wanted)?;
        let ranges = path_ranges(scene, view.extent, pass, lighting, runs, &sets);
        let FrameSets {
            paths: set,
            apart,
            plain,
            photons,
        } = sets;
        let [full_words, photon_words, memory, view_words, update_words] =
            view.scratch.place_all(ranges)?;
        view.layers = runs.layer_guides.then_some(Layers {
            frame: pass.frame,
            frosts,
            memory,
        });
        let path_root = PathRoot {
            scene: pass.scene,
            view: pass.view,
            gbuffer: pass.gbuffer,
            set: scene.light_set(),
            cache: scene.world_cache(pass.frame),
            local: if local {
                view.local.gpu()
            } else {
                GpuPtr::NULL
            },
            radiance: view.targets.radiance.storage(0),
            candidates: lighting.primary_di_candidates | lighting.bounce_di_candidates << 16,
            first_lights,
            bounces: path_bounces(lighting, pass.scene_features),
            roulette_depth,
            mode,
            frame: pass.sample_index,
            seed: pass.seed,
            segment_steps: lighting.media.segment_steps,
            aperture_radius: lens.map_or_default(|l| l.aperture_radius),
            focus_distance: lens.map_or_default(|l| l.focus_distance),
            cache_flags: if reference {
                0
            } else if sparse_paths {
                CACHE_TERMINATE | CACHE_SPARSE
            } else {
                CACHE_TERMINATE
            },
            block: 1,
            feedback: view.feedback[written].target.store,
            local_columns: view.local_tiles[0],
            light_flags: if reference { 0 } else { LIGHT_FEEDBACK_COUNT }
                | if reference
                    && pass
                        .scene_features
                        .contains(SceneFeatures::DRAWN_ENVIRONMENT)
                {
                    LIGHT_ENVIRONMENT_BY_RAYS
                } else {
                    0
                },
            layers: view.layer_guides(pass.frame),
            froxels,
            dielectric_depth: dielectric_depth(lighting),
            camera_medium: lighting.camera_medium.map_or(NO_MATERIAL, |m| m.0),
            dielectric_flags: flags,
            sss_max_steps: if reference {
                REFERENCE_SSS_STEPS
            } else {
                lighting.sss_max_steps.clamp(1, REFERENCE_SSS_STEPS)
            },
            subsurface_table: self.support.subsurface_table.gpu(),
            sss_flags: match lighting.sss_depth {
                SubsurfaceDepth::Every => 0,
                SubsurfaceDepth::FirstEvent => SSS_FIRST_ONLY,
                SubsurfaceDepth::PrimaryOnly => SSS_PRIMARY_ONLY,
            },
            pixel_fraction: pixel_fraction(lighting),
            dof_background,
            dof_mask,
            dof_focus,
            dof_aperture,
            source: PATH_SOURCE_VIEW,
            overlay_front: view.overlay_front_words(pass.frame),
            caustics: GpuPtr::NULL,
            slice_base: 0,
            slice_count: 0,
            source_data: GpuPtr::NULL,
            launch: GpuPtr::NULL,
            width: view.extent[0],
            width_multiplier: pixel_divisor(view.extent[0]),
            launched: COMPANIONS_NONE,
        };
        if let Some(settings) = reuse {
            let [w, h] = view.extent.map(|e| e.div_ceil(8));
            let groups = [w, h, 1];
            let memory = view.reuse.as_mut().expect("made above");
            memory.current = 1 - memory.current;
            let mut flags = 0;
            if settings.temporal && !view.history_reset && !fresh {
                flags |= RESTIR_HISTORY;
            }
            if settings.drop_blocked {
                flags |= RESTIR_DROPS_BLOCKED;
            }
            let pixels = u64::from(view.extent[0]) * u64::from(view.extent[1]);
            let root = RestirRoot {
                scene: pass.scene,
                view: pass.view,
                gbuffer: pass.gbuffer,
                set: scene.light_set(),
                local: path_root.local,
                history: memory.first_lights.gpu().offset(pixels).cast(),
                temporal: memory.temporal.gpu(),
                surfaces: memory.surfaces[memory.current].gpu(),
                previous_surfaces: memory.surfaces[1 - memory.current].gpu(),
                first_lights,
                subsurface_table: path_root.subsurface_table,
                dielectric_flags: path_root.dielectric_flags,
                sss_flags: path_root.sss_flags,
                width: view.extent[0],
                local_columns: view.local_tiles[0],
                frame: path_root.frame,
                seed: path_root.seed,
                candidates: settings.candidates,
                neighbors: settings.neighbors,
                radius: settings.radius,
                confidence_cap: settings.confidence_cap,
                flags,
                decorrelation: settings.decorrelation,
                _pad0: 0,
                _pad1: 0,
            };
            let passes = [
                (Masked::ReuseInitial, "light reuse initial"),
                (Masked::ReuseSpatial, "light reuse spatial"),
            ];
            let masked = self
                .masked_frame(pass, lighting)
                .take_all(&passes.map(|(kernel, _)| kernel))?;
            if !lighting.stage_passes {
                list.begin_pass("light reuse", false);
            }
            for (k, (kernel, name)) in passes.into_iter().enumerate() {
                if k > 0 {
                    list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
                }
                if lighting.stage_passes {
                    list.begin_pass(name, false);
                }
                let kernel = masked.get(kernel).expect("taken above");
                list.dispatch_inline(kernel, &root, groups);
                if lighting.stage_passes {
                    list.end_pass();
                }
            }
            if !lighting.stage_passes {
                list.end_pass();
            }
            list.barrier(Stages::COMPUTE, Stages::RAY, Hazards::empty());
        }
        view.launched_ran = LaunchedRan {
            asked: wanted.union(),
            held: Vec::new(),
        };
        // The frame's caustic photons, which the paths gather where they ran.
        if wanted.photons.is_some() && view.history_reset() {
            scene.caustics().cut();
        }
        let caustics = match &photons {
            Some(set) => self.record_photons(
                list,
                scene,
                view,
                pass,
                lighting,
                &path_root,
                hits,
                set,
                &photon_words,
            )?,
            None => {
                view.photon_map = None;
                GpuPtr::NULL
            }
        };
        if runs.layer_guides {
            self.record_layers(list, view, pass, lighting, &path_root)?;
        } else if pass.overlay_front {
            // The paths write the words the overlay front's clear wrote.
            list.barrier(Stages::COMPUTE, Stages::RAY, Hazards::empty());
        }
        // Learned light's memory, made where it starts and dropped where it stops or the scene starts
        // over.
        if !learned_light(lighting) || view.started_over {
            view.learned = None;
        }
        let learned = if learned_light(lighting) {
            let set = self.masked_frame(pass, lighting).take_all(LEARNED_LIGHT)?;
            if view.learned.is_none() {
                view.learned = Some(LearnedLight::new(&view.device, list, scene, view.extent)?);
            }
            let light = view.learned.as_mut().expect("made above");
            let gpu = light.begin(
                list,
                &set,
                (scene, path_root.scene),
                pass.frame,
                view.history_reset,
            );
            Some((gpu, set))
        } else {
            None
        };
        let pixels = view.extent[0] * view.extent[1];
        let update = if updates {
            full_paths(view.extent, update_block)
        } else {
            0
        };
        let root = PathRoot {
            caustics,
            block: path_block(apart, learned.is_some()),
            source_data: learned
                .as_ref()
                .map_or(GpuPtr::NULL, |(light, _)| light.cast()),
            ..path_root
        };
        let background = pass.dof_background.is_some();
        let view_parts = view_parts(&plain, apart, runs);
        list.begin_pass(
            if update == 0 || lighting.stage_passes {
                "view paths"
            } else {
                "view and update paths"
            },
            false,
        );
        let features = pass.scene_features;
        let ran = &mut view.launched_ran;
        let view_root = PathRoot {
            light_flags: root.light_flags | if apart { LIGHT_WALKS_APART } else { 0 },
            ..root
        };
        let view_sparse = runs_sparse(&plain);
        let parts = slot_parts(set.may());
        let mut launches = vec![ViewLaunch {
            root: view_root,
            may: wanted.plain.unwrap_or(may),
            set: plain,
            companions: view_parts.companions,
            items: pixels,
        }];
        if apart || sparse_paths {
            // The full paths write the pixels the view's launch left. Under sparse paths they draw
            // their first lights afresh, as update paths do: what light reuse keeps for a pixel is
            // biased where it drops blocked samples and lags behind the light, and the cache would
            // carry that everywhere.
            let full_root = PathRoot {
                first_lights: if sparse_paths {
                    GpuPtr::NULL
                } else {
                    root.first_lights
                },
                light_flags: view_root.light_flags | LIGHT_FULL_PATHS,
                ..root
            };
            let full_parts = lists_companions(parts, runs);
            view.launched.full(
                &view.device,
                &full_words,
                view.extent,
                root.block,
                apart,
                full_parts,
                runs_sparse(&set),
            )?;
            launches.push(ViewLaunch {
                root: full_root,
                may,
                set: Arc::clone(&set),
                companions: full_parts.companions,
                items: full_paths(view.extent, root.block),
            });
        } else {
            view.launched.drop_full();
        }
        view.launched.view(
            &view.device,
            &view_words,
            view.extent,
            view_parts,
            view_sparse,
        )?;
        let replays = view.launched.clear_replays(list);
        // Nothing orders the launches of one source's paths after another's, so they may run side by
        // side: all that orders work before a launch comes before both.
        let mut splits = Vec::new();
        for (memory, l) in view.launched.of_view().zip(&launches) {
            paths.table(list, hits, &l.set)?;
            if l.companions
                && let Some(c) = memory.clear_companions(&view.device, list, slot)
            {
                splits.push((l.root, l.may, Arc::clone(&l.set), c));
            }
        }
        for (k, (memory, l)) in view.launched.of_view().zip(&launches).enumerate() {
            if k > 0 && lighting.stage_passes {
                list.end_pass();
                list.begin_pass("full paths", false);
            }
            paths.record(
                list, hits, ran, features, &l.root, l.may, &l.set, memory, l.items,
            )?;
        }
        if update > 0 && lighting.stage_passes {
            list.end_pass();
            list.begin_pass("update paths", false);
        }
        if update > 0 {
            paths.record(
                list,
                hits,
                ran,
                features,
                &update_root(&root, update_block),
                may,
                &set,
                view.launched
                    .update(&view.device, &update_words, update, update_parts(parts))?,
                update,
            )?;
        }
        // The companions run after the update paths, which need nothing of theirs.
        if !splits.is_empty() {
            if lighting.stage_passes {
                list.end_pass();
                list.begin_pass("companion wavelengths", false);
            }
            list.barrier(Stages::RAY, Stages::RAY, Hazards::DRAW_ARGUMENTS);
            for (root, may, set, c) in &mut splits {
                root.launched = COMPANIONS_RUN;
                root.launch = c.launches.header;
                paths.record_listed(list, hits, ran, features, root, *may, set, &c.launches)?;
            }
            list.barrier(Stages::RAY, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
            let masked = self.masked_frame(pass, lighting).take(Masked::Companions)?;
            let pipeline = masked.get(Masked::Companions).expect("taken above");
            for (root, _, _, c) in &splits {
                list.dispatch_indirect_inline(pipeline, root, c.resolve.cast());
            }
            view.launched.read_back_companions(list, slot);
        }
        if let Some(replays) = &replays {
            // The paths that left a light run again in the slots of the full paths, which are done
            // with them.
            if lighting.stage_passes {
                list.end_pass();
                list.begin_pass("replayed paths", false);
            }
            list.barrier(
                Stages::RAY | Stages::COMPUTE,
                Stages::RAY,
                Hazards::DRAW_ARGUMENTS,
            );
            let root = PathRoot {
                light_flags: view_root.light_flags | LIGHT_REPLAYS,
                ..view_root
            };
            paths.record_listed(list, hits, ran, features, &root, may, &set, replays)?;
        }
        if learned.is_some() || replays.is_some() {
            if learned.is_some() && lighting.stage_passes {
                list.end_pass();
                list.begin_pass("learned light", false);
            }
            list.barrier(
                Stages::RAY | Stages::COMPUTE,
                Stages::COMPUTE,
                Hazards::empty(),
            );
        }
        let light = view.learned.as_mut().zip(learned.as_ref());
        if let Some((light, (_, kernels))) = &light {
            light.answer(list, kernels, &view_root);
        }
        if let Some(replays) = &replays {
            if learned.is_some() {
                list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            }
            let block_root = PathRoot {
                launch: replays.header,
                ..view_root
            };
            let kernel = &self.support.block_light;
            let [gx, gy, _] = kernel.workgroup();
            let [x, y] = view.extent.map(|e| e.div_ceil(root.block));
            list.dispatch_inline(kernel, &block_root, [x.div_ceil(gx), y.div_ceil(gy), 1]);
        }
        if let Some((light, (gpu, kernels))) = light {
            light.learn(list, kernels, *gpu, pass.frame);
        }
        list.end_pass();
        if background {
            list.begin_pass("background paths", false);
            // The background layer's paths take the slots of the view's full paths where those walk
            // for the view, as they walk themselves, and else the view paths', which both are done
            // with.
            list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
            // The background layer's path is the full one at the view path's other settings.
            let background_root = PathRoot {
                source: PATH_SOURCE_BACKGROUND,
                mode: 0,
                first_lights: GpuPtr::NULL,
                pixel_fraction: 1.0,
                source_data: GpuPtr::NULL,
                cache_flags: root.cache_flags & !CACHE_SPARSE,
                ..root
            };
            let memory = if apart {
                view.launched.full(
                    &view.device,
                    &full_words,
                    view.extent,
                    root.block,
                    apart,
                    parts,
                    runs_sparse(&set),
                )?
            } else {
                view.launched.view(
                    &view.device,
                    &view_words,
                    view.extent,
                    parts,
                    runs_sparse(&set),
                )?
            };
            paths.record(
                list,
                hits,
                ran,
                features,
                &background_root,
                may,
                &set,
                memory,
                pixels,
            )?;
            list.end_pass();
        }
        list.barrier(
            Stages::RAY | Stages::COMPUTE,
            Stages::COMPUTE | Stages::RAY,
            Hazards::empty(),
        );
        Ok(())
    }

    /// Records the frame's caustic photons where `view` traces them, through pipeline `set` with its
    /// hit table, which `hits` writes, in slots in `words`, from the view paths' root `path`; and
    /// returns the caustics its paths gather from: the
    /// scene's grid, whose photons and resolve the scene's first real-time view of a frame that
    /// launches photons records, or under the reference the view's own map, filled each frame; null
    /// with caustics off.
    #[allow(clippy::too_many_arguments)]
    fn record_photons(
        &self,
        list: &mut CommandList<'_>,
        scene: &SceneLighting,
        view: &mut LightingView,
        pass: &ViewPass,
        lighting: &ViewLighting,
        path: &PathRoot,
        hits: &HitTableWriter<'_>,
        set: &Arc<MaskSet<PathPipeline>>,
        words: &Arc<[Range]>,
    ) -> Result<GpuPtr<CausticsGpu>, Error> {
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        let caustics = scene.caustics();
        let grid = caustics.root(slot);
        let (root, photons) = match lighting.reference {
            Some(r) if r.photons > 0 && grid != GpuPtr::NULL => {
                if r.photons > crate::MAX_PHOTONS {
                    return Err(Error::Settings(
                        "reference photons must be at most MAX_PHOTONS",
                    ));
                }
                if !view.photon_map.as_ref().is_some_and(|m| m.holds(r.photons)) {
                    view.photon_map = None;
                    view.photon_map = Some(PhotonMap::new(&view.device, r.photons)?);
                }
                let map = view.photon_map.as_mut().expect("made above");
                map.advance(view.history_reset || view.camera_moved, r.photon_radius);
                let offset = photon_offset(pass.sample_index, pass.seed);
                list.begin_pass("caustic photon map", false);
                list.barrier(
                    Stages::COMPUTE | Stages::RAY,
                    Stages::COMPUTE,
                    Hazards::empty(),
                );
                let root = caustics.record_map(list, map, slot, r.photons, offset);
                list.barrier(
                    Stages::COMPUTE,
                    Stages::COMPUTE | Stages::RAY,
                    Hazards::empty(),
                );
                list.end_pass();
                (root, r.photons)
            }
            Some(_) => {
                view.photon_map = None;
                return Ok(GpuPtr::NULL);
            }
            None => {
                view.photon_map = None;
                if grid == GpuPtr::NULL || !scene.first_photons(pass.frame) {
                    // No photons of this frame run in the view.
                    return Ok(grid);
                }
                (grid, caustics.photons())
            }
        };
        let photon_root = PathRoot {
            source: PATH_SOURCE_PHOTON,
            mode: 0,
            local: GpuPtr::NULL,
            first_lights: GpuPtr::NULL,
            light_flags: 0,
            cache_flags: 0,
            roulette_depth: REFERENCE_ROULETTE_DEPTH,
            bounces: photon_bounces(pass.scene_features),
            dof_background: StorageImageIndex::NONE,
            dielectric_flags: path.dielectric_flags
                & (DIELECTRIC_DISPERSION | DIELECTRIC_REFERENCE),
            pixel_fraction: 1.0,
            caustics: root,
            ..*path
        };
        list.begin_pass("caustic photons", false);
        let slots = photons.min(PHOTON_SLOTS);
        let launch = set.member(0).get().expect("the set's pipeline is ready");
        let parts = photon_parts(set);
        let memory = (view.launched).photons(&view.device, words, slots, parts)?;
        let (pipeline, groups) = launch.hit_pipeline();
        let table = hits.table(list, pipeline, groups)?;
        if lighting.reference.is_some() {
            launch.record(list, &table, &photon_root, memory, photons);
        } else {
            // Slots for fewer paths than asked for would not fit the extents the GPU chose.
            assert_eq!(memory.slots(), slots);
            let listed = ListedLaunches {
                header: memory.header(),
                slots,
                extents: caustics.launches(),
                launches: photons.div_ceil(PHOTON_SLOTS),
            };
            launch.record_indirect(list, &table, &photon_root, &listed);
        }
        view.launched_ran.held.push(Arc::clone(set));
        if lighting.stage_passes {
            list.end_pass();
            list.begin_pass("caustic resolve", false);
        }

        if lighting.reference.is_none() {
            list.barrier(
                Stages::COMPUTE | Stages::RAY,
                Stages::COMPUTE,
                Hazards::empty(),
            );
            caustics.record_resolve(list, slot);
        }
        list.barrier(
            Stages::COMPUTE | Stages::RAY,
            Stages::COMPUTE | Stages::RAY,
            Hazards::empty(),
        );
        list.end_pass();
        Ok(root)
    }

    /// Records the tiles of `pass` that hold layers and the layer guides over them, before any
    /// path of the frame reads them.
    fn record_layers(
        &self,
        list: &mut CommandList<'_>,
        view: &mut LightingView,
        pass: &ViewPass,
        lighting: &ViewLighting,
        path: &PathRoot,
    ) -> Result<(), Error> {
        // The layer guides run none of the view's sparse paths.
        let path = &PathRoot {
            cache_flags: path.cache_flags & !CACHE_SPARSE,
            ..*path
        };
        let masked = self.masked_frame(pass, lighting);
        let may = masked.may;
        let asks = scene_may(pass.scene_features) | root_may(path);
        assert!(
            asks & !may == 0,
            "the layer guides' root asks for {asks:#x}, beyond the {may:#x} their pipeline holds"
        );
        let set = masked.take(Masked::LayerGuides)?;
        let guides = set.get(Masked::LayerGuides).expect("taken above");
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        let tile_flags = if lighting.camera_medium.is_some() || lighting.reference.is_some() {
            LAYER_TILES_EVERYWHERE
        } else {
            0
        };
        let tiles_root = view.layer_tile_roots.write(
            slot,
            LayerTilesRoot {
                gbuffer: pass.gbuffer,
                layers: path.layers,
                flags: tile_flags,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let args = path
            .layers
            .cast::<u8>()
            .offset(LayerMemory::new(view.extent).args);
        list.begin_pass("layer guides", false);
        list.barrier(
            Stages::COMPUTE | Stages::RAY,
            Stages::TRANSFER,
            Hazards::empty(),
        );
        list.copy(args, self.support.zero.gpu().cast(), 4);
        list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
        let [tx, ty] = view.extent.map(|e| e.div_ceil(LAYER_TILE));
        let [gx, gy, _] = self.support.layer_tiles.workgroup();
        list.dispatch(
            &self.support.layer_tiles,
            tiles_root,
            [tx.div_ceil(gx), ty.div_ceil(gy), 1],
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&self.support.layer_args, tiles_root, [1, 1, 1]);
        list.barrier(
            Stages::COMPUTE,
            Stages::COMPUTE | Stages::RAY,
            Hazards::DRAW_ARGUMENTS,
        );
        list.dispatch_indirect_inline(guides, path, args.offset(4).cast());
        list.barrier(
            Stages::COMPUTE,
            Stages::COMPUTE | Stages::RAY,
            Hazards::empty(),
        );
        list.end_pass();
        Ok(())
    }

    /// Records the guide resolve of `pass` into `view`'s guide targets after the view's
    /// raster half, and after [`Self::record_paths`] where that runs in the frame, whose
    /// layer guides it reads. It writes every pixel of the view's
    /// [`LightingView::depth_of_field_guide`] where it holds one. Under a
    /// [`LightingDebugView::Guide`] view it also overwrites the radiance, so it must then be
    /// ordered after [`Self::record_paths`]. Orders nothing after it. Waits for the guide
    /// resolve's pipeline where no view asked for it ahead ([`Self::prepare_paths`]); an error
    /// where it failed to compile.
    pub fn record_guides(
        &self,
        list: &mut CommandList<'_>,
        view: &mut LightingView,
        pass: &ViewPass,
        lighting: &ViewLighting,
    ) -> Result<(), Error> {
        let _zone = orr_gpu::zone!("record guides");
        let masked = self.masked_frame(pass, lighting);
        let set = masked.take(Masked::Guides)?;
        let guides = set.get(Masked::Guides).expect("taken above");
        let debug = match lighting.debug_view {
            LightingDebugView::Guide(GuideKind::DiffuseAlbedo) => 1,
            LightingDebugView::Guide(GuideKind::SpecularAlbedo) => 2,
            LightingDebugView::Guide(GuideKind::Normal) => 3,
            LightingDebugView::Guide(GuideKind::Roughness) => 4,
            LightingDebugView::Guide(GuideKind::SpecularMotion) => 5,
            _ => 0,
        };
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        let dof_guide = view.depth_of_field_guide_storage();
        let glow = pass.glow.unwrap_or(GlowRange {
            albedo: 0.0,
            divisor: 1.0,
            radiance: 0.0,
        });
        let storage =
            |t: &Option<ArenaTexture>| t.as_ref().map_or(StorageImageIndex::NONE, |t| t.storage(0));
        let root = view.guide_roots.write(
            slot,
            GuideRoot {
                scene: pass.scene,
                view: pass.view,
                gbuffer: pass.gbuffer,
                layers: view.layer_guides(pass.frame),
                radiance: view.targets.radiance.storage(0),
                diffuse_albedo: view.targets.diffuse_albedo.storage(0),
                specular_albedo: view.targets.specular_albedo.storage(0),
                normal_roughness: view.targets.normal_roughness.storage(0),
                specular_motion: view.targets.specular_motion.storage(0),
                depth: view.targets.depth.storage(0),
                motion: view.targets.motion.storage(0),
                dof_guide: dof_guide.unwrap_or(StorageImageIndex::NONE),
                roughness: storage(&view.targets.roughness),
                specular_hit_distance: storage(&view.targets.specular_hit_distance),
                medium_guide: view
                    .targets
                    .medium_guide
                    .as_ref()
                    .filter(|_| view.media.applied(pass.frame))
                    .map_or(TextureIndex::NONE, ArenaTexture::sampled),
                motion_roughness: lighting.guides.specular_motion_roughness,
                debug,
                dielectric_depth: dielectric_depth(lighting),
                glow_albedo: glow.albedo,
                glow_divisor: glow.divisor,
                glow_radiance: glow.radiance,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let [w, h] = view.extent;
        let [gx, gy, _] = guides.workgroup();
        list.begin_pass("guide resolve", false);
        list.dispatch(guides, root, [w.div_ceil(gx), h.div_ceil(gy), 1]);
        list.end_pass();
        Ok(())
    }

    /// Resolves `view`'s front layer into [`LightingView::overlay_depth`],
    /// [`LightingView::overlay_motion`] and [`LightingView::overlay_weight`]. `overlay` is the
    /// frame's premultiplied overlay, where it drew one. The caller orders it after the frame's
    /// view dispatch and transparency hook, whose fragments enter the layer through
    /// `particle_front`, while the overlay still holds its contents. Pixels that such fragments mostly
    /// cover lose their turn in `turning`, the view's [`GBufferGpu::turning`] or null. Records nothing without
    /// [`ViewPass::overlay_front`]. Orders nothing after it.
    pub fn record_overlay_front(
        &self,
        list: &mut CommandList<'_>,
        view: &mut LightingView,
        overlay: Option<TextureIndex>,
        turning: GpuPtr<u32>,
    ) {
        let extent = view.extent;
        if let Some(front) = &mut view.overlay_front {
            front.dispatch(
                list,
                &self.support.overlay_resolve,
                "overlay front",
                extent,
                overlay.unwrap_or(TextureIndex::NONE),
                turning,
            );
        }
    }

    /// Adds the frosted-glass term into `guide`, ray reconstruction's depth-of-field guide
    /// (R16F at the view's extent, `guide_luminance(after - before)`), after the guide resolve
    /// or output's depth-of-field guide pass wrote it and after [`Self::record_paths`] of
    /// `pass` with [`ViewPass::frosted_glass`]. A pixel whose dominant layer is rough
    /// transmission adds its transmission's luminance times the change that blurring the
    /// background over its rough interfaces' disc makes. The background is the radiance of the
    /// paths from the G-buffer's surfaces at those pixels, unbent by refraction, and each other
    /// pixel's own radiance. Other pixels keep what that write left. Records nothing without
    /// such a dispatch in `pass.frame`. Orders nothing after it.
    pub fn record_frosted_glass(
        &self,
        list: &mut CommandList<'_>,
        view: &mut LightingView,
        pass: &ViewPass,
        guide: StorageImageIndex,
    ) {
        let frame = pass.frame;
        if !(view.layers.as_ref()).is_some_and(|l| l.frosts && l.frame == frame) {
            return;
        }
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        let root = view.frost_roots.write(
            slot,
            FrostRoot {
                layers: view.layer_guides(pass.frame),
                guide,
                width: view.extent[0],
                height: view.extent[1],
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let [w, h] = view.extent;
        let [gx, gy, _] = self.support.frost.workgroup();
        list.begin_pass("frosted glass", false);
        list.dispatch(
            &self.support.frost,
            root,
            [w.div_ceil(gx), h.div_ceil(gy), 1],
        );
        list.end_pass();
    }
}

#[cfg(test)]
mod tests {
    use super::{pixel_divisor, pixel_shift};

    /// The multiplier of every width a view can have meets Granlund and Montgomery's condition
    /// (1994, theorem 4.2) for indices below $2^{30}$:
    /// $2^{\mathit{shift}} \le \mathit{multiplier} \cdot \mathit{width} \le
    /// 2^{\mathit{shift}} + 2^{\mathit{shift} - 30}$, with the shift 30 plus the width's bit
    /// length.
    #[test]
    fn pixel_divisors_divide_every_index_exactly() {
        for width in 1..=1 << 16 {
            let (multiplier, shift) = (pixel_divisor(width), pixel_shift(width));
            let product = u128::from(multiplier) * u128::from(width);
            assert!(
                product >= 1 << shift && product <= (1 << shift) + (1 << (shift - 30)),
                "width {width}: multiplier {multiplier}"
            );
        }
    }
}
