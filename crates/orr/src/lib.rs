//! orr: a ray-tracing-first, deferred renderer built around
//! [OpenPBR Surface](https://academysoftwarefoundation.github.io/OpenPBR/) materials and the
//! [No Graphics API](https://www.sebastianaaltonen.com/blog/no-graphics-api) model.
//!
//! # Getting started
//!
//! Open a [`gpu::Device`] from a [`gpu::DeviceDesc`] and create a [`Renderer`] with
//! [`Renderer::new`]. The renderer holds global asset state and any number of scenes.
//!
//! Spawn background worker threads calling [`scene::Loading::run_worker`] on
//! [`Renderer::loading`] — pack loading, decompression, and path-tracing kernel compilation all
//! run on those workers. Assets come from `.orr` packs cooked ahead of time (`orr_cook`):
//! [`Renderer::mount`] streams a pack, and [`Renderer::model`], [`Renderer::material`] and
//! [`Renderer::texture`] look up its assets by [`pack::AssetId`]. Create scenes with
//! [`Renderer::create_scene`], per-camera history with [`Renderer::create_view_history`], and
//! window presentation through an [`output::Display`].
//!
//! # Frame order
//!
//! Each frame runs in a fixed order on one render thread:
//!
//! 1. [`Renderer::begin_frame`] waits until the frame [`RendererDesc::frames_in_flight`] back
//!    has completed and opens the next [`Frame`].
//! 2. Write scene and material changes through [`Frame::scene`] and [`Frame::materials`], from
//!    any threads, straight into mapped upload memory. Declare each view that will render in
//!    step 4 with [`Frame::prepare_view`] so the scene selects geometry for its render size.
//! 3. [`Frame::update_scenes`] applies every write and runs the application's scene compute.
//!    The first [`Frame::render_view`] runs it automatically if you did not call it.
//! 4. [`Frame::render_view`] (once per view) records the view's raster half, the scene's
//!    lighting pass before its first view, one path per pixel, ray reconstruction, hooks,
//!    exposure, motion blur, depth of field, glare, tonemapping, UI and compose. To shade the
//!    G-buffer with custom kernels instead, call [`Frame::raster_view`], record into
//!    [`Frame::list`], and finish with [`Frame::compose`].
//! 5. [`Frame::end`] records frame generation, submits the frame, and hands it to the
//!    display's present thread.
//!
//! There is no scheduler, render graph or per-frame extraction: each step records directly
//! into the frame's command list on the Render queue, and the output passes into
//! [`Frame::output_list`]. On a device created with [`gpu::QueueRequest::render_compute`] that
//! list runs on the Compute queue after the frame's render work, overlapping with the next
//! frame's step 3 on the Render queue. On one that also has [`gpu::Caps::occupancy_priority`] it
//! overlaps the paths of the next frame's first view too, where that view runs ray reconstruction
//! and [traces its camera rays](ViewLighting::traced_primary). A frame may list no scenes and
//! render no view;
//! [`Frame::ui_only`] then presents its UI alone, over black or over a calibration pattern
//! from [`Frame::pattern`].
//!
//! # Kernel compilation
//!
//! Path-tracing kernels compile asynchronously on the [`Renderer::loading`] worker threads,
//! which takes minutes on a cold cache. Until compilation finishes, views render black with
//! [`RenderedView::compiling`] set: frames never block and UI still draws. A
//! Vulkan driver keeps them for the program's next run; on Metal
//! [`gpu::DeviceDesc::pipeline_store`] does.
//!
//! # Modules and companion crates
//!
//! `orr` re-exports its core crates as modules so an application can depend on `orr` alone:
//!
//! - [`scene`] — scenes, packs, streaming, assets, views and their ids.
//! - [`lighting`] — path-traced light transport, OpenPBR BSDF, media and caustics.
//! - [`output`] — displays, exposure, camera effects, tonemapping, UI compose and upscaling.
//! - [`gpu`] — low-level GPU device, memory, texture heap, pipelines and ray tracing.
//! - [`pack`] — `.orr` cooked asset archive format and asset ids.
//! - [`math`] — `glam` vector/matrix/quaternion types and temporal jitter helpers.
//!
//! Companion workspace crates sit beside `orr` when needed: `orr_cook` (cooking USD, glTF,
//! MaterialX and OpenVDB into `.orr` packs), `orr_animation` (skeletal playback and IK),
//! `orr_jolt` (physics with Jolt), `orr_fmod` (sound with FMOD), `orr_atmosphere` (physical
//! planetary sky and haze), `orr_egui` and `orr_gpui` (UI overlays), and `orr_shaders` (compiling custom
//! [Slang](https://shader-slang.org/) kernels in `build.rs`). The
//! [docs site](https://orr.graphics/) lists them all.
//!
//! # Feature flags
//!
//! - `compile-kernels` *(default)* — compiles missing Slang kernels on demand via `orr_shaders`.
//! - `dlss` *(default)* — enables NVIDIA DLSS ray reconstruction and frame generation on Vulkan
//!   targets (`orr_output/dlss`).
//! - `metalfx` *(default)* — enables MetalFX ray reconstruction, upscaling and frame
//!   interpolation on Apple targets (`orr_output/metalfx`).
//! - `oidn` *(default)* — enables Open Image Denoise's ray reconstruction on Vulkan targets, for
//!   GPUs without DLSS (`orr_output/oidn`).
//! - `anr` — enables ANR's ray reconstruction, upscaling and frame generation on Vulkan targets
//!   (`orr_output/anr`). It needs ANR's SDK.
//! - `hot-reload` — watches and reloads modified Slang kernels between frames in dev builds.
//! - `dlss-debug-overlay` — loads NVIDIA NGX development DLLs to draw the DLSS overlay.
//! - `pcl-stats` — emits Windows PCL Stats markers alongside Reflex.
//! - `nsight-perf` — enables per-pass NVIDIA Nsight Perf hardware counters (Vulkan only).
//! - `tracy` — enables Tracy profiling zones across orr crates.

use std::collections::{BTreeMap, HashMap};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub use orr_gpu as gpu;
pub use orr_lighting as lighting;
pub use orr_math as math;
pub use orr_output as output;
pub use orr_pack as pack;
pub use orr_scene as scene;

use orr_gpu::{
    CommandList, Device, Format, GpuPtr, Hazards, KernelSet, OutputFormat, PipelineJobs,
    ShaderModule, Stages, StorageImageIndex, TextureDesc, TextureIndex, TextureUsage,
    TimelinePoint,
};
use orr_lighting::{
    BsdfTables, CompilingKernels, ExtraGuides, LightingDebugView, LightingKernels, LightingScratch,
    LightingStats, LightingView, MediaStats, OriginProbes, ParticleLighting, PathNeeds, PathsRan,
    SceneKernels, SceneLighting, SceneLightingSettings, ScenePass, TracedViews, ViewLighting,
    ViewPass,
};
use orr_math::{DVec3, Quat, UVec2, Vec2};
use orr_output::{
    CalibrationPattern, CapturePass, ChainImages, ComposePass, ComposeRoot, ComposeSource,
    DepthOfFieldPass, Display, DisplayFrame, DisplayRequest, DofPath, ExposurePass,
    ExposureTelemetry, GlarePass, GuideReads, HookInputsPass, HookPass, HookPoint, Hooks, Image,
    MotionBlurPass, OutputDebug, OutputKernels, OutputView, OverlayFront, Primaries,
    Reconstruction, ReconstructionBackend, ReconstructionFeature, ReconstructionInputs,
    ReconstructionMode, ReconstructionSupport, RelightPass, ResolvedDisplay, SceneCapturePass,
    Screenshot, ScreenshotRequest, TonemapImages, TonemapPass, UI_PASS, UiPass, ViewOutput,
};
use orr_pack::clip::Clip;
use orr_pack::groom::GroomSection;
use orr_pack::skeleton::SkeletonInfo;
use orr_scene::{
    ArenaReport, ArenaRequest, BlobId, BlobTarget, ClipRef, ConsumerMarker, EditDesc, EditId,
    EditRef, Focus, FocusPoint, FrameStats, FrameTime, Heard, InstancePage, Layout, Lens,
    ListenerDesc, ListenerId, LoadState, Loading, MaterialId, MaterialWriter, MeshPipelineId,
    MeshStages, ModelId, MountId, OpaqueHook, PackSource, PageId, PipelineId, ProducerId,
    Projection, RasterView, ReloadReport, RendererDesc, ResidencyClass, ResidencyStats,
    SceneCompute, SceneDesc, SceneId, SceneMemory, Scenes, SkeletonRef, Span, TextureFilter,
    TextureStreamEntry, TransparencyPass, Urgency, ViewDesc, ViewHistoryId, ViewStep,
};

mod probe;

pub use probe::PixelProbe;
use probe::{ProbeAt, record_probe, take_probe};

/// A scene, lighting or output failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// From orr_scene, which also carries orr_gpu's errors.
    #[error(transparent)]
    Scene(#[from] orr_scene::Error),
    /// From orr_lighting.
    #[error(transparent)]
    Lighting(#[from] orr_lighting::Error),
    /// From orr_output.
    #[error(transparent)]
    Output(#[from] orr_output::Error),
    /// A view's explicit render extent has another aspect ratio than its output extent, so its
    /// pixels would not be square.
    #[error("render extent {render:?} does not keep the aspect ratio of the output {output:?}")]
    RenderAspect {
        /// The render extent the view asked for.
        render: [u32; 2],
        /// The output extent its target sets.
        output: [u32; 2],
    },
    /// The path tracing kernels failed to compile. [`Frame::render_view`] and
    /// [`Renderer::wait_paths`] return this until [`Renderer::create_view_history`] starts the
    /// compile again.
    #[error(transparent)]
    PathKernels(Arc<orr_lighting::Error>),
    /// The view's target is the display, and the frame has none, or its window has no area or
    /// on Metal is covered.
    #[error("the view targets a display, and the frame has none with any area")]
    NoDisplay,
    /// A view's lens has depth of field with a sensor height, f-number or manual focus distance
    /// that isn't finite and above 0, a largest circle of confusion that isn't finite and at least
    /// 0, or a negative autofocus speed.
    #[error("depth of field can't run with {0:?}")]
    DepthOfField(Lens),
}

impl From<orr_gpu::Error> for Error {
    fn from(e: orr_gpu::Error) -> Self {
        Self::Scene(e.into())
    }
}

/// A result with orr's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// What one frame renders, and where it goes.
pub struct FrameDesc<'a> {
    /// The frame's time on the consumer's clock.
    pub time: FrameTime,
    /// Scenes updated this frame, in order. Others keep their tables and record nothing.
    pub scenes: &'a [SceneId],
    /// The window the frame presents to. [`Renderer::begin_frame`] sleeps on its low latency
    /// handle and opens its frame slot; [`Frame::end`] hands the frame to its present thread.
    /// The `frames_in_flight` it was made with ([`output::Display::new`]) must equal
    /// [`RendererDesc::frames_in_flight`].
    pub display: Option<&'a mut Display>,
}

/// A view's transparency hook: draws into the pass's overlay, lighting and fogging particles
/// with the view's [`ParticleLighting`] of the frame.
pub type TransparencyHook<'a> =
    dyn FnMut(&mut TransparencyPass<'_, '_>, GpuPtr<ParticleLighting>) + 'a;

/// The consumer passes a view runs, each once per [`Frame::render_view`] that sets it.
#[derive(Default)]
pub struct ViewHooks<'a> {
    /// Into the view's visibility buffer, over what its camera rays found or in each pass of its
    /// raster: the draws of the scene's drawn producer entries ([`scene::ProducerDesc::drawn`]),
    /// through the consumer's task and mesh pipelines. It runs once, or twice in a frame that culls
    /// against the previous frame's depth, and also while the path tracing kernels compile. The
    /// accumulation reference's own camera rays see the entries' clusters in place of the draws.
    pub opaque: Option<&'a mut OpaqueHook<'a>>,
    /// Into the view's transparency overlay after its opaque and dielectric lighting and
    /// media apply, at the render extent, with the view's [`ParticleLighting`] for this
    /// frame, which [`lighting::ParticleDraw`] and a hook's own `particle_shade` light and fog
    /// particles with; the overlay is composited over the radiance before
    /// [`Self::scene_referred`].
    /// Particle producer entries are drawn here or not at all for primary visibility. While it
    /// is set the light pass of the view's froxels runs every frame, whether or not anything else
    /// reads them.
    pub transparency: Option<&'a mut TransparencyHook<'a>>,
    /// On the view's pre-exposed radiance before metering, at the output extent; compute
    /// work in [`Frame::output_list`].
    pub scene_referred: Option<&'a mut dyn FnMut(&mut HookPass<'_, '_>)>,
    /// On tonemap's display-linear image before compose; not run for [`ViewTarget::Radiance`].
    /// Compute work in [`Frame::output_list`].
    pub display_linear: Option<&'a mut dyn FnMut(&mut HookPass<'_, '_>)>,
    /// Into the display's UI layer, in [`Frame::list`]; run only for [`ViewTarget::Display`]. With
    /// [`output::Display::set_ui_per_present`] on and frame generation generating, it runs once per
    /// presented image. Each run records inside a pass named [`output::UI_PASS`], so it begins no
    /// pass of its own.
    pub ui: Option<&'a mut dyn FnMut(&mut UiPass<'_, '_>)>,
}

/// Writes one scene's changes: everything [`scene::SceneWriter`] writes, which it derefs to,
/// and what reaches the scene's lighting. Send.
pub struct SceneWriter<'f> {
    writer: orr_scene::SceneWriter<'f>,
    lighting: &'f SceneLighting,
}

impl<'f> Deref for SceneWriter<'f> {
    type Target = orr_scene::SceneWriter<'f>;

    fn deref(&self) -> &Self::Target {
        &self.writer
    }
}

impl DerefMut for SceneWriter<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.writer
    }
}

impl SceneWriter<'_> {
    /// The world changed at once, as in a time skip: the scene's next lighting pass clears its
    /// world cache and light feedback, and every view of the scene renders as a camera cut the
    /// next time [`Frame::render_view`] renders it, this frame or later. A view
    /// [`Frame::raster_view`] renders sets its own [`ViewDesc::camera_cut`]. A camera that
    /// moves: [`LitView::camera_cut`]; the world that changes: this on the scene; either cuts the
    /// view.
    pub fn reset_lighting_history(&self) {
        self.lighting.reset_history();
    }
}

/// One camera that [`Frame::render_view`] renders this frame.
#[derive(Clone, Copy)]
pub struct LitView<'a> {
    /// Must be listed in the frame.
    pub scene: SceneId,
    /// The persistent camera this render continues, from [`Renderer::create_view_history`].
    pub history: ViewHistoryId,
    /// World position.
    pub position: DVec3,
    /// World from view.
    pub rotation: Quat,
    /// What the image shows around where the camera looks: a field of view, or for a headset's eye
    /// each of its edges.
    pub projection: Projection,
    /// The camera's lens.
    pub lens: Lens,
    /// A camera cut: the previous camera is taken to be this one; motion blur shows nothing, frame
    /// generation, ray reconstruction and lighting drop their history, and exposure and white
    /// balance start over: the frame is lit as [`output::Exposure::start`] gives and shown at the
    /// exposure and white point it meters. Under auto exposure ray reconstruction drops its history
    /// again on the first frame lit with what the cut's frame metered. On this view as on any, it also
    /// does wherever the pre-exposure steps later
    /// ([`OutputView::pre_exposure_steps`](output::OutputView::pre_exposure_steps)), and as soon as a
    /// frame has completed in which much of the light shown came or went at once. Under manual
    /// exposure the view starts at its exposure. A view's first render, its first on another scene and its
    /// first after [`SceneWriter::reset_lighting_history`] are cuts without it. Set it where the
    /// camera teleports or cuts to another shot: history carries over however far a camera moves
    /// without one.
    pub camera_cut: bool,
    /// Menus and loading screens: frame generation is told the frame shows no scene.
    pub not_rendering_scene: bool,
    /// A capture of this render, read back through [`Renderer::screenshots`], which holds its
    /// memory until then: set it only on the renders to capture. A display capture needs an
    /// image, so a [`ViewTarget::Radiance`] view takes none, and it holds the UI only on
    /// [`ViewTarget::Display`]. While the path tracing kernels compile it captures black.
    pub screenshot: Option<ScreenshotRequest>,
    /// How the view filters material textures.
    pub texture_filter: TextureFilter,
    /// Where the image goes.
    pub target: ViewTarget<'a>,
}

/// Where a [`LitView`]'s image goes, which sets its output extent.
#[derive(Clone, Copy)]
pub enum ViewTarget<'a> {
    /// The frame's display, at its window's extent. [`Frame::render_view`] returns
    /// [`Error::NoDisplay`] without a display or while its window has no area.
    Display,
    /// A texture with storage usage (RGBA8 or RGBA16F), overwritten SDR-encoded with paper
    /// white at 250 nits.
    Texture(&'a orr_gpu::Texture),
    /// No image: the view stops after exposure and depth of field, with
    /// [`RenderedView::radiance`] at `extent`.
    Radiance {
        /// The output extent.
        extent: [u32; 2],
    },
}

/// What a view's [`Frame::render_view`] wrote. [`Self::radiance`] and [`Self::linear`] stay
/// valid until the frame's GPU work completes; of [`Self::raster`] only depth, motion and the
/// HZB do (see [`RasterView`]). [`Self::linear`] and the view's target are written on
/// [`Frame::output_list`]: passes that read them this frame record there.
#[derive(Clone)]
pub struct RenderedView {
    /// The path tracing kernels are still compiling: the view rendered its raster half, and
    /// [`Self::radiance`], [`Self::linear`] and its target hold black.
    pub compiling: bool,
    /// The view's paths ran pipelines that hold no more than its scene and settings ask for,
    /// which is everything without [`ViewLighting::specialize`]; false while pipelines that
    /// hold more run them until those have compiled, and while [`Self::compiling`].
    pub exact_paths: bool,
    /// The path pipelines the view's paths ran and what it asked them to hold; `None` while
    /// [`Self::compiling`].
    pub paths: Option<PathsRan>,
    /// What the view's raster half wrote.
    pub raster: RasterView,
    /// The extent the view rendered at.
    pub render_extent: [u32; 2],
    /// What ray reconstruction ran as; `None` when it didn't run.
    pub reconstruction: Option<ReconstructionMode>,
    /// Linear Rec.2020 pre-exposed radiance at the output extent, RGBA16F or for the
    /// accumulation reference RGBA32F ([`LightingView::radiance_format`]), as ray
    /// reconstruction, or lighting without it, [`ViewHooks::scene_referred`], motion blur and
    /// depth of field left it. With a [`ViewHooks::display_linear`] hook it holds that hook's
    /// source instead: tonemap's output, in [`Self::linear_primaries`].
    pub radiance: TextureIndex,
    /// Display-linear color in [`Self::linear_primaries`], 1.0 = paper white, at the output
    /// extent, at the format of [`Self::radiance`]; [`TextureIndex::NONE`] for
    /// [`ViewTarget::Radiance`].
    pub linear: TextureIndex,
    /// The primaries of [`Self::linear`]: the display's
    /// ([`output::ResolvedDisplay::primaries`]) for [`ViewTarget::Display`], Rec.709 for other
    /// targets, which tonemap for SDR.
    pub linear_primaries: Primaries,
}

/// The renderer: scenes, their lighting, their views' histories and the frame.
pub struct Renderer {
    scenes: Scenes,
    lighting: Lighting,
    output: Output,
}

/// What a frame has recorded, which it takes back where it is not submitted.
#[derive(Default)]
struct Recorded {
    /// Scenes whose lighting pass it recorded.
    lit: Vec<SceneId>,
    /// The views it rendered, as it found them.
    views: Vec<ViewBefore>,
    /// Heap slots of texture targets' storage views, freed once the frame completes.
    slots: Vec<u32>,
}

/// A view as a frame that renders it finds it.
struct ViewBefore {
    history: ViewHistoryId,
    samples: u32,
    /// [`ViewState::scene_resets`], or `None` where the render is a camera cut: one that is never
    /// submitted is still to come.
    scene_resets: Option<(SceneId, u64)>,
}

/// How long the path kernels may wait for a thread before a warning says so.
const UNSTARTED_PATHS_WARNING: Duration = Duration::from_secs(10);

/// Where the path tracing kernels stand.
enum Paths {
    /// No view history has asked for them.
    NotStarted,
    Compiling {
        jobs: CompilingKernels,
        since: Instant,
        warned: bool,
    },
    Ready(Box<LightingKernels>),
    Failed(Arc<orr_lighting::Error>),
}

impl Paths {
    /// Takes the kernels when their last job has finished, and warns once when nothing runs the
    /// jobs.
    fn poll(&mut self) {
        let Self::Compiling {
            jobs,
            since,
            warned,
        } = self
        else {
            return;
        };
        if jobs.outstanding() > 0 {
            if !*warned && !jobs.started() && since.elapsed() > UNSTARTED_PATHS_WARNING {
                log::warn!(
                    "no thread has started the path tracing kernels' compile jobs, so views stay \
                     black: lend threads to Renderer::loading() with run_worker or run_one, or \
                     call Renderer::wait_paths"
                );
                *warned = true;
            }
            return;
        }
        *self = match jobs.finish() {
            Ok(kernels) => {
                log::info!(
                    "path tracing kernels ready after {:.1} s",
                    since.elapsed().as_secs_f64()
                );
                Self::Ready(Box::new(kernels))
            }
            Err(e) => {
                log::error!("{e}");
                Self::Failed(Arc::new(e))
            }
        };
    }
}

/// orr_lighting's kernels and tables, and each scene's lighting state.
struct Lighting {
    kernels: &'static KernelSet,
    try_cached_paths: bool,
    /// Started by the first view history.
    paths: Paths,
    /// [`Renderer::wait_paths`] was called: a view waits for the path pipelines its scene asks
    /// for instead of rendering without them.
    waits: bool,
    /// What the application's content may hold over the session ([`Renderer::set_content`]).
    content: Option<orr_scene::SceneFeatures>,
    /// The features a scene held beyond `content` when that was last reported.
    undeclared: u64,
    /// When the kernels started, until a view first renders lit.
    started: Option<Instant>,
    scene_kernels: Arc<SceneKernels>,
    scenes: HashMap<SceneId, SceneLighting>,
    tables: BsdfTables,
    /// What the lighting of every view takes in turn.
    scratch: LightingScratch,
}

impl Lighting {
    /// Starts the lighting kernels unless they are ready or compiling: without compiling
    /// when all of them are cached and `try_cached_paths` allows looking, else as jobs on
    /// `loading`, which report any failure. The path pipelines themselves start as jobs when a
    /// view first asks for them.
    fn start_paths(&mut self, gpu: &Device, loading: &Arc<Loading>) {
        if matches!(self.paths, Paths::Ready(_) | Paths::Compiling { .. }) {
            return;
        }
        self.started = Some(Instant::now());
        if self.try_cached_paths {
            let cached = gpu.cached_pipelines_only();
            if let Ok(kernels) = LightingKernels::new(&cached, self.kernels, &self.tables) {
                kernels.attach(gpu, loading);
                self.paths = Paths::Ready(Box::new(kernels));
                return;
            }
        }
        log::info!(
            "compiling the path tracing kernels on loading jobs; views render black until they \
             finish, which on a first run takes minutes"
        );
        self.paths = Paths::Compiling {
            jobs: LightingKernels::spawn(gpu, self.kernels, &self.tables, loading),
            since: Instant::now(),
            warned: false,
        };
    }
}

/// One view history's lighting and output state.
struct ViewState {
    lighting: Option<LightingView>,
    output: OutputView,
    /// Compose roots per frame in flight.
    compose: Vec<ComposeRoot>,
    /// Renders of the view so far: the sample index of its next paths.
    samples: u32,
    /// The scene of the view's last lit render and that scene's lighting resets then.
    scene_resets: Option<(SceneId, u64)>,
    reconstruction: Option<ViewReconstruction>,
    /// The lighting side of the view's pixel probes, and what each probe's render was.
    origin_probes: OriginProbes,
    /// The view's traced-scene debug pass, while its lighting asks for one.
    traced: TracedViews,
    probes: Vec<ProbeAt>,
}

/// A view's ray reconstruction feature and what it was made for.
struct ViewReconstruction {
    feature: Box<dyn ReconstructionFeature>,
    request: Reconstruction,
    /// Its next render starts its history over, as its first does.
    fresh: bool,
}

/// The texture level-of-detail bias of an accumulation reference: its camera-seen hits read textures
/// at their finest. The reference's frames already average each pixel, so any filter of a hit's own
/// stays in the average, where it blurs the edges of a texture's texels.
const REFERENCE_MIP_BIAS: f32 = -16.0;

/// The texture level-of-detail bias of real time without an upscaler, whose jittered renders are
/// averaged: hits the camera sees filter textures over a quarter of a pixel. Half a pixel, as an
/// upscaler asks for, softens the average, and a finer footprint adds noise for little sharpness.
const AVERAGED_MIP_BIAS: f32 = -2.0;

impl ViewState {
    /// Whether a lit render at `scene_resets` is a cut: the view's first, whatever raster-only
    /// frames came before it while the path kernels compiled, its first on another scene, or one
    /// after a lighting reset.
    fn lit_anew(&self, scene_resets: (SceneId, u64)) -> bool {
        self.scene_resets != Some(scene_resets)
    }

    /// Takes back the render of `frame`, which found the view as `before` and failed or was never
    /// submitted.
    /// What the next one accumulates starts over, at the exposure the view had.
    fn lost(&mut self, frame: u64, before: &ViewBefore) {
        self.samples = before.samples;
        self.scene_resets = before.scene_resets;
        if let Some(lighting) = &mut self.lighting {
            lighting.lost(frame);
        }
        if let Some(r) = &mut self.reconstruction {
            r.fresh = true;
        }
        self.output.lost(frame);
        self.origin_probes.lost(frame);
        self.probes.retain(|p| p.frame != frame);
    }

    /// The description of the view's next raster half at these extents under `lighting`.
    /// Without an upscaler, its samples jitter over each pixel by its seed, unless its camera
    /// rays draw their own point of the pixel; a reference takes [`REFERENCE_MIP_BIAS`] and real
    /// time [`AVERAGED_MIP_BIAS`].
    fn raster_desc(
        &self,
        view: &LitView<'_>,
        extent: [u32; 2],
        render: [u32; 2],
        lighting: &ViewLighting,
    ) -> ViewDesc {
        let seed = lighting.seed;
        let (jitter, mip_bias) = self.reconstruction.as_ref().map_or_else(
            || {
                let jitter = if lighting.traces_lens() {
                    [0.0; 2]
                } else {
                    orr_math::jitter::pixel_jitter(seed, self.samples)
                };
                let bias = if lighting.reference.is_some() {
                    REFERENCE_MIP_BIAS
                } else if matches!(lighting.debug_view, LightingDebugView::Guide(_)) {
                    // One frame of what an upscaler reads, at its footprint on the output.
                    orr_math::jitter::mip_bias(render, extent)
                } else {
                    AVERAGED_MIP_BIAS
                };
                (jitter, bias)
            },
            |r| {
                (
                    r.feature.jitter(u64::from(self.samples)),
                    r.feature.mip_bias(),
                )
            },
        );
        ViewDesc {
            scene: view.scene,
            history: view.history,
            position: view.position,
            rotation: view.rotation,
            projection: view.projection,
            lens: view.lens,
            render_extent: UVec2::from(render),
            output_extent: UVec2::from(extent),
            jitter: Vec2::from(jitter),
            camera_cut: view.camera_cut,
            mip_bias,
            texture_filter: view.texture_filter,
            sample_index: self.samples,
            seed,
        }
    }

    /// Makes the view's feature match `request` at the output extent `output`, with no feature
    /// without `backend` or for [`Reconstruction::Off`].
    fn sync_reconstruction(
        &mut self,
        backend: Option<&dyn ReconstructionBackend>,
        output: [u32; 2],
        request: Reconstruction,
    ) -> Result<()> {
        let current = self
            .reconstruction
            .as_ref()
            .is_some_and(|r| r.request == request && r.feature.output_size() == output);
        if current && backend.is_some() {
            return Ok(());
        }
        self.reconstruction = None;
        let Some(backend) = backend else {
            return Ok(());
        };
        let feature = match request {
            Reconstruction::Off => return Ok(()),
            Reconstruction::Dlaa => backend.dlaa(output),
            Reconstruction::Upscale(quality) => backend.feature(output, quality),
            Reconstruction::RenderExtent(render) => {
                let wide = u64::from(render[0]) * u64::from(output[1]);
                let tall = u64::from(render[1]) * u64::from(output[0]);
                // One render pixel of rounding on either axis.
                if wide.abs_diff(tall) > u64::from(output[0].max(output[1])) {
                    return Err(Error::RenderAspect { render, output });
                }
                backend.feature_at(render, output)
            }
        };
        self.reconstruction = Some(ViewReconstruction {
            feature: feature?,
            request,
            fresh: true,
        });
        Ok(())
    }
}

/// orr_output's kernels, the views' output state and the state of frames that render no
/// view.
struct Output {
    device: Device,
    frames_in_flight: u32,
    kernels: OutputKernels,
    /// Tonemap roots per frame in flight.
    roots: OutputView,
    /// Compose roots per frame in flight.
    compose: Vec<ComposeRoot>,
    /// The display-linear image [`Frame::pattern`] draws into, at the display's extent.
    linear: Option<Image>,
    /// What makes ray reconstruction features, while it offers them, and what it offers.
    reconstruction: Option<(Box<dyn ReconstructionBackend>, ReconstructionSupport)>,
    views: BTreeMap<ViewHistoryId, ViewState>,
}

fn compose_roots(gpu: &Device, frames_in_flight: u32) -> Result<Vec<ComposeRoot>> {
    Ok((0..frames_in_flight.max(1))
        .map(|_| ComposeRoot::new(gpu))
        .collect::<Result<_, _>>()?)
}

/// `image`, recreated at `extent` (with its discard recorded into `list`) when it holds
/// none or one of another extent.
fn image_at<'i>(
    image: &'i mut Option<Image>,
    gpu: &Device,
    list: &mut CommandList<'_>,
    extent: [u32; 2],
    name: &str,
) -> Result<&'i Image> {
    if image
        .as_ref()
        .is_none_or(|i| i.texture().desc().extent[..2] != extent)
    {
        let fresh = Image::new(gpu, Format::Rgba16Float, extent, name)?;
        list.discard(fresh.texture());
        *image = Some(fresh);
    }
    Ok(image.as_ref().expect("image"))
}

impl Output {
    fn new(jobs: &PipelineJobs, frames_in_flight: u32) -> Result<Self> {
        let gpu = jobs.device();
        Ok(Self {
            device: gpu.clone(),
            frames_in_flight,
            kernels: OutputKernels::new(jobs)?,
            roots: OutputView::new(gpu, frames_in_flight)?,
            compose: compose_roots(gpu, frames_in_flight)?,
            linear: None,
            reconstruction: None,
            views: BTreeMap::new(),
        })
    }

    /// The display-linear image at `extent`, recreated (with its discard recorded into
    /// `list`) when the extent changes.
    fn linear(&mut self, list: &mut CommandList<'_>, extent: [u32; 2]) -> Result<&Image> {
        image_at(
            &mut self.linear,
            &self.device,
            list,
            extent,
            "display linear",
        )
    }

    /// Records compose of the display-linear `source`, in `primaries`, into `frame`'s
    /// backbuffer.
    fn compose(
        &mut self,
        list: &mut CommandList<'_>,
        id: u64,
        frame: &mut DisplayFrame<'_>,
        source: TextureIndex,
        primaries: Primaries,
    ) {
        let target = frame.backbuffer(list);
        let n = self.compose.len() as u64;
        self.kernels.compose(
            list,
            &mut self.compose[(id % n) as usize],
            &ComposePass {
                source: ComposeSource::Linear(source, primaries),
                ui: None,
                target,
                extent: frame.extent,
                display: &frame.display,
            },
        );
    }
}

/// The arena name of a view's display-linear image.
const VIEW_LINEAR: &str = "view linear";
/// The arena name of ray reconstruction's output.
/// What the paths of a scene that holds `now` are made for: with a declared `content`, that
/// content, so the pipelines a session asks for do not change as its packs mount; and what the
/// scene holds beyond it, which is said once (`undeclared` keeps what was last said), since those
/// paths then take pipelines of their own.
fn path_features(
    content: Option<orr_scene::SceneFeatures>,
    undeclared: &mut u64,
    now: orr_scene::SceneFeatures,
) -> orr_scene::SceneFeatures {
    let Some(content) = content else {
        return now;
    };
    let beyond = now.0 & !content.0;
    if beyond & !*undeclared != 0 {
        log::warn!(
            "the scene holds features {beyond:#x} beyond the declared content {:#x}",
            content.0
        );
    }
    *undeclared = beyond;
    orr_scene::SceneFeatures(now.0 | content.0)
}

/// The ray reconstruction backend of `reconstruction`, the renderer's, that a view at output
/// `extent` under `lighting` runs: none for the reference, a debug view or an extent below what
/// the backend supports.
fn reconstruction_backend<'r>(
    reconstruction: &'r Option<(Box<dyn ReconstructionBackend>, ReconstructionSupport)>,
    lighting: &ViewLighting,
    extent: [u32; 2],
) -> Option<&'r dyn ReconstructionBackend> {
    reconstruction
        .as_ref()
        .filter(|(_, support)| {
            lighting.reference.is_none()
                && lighting.debug_view == LightingDebugView::None
                && extent[0] >= support.min_output[0]
                && extent[1] >= support.min_output[1]
        })
        .map(|(backend, _)| &**backend)
}

/// The optional guides the ray reconstruction of a view reads: none unless `reconstructed`.
fn guide_reads(
    reconstruction: &Option<(Box<dyn ReconstructionBackend>, ReconstructionSupport)>,
    reconstructed: bool,
) -> GuideReads {
    reconstruction
        .as_ref()
        .filter(|_| reconstructed)
        .map_or_default(|(backend, _)| backend.reads())
}

/// The raster half of a view under `lighting`: by its camera rays, which may run beside the frame
/// before's output passes where the view is `reconstructed`, or by a raster.
fn see_view(
    scenes: &mut orr_scene::Frame<'_>,
    desc: &ViewDesc,
    requests: &[ArenaRequest],
    opaque: Option<&mut OpaqueHook<'_>>,
    lighting: &ViewLighting,
    reconstructed: bool,
) -> Result<RasterView> {
    Ok(if lighting.traced_primary {
        // Ray reconstruction and the passes after it read nothing the view writes before its
        // guides but its radiance, an arena target.
        scenes.traced_view(desc, requests, opaque, reconstructed)?
    } else {
        scenes.raster_view_with(desc, requests, opaque)?
    })
}

const RECONSTRUCTED: &str = "reconstructed radiance";

/// An image of the view at `format` and `extent`, from `first` to the end of the frame, with
/// sampled and storage usage and `usage` besides.
fn output_image_request(
    name: &'static str,
    format: Format,
    extent: [u32; 2],
    first: ViewStep,
    usage: TextureUsage,
) -> ArenaRequest {
    ArenaRequest::texture(
        name,
        TextureDesc::d2(
            format,
            extent[0],
            extent[1],
            TextureUsage::SAMPLED | TextureUsage::STORAGE | usage,
        ),
        Span::new(first, ViewStep::After),
    )
}

/// Every kernel module compiled into orr.
fn builtin_modules() -> Vec<&'static ShaderModule> {
    orr_scene::MODULES
        .iter()
        .chain(orr_lighting::MODULES)
        .copied()
        .collect()
}

impl Renderer {
    /// Checks `desc.kernels` against orr's compiled-in kernels, queues the renderer's pipelines
    /// as jobs on [`Renderer::loading`] and uploads the BSDF tables on the calling thread, which
    /// must own the Render queue. Lend the jobs threads soon after ([`Loading::run_worker`]): a
    /// frame that needs a pipeline none has made yet makes it itself. The path tracing pipelines
    /// start with the first view history ([`Renderer::create_view_history`]).
    pub fn new(gpu: &Device, desc: RendererDesc) -> Result<Self> {
        desc.kernels
            .check(&builtin_modules())
            .map_err(orr_scene::Error::from)?;
        let tables = BsdfTables::new(gpu)?;
        let scenes = Scenes::new(gpu, &desc)?;
        let jobs = scenes.loading().pipeline_jobs(gpu, Urgency::Useful);
        Ok(Self {
            scenes,
            lighting: Lighting {
                kernels: desc.kernels,
                try_cached_paths: desc.try_cached_paths,
                paths: Paths::NotStarted,
                waits: false,
                content: None,
                undeclared: 0,
                started: None,
                scene_kernels: Arc::new(SceneKernels::new(&jobs, desc.kernels)?),
                scenes: HashMap::new(),
                tables,
                scratch: LightingScratch::new(desc.alias_view_targets),
            },
            output: Output::new(&jobs, desc.frames_in_flight)?,
        })
    }

    /// The device the renderer was made on.
    pub fn device(&self) -> &Device {
        self.scenes.device()
    }

    /// Gives lit views ray reconstruction, when `backend` offers it on the device; returns
    /// whether it does. `backend` must be on this renderer's device. Views drop their features
    /// and history, and make new features on `backend` at their next render.
    pub fn set_reconstruction(&mut self, backend: impl ReconstructionBackend + 'static) -> bool {
        for view in self.output.views.values_mut() {
            view.reconstruction = None;
        }
        let support = backend.support();
        self.output.reconstruction = support
            .available
            .then(|| (Box::new(backend) as Box<dyn ReconstructionBackend>, support));
        self.output.reconstruction.is_some()
    }

    /// What the renderer's ray reconstruction backend offers; `None` without one.
    pub fn reconstruction_support(&self) -> Option<ReconstructionSupport> {
        self.output.reconstruction.as_ref().map(|(_, s)| *s)
    }

    /// A scene's tables and the lighting state every view of the scene shares.
    pub fn create_scene(
        &mut self,
        desc: &SceneDesc,
        lighting: &SceneLightingSettings,
    ) -> Result<SceneId> {
        let kernels = &self.lighting.scene_kernels;
        let state = SceneLighting::new(self.scenes.device(), kernels, lighting)?;
        let id = self.scenes.create_scene(desc)?;
        self.scenes.set_near_range(id, lighting.near_range)?;
        self.lighting.scenes.insert(id, state);
        Ok(id)
    }

    /// Changes `scene`'s lighting settings
    /// ([`lighting::SceneLighting::set_settings`] says what each change keeps).
    pub fn set_scene_lighting(
        &mut self,
        scene: SceneId,
        settings: &SceneLightingSettings,
    ) -> Result<()> {
        let state = self
            .lighting
            .scenes
            .get_mut(&scene)
            .ok_or(orr_scene::Error::UnknownScene(scene))?;
        state.set_settings(settings)?;
        self.scenes.set_near_range(scene, settings.near_range)?;
        Ok(())
    }

    /// Destroys a scene; its memory is freed once every submitted frame has completed.
    pub fn destroy_scene(&mut self, scene: SceneId) {
        self.lighting.scenes.remove(&scene);
        self.scenes.destroy_scene(scene);
    }

    /// The scene's lighting statistics of `frame`, a frame whose work has completed
    /// ([`FrameStats::frame`] or older); `None` once they are no longer kept.
    pub fn lighting_stats(&self, scene: SceneId, frame: u64) -> Option<LightingStats> {
        self.lighting.scenes.get(&scene)?.stats(frame)
    }

    /// The view's froxel counts of `frame`, a frame whose work has completed
    /// ([`FrameStats::frame`] or older); `None` where the view's render of that frame recorded no
    /// froxels, or once they are no longer kept.
    pub fn media_stats(&self, history: ViewHistoryId, frame: u64) -> Option<MediaStats> {
        self.output
            .views
            .get(&history)?
            .lighting
            .as_ref()?
            .media_stats(frame)
    }

    /// History for one persistent camera: its previous camera, exposure slots and the
    /// lighting and output state of its renders.
    ///
    /// The first call, and the first after a failed compile, starts the lighting kernels
    /// without compiling on this thread. If those every view runs are cached
    /// ([`RendererDesc::try_cached_paths`]), they are ready when it returns. Otherwise they
    /// compile as jobs on [`Renderer::loading`], one per pipeline, which take up to a minute
    /// on a first run, holding their threads the whole time. The path pipelines are
    /// compiled for what a view's scene and settings may meet, as jobs of their own when the
    /// view first renders. Until both are ready [`Frame::render_view`] renders black.
    /// The jobs need threads: lend them with [`Loading::run_worker`] or
    /// [`Loading::run_one`], as many as the machine has to spare so that they compile in
    /// parallel while loading goes on, or block in [`Renderer::wait_paths`]. With neither, views stay
    /// black, and a warning is logged after a few seconds of frames.
    ///
    /// Dropping the renderer
    /// cancels the jobs no thread has started. A thread already compiling finishes that pipeline,
    /// which a consumer joining its workers waits for, since the driver cannot be interrupted. On
    /// Windows, a process that is ending need not join them: the system stops its threads before
    /// the driver unloads.
    pub fn create_view_history(&mut self) -> Result<ViewHistoryId> {
        let gpu = self.scenes.device().clone();
        let loading = self.scenes.loading();
        self.lighting.start_paths(&gpu, &loading);
        let fif = self.output.frames_in_flight;
        let state = ViewState {
            lighting: None,
            output: OutputView::new(&gpu, fif)?,
            compose: compose_roots(&gpu, fif)?,
            samples: 0,
            scene_resets: None,
            reconstruction: None,
            origin_probes: OriginProbes::default(),
            traced: TracedViews::default(),
            probes: Vec::new(),
        };
        let id = self.scenes.create_view_history()?;
        self.output.views.insert(id, state);
        Ok(id)
    }

    /// Whether the lighting kernels every view runs have compiled. False also before the first
    /// view history and after a failed compile. A view's own path pipelines compile when it
    /// first renders: [`Frame::view_lit`] says whether a view renders lit.
    pub fn kernels_ready(&mut self) -> bool {
        self.lighting.paths.poll();
        matches!(self.lighting.paths, Paths::Ready(_))
    }

    /// How many of the path tracing kernels' compile jobs that a view's image waits for have
    /// not finished. Compiles that only make later frames faster, of pipelines made for exactly
    /// what a view meets while ones that hold more already render it, are not counted, but
    /// after [`Self::wait_paths`], whose renders wait for those.
    pub fn paths_outstanding(&self) -> u32 {
        let exact = self.lighting.waits;
        match &self.lighting.paths {
            Paths::Compiling { jobs, .. } => jobs.outstanding() + jobs.paths_outstanding(exact),
            Paths::Ready(kernels) => kernels.outstanding(exact),
            _ => 0,
        }
    }

    /// Blocks until the path tracing kernels have compiled, running queued loading jobs on this
    /// thread so it needs no workers, and returns [`Error::PathKernels`] if they failed. For
    /// tests and headless runs; returns at once when they are ready or never started. From
    /// this call on [`Frame::render_view`] also waits for the path pipelines a view's scene and
    /// settings first ask for, where it would otherwise hold the view black while they compile,
    /// and a view's raster for the material resolve made for its scene
    /// ([`Scenes::wait_resolves`]).
    pub fn wait_paths(&mut self) -> Result<()> {
        self.lighting.waits = true;
        self.scenes.wait_resolves();
        if let Paths::Compiling { jobs, .. } = &self.lighting.paths {
            jobs.wait(&self.scenes.loading());
        }
        self.lighting.paths.poll();
        match &self.lighting.paths {
            Paths::Failed(e) => Err(Error::PathKernels(Arc::clone(e))),
            _ => Ok(()),
        }
    }

    /// History for a camera that only [`Frame::raster_view`] renders: its previous camera
    /// and exposure slots, without lighting or output state, so it compiles no path tracing
    /// pipelines. [`Frame::render_view`] refuses it.
    pub fn create_raster_view_history(&mut self) -> Result<ViewHistoryId> {
        Ok(self.scenes.create_view_history()?)
    }

    /// The transient targets of the view's last render and the memory they take
    /// ([`RendererDesc::alias_view_targets`]).
    pub fn view_arena_report(&self, history: ViewHistoryId) -> Option<ArenaReport> {
        self.scenes.view_arena_report(history)
    }

    /// Destroys a view history; a later [`Renderer::create_view_history`] may reuse its id.
    pub fn destroy_view_history(&mut self, id: ViewHistoryId) {
        self.output.views.remove(&id);
        self.scenes.destroy_view_history(id);
    }

    /// Takes the view's screenshots of frames at or before `completed`, a frame whose work
    /// has completed ([`FrameStats::frame`]), oldest first.
    pub fn screenshots(&mut self, history: ViewHistoryId, completed: u64) -> Vec<Screenshot> {
        self.output
            .views
            .get_mut(&history)
            .map_or_else(Vec::new, |v| v.output.screenshots(completed))
    }

    /// Takes the view's pixel probes ([`Frame::probe`]) of frames at or before `completed`, a
    /// frame whose work has completed ([`FrameStats::frame`]), oldest first. The names and
    /// residency states in them are what the renderer holds when they are taken.
    pub fn probes(&mut self, history: ViewHistoryId, completed: u64) -> Vec<PixelProbe> {
        let scene = self.scenes.probes(history, completed);
        let (mut lighting, done) = match self.output.views.get_mut(&history) {
            Some(state) => {
                let (done, pending): (Vec<ProbeAt>, _) = std::mem::take(&mut state.probes)
                    .into_iter()
                    .partition(|p| p.frame <= completed);
                state.probes = pending;
                (state.origin_probes.take(completed), done)
            }
            None => (Vec::new(), Vec::new()),
        };
        scene
            .into_iter()
            .map(|s| {
                let at = done.iter().find(|p| p.frame == s.frame);
                let l = lighting.iter().position(|l| l.frame == s.frame);
                PixelProbe {
                    // A view only rasterized was asked for a render pixel.
                    output_pixel: at.map_or(s.pixel, |p| p.output),
                    output_extent: at.map_or(s.view.render_extent, |p| p.output_extent),
                    reconstruction: at.and_then(|p| p.reconstruction),
                    lighting: l.map(|i| lighting.swap_remove(i)),
                    scene: s,
                }
            })
            .collect()
    }

    /// A listener for [`Frame::listen`].
    pub fn create_listener(&mut self) -> Result<ListenerId> {
        Ok(self.scenes.create_listener()?)
    }

    /// Destroys a listener; a later [`Renderer::create_listener`] may reuse its id.
    pub fn destroy_listener(&mut self, id: ListenerId) {
        self.scenes.destroy_listener(id);
    }

    /// What a listener hears, from the newest frame that had completed when the last one began;
    /// `None` before the first.
    pub fn heard(&self, id: ListenerId) -> Option<Heard<'_>> {
        self.scenes.heard(id)
    }

    /// As [`Self::heard`], from the last frame, which this waits for. That takes most of a frame, so
    /// it is for films, whose sounds start with the picture however long it renders.
    pub fn wait_heard(&mut self, id: ListenerId) -> Result<Option<Heard<'_>>> {
        Ok(self.scenes.wait_heard(id)?)
    }

    /// The loading side's job queue, for the threads the consumer lends to it.
    pub fn loading(&self) -> Arc<Loading> {
        self.scenes.loading()
    }

    /// Makes an application's own pipelines on the threads lent to [`Self::loading`], beside the
    /// renderer's.
    pub fn pipeline_jobs(&self) -> PipelineJobs {
        self.loading().pipeline_jobs(self.device(), Urgency::Useful)
    }

    /// Mounts a pack; returns at once and loads on the loading side.
    pub fn mount(&mut self, source: PackSource) -> MountId {
        self.scenes.mount(source)
    }

    /// The progress of mount `m` ([`scene::Scenes::mount_state`]).
    pub fn mount_state(&self, m: MountId) -> LoadState {
        self.scenes.mount_state(m)
    }

    /// Unmounts a pack; its memory is freed once every submitted frame has completed.
    pub fn unmount(&mut self, m: MountId) {
        self.scenes.unmount(m);
    }

    /// The model `id` of mount `m`.
    pub fn model(&self, m: MountId, id: orr_pack::AssetId) -> Result<ModelId> {
        Ok(self.scenes.model(m, id)?)
    }

    /// The transforms in a pose block of `model`: its mesh's parts
    /// ([`orr_scene::Scenes::pose_block`]).
    pub fn pose_block(&self, model: ModelId) -> Result<u32> {
        Ok(self.scenes.pose_block(model)?)
    }

    /// The sections of `model`'s groom, each of which a copy of its own draws
    /// ([`orr_scene::Scenes::groom_sections`]).
    pub fn groom_sections(&self, model: ModelId) -> Result<&[GroomSection]> {
        Ok(self.scenes.groom_sections(model)?)
    }

    /// The skeleton `model` was cooked with, of the mount that holds the model; none for a model
    /// that nothing poses.
    pub fn model_skeleton(&self, model: ModelId) -> Result<Option<orr_pack::AssetId>> {
        Ok(self.scenes.model_skeleton(model)?)
    }

    /// The skeleton `id` of mount `m`, for pose kernels that fill skinned palettes.
    pub fn skeleton(&self, m: MountId, id: orr_pack::AssetId) -> Result<SkeletonRef> {
        Ok(self.scenes.skeleton(m, id)?)
    }

    /// The joints of skeleton `id` of mount `m`, for code that poses it on the CPU.
    pub fn skeleton_info(&self, m: MountId, id: orr_pack::AssetId) -> Result<Arc<SkeletonInfo>> {
        Ok(self.scenes.skeleton_info(m, id)?)
    }

    /// The clip `id` of mount `m`, for pose kernels that sample it.
    pub fn clip(&self, m: MountId, id: orr_pack::AssetId) -> Result<ClipRef> {
        Ok(self.scenes.clip(m, id)?)
    }

    /// Decodes the clip `id` of mount `m`, for code that samples it on the CPU
    /// ([`scene::Scenes::decode_clip`]).
    pub fn decode_clip(&self, m: MountId, id: orr_pack::AssetId) -> Result<Clip> {
        Ok(self.scenes.decode_clip(m, id)?)
    }

    /// The instance page `id` of mount `m`.
    pub fn instance_page(&self, m: MountId, id: orr_pack::AssetId) -> Result<PageId> {
        Ok(self.scenes.instance_page(m, id)?)
    }

    /// Instance page `id` while its mount holds it, with null records until they are resident.
    pub fn page(&self, id: PageId) -> Option<&InstancePage> {
        self.scenes.page(id)
    }

    /// The entry of `scene`'s producer table that producer `id` holds while it is set, as
    /// [`scene::SceneWriter::producer_entry`] gives it.
    pub fn producer_entry(&self, scene: SceneId, id: ProducerId) -> Result<Option<u32>> {
        Ok(self.scenes.producer_entry(scene, id)?)
    }

    /// Wants the records of instance page `id` resident from the next frame on. Requests last
    /// one frame.
    pub fn prefetch_page(&mut self, id: PageId, cell_distance: u32) {
        self.scenes.prefetch_page(id, cell_distance);
    }

    /// Wants the instance pages meeting the sphere, and the streamed units of the models they
    /// place, resident from the next frame on. Requests last one frame.
    pub fn prefetch_region(&mut self, center: DVec3, radius: f32) {
        self.scenes.prefetch_region(center, radius);
    }

    /// Starts an edit of a mesh: a new model whose touched pages kernels write at the scene
    /// compute point. Poll [`Renderer::edit_state`].
    pub fn create_edit(&mut self, desc: &EditDesc<'_>) -> Result<EditId> {
        Ok(self.scenes.create_edit(desc)?)
    }

    /// The progress of an edit ([`scene::Scenes::edit_state`]).
    pub fn edit_state(&self, id: EditId) -> LoadState {
        self.scenes.edit_state(id)
    }

    /// What kernels and instances need of a ready edit.
    pub fn edit(&self, id: EditId) -> Result<EditRef> {
        Ok(self.scenes.edit(id)?)
    }

    /// Ends an edit once every frame so far has completed; remove its copies first.
    pub fn destroy_edit(&mut self, id: EditId) {
        self.scenes.destroy_edit(id);
    }

    /// The cooked texture `id` of mount `m`, for consumer data that samples it
    /// ([`scene::Scenes::texture`] says how to read a streamed one).
    pub fn texture(&self, m: MountId, id: orr_pack::AssetId) -> Result<TextureIndex> {
        Ok(self.scenes.texture(m, id)?)
    }

    /// The primaries the cooked texture `id` holds its colors in, `None` for a neural set's
    /// latents ([`scene::Scenes::texture_primaries`]).
    pub fn texture_primaries(
        &self,
        m: MountId,
        id: orr_pack::AssetId,
    ) -> Result<Option<Primaries>> {
        Ok(self.scenes.texture_primaries(m, id)?)
    }

    /// A dome of the cooked environment map `id` of mount `m` ([`scene::Scenes::dome`]).
    pub fn dome(&self, m: MountId, id: orr_pack::AssetId) -> Result<scene::Dome> {
        Ok(self.scenes.dome(m, id)?)
    }

    /// The cooked material `id` of mount `m`, for consumer data and [`MaterialWriter`] edits.
    pub fn material(&self, m: MountId, id: orr_pack::AssetId) -> Result<MaterialId> {
        Ok(self.scenes.material(m, id)?)
    }

    /// Layout `id` of ready mount `m`, resolved: its pages in `m`, its posed models, decal
    /// materials and environment textures in `m` and then in the other ready mounts.
    pub fn layout(&self, m: MountId, id: orr_pack::AssetId) -> Result<Layout> {
        Ok(self.scenes.layout(m, id)?)
    }

    /// Wants every streamed unit of `model` resident from the next frame on, `cell_distance`
    /// world cells from the focus. Requests last one frame: call it every frame while the
    /// model should load or stay.
    pub fn prefetch(&mut self, model: ModelId, cell_distance: u32) {
        self.scenes.prefetch(model, cell_distance);
    }

    /// Gives every copy of `model` up to 3 farther models, each with the distance from the
    /// focus in m at which copies switch to it, ascending; empty: the model at every
    /// distance. A copy that changes step cross-fades between the two over a few frames.
    pub fn set_chain(&mut self, model: ModelId, chain: &[(ModelId, f32)]) -> Result<()> {
        Ok(self.scenes.set_chain(model, chain)?)
    }

    /// Gives every copy of `model` up to 3 farther models, each taken where its cooked error
    /// projects within `switch`'s pixel budgets, without a fade: a foliage model's cards model
    /// and proxy ([`orr_scene::Scenes::set_pixel_chain`]).
    pub fn set_pixel_chain(
        &mut self,
        model: ModelId,
        steps: &[ModelId],
        switch: orr_scene::PixelSwitch,
    ) -> Result<()> {
        Ok(self.scenes.set_pixel_chain(model, steps, switch)?)
    }

    /// Says what the application's content may hold over the session, beyond what its scenes
    /// hold now: the path pipelines are made for it, so one set serves from the first frame and
    /// none compiles as packs mount. A scene that comes to hold more takes pipelines made for
    /// that, as every scene does without a declaration. `None` takes it back.
    pub fn set_content(&mut self, features: Option<orr_scene::SceneFeatures>) {
        self.lighting.content = features;
        self.lighting.undeclared = 0;
    }

    /// Gives rays another step of `model`'s chain than its copies draw: `traced[k]` is the step
    /// rays trace of a copy that draws step `k`, 0 the model itself. A view that traces its camera
    /// rays shows the step they trace. [`Self::set_chain`] sets every step back to tracing as
    /// drawn.
    pub fn set_chain_traced(&mut self, model: ModelId, traced: &[u8]) -> Result<()> {
        Ok(self.scenes.set_chain_traced(model, traced)?)
    }

    /// Wants every tile of mips `finest..` of the cooked texture `texture` of mount `m`
    /// resident from the next frame on. Requests last one frame.
    pub fn prefetch_texture(&mut self, m: MountId, texture: TextureIndex, finest: u32) {
        self.scenes.prefetch_texture(m, texture, finest);
    }

    /// The stream table for kernels that sample looked-up textures through
    /// `texture_footprint`.
    pub fn texture_streams(&self) -> GpuPtr<TextureStreamEntry> {
        self.scenes.texture_streams()
    }

    /// Streams blob `blob` of asset `id` of mount `m` into consumer memory under the user
    /// blob budget; poll [`Renderer::blob_state`].
    pub fn request_blob(
        &mut self,
        m: MountId,
        id: orr_pack::AssetId,
        blob: u32,
        target: BlobTarget,
    ) -> Result<BlobId> {
        Ok(self.scenes.request_blob(m, id, blob, target)?)
    }

    /// The progress of a requested blob ([`scene::Scenes::blob_state`]).
    pub fn blob_state(&self, id: BlobId) -> LoadState {
        self.scenes.blob_state(id)
    }

    /// Returns a requested blob's bytes to the user blob budget.
    pub fn release_blob(&mut self, id: BlobId) {
        self.scenes.release_blob(id);
    }

    /// Residency figures of the latest frame's step 1.
    pub fn residency(&self) -> &ResidencyStats {
        self.scenes.residency()
    }

    /// Lowers the budget of `class`'s streamed units to `bytes`, at most what it is: the
    /// next frame evicts down to it.
    pub fn lower_budget(&mut self, class: ResidencyClass, bytes: u64) {
        self.scenes.lower_budget(class, bytes);
    }

    /// What the streamed pools, the CLAS pool, the frames' upload windows and the scenes' tables
    /// hold, gathered on demand.
    pub fn scene_memory(&self) -> SceneMemory {
        self.scenes.memory()
    }

    /// The kernels it was made with ([`RendererDesc::kernels`]).
    pub fn kernels(&self) -> &'static KernelSet {
        self.lighting.kernels
    }

    /// A compute pipeline of `module`'s `entry`. A job on [`Renderer::loading`] makes it, or its
    /// first use; one that cannot be made fails the submit of each frame that runs it. With the
    /// `hot-reload` feature, editing the kernel's sources replaces it at a later step 1
    /// ([`Frame::reloads`]); look it up each frame with [`Frame::pipeline`] or
    /// [`SceneCompute::pipeline`].
    pub fn compute_pipeline(
        &mut self,
        module: &'static ShaderModule,
        entry: &str,
        spec: orr_gpu::SpecData<'_>,
    ) -> Result<PipelineId> {
        Ok(self.scenes.compute_pipeline(module, entry, spec)?)
    }

    /// A mesh pipeline of `module`'s `stages`, made as [`Self::compute_pipeline`] makes a compute
    /// one. Hot reload replaces it with the module's other pipelines, as it does a compute one; look it up
    /// each frame with [`Frame::mesh_pipeline`].
    pub fn mesh_pipeline(
        &mut self,
        module: &'static ShaderModule,
        stages: &MeshStages<'_>,
    ) -> Result<MeshPipelineId> {
        Ok(self.scenes.mesh_pipeline(module, stages)?)
    }

    /// Step 1: waits until the frame [`RendererDesc::frames_in_flight`] back has
    /// completed, sleeps on the display's low latency handle, opens the next frame and the
    /// display's slot for it.
    pub fn begin_frame<'a>(&'a mut self, desc: FrameDesc<'a>) -> Result<Frame<'a>> {
        let _zone = orr_gpu::zone!("begin_frame");
        let poll = orr_gpu::zone!("poll path kernels");
        self.lighting.paths.poll();
        drop(poll);
        orr_gpu::plot!(
            "orr path pipelines compiling",
            f64::from(self.paths_outstanding())
        );
        let mut scenes = self.scenes.begin_frame(&orr_scene::FrameDesc {
            time: desc.time,
            scenes: desc.scenes,
            low_latency: desc.display.as_deref().and_then(Display::latency),
        })?;
        let mut display = desc.display;
        if let Some(d) = display.as_deref_mut() {
            let from = Instant::now();
            d.begin_frame(scenes.id())?;
            scenes.count_wait(from.elapsed());
        }
        Ok(Frame {
            scenes,
            display,
            lighting: &mut self.lighting,
            output: &mut self.output,
            recorded: Recorded::default(),
            focused: Vec::new(),
            probes: Vec::new(),
        })
    }

    /// Figures of the last frame whose GPU work has completed.
    pub fn stats(&self) -> &FrameStats {
        self.scenes.stats()
    }

    /// Figures of every frame the last [`Renderer::begin_frame`] found completed, oldest first:
    /// none, one or several, and over all calls each frame once.
    pub fn completed_stats(&self) -> &[FrameStats] {
        self.scenes.completed_stats()
    }

    /// Times every pass of the frames begun from now on exactly while `exact`: each pass's
    /// timestamps wait for the work before them on its queue, so its time in
    /// [`FrameStats::gpu`] is its own work's, whole, with
    /// [`PassResult::exact`](gpu::PassResult::exact) set. Otherwise a pass's time can lose
    /// its last workgroups to later passes and take in the tail of earlier ones. Passes stop
    /// overlapping in such a frame, and it overlaps neither the frame before nor the one after, so
    /// it takes longer than the frames around it; turn it on for the frames to measure and off
    /// after.
    pub fn set_exact_timing(&mut self, exact: bool) {
        self.scenes.set_exact_timing(exact);
    }
}

/// One frame, from [`Renderer::begin_frame`] to [`Frame::end`]. One that fails or is dropped leaves
/// its scenes' changes to the next frame. Its views, and one whose render fails in a frame that goes
/// on, render on at the exposure they had, with what they accumulate over frames started over.
pub struct Frame<'a> {
    scenes: orr_scene::Frame<'a>,
    display: Option<&'a mut Display>,
    lighting: &'a mut Lighting,
    output: &'a mut Output,
    recorded: Recorded,
    /// Views, by scene and history, whose focus this frame has added.
    focused: Vec<(SceneId, ViewHistoryId)>,
    /// Pixels to probe in the views' renders this frame, in output pixels.
    probes: Vec<(ViewHistoryId, [u32; 2])>,
}

impl<'a> Frame<'a> {
    /// What `scene` may hold now, which with any declared content ([`Renderer::set_content`])
    /// the path pipelines of its views are made for.
    pub fn scene_features(&self, scene: SceneId) -> Result<orr_scene::SceneFeatures> {
        Ok(self.scenes.scene_features(scene)?)
    }

    /// The entry of `scene`'s producer table that producer `id` holds while it is set, as
    /// [`scene::SceneWriter::producer_entry`] gives it.
    pub fn producer_entry(&self, scene: SceneId, id: ProducerId) -> Result<Option<u32>> {
        Ok(self.scenes.producer_entry(scene, id)?)
    }

    /// orr's frame id: strictly increasing from 1.
    pub fn id(&self) -> u64 {
        self.scenes.id()
    }

    /// The frame's time, from its [`FrameDesc`].
    pub fn time(&self) -> FrameTime {
        self.scenes.time()
    }

    /// The newest frame whose work had completed when this one began: what a readback recorded
    /// into that frame or an earlier one holds can be read.
    pub fn completed(&self) -> u64 {
        self.scenes.completed()
    }

    /// The exposure telemetry of the view's newest completed render. Read it before the
    /// view renders this frame: the frame's render reuses the oldest render's readback.
    pub fn exposure_telemetry(&self, history: ViewHistoryId) -> Option<ExposureTelemetry> {
        self.output
            .views
            .get(&history)?
            .output
            .telemetry(self.scenes.completed())
    }

    /// What the frame's display encodes for, and its extent; `None` without a display or
    /// while its window has no area.
    pub fn display(&mut self) -> Option<(ResolvedDisplay, [u32; 2])> {
        let f = self.display.as_deref_mut()?.frame()?;
        Some((f.display, f.extent))
    }

    /// The current pipeline of `id`.
    pub fn pipeline(&self, id: PipelineId) -> &'a orr_gpu::ComputePipeline {
        self.scenes.pipeline(id)
    }

    /// The current mesh pipeline of `id`.
    pub fn mesh_pipeline(&self, id: MeshPipelineId) -> &'a orr_gpu::MeshPipeline {
        self.scenes.mesh_pipeline(id)
    }

    /// What hot reload applied at this frame's step 1.
    pub fn reloads(&self) -> &[ReloadReport] {
        self.scenes.reloads()
    }

    /// Step 2: the writer of a scene listed in this frame. One per scene at a time; Send.
    pub fn scene(&self, id: SceneId) -> Result<SceneWriter<'_>> {
        Ok(SceneWriter {
            writer: self.scenes.scene(id)?,
            lighting: self
                .lighting
                .scenes
                .get(&id)
                .ok_or(orr_scene::Error::UnknownScene(id))?,
        })
    }

    /// Step 2: adds `focus` to scene `id`'s focus set beside the views' own, which come first
    /// and anchor the render origin and the scene's lighting ([`scene::Frame::add_focus`]):
    /// a probe, or a place the camera is about to cut to. A view that cuts moves that anchor in
    /// the same frame only when [`Frame::prepare_view`] adds it before the update.
    pub fn add_focus(&self, id: SceneId, focus: FocusPoint) -> Result<()> {
        Ok(self.scenes.add_focus(id, focus)?)
    }

    /// Step 2: tells orr that kernels change edit `id` at this frame's scene compute point.
    /// False: this frame cannot rebuild it, and the kernels must leave it unchanged.
    pub fn edit_dirty(&mut self, id: EditId) -> bool {
        self.scenes.edit_dirty(id)
    }

    /// Like [`edit_dirty`](Self::edit_dirty), but what kernels change has no motion this frame.
    pub fn edit_dirty_without_motion(&mut self, id: EditId) -> bool {
        self.scenes.edit_dirty_without_motion(id)
    }

    /// Step 2: a material writer; Send.
    pub fn materials(&self) -> MaterialWriter<'_> {
        self.scenes.materials()
    }

    /// Step 2, on the render thread: sets a latency marker under [`Frame::id`] when the frame
    /// has a low latency handle.
    pub fn latency_marker(&self, marker: ConsumerMarker) {
        self.scenes.latency_marker(marker);
    }

    /// Step 3: applies every write, then hands each listed scene in order to `compute`. Panics
    /// if a listed scene never set the data of an environment or medium its kernels link, as
    /// does any step that runs this one.
    pub fn update_scenes(
        &mut self,
        compute: &mut dyn FnMut(&mut SceneCompute<'_, 'a>),
    ) -> Result<()> {
        Ok(self.scenes.update_scenes(compute)?)
    }

    /// Step 4 alone, for a view the consumer shades itself: returns the view's raster
    /// outputs, the G-buffer that kernels read through `load_gsurface` and the scene root
    /// whose TLAS they trace, for passes it records after it into [`Frame::list`].
    pub fn raster_view(&mut self, view: &ViewDesc) -> Result<RasterView> {
        self.raster_view_with(view, None)
    }

    /// [`Frame::raster_view`], with `opaque` drawing the scene's drawn producer entries
    /// ([`scene::ProducerDesc::drawn`]) in each pass of the view's raster, as
    /// [`ViewHooks::opaque`] does.
    pub fn raster_view_with(
        &mut self,
        view: &ViewDesc,
        opaque: Option<&mut OpaqueHook<'_>>,
    ) -> Result<RasterView> {
        self.prepare_raster_view(view)?;
        let raster = self.scenes.raster_view_with(view, &[], opaque)?;
        if let Some(at) = take_probe(&mut self.probes, view.history) {
            self.scenes.probe(&raster, at)?;
        }
        Ok(raster)
    }

    /// Probes pixel `pixel` of the output image of view `history`'s render this frame, a render
    /// pixel for a view [`Frame::raster_view`] renders: what was drawn there, at which level of
    /// detail and why, the G-buffer and texture taps the lighting read, what ray tracing traces
    /// of the copy and the frame's detail and memory. [`Renderer::probes`] returns it once the
    /// frame has completed. A debug aid: a frame without a probe records and keeps nothing.
    pub fn probe(&mut self, history: ViewHistoryId, pixel: [u32; 2]) {
        self.probes.retain(|(h, _)| *h != history);
        self.probes.push((history, pixel));
    }

    /// What a listener hears, as [`Renderer::heard`] gives it.
    pub fn heard(&self, id: ListenerId) -> Option<Heard<'_>> {
        self.scenes.heard(id)
    }

    /// Traces how the scene carries sound to listener `id`, once a frame, for [`Renderer::heard`]
    /// ([`orr_scene::Frame::listen`]).
    pub fn listen(&mut self, id: ListenerId, desc: &ListenerDesc<'_>) -> Result<()> {
        Ok(self.scenes.listen(id, desc)?)
    }

    /// Whether [`Frame::render_view`] renders `view` lit this frame under `lighting`, or black
    /// because the kernels or the pipelines its scene and settings ask for are still compiling;
    /// it asks for those pipelines. `transparency` is whether that render gets a
    /// [`ViewHooks::transparency`] hook, whose particles the froxels' light pass lights. The
    /// answer holds for the frame once [`Frame::update_scenes`] has run. A compile that failed
    /// returns [`Error::PathKernels`].
    pub fn view_lit(
        &mut self,
        view: &LitView<'_>,
        lighting: &ViewLighting,
        transparency: bool,
    ) -> Result<bool> {
        if let Paths::Failed(e) = &self.lighting.paths {
            return Err(Error::PathKernels(Arc::clone(e)));
        }
        self.ask_paths(view, lighting, transparency, false)
    }

    /// The path pipeline mask that [`Frame::render_view`] of `view` with `output` asks for under
    /// `lighting` with [`ViewLighting::specialize`] set, whatever `lighting` says:
    /// [`PathsRan::asked`] of that render. `transparency` is whether the render gets a
    /// [`ViewHooks::transparency`] hook. The mask holds for the frame once
    /// [`Frame::update_scenes`] has run, for a render that succeeds: one whose ray reconstruction
    /// request the backend refuses fails instead. It compiles nothing, whether or not the
    /// kernels have started.
    pub fn path_mask(
        &mut self,
        view: &LitView<'_>,
        lighting: &ViewLighting,
        output: &ViewOutput,
        transparency: bool,
    ) -> Result<u128> {
        if !self.output.views.contains_key(&view.history) {
            return Err(orr_scene::Error::UnknownViewHistory(view.history).into());
        }
        let extent = self.output_extent(view)?;
        // The render runs ray reconstruction where its backend takes the view and the output
        // asks for it.
        let reconstructed = reconstruction_backend(&self.output.reconstruction, lighting, extent)
            .is_some()
            && output.reconstruction != Reconstruction::Off;
        // A query leaves the report of features beyond the declared content to the render.
        let needs = self.path_needs(view, reconstructed, transparency, false)?;
        let scene = self
            .lighting
            .scenes
            .get(&view.scene)
            .ok_or(orr_scene::Error::UnknownScene(view.scene))?;
        Ok(orr_lighting::path_mask(
            self.lighting.kernels,
            scene,
            needs,
            lighting,
        ))
    }

    /// What decides the path pipelines of `view`'s render, with ray reconstruction where
    /// `reconstructed` and [`ViewPass::particle_lighting`] as `particle_lighting`. Where
    /// `report`, it logs features the scene holds beyond the declared content once.
    fn path_needs(
        &mut self,
        view: &LitView<'_>,
        reconstructed: bool,
        particle_lighting: bool,
        report: bool,
    ) -> Result<PathNeeds> {
        if !self.lighting.scenes.contains_key(&view.scene) {
            return Err(orr_scene::Error::UnknownScene(view.scene).into());
        }
        let mut unreported = self.lighting.undeclared;
        let undeclared = if report {
            &mut self.lighting.undeclared
        } else {
            &mut unreported
        };
        let features = path_features(
            self.lighting.content,
            undeclared,
            self.scenes.scene_features(view.scene)?,
        );
        let reads = guide_reads(&self.output.reconstruction, reconstructed);
        Ok(PathNeeds {
            features,
            frosted_glass: reads.depth_of_field_guide,
            dof_background: false,
            particle_lighting,
        })
    }

    /// Asks for the path pipelines `view` takes under `lighting` and says whether it renders
    /// lit: they are ready, or the caller waits for them ([`Renderer::wait_paths`]), which
    /// `wait` does here. While the kernels every view runs compile, the view's pipelines are
    /// asked for all the same, so they compile beside those. A failed compile fails the
    /// kernels.
    fn ask_paths(
        &mut self,
        view: &LitView<'_>,
        lighting: &ViewLighting,
        particle_lighting: bool,
        wait: bool,
    ) -> Result<bool> {
        if !matches!(
            self.lighting.paths,
            Paths::Ready(_) | Paths::Compiling { .. }
        ) {
            return Ok(false);
        }
        let reconstructed = self
            .output
            .views
            .get(&view.history)
            .is_some_and(|state| state.reconstruction.is_some());
        let needs = self.path_needs(view, reconstructed, particle_lighting, true)?;
        let scene = self
            .lighting
            .scenes
            .get(&view.scene)
            .ok_or(orr_scene::Error::UnknownScene(view.scene))?;
        let waits = self.lighting.waits;
        let asked = match &self.lighting.paths {
            Paths::Compiling { jobs, .. } => {
                jobs.prepare_paths(scene, needs, lighting).map(|()| false)
            }
            // The render of a caller that waits asks for them itself, once it has waited.
            Paths::Ready(_) if waits && !wait => return Ok(true),
            Paths::Ready(kernels) => {
                // A caller that waits takes the pipelines made for exactly its view, so its
                // frames do not depend on what else has compiled.
                // Held until the pipelines are asked for below, which marks them as run now:
                // the render records them in this same call.
                let waited = if waits {
                    kernels.wait_paths(scene, needs, lighting).map(Some)
                } else {
                    Ok(None)
                };
                waited
                    .and_then(|_held| kernels.prepare_paths(scene, needs, lighting))
                    .map(|ready| ready || waits)
            }
            Paths::NotStarted | Paths::Failed(_) => unreachable!("returned above"),
        };
        asked.map_err(|e| {
            log::error!("{e}");
            let e = Arc::new(e);
            self.lighting.paths = Paths::Failed(Arc::clone(&e));
            Error::PathKernels(e)
        })
    }

    /// Step 2: works out the render extent [`Frame::render_view`] gives `view` with these
    /// settings, remaking the view's ray reconstruction feature as that call would, and adds the
    /// view's eye and detail to its scene's focus set for this frame's [`Frame::update_scenes`]
    /// ([`scene::Frame::add_focus`]). Only a view whose render comes after the update needs
    /// this; without it the view counts from the next frame on.
    pub fn prepare_view(
        &mut self,
        view: &LitView<'_>,
        lighting: &ViewLighting,
        output: &ViewOutput,
    ) -> Result<()> {
        self.resolve_view(view, lighting, output).map(|_| ())
    }

    /// [`Frame::prepare_view`], returning the view's output and render extents.
    fn resolve_view(
        &mut self,
        view: &LitView<'_>,
        lighting: &ViewLighting,
        output: &ViewOutput,
    ) -> Result<([u32; 2], [u32; 2])> {
        let extent = self.output_extent(view)?;
        let backend = reconstruction_backend(&self.output.reconstruction, lighting, extent);
        let state = self
            .output
            .views
            .get_mut(&view.history)
            .ok_or(orr_scene::Error::UnknownViewHistory(view.history))?;
        state.sync_reconstruction(backend, extent, output.reconstruction)?;
        let render = state
            .reconstruction
            .as_ref()
            .map_or(extent, |r| r.feature.render_size());
        self.add_view_focus(
            view.scene,
            view.history,
            view.position,
            view.projection,
            render[1],
        )?;
        let state = &self.output.views[&view.history];
        let scene = self.lighting.scenes.get(&view.scene);
        let cut = scene.is_some_and(|l| state.lit_anew((view.scene, l.resets())));
        let desc = state.raster_desc(view, extent, render, lighting);
        // A reference gathers what every ray meets, so nothing may be missing from any frame of it.
        self.scenes
            .expect_view(&desc, cut || lighting.reference.is_some())?;
        Ok((extent, render))
    }

    /// Adds the focus of a view of history `history` at `position`, `height` render pixels
    /// high, to its scene's set, once a frame: a view prepared before the update and rendered
    /// after it counts for this frame's set alone.
    fn add_view_focus(
        &mut self,
        scene: SceneId,
        history: ViewHistoryId,
        position: DVec3,
        projection: Projection,
        height: u32,
    ) -> Result<()> {
        let focus = FocusPoint::view(position, projection, height);
        // A view of no pixels, or from nowhere, asks no detail.
        let empty = !(focus.pixels_per_radian.is_finite() && focus.pixels_per_radian > 0.0);
        if empty || !position.is_finite() || self.focused.contains(&(scene, history)) {
            return Ok(());
        }
        self.scenes.add_view_focus(scene, focus)?;
        self.focused.push((scene, history));
        Ok(())
    }

    /// The output extent of `view`'s render, which its target decides.
    pub fn output_extent(&mut self, view: &LitView<'_>) -> Result<[u32; 2]> {
        Ok(match view.target {
            ViewTarget::Display => self.display().ok_or(Error::NoDisplay)?.1,
            ViewTarget::Texture(t) => {
                let [w, h, _] = t.desc().extent;
                [w, h]
            }
            ViewTarget::Radiance { extent } => extent,
        })
    }

    /// [`Frame::prepare_view`] for a view [`Frame::raster_view`] renders.
    pub fn prepare_raster_view(&mut self, view: &ViewDesc) -> Result<()> {
        self.add_view_focus(
            view.scene,
            view.history,
            view.position,
            view.projection,
            view.render_extent.y,
        )?;
        self.scenes.expect_view(view, false)?;
        Ok(())
    }

    /// Steps 4-5 for one view: its raster half; the scene's lighting pass before the scene's
    /// first view this frame; the view's froxel volume; one path per pixel into the view's
    /// radiance, from its first dielectric or presence layer or its surface; media apply over
    /// each pixel's camera segment; the
    /// transparency hook; ray reconstruction; `hooks.scene_referred`; a scene-referred
    /// screenshot; metering and adaptation; motion blur, unless the view stops here; the lens's
    /// depth of field; then, unless the view stops here, the lens's glare, tonemap,
    /// `hooks.display_linear`, `hooks.ui`, compose and a display screenshot.
    ///
    /// Motion blur smears the radiance along each pixel's motion over the fraction
    /// `lens.shutter` of the time between presented images, centered on the frame. What turns, by its
    /// own transform, its parts' poses, its skeleton or the camera, blurs along the arc each of its
    /// points follows, which orr finds from the last three frames;
    /// [`SceneWriter::spins`](orr_scene::SceneWriter::spins) tells of turns past half a revolution a
    /// frame. A camera cut
    /// (`view.camera_cut`, or [`SceneWriter::reset_lighting_history`] since the view's last
    /// render) shows none. A camera that jumps without declaring a cut blurs up to
    /// the longest straight streak, [`output::PostQuality::motion_blur_radius`] of the output width each way.
    ///
    /// Depth of field blurs every target's radiance by `lens.depth_of_field`. With
    /// [`output::DofPath::Guide`] it runs before ray reconstruction instead, over the radiance
    /// with the transparency hook's overlay already composited. No background layer is traced for
    /// [`output::PostQuality::dof_ray_hole_fill`], which leaves the guessed fill.
    ///
    /// A `lighting.debug_view` shows no motion blur, depth of field, glare or lens distortion,
    /// since it is not the final image. The accumulation reference shows glare but neither motion
    /// blur nor depth of field: each of its frames is ground truth, traced through its own
    /// [`lighting::ThinLens`], and a caller simulates the shutter by stepping time, so blurring it
    /// here would blur it twice.
    ///
    /// The target decides the output extent. `output.reconstruction` and the output extent
    /// decide the render extent, the jitter and the texture level-of-detail bias while the
    /// renderer has ray reconstruction ([`Renderer::set_reconstruction`]); otherwise the view
    /// renders at the output extent, and each render samples its own point of every pixel from
    /// the view's seed ([`math::jitter::pixel_jitter`]), so renders averaged together
    /// converge to a 1-pixel box filter, unless its reference traces a lens, whose rays draw
    /// their own points. Since those renders average each pixel, a reference's camera-seen hits
    /// read textures at their finest, and real time's filter them over a quarter of a pixel, but
    /// over half a pixel where a debug view shows a guide. A new output extent or request remakes
    /// the view's feature, which waits for its setup on this thread. The jitter follows the view's
    /// renders, so a view not rendered every frame still covers its pixels. A feature the backend
    /// refuses is an error. Ray reconstruction reads lighting's guides
    /// ([`lighting::LightingView::depth_of_field_guide`] among them, with the blur rough glass
    /// gives what lies behind it).
    ///
    /// While the kernels or the view's path pipelines compile ([`Frame::view_lit`] false) only the
    /// view's raster half runs, so streaming goes on while a loading thread is free, and everything
    /// after it holds black: [`RenderedView::compiling`] is set, ray reconstruction, exposure,
    /// motion blur, depth of field, glare and frame generation do not run, and the
    /// [`ViewHooks::transparency`] and [`ViewHooks::scene_referred`] hooks do not run, since no
    /// radiance exists for them to draw into or to keep. [`ViewHooks::display_linear`] and
    /// [`ViewHooks::ui`] run over the black image, so a consumer can draw its own message there.
    /// The first render after that starts every history as a view's first render does. A compile
    /// that failed returns [`Error::PathKernels`], from here where it is a path pipeline's, which
    /// compile when a view first asks for them. A reference view with a [`ViewHooks::opaque`]
    /// hook, or whose settings fail [`ViewLighting::check_reference`], is an error, as are a
    /// projection that shows nothing ([`orr_scene::Error::InvalidProjection`]) and a lens whose depth
    /// of field can't run ([`Error::DepthOfField`]).
    pub fn render_view(
        &mut self,
        view: &LitView<'_>,
        lighting: &ViewLighting,
        output: &ViewOutput,
        hooks: &mut ViewHooks<'_>,
    ) -> Result<RenderedView> {
        let before = self.recorded.views.len();
        let rendered = self.render(view, lighting, output, hooks);
        if rendered.is_err()
            && let Some(before) = self.recorded.views.drain(before..).next()
            && let Some(state) = self.output.views.get_mut(&view.history)
        {
            state.lost(self.scenes.id(), &before);
            self.scenes.lose_view(view.history);
        }
        rendered
    }

    fn render(
        &mut self,
        view: &LitView<'_>,
        lighting: &ViewLighting,
        output: &ViewOutput,
        hooks: &mut ViewHooks<'_>,
    ) -> Result<RenderedView> {
        let _zone = orr_gpu::zone!("render_view");
        if let Paths::Failed(e) = &self.lighting.paths {
            return Err(Error::PathKernels(Arc::clone(e)));
        }
        // The reference's camera rays, traced through its lens, meet the scene's ray tracing
        // geometry alone, so drawn entries would sit in its depth but not in its image. These
        // errors come before any frame, black ones included, runs the view.
        lighting.check_reference()?;
        view.projection.check()?;
        if let Some(dof) = view.lens.depth_of_field {
            let positive = |v: f32| v.is_finite() && v > 0.0;
            let focuses = match dof.focus {
                Focus::Manual { distance_m } => positive(distance_m),
                Focus::Auto { speed, .. } => speed >= 0.0,
            };
            let blurs = dof.max_coc.is_finite() && dof.max_coc >= 0.0;
            if !(positive(view.lens.sensor_height_mm) && positive(dof.f_number) && focuses && blurs)
            {
                return Err(Error::DepthOfField(view.lens));
            }
        }
        if lighting.reference.is_some() && hooks.opaque.is_some() {
            return Err(orr_lighting::Error::Settings(
                "a reference view traces its camera rays and draws no opaque hook",
            )
            .into());
        }
        let (extent, render) = self.resolve_view(view, lighting, output)?;
        let ask = orr_gpu::zone!("ask for path pipelines");
        let lit = self.ask_paths(view, lighting, hooks.transparency.is_some(), true)?;
        drop(ask);
        let Paths::Ready(kernels) = &self.lighting.paths else {
            return self.render_view_black(view, lighting, output, hooks, extent, render);
        };
        if !lit {
            return self.render_view_black(view, lighting, output, hooks, extent, render);
        }
        if let Some(started) = self.lighting.started.take() {
            log::info!(
                "first lit view {:.1} s after the path tracing kernels started",
                started.elapsed().as_secs_f64()
            );
        }
        let id = self.scenes.id();
        let sdr = DisplayRequest::default().resolve(&[OutputFormat::Sdr], None, false);
        let frame = self.display.as_deref_mut().and_then(Display::frame);
        // Whatever the view's target: the consumer may compose a texture into the display.
        let generated = frame.as_ref().map_or_default(|f| f.generated);
        let mut display = frame.filter(|_| matches!(view.target, ViewTarget::Display));
        let resolved = display.as_ref().map_or(sdr, |f| f.display);
        let tonemapped = !matches!(view.target, ViewTarget::Radiance { .. });

        let state = self
            .output
            .views
            .get_mut(&view.history)
            .ok_or(orr_scene::Error::UnknownViewHistory(view.history))?;
        let reconstruction = state.reconstruction.as_ref().map(|r| r.feature.mode());
        let reconstructed = reconstruction.is_some();
        let mut desc = state.raster_desc(view, extent, render, lighting);
        let jitter = desc.jitter.to_array();
        let scene = self
            .lighting
            .scenes
            .get_mut(&view.scene)
            .ok_or(orr_scene::Error::UnknownScene(view.scene))?;
        let scene_resets = (view.scene, scene.resets());
        desc.camera_cut |= state.lit_anew(scene_resets);
        self.recorded.views.push(ViewBefore {
            history: view.history,
            samples: state.samples,
            scene_resets: state.scene_resets.filter(|_| !desc.camera_cut),
        });

        let set = Hooks {
            scene_referred: hooks.scene_referred.is_some(),
            display_linear: tonemapped && hooks.display_linear.is_some(),
        };
        let reads = guide_reads(&self.output.reconstruction, reconstructed);
        let guides = reconstructed || matches!(lighting.debug_view, LightingDebugView::Guide(_));
        let extra = ExtraGuides {
            roughness: reads.roughness,
            specular_hit_distance: reads.specular_hit_distance,
            depth_of_field: reads.depth_of_field_guide,
            depth_change: reads.depth_change,
            medium_layer: guides
                && self
                    .scenes
                    .scene_features(view.scene)?
                    .contains(orr_scene::SceneFeatures::MEDIUM_LAYER),
        };
        let reference = lighting.reference.is_some();
        let mut requests = LightingView::requests(render, reconstructed, reference, extra);
        if reconstructed {
            // MetalFX writes its output as a render target.
            requests.push(output_image_request(
                RECONSTRUCTED,
                Format::Rgba16Float,
                extent,
                ViewStep::Rr,
                TextureUsage::COLOR,
            ));
        }
        // The copy a `scene_referred` hook reads holds the reference's radiance as it is.
        requests.push(output_image_request(
            VIEW_LINEAR,
            LightingView::radiance_format(reference),
            extent,
            ViewStep::SceneReferred,
            TextureUsage::empty(),
        ));
        // A debug view is not the final image, so it shows no camera effects. The reference
        // traces its own lens.
        let look = lighting.debug_view == LightingDebugView::None;
        let blurs = look && !reference;
        let shutter = if blurs && tonemapped {
            view.lens.shutter
        } else {
            0.0
        };
        if shutter > 0.0 {
            requests.extend(orr_scene::turn_requests(render));
        }
        if set.any() {
            requests.extend(orr_output::hook_requests(extent));
        }
        if desc.camera_cut {
            self.scenes
                .restart_exposure(view.history, output.exposure.start())?;
            state.output.exposure_restarted(id);
        }
        let raster = see_view(
            &mut self.scenes,
            &desc,
            &requests,
            hooks.opaque.as_deref_mut(),
            lighting,
            reconstructed,
        )?;
        let gpu = self.output.device.clone();
        if let Some(at) = take_probe(&mut self.probes, view.history) {
            let probe = ProbeAt {
                frame: id,
                output: at,
                output_extent: extent,
                reconstruction,
            };
            record_probe(
                &mut self.scenes,
                self.lighting.kernels,
                &gpu,
                state,
                &raster,
                probe,
            )?;
        }
        let delta = self.scenes.time().delta;
        let (list, arena, hits) = self.scenes.list_arena_and_hits(view.history, view.scene)?;
        arena.enter(ViewStep::Lighting, list);

        if !self.recorded.lit.contains(&view.scene) {
            let pass = ScenePass {
                frame: id,
                delta,
                scene: raster.scene,
                focus: raster.focus,
                tables: raster.light_tables,
                features: raster.features,
            };
            if let Err(e) = scene.record(list, &pass) {
                // What the pass makes when the scene first needs it finds memory once the
                // budgets have made room.
                if let orr_lighting::Error::Gpu(e) = &e {
                    self.scenes.out_of_memory(e);
                }
                return Err(e.into());
            }
            self.recorded.lit.push(view.scene);
        }
        match &mut state.lighting {
            Some(l) if l.extent() == render => l.bind(arena)?,
            l => *l = Some(LightingView::new(&gpu, arena, &self.lighting.scratch)?),
        }
        let paths = state.lighting.as_mut().expect("lighting view");
        let features = path_features(
            self.lighting.content,
            &mut self.lighting.undeclared,
            raster.features,
        );
        let depth_of_field = view.lens.depth_of_field.filter(|_| blurs);
        // The guide path blurs the radiance ray reconstruction reads.
        let dof_guides = depth_of_field.is_some()
            && reads.depth_of_field_guide
            && output.post.dof_path == DofPath::Guide;
        let pass = ViewPass {
            frame: id,
            scene: raster.scene,
            view: raster.view,
            gbuffer: raster.gbuffer,
            raster: raster.raster,
            smoke_args: raster.smoke_args,
            sample_index: state.samples,
            seed: lighting.seed,
            dof_background: None,
            frosted_glass: reads.depth_of_field_guide,
            glow: reads.glow,
            overlay_front: shutter > 0.0 || depth_of_field.is_some(),
            scene_features: features,
            particle_lighting: hooks.transparency.is_some(),
        };
        paths.begin(scene, &desc);
        state.scene_resets = Some(scene_resets);
        let traced = Stages::COMPUTE | Stages::RAY;
        list.barrier(Stages::ALL, traced, Hazards::empty());
        kernels.record_media(list, scene, paths, &pass, lighting, &hits)?;
        kernels.record_paths(list, scene, paths, &pass, lighting, &hits)?;
        let paths_ran = paths.paths_ran();
        let exact_paths = paths_ran.as_ref().is_none_or(PathsRan::exact);
        state.samples = state.samples.wrapping_add(1);
        list.barrier(traced, Stages::COMPUTE, Hazards::empty());
        kernels.record_media_apply(list, scene, paths, &pass, lighting)?;
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        if let LightingDebugView::Traced(kind) = lighting.debug_view {
            state.traced.record(
                &gpu,
                self.lighting.kernels,
                list,
                id,
                kind,
                pass.scene,
                pass.view,
                pass.gbuffer,
                paths.radiance_storage(),
                paths.extent(),
            )?;
        }
        self.scenes.overlap_views()?;
        let (list, arena) = self.scenes.list_and_arena(view.history)?;
        arena.enter(ViewStep::Guides, list);
        let mut overlay = None;
        if let Some(hook) = hooks.transparency.as_mut() {
            let particles = paths.particle_lighting(id);
            let mut hook = |pass: &mut TransparencyPass<'_, '_>| hook(pass, particles);
            overlay = if reconstructed && !dof_guides {
                Some(self.scenes.transparency_overlay(&raster, &mut hook)?)
            } else {
                let store = paths.radiance_storage();
                self.scenes.transparency(&raster, store, &mut hook)?
            };
        }
        let list = self.scenes.list()?;
        if pass.overlay_front {
            let sampled = overlay.as_ref().map(|(_, sampled)| *sampled);
            kernels.record_overlay_front(list, paths, sampled, raster.targets.turning);
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        }
        if guides {
            kernels.record_guides(list, paths, &pass, lighting)?;
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        }
        let overlay_front = paths
            .overlay_front_indices()
            .map(|[depth, motion, weight]| OverlayFront {
                depth,
                motion,
                weight,
            });
        let history_reset = paths.history_reset();
        let aperture_radius = view.lens.aperture_radius(view.projection).unwrap_or(0.0);
        let dof_pass = |rr_depth, rr_motion, extent| DepthOfFieldPass {
            rr_depth,
            rr_motion,
            overlay: overlay_front,
            accumulated: reconstructed,
            extent,
            view: raster.view,
            aperture_radius,
            depth_of_field,
            history_reset,
            frame: id,
            output,
            render_extent: render,
            background: None,
        };
        if let Some(guide) = paths.depth_of_field_guide_storage() {
            if dof_guides {
                self.output.kernels.depth_of_field_guide(
                    list,
                    &mut state.output,
                    &dof_pass(paths.depth_index(), paths.motion_index(), render),
                    paths.radiance_index(),
                    guide,
                )?;
            }
            kernels.record_frosted_glass(list, paths, &pass, guide);
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        }
        let delta = self.scenes.time().delta;
        let completed = self.scenes.completed();
        let overlaps = self.scenes.output_overlaps_paths();
        let (list, arena) = self.scenes.output_list_and_arena(view.history)?;
        let turns = orr_scene::turns_index(arena);
        let (rr_output, rr_output_store) = match state.reconstruction.as_mut() {
            Some(r) => {
                arena.enter(ViewStep::Rr, list);
                let target = arena.texture(RECONSTRUCTED).expect("requested above");
                list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
                let _zone = orr_gpu::zone!("record ray reconstruction");
                if overlaps {
                    // An even share beside the next frame's paths, as the passes of a view before
                    // this one may have raised it.
                    list.set_occupancy(0.5, 0.0);
                }
                r.fresh |= self.output.kernels.relight(
                    list,
                    &mut state.output,
                    &RelightPass {
                        source: paths.radiance_index(),
                        motion: paths.motion_index(),
                        extent: render,
                        view: raster.view,
                        frame: id,
                        completed,
                        cut: history_reset || r.fresh,
                    },
                );
                let blurred = state.output.depth_of_field_color().filter(|_| dof_guides);
                list.begin_pass("ray_reconstruction", false);
                let recorded = r.feature.record(
                    list,
                    &ReconstructionInputs {
                        color: blurred.unwrap_or_else(|| paths.radiance()),
                        exposure: raster.exposure,
                        color_before_transparency: None,
                        depth: paths.depth(),
                        motion: paths.motion(),
                        depth_change: paths.depth_change(),
                        diffuse_albedo: paths.diffuse_albedo(),
                        specular_albedo: paths.specular_albedo(),
                        normal_roughness: paths.normal_roughness(),
                        roughness: paths.roughness(),
                        specular_motion: paths.specular_motion(),
                        specular_hit_distance: paths.specular_hit_distance(),
                        transparency: overlay
                            .as_ref()
                            .filter(|_| !dof_guides)
                            .map(|(texture, _)| &**texture),
                        depth_of_field_guide: paths.depth_of_field_guide(),
                        output: target.texture(),
                        reset: r.fresh,
                        view: &desc,
                    },
                );
                list.end_pass();
                recorded?;
                r.fresh = false;
                list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
                if overlaps && lighting.traced_primary {
                    // Ahead of the next frame's paths, which would hold these short passes up on
                    // some frames and not on others.
                    list.set_occupancy(1.0, 0.0);
                }
                (target.sampled(), target.storage(0))
            }
            None => (paths.radiance_index(), paths.radiance_storage()),
        };
        arena.enter(ViewStep::SceneReferred, list);
        let linear = arena.texture(VIEW_LINEAR).expect("requested above").clone();
        let mut chain = ChainImages {
            rr_output,
            rr_output_store,
            linear: linear.sampled(),
            linear_store: linear.storage(0),
        };
        let (depth, motion, rr_depth, rr_motion) = if reconstructed {
            (
                paths.depth(),
                paths.motion(),
                paths.depth_index(),
                paths.motion_index(),
            )
        } else {
            (
                &raster.depth,
                &raster.motion,
                raster.targets.depth,
                raster.targets.motion,
            )
        };
        if let Some(frame) = display.as_mut() {
            frame.frame_generation(&desc, depth, motion, view.not_rendering_scene, delta);
        }
        let distortion = output.lens_distortion(view.lens.distortion.filter(|_| look));
        let field_on = distortion.is_some() || (output.distortion_field && set.any());
        let mut field = match display.as_mut() {
            Some(frame) if field_on => Some(frame.distortion_field()?),
            _ => None,
        };
        let kernels = &self.output.kernels;
        let passes = orr_gpu::zone!("record output passes");
        let inputs = kernels.hook_inputs(
            list,
            &mut state.output,
            arena,
            &HookInputsPass {
                rr_depth,
                rr_motion,
                chain,
                extent,
                view: raster.view,
                jitter,
                frame: id,
                hooks: set,
                display_primaries: resolved.primaries(),
            },
            field.as_deref_mut(),
        )?;
        if let (Some(inputs), Some(hook)) = (inputs, hooks.scene_referred.as_mut()) {
            let _zone = orr_gpu::zone!("scene_referred hook");
            inputs.run(
                list,
                HookPoint::SceneReferred,
                &chain,
                field.as_deref_mut(),
                &mut **hook,
            );
        }
        if let Some(ScreenshotRequest::SceneReferred { rec709 }) = view.screenshot {
            kernels.capture_scene_referred(
                list,
                &mut state.output,
                &SceneCapturePass {
                    source: chain.rr_output,
                    extent,
                    view: raster.view,
                    rec709,
                    display: &resolved,
                    frame: id,
                },
            )?;
        }
        arena.enter(ViewStep::Exposure, list);
        let denoised = reconstructed.then(|| output::Denoised {
            radiance: match state.output.depth_of_field_color_index() {
                Some(blurred) if dof_guides => blurred,
                _ => paths.radiance_index(),
            },
            overlay: overlay
                .as_ref()
                .filter(|_| !dof_guides)
                .map_or(TextureIndex::NONE, |(_, sampled)| *sampled),
            output: match set.scene_referred {
                true => chain.linear,
                false => TextureIndex::NONE,
            },
        });
        kernels.exposure(
            list,
            &mut state.output,
            &ExposurePass {
                source: chain.rr_output,
                extent,
                denoised,
                view: raster.view,
                sky: raster.sky_stats,
                frame: id,
                completed,
                delayed: overlaps,
                output,
            },
        )?;
        kernels.motion_blur(
            list,
            &mut state.output,
            &MotionBlurPass {
                rr_depth,
                rr_motion,
                overlay: overlay_front,
                turns,
                turning: raster.targets.turning,
                extent,
                view: raster.view,
                shutter,
                generated,
                camera_cut: desc.camera_cut,
                frame: id,
                output,
            },
            &mut chain,
        )?;
        if !dof_guides {
            kernels.depth_of_field(
                list,
                &mut state.output,
                &dof_pass(rr_depth, rr_motion, extent),
                &mut chain,
            )?;
        }
        let glare = kernels.glare(
            list,
            &mut state.output,
            &GlarePass {
                source: chain.rr_output,
                extent,
                view: raster.view,
                sensor_height_mm: view.lens.sensor_height_mm,
                glare: view.lens.glare.filter(|_| tonemapped && look),
                display: &resolved,
                frame: id,
                output,
            },
        )?;
        if !tonemapped {
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
            arena.enter(ViewStep::After, list);
            return Ok(RenderedView {
                raster,
                render_extent: render,
                reconstruction,
                radiance: chain.rr_output,
                linear: TextureIndex::NONE,
                linear_primaries: resolved.primaries(),
                compiling: false,
                exact_paths,
                paths: paths_ran,
            });
        }

        arena.enter(ViewStep::Tonemap, list);
        kernels.tonemap(
            list,
            state.output.roots(id),
            &TonemapPass {
                images: TonemapImages::of(chain, set),
                extent,
                view: raster.view,
                display: &resolved,
                output,
                glare,
                distortion,
                frame: id,
            },
            field.as_deref_mut(),
        );
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        drop(passes);
        arena.enter(ViewStep::DisplayLinear, list);
        if let (Some(inputs), Some(hook)) = (inputs, hooks.display_linear.as_mut()) {
            let _zone = orr_gpu::zone!("display_linear hook");
            inputs.run(list, HookPoint::DisplayLinear, &chain, field, &mut **hook);
        }
        finish_view(
            &mut self.scenes,
            &mut self.recorded.slots,
            &gpu,
            kernels,
            state,
            display.as_mut(),
            ViewEnd {
                view,
                ui: hooks.ui.as_mut().map(|ui| &mut **ui as _),
                linear: chain.linear,
                extent,
                display: &resolved,
            },
        )?;
        Ok(RenderedView {
            raster,
            render_extent: render,
            reconstruction,
            radiance: chain.rr_output,
            linear: chain.linear,
            linear_primaries: resolved.primaries(),
            compiling: false,
            exact_paths,
            paths: paths_ran,
        })
    }

    /// [`Frame::render_view`] while the path kernels compile: the raster half, then black. It
    /// leaves the view's lighting, exposure and reconstruction state as it found them, and frame
    /// generation restarts on a frame that does not ask for it.
    fn render_view_black(
        &mut self,
        view: &LitView<'_>,
        lighting: &ViewLighting,
        output: &ViewOutput,
        hooks: &mut ViewHooks<'_>,
        extent: [u32; 2],
        render: [u32; 2],
    ) -> Result<RenderedView> {
        let _zone = orr_gpu::zone!("render_view while compiling");
        let id = self.scenes.id();
        let sdr = DisplayRequest::default().resolve(&[OutputFormat::Sdr], None, false);
        let frame = self.display.as_deref_mut().and_then(Display::frame);
        let mut display = frame.filter(|_| matches!(view.target, ViewTarget::Display));
        let resolved = display.as_ref().map_or(sdr, |f| f.display);
        let tonemapped = !matches!(view.target, ViewTarget::Radiance { .. });

        let state = self
            .output
            .views
            .get_mut(&view.history)
            .ok_or(orr_scene::Error::UnknownViewHistory(view.history))?;
        self.recorded.views.push(ViewBefore {
            history: view.history,
            samples: state.samples,
            scene_resets: None,
        });
        // The next lit render starts every history over, as a view's first does.
        state.scene_resets = None;
        // The render size, jitter and bias the first lit render will use, so geometry and
        // streaming settle for it.
        let mut desc = state.raster_desc(view, extent, render, lighting);
        // The view's sample count stays put while it renders black, so its alpha tests and
        // texture taps take the frame's id and still move over the frames streaming settles in.
        desc.sample_index = id as u32;
        let set = Hooks {
            scene_referred: false,
            display_linear: tonemapped && hooks.display_linear.is_some(),
        };
        let mut requests = vec![
            output_image_request(
                RECONSTRUCTED,
                Format::Rgba16Float,
                extent,
                ViewStep::Rr,
                TextureUsage::COLOR,
            ),
            output_image_request(
                VIEW_LINEAR,
                Format::Rgba16Float,
                extent,
                ViewStep::SceneReferred,
                TextureUsage::empty(),
            ),
        ];
        if set.any() {
            requests.extend(orr_output::hook_requests(extent));
        }
        let raster = see_view(
            &mut self.scenes,
            &desc,
            &requests,
            hooks.opaque.as_deref_mut(),
            lighting,
            false,
        )?;
        if let Some(at) = take_probe(&mut self.probes, view.history) {
            let probe = ProbeAt {
                frame: id,
                output: at,
                output_extent: extent,
                reconstruction: None,
            };
            let gpu = self.output.device.clone();
            record_probe(
                &mut self.scenes,
                self.lighting.kernels,
                &gpu,
                state,
                &raster,
                probe,
            )?;
        }
        let (list, arena) = self.scenes.output_list_and_arena(view.history)?;
        arena.enter(ViewStep::Rr, list);
        let radiance = arena
            .texture(RECONSTRUCTED)
            .expect("requested above")
            .clone();
        arena.enter(ViewStep::SceneReferred, list);
        let linear = arena.texture(VIEW_LINEAR).expect("requested above").clone();
        let chain = ChainImages {
            rr_output: radiance.sampled(),
            rr_output_store: radiance.storage(0),
            linear: linear.sampled(),
            linear_store: linear.storage(0),
        };
        let mut field = match display.as_mut() {
            Some(frame) if output.distortion_field && set.any() => Some(frame.distortion_field()?),
            _ => None,
        };
        let kernels = &self.output.kernels;
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        let black = [chain.rr_output_store, chain.linear_store];
        kernels.black(list, &mut state.output, id, black, extent, &sdr);
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        let inputs = kernels.hook_inputs(
            list,
            &mut state.output,
            arena,
            &HookInputsPass {
                rr_depth: raster.targets.depth,
                rr_motion: raster.targets.motion,
                chain,
                extent,
                view: raster.view,
                jitter: desc.jitter.to_array(),
                frame: id,
                hooks: set,
                display_primaries: resolved.primaries(),
            },
            field.as_deref_mut(),
        )?;
        if let Some(ScreenshotRequest::SceneReferred { rec709 }) = view.screenshot {
            kernels.capture_scene_referred(
                list,
                &mut state.output,
                &SceneCapturePass {
                    source: chain.rr_output,
                    extent,
                    view: raster.view,
                    rec709,
                    display: &resolved,
                    frame: id,
                },
            )?;
        }
        if tonemapped {
            arena.enter(ViewStep::DisplayLinear, list);
            if let (Some(inputs), Some(hook)) = (inputs, hooks.display_linear.as_mut()) {
                inputs.run(list, HookPoint::DisplayLinear, &chain, field, &mut **hook);
            }
            finish_view(
                &mut self.scenes,
                &mut self.recorded.slots,
                &self.output.device,
                kernels,
                state,
                display.as_mut(),
                ViewEnd {
                    view,
                    ui: hooks.ui.as_mut().map(|ui| &mut **ui as _),
                    linear: chain.linear,
                    extent,
                    display: &resolved,
                },
            )?;
        } else {
            arena.enter(ViewStep::After, list);
        }
        Ok(RenderedView {
            compiling: true,
            exact_paths: false,
            paths: None,
            raster,
            render_extent: render,
            reconstruction: None,
            radiance: chain.rr_output,
            linear: if tonemapped {
                chain.linear
            } else {
                TextureIndex::NONE
            },
            linear_primaries: resolved.primaries(),
        })
    }

    /// The frame's command list on the Render queue, for the consumer's own passes.
    /// Everything recorded into it runs in order with orr's raster, lighting and UI passes
    /// and before [`Frame::output_list`], and is submitted by [`Frame::end`]. The first call
    /// runs [`Frame::update_scenes`] if the frame has not. It runs after the previous frame's
    /// [`Frame::output_list`], so a call before the frame's first view leaves that view's paths
    /// nothing to overlap.
    pub fn list(&mut self) -> Result<&mut CommandList<'a>> {
        Ok(self.scenes.list()?)
    }

    /// The list orr's output passes record into, for the consumer's ray reconstruction and
    /// passes that read a view's output: compute work only. It runs after everything in
    /// [`Frame::list`], whatever the recording order. On a device with a Compute queue it
    /// runs there, overlapping the next frame's [`Frame::update_scenes`] and, with
    /// [`gpu::Caps::occupancy_priority`], the paths of its first view where that runs ray
    /// reconstruction and [traces its camera rays](ViewLighting::traced_primary); without one it
    /// is [`Frame::list`].
    pub fn output_list(&mut self) -> Result<&mut CommandList<'a>> {
        Ok(self.scenes.output_list()?)
    }

    /// Runs `ui` into the display's UI layer, in [`Frame::list`]. In a frame that renders no
    /// view into the display (menus, loading screens) the present thread composes it over
    /// black, or over the frame's [`Frame::pattern`]; after [`Frame::compose`] and
    /// [`Frame::frame_generation`] it goes over the consumer's image and, with
    /// [`output::Display::set_ui_per_present`] on, runs once per presented image. Each run records
    /// inside a pass named [`output::UI_PASS`]. Does nothing without a display or while
    /// its window has no area.
    pub fn ui_only(&mut self, ui: &mut dyn FnMut(&mut UiPass<'_, '_>)) -> Result<()> {
        let Some(display) = self.display.as_deref_mut() else {
            return Ok(());
        };
        let delta = self.scenes.time().delta;
        let list = self.scenes.list()?;
        let Some(mut frame) = display.frame() else {
            return Ok(());
        };
        paint_ui(list, &mut frame, delta, ui);
        Ok(())
    }

    /// A frame that renders no view into the display (calibration screens): fills the
    /// display with `pattern`, encoded at the frame's resolved display without
    /// tonemapping, so each level reaches the display at its stated luminance. The patch
    /// is a centered square half the window's height across. Does nothing without a display
    /// or while its window has no area.
    pub fn pattern(&mut self, pattern: CalibrationPattern) -> Result<()> {
        let Some(display) = self.display.as_deref_mut() else {
            return Ok(());
        };
        let id = self.scenes.id();
        let list = self.scenes.output_list()?;
        let Some(mut frame) = display.frame() else {
            return Ok(());
        };
        let output = &mut *self.output;
        let linear = output.linear(list, frame.extent)?;
        let (sampled, storage) = (linear.sampled, linear.storage);
        let view_output = ViewOutput {
            debug: OutputDebug::Pattern(pattern),
            ..ViewOutput::default()
        };
        output.kernels.tonemap(
            list,
            output.roots.roots(id),
            &TonemapPass {
                images: TonemapImages::Separate {
                    source: TextureIndex::NONE,
                    target: storage,
                },
                extent: frame.extent,
                view: GpuPtr::NULL,
                display: &frame.display,
                output: &view_output,
                glare: None,
                distortion: None,
                frame: id,
            },
            None,
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        let primaries = frame.display.primaries();
        output.compose(list, id, &mut frame, sampled, primaries);
        Ok(())
    }

    /// For a view the consumer shaded itself and showed with [`Frame::compose`]: the camera
    /// frame generation reprojects the display's image with, and the view's reverse-Z
    /// `depth` and `motion` (previous UV minus current UV) at its render extent.
    /// [`Frame::render_view`] does this for the views it renders into the display. Does
    /// nothing without a display or while its window has no area.
    pub fn frame_generation(
        &mut self,
        view: &ViewDesc,
        depth: &Arc<orr_gpu::Texture>,
        motion: &Arc<orr_gpu::Texture>,
        not_rendering_scene: bool,
    ) {
        let delta = self.scenes.time().delta;
        if let Some(mut frame) = self.display.as_deref_mut().and_then(Display::frame) {
            frame.frame_generation(view, depth, motion, not_rendering_scene, delta);
        }
    }

    /// Encodes `linear`, display-linear color in `primaries` with 1.0 at paper white, into the
    /// display at the frame's resolved display, for a view the consumer shaded itself. The image
    /// covers the window's extent; texels past its edge repeat the last row and column.
    /// Records into [`Frame::output_list`] after a barrier, so the image may be written
    /// just before in either list. Does nothing without a display or while its window has
    /// no area.
    pub fn compose(&mut self, linear: TextureIndex, primaries: Primaries) -> Result<()> {
        let Some(display) = self.display.as_deref_mut() else {
            return Ok(());
        };
        let id = self.scenes.id();
        let list = self.scenes.output_list()?;
        let Some(mut frame) = display.frame() else {
            return Ok(());
        };
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.output.compose(list, id, &mut frame, linear, primaries);
        Ok(())
    }

    /// Step 6: records the display's frame generation, submits the frame after the
    /// display's slot is free, hands it to the present thread without waiting, and returns
    /// the point its last submit signals, after which all its work has completed.
    pub fn end(mut self) -> Result<TimelinePoint> {
        let zone = orr_gpu::zone!("end");
        let wait = self
            .display
            .as_deref_mut()
            .and_then(Display::frame)
            .and_then(|f| f.wait);
        if let Some(d) = self.display.as_deref_mut() {
            // Compose wrote the backbuffer on the output list, if it was written.
            let list = if self.scenes.has_output_list() {
                self.scenes.output_list()?
            } else {
                self.scenes.list()?
            };
            d.record_frame_generation(list)?;
        }
        let gpu = self.output.device.clone();
        let exact = self.scenes.exact_timing();
        let submits = self.scenes.end_submits(wait.as_slice())?;
        let last = *submits.last().expect("a frame submits");
        for slot in self.recorded.slots.drain(..) {
            gpu.free_image_slot(slot, last);
        }
        if let Some(d) = self.display.as_deref_mut() {
            d.present(&submits, exact)?;
        }
        drop(zone);
        orr_gpu::frame_mark!();
        Ok(last)
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        let recorded = std::mem::take(&mut self.recorded);
        for slot in recorded.slots {
            self.output.device.free_image_slot_after_submitted(slot);
        }
        if self.scenes.ended() {
            return;
        }
        let id = self.scenes.id();
        for scene in &recorded.lit {
            if let Some(lighting) = self.lighting.scenes.get_mut(scene) {
                lighting.lost(id);
            }
        }
        for before in recorded.views.iter().rev() {
            if let Some(state) = self.output.views.get_mut(&before.history) {
                state.lost(id, before);
            }
        }
    }
}

/// What the end of a view's render works on.
struct ViewEnd<'x> {
    view: &'x LitView<'x>,
    ui: Option<&'x mut dyn FnMut(&mut UiPass<'_, '_>)>,
    /// The display-linear image.
    linear: TextureIndex,
    extent: [u32; 2],
    display: &'x ResolvedDisplay,
}

/// The end of a view's render with an image, after its display-linear hook: its UI, compose into
/// its target and a display screenshot.
fn finish_view(
    scenes: &mut orr_scene::Frame<'_>,
    slots: &mut Vec<u32>,
    gpu: &Device,
    kernels: &OutputKernels,
    state: &mut ViewState,
    mut frame: Option<&mut DisplayFrame<'_>>,
    end: ViewEnd<'_>,
) -> Result<()> {
    let ViewEnd {
        view,
        ui,
        linear,
        extent,
        display,
    } = end;
    let _zone = orr_gpu::zone!("finish view");
    let id = scenes.id();
    let delta = scenes.time().delta;
    let (list, arena) = scenes.output_list_and_arena(view.history)?;
    arena.enter(ViewStep::Compose, list);
    let ui = match (frame.as_deref_mut(), ui) {
        (Some(frame), Some(hook)) => {
            let list = scenes.list()?;
            let (index, any_drawn) = paint_ui(list, frame, delta, hook);
            if any_drawn {
                list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
            }
            index
        }
        _ => None,
    };
    let (list, arena) = scenes.output_list_and_arena(view.history)?;
    let store = match (view.target, frame) {
        (ViewTarget::Texture(t), _) => {
            list.discard_after_use(t);
            let slot = gpu.alloc_image_slot()?;
            slots.push(slot);
            gpu.write_storage(slot, t, &orr_gpu::ViewDesc::default())
        }
        (_, Some(frame)) => frame.backbuffer(list),
        _ => StorageImageIndex::NONE,
    };
    let n = state.compose.len() as u64;
    kernels.compose(
        list,
        &mut state.compose[(id % n) as usize],
        &ComposePass {
            source: ComposeSource::Linear(linear, display.primaries()),
            ui: None,
            target: store,
            extent,
            display,
        },
    );
    if let Some(ScreenshotRequest::Display { include_ui }) = view.screenshot {
        kernels.capture(
            list,
            &mut state.output,
            &CapturePass {
                source: ComposeSource::Linear(linear, display.primaries()),
                ui: ui.filter(|_| include_ui),
                extent,
                display,
                frame: id,
            },
        )?;
    }
    arena.enter(ViewStep::After, list);
    Ok(())
}

/// Runs `hook` once per UI layer of `frame`, each inside a [`UI_PASS`] pass with its
/// presented image's index and time offset, and returns the sampled view of the frame's own
/// image's layer when drawn plus whether any layer drew.
fn paint_ui(
    list: &mut CommandList<'_>,
    frame: &mut DisplayFrame<'_>,
    delta: f32,
    hook: &mut dyn FnMut(&mut UiPass<'_, '_>),
) -> (Option<TextureIndex>, bool) {
    let mut index = None;
    let mut any_drawn = false;
    for presented in 0..frame.ui_layers() {
        let time_offset = frame.ui_time_offset(presented, delta);
        let (drawn, ()) = frame.ui_pass(list, presented, time_offset, |pass| {
            pass.cmd.begin_pass(UI_PASS, false);
            let _zone = orr_gpu::zone!("ui hook");
            hook(pass);
            pass.cmd.end_pass();
        });
        any_drawn |= drawn.is_some();
        index = drawn;
    }
    (index, any_drawn)
}
