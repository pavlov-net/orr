//! A view's raster half: what each pixel sees into the visibility buffer, then the material
//! resolve per surface bin into the G-buffer and motion, the final HZB, and the depth target.
//! The visibility buffer comes from the view's camera rays, and the layer tiles from rays too; or
//! from instance and cluster culling over the scene's raster candidate cut and the mesh-shader and
//! software raster, both in two passes around an HZB of the first, with the dielectric and presence
//! clusters drawn into the layer tiles. The opaque hook draws after the rays, or in each pass.

use std::alloc::Layout;
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr_gpu::{
    Allocation, Code, ColorTarget, CommandList, CompareOp, ComputePipeline, DepthAttachment,
    DepthLoad, DepthTarget, Device, DispatchArgs, ExecutionSet, Format, Generated, GpuPtr, Hazards,
    ImageSlots, KernelSet, MemoryKind, MemoryPriority, MeshArgs, MeshPipeline, MeshPipelineDesc,
    PipelineJobs, ROOT_ALIGN, RasterState, Rendering, Sequence, ShaderModule, ShaderStage,
    SpecData, Stage, Stages, StorageImageIndex, StoreOp, Texture, TextureDesc, TextureIndex,
    TextureMemory, TextureUsage, ViewDesc,
};

use crate::arena::{ArenaBuffer, ArenaRequest, ArenaTexture, Span, ViewArena, ViewStep};
use crate::drawn::{OpaqueHook, OpaquePass};
use crate::features::SURFACE_MAY;
use crate::loading::{JobResult, Loading, Urgency};
use crate::memory::UploadWindow;
use crate::pipelines::{Made, PipelineId, Pipelines, Recipe};
pub(crate) use crate::shaders::visibility::GRID_X;
use crate::shaders::{camera, cull, hzb, raster, resolve};
use crate::shares::scene_malloc;
use crate::transparency::ParticleDraws;
use crate::{
    ClusterWork, GBufferGpu, Hzb, RasterGpu, RasterRoot, Result, SceneFeatures, SceneId, SceneRoot,
    ViewConstants, VisibleClusterGpu,
};

/// `RasterGpu.flags` (`visibility.slang`).
const RASTER_OCCLUSION: u32 = 1;

/// `RasterGpu.counts` entries and `RasterGpu.args` offsets (`visibility.slang`).
const COUNTS: u64 = 18;
const COUNT_DRAWS: u64 = 3;
const ARGS: u64 = 9;
const ARGS_WORK: u64 = 0;
const ARGS_SOFTWARE: u64 = 3;
const ARGS_SMOKE: u64 = 6;
/// The lists mesh draws take, in `RasterGpu.draw_args` (`DRAW_*` in `visibility.slang`).
const DRAW_OPAQUE: u32 = 0;
const DRAW_ALPHA: u32 = 1;
const DRAW_COVERAGE: u32 = 2;
const DRAW_PARTICLES: u32 = 3;
const DRAW_LISTS: u32 = 4;

/// The grid of `groups` workgroups or more, in whole rows (`write_grid` in `visibility.slang`).
pub(crate) fn dispatch_grid(groups: u32) -> [u32; 3] {
    [groups.min(GRID_X), groups.div_ceil(GRID_X), 1]
}

/// The grid of enough workgroups of 64 threads along x for `threads`, one or more (`grid_thread` in
/// `visibility.slang`).
pub(crate) fn thread_grid(threads: u32) -> [u32; 3] {
    dispatch_grid(threads.div_ceil(64).max(1))
}

const MAX_HZB_MIPS: u32 = 16;
/// Pixels per side of a resolve tile and of a layer tile (`LAYER_TILE` in `gbuffer.slang`).
const TILE: u32 = 8;

/// How the material resolve runs its bins.
#[derive(Clone, Copy)]
enum Resolve {
    /// One indirect dispatch per bin, empty or not.
    Recorded(PipelineId),
    /// `sequences` writes a sequence per bin with tiles, which one device-generated command
    /// runs on `set`, the resolve pipeline's execution set.
    Generated {
        sequences: PipelineId,
        set: PipelineId,
    },
}

/// The resolve a view's raster runs: one dispatch of its pipeline per bin, or `sequences`
/// writing the device-generated sequences that run its execution set.
#[derive(Clone, Copy)]
pub(crate) enum ResolveRun<'a> {
    Recorded(&'a ComputePipeline),
    Generated {
        sequences: &'a ComputePipeline,
        set: &'a ExecutionSet,
    },
}

impl ResolveRun<'_> {
    /// Preprocess memory one view's resolve over `bins` bins takes from
    /// [`orr_gpu::DeviceArenas`], when it runs as device-generated commands.
    pub(crate) fn preprocess_layout(self, bins: u32) -> Result<Option<Layout>> {
        Ok(match self {
            Self::Recorded(_) => None,
            Self::Generated { set, .. } => Some(set.preprocess_layout(bins)?),
        })
    }
}

/// What a scene may hold that the kernels drawing clusters are made with and without.
const DRAWN_FEATURES: SceneFeatures =
    SceneFeatures(SceneFeatures::ELEMENTS.0 | SceneFeatures::CARDS.0 | SceneFeatures::STRANDS.0);

/// A view's camera ray pipelines.
#[derive(Clone, Copy)]
pub(crate) struct CameraRays<'a> {
    rays: &'a ComputePipeline,
    layers: &'a ComputePipeline,
}

/// How long a compile no view asks for stays queued: one no thread has started is then
/// canceled, and one running finishes.
const MASKED_IDLE: Duration = Duration::from_secs(1);
/// How long a pipeline no view asks for is kept: a view that pauses finds it again.
const MASKED_KEEP: Duration = Duration::from_secs(10);

/// A kernel made for one [`SceneFeatures::surface_may`], compiled as a job on the loading side.
struct Masked {
    may: u64,
    /// The hot reload of the kernel's module it compiles from; none for the build's.
    code: Option<Arc<Code>>,
    job: Option<JobResult<Result<Made>>>,
    made: Option<Made>,
    /// When a view last asked for it or ran it.
    seen: Instant,
}

impl Masked {
    /// Keeps what its job made, once the job has finished.
    fn settle(&mut self) {
        let Some(result) = self.job.as_ref().and_then(JobResult::take) else {
            return;
        };
        self.job = None;
        match result {
            Ok(Ok(made)) => self.made = Some(made),
            Ok(Err(e)) => log::warn!("a kernel for {:#x} failed to compile: {e}", self.may),
            Err(message) => log::warn!("a kernel for {:#x} panicked: {message}", self.may),
        }
    }
}

/// The pipelines of one kernel made per [`SceneFeatures::surface_may`], beside the one made for everything.
struct PerMask {
    /// The kernel's module, which they compile from.
    module: &'static ShaderModule,
    entry: &'static str,
    /// Each in an execution set of its own.
    set: bool,
    made: Vec<Masked>,
}

impl PerMask {
    fn new(module: &'static ShaderModule, entry: &'static str, set: bool) -> Self {
        Self {
            module,
            entry,
            set,
            made: Vec::new(),
        }
    }

    /// Asks for the one made for exactly `may`: starts its compile, unless that is everything,
    /// where none has started or its module has reloaded since, as a job behind everything else
    /// on `loading`. Returns whether the view is to wait for it ([`Self::wait`]), as it is with
    /// `wait` and where neither the one made for everything, with `general`, nor another that holds
    /// `may` is ready; its job then goes ahead. Lets go of those no view has asked for or run for a
    /// while.
    fn ask(
        &mut self,
        device: &Device,
        pipelines: &Pipelines,
        loading: &Loading,
        may: u64,
        general: bool,
        wait: bool,
    ) -> bool {
        let now = Instant::now();
        let code = pipelines.code_of(self.module);
        let current = |c: &Option<Arc<Code>>| match (c, &code) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        self.made.retain_mut(|m| {
            m.settle();
            let keep = if m.made.is_some() {
                MASKED_KEEP
            } else {
                MASKED_IDLE
            };
            let running = m.job.as_ref().is_some_and(JobResult::started);
            current(&m.code) && (m.may == may || running || now.duration_since(m.seen) <= keep)
        });
        if may == u64::MAX {
            return false;
        }
        let nearest = self.nearest(may);
        if let Some(i) = nearest {
            self.made[i].seen = now;
        }
        let needed = wait || !general && nearest.is_none();
        let exact = match self.made.iter().position(|m| m.may == may) {
            Some(i) => i,
            None => {
                let bytes = may.to_le_bytes();
                let spec = SpecData {
                    entries: &SURFACE_MAY,
                    bytes: &bytes,
                };
                let recipe = Recipe::compute(self.module, self.entry, spec, self.set);
                let from = code.clone();
                let device = device.clone();
                let job = loading.spawn_result_at(Urgency::Idle, move || {
                    Ok(recipe.create(&device, from.as_deref())?)
                });
                self.made.push(Masked {
                    may,
                    code,
                    job: Some(job),
                    made: None,
                    seen: now,
                });
                self.made.len() - 1
            }
        };
        let m = &mut self.made[exact];
        m.seen = now;
        if needed && let Some(job) = &m.job {
            job.raise(loading, Urgency::Needed);
        }
        needed
    }

    /// Makes the one asked for `may` here, or waits for the thread that is making it.
    fn wait(&mut self, may: u64) {
        if let Some(m) = self.made.iter_mut().find(|m| m.may == may)
            && let Some(job) = &m.job
        {
            job.run();
            m.settle();
        }
    }

    /// Of those ready, the one made for the least that holds `may`; none where only the kernel
    /// made for everything does.
    fn least(&self, may: u64) -> Option<&Made> {
        self.made[self.nearest(may)?].made.as_ref()
    }

    fn nearest(&self, may: u64) -> Option<usize> {
        self.made
            .iter()
            .enumerate()
            .filter(|(_, m)| m.made.is_some() && m.may & may == may)
            .min_by_key(|(_, m)| m.may.count_ones())
            .map(|(i, _)| i)
    }
}

/// The kernels that place and test each cluster they draw.
struct ClusterPipelines {
    opaque: MeshPipeline,
    alpha: MeshPipeline,
    coverage: MeshPipeline,
    software: PipelineId,
}

/// The compute kernels are hot-reloadable [`Pipelines`]; the mesh pipelines are not. The
/// kernels made per mask compile again from their module's latest reload.
pub(crate) struct RasterPipelines {
    clear: PipelineId,
    instances: PipelineId,
    cap: PipelineId,
    clusters: PipelineId,
    producers: PipelineId,
    raster_args: PipelineId,
    particle_args: PipelineId,
    /// The kernels that draw clusters, made for scenes without elements and cards, then for all.
    drawn: [ClusterPipelines; 2],
    classify: PipelineId,
    /// The resolve that may meet everything, which runs any view.
    resolve: Resolve,
    resolves: PerMask,
    /// The camera rays that may meet everything, which any view may trace.
    camera: PipelineId,
    cameras: PerMask,
    layer_rays: PipelineId,
    seed: PipelineId,
    reduce: PipelineId,
    depth: MeshPipeline,
    /// Surface bins: linked surfaces plus `StandardSurface`.
    pub(crate) bins: u32,
}

impl RasterPipelines {
    /// `jobs` makes the mesh pipelines. With `generated` the resolve runs as device-generated
    /// commands; the device must have `Caps::generated_commands`.
    pub(crate) fn new(
        device: &Device,
        kernels: &KernelSet,
        pipelines: &mut Pipelines,
        jobs: &PipelineJobs,
        generated: bool,
    ) -> Result<Self> {
        let module = kernels.module(&raster::MODULE)?;
        let mesh = |mesh: &'static str,
                    pixel: &'static str,
                    may: Option<[u8; 8]>,
                    depth: Option<DepthTarget>| {
            let stages = [(module, mesh, Stage::Mesh), (module, pixel, Stage::Pixel)];
            jobs.mesh(&stages, move |device| {
                let spec = may.as_ref().map_or_else(SpecData::default, |may| SpecData {
                    entries: &SURFACE_MAY,
                    bytes: may,
                });
                let desc = MeshPipelineDesc {
                    task: None,
                    mesh: ShaderStage::new(device, module, mesh, spec)?,
                    pixel: Some(ShaderStage::new(device, module, pixel, spec)?),
                    colors: &[] as &[ColorTarget],
                    depth,
                    raster: RasterState::default(),
                    samples: 1,
                };
                device.create_mesh_pipeline(&desc, mesh)
            })
        };
        let none = SpecData::default;
        let all = u64::MAX.to_le_bytes();
        let everything = SpecData {
            entries: &SURFACE_MAY,
            bytes: &all,
        };
        let resolve = if generated {
            Resolve::Generated {
                sequences: pipelines.create(
                    device,
                    kernels,
                    &resolve::MODULE,
                    "sequences",
                    none(),
                )?,
                set: pipelines.create_general(
                    device,
                    kernels,
                    &resolve::MODULE,
                    "resolve",
                    everything,
                    true,
                )?,
            }
        } else {
            Resolve::Recorded(pipelines.create_general(
                device,
                kernels,
                &resolve::MODULE,
                "resolve",
                everything,
                false,
            )?)
        };
        let camera = pipelines.create_general(
            device,
            kernels,
            &camera::MODULE,
            "camera_rays",
            everything,
            false,
        )?;
        let mut drawn = |without: SceneFeatures| -> Result<ClusterPipelines> {
            let may = without.ruled_out();
            let spec = SpecData {
                entries: &SURFACE_MAY,
                bytes: &may,
            };
            Ok(ClusterPipelines {
                opaque: mesh("cluster_mesh", "opaque_pixel", Some(may), None)?,
                alpha: mesh("cluster_mesh", "alpha_pixel", Some(may), None)?,
                coverage: mesh("coverage_mesh", "coverage_pixel", Some(may), None)?,
                software: pipelines.create(device, kernels, &raster::MODULE, "software", spec)?,
            })
        };
        let drawn = [drawn(DRAWN_FEATURES)?, drawn(SceneFeatures::NONE)?];
        let mut compute = |own, entry| pipelines.create(device, kernels, own, entry, none());
        Ok(Self {
            clear: compute(&cull::MODULE, "clear")?,
            instances: compute(&cull::MODULE, "instances")?,
            cap: compute(&cull::MODULE, "cap")?,
            clusters: compute(&cull::MODULE, "clusters")?,
            producers: compute(&cull::MODULE, "producers")?,
            raster_args: compute(&cull::MODULE, "raster_args")?,
            particle_args: compute(&cull::MODULE, "particle_args")?,
            drawn,
            classify: compute(&resolve::MODULE, "classify")?,
            resolve,
            resolves: PerMask::new(kernels.module(&resolve::MODULE)?, "resolve", generated),
            camera,
            cameras: PerMask::new(kernels.module(&camera::MODULE)?, "camera_rays", false),
            layer_rays: compute(&camera::MODULE, "layer_rays")?,
            seed: compute(&hzb::MODULE, "seed")?,
            reduce: compute(&hzb::MODULE, "reduce")?,
            depth: mesh(
                "fullscreen",
                "depth",
                None,
                Some(DepthTarget {
                    format: Format::D32Float,
                    compare: CompareOp::Always,
                    write: true,
                }),
            )?,
            bins: kernels.surfaces + 1,
        })
    }

    /// Asks for the resolve, and with `traced` the camera rays, made for exactly `may`
    /// ([`PerMask::ask`]). Waits for them with `wait`, and where neither the general one nor
    /// another that holds `may` is ready: the exact one compiles sooner than the general.
    pub(crate) fn ask(
        &mut self,
        device: &Device,
        pipelines: &Pipelines,
        loading: &Loading,
        may: u64,
        traced: bool,
        wait: bool,
    ) {
        let resolve_made = match self.resolve {
            Resolve::Recorded(p) => pipelines.get(p).is_made(),
            Resolve::Generated { set, .. } => pipelines.set(set).is_made(),
        };
        let ask =
            |kernel: &mut PerMask, made| kernel.ask(device, pipelines, loading, may, made, wait);
        // Both are asked for before either is waited for, so that a worker takes one.
        let resolve = ask(&mut self.resolves, resolve_made);
        let camera = traced && ask(&mut self.cameras, pipelines.get(self.camera).is_made());
        if resolve {
            self.resolves.wait(may);
        }
        if camera {
            self.cameras.wait(may);
        }
    }

    /// The resolve made for scenes whose surfaces and hits may meet `may`
    /// ([`SceneFeatures::surface_may`]), or that comes nearest it.
    pub(crate) fn resolve_run<'a>(&'a self, pipelines: &'a Pipelines, may: u64) -> ResolveRun<'a> {
        match (self.resolve, self.resolves.least(may)) {
            (Resolve::Recorded(general), None) => ResolveRun::Recorded(pipelines.get(general)),
            (Resolve::Generated { sequences, set }, None) => ResolveRun::Generated {
                sequences: pipelines.get(sequences),
                set: pipelines.set(set),
            },
            (Resolve::Recorded(_), Some(Made::Pipeline(p))) => ResolveRun::Recorded(p),
            (Resolve::Generated { sequences, .. }, Some(Made::Set(set))) => ResolveRun::Generated {
                sequences: pipelines.get(sequences),
                set,
            },
            _ => unreachable!("a resolve made per mask is made as the general one is"),
        }
    }

    /// The camera ray pipelines, as [`Self::resolve_run`] picks the resolve.
    pub(crate) fn camera_rays<'a>(&'a self, pipelines: &'a Pipelines, may: u64) -> CameraRays<'a> {
        CameraRays {
            rays: match self.cameras.least(may) {
                Some(Made::Pipeline(p)) => p,
                _ => pipelines.get(self.camera),
            },
            layers: pipelines.get(self.layer_rays),
        }
    }
}

/// A per-view texture kept between frames, with a sampled view and, unless it is the depth
/// target, storage views of each mip.
pub(crate) struct Target {
    pub(crate) texture: Arc<Texture>,
    pub(crate) sampled: TextureIndex,
    storage: Vec<StorageImageIndex>,
    _slots: ImageSlots,
}

impl Target {
    fn new(device: &Device, desc: &TextureDesc, name: &str) -> Result<Self> {
        let texture = device.create_texture(desc, TextureMemory::Dedicated, name)?;
        let mut slots = ImageSlots::new(device);
        let sampled = slots.sampled(&texture, &ViewDesc::default())?;
        let mut storage = Vec::new();
        if desc.usage.contains(TextureUsage::STORAGE) {
            for mip in 0..desc.mips {
                let view = ViewDesc {
                    base_mip: mip,
                    mips: 1,
                    ..ViewDesc::default()
                };
                storage.push(slots.storage(&texture, &view)?);
            }
        }
        Ok(Self {
            texture: Arc::new(texture),
            sampled,
            storage,
            _slots: slots,
        })
    }

    fn d2(device: &Device, format: Format, extent: [u32; 2], name: &str) -> Result<Self> {
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        Self::new(
            device,
            &TextureDesc::d2(format, extent[0], extent[1], usage),
            name,
        )
    }
}

/// The G-buffer's textures, the extended targets only while a material needs them.
type GBufferTextures = (
    Arc<Texture>,
    Arc<Texture>,
    Option<Arc<Texture>>,
    Option<Arc<Texture>>,
);

/// Sizes of a view's raster targets past its lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TargetSizes {
    pub(crate) extent: [u32; 2],
    pub(crate) extended: bool,
    pub(crate) bins: u32,
}

/// Capacities of a view's cluster lists, which follow what its frames want.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ListSizes {
    /// Visible clusters.
    pub(crate) visible_clusters: u32,
    /// Those the raster lists name, the entries of each list: the ones past a traced view's
    /// pixels', else all.
    pub(crate) listed: u32,
    /// Work the first culling pass leaves to the second.
    pub(crate) work: u32,
}

/// A view's cluster lists, each in memory of its own, so that a change of capacity leaves the
/// view's other targets as they are. The lists a frame's visible clusters size and the work
/// list are sized apart: a change of one keeps the other's memory.
pub(crate) struct ViewLists {
    visible: VisibleLists,
    work: Allocation<ClusterWork>,
    work_capacity: u32,
}

/// The lists that hold an entry per visible cluster, and the draws over them.
struct VisibleLists {
    capacity: u32,
    listed: u32,
    /// Mesh draws over each list they take, and the entries one covers at most.
    draws: u32,
    draw_groups: u32,
    clusters: Allocation<VisibleClusterGpu>,
    opaque: Allocation<u32>,
    alpha: Allocation<u32>,
    software: Allocation<u32>,
    particles: Allocation<u32>,
    coverage: Allocation<u32>,
    smoke: Allocation<u32>,
    /// Per `DRAW_*` list, its draws' workgroups.
    draw_args: Allocation<MeshArgs>,
}

const LIST_MEMORY: (MemoryKind, MemoryPriority) = (MemoryKind::DeviceLocal, MemoryPriority::High);

impl VisibleLists {
    fn new(device: &Device, capacity: u32, listed: u32) -> Result<Self> {
        let (dl, high) = LIST_MEMORY;
        let visible = u64::from(capacity.max(1));
        let entries = u64::from(listed.max(1));
        let list = |name| device.gpu_malloc_with_priority::<u32>(dl, high, entries, name);
        // A grid fills whole rows, so a draw covers whole rows within the device's limit.
        let rows = device.caps().limits.max_mesh_draw_groups / GRID_X;
        let draw_groups = rows * GRID_X;
        let draws = listed.div_ceil(draw_groups).max(1);
        Ok(Self {
            capacity,
            listed,
            draws,
            draw_groups,
            clusters: device.gpu_malloc_with_priority(dl, high, visible, "visible clusters")?,
            opaque: list("opaque clusters")?,
            alpha: list("alpha clusters")?,
            software: list("software clusters")?,
            particles: list("particle clusters")?,
            coverage: list("coverage clusters")?,
            smoke: list("smoke clusters")?,
            draw_args: device.gpu_malloc_with_priority(
                dl,
                high,
                u64::from(DRAW_LISTS * draws),
                "cluster draw args",
            )?,
        })
    }
}

/// Room for `capacity` items of clusters to draw.
pub(crate) fn work_list(
    device: &Device,
    capacity: u32,
    name: &str,
) -> Result<Allocation<ClusterWork>> {
    let (dl, high) = LIST_MEMORY;
    Ok(device.gpu_malloc_with_priority(dl, high, u64::from(capacity.max(1)), name)?)
}

impl ViewLists {
    pub(crate) fn new(device: &Device, sizes: ListSizes) -> Result<Self> {
        Ok(Self {
            visible: VisibleLists::new(device, sizes.visible_clusters, sizes.listed)?,
            work: work_list(device, sizes.work, "cluster work")?,
            work_capacity: sizes.work,
        })
    }

    pub(crate) fn sizes(&self) -> ListSizes {
        ListSizes {
            visible_clusters: self.visible.capacity,
            listed: self.visible.listed,
            work: self.work_capacity,
        }
    }

    /// Takes the capacities of `sizes`, replacing only the lists whose capacity changes; the
    /// frames in flight keep the replaced ones. A list that finds no memory stays as it is,
    /// with the error, beside the lists that took theirs.
    pub(crate) fn resize(&mut self, device: &Device, sizes: ListSizes) -> Result<()> {
        if sizes.work != self.work_capacity {
            self.work = work_list(device, sizes.work, "cluster work")?;
            self.work_capacity = sizes.work;
        }
        if (sizes.visible_clusters, sizes.listed) != (self.visible.capacity, self.visible.listed) {
            self.visible = VisibleLists::new(device, sizes.visible_clusters, sizes.listed)?;
        }
        Ok(())
    }

    /// The workgroups of draw `i` over list `list` (`DRAW_*`).
    fn draw_args(&self, list: u32, i: u32) -> GpuPtr<MeshArgs> {
        let v = &self.visible;
        v.draw_args.gpu().offset(u64::from(list * v.draws + i))
    }
}

/// Arena names of the raster's transient targets.
const VISIBILITY: &str = "visibility buffer";
const ORIGINS: &str = "origin words";
const LAYER_TILES: &str = "layer tiles";
const BIN_ARGS: &str = "bin args";
const BIN_TILES: &str = "bin tiles";
const BIN_SEQUENCES: &str = "bin sequences";
const DEPTH_VALUES: &str = "resolved depth";
const GBUF_A: &str = "gbuf_a";
const GBUF_B: &str = "gbuf_b";
const GBUF_X: &str = "gbuf_x";
const GBUF_Y: &str = "gbuf_y";
const OVERLAY: &str = "transparency overlay";
/// The arena name of the R16F target a view's raster half writes
/// [`GBufferGpu::depth_change`] to where the view asks for it.
pub const DEPTH_CHANGE: &str = "depth change";
const TURNS: &str = "turns";
const TURNING: &str = "turning pixels";

/// The targets a view that renders at `extent` asks for beside its own for its raster half to write
/// [`GBufferGpu::turns`] and [`GBufferGpu::turning`], which motion blur reads.
pub fn turn_requests(extent: [u32; 2]) -> [ArenaRequest; 2] {
    let span = Span::new(ViewStep::Raster, ViewStep::Exposure);
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let turns = TextureDesc::d2(Format::Rgba32Uint, extent[0], extent[1], usage);
    let pixels = u64::from(extent[0]) * u64::from(extent[1]);
    [
        ArenaRequest::texture(TURNS, turns, span),
        ArenaRequest::buffer(TURNING, 4 * (1 + pixels.div_ceil(32)), span),
    ]
}

/// Whether `requests` hold [`turn_requests`].
pub(crate) fn asks_for_turns(requests: &[ArenaRequest]) -> bool {
    requests.iter().any(|r| r.name() == TURNS)
}

/// The sampled view of [`GBufferGpu::turns`] in a view's `arena`, where it was asked for.
pub fn turns_index(arena: &ViewArena) -> TextureIndex {
    arena
        .texture(TURNS)
        .map_or(TextureIndex::NONE, ArenaTexture::sampled)
}

/// Raster's bins and the depth it resolves, which only the raster half reads.
const CULL: Span = Span::new(ViewStep::Raster, ViewStep::Raster);
/// The G-buffer and what `load_gsurface` and the transparency point read beside it.
const GBUFFER: Span = Span::new(ViewStep::Raster, ViewStep::Transparency);
/// Ray reconstruction may composite the overlay itself, and the exposure meter then reads where it is
/// empty.
const OVERLAY_SPAN: Span = Span::new(ViewStep::Transparency, ViewStep::Exposure);

/// The raster's targets in the view's arena, taken at one layout.
struct Transient {
    generation: u64,
    visibility: ArenaBuffer,
    origins: ArenaBuffer,
    layer_tiles: ArenaBuffer,
    bin_args: ArenaBuffer,
    bin_tiles: ArenaBuffer,
    bin_sequences: ArenaBuffer,
    depth_values: ArenaBuffer,
    a: ArenaTexture,
    b: ArenaTexture,
    x: Option<ArenaTexture>,
    y: Option<ArenaTexture>,
    overlay: ArenaTexture,
    depth_change: Option<ArenaTexture>,
    turns: Option<ArenaTexture>,
    turning: Option<ArenaBuffer>,
}

impl Transient {
    fn take(arena: &ViewArena) -> Self {
        let buffer = |name| arena.buffer(name).expect("raster target").clone();
        let texture = |name| arena.texture(name).cloned();
        Self {
            generation: arena.generation(),
            visibility: buffer(VISIBILITY),
            origins: buffer(ORIGINS),
            layer_tiles: buffer(LAYER_TILES),
            bin_args: buffer(BIN_ARGS),
            bin_tiles: buffer(BIN_TILES),
            bin_sequences: buffer(BIN_SEQUENCES),
            depth_values: buffer(DEPTH_VALUES),
            a: texture(GBUF_A).expect("raster target"),
            b: texture(GBUF_B).expect("raster target"),
            x: texture(GBUF_X),
            y: texture(GBUF_Y),
            overlay: texture(OVERLAY).expect("raster target"),
            depth_change: texture(DEPTH_CHANGE),
            turns: texture(TURNS),
            turning: arena.buffer(TURNING).cloned(),
        }
    }
}

/// One view history's raster targets, kept while its extent and sizes hold: the ones read
/// after the view's render or by its next frame, and the transient ones of its arena.
pub(crate) struct ViewTargets {
    pub(crate) sizes: TargetSizes,
    /// Per instance slot of the scene drawn, written by every render that draws one before it is
    /// read; none until a render does.
    slot_visibility: Option<Allocation<u32>>,
    slots: u32,
    /// The slot visibility a render of this frame may read, replaced by a larger one.
    replaced: Vec<(u64, Allocation<u32>)>,
    /// Workgroup args (`ARGS`), then counts.
    args: Allocation<u32>,
    pub(crate) depth: Target,
    pub(crate) motion: Target,
    pub(crate) hzb: Target,
    transient: Transient,
    /// The scene and output extent the HZB holds the last render of.
    pub(crate) hzb_view: Option<(SceneId, [u32; 2])>,
}

fn tiles(extent: [u32; 2]) -> [u32; 2] {
    [extent[0].div_ceil(TILE), extent[1].div_ceil(TILE)]
}

fn hzb_mips(extent: [u32; 2]) -> u32 {
    extent[0]
        .max(extent[1])
        .max(1)
        .bit_width()
        .min(MAX_HZB_MIPS)
}

impl ViewTargets {
    /// The transient targets the raster half takes from the view's arena.
    pub(crate) fn requests(s: &TargetSizes) -> Vec<ArenaRequest> {
        let [w, h] = s.extent;
        let pixels = u64::from(w) * u64::from(h);
        let [tx, ty] = tiles(s.extent);
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let d2 = |format| TextureDesc::d2(format, w, h, usage);
        let mut r = vec![
            ArenaRequest::buffer(VISIBILITY, 8 * pixels, GBUFFER),
            ArenaRequest::buffer(ORIGINS, 4 * pixels, GBUFFER),
            // Then the word marking every tile.
            ArenaRequest::buffer(
                LAYER_TILES,
                4 * (u64::from(tx) * u64::from(ty) + 1),
                GBUFFER,
            ),
            ArenaRequest::texture(GBUF_A, d2(Format::Rgba32Uint), GBUFFER),
            ArenaRequest::texture(GBUF_B, d2(Format::Rg32Uint), GBUFFER),
            // Then the sequence count.
            ArenaRequest::buffer(BIN_ARGS, 12 * u64::from(s.bins) + 4, CULL),
            ArenaRequest::buffer(
                BIN_SEQUENCES,
                size_of::<Sequence>() as u64 * u64::from(s.bins),
                CULL,
            ),
            ArenaRequest::buffer(
                BIN_TILES,
                4 * u64::from(s.bins) * u64::from(tx) * u64::from(ty),
                CULL,
            ),
            ArenaRequest::buffer(DEPTH_VALUES, 4 * pixels, CULL),
            ArenaRequest::texture(
                OVERLAY,
                TextureDesc::d2(
                    Format::Rgba16Float,
                    w,
                    h,
                    TextureUsage::SAMPLED | TextureUsage::COLOR,
                ),
                OVERLAY_SPAN,
            ),
        ];
        if s.extended {
            for name in [GBUF_X, GBUF_Y] {
                r.push(ArenaRequest::texture(name, d2(Format::Rgba32Uint), GBUFFER));
            }
        }
        r
    }

    /// New targets beside the transient ones of `arena`, which [`Self::requests`] laid out;
    /// discarded into `list` so their first use sees `GENERAL`.
    pub(crate) fn new(
        device: &Device,
        s: TargetSizes,
        arena: &ViewArena,
        list: &mut CommandList<'_>,
    ) -> Result<Self> {
        let [w, h] = s.extent;
        let dl = MemoryKind::DeviceLocal;
        let depth = Target::new(
            device,
            &TextureDesc::d2(
                Format::D32Float,
                w,
                h,
                TextureUsage::DEPTH | TextureUsage::SAMPLED,
            ),
            "depth",
        )?;
        let hzb = Target::new(
            device,
            &TextureDesc {
                mips: hzb_mips(s.extent),
                ..TextureDesc::d2(
                    Format::R32Float,
                    w,
                    h,
                    TextureUsage::SAMPLED | TextureUsage::STORAGE,
                )
            },
            "hzb",
        )?;
        let t = Self {
            sizes: s,
            slot_visibility: None,
            slots: 0,
            replaced: Vec::new(),
            args: device.gpu_malloc(dl, ARGS + COUNTS, "raster args")?,
            depth,
            motion: Target::d2(device, Format::Rg16Float, s.extent, "motion")?,
            hzb,
            transient: Transient::take(arena),
            hzb_view: None,
        };
        for target in [&t.depth, &t.motion, &t.hzb] {
            list.discard(&target.texture);
        }
        Ok(t)
    }

    /// Gives the slot visibility room for the `slots` instance slots `frame` draws next, 0 for a
    /// render that draws none.
    pub(crate) fn follow_slots(&mut self, device: &Device, slots: u32, frame: u64) -> Result<()> {
        // The lists of the frames before are submitted, so their memory outlives them.
        self.replaced.retain(|&(replaced, _)| replaced == frame);
        if slots > self.slots {
            let n = u64::from(slots);
            let new = scene_malloc(device, MemoryPriority::Normal, n, "slot visibility")?;
            let old = self.slot_visibility.replace(new);
            self.replaced.extend(old.map(|old| (frame, old)));
            self.slots = slots;
        }
        Ok(())
    }

    /// Takes the transient targets again after `arena` was laid out anew.
    pub(crate) fn bind(&mut self, arena: &ViewArena) {
        if self.transient.generation != arena.generation() {
            self.transient = Transient::take(arena);
        }
    }

    /// The G-buffer as kernels read it, of a view that traces its camera rays where `traced`.
    pub(crate) fn gbuffer(&self, lists: &ViewLists, traced: bool) -> GBufferGpu {
        let t = &self.transient;
        GBufferGpu {
            visibility: t.visibility.gpu(),
            clusters: lists.visible.clusters.gpu(),
            origins: t.origins.gpu(),
            depth: self.depth.sampled,
            a: t.a.sampled(),
            b: t.b.sampled(),
            x: t.x
                .as_ref()
                .map_or(TextureIndex::NONE, ArenaTexture::sampled),
            y: t.y
                .as_ref()
                .map_or(TextureIndex::NONE, ArenaTexture::sampled),
            motion: self.motion.sampled,
            hzb: self.hzb(),
            extent: self.sizes.extent,
            layer_tiles: t.layer_tiles.gpu(),
            traced: u32::from(traced),
            depth_change: t
                .depth_change
                .as_ref()
                .map_or(StorageImageIndex::NONE, |t| t.storage(0)),
            turns: t
                .turns
                .as_ref()
                .map_or(StorageImageIndex::NONE, |t| t.storage(0)),
            _pad: 0,
            turning: t.turning.as_ref().map_or(GpuPtr::NULL, ArenaBuffer::gpu),
        }
    }

    /// The G-buffer's textures: a, b, x and y.
    pub(crate) fn gbuffer_textures(&self) -> GBufferTextures {
        let t = &self.transient;
        let extended = |x: &Option<ArenaTexture>| x.as_ref().map(|x| Arc::clone(x.texture()));
        (
            Arc::clone(t.a.texture()),
            Arc::clone(t.b.texture()),
            extended(&t.x),
            extended(&t.y),
        )
    }

    fn record(
        &self,
        lists: &ViewLists,
        software_pixels: f32,
        occlusion: bool,
        slots: u32,
        bin_roots: GpuPtr<RasterRoot>,
        traced: bool,
    ) -> RasterGpu {
        let [tx, ty] = tiles(self.sizes.extent);
        let mut hzb = [StorageImageIndex::NONE; MAX_HZB_MIPS as usize];
        hzb[..self.hzb.storage.len()].copy_from_slice(&self.hzb.storage);
        let t = &self.transient;
        // A traced view's pixels name the first visible clusters, and the lists hold no more than
        // the entries they have room for.
        let own = if traced {
            self.sizes.extent[0] * self.sizes.extent[1]
        } else {
            0
        };
        let visible_capacity = lists.visible.capacity.min(own + lists.visible.listed);
        RasterGpu {
            gbuffer: self.gbuffer(lists, traced),
            candidates: GpuPtr::NULL,
            work: lists.work.gpu(),
            args: self.args.gpu(),
            draw_args: lists.visible.draw_args.gpu().cast(),
            opaque: lists.visible.opaque.gpu(),
            alpha: lists.visible.alpha.gpu(),
            software: lists.visible.software.gpu(),
            particles: lists.visible.particles.gpu(),
            coverage: lists.visible.coverage.gpu(),
            smoke: lists.visible.smoke.gpu(),
            counts: self.counts(),
            slot_visibility: (self.slot_visibility.as_ref()).map_or(GpuPtr::NULL, Allocation::gpu),
            bin_args: t.bin_args.gpu(),
            bin_tiles: t.bin_tiles.gpu(),
            sequences: t.bin_sequences.gpu::<u8>().address().0,
            bin_roots: bin_roots.address().0,
            depth: t.depth_values.gpu(),
            a: t.a.storage(0),
            b: t.b.storage(0),
            x: t.x
                .as_ref()
                .map_or(StorageImageIndex::NONE, |x| x.storage(0)),
            y: t.y
                .as_ref()
                .map_or(StorageImageIndex::NONE, |y| y.storage(0)),
            motion: self.motion.storage[0],
            hzb,
            tiles_x: tx,
            tile_capacity: tx * ty,
            candidate_capacity: 0,
            work_capacity: lists.work_capacity,
            visible_capacity,
            bins: self.sizes.bins,
            software_pixels,
            flags: if occlusion { RASTER_OCCLUSION } else { 0 },
            slots,
            draws: lists.visible.draws,
            draw_groups: lists.visible.draw_groups,
            draw_first: 0,
            _pad: 0,
        }
    }

    /// The HZB as kernels read it.
    pub(crate) fn hzb(&self) -> Hzb {
        Hzb {
            depths: self.hzb.sampled,
            mips: self.hzb.storage.len() as u32,
        }
    }

    /// The transparency point's overlay.
    pub(crate) fn overlay(&self) -> &ArenaTexture {
        &self.transient.overlay
    }

    /// The mesh draws over the particle list: each takes the record of `draws` at its
    /// index, those [`record`] gave.
    pub(crate) fn particle_draws(
        &self,
        lists: &ViewLists,
        draws: &[GpuPtr<RasterGpu>],
    ) -> Vec<ParticleDraws> {
        (0..lists.visible.draws)
            .zip(draws)
            .map(|(i, &raster)| ParticleDraws {
                raster,
                args: lists.draw_args(DRAW_PARTICLES, i),
                count: self.counts().offset(COUNT_DRAWS),
            })
            .collect()
    }

    /// Workgroups of one per visible smoke cluster.
    pub(crate) fn smoke_args(&self) -> GpuPtr<DispatchArgs> {
        self.args.gpu().offset(ARGS_SMOKE).cast()
    }

    /// `RasterGpu.counts` ([`crate::RasterView::counts`]).
    pub(crate) fn counts(&self) -> GpuPtr<u32> {
        self.args.gpu().offset(ARGS)
    }

    /// `bin`'s resolve dispatch args.
    fn bin_args(&self, bin: u32) -> GpuPtr<DispatchArgs> {
        self.transient
            .bin_args
            .gpu::<u32>()
            .offset(3 * u64::from(bin))
            .cast()
    }

    /// The resolve's device-generated sequences, room for one per bin, and their count.
    fn sequences(&self) -> (GpuPtr<Sequence>, GpuPtr<u32>) {
        let t = &self.transient;
        let count = t
            .bin_args
            .gpu::<u32>()
            .offset(3 * u64::from(self.sizes.bins));
        (t.bin_sequences.gpu(), count)
    }
}

/// Bin `bin`'s root among roots [`ROOT_ALIGN`] bytes apart from `roots`.
fn bin_root(roots: GpuPtr<RasterRoot>, bin: u32) -> GpuPtr<RasterRoot> {
    roots
        .cast::<u8>()
        .offset(ROOT_ALIGN * u64::from(bin))
        .cast()
}

/// Records one view's raster half into `list`. With `occlusion` the first pass tests the
/// previous frame's HZB, which the view's previous render left. `resolve` runs the material
/// resolve, and `preprocess` is memory of its [`ResolveRun::preprocess_layout`], when it gives
/// one. `candidates` is the scene's raster candidate cut and the items it holds at most, none for a
/// traced view. `producers` are the entries whose clusters the raster culls, none for a traced view,
/// and `particles` the particle and smoke entries, each with the most clusters it holds. `features`
/// is what the scene may hold. With `rays` the view traces its camera rays, else it rasters;
/// `opaque` draws after them, or in each pass after the lists' draws. Returns the raster record of
/// each mesh draw over a list, the first of which every other pass takes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    device: &Device,
    p: &RasterPipelines,
    pipelines: &Pipelines,
    resolve: ResolveRun<'_>,
    window: &UploadWindow,
    list: &mut CommandList<'_>,
    targets: &ViewTargets,
    lists: &ViewLists,
    scene: GpuPtr<SceneRoot>,
    slots: u32,
    awake: GpuPtr<DispatchArgs>,
    candidates: (GpuPtr<ClusterWork>, u32),
    producers: &[(u32, u32)],
    particles: &[(u32, u32)],
    features: SceneFeatures,
    view: GpuPtr<ViewConstants>,
    software_pixels: f32,
    occlusion: bool,
    preprocess: Option<GpuPtr<u8>>,
    mut opaque: Option<&mut OpaqueHook<'_>>,
    rays: Option<CameraRays<'_>>,
) -> Result<Vec<GpuPtr<RasterGpu>>> {
    let s = targets.sizes;
    let drawn = &p.drawn[usize::from(features.0 & DRAWN_FEATURES.0 != 0)];
    let (raster, record) = window.slice::<RasterGpu>(device, 1)?;
    let root_of = |value| RasterRoot {
        scene,
        view,
        raster,
        value,
        _pad: 0,
    };
    // The bins' roots; bin 0's is also the root of every pass with value 0.
    let roots = window.put_roots(device, s.bins, root_of)?;
    record[0] = RasterGpu {
        candidates: candidates.0,
        candidate_capacity: candidates.1,
        ..targets.record(
            lists,
            software_pixels,
            occlusion,
            slots,
            roots,
            rays.is_some(),
        )
    };
    let first = record[0];
    let hook = opaque.is_some();
    let mut draws = vec![raster];
    for i in 1..lists.visible.draws {
        let (at, r) = window.slice::<RasterGpu>(device, 1)?;
        r[0] = RasterGpu {
            draw_first: i * lists.visible.draw_groups,
            ..first
        };
        draws.push(at);
    }
    // Per draw over a list, the roots of its opaque or coverage draw and of its alpha draw.
    let draw_roots = draws
        .iter()
        .map(|&raster| {
            let at = |value| RasterRoot {
                raster,
                ..root_of(value)
            };
            Ok([
                window.put_root(device, &at(0))?,
                window.put_root(device, &at(1))?,
            ])
        })
        .collect::<Result<Vec<_>>>()?;
    let root = |value| window.put_root(device, &root_of(value));
    let r0 = roots;
    let r1 = root(1)?;
    let pixels = s.extent[0] * s.extent[1];
    let [tx, ty] = tiles(s.extent);
    let args = targets.args.gpu();
    let grid = |at: u64| args.offset(at).cast::<DispatchArgs>();
    let one = targets.counts().offset(COUNT_DRAWS);
    let rendering = Rendering {
        extent: s.extent,
        colors: &[],
        depth: None,
    };

    let raster_stages = Stages::TASK | Stages::MESH | Stages::PIXEL;
    let culled = |list: &mut CommandList<'_>, pass: GpuPtr<RasterRoot>| {
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(pipelines.get(p.cap), pass, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        list.dispatch_indirect(pipelines.get(p.clusters), pass, grid(ARGS_WORK));
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(pipelines.get(p.raster_args), pass, [1, 1, 1]);
        list.barrier(
            Stages::COMPUTE,
            raster_stages | Stages::COMPUTE,
            Hazards::DRAW_ARGUMENTS,
        );
    };
    let cleared = pixels
        .max(3 * s.bins + 1)
        .max(COUNTS as u32)
        .max(tx * ty + 1);
    let cull_producers = |list: &mut CommandList<'_>, entries: &[(u32, u32)]| {
        for &(entry, clusters) in entries {
            // Threads past the entry's clusters find none.
            let groups = thread_grid(clusters);
            list.dispatch(pipelines.get(p.producers), root(entry)?, groups);
        }
        Ok::<_, crate::Error>(())
    };
    // The hook's draws, inside rendering.
    let mut hooked = |list: &mut CommandList<'_>, second: bool| {
        if let Some(hook) = opaque.as_mut() {
            hook(&mut OpaquePass {
                cmd: list,
                extent: s.extent,
                view,
                scene,
                raster,
                second,
                device,
                window,
            });
        }
    };
    if let Some(rays) = rays {
        list.begin_pass("camera rays", false);
        list.dispatch(pipelines.get(p.clear), r0, thread_grid(cleared));
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(rays.rays, r0, [tx, ty, 1]);
        list.end_pass();
        // The hook draws as in a raster's two passes, the second against an HZB that holds what the
        // rays hit too.
        if hook {
            list.barrier(
                Stages::COMPUTE,
                raster_stages | Stages::COMPUTE,
                Hazards::empty(),
            );
            let mut draw = |list: &mut CommandList<'_>, second: bool| {
                list.begin_rendering(&rendering);
                hooked(list, second);
                list.end_rendering();
            };
            list.begin_pass("opaque hook", false);
            draw(list, false);
            if occlusion {
                list.barrier(raster_stages, Stages::COMPUTE, Hazards::empty());
                reduce_hzb(list, pipelines, p, targets, &root, Some(r0))?;
                list.barrier(
                    raster_stages | Stages::COMPUTE,
                    raster_stages,
                    Hazards::empty(),
                );
                draw(list, true);
            }
            list.end_pass();
        }
        list.barrier(
            raster_stages | Stages::COMPUTE,
            Stages::COMPUTE,
            Hazards::empty(),
        );
        if features.contains(SceneFeatures::LAYERS) {
            list.begin_pass("layer tiles", false);
            list.dispatch(rays.layers, r0, [tx, ty, 1]);
            list.end_pass();
        }
    } else {
        list.begin_pass("cull", false);
        list.dispatch(pipelines.get(p.clear), r0, thread_grid(cleared));
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch_indirect(pipelines.get(p.instances), r0, awake);
        cull_producers(list, producers)?;
        culled(list, r0);
        list.end_pass();

        // The software dispatch and the hardware draws share no barrier, so they overlap; all
        // write the visibility buffer by atomic max.
        let mut draw = |list: &mut CommandList<'_>, second: bool| {
            list.dispatch_indirect(pipelines.get(drawn.software), r0, grid(ARGS_SOFTWARE));
            list.begin_rendering(&rendering);
            for (i, [opaque, alpha]) in (0..).zip(&draw_roots) {
                let (o, a) = (
                    lists.draw_args(DRAW_OPAQUE, i),
                    lists.draw_args(DRAW_ALPHA, i),
                );
                list.draw_mesh_tasks_indirect_count(&drawn.opaque, *opaque, o, one, 1);
                list.draw_mesh_tasks_indirect_count(&drawn.alpha, *alpha, a, one, 1);
            }
            hooked(list, second);
            list.end_rendering();
            list.barrier(
                raster_stages | Stages::COMPUTE,
                Stages::COMPUTE,
                Hazards::empty(),
            );
        };
        list.begin_pass("raster", false);
        draw(list, false);
        list.end_pass();

        // The second pass: what the first found occluded, against an HZB of what it drew.
        if occlusion {
            list.begin_pass("occlusion", false);
            reduce_hzb(list, pipelines, p, targets, &root, Some(r0))?;
            list.dispatch_indirect(pipelines.get(p.instances), r1, awake);
            culled(list, r1);
            draw(list, true);
            list.end_pass();
        }

        // Dielectric and presence clusters against the final visibility buffer.
        list.begin_pass("layer tiles", false);
        list.barrier(
            raster_stages | Stages::COMPUTE,
            raster_stages,
            Hazards::DRAW_ARGUMENTS,
        );
        list.begin_rendering(&rendering);
        for (i, [coverage, _]) in (0..).zip(&draw_roots) {
            let args = lists.draw_args(DRAW_COVERAGE, i);
            list.draw_mesh_tasks_indirect_count(&drawn.coverage, *coverage, args, one, 1);
        }
        list.end_rendering();
        list.end_pass();
        list.barrier(raster_stages, Stages::COMPUTE, Hazards::empty());
    }

    list.begin_pass("resolve", false);
    list.dispatch(pipelines.get(p.classify), r0, dispatch_grid(tx * ty));
    match resolve {
        ResolveRun::Recorded(resolve) => {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
            for bin in 0..s.bins {
                let args = targets.bin_args(bin);
                list.dispatch_indirect(resolve, bin_root(roots, bin), args);
            }
        }
        ResolveRun::Generated { sequences, set } => {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch(sequences, r0, [s.bins.div_ceil(64), 1, 1]);
            list.barrier(
                Stages::COMPUTE,
                Stages::PREPROCESS | Stages::COMPUTE,
                Hazards::DRAW_ARGUMENTS,
            );
            let (sequences, count) = targets.sequences();
            let g = Generated {
                set,
                sequences,
                count,
                max: s.bins,
                preprocess: preprocess.expect("preprocess memory for the generated resolve"),
            };
            list.execute_generated(&g, false);
        }
    }
    list.end_pass();
    list.barrier(
        Stages::COMPUTE,
        Stages::COMPUTE | Stages::PIXEL,
        Hazards::empty(),
    );

    list.begin_pass("hzb", false);
    reduce_hzb(list, pipelines, p, targets, &root, None)?;
    // The copies the rays may have met, against what they hit.
    if rays.is_some() {
        let seen = root(cull::SEEN_PASS)?;
        list.dispatch_indirect(pipelines.get(p.instances), seen, awake);
    }
    cull_producers(list, particles)?;
    list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    list.dispatch(pipelines.get(p.particle_args), r0, [1, 1, 1]);
    list.end_pass();

    list.begin_pass("depth", false);
    list.begin_rendering(&Rendering {
        extent: s.extent,
        colors: &[],
        depth: Some(DepthAttachment {
            texture: &targets.depth.texture,
            load: DepthLoad::Discard,
            store: StoreOp::Store,
        }),
    });
    list.draw_mesh_tasks(&p.depth, r0, [1, 1, 1]);
    list.end_rendering();
    list.end_pass();
    list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
    Ok(draws)
}

/// Builds the HZB's mips from mip 0, after `seed` writes mip 0 from the visibility buffer
/// when given.
fn reduce_hzb(
    list: &mut CommandList<'_>,
    pipelines: &Pipelines,
    p: &RasterPipelines,
    targets: &ViewTargets,
    root: &dyn Fn(u32) -> Result<GpuPtr<RasterRoot>>,
    seed: Option<GpuPtr<RasterRoot>>,
) -> Result<()> {
    let [w, h] = targets.sizes.extent;
    if let Some(r) = seed {
        list.dispatch(pipelines.get(p.seed), r, [w.div_ceil(8), h.div_ceil(8), 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    }
    for mip in 1..targets.hzb.storage.len() as u32 {
        let size = [(w >> mip).max(1), (h >> mip).max(1)];
        list.dispatch(
            pipelines.get(p.reduce),
            root(mip)?,
            [size[0].div_ceil(8), size[1].div_ceil(8), 1],
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    }
    Ok(())
}
