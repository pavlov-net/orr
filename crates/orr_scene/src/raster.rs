//! A view's raster half: instance and cluster culling over the scene's raster candidate
//! cut, the mesh-shader and software raster into the visibility buffer, both in two passes
//! around an HZB of the first, the opaque hook's draws in each, the dielectric and presence
//! clusters into the layer tiles, the material resolve per surface bin into the G-buffer and
//! motion, the final HZB, and the depth target.

use std::alloc::Layout;
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr_gpu::{
    Allocation, Code, ColorTarget, CommandList, CompareOp, ComputePipeline, DepthAttachment,
    DepthLoad, DepthTarget, Device, DispatchArgs, ExecutionSet, Format, Generated, GpuPtr, Hazards,
    KernelSet, MemoryKind, MemoryPriority, MeshArgs, MeshPipeline, MeshPipelineDesc, ROOT_ALIGN,
    RasterState, Rendering, Sequence, ShaderModule, ShaderStage, SpecData, Stages,
    StorageImageIndex, StoreOp, Texture, TextureDesc, TextureIndex, TextureMemory, TextureUsage,
    ViewDesc,
};

use crate::arena::{ArenaBuffer, ArenaRequest, ArenaTexture, Span, ViewArena, ViewStep};
use crate::drawn::{OpaqueHook, OpaquePass};
use crate::features::SURFACE_MAY;
use crate::loading::{JobResult, Loading, Urgency};
use crate::memory::UploadWindow;
use crate::pipelines::{Made, PipelineId, Pipelines, Recipe};
use crate::shaders::{cull, hzb, raster, resolve};
use crate::transparency::ParticleDraws;
use crate::{
    ClusterWork, GBufferGpu, Hzb, RasterGpu, RasterRoot, Result, SceneFeatures, SceneId, SceneRoot,
    ViewConstants, VisibleCluster,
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
/// Workgroups per row of a workgroup grid (`GRID_X` in `visibility.slang`).
pub(crate) const GRID_X: u32 = 65535;

/// The grid of `groups` workgroups or more, in whole rows (`write_grid` in `visibility.slang`).
pub(crate) fn dispatch_grid(groups: u32) -> [u32; 3] {
    [groups.min(GRID_X), groups.div_ceil(GRID_X), 1]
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
    pub(crate) fn preprocess_layout(self, bins: u32) -> Option<Layout> {
        match self {
            Self::Recorded(_) => None,
            Self::Generated { set, .. } => Some(set.preprocess_layout(bins)),
        }
    }
}

/// Which of [`RasterPipelines`]' resolves a view runs: the one made for everything, or one of
/// those made per mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResolveChoice {
    General,
    Masked(usize),
}

/// What a scene may hold that the kernels drawing clusters are made with and without.
const DRAWN_FEATURES: SceneFeatures =
    SceneFeatures(SceneFeatures::ELEMENTS.0 | SceneFeatures::CARDS.0 | SceneFeatures::STRANDS.0);

/// How long a compile no view asks for stays queued: one no thread has started is then
/// canceled, and one running finishes.
const RESOLVE_IDLE: Duration = Duration::from_secs(1);
/// How long a resolve no view asks for is kept: a view that pauses finds it again.
const RESOLVE_KEEP: Duration = Duration::from_secs(10);

/// The material resolve made for one value of `path_may2`, compiled as a job on the loading
/// side.
struct MaskedResolve {
    may2: u32,
    /// The hot reload of the resolve's module it compiles from; none for the build's.
    code: Option<Arc<Code>>,
    job: Option<JobResult<Result<Made>>>,
    made: Option<Made>,
    /// When a view last asked for it or ran it.
    seen: Instant,
}

impl MaskedResolve {
    /// Keeps what its job made, once the job has finished.
    fn settle(&mut self) {
        let Some(result) = self.job.as_ref().and_then(JobResult::take) else {
            return;
        };
        self.job = None;
        match result {
            Ok(Ok(made)) => self.made = Some(made),
            Ok(Err(e)) => log::warn!("resolve for {:#x} failed to compile: {e}", self.may2),
            Err(message) => log::warn!("resolve for {:#x} panicked: {message}", self.may2),
        }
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
/// material resolves made per mask compile again from their module's latest reload.
pub(crate) struct RasterPipelines {
    clear: PipelineId,
    instances: PipelineId,
    cap: PipelineId,
    clusters: PipelineId,
    producers: PipelineId,
    raster_args: PipelineId,
    /// The kernels that draw clusters, made for scenes without elements and cards, then for all.
    drawn: [ClusterPipelines; 2],
    classify: PipelineId,
    /// The resolve that may meet everything, which runs any view.
    resolve: Resolve,
    /// The resolve's module, which those made per mask compile from.
    resolve_module: &'static ShaderModule,
    masked: Vec<MaskedResolve>,
    seed: PipelineId,
    reduce: PipelineId,
    depth: MeshPipeline,
    /// Surface bins: linked surfaces plus `StandardSurface`.
    pub(crate) bins: u32,
}

impl RasterPipelines {
    /// With `generated` the resolve runs as device-generated commands; the device must have
    /// `Caps::generated_commands`.
    pub(crate) fn new(
        device: &Device,
        kernels: &KernelSet,
        pipelines: &mut Pipelines,
        generated: bool,
    ) -> Result<Self> {
        let module = kernels.module(&raster::MODULE)?;
        let mesh = |mesh: &'static str,
                    pixel: &'static str,
                    spec: SpecData<'_>,
                    depth: Option<DepthTarget>| {
            let desc = MeshPipelineDesc {
                task: None,
                mesh: ShaderStage::new(device, module, mesh, spec)?,
                pixel: Some(ShaderStage::new(device, module, pixel, spec)?),
                colors: &[] as &[ColorTarget],
                depth,
                raster: RasterState::default(),
                samples: 1,
            };
            Ok::<_, crate::Error>(device.create_mesh_pipeline(&desc, mesh)?)
        };
        let none = SpecData::default;
        let all = u32::MAX.to_le_bytes();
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
                set: pipelines.create_set(
                    device,
                    kernels,
                    &resolve::MODULE,
                    "resolve",
                    everything,
                )?,
            }
        } else {
            Resolve::Recorded(pipelines.create(
                device,
                kernels,
                &resolve::MODULE,
                "resolve",
                everything,
            )?)
        };
        let mut drawn = |without: SceneFeatures| -> Result<ClusterPipelines> {
            let spec = SpecData {
                entries: &SURFACE_MAY,
                bytes: &without.ruled_out(),
            };
            Ok(ClusterPipelines {
                opaque: mesh("cluster_mesh", "opaque_pixel", spec, None)?,
                alpha: mesh("cluster_mesh", "alpha_pixel", spec, None)?,
                coverage: mesh("coverage_mesh", "coverage_pixel", spec, None)?,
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
            drawn,
            classify: compute(&resolve::MODULE, "classify")?,
            resolve,
            resolve_module: kernels.module(&resolve::MODULE)?,
            masked: Vec::new(),
            seed: compute(&hzb::MODULE, "seed")?,
            reduce: compute(&hzb::MODULE, "reduce")?,
            depth: mesh(
                "fullscreen",
                "depth",
                none(),
                Some(DepthTarget {
                    format: Format::D32Float,
                    compare: CompareOp::Always,
                    write: true,
                }),
            )?,
            bins: kernels.surfaces + 1,
        })
    }

    /// The material resolve a view runs whose scene's surfaces and hits may meet `may2`
    /// ([`SceneFeatures::surface_may`]): of those ready, the one made for the least beyond it,
    /// which the one made for everything always is. Starts the compile of the one made for
    /// exactly `may2`, unless that is everything, where none has started or its module has
    /// reloaded since, as a job behind everything else on `loading`; with `wait`, waits for it,
    /// running queued jobs on this thread meanwhile. Lets go of the compiles and resolves no
    /// view has asked for or run for a while.
    pub(crate) fn choose_resolve(
        &mut self,
        device: &Device,
        pipelines: &Pipelines,
        loading: &Loading,
        may2: u32,
        wait: bool,
    ) -> ResolveChoice {
        let now = Instant::now();
        let code = pipelines.code_of(self.resolve_module);
        let current = |c: &Option<Arc<Code>>| match (c, &code) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        self.masked.retain_mut(|m| {
            m.settle();
            let keep = if m.made.is_some() {
                RESOLVE_KEEP
            } else {
                RESOLVE_IDLE
            };
            let running = m.job.as_ref().is_some_and(JobResult::started);
            current(&m.code) && (m.may2 == may2 || running || now.duration_since(m.seen) <= keep)
        });
        if may2 == u32::MAX {
            return ResolveChoice::General;
        }
        let exact = match self.masked.iter().position(|m| m.may2 == may2) {
            Some(i) => i,
            None => {
                let generated = matches!(self.resolve, Resolve::Generated { .. });
                let bytes = may2.to_le_bytes();
                let spec = SpecData {
                    entries: &SURFACE_MAY,
                    bytes: &bytes,
                };
                let recipe = Recipe::compute(self.resolve_module, "resolve", spec, generated);
                let from = code.clone();
                let device = device.clone();
                let job = loading.spawn_result_at(Urgency::Idle, move || {
                    recipe.create(&device, from.as_deref())
                });
                self.masked.push(MaskedResolve {
                    may2,
                    code,
                    job: Some(job),
                    made: None,
                    seen: now,
                });
                self.masked.len() - 1
            }
        };
        let m = &mut self.masked[exact];
        m.seen = now;
        if wait && let Some(job) = &m.job {
            job.raise(loading, Urgency::Needed);
            job.wait_at(loading, Urgency::Needed);
            m.settle();
        }
        let chosen = self
            .masked
            .iter()
            .enumerate()
            .filter(|(_, m)| m.made.is_some() && m.may2 & may2 == may2)
            .min_by_key(|(_, m)| m.may2.count_ones())
            .map(|(i, _)| i);
        match chosen {
            Some(i) => {
                self.masked[i].seen = now;
                ResolveChoice::Masked(i)
            }
            None => ResolveChoice::General,
        }
    }

    /// The resolve `choice` names, of those [`Self::choose_resolve`] last kept.
    pub(crate) fn resolve_run<'a>(
        &'a self,
        choice: ResolveChoice,
        pipelines: &'a Pipelines,
    ) -> ResolveRun<'a> {
        let made = match choice {
            ResolveChoice::General => None,
            ResolveChoice::Masked(i) => self.masked[i].made.as_ref(),
        };
        match (self.resolve, made) {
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
}

/// A per-view texture kept between frames, with a sampled view and, unless it is the depth
/// target, storage views of each mip.
pub(crate) struct Target {
    pub(crate) texture: Arc<Texture>,
    pub(crate) sampled: TextureIndex,
    storage: Vec<StorageImageIndex>,
    device: Device,
}

impl Target {
    fn new(device: &Device, desc: &TextureDesc, name: &str) -> Result<Self> {
        let texture = device.create_texture(desc, TextureMemory::Dedicated, name)?;
        let sampled =
            device.write_sampled(device.alloc_image_slot()?, &texture, &ViewDesc::default());
        let mut storage = Vec::new();
        if desc.usage.contains(TextureUsage::STORAGE) {
            for mip in 0..desc.mips {
                let view = ViewDesc {
                    base_mip: mip,
                    mips: 1,
                    ..ViewDesc::default()
                };
                storage.push(device.write_storage(device.alloc_image_slot()?, &texture, &view));
            }
        }
        Ok(Self {
            texture: Arc::new(texture),
            sampled,
            storage,
            device: device.clone(),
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

impl Drop for Target {
    fn drop(&mut self) {
        self.device.free_image_slot_after_submitted(self.sampled.0);
        for s in &self.storage {
            self.device.free_image_slot_after_submitted(s.0);
        }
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
    /// Visible clusters, and so the entries of each raster list.
    pub(crate) visible_clusters: u32,
    /// Work the first culling pass leaves to the second.
    pub(crate) work: u32,
}

/// Visible clusters a view's list holds at most: a visibility buffer word names one in 25 bits
/// (`VISIBLE_CLUSTER_MAX`, `gbuffer.slang`).
pub(crate) const VISIBLE_CLUSTER_LIMIT: u32 = 1 << 25;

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
    /// Mesh draws over each list they take, and the entries one covers at most.
    draws: u32,
    draw_groups: u32,
    clusters: Allocation<VisibleCluster>,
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
    fn new(device: &Device, capacity: u32) -> Result<Self> {
        let (dl, high) = LIST_MEMORY;
        let visible = u64::from(capacity.max(1));
        let list = |name| device.gpu_malloc_with_priority::<u32>(dl, high, visible, name);
        // A grid fills whole rows, so a draw covers whole rows within the device's limit.
        let rows = device.caps().limits.max_mesh_draw_groups / GRID_X;
        let draw_groups = rows * GRID_X;
        let draws = capacity.div_ceil(draw_groups).max(1);
        Ok(Self {
            capacity,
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

fn work_list(device: &Device, capacity: u32) -> Result<Allocation<ClusterWork>> {
    let (dl, high) = LIST_MEMORY;
    let n = u64::from(capacity.max(1));
    Ok(device.gpu_malloc_with_priority(dl, high, n, "cluster work")?)
}

impl ViewLists {
    pub(crate) fn new(device: &Device, sizes: ListSizes) -> Result<Self> {
        Ok(Self {
            visible: VisibleLists::new(device, sizes.visible_clusters)?,
            work: work_list(device, sizes.work)?,
            work_capacity: sizes.work,
        })
    }

    pub(crate) fn sizes(&self) -> ListSizes {
        ListSizes {
            visible_clusters: self.visible.capacity,
            work: self.work_capacity,
        }
    }

    /// Takes the capacities of `sizes`, replacing only the lists whose capacity changes; the
    /// frames in flight keep the replaced ones. A list that finds no memory stays as it is,
    /// with the error, beside the lists that took theirs.
    pub(crate) fn resize(&mut self, device: &Device, sizes: ListSizes) -> Result<()> {
        if sizes.work != self.work_capacity {
            self.work = work_list(device, sizes.work)?;
            self.work_capacity = sizes.work;
        }
        if sizes.visible_clusters != self.visible.capacity {
            self.visible = VisibleLists::new(device, sizes.visible_clusters)?;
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

/// Raster's bins and the depth it resolves, which only the raster half reads.
const CULL: Span = Span::new(ViewStep::Raster, ViewStep::Raster);
/// The G-buffer and what `load_gsurface` and the transparency point read beside it.
const GBUFFER: Span = Span::new(ViewStep::Raster, ViewStep::Transparency);
/// Ray reconstruction may composite the overlay itself.
const OVERLAY_SPAN: Span = Span::new(ViewStep::Transparency, ViewStep::Rr);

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
        }
    }
}

/// One view history's raster targets, kept while its extent and sizes hold: the ones read
/// after the view's render or by its next frame, and the transient ones of its arena.
pub(crate) struct ViewTargets {
    pub(crate) sizes: TargetSizes,
    /// Per instance slot of the scene rendered, written by every render before it is read.
    slot_visibility: Allocation<u32>,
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

/// The visibility of `slots` instance slots.
fn slot_visibility(device: &Device, slots: u32) -> Result<Allocation<u32>> {
    Ok(device.gpu_malloc(
        MemoryKind::DeviceLocal,
        u64::from(slots.max(1)),
        "slot visibility",
    )?)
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

    /// New targets beside the transient ones of `arena`, which [`Self::requests`] laid out,
    /// with the visibility of `slots` instance slots; discarded into `list` so their first use
    /// sees `GENERAL`.
    pub(crate) fn new(
        device: &Device,
        s: TargetSizes,
        slots: u32,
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
            slot_visibility: slot_visibility(device, slots)?,
            slots,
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

    /// Gives the slot visibility room for the `slots` instance slots of the scene `frame`
    /// renders next.
    pub(crate) fn follow_slots(&mut self, device: &Device, slots: u32, frame: u64) -> Result<()> {
        // The lists of the frames before are submitted, so their memory outlives them.
        self.replaced.retain(|&(replaced, _)| replaced == frame);
        if slots > self.slots {
            let old = std::mem::replace(&mut self.slot_visibility, slot_visibility(device, slots)?);
            self.replaced.push((frame, old));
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

    /// The G-buffer as kernels read it. Where the view's paths trace its camera rays
    /// (`traced`), their hits write each pixel's depth into the HZB's mip 0, which kernels then
    /// read as the depth: the depth target is drawn from it only after them.
    pub(crate) fn gbuffer(&self, lists: &ViewLists, traced: bool) -> GBufferGpu {
        let t = &self.transient;
        let hzb = self.hzb();
        GBufferGpu {
            visibility: t.visibility.gpu(),
            clusters: lists.visible.clusters.gpu(),
            origins: t.origins.gpu(),
            depth: if traced {
                hzb.depths
            } else {
                self.depth.sampled
            },
            a: t.a.sampled(),
            b: t.b.sampled(),
            x: t.x
                .as_ref()
                .map_or(TextureIndex::NONE, ArenaTexture::sampled),
            y: t.y
                .as_ref()
                .map_or(TextureIndex::NONE, ArenaTexture::sampled),
            motion: self.motion.sampled,
            hzb,
            extent: self.sizes.extent,
            layer_tiles: t.layer_tiles.gpu(),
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
        RasterGpu {
            gbuffer: self.gbuffer(lists, traced),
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
            slot_visibility: self.slot_visibility.gpu(),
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
            work_capacity: lists.work_capacity,
            visible_capacity: lists.visible.capacity,
            bins: self.sizes.bins,
            software_pixels,
            flags: if occlusion { RASTER_OCCLUSION } else { 0 },
            slots,
            draws: lists.visible.draws,
            draw_groups: lists.visible.draw_groups,
            draw_first: 0,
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
/// one. `producers` are the entries whose clusters the raster culls, each with the most it
/// holds. `features` is what the scene may hold. `opaque` draws in each pass after the lists'
/// draws. Returns the raster record of each mesh draw over a list, the first of which every other
/// pass takes.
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
    producers: &[(u32, u32)],
    features: SceneFeatures,
    view: GpuPtr<ViewConstants>,
    software_pixels: f32,
    occlusion: bool,
    preprocess: Option<GpuPtr<u8>>,
    mut opaque: Option<&mut OpaqueHook<'_>>,
    traced: bool,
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
    record[0] = targets.record(lists, software_pixels, occlusion, slots, roots, traced);
    let first = record[0];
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
        list.end_rendering();
        list.barrier(
            raster_stages | Stages::COMPUTE,
            Stages::COMPUTE,
            Hazards::empty(),
        );
    };
    let slot_groups = [slots.div_ceil(64).max(1), 1, 1];

    let cleared = pixels
        .max(3 * s.bins + 1)
        .max(COUNTS as u32)
        .max(tx * ty + 1);
    // The view's paths trace its camera rays: their hits write the G-buffer, over a
    // visibility buffer and lists of nothing.
    if traced {
        list.begin_pass("clear", false);
        list.dispatch(pipelines.get(p.clear), r0, [cleared.div_ceil(64), 1, 1]);
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        return Ok(draws);
    }
    list.begin_pass("cull", false);
    list.dispatch(pipelines.get(p.clear), r0, [cleared.div_ceil(64), 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    list.dispatch(pipelines.get(p.instances), r0, slot_groups);
    for &(entry, clusters) in producers {
        // Threads past the entry's clusters find none.
        let groups = dispatch_grid(clusters.div_ceil(64));
        list.dispatch(pipelines.get(p.producers), root(entry)?, groups);
    }
    culled(list, r0);
    list.end_pass();

    list.begin_pass("raster", false);
    draw(list, false);
    list.end_pass();

    // The second pass: what the first found occluded, against an HZB of what it drew.
    if occlusion {
        list.begin_pass("occlusion", false);
        reduce_hzb(list, pipelines, p, targets, &root, Some(r0))?;
        list.dispatch(pipelines.get(p.instances), r1, slot_groups);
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

    list.begin_pass("resolve", false);
    list.dispatch(pipelines.get(p.classify), r0, [tx * ty, 1, 1]);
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

/// What follows the paths of a view that traced its camera rays, whose hits wrote each
/// pixel's depth into the HZB's mip 0 and the resolved depths: the HZB's other mips, which the
/// next frame's kernels read, and the depth target, which the passes after the paths test
/// against.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_traced(
    device: &Device,
    p: &RasterPipelines,
    pipelines: &Pipelines,
    window: &UploadWindow,
    list: &mut CommandList<'_>,
    targets: &ViewTargets,
    scene: GpuPtr<SceneRoot>,
    view: GpuPtr<ViewConstants>,
    raster: GpuPtr<RasterGpu>,
) -> Result<()> {
    let root = |value| {
        window.put_root(
            device,
            &RasterRoot {
                scene,
                view,
                raster,
                value,
                _pad: 0,
            },
        )
    };
    list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
    list.begin_pass("hzb", false);
    reduce_hzb(list, pipelines, p, targets, &root, None)?;
    list.end_pass();
    list.begin_pass("depth", false);
    list.begin_rendering(&Rendering {
        extent: targets.sizes.extent,
        colors: &[],
        depth: Some(DepthAttachment {
            texture: &targets.depth.texture,
            load: DepthLoad::Discard,
            store: StoreOp::Store,
        }),
    });
    list.draw_mesh_tasks(&p.depth, root(0)?, [1, 1, 1]);
    list.end_rendering();
    list.end_pass();
    list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
    Ok(())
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
