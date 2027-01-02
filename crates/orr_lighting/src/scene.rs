//! Per-scene lighting state and the scene pass that runs before the scene's first view.

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, DEFAULT_ENVIRONMENT, Device, GpuAddress, GpuPtr,
    Hazards, MemoryKind, PipelineJobs, ROOT_ALIGN, Stages,
};
use orr_scene::{ClusterBlocks, LightTables, SceneFeatures, SceneRoot, SkyStats};

use crate::caustics::{
    CausticPipelines, CausticSettings, CausticStats, Caustics, dispatch_grid, feedback_ids,
};
use crate::environment::{BakePipelines, EnvironmentBake};
use crate::shaders::light_sampling::{directional, tiles};
use crate::shaders::types::{
    DirectionalState, EmissiveSelection, EnvironmentGpu, LightSample, LightSetGpu, LightSetStats,
    ListBlock, WorldCacheGpu,
};
use crate::world_cache::{ResolvePipelines, WorldCache, WorldCacheStats};
use crate::{Error, KernelSet, job};

/// Frames whose scene-pass roots and statistics are kept apart, so the CPU can write one
/// frame's while the GPU still reads earlier ones.
pub(crate) const FRAME_SLOTS: usize = 3;

/// Presampled light tiles redrawn each frame (`light_sampling`'s `TILE_COUNT`).
pub const LIGHT_TILES: u32 = 128;
/// Samples per presampled light tile (`light_sampling`'s `TILE_SIZE`).
pub const LIGHT_TILE_SIZE: u32 = 1024;

/// Lighting state every view of a scene shares.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SceneLightingSettings {
    /// The scene's world-space radiance cache.
    pub world_cache: WorldCacheSettings,
    /// The scene's caustic photons and their grid.
    pub caustics: CausticSettings,
    /// Meters from the eye that every view's froxel volume covers; linked environments that
    /// march from it are built with the same value.
    pub near_range: f32,
    /// Share of the light selection placed by where the views' pixels found their light in
    /// earlier frames, the rest by emitted power; in [0, 1). 0 selects by power alone.
    pub feedback_share: f32,
}

impl Default for SceneLightingSettings {
    fn default() -> Self {
        Self {
            world_cache: WorldCacheSettings::default(),
            caustics: CausticSettings::default(),
            near_range: 256.0,
            feedback_share: 0.5,
        }
    }
}

/// The scene's world-space radiance cache: a hash grid of 2^[`capacity_log2`](Self::capacity_log2)
/// cells of 32 B on voxels whose edge doubles with each level, from
/// 2^[`base_cell_log2`](Self::base_cell_log2) m within [`lod_scale`](Self::lod_scale) m of the
/// nearest focus of the scene's set, and 24 B more a cell from the first scene pass after a view
/// asks for [sparse paths](crate::ViewLighting::sparse_paths), which empties it. A scene holds it
/// from its first scene pass on.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct WorldCacheSettings {
    /// 3 to [`crate::MAX_CAPACITY_LOG2`].
    pub capacity_log2: u32,
    /// Base voxel size as a power of two, meters. Light that varies within a voxel, such as the
    /// bright band a lamp near a wall casts on it, reaches what it bounces to as the voxel's mean.
    pub base_cell_log2: i32,
    /// The level of a point is $\log_2$ of its distance to the nearest focus over this, in m.
    pub lod_scale: f32,
    /// Times a second that the cache blends in the samples since the last time, and that views run
    /// update paths, above 0: at a higher frame rate the frames nearest to those times do, at least
    /// every fourth, and at a lower one every frame does. So does every frame of the 60 or so after
    /// [`brightness_changes`](LightTables::brightness_changes) rises, and every frame once a view
    /// has run [sparse paths](crate::ViewLighting::sparse_paths), which feed the cache in each.
    pub update_rate: f32,
    /// Updates of the cache without a sample before a cell is evicted, at most 255.
    pub cell_lifetime: u32,
    /// Samples of history a cell keeps, at least 8, but 4 for about 60 updates after the sun, the moon
    /// or the environment dims fast. With more, light that a door or a moved lamp changes arrives
    /// later, and still views are a little less noisy. All start anew when point, sphere or rect
    /// lights that matter to the view switch, dim or fade, but not for a flicker.
    pub max_temporal_samples: f32,
    /// Pixels per side covered by one update path in the scene's first view of a frame, a power
    /// of two no larger than 32768; later views of the scene cover twice as many per side. In a scene
    /// with hair a view of few pixels covers fewer, since view paths end in light that only update
    /// paths find there.
    pub update_block: u32,
}

impl Default for WorldCacheSettings {
    fn default() -> Self {
        Self {
            capacity_log2: 22,
            base_cell_log2: -5,
            lod_scale: 3.75,
            update_rate: 60.0,
            cell_lifetime: 10,
            max_temporal_samples: 8.0,
            update_block: 4,
        }
    }
}

/// What the scene pass reads for one frame.
#[derive(Clone, Copy, Debug)]
pub struct ScenePass {
    /// The frame the pass belongs to; [`SceneLighting::stats`] reads its statistics by it.
    pub frame: u64,
    /// The frame's [`FrameTime::delta`](orr_scene::FrameTime::delta), which
    /// [`WorldCacheSettings::update_rate`] counts by; at 0 the frame updates the world cache.
    pub delta: f32,
    /// The scene's root after this frame's [`update_scenes`](orr_scene::Frame::update_scenes).
    pub scene: GpuPtr<SceneRoot>,
    /// The scene's first focus in render space, which the environment is baked at; before the
    /// scene has a focus, the view's eye.
    pub focus: [f32; 3],
    /// What [`Self::scene`] says the scene's light tables hold:
    /// [`RasterView::light_tables`](orr_scene::RasterView::light_tables) or
    /// [`SceneCompute::light_tables`](orr_scene::SceneCompute::light_tables) of the frame.
    pub tables: LightTables,
    /// What the scene may hold this frame:
    /// [`RasterView::features`](orr_scene::RasterView::features) or
    /// [`SceneCompute::features`](orr_scene::SceneCompute::features) of the frame, which the
    /// frame's [`crate::ViewPass`]es name too.
    pub features: SceneFeatures,
}

/// Statistics of one frame, read back after it completes.
#[derive(Clone, Copy, Debug)]
pub struct LightingStats {
    /// The frame the statistics are of.
    pub frame: u64,
    /// The sky's statistics for exposure and white balance, as the scene pass wrote them.
    pub sky: SkyStats,
    /// Directional lights in the light selection.
    pub directional_lights: u32,
    /// Sphere and rect lights with non-zero power.
    pub local_lights: u32,
    /// Emissive entries next-event estimation can pick.
    pub emissive_entries: u32,
    /// Clusters in those entries' lists.
    pub emissive_clusters: u32,
    /// Share of tile samples taken from the environment.
    pub environment_probability: f32,
    /// Pixels of the frame before whose light feedback named a light.
    pub feedback_pixels: u32,
    /// Shadow rays of the frame before that met more non-opaque candidates (dielectric and
    /// presence layers, particles, medium proxies) than the shadow product multiplies; each
    /// kept the product so far.
    pub shadow_overflows: u32,
    /// Walks of reference views in the frame before that reached their step cap; each ended its
    /// path.
    pub capped_walks: u32,
    /// Deposits of reference views' photon maps in the frame before that found their map full;
    /// each dropped its photon.
    pub photon_overflows: u32,
    /// The world cache after the frame's scene pass.
    pub world_cache: WorldCacheStats,
    /// The caustics after the frame's photons.
    pub caustics: CausticStats,
}

/// `N` kernel roots in upload memory, [`ROOT_ALIGN`] bytes apart.
pub(crate) struct Roots<T: 'static, const N: usize>(Allocation<u8>, PhantomData<fn() -> T>);

/// One root per frame slot.
pub(crate) type Ring<T> = Roots<T, FRAME_SLOTS>;

impl<T: bytemuck::Pod, const N: usize> Roots<T, N> {
    pub(crate) fn new(device: &Device, name: &str) -> Result<Self, Error> {
        const { assert!(size_of::<T>() as u64 <= ROOT_ALIGN) };
        Ok(Self(
            device.gpu_malloc::<u8>(MemoryKind::Upload, N as u64 * ROOT_ALIGN, name)?,
            PhantomData,
        ))
    }

    pub(crate) fn write(&mut self, index: usize, value: T) -> GpuPtr<T> {
        let at = index * ROOT_ALIGN as usize;
        self.0.as_mut_slice().unwrap()[at..at + size_of::<T>()]
            .copy_from_slice(bytemuck::bytes_of(&value));
        self.at(index)
    }

    pub(crate) fn at(&self, index: usize) -> GpuPtr<T> {
        assert!(index < N);
        let address = self.0.gpu().address().0 + index as u64 * ROOT_ALIGN;
        // SAFETY: root `index` has room for a `T` at a multiple of ROOT_ALIGN, which `write`
        // fills.
        unsafe { GpuPtr::from_address(GpuAddress(address)) }
    }
}

fn check_settings(settings: &SceneLightingSettings) -> Result<(), Error> {
    if !(0.0..1.0).contains(&settings.feedback_share) {
        return Err(Error::Settings("feedback_share must lie in [0, 1)"));
    }
    crate::world_cache::check_settings(&settings.world_cache)?;
    crate::caustics::check_settings(&settings.caustics)
}

pub(crate) fn device_local<T>(
    device: &Device,
    count: u64,
    name: &str,
) -> Result<Allocation<T>, Error> {
    Ok(device.gpu_malloc(MemoryKind::DeviceLocal, count.max(1), name)?)
}

/// What the scene pass holds per light, per emissive list entry and per feedback id, for light
/// tables `tables`.
struct PerTable {
    tables: LightTables,
    states: Allocation<DirectionalState>,
    directional_ids: Allocation<u32>,
    cdf: Allocation<f32>,
    light_probability: Allocation<f32>,
    emissive: Allocation<EmissiveSelection>,
    feedback_counts: Allocation<u32>,
    feedback_weights: Allocation<f32>,
}

impl PerTable {
    fn new(device: &Device, tables: LightTables) -> Result<Self, Error> {
        let n = u64::from(tables.lights);
        let entries = u64::from(tables.entries);
        let ids = feedback_ids(tables);
        Ok(Self {
            tables,
            states: device_local(device, n, "directional states")?,
            directional_ids: device_local(device, n, "directional ids")?,
            cdf: device_local(device, n + entries, "light cdf")?,
            light_probability: device_local(device, n, "light probabilities")?,
            emissive: device_local(device, entries, "emissive selection")?,
            feedback_counts: device_local(device, ids, "light feedback counts")?,
            feedback_weights: device_local(device, ids, "light feedback weights")?,
        })
    }
}

/// Memory a scene pass replaced or gave up, by the frame of the pass: the frames in flight
/// before it read it.
#[derive(Default)]
pub(crate) struct Retired(Vec<(u64, Box<dyn Any + Send + Sync>)>);

impl Retired {
    pub(crate) fn push(&mut self, frame: u64, memory: impl Any + Send + Sync) {
        self.0.push((frame, Box::new(memory)));
    }

    /// Frees what the pass of a frame whose slot `frame` takes again gave up.
    fn free(&mut self, frame: u64) {
        self.0.retain(|r| frame < r.0 + FRAME_SLOTS as u64);
    }
}

/// The pipelines of the scene pass, which the scenes of a renderer share.
pub struct SceneKernels {
    pub(crate) bake: BakePipelines,
    pub(crate) caustics: CausticPipelines,
    cache: ResolvePipelines,
    directional: ComputePipeline,
    select: ComputePipeline,
    lists_weigh: ComputePipeline,
    lists_place: ComputePipeline,
    lists_finish: ComputePipeline,
    presample: ComputePipeline,
    /// The kernels bake an environment other than the default map, which may radiate whatever
    /// the scene holds for it.
    linked_environment: bool,
}

impl SceneKernels {
    /// `jobs` makes the pipelines. `kernels` replaces the crate's kernels that share a kernel
    /// name with one of its modules, as a build linking another environment or medium produces
    /// them.
    pub fn new(jobs: &PipelineJobs, kernels: &KernelSet) -> Result<Self, Error> {
        Ok(Self {
            bake: BakePipelines::new(jobs, kernels)?,
            caustics: CausticPipelines::new(jobs, kernels)?,
            cache: ResolvePipelines::new(jobs, kernels)?,
            directional: job(jobs, kernels, &directional::MODULE, "main")?,
            select: job(jobs, kernels, &tiles::MODULE, "select")?,
            lists_weigh: job(jobs, kernels, &tiles::MODULE, "lists_weigh")?,
            lists_place: job(jobs, kernels, &tiles::MODULE, "lists_place")?,
            lists_finish: job(jobs, kernels, &tiles::MODULE, "lists_finish")?,
            presample: job(jobs, kernels, &tiles::MODULE, "presample")?,
            linked_environment: kernels.environment != DEFAULT_ENVIRONMENT,
        })
    }
}

/// Lighting state of one scene: the baked environment, the directional light states, the
/// light selection, the presampled light tiles, the caustics' photon source and grid, and the
/// world cache. What follows the scene's content is made by the scene pass that first finds
/// it: the tiles with a sphere or rect light, an emissive list entry or an environment that
/// may radiate, the grid with a caster, and the world cache with the first pass.
pub struct SceneLighting {
    device: Device,
    settings: SceneLightingSettings,
    kernels: Arc<SceneKernels>,
    environment: EnvironmentBake,
    /// For the light tables of the last scene pass recorded.
    per: PerTable,
    /// What grown light tables replaced, by the frame whose scene pass replaced it: that pass
    /// reads its feedback, and the frames in flight before it read all of it.
    replaced: Vec<(u64, PerTable)>,
    retired: Retired,
    set: Allocation<LightSetGpu>,
    /// The producer entries' cluster CDFs, for `cluster_room` clusters.
    cluster_cdf: Allocation<u32>,
    cluster_room: u32,
    /// Their clusters in blocks, with room for the light tables of the last scene pass.
    cluster_blocks: ClusterBlocks<ListBlock>,
    /// None until a scene pass finds something a tile sample can name.
    tiles: Option<Allocation<LightSample>>,
    shadow_overflows: Allocation<u32>,
    reference_counts: Allocation<u32>,
    readback: Allocation<LightSetStats>,
    bake_roots: Ring<crate::shaders::environment::bake::Root>,
    directional_roots: Ring<directional::Root>,
    tile_roots: Ring<tiles::Root>,
    /// None until the first scene pass.
    cache: Option<WorldCache>,
    /// Whether a view has asked for the cache's premultiplied light, which the next pass makes.
    premultiplied_asked: AtomicBool,
    caustics: Caustics,
    /// One past the frame whose first view has recorded its update paths.
    first_view: AtomicU64,
    /// One past the frame whose first real-time view has traced its photons.
    first_photons: AtomicU64,
    frames: [Option<u64>; FRAME_SLOTS],
    /// Calls of [`Self::reset_history`] so far.
    resets: AtomicU64,
    /// `resets` as the last [`Self::record`] found it.
    resets_applied: u64,
    clear_feedback: bool,
    /// The last scene pass cleared the feedback.
    cleared_feedback: bool,
}

impl SceneLighting {
    /// Lighting for a scene; what it holds per light and per emissive list entry follows the
    /// scene's light tables from pass to pass.
    pub fn new(
        device: &Device,
        kernels: &Arc<SceneKernels>,
        settings: &SceneLightingSettings,
    ) -> Result<Self, Error> {
        check_settings(settings)?;
        Ok(Self {
            device: device.clone(),
            settings: *settings,
            kernels: Arc::clone(kernels),
            environment: EnvironmentBake::new(device, kernels)?,
            per: PerTable::new(device, LightTables::default())?,
            replaced: Vec::new(),
            retired: Retired::default(),
            set: device_local(device, 1, "light set")?,
            cluster_cdf: device_local(device, 0, "emissive cluster cdf")?,
            cluster_room: 0,
            cluster_blocks: ClusterBlocks::new(device, 0, 0, "emissive list blocks")?,
            tiles: None,
            shadow_overflows: device_local(device, 1, "shadow overflows")?,
            reference_counts: device_local(device, 2, "reference counts")?,
            readback: device.gpu_malloc(
                MemoryKind::Readback,
                FRAME_SLOTS as u64,
                "lighting stats readback",
            )?,
            bake_roots: Ring::new(device, "environment bake roots")?,
            directional_roots: Ring::new(device, "directional roots")?,
            tile_roots: Ring::new(device, "light tile roots")?,
            cache: None,
            premultiplied_asked: AtomicBool::new(false),
            caustics: Caustics::new(device, kernels, &settings.caustics)?,
            first_view: AtomicU64::new(0),
            first_photons: AtomicU64::new(0),
            frames: [None; FRAME_SLOTS],
            resets: AtomicU64::new(0),
            resets_applied: 0,
            clear_feedback: true,
            cleared_feedback: false,
        })
    }

    /// The settings of [`Self::new`] or the last [`Self::set_settings`].
    pub fn settings(&self) -> &SceneLightingSettings {
        &self.settings
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// A change of [`world_cache`](SceneLightingSettings::world_cache) reallocates and clears a
    /// cache the scene holds. The caustics take theirs as [`CausticSettings`] describes. Old
    /// buffers are freed once the work submitted so far has completed.
    pub fn set_settings(&mut self, settings: &SceneLightingSettings) -> Result<(), Error> {
        check_settings(settings)?;
        let cache = match &self.cache {
            Some(cache) if settings.world_cache != *cache.settings() => Some(WorldCache::new(
                &self.device,
                &settings.world_cache,
                cache.premultiplied(),
            )?),
            _ => None,
        };
        self.caustics
            .set_settings(&self.device, &settings.caustics)?;
        if cache.is_some() {
            self.cache = cache;
        }
        self.settings = *settings;
        Ok(())
    }

    /// Records the scene pass after the scene's [`update_scenes`](orr_scene::Frame::update_scenes)
    /// in the same or an earlier list: bakes the environment and builds its pyramid, derives every
    /// directional light's state, builds the light selection from emitted power and the light
    /// feedback of the views of earlier frames, builds the emissive cluster CDFs, presamples the
    /// light tiles, writes [`SkyStats`], resolves the world cache at the first focus where the
    /// frame updates it, and writes the statistics [`Self::stats`] reads. Its outputs are visible
    /// to every later stage of the list. A pass whose light tables have grown since the last makes
    /// what the scene holds per light, per emissive list entry and per producer cluster anew, and
    /// takes the light feedback so far by the ids the smaller tables gave. The scene's first pass
    /// makes its world cache, and the first to find something a tile sample can name or a caster
    /// makes the light tiles or the caustics' grid; each starts empty in that pass. Fails without
    /// device memory for any of it, recording nothing and leaving the scene's lighting as it was.
    pub fn record(&mut self, list: &mut CommandList<'_>, pass: &ScenePass) -> Result<(), Error> {
        let _zone = orr_gpu::zone!("record scene lighting");
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        // A frame's slot is written again `FRAME_SLOTS` frames on, when its work has completed.
        self.replaced
            .retain(|r| pass.frame < r.0 + FRAME_SLOTS as u64);
        self.retired.free(pass.frame);
        // What is held per light and per entry follows the lights and the emissive list; the
        // producer table's entries only say how far the per-producer kernels run.
        let held = self.per.tables;
        let grown = (pass.tables.lights, pass.tables.entries) != (held.lights, held.entries);
        let casters = pass.features.contains(SceneFeatures::CASTERS);
        // A tile sample names a sphere or rect light, an emissive list entry or the
        // environment these kernels bake.
        let sampled = pass.features.contains(SceneFeatures::LOCAL_LIGHTS)
            || pass.tables.entries > 0
            || pass.features.contains(SceneFeatures::ENVIRONMENT)
            || self.kernels.linked_environment;
        // Every allocation first, so a pass that finds one missing changes nothing.
        let per = grown
            .then(|| PerTable::new(&self.device, pass.tables))
            .transpose()?;
        let clusters = pass.tables.producer_clusters;
        let cluster_cdf = (clusters != self.cluster_room)
            .then(|| device_local(&self.device, u64::from(clusters), "emissive cluster cdf"))
            .transpose()?;
        let producers = pass.tables.producers;
        let cluster_blocks = (!self.cluster_blocks.holds(producers, clusters))
            .then(|| ClusterBlocks::new(&self.device, producers, clusters, "emissive list blocks"))
            .transpose()?;
        let tiles = (sampled && self.tiles.is_none())
            .then(|| {
                let samples = u64::from(LIGHT_TILES * LIGHT_TILE_SIZE);
                device_local(&self.device, samples, "light tiles")
            })
            .transpose()?;
        // A view's sparse paths read light premultiplied by albedo, which a cache made anew keeps
        // from its first resolve on.
        let premultiplied = self.premultiplied_asked.load(Ordering::Relaxed);
        let cache = match &self.cache {
            Some(cache) if !premultiplied || cache.premultiplied() => None,
            _ => Some(WorldCache::new(
                &self.device,
                &self.settings.world_cache,
                premultiplied,
            )?),
        };
        let room = self
            .caustics
            .room(&self.device, pass.tables, grown, casters, slot)?;
        if let Some(cdf) = cluster_cdf {
            let before = std::mem::replace(&mut self.cluster_cdf, cdf);
            self.retired.push(pass.frame, before);
            self.cluster_room = clusters;
        }
        if let Some(blocks) = cluster_blocks {
            let before = std::mem::replace(&mut self.cluster_blocks, blocks);
            self.retired.push(pass.frame, before);
        }
        if tiles.is_some() {
            self.tiles = tiles;
        }
        if cache.is_some() {
            self.cache = cache;
        }
        self.caustics
            .follow(room, casters, pass.frame, &mut self.retired);
        if let Some(per) = per {
            let before = std::mem::replace(&mut self.per, per);
            self.replaced.push((pass.frame, before));
        }
        self.per.tables = pass.tables;
        let now = &self.per;
        // The frames before left their feedback in what this pass's tables replaced.
        let replaced = self.replaced.last().filter(|_| grown);
        let before = replaced.map_or(now, |r| &r.1);
        self.frames[slot] = Some(pass.frame);
        let resets = self.resets();
        let cache = self.cache.as_mut().expect("made above");
        if self.resets_applied != resets {
            self.resets_applied = resets;
            cache.clear();
            self.caustics.clear();
            self.clear_feedback = true;
        }
        self.cleared_feedback = std::mem::take(&mut self.clear_feedback);
        let focus = [pass.focus[0], pass.focus[1], pass.focus[2], 0.0];
        let bake_root = self
            .bake_roots
            .write(slot, self.environment.root(pass.scene, pass.focus));
        let directional_root = self.directional_roots.write(
            slot,
            directional::Root {
                scene: pass.scene,
                states: now.states.gpu(),
                ids: now.directional_ids.gpu(),
                set: self.set.gpu(),
                focus,
            },
        );
        let tile_root = self.tile_roots.write(
            slot,
            tiles::Root {
                scene: pass.scene,
                set: self.set.gpu(),
                environment: self.environment.environment(),
                directional: now.states.gpu(),
                directional_ids: now.directional_ids.gpu(),
                cdf: now.cdf.gpu(),
                light_probability: now.light_probability.gpu(),
                emissive: now.emissive.gpu(),
                cluster_cdf: self.cluster_cdf.gpu(),
                tiles: self.tiles.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
                feedback_counts: now.feedback_counts.gpu(),
                feedback_weights: now.feedback_weights.gpu(),
                feedback_counts_before: before.feedback_counts.gpu(),
                feedback_weights_before: before.feedback_weights.gpu(),
                shadow_overflows: self.shadow_overflows.gpu(),
                reference_counts: self.reference_counts.gpu(),
                stats: self.readback.gpu().offset(slot as u64),
                frame: pass.frame as u32,
                feedback_share: self.settings.feedback_share,
                clear_feedback: u32::from(self.cleared_feedback),
                lights_before: before.tables.lights,
                entries_before: before.tables.entries,
                _pad0: 0,
                block_layout: self.cluster_blocks.layout(),
                blocks: self.cluster_blocks.records(),
            },
        );

        list.begin_pass("lighting scene", false);
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.environment.record_bake(list, bake_root);
        list.dispatch(&self.kernels.directional, directional_root, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        self.environment.record_reduce(list);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&self.kernels.select, tile_root, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        if now.tables.producers > 0 {
            let groups = self.cluster_blocks.groups();
            list.dispatch_indirect(&self.kernels.lists_weigh, tile_root, groups);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            let producers = dispatch_grid(now.tables.producers);
            list.dispatch(&self.kernels.lists_place, tile_root, producers);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch_indirect(&self.kernels.lists_finish, tile_root, groups);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        if self.tiles.is_some() {
            let groups = LIGHT_TILES * LIGHT_TILE_SIZE / 64;
            list.dispatch(&self.kernels.presample, tile_root, [groups, 1, 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        let turn = cache.record(list, &self.kernels.cache, slot, pass);
        self.caustics.record(
            list,
            slot,
            pass.frame,
            pass.scene,
            self.set.gpu(),
            pass.focus,
            turn,
        );
        list.barrier(
            Stages::COMPUTE,
            Stages::ALL | Stages::HOST,
            Hazards::DRAW_ARGUMENTS,
        );
        list.end_pass();
        Ok(())
    }

    /// A lighting discontinuity, such as a time skip: the next [`Self::record`] clears the world
    /// cache and the light feedback, and every view of the scene resets its history at its next
    /// [`crate::LightingView::begin`], however many frames later. A camera that moves sets
    /// [`camera_cut`](orr_scene::ViewDesc::camera_cut) on the view instead; either resets the
    /// view's history.
    pub fn reset_history(&self) {
        self.resets.fetch_add(1, Ordering::Relaxed);
    }

    /// Takes back the [`Self::record`] of `frame`, whose work was never submitted: the next clears
    /// and carries over what that one did. Does nothing where it recorded none.
    #[doc(hidden)]
    pub fn lost(&mut self, frame: u64) {
        let slot = (frame % FRAME_SLOTS as u64) as usize;
        if self.frames[slot].take_if(|f| *f == frame).is_none() {
            return;
        }
        if let Some((_, per)) = self.replaced.pop_if(|r| r.0 == frame) {
            self.per = per;
        }
        self.clear_feedback |= self.cleared_feedback;
        self.cache
            .as_mut()
            .expect("made by the frame's pass")
            .lost();
        self.caustics.lost(slot);
    }

    /// How many times [`Self::reset_history`] has been called. A view that remembers the count
    /// sees a reset as a change of it, however long ago the reset came.
    pub fn resets(&self) -> u64 {
        self.resets.load(Ordering::Relaxed)
    }

    /// Whether this is the first view of the scene in `frame` to trace update paths.
    pub(crate) fn first_view(&self, frame: u64) -> bool {
        self.first_view.swap(frame + 1, Ordering::Relaxed) != frame + 1
    }

    /// Statistics of `frame`, once its submit has completed; `None` when that frame's slot
    /// holds another frame.
    pub fn stats(&self, frame: u64) -> Option<LightingStats> {
        let slot = (frame % FRAME_SLOTS as u64) as usize;
        (self.frames[slot] == Some(frame)).then(|| {
            let s = self.readback.as_slice().unwrap()[slot];
            LightingStats {
                frame,
                sky: s.sky,
                directional_lights: s.directional_lights,
                local_lights: s.local_lights,
                emissive_entries: s.emissive_entries,
                emissive_clusters: s.emissive_clusters,
                environment_probability: s.environment_probability,
                feedback_pixels: s.feedback_pixels,
                shadow_overflows: s.shadow_overflows,
                capped_walks: s.capped_walks,
                photon_overflows: s.photon_overflows,
                world_cache: self
                    .cache
                    .as_ref()
                    .expect("made by the frame's pass")
                    .stats(slot),
                caustics: self.caustics.stats(slot),
            }
        })
    }

    /// The light set kernels sample: selection, tiles, directional states and the baked
    /// environment, as the last recorded scene pass left them.
    #[doc(hidden)]
    pub fn light_set(&self) -> GpuPtr<LightSetGpu> {
        self.set.gpu()
    }

    /// The count of shadow rays past `SHADOW_CANDIDATES` non-opaque candidates, which the light
    /// set names as `shadow_overflows`.
    pub(crate) fn shadow_overflows(&self) -> GpuPtr<u32> {
        self.shadow_overflows.gpu()
    }

    /// The baked environment, for sampling and miss lookups.
    pub fn environment(&self) -> GpuPtr<EnvironmentGpu> {
        self.environment.environment()
    }

    /// The world cache as kernels of `frame` read it, after that frame's [`Self::record`]:
    /// `world_cache`'s `cache_lookup` and `world_cache_irradiance` take it. Null before the
    /// scene's first pass, which makes the cache.
    #[doc(hidden)]
    pub fn world_cache(&self, frame: u64) -> GpuPtr<WorldCacheGpu> {
        let slot = (frame % FRAME_SLOTS as u64) as usize;
        self.cache
            .as_ref()
            .map_or(GpuPtr::NULL, |cache| cache.root(slot))
    }

    /// Whether the world cache keeps light premultiplied by albedo, which a view's sparse paths
    /// read.
    pub(crate) fn premultiplied_cache(&self) -> bool {
        self.cache.as_ref().is_some_and(WorldCache::premultiplied)
    }

    /// [`LightTables::brightness_changes`] at the last scene pass.
    pub(crate) fn brightness_changes(&self) -> u32 {
        self.cache
            .as_ref()
            .map_or(0, WorldCache::brightness_changes)
    }

    /// Has the next scene pass make a world cache that keeps light premultiplied by albedo, where
    /// the scene's does not.
    pub(crate) fn ask_premultiplied_cache(&self) {
        self.premultiplied_asked.store(true, Ordering::Relaxed);
    }

    /// Whether the world cache was updated after frame `since`, or `since` is none: a view that
    /// last fed it then runs update paths.
    pub(crate) fn updates_cache(&self, since: Option<u64>) -> bool {
        let updated = self.cache.as_ref().map(WorldCache::updated);
        updated.is_some_and(|updated| since.is_none_or(|since| updated > since))
    }

    pub(crate) fn world_cache_settings(&self) -> &WorldCacheSettings {
        &self.settings.world_cache
    }

    pub(crate) fn caustics(&self) -> &Caustics {
        &self.caustics
    }

    /// Whether this is the first real-time view of the scene in `frame` to trace its photons.
    pub(crate) fn first_photons(&self, frame: u64) -> bool {
        self.first_photons.swap(frame + 1, Ordering::Relaxed) != frame + 1
    }

    /// Per directional light, by LightId, its state for the last recorded frame.
    #[doc(hidden)]
    pub fn directional_states(&self) -> GpuPtr<DirectionalState> {
        self.per.states.gpu()
    }

    /// The light tables of the last recorded scene pass, which give the light set's feedback
    /// ids.
    pub(crate) fn light_tables(&self) -> LightTables {
        self.per.tables
    }
}
