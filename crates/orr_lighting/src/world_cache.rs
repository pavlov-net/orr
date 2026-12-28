//! The scene's world cache: its cells, the resolve that runs in the scene pass, and its
//! statistics.

use std::sync::atomic::{AtomicU32, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, Stages,
};
use orr_scene::SceneRoot;

use crate::neural_cache::{self, NeuralCache, TrainPipelines};
use crate::scene::{FRAME_SLOTS, Ring, WorldCacheSettings, device_local};
use crate::shaders::types::{WorldCacheGpu, WorldCacheStatsGpu};
use crate::shaders::world_cache::{COUNTERS, resolve};
use crate::{Error, KernelSet, pipeline};

/// Threads per resolve workgroup and workgroups per dispatch row (`world_cache/resolve`).
const RESOLVE_GROUP: u64 = 256;
const RESOLVE_ROW: u64 = 4096;

/// Largest [`WorldCacheSettings::capacity_log2`]: 2 GiB of cells.
pub const MAX_CAPACITY_LOG2: u32 = 26;

/// Experiment: samples of history a cell keeps while its light changes. Under 8 it doesn't settle,
/// so paths go on past it.
pub static CHANGED_TRIAL: AtomicU32 = AtomicU32::new(8);

/// Experiment: frames after a light's brightness changes in which cells keep little history (0 for
/// none); how many samples of it; and how many more, in percent, every frame after those.
/// Of the sparse paths that find no cell to end in, one in 2 to this many feeds that cell while the
/// cache forgets after lights changed, and for 7 views run no sparse paths then; and what that is in
/// this frame.
pub static FEED_TRIAL: AtomicU32 = AtomicU32::new(0);
pub(crate) static FEED_NOW: AtomicU32 = AtomicU32::new(0);
/// Experiment: `CACHE_YOUNG_AT`'s two bits and `CACHE_YOUNG_UPDATE` while the cache forgets after
/// lights changed, and in this frame.
pub static YOUNG_TRIAL: AtomicU32 = AtomicU32::new(0);
pub(crate) static YOUNG_NOW: AtomicU32 = AtomicU32::new(0);
/// Experiment: instead of keeping little history for some frames, cells keep this many percent of a
/// sample at the change alone, and paths end in them once they settled anew; 0 for not.
pub static FRESH_TRIAL: AtomicU32 = AtomicU32::new(0);
/// Experiment: with that, the samples a cell settles with in the 60 frames after the change.
pub static SETTLE_TRIAL: AtomicU32 = AtomicU32::new(8);
pub static HINT_TRIAL: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(4), AtomicU32::new(0)];

/// Experiment: the change of a cell's light, in percent of it, after which the cell takes the new
/// light over at once (0 for never), and the square of that change in hundredths of the variance of
/// its frames.
pub static SNAP_TRIAL: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(300)];

/// The world cache after one frame's resolve.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct WorldCacheStats {
    /// Cells the cache holds: 2^[`WorldCacheSettings::capacity_log2`].
    pub capacity: u32,
    /// Cells holding a key after the resolve.
    pub occupied: u32,
    /// Cells the resolve evicted.
    pub evicted: u32,
    /// Lookups that could end a path, by the views of the frame before.
    pub queries: u32,
    /// Those lookups that found a resolved cell.
    pub hits: u32,
    /// Samples update paths added, in the frame before.
    pub updates: u32,
    /// Samples whose cell's probe was full, so they were dropped.
    pub overflows: u32,
    /// The scale the resolve applied to every cell for a fall of the global light; 1 when it
    /// did not fall.
    pub rescale: f32,
    /// Directional illuminance at the first focus plus the dome's irradiance, lux.
    pub light_estimate: f32,
    /// Under [`crate::ViewLighting::sparse_paths`], the views' bounce hits that were opaque
    /// surfaces a path could end at, in the frame before.
    pub sparse_candidates: u32,
    /// Those whose paths ended there in their cell's light.
    pub sparse_ends: u32,
}

pub(crate) struct WorldCache {
    settings: WorldCacheSettings,
    checks: Allocation<u32>,
    accumulated: Allocation<[u32; 4]>,
    resolved: Allocation<[u32; 2]>,
    change: Allocation<u32>,
    premultiplied: Option<Premultiplied>,
    counters: Allocation<u32>,
    readback: Allocation<WorldCacheStatsGpu>,
    roots: Ring<WorldCacheGpu>,
    /// What `roots` holds.
    written: [Option<WorldCacheGpu>; FRAME_SLOTS],
    /// The frame of the lights' last change (`brightness_changed`).
    lights_changed: Option<u64>,
    resolve_roots: Ring<resolve::Root>,
    clear: bool,
    neural: Option<NeuralCache>,
    device: Device,
    asks: u64,
    /// Caches replaced at a frame, which lists recorded about then still read.
    old: Vec<(u64, NeuralCache)>,
}

/// The cache's light premultiplied by albedo, where a view's sparse paths asked for it.
struct Premultiplied {
    accumulated: Allocation<[u32; 4]>,
    /// Each cell's check and resolved light.
    resolved: Allocation<[u32; 2]>,
}

pub(crate) struct ResolvePipelines {
    begin: ComputePipeline,
    resolve: ComputePipeline,
    sweep: ComputePipeline,
    finish: ComputePipeline,
    train: TrainPipelines,
}

impl ResolvePipelines {
    pub(crate) fn new(device: &Device, kernels: &KernelSet) -> Result<Self, Error> {
        Ok(Self {
            begin: pipeline(device, kernels, &resolve::MODULE, "begin")?,
            resolve: pipeline(device, kernels, &resolve::MODULE, "resolve")?,
            sweep: pipeline(device, kernels, &resolve::MODULE, "sweep")?,
            finish: pipeline(device, kernels, &resolve::MODULE, "finish")?,
            train: TrainPipelines::new(device, kernels)?,
        })
    }
}

pub(crate) fn check_settings(settings: &WorldCacheSettings) -> Result<(), Error> {
    if !(3..=MAX_CAPACITY_LOG2).contains(&settings.capacity_log2) {
        return Err(Error::Settings(
            "world cache capacity_log2 must lie in 3..=26",
        ));
    }
    if settings.cell_lifetime > 255 {
        return Err(Error::Settings(
            "world cache cell_lifetime must be at most 255",
        ));
    }
    if !settings.update_block.is_power_of_two() || settings.update_block > 1 << 15 {
        return Err(Error::Settings(
            "world cache update_block must be a power of two no larger than 32768",
        ));
    }
    Ok(())
}

impl WorldCache {
    /// An empty cache for checked `settings`, which keeps light premultiplied by albedo where
    /// `premultiplied`; the first resolve clears its cells.
    pub(crate) fn new(
        device: &Device,
        settings: &WorldCacheSettings,
        premultiplied: bool,
    ) -> Result<Self, Error> {
        let capacity = 1u64 << settings.capacity_log2;
        let premultiplied = premultiplied
            .then(|| {
                Ok::<_, Error>(Premultiplied {
                    accumulated: device_local(
                        device,
                        capacity,
                        "world cache premultiplied samples",
                    )?,
                    resolved: device_local(device, capacity, "world cache premultiplied radiance")?,
                })
            })
            .transpose()?;
        Ok(Self {
            settings: *settings,
            checks: device_local(device, capacity, "world cache checks")?,
            accumulated: device_local(device, capacity, "world cache samples")?,
            resolved: device_local(device, capacity, "world cache radiance")?,
            change: device_local(device, capacity, "world cache change")?,
            premultiplied,
            counters: device_local(device, u64::from(COUNTERS), "world cache counters")?,
            readback: device.gpu_malloc(
                MemoryKind::Readback,
                FRAME_SLOTS as u64,
                "world cache stats readback",
            )?,
            roots: Ring::new(device, "world cache roots")?,
            written: [None; FRAME_SLOTS],
            lights_changed: None,
            resolve_roots: Ring::new(device, "world cache resolve roots")?,
            clear: true,
            neural: None,
            device: device.clone(),
            asks: u64::MAX,
            old: Vec::new(),
        })
    }

    pub(crate) fn settings(&self) -> &WorldCacheSettings {
        &self.settings
    }

    /// Whether the cache keeps light premultiplied by albedo.
    pub(crate) fn premultiplied(&self) -> bool {
        self.premultiplied.is_some()
    }

    /// Empties every cell at the next resolve.
    pub(crate) fn clear(&mut self) {
        self.clear = true;
    }

    /// Writes slot `slot`'s cache root for a frame focused on `focus` and records its
    /// resolve.
    pub(crate) fn record(
        &mut self,
        list: &mut CommandList<'_>,
        pipelines: &ResolvePipelines,
        slot: usize,
        scene: GpuPtr<SceneRoot>,
        focus: [f32; 3],
        frame: u64,
    ) {
        let s = &self.settings;
        let capacity = 1u64 << s.capacity_log2;
        let clear = std::mem::take(&mut self.clear);
        if clear {
            self.lights_changed = None;
        }
        if orr_scene::brightness_changed(focus, clear) {
            log::info!("lights changed at frame {frame}");
            self.lights_changed = Some(frame);
            orr_scene::LIGHTS_CHANGED.store(frame + 1, Ordering::Relaxed);
        }
        let [hint, hint_samples, grow] = [0, 1, 2].map(|k| HINT_TRIAL[k].load(Ordering::Relaxed));
        let since = match self.lights_changed {
            Some(at) if hint != 0 => (frame - at) as f32,
            _ => f32::INFINITY,
        };
        let past = (since - hint as f32).max(0.0);
        let kept = hint_samples as f32 + past * grow as f32 / 100.0;
        // Until cells may keep as much as ever.
        let fresh = FRESH_TRIAL.load(Ordering::Relaxed);
        let limits = fresh == 0 && past == 0.0 || grow != 0 && kept < s.max_temporal_samples;
        let hinted = fresh == 0 && since < if grow != 0 { 36.0 } else { hint as f32 };
        let feed = FEED_TRIAL.load(Ordering::Relaxed).min(7);
        FEED_NOW.store(if hinted { feed } else { 0 }, Ordering::Relaxed);
        let young = YOUNG_TRIAL.load(Ordering::Relaxed).min(7);
        let soon = hinted || fresh != 0 && since < 60.0;
        YOUNG_NOW.store(if soon { young } else { 0 }, Ordering::Relaxed);
        let settles = match fresh != 0 && since < 60.0 {
            true => SETTLE_TRIAL.load(Ordering::Relaxed) as f32,
            false => 8.0,
        };
        let mut neural_clear = clear;
        self.old.retain(|(replaced, _)| replaced + 8 > frame);
        if clear || self.asks != neural_cache::asks() {
            self.asks = neural_cache::asks();
            self.old.extend(self.neural.take().map(|n| (frame, n)));
            self.neural = NeuralCache::from_env(&self.device, list).expect("neural cache");
            neural_clear = true;
        }
        let step = if clear {
            1.0
        } else {
            neural_cache::STEP_TRIAL.swap(100, Ordering::Relaxed) as f32 / 100.0
        };
        let neural = self.neural.as_mut().map_or(GpuPtr::NULL, |n| {
            n.write(slot, frame, neural_clear, step, hinted)
        });
        let written = WorldCacheGpu {
            checks: self.checks.gpu(),
            accumulated: self.accumulated.gpu(),
            resolved: self.resolved.gpu(),
            change: self.change.gpu(),
            premultiplied_accumulated: self
                .premultiplied
                .as_ref()
                .map_or(GpuPtr::NULL, |p| p.accumulated.gpu()),
            premultiplied: self
                .premultiplied
                .as_ref()
                .map_or(GpuPtr::NULL, |p| p.resolved.gpu()),
            counters: self.counters.gpu(),
            focus,
            lod_scale: s.lod_scale,
            capacity_mask: (capacity - 1) as u32,
            base_cell_log2: s.base_cell_log2,
            places: GpuPtr::NULL,
            neural,
            settles,
            _pad0: 0,
        };
        let cache = self.roots.write(slot, written);
        self.written[slot] = Some(written);
        let groups = capacity.div_ceil(RESOLVE_GROUP);
        let rows = |groups: u64| {
            [
                groups.min(RESOLVE_ROW) as u32,
                groups.div_ceil(RESOLVE_ROW) as u32,
                1,
            ]
        };
        // The sweep takes the table in this many shares, one a frame.
        let shares = trial("ORR_EXP_CACHE_SWEEP")
            .map_or(1, u64::from)
            .clamp(1, groups);
        let share = groups.div_ceil(shares);
        let root = self.resolve_roots.write(
            slot,
            resolve::Root {
                cache,
                scene,
                stats: self.readback.gpu().offset(slot as u64),
                capacity: capacity as u32,
                cell_lifetime: s.cell_lifetime,
                max_temporal_samples: s.max_temporal_samples,
                clear: u32::from(clear),
                frame: frame as u32,
                step,
                changed_samples: CHANGED_TRIAL.load(Ordering::Relaxed) as f32,
                snap: SNAP_TRIAL[0].load(Ordering::Relaxed) as f32 / 100.0,
                snap_noise: SNAP_TRIAL[1].load(Ordering::Relaxed) as f32 / 100.0,
                hint: if limits { kept } else { 0.0 },
                fresh: if since == 0.0 {
                    fresh as f32 / 100.0
                } else {
                    0.0
                },
                sweep_first: (frame % shares * share) as u32,
                _pad0: 0,
                _pad1: 0,
            },
        );
        list.dispatch(&pipelines.begin, root, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&pipelines.resolve, root, rows(groups));
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&pipelines.sweep, root, rows(share));
        list.dispatch(&pipelines.finish, root, [1, 1, 1]);
        if let Some(n) = &mut self.neural {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            n.record(list, &pipelines.train, slot, neural_clear, step != 1.0);
        }
    }

    /// The cache as slot `slot`'s frame reads it.
    pub(crate) fn root(&self, slot: usize) -> GpuPtr<WorldCacheGpu> {
        self.roots.at(slot)
    }

    /// What [`Self::root`] points to.
    pub(crate) fn written(&self, slot: usize) -> Option<WorldCacheGpu> {
        self.written[slot]
    }

    pub(crate) fn stats(&self, slot: usize) -> WorldCacheStats {
        let s = self.readback.as_slice().unwrap()[slot];
        WorldCacheStats {
            capacity: 1 << self.settings.capacity_log2,
            occupied: s.occupied,
            evicted: s.evicted,
            queries: s.queries,
            hits: s.hits,
            updates: s.updates,
            overflows: s.overflows,
            rescale: s.rescale,
            light_estimate: s.light_estimate,
            sparse_candidates: s.sparse_candidates,
            sparse_ends: s.sparse_ends,
        }
    }
}

/// A number to try, from the environment.
pub(crate) fn trial(name: &str) -> Option<u32> {
    std::env::var(name)
        .ok()
        .map(|v| v.parse().unwrap_or_else(|_| panic!("{name}")))
}
