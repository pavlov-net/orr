//! The scene's world cache: its cells, the resolve that runs in the scene pass, and its
//! statistics.

use std::sync::atomic::{AtomicU32, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, Stages,
};
use orr_scene::SceneFeatures;

use crate::scene::{FRAME_SLOTS, Ring, ScenePass, WorldCacheSettings, device_local};
use crate::shaders::types::{WalkCount, WorldCacheGpu, WorldCacheStatsGpu};
use crate::shaders::world_cache::{
    CACHE_ANEW_FRAMES, CACHE_ANEW_SAMPLES, CACHE_RESPONSIVE_SAMPLES, CELLS_PER_WALK_COUNT,
    COUNTERS, resolve,
};
use crate::{Error, KernelSet, pipeline};

/// Threads per resolve workgroup and workgroups per dispatch row (`world_cache/resolve`).
const RESOLVE_GROUP: u64 = 256;
const RESOLVE_ROW: u64 = 4096;

/// Trials of the recorder: 0 for what the settings say.
#[doc(hidden)]
pub static CACHE_TRIALS: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
static KEEP_TRIAL: &AtomicU32 = &CACHE_TRIALS[0];
static LIFETIME_TRIAL: &AtomicU32 = &CACHE_TRIALS[1];
static SAMPLES_TRIAL: &AtomicU32 = &CACHE_TRIALS[2];
pub(crate) static UPDATE_BLOCK_TRIAL: &AtomicU32 = &CACHE_TRIALS[3];
static SUM_TRIAL: &AtomicU32 = &CACHE_TRIALS[4];
static FRESH_TRIAL: &AtomicU32 = &CACHE_TRIALS[5];

/// Largest [`WorldCacheSettings::capacity_log2`]: 2.25 GiB of cells.
pub const MAX_CAPACITY_LOG2: u32 = 26;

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
    walks: Allocation<WalkCount>,
    counters: Allocation<u32>,
    readback: Allocation<WorldCacheStatsGpu>,
    roots: Ring<WorldCacheGpu>,
    resolve_roots: Ring<resolve::Root>,
    clear: bool,
    /// [`orr_scene::LightTables::brightness_changes`] at the last resolve.
    brightness_changes: u32,
    /// Frames since they last changed.
    since_change: u32,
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
}

impl ResolvePipelines {
    pub(crate) fn new(device: &Device, kernels: &KernelSet) -> Result<Self, Error> {
        Ok(Self {
            begin: pipeline(device, kernels, &resolve::MODULE, "begin")?,
            resolve: pipeline(device, kernels, &resolve::MODULE, "resolve")?,
            sweep: pipeline(device, kernels, &resolve::MODULE, "sweep")?,
            finish: pipeline(device, kernels, &resolve::MODULE, "finish")?,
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
            walks: device_local(
                device,
                capacity / u64::from(CELLS_PER_WALK_COUNT),
                "walks through glass",
            )?,
            counters: device_local(device, u64::from(COUNTERS), "world cache counters")?,
            readback: device.gpu_malloc(
                MemoryKind::Readback,
                FRAME_SLOTS as u64,
                "world cache stats readback",
            )?,
            roots: Ring::new(device, "world cache roots")?,
            resolve_roots: Ring::new(device, "world cache resolve roots")?,
            clear: true,
            brightness_changes: 0,
            since_change: CACHE_ANEW_FRAMES,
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

    /// Writes slot `slot`'s cache root for the frame of `pass` and records its resolve.
    pub(crate) fn record(
        &mut self,
        list: &mut CommandList<'_>,
        pipelines: &ResolvePipelines,
        slot: usize,
        pass: &ScenePass,
    ) {
        let changes =
            std::mem::replace(&mut self.brightness_changes, pass.tables.brightness_changes);
        self.since_change = match changes == self.brightness_changes {
            true => self.since_change.saturating_add(1),
            false => 0,
        };
        let s = self.readback.as_slice().unwrap()[slot];
        static CALLS: AtomicU32 = AtomicU32::new(0);
        if std::env::var_os("ORR_CELLS_FED").is_some()
            && CALLS.fetch_add(1, Ordering::Relaxed) % 64 == 63
        {
            eprintln!(
                "cells {} updates {} sparse {}/{} fed {:?}",
                s.occupied, s.updates, s.sparse_ends, s.sparse_candidates, s.fed
            );
        }
        let anew = self.since_change < CACHE_ANEW_FRAMES;
        let s = &self.settings;
        let lifetime = match LIFETIME_TRIAL.load(Ordering::Relaxed) {
            0 => s.cell_lifetime,
            frames => frames,
        };
        let capacity = 1u64 << s.capacity_log2;
        let cache = self.roots.write(
            slot,
            WorldCacheGpu {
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
                walks: self.walks.gpu(),
                focus: pass.focus,
                lod_scale: s.lod_scale,
                capacity_mask: (capacity - 1) as u32,
                base_cell_log2: s.base_cell_log2,
                settles: if anew {
                    CACHE_ANEW_SAMPLES
                } else {
                    CACHE_RESPONSIVE_SAMPLES
                },
                // Well before the resolve evicts it, so a cell only the camera sees stays.
                idle: lifetime / 2 | SUM_TRIAL.load(Ordering::Relaxed) << 16,
            },
        );
        let root = self.resolve_roots.write(
            slot,
            resolve::Root {
                cache,
                scene: pass.scene,
                stats: self.readback.gpu().offset(slot as u64),
                capacity: capacity as u32,
                cell_lifetime: lifetime
                    | match FRESH_TRIAL.load(Ordering::Relaxed) {
                        0 => 0xffff,
                        frames => frames,
                    } << 16,
                max_temporal_samples: match SAMPLES_TRIAL.load(Ordering::Relaxed) {
                    0 => s.max_temporal_samples,
                    samples => samples as f32,
                },
                clear: u32::from(std::mem::take(&mut self.clear)),
                frame: pass.frame as u32,
                lights_changed: u32::from(self.since_change == 0),
                folds: u32::from(pass.features.contains(SceneFeatures::INTERIORS)),
                keep_frames: KEEP_TRIAL.load(Ordering::Relaxed) as f32,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let groups = capacity.div_ceil(RESOLVE_GROUP);
        let grid = [
            groups.min(RESOLVE_ROW) as u32,
            groups.div_ceil(RESOLVE_ROW) as u32,
            1,
        ];
        list.dispatch(&pipelines.begin, root, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&pipelines.resolve, root, grid);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&pipelines.sweep, root, grid);
        list.dispatch(&pipelines.finish, root, [1, 1, 1]);
    }

    /// The cache as slot `slot`'s frame reads it.
    pub(crate) fn root(&self, slot: usize) -> GpuPtr<WorldCacheGpu> {
        self.roots.at(slot)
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
