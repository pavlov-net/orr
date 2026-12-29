//! The scene's world cache: its cells, the resolve that runs in the scene pass, and its
//! statistics.

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, PipelineJobs,
    Stages,
};
use orr_scene::SceneFeatures;

use crate::scene::{FRAME_SLOTS, Ring, ScenePass, WorldCacheSettings, device_local};
use crate::shaders::types::{WalkCount, WorldCacheGpu, WorldCacheStatsGpu};
use crate::shaders::world_cache::{
    CACHE_ANEW_FRAMES, CACHE_ANEW_SAMPLES, CACHE_SETTLED_SAMPLES, CELLS_PER_WALK_COUNT, COUNTERS,
    resolve,
};
use crate::{Error, KernelSet, job};

/// Threads per resolve workgroup and workgroups per dispatch row (`world_cache/resolve`).
const RESOLVE_GROUP: u64 = 256;
const RESOLVE_ROW: u64 = 4096;

/// The dispatch of `groups` workgroups of cells.
fn resolve_grid(groups: u64) -> [u32; 3] {
    [
        groups.min(RESOLVE_ROW) as u32,
        groups.div_ceil(RESOLVE_ROW) as u32,
        1,
    ]
}

/// Largest [`WorldCacheSettings::capacity_log2`]: 2.25 GiB of cells.
pub const MAX_CAPACITY_LOG2: u32 = 26;

/// The world cache after one frame's scene pass, which resolves it at
/// [`WorldCacheSettings::update_rate`].
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct WorldCacheStats {
    /// Cells the cache holds: 2^[`WorldCacheSettings::capacity_log2`].
    pub capacity: u32,
    /// Cells holding a key after the last resolve.
    pub occupied: u32,
    /// Cells that resolve evicted.
    pub evicted: u32,
    /// Lookups that could end a path, by the views of the frame before.
    pub queries: u32,
    /// Those lookups that found a resolved cell.
    pub hits: u32,
    /// Samples update paths added, in the frame before.
    pub updates: u32,
    /// Samples whose cell's probe was full, so they were dropped.
    pub overflows: u32,
    /// The scale the last resolve applied to every cell for a fall of the global light; 1 when it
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
    premultiplied: Option<Premultiplied>,
    walks: Allocation<WalkCount>,
    counters: Allocation<u32>,
    readback: Allocation<WorldCacheStatsGpu>,
    roots: Ring<WorldCacheGpu>,
    resolve_roots: Ring<resolve::Root>,
    clear: bool,
    /// [`orr_scene::LightTables::brightness_changes`] at the last scene pass.
    brightness_changes: u32,
    pace: Pace,
    /// Frames since they last changed with light in the cache, or [`CACHE_ANEW_FRAMES`] and more.
    since_change: u32,
    /// The four above as the last scene pass found them.
    found: (bool, u32, Pace, u32),
}

/// The most frames from one update of the cache to the next, so that it keeps up with a view that
/// moves in real time while the consumer's clock runs slow.
const MAX_UPDATE_FRAMES: u64 = 4;

/// Where a frame lies among those that update the cache.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Turn {
    /// The scene's frame before updated it, or this is the first.
    Follows,
    /// It updates the cache, and the frame before didn't.
    Resumes,
    /// Neither it nor the frame before does.
    Between,
}

/// Which frames update the cache.
#[derive(Clone, Copy, Default)]
struct Pace {
    /// Seconds since an update was last due, below 0 where the last came early.
    waited: f32,
    /// The scene's last frame.
    frame: u64,
    /// The last that updated the cache.
    updated: u64,
    /// How many have.
    updates: u64,
}

impl Pace {
    /// Takes frame `frame`, `delta` seconds after the one before, which updates the cache where it
    /// is the nearest to when one of `rate` updates a second is due, or with `always`.
    fn next(&mut self, frame: u64, delta: f32, rate: f32, always: bool) -> Turn {
        // A scene that no view shows in a frame has no pass then.
        let delta = delta * frame.saturating_sub(self.frame) as f32;
        self.waited += delta;
        let interval = rate.recip();
        let due = delta <= 0.0
            || self.waited + 0.5 * delta >= interval
            || frame.saturating_sub(self.updated) >= MAX_UPDATE_FRAMES;
        if due {
            self.waited -= interval;
            // Farther off, past rounding, the frame came later than one does at this rate.
            if self.waited.abs() > 0.501 * delta {
                self.waited = 0.0;
            }
        }
        let updates = due || always;
        let turn = match (self.updated == self.frame, updates) {
            (true, _) => Turn::Follows,
            (false, true) => Turn::Resumes,
            (false, false) => Turn::Between,
        };
        self.frame = frame;
        if updates {
            self.updated = frame;
            self.updates += 1;
        }
        turn
    }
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
    pub(crate) fn new(jobs: &PipelineJobs, kernels: &KernelSet) -> Result<Self, Error> {
        Ok(Self {
            begin: job(jobs, kernels, &resolve::MODULE, "begin")?,
            resolve: job(jobs, kernels, &resolve::MODULE, "resolve")?,
            sweep: job(jobs, kernels, &resolve::MODULE, "sweep")?,
            finish: job(jobs, kernels, &resolve::MODULE, "finish")?,
        })
    }
}

pub(crate) fn check_settings(settings: &WorldCacheSettings) -> Result<(), Error> {
    if !(3..=MAX_CAPACITY_LOG2).contains(&settings.capacity_log2) {
        return Err(Error::Settings(
            "world cache capacity_log2 must lie in 3..=26",
        ));
    }
    if settings.update_rate.is_nan() || settings.update_rate <= 0.0 {
        return Err(Error::Settings("world cache update_rate must be above 0"));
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
            pace: Pace::default(),
            since_change: CACHE_ANEW_FRAMES,
            found: (true, 0, Pace::default(), CACHE_ANEW_FRAMES),
        })
    }

    pub(crate) fn settings(&self) -> &WorldCacheSettings {
        &self.settings
    }

    /// Whether the cache keeps light premultiplied by albedo.
    pub(crate) fn premultiplied(&self) -> bool {
        self.premultiplied.is_some()
    }

    /// [`orr_scene::LightTables::brightness_changes`] at the last scene pass.
    pub(crate) fn brightness_changes(&self) -> u32 {
        self.brightness_changes
    }

    /// Empties every cell at the next resolve.
    pub(crate) fn clear(&mut self) {
        self.clear = true;
    }

    /// The last frame that resolved the cache.
    pub(crate) fn updated(&self) -> u64 {
        self.pace.updated
    }

    /// Takes back the last [`Self::record`], whose frame was never submitted.
    pub(crate) fn lost(&mut self) {
        let (cleared, changes, pace, since) = self.found;
        self.clear |= cleared;
        self.brightness_changes = changes;
        self.pace = pace;
        self.since_change = since;
    }

    /// Writes slot `slot`'s cache root for the frame of `pass` and records its resolve, where the
    /// frame is due for one.
    pub(crate) fn record(
        &mut self,
        list: &mut CommandList<'_>,
        pipelines: &ResolvePipelines,
        slot: usize,
        pass: &ScenePass,
    ) -> Turn {
        self.found = (
            self.clear,
            self.brightness_changes,
            self.pace,
            self.since_change,
        );
        let changes =
            std::mem::replace(&mut self.brightness_changes, pass.tables.brightness_changes);
        let clear = std::mem::take(&mut self.clear);
        self.since_change = if clear {
            // Nothing in it is out of date.
            CACHE_ANEW_FRAMES
        } else if changes == self.brightness_changes {
            self.since_change.saturating_add(1)
        } else {
            0
        };
        let anew = self.since_change < CACHE_ANEW_FRAMES;
        // Paths that feed the cache in every frame add light to it from before and after a fall
        // of the global light, which one resolve would scale alike.
        let always = clear || anew || self.premultiplied.is_some();
        let turn = self
            .pace
            .next(pass.frame, pass.delta, self.settings.update_rate, always);
        let s = &self.settings;
        let capacity = 1u64 << s.capacity_log2;
        let cache = self.roots.write(
            slot,
            WorldCacheGpu {
                checks: self.checks.gpu(),
                accumulated: self.accumulated.gpu(),
                resolved: self.resolved.gpu(),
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
                    CACHE_SETTLED_SAMPLES
                },
                // Well before the resolve evicts it, so a cell only the camera sees stays.
                idle: s.cell_lifetime / 2,
            },
        );
        let groups = capacity.div_ceil(RESOLVE_GROUP);
        let swept = groups.div_ceil(u64::from(resolve::SWEEP_TURNS));
        let root = self.resolve_roots.write(
            slot,
            resolve::Root {
                cache,
                scene: pass.scene,
                stats: self.readback.gpu().offset(slot as u64),
                capacity: capacity as u32,
                cell_lifetime: s.cell_lifetime,
                max_temporal_samples: s.max_temporal_samples,
                clear: u32::from(clear),
                updates: self.pace.updates as u32,
                lights_changed: u32::from(self.since_change == 0),
                folds: u32::from(pass.features.contains(SceneFeatures::INTERIORS)),
                // The next part each time.
                sweep_first: (self.pace.updates * swept % groups * RESOLVE_GROUP) as u32,
                _pad1: 0,
                _pad2: 0,
            },
        );
        if self.pace.updated == pass.frame {
            list.dispatch(&pipelines.begin, root, [1, 1, 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch(&pipelines.resolve, root, resolve_grid(groups));
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch(&pipelines.sweep, root, resolve_grid(swept));
        }
        list.dispatch(&pipelines.finish, root, [1, 1, 1]);
        turn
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Of the frames from 1 to `last` at `fps` that the scene is in, one in `each`, those that
    /// update the cache 60 times a second.
    fn updates(fps: f32, each: u64, last: u64) -> Vec<u64> {
        let mut pace = Pace::default();
        (1..=last)
            .filter(|frame| frame % each == 0)
            .filter(|&frame| {
                pace.next(frame, fps.recip(), 60.0, false);
                pace.updated == frame
            })
            .collect()
    }

    #[test]
    fn updates_keep_to_their_rate() {
        assert_eq!(updates(30.0, 1, 4), [1, 2, 3, 4]);
        assert_eq!(updates(60.0, 1, 4), [1, 2, 3, 4]);
        assert_eq!(updates(120.0, 1, 8), [2, 4, 6, 8]);
        assert_eq!(updates(240.0, 1, 12), [4, 8, 12]);
        for fps in [75, 90, 144, 150, 165, 200] {
            assert_eq!(updates(fps as f32, 1, 10 * fps).len(), 600, "{fps} fps");
        }
    }

    #[test]
    fn a_slow_clock_still_updates_every_fourth_frame() {
        assert_eq!(updates(6000.0, 1, 12), [4, 8, 12]);
    }

    #[test]
    fn a_scene_shown_in_some_frames_updates_by_the_time_between_them() {
        assert_eq!(updates(120.0, 2, 8), [2, 4, 6, 8]);
        assert_eq!(updates(240.0, 2, 12), [4, 8, 12]);
    }

    #[test]
    fn one_frame_follows_each_update() {
        let mut pace = Pace::default();
        let mut next = |frame, always| pace.next(frame, 1.0 / 240.0, 60.0, always);
        assert_eq!(next(1, false), Turn::Follows);
        let turns = [2, 3, 4, 5, 6, 7, 8, 9].map(|f| next(f, false));
        let once = [Turn::Between, Turn::Between, Turn::Resumes, Turn::Follows];
        assert_eq!(turns, [once, once].concat()[..]);
        let turns = [10, 11, 12].map(|f| next(f, true));
        assert_eq!(turns, [Turn::Resumes, Turn::Follows, Turn::Follows]);
    }
}
