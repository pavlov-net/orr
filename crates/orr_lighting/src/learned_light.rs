//! What a view's learned light ([`ViewLighting::learned_light`](crate::ViewLighting::learned_light))
//! keeps, and the work past the view's paths that adds the network's light and teaches it.

use orr_gpu::{Allocation, CommandList, Device, GpuPtr, Hazards, MemoryKind, Stages};
use orr_scene::SceneRoot;

use crate::Error;
use crate::nn::{Learner, Step};
use crate::scene::{FRAME_SLOTS, Ring, SceneLighting, device_local};
use crate::shaders::learned_light::train::{KEEP_SQUARES_BUSY, PARTS, RATE, Root};
use crate::shaders::learned_light::{
    LEARNED_BATCH, LEARNED_BUSY, LEARNED_ENTRIES, LEARNED_INPUTS, LEARNED_LAYERS, LEARNED_OUTPUTS,
    LEARNED_READS, LEARNED_TILE, LEARNED_WARMS, LEARNED_WIDTH,
};
use crate::shaders::nn::learn::NET_KEEP_SQUARES;
use crate::shaders::types::{
    LearnedLightGpu, LearnedSample, LearnedState, LearnedSurface, LearnedTile, PathRoot,
};
use crate::support::{Masked, SupportSet};

/// Frames in which every pixel's path runs whole while the network learns a view it doesn't know.
const WARM_FRAMES: u32 = 64;
/// Frames of more steps and shorter means after the scene's lights change.
const BUSY_FRAMES: u32 = 32;
/// Steps a frame while the network learns a new view, in the busy frames, and in the others.
const MOST_STEPS: u32 = 8;
const BUSY_STEPS: u32 = 4;
const STEPS: u32 = 1;
/// How many times as much light as when it last did or as little the sky must give for the network to
/// take it for a change of the lights.
const SKY_CHANGE: f32 = 1.5;
/// The share of the running means of the weights that a step keeps, at rest and in a busy frame.
const KEEP_WEIGHTS: f32 = 0.99;
const KEEP_WEIGHTS_BUSY: f32 = 0.95;

/// The samples kept for a step, over those it takes (`learned_capacity`).
const fn capacity(steps: u32) -> u32 {
    steps * LEARNED_BATCH / 4 * 5
}

/// A view's network with what it learns from and answers for.
pub(crate) struct LearnedLight {
    learner: Learner,
    surfaces: Allocation<LearnedSurface>,
    tiles: Allocation<LearnedTile>,
    state: Allocation<LearnedState>,
    /// `state` as the last frame of each frame slot left it.
    seen: Allocation<LearnedState>,
    samples: Allocation<LearnedSample>,
    features: Allocation<[u16; 4]>,
    trained: Allocation<[f32; 4]>,
    stamps: Allocation<u32>,
    list: Allocation<u32>,
    roots: Ring<LearnedLightGpu>,
    extent: [u32; 2],
    /// The tiles in a row and the rows.
    grid: [u32; 2],
    /// Frames that teach the network until the paths leave light to it, and frames until those after a
    /// change of the lights are over.
    warm: u32,
    busy: u32,
    /// The scene's [`brightness_changes`](SceneLighting::brightness_changes) at the last frame.
    brightness_changes: u32,
    /// The sky's light at its last change ([`SKY_CHANGE`]), once the network has learned.
    sky: Option<f32>,
    /// Steps the network had taken in the last frame of `seen`.
    taught: u32,
    /// No frame has filled its memory yet.
    new: bool,
    steps: u32,
}

impl LearnedLight {
    /// For a view of `scene` of `extent` pixels. Records the upload of the network into `list`, ahead
    /// of the compute work that [`Self::begin`] records.
    pub(crate) fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        scene: &SceneLighting,
        extent: [u32; 2],
    ) -> Result<Self, Error> {
        let mut sizes = [LEARNED_WIDTH as usize; LEARNED_LAYERS as usize + 2];
        sizes[0] = LEARNED_INPUTS as usize;
        sizes[LEARNED_LAYERS as usize + 1] = LEARNED_OUTPUTS as usize;
        let grid = extent.map(|e| e.div_ceil(LEARNED_TILE));
        let tiles = u64::from(grid[0]) * u64::from(grid[1]);
        let entries = u64::from(LEARNED_ENTRIES);
        let slots = FRAME_SLOTS as u64;
        let mut seen = device.gpu_malloc(MemoryKind::Readback, slots, "learned light readback")?;
        seen.as_mut_slice()
            .expect("readback memory is mapped")
            .fill(bytemuck::Zeroable::zeroed());
        Ok(Self {
            learner: Learner::new(device, list, &sizes, LEARNED_BATCH)?,
            surfaces: device_local(
                device,
                tiles * u64::from(LEARNED_TILE * LEARNED_TILE),
                "learned light surfaces",
            )?,
            tiles: device_local(device, tiles, "learned light tiles")?,
            state: device_local(device, 1, "learned light state")?,
            seen,
            samples: device_local(
                device,
                u64::from(capacity(MOST_STEPS)),
                "learned light samples",
            )?,
            features: device_local(device, entries, "learned light features")?,
            trained: device_local(
                device,
                u64::from(PARTS) * entries,
                "learned light training features",
            )?,
            stamps: device_local(device, 2 * entries, "learned light stamps")?,
            list: device_local(device, u64::from(LEARNED_READS), "learned light entries")?,
            roots: Ring::new(device, "learned light roots")?,
            extent,
            grid,
            warm: WARM_FRAMES,
            busy: 0,
            brightness_changes: scene.brightness_changes(),
            sky: None,
            taught: 0,
            new: true,
            steps: MOST_STEPS,
        })
    }

    /// Starts frame `frame`: records what fills new memory by the kernels of `set`, ahead of the
    /// view's paths, and gives what those take. After a `cut` the network has yet to learn what the
    /// view shows.
    pub(crate) fn begin(
        &mut self,
        list: &mut CommandList<'_>,
        set: &SupportSet,
        (scene, tables): (&SceneLighting, GpuPtr<SceneRoot>),
        frame: u64,
        cut: bool,
    ) -> GpuPtr<LearnedLightGpu> {
        let slot = (frame % FRAME_SLOTS as u64) as usize;
        let seen = self.seen.as_slice().expect("readback memory is mapped")[slot];
        if std::mem::replace(&mut self.taught, seen.step) != seen.step {
            self.warm = self.warm.saturating_sub(1);
        }
        if cut {
            self.warm = WARM_FRAMES;
        }
        let changes = scene.brightness_changes();
        let mut changed = std::mem::replace(&mut self.brightness_changes, changes) != changes;
        if seen.step > 0 {
            let last = *self.sky.get_or_insert(seen.sky);
            if last.max(seen.sky) > SKY_CHANGE * last.min(seen.sky) {
                self.sky = Some(seen.sky);
                changed = true;
            }
        }
        if changed {
            self.busy = BUSY_FRAMES;
        }
        let warms = self.warm > 0;
        let busy = self.busy > 0;
        self.steps = if warms {
            MOST_STEPS
        } else if busy {
            BUSY_STEPS
        } else {
            STEPS
        };
        let light = self.roots.write(
            slot,
            LearnedLightGpu {
                scene: tables,
                net: self.learner.network(),
                learner: self.learner.gpu(),
                surfaces: self.surfaces.gpu(),
                tiles: self.tiles.gpu(),
                state: self.state.gpu(),
                samples: self.samples.gpu(),
                features: self.features.gpu().cast(),
                trained: self.trained.gpu().cast(),
                stamps: self.stamps.gpu(),
                list: self.list.gpu(),
                columns: self.grid[0],
                rows: self.grid[1],
                steps: self.steps,
                flags: if warms { LEARNED_WARMS } else { 0 } | if busy { LEARNED_BUSY } else { 0 },
            },
        );
        if std::mem::take(&mut self.new) {
            list.begin_pass("learned light reset", false);
            list.barrier(
                Stages::TRANSFER,
                Stages::COMPUTE | Stages::RAY,
                Hazards::empty(),
            );
            let entries = [LEARNED_ENTRIES, 1];
            run(list, set, Masked::LearnedReset, light, 0, entries);
            let pixels = self.grid.map(|n| n * LEARNED_TILE);
            run(list, set, Masked::LearnedClear, light, 0, pixels);
            list.barrier(
                Stages::COMPUTE,
                Stages::COMPUTE | Stages::RAY,
                Hazards::empty(),
            );
            list.end_pass();
        }
        light
    }

    /// Adds the network's light to the view of `paths`, whose paths are done and ordered before
    /// compute work, by the kernels of `set`.
    pub(crate) fn answer(&self, list: &mut CommandList<'_>, set: &SupportSet, paths: &PathRoot) {
        dispatch(list, set, Masked::LearnedAnswer, paths, self.extent);
    }

    /// Teaches the network what the paths found, past [`Self::answer`], and ends the frame.
    pub(crate) fn learn(
        &mut self,
        list: &mut CommandList<'_>,
        set: &SupportSet,
        light: GpuPtr<LearnedLightGpu>,
        frame: u64,
    ) {
        let next = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let run = |list: &mut CommandList<'_>, k, step, threads: u32| {
            run(list, set, k, light, step, [threads, 1]);
        };
        next(list);
        let samples = capacity(self.steps);
        run(list, Masked::LearnedMeasure, 0, samples);
        next(list);
        run(list, Masked::LearnedBegin, 0, 1);
        next(list);
        let tiles = self.grid[0] * self.grid[1];
        run(list, Masked::LearnedFold, 0, tiles);
        let busy = self.busy > 0;
        let state = self.state.gpu();
        let batch = state
            .cast::<u8>()
            .offset(std::mem::offset_of!(LearnedState, batch) as u64)
            .cast();
        for step in 0..self.steps {
            run(list, Masked::LearnedGradients, step, LEARNED_BATCH);
            next(list);
            run(list, Masked::LearnedStepFeatures, step, LEARNED_READS);
            self.learner.step(
                list,
                set,
                Step {
                    batch,
                    rate: RATE,
                    keep: if busy {
                        KEEP_WEIGHTS_BUSY
                    } else {
                        KEEP_WEIGHTS
                    },
                    keep_squares: if busy {
                        KEEP_SQUARES_BUSY
                    } else {
                        NET_KEEP_SQUARES
                    },
                    publish: step + 1 == self.steps,
                },
            );
            run(list, Masked::LearnedNextStep, step, 1);
            next(list);
        }
        self.busy = self.busy.saturating_sub(1);
        list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        list.copy(
            self.seen.gpu().offset(frame % FRAME_SLOTS as u64).cast(),
            state.cast(),
            size_of::<LearnedState>() as u64,
        );
        list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    }
}

/// Records `kernel` of `set` for `threads`.
fn dispatch<R: bytemuck::Pod>(
    list: &mut CommandList<'_>,
    set: &SupportSet,
    kernel: Masked,
    root: &R,
    threads: [u32; 2],
) {
    let kernel = set.get(kernel).expect("a set with learned light's kernels");
    let [x, y, _] = kernel.workgroup();
    let groups = [threads[0].div_ceil(x), threads[1].div_ceil(y), 1];
    list.dispatch_inline(kernel, root, groups);
}

/// [`dispatch`] of a kernel of `train.slang`.
fn run(
    list: &mut CommandList<'_>,
    set: &SupportSet,
    kernel: Masked,
    light: GpuPtr<LearnedLightGpu>,
    step: u32,
    threads: [u32; 2],
) {
    let root = Root {
        light,
        step,
        reserved: 0,
    };
    dispatch(list, set, kernel, &root, threads);
}
