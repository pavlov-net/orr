//! The neural radiance cache: its network, features and samples, and its training in the scene
//! pass. An experiment that environment variables turn on.

use std::collections::BTreeMap;
use std::sync::Mutex;

use orr_gpu::{
    Allocation, CommandList, ComponentType, ComputePipeline, Device, GpuPtr, Hazards, MATRIX_ALIGN,
    MatrixConversion, MatrixFormat, MatrixLayout, MemoryKind, Stages,
};

use crate::scene::{FRAME_SLOTS, Ring, Roots, device_local};
use crate::shaders::neural_cache::train;
use crate::shaders::neural_tables::{
    NEURAL_AT_1, NEURAL_AT_2, NEURAL_BOUNCE_COLUMNS, NEURAL_BOUNCE_ROWS, NEURAL_INPUTS,
    NEURAL_WEIGHTS, NEURAL_WIDTH, SHADOW_CELLS, TABLE_ALL_CELLS, TABLE_COLUMNS, TABLE_ROWS,
};
use crate::shaders::types::{NeuralCacheGpu, NeuralSample, NeuralState};
use crate::{Error, KernelSet, pipeline};

/// Settings that replace the environment's, by the names there without `ORR_NRC_` in lower case, and
/// how many times they changed.
static ASKED: Mutex<(BTreeMap<String, String>, u64)> = Mutex::new((BTreeMap::new(), 0));

/// Makes the next frame's cache anew by `asked`, whose key `mode` is `ORR_NRC`.
pub fn ask(asked: BTreeMap<String, String>) {
    let mut held = ASKED.lock().unwrap();
    if held.0 != asked {
        *held = (asked, held.1 + 1);
    }
}

pub(crate) fn asks() -> u64 {
    ASKED.lock().unwrap().1
}

/// Steps a frame at most.
const MAX_STEPS: usize = 16;
const STATS: usize = 4;

/// Outputs, inputs and first weight of each layer.
const LAYERS: [[u32; 3]; 3] = [
    [NEURAL_WIDTH, NEURAL_INPUTS, 0],
    [NEURAL_WIDTH, NEURAL_WIDTH, NEURAL_AT_1],
    [4, NEURAL_WIDTH, NEURAL_AT_2],
];

fn fast_format() -> MatrixFormat {
    MatrixFormat::new(ComponentType::F16, MatrixLayout::InferencingOptimal)
}

struct Settings {
    mode: u32,
    entries_log2: u32,
    base_log2: i32,
    lod_scale: f32,
    smoothest: f32,
    steps: u32,
    batch: u32,
    rate: f32,
    mean: f32,
    floor: f32,
    seed: u32,
    report: bool,
    /// Bounces the table's finest voxels remember.
    most: f32,
    /// The share of the shadow rays the table knows that is traced, and its cells' size
    /// (NEURAL_SHADOWS).
    shadow_keep: f32,
    shadow_size: i32,
    /// How far above the table's light one bounce may be before a wider voxel takes the rest, and how
    /// many doublings wider.
    brightest: f32,
    wide: u32,
    /// Edges of the finest voxel within which a bounce is traced (NEURAL_TABLE_FAR).
    near: f32,
    /// Draws a diffuse ray is taken from by the network (NEURAL_GUIDE).
    guide: u32,
    /// Train on frames of this index and below alone.
    until: u64,
}

pub(crate) struct NeuralCache {
    settings: Settings,
    weights: Allocation<[u16; 4]>,
    columns: Allocation<[u16; 4]>,
    /// The layers for cooperative vectors and each one's byte offset, where the device has them.
    fast: Option<(Allocation<u8>, [u32; 3])>,
    features: Allocation<[u16; 4]>,
    samples: Allocation<NeuralSample>,
    state: Allocation<NeuralState>,
    trained_weights: Allocation<[f32; 4]>,
    trained_features: Allocation<[f32; 4]>,
    stamps: Allocation<u32>,
    list: Allocation<u32>,
    bounces: Allocation<u32>,
    table: Allocation<[f32; 4]>,
    shadows: Allocation<u32>,
    keys: Allocation<u32>,
    starts: Allocation<[u32; 4]>,
    readback: Allocation<f32>,
    roots: Ring<NeuralCacheGpu>,
    train_roots: Roots<train::Root, { FRAME_SLOTS * MAX_STEPS }>,
    trains: bool,
}

pub(crate) struct TrainPipelines {
    reset: ComputePipeline,
    measure: ComputePipeline,
    begin: ComputePipeline,
    gradients: ComputePipeline,
    step_weights: ComputePipeline,
    step_features: ComputePipeline,
    next_step: ComputePipeline,
    publish: ComputePipeline,
    forget: ComputePipeline,
}

impl TrainPipelines {
    pub(crate) fn new(device: &Device, kernels: &KernelSet) -> Result<Self, Error> {
        let kernel = |name| pipeline(device, kernels, &train::MODULE, name);
        Ok(Self {
            reset: kernel("reset")?,
            measure: kernel("measure")?,
            begin: kernel("begin")?,
            gradients: kernel("gradients")?,
            step_weights: kernel("step_weights")?,
            step_features: kernel("step_features")?,
            next_step: kernel("next_step")?,
            publish: kernel("publish")?,
            forget: kernel("forget")?,
        })
    }
}

fn var<T: std::str::FromStr>(name: &str, default: T) -> T {
    let key = name
        .strip_prefix("ORR_NRC_")
        .map_or_else(|| "mode".into(), str::to_lowercase);
    let asked = ASKED.lock().unwrap().0.get(&key).cloned();
    asked
        .or_else(|| std::env::var(name).ok())
        .filter(|v| !v.is_empty())
        .map_or(default, |v| {
            v.parse()
                .unwrap_or_else(|_| panic!("{name} can't be {v:?}"))
        })
}

impl NeuralCache {
    /// The cache `ORR_NRC` asks for: `NEURAL_*` mode bits, none without it.
    pub(crate) fn from_env(device: &Device) -> Result<Option<Self>, Error> {
        if var("ORR_NRC", 0) == 0 {
            return Ok(None);
        }
        let settings = Settings {
            mode: var("ORR_NRC", 1),
            entries_log2: var("ORR_NRC_ENTRIES", 20),
            base_log2: var("ORR_NRC_BASE", -5),
            lod_scale: var("ORR_NRC_LOD", 3.75),
            smoothest: var("ORR_NRC_SMOOTHEST", 0.0),
            steps: var("ORR_NRC_STEPS", 4),
            batch: var("ORR_NRC_BATCH", 4096),
            rate: var("ORR_NRC_RATE", 1e-2),
            mean: var("ORR_NRC_MEAN", 0.99),
            floor: var("ORR_NRC_FLOOR", 0.01),
            seed: var("ORR_NRC_SEED", 0),
            guide: var("ORR_NRC_GUIDE", 4),
            most: var("ORR_NRC_MOST", 16384.0),
            shadow_keep: var("ORR_NRC_SHADOW_KEEP", 0.25),
            shadow_size: var("ORR_NRC_SHADOW_SIZE", 2),
            brightest: var("ORR_NRC_BRIGHTEST", 30.0),
            wide: var("ORR_NRC_WIDE", 3),
            near: var("ORR_NRC_NEAR", 4.0),
            report: var("ORR_NRC_REPORT", 0) != 0,
            until: var("ORR_NRC_UNTIL", u64::MAX),
        };
        assert!((1..=MAX_STEPS as u32).contains(&settings.steps));
        let entries = 1u64 << settings.entries_log2;
        let capacity = u64::from(settings.steps * settings.batch) * 5 / 4;
        let weights = u64::from(NEURAL_WEIGHTS);
        let read = u64::from(settings.batch) * 6;
        let fast = if device.caps().kernels.cooperative_vectors {
            let mut size = 0;
            let mut offsets = [0; 3];
            for (at, [rows, columns, _]) in offsets.iter_mut().zip(LAYERS) {
                *at = size as u32;
                size += device
                    .matrix_bytes(rows, columns, fast_format())?
                    .next_multiple_of(MATRIX_ALIGN);
            }
            Some((
                device_local(device, size, "neural cache matrices")?,
                offsets,
            ))
        } else {
            None
        };
        Ok(Some(Self {
            weights: device_local(device, weights, "neural cache weights")?,
            columns: device_local(device, weights, "neural cache weight columns")?,
            fast,
            features: device_local(device, entries, "neural cache features")?,
            samples: device_local(device, capacity, "neural cache samples")?,
            state: device_local(device, 1, "neural cache state")?,
            trained_weights: device_local(device, 5 * weights, "neural cache trained weights")?,
            trained_features: device_local(device, 4 * entries, "neural cache trained features")?,
            stamps: device_local(device, entries, "neural cache stamps")?,
            list: device_local(device, read, "neural cache read entries")?,
            table: device_local(device, u64::from(TABLE_ALL_CELLS), "bounce table")?,
            keys: device_local(device, u64::from(TABLE_ALL_CELLS), "bounce table keys")?,
            shadows: device_local(device, u64::from(SHADOW_CELLS), "shadow table")?,
            starts: device_local(
                device,
                2 * u64::from(TABLE_COLUMNS * TABLE_ROWS),
                "bounce table starts",
            )?,
            bounces: device_local(
                device,
                2 * u64::from(NEURAL_BOUNCE_COLUMNS * NEURAL_BOUNCE_ROWS),
                "neural cache bounces",
            )?,
            readback: device.gpu_malloc(
                MemoryKind::Readback,
                (FRAME_SLOTS * STATS) as u64,
                "neural cache readback",
            )?,
            roots: Ring::new(device, "neural cache roots")?,
            train_roots: Roots::new(device, "neural cache train roots")?,
            settings,
            trains: true,
        }))
    }

    /// Writes slot `slot`'s roots.
    pub(crate) fn write(&mut self, slot: usize, frame: u64, clear: bool) -> GpuPtr<NeuralCacheGpu> {
        let s = &self.settings;
        if s.report && frame % 32 == 0 {
            let r = &self.readback.as_slice().unwrap()[slot * STATS..][..STATS];
            log::info!(
                "neural cache frame {frame}: offered {} trained on {} scale {:.4e} loss {:.4}",
                r[0],
                r[1],
                r[2],
                r[3]
            );
        }
        let entries = 1u32 << s.entries_log2;
        let cache = self.roots.write(
            slot,
            NeuralCacheGpu {
                weights: self.weights.gpu().cast(),
                features: self.features.gpu().cast(),
                samples: self.samples.gpu(),
                state: self.state.gpu(),
                columns: self.columns.gpu().cast(),
                fast: self.fast.as_ref().map_or(0, |(m, _)| m.gpu().address().0),
                entry_mask: entries - 1,
                capacity: s.steps * s.batch * 5 / 4,
                base_log2: s.base_log2,
                lod_scale: s.lod_scale,
                mode: s.mode,
                smoothest: s.smoothest,
                matrices: self.fast.as_ref().map_or([0; 3], |(_, at)| *at),
                guide: s.guide,
                bounces: self.bounces.gpu(),
                table: self.table.gpu().cast(),
                keys: self.keys.gpu(),
                starts: self.starts.gpu().cast(),
                most: s.most,
                shadow_keep: s.shadow_keep,
                shadows: self.shadows.gpu().cast(),
                shadow_size: s.shadow_size,
                brightest: s.brightest,
                wide: s.wide,
                near: s.near,
                now: (frame / 16) as u32 & 0xff,
                _pad0: 0,
            },
        );
        for step in 0..s.steps {
            self.train_roots.write(
                slot * MAX_STEPS + step as usize,
                train::Root {
                    cache,
                    weights: self.trained_weights.gpu().cast(),
                    features: self.trained_features.gpu().cast(),
                    stamps: self.stamps.gpu(),
                    list: self.list.gpu(),
                    readback: self.readback.gpu().offset((slot * STATS) as u64),
                    entries,
                    iteration: step,
                    iterations: s.steps,
                    batch: s.batch,
                    rate: s.rate,
                    mean: s.mean,
                    floor: s.floor,
                    seed: s.seed,
                },
            );
        }
        self.trains = clear || frame <= s.until && s.mode & 63 != 0;
        cache
    }

    pub(crate) fn record(
        &self,
        list: &mut CommandList<'_>,
        p: &TrainPipelines,
        slot: usize,
        clear: bool,
    ) {
        let s = &self.settings;
        let root = |step: u32| self.train_roots.at(slot * MAX_STEPS + step as usize);
        let next = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let capacity = s.steps * s.batch * 5 / 4;
        if clear {
            list.dispatch(&p.reset, root(0), [(1 << s.entries_log2) / 256, 1, 1]);
            list.dispatch(&p.forget, root(0), [capacity.div_ceil(64), 1, 1]);
            self.convert(list);
            return;
        }
        if !self.trains {
            return;
        }
        list.dispatch(&p.measure, root(0), [capacity.div_ceil(64), 1, 1]);
        next(list);
        list.dispatch(&p.begin, root(0), [1, 1, 1]);
        next(list);
        for step in 0..s.steps {
            list.dispatch(&p.gradients, root(step), [s.batch.div_ceil(32), 1, 1]);
            next(list);
            list.dispatch(
                &p.step_weights,
                root(step),
                [NEURAL_WEIGHTS.div_ceil(32), 1, 1],
            );
            list.dispatch(
                &p.step_features,
                root(step),
                [(s.batch * 6).div_ceil(64), 1, 1],
            );
            next(list);
            list.dispatch(&p.next_step, root(step), [1, 1, 1]);
            next(list);
        }
        list.dispatch(&p.publish, root(0), [NEURAL_WEIGHTS.div_ceil(32), 1, 1]);
        list.dispatch(&p.forget, root(0), [capacity.div_ceil(64), 1, 1]);
        self.convert(list);
    }

    fn convert(&self, list: &mut CommandList<'_>) {
        let Some((fast, offsets)) = &self.fast else {
            return;
        };
        list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        for ([rows, columns, start], at) in LAYERS.into_iter().zip(offsets) {
            list.convert_matrix(
                &MatrixConversion {
                    rows,
                    columns,
                    src_format: MatrixFormat::new(ComponentType::F16, MatrixLayout::ColumnMajor),
                    dst_format: fast_format(),
                },
                self.columns.gpu().offset(u64::from(start)).address(),
                fast.gpu().offset(u64::from(*at)).address(),
            );
        }
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
    }
}
