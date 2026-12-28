//! The neural radiance cache: its network, features and samples, and its training in the scene
//! pass. An experiment that environment variables turn on.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, Stages,
};

use crate::nn::{Learner, Network};
use crate::scene::{FRAME_SLOTS, Ring, Roots, device_local};
use crate::shaders::neural_cache::train;
use crate::shaders::neural_tables::{
    DUMP_WORDS, FIX_CELLS, NEURAL_BOUNCE_COLUMNS, NEURAL_BOUNCE_ROWS, NEURAL_FACING, NEURAL_GLOSS,
    NEURAL_INPUTS, NEURAL_LAYERS, NEURAL_LOG, NEURAL_OUTPUTS, NEURAL_SPREADS, NEURAL_TABLE,
    NEURAL_TABLE_PACKED, NEURAL_TABLE_TAMES, NEURAL_WIDTH, SHADOW_CELLS, TABLE_ALL_CELLS,
    TABLE_COLUMNS, TABLE_REGIONS, TABLE_ROWS,
};
use crate::shaders::types::{NeuralCacheGpu, NeuralSample, NeuralState, TableRegion};
use crate::{Error, KernelSet, pipeline};

/// Settings that replace the environment's, by the names there without `ORR_NRC_` in lower case, and
/// how many times they changed.
static ASKED: Mutex<(BTreeMap<String, String>, u64)> = Mutex::new((BTreeMap::new(), 0));

/// Percent that the light the world cache and the bounce table hold is multiplied by at the next frame,
/// once: as if the lights had just changed by its inverse.
pub static STEP_TRIAL: AtomicU32 = AtomicU32::new(100);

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
const STATS: usize = 4 + 2 * NEURAL_SPREADS as usize;

struct Settings {
    mode: u32,
    entries_log2: u32,
    base_log2: i32,
    lod_scale: f32,
    smoothest: f32,
    trust: f32,
    fix_need: f32,
    fix_most: f32,
    gloss: f32,
    gloss_share: f32,
    /// How far a wide voxel's light of late must be from its mean for lookups to follow it, and how
    /// many frames \"of late\" is.
    drift: f32,
    /// What light candidates count whose light reached none of their tile (NEURAL_HINTS).
    unreached: f32,
    /// The share of a tile's surfaces that light reached below which a second launch runs there,
    /// and the least share at which it does.
    again: f32,
    again_least: f32,
    drift_frames: f32,
    /// Whether one in 16 of the paths it answers for goes on for training alone.
    hides: u32,
    steps: u32,
    batch: u32,
    rate: f32,
    mean: f32,
    feature_rate: f32,
    feature_mean: f32,
    floor: f32,
    own: u32,
    seed: u32,
    report: bool,
    /// Bounces the table's finest voxels remember.
    most: f32,
    /// The share of the shadow rays the table knows that is traced, and its cells' size
    /// (NEURAL_SHADOWS).
    shadow_keep: f32,
    /// How a walk's chance follows the share of those about it that find light (NEURAL_WALKS).
    walk_gain: f32,
    walk_least: f32,
    shadow_size: i32,
    /// How far above the table's light one bounce may be before a wider voxel takes the rest, and how
    /// many doublings wider.
    brightest: f32,
    wide: u32,
    /// Edges of the finest voxel within which a bounce is traced (NEURAL_TABLE_FAR).
    near: f32,
    /// Bounces' worth of the next larger voxel's mean in a voxel's blend (NEURAL_TABLE_BLEND).
    need: f32,
    /// Bounces the largest voxel must hold for the table to answer there.
    known: f32,
    /// The power of a place's doubt that its share of traced bounces goes by, 0 for one share, and what
    /// the shares are to come to in percent.
    doubt: f32,
    go: f32,
    seen: f32,
    /// Draws a diffuse ray is taken from by the network (NEURAL_GUIDE).
    guide: u32,
    /// Frames after which it starts over once: what it learned before that rests on a world cache that
    /// held little light yet.
    restart: u64,
    /// Steps an entry of the features is read in until they count half, 0 to count in full.
    fade: f32,
    /// Frames from its start in which the network's answers follow the light's size.
    fresh: u64,
    /// Frames after which each cell of the table forgets what it learned by then, 0 for never.
    ripe: u32,
    /// `base_log2` of the network's features, and whether surfaces that face
    /// apart have features of their own.
    net_base: i32,
    facing: u32,
    /// Whether the network answers with the logarithm of the light.
    logs: u32,
    /// Whether single bright bounces leave the table no spots (`NEURAL_TABLE_TAMES`).
    tames: u32,
    /// `NeuralCacheGpu.lose` in percent.
    lose: f32,
    /// Bounces to record with what the table held for them, from the first frame on, and the file that
    /// gets them when the cache goes.
    dumps: u32,
    dump: String,
    /// Samples kept to train on in later frames, 0 for none.
    keeps: u32,
    /// Train on frames of this index and below alone.
    until: u64,
}

pub(crate) struct NeuralCache {
    settings: Settings,
    learner: Learner,
    features: Allocation<[u16; 4]>,
    samples: Allocation<NeuralSample>,
    state: Allocation<NeuralState>,
    trained_features: Allocation<[f32; 4]>,
    stamps: Allocation<u32>,
    list: Allocation<u32>,
    bounces: Allocation<u32>,
    table: Allocation<[f32; 4]>,
    shadows: Allocation<u32>,
    keys: Allocation<u32>,
    starts: Allocation<[u32; 4]>,
    regions: Allocation<TableRegion>,
    seconds: Allocation<[u32; 4]>,
    fix_sums: Allocation<[f32; 4]>,
    fixes: Allocation<[u16; 4]>,
    replay: Allocation<NeuralSample>,
    dump: Allocation<[f32; 4]>,
    readback: Allocation<f32>,
    roots: Ring<NeuralCacheGpu>,
    train_roots: Roots<train::Root, { FRAME_SLOTS * MAX_STEPS }>,
    trains: bool,
    /// Its first frame.
    since: u64,
    restarts: bool,
    /// Whether the table forgets most of what it holds this frame, as a light has changed.
    forgets: bool,
}

pub(crate) struct TrainPipelines {
    reset: ComputePipeline,
    regions: ComputePipeline,
    doubts: ComputePipeline,
    change: ComputePipeline,
    measure: ComputePipeline,
    begin: ComputePipeline,
    keep: ComputePipeline,
    correct: ComputePipeline,
    gradients: ComputePipeline,
    step_features: ComputePipeline,
    next_step: ComputePipeline,
    forget: ComputePipeline,
}

impl TrainPipelines {
    pub(crate) fn new(device: &Device, kernels: &KernelSet) -> Result<Self, Error> {
        let kernel = |name| pipeline(device, kernels, &train::MODULE, name);
        Ok(Self {
            reset: kernel("reset")?,
            regions: kernel("regions")?,
            doubts: kernel("doubts")?,
            change: kernel("change")?,
            measure: kernel("measure")?,
            begin: kernel("begin")?,
            keep: kernel("keep")?,
            correct: kernel("correct")?,
            gradients: kernel("gradients")?,
            step_features: kernel("step_features")?,
            next_step: kernel("next_step")?,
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

impl Drop for NeuralCache {
    fn drop(&mut self) {
        if self.settings.dumps == 0 {
            return;
        }
        let held = self.dump.as_slice().unwrap();
        let words = held.as_flattened().iter().flat_map(|v| v.to_le_bytes());
        std::fs::write(&self.settings.dump, words.collect::<Vec<_>>()).expect("ORR_NRC_DUMP");
    }
}

impl NeuralCache {
    /// The cache `ORR_NRC` asks for: `NEURAL_*` mode bits, none without it.
    pub(crate) fn from_env(
        device: &Device,
        list: &mut CommandList<'_>,
    ) -> Result<Option<Self>, Error> {
        if var("ORR_NRC", 0) == 0 {
            return Ok(None);
        }
        let settings = Settings {
            mode: var("ORR_NRC", 1),
            entries_log2: var("ORR_NRC_ENTRIES", 20),
            base_log2: var("ORR_NRC_BASE", -5),
            lod_scale: var("ORR_NRC_LOD", 3.75),
            smoothest: var("ORR_NRC_SMOOTHEST", 0.0),
            trust: var("ORR_NRC_TRUST", 1.0),
            fix_need: var("ORR_NRC_FIX", 8.0),
            fix_most: var("ORR_NRC_FMOST", 2048.0),
            gloss: var("ORR_NRC_GLOSS", 0.5),
            gloss_share: var("ORR_NRC_GSHARE", 0.1),
            hides: var("ORR_NRC_HIDES", 1),
            unreached: var("ORR_NRC_UNREACHED", 0.1),
            again: var("ORR_NRC_AGAIN", 2.0),
            again_least: var("ORR_NRC_AGAIN_LEAST", 0.0),
            drift: var("ORR_NRC_DRIFT", 0.0),
            drift_frames: var("ORR_NRC_DFRAMES", 16.0),
            steps: var("ORR_NRC_STEPS", 4),
            batch: var("ORR_NRC_BATCH", 16384),
            rate: var("ORR_NRC_RATE", 1e-2),
            mean: var("ORR_NRC_MEAN", 0.99),
            feature_rate: var("ORR_NRC_FRATE", 1e-2),
            feature_mean: var("ORR_NRC_FMEAN", 0.95),
            floor: var("ORR_NRC_FLOOR", 0.1),
            own: var("ORR_NRC_OWN", 1),
            seed: var("ORR_NRC_SEED", 0),
            guide: var("ORR_NRC_GUIDE", 4),
            most: var("ORR_NRC_MOST", 16384.0),
            shadow_keep: var("ORR_NRC_SHADOW_KEEP", 0.25),
            walk_gain: var("ORR_NRC_WALK_GAIN", 2.0),
            walk_least: var("ORR_NRC_WALK_LEAST", 1.0 / 16.0),
            shadow_size: var("ORR_NRC_SHADOW_SIZE", 2),
            brightest: var("ORR_NRC_BRIGHTEST", 30.0),
            wide: var("ORR_NRC_WIDE", 3),
            near: var("ORR_NRC_NEAR", 4.0),
            need: var("ORR_NRC_NEED", 64.0),
            known: var("ORR_NRC_KNOWN", 64.0),
            doubt: var("ORR_NRC_DOUBT", 0.0),
            go: var("ORR_NRC_GO", 50.0),
            seen: var("ORR_NRC_SEEN", 50.0),
            report: var("ORR_NRC_REPORT", 0) != 0,
            restart: var("ORR_NRC_RESTART", 0),
            fresh: var("ORR_NRC_FRESH", 64),
            fade: var("ORR_NRC_FADE", 0.0),
            ripe: var("ORR_NRC_RIPE", 0),
            net_base: var("ORR_NRC_NETBASE", var("ORR_NRC_BASE", -5)),
            facing: var("ORR_NRC_FACING", 0),
            logs: var("ORR_NRC_LOGS", 0),
            tames: var("ORR_NRC_TAMES", 0),
            lose: var("ORR_NRC_LOSE", 0.0),
            dumps: var("ORR_NRC_DUMPS", 0),
            dump: var("ORR_NRC_DUMP", String::new()),
            keeps: var("ORR_NRC_KEEPS", 0),
            until: var("ORR_NRC_UNTIL", u64::MAX),
        };
        assert!((1..=MAX_STEPS as u32).contains(&settings.steps));
        let entries = 1u64 << settings.entries_log2;
        let capacity = u64::from(settings.steps * settings.batch) * 5 / 4;
        let read = u64::from(settings.batch) * 6;
        let mut sizes = vec![NEURAL_WIDTH as usize; NEURAL_LAYERS as usize + 2];
        sizes[0] = NEURAL_INPUTS as usize;
        sizes[NEURAL_LAYERS as usize + 1] = NEURAL_OUTPUTS as usize;
        let network = Network::new(&sizes, settings.seed + 1);
        Ok(Some(Self {
            learner: Learner::new(device, list, &network, settings.batch)?,
            features: device_local(device, entries, "neural cache features")?,
            samples: device_local(device, capacity, "neural cache samples")?,
            state: device_local(device, 1, "neural cache state")?,
            trained_features: device_local(device, 5 * entries, "neural cache trained features")?,
            stamps: device_local(device, 2 * entries, "neural cache stamps")?,
            list: device_local(device, read, "neural cache read entries")?,
            table: device_local(device, u64::from(TABLE_ALL_CELLS), "bounce table")?,
            keys: device_local(device, u64::from(TABLE_ALL_CELLS), "bounce table keys")?,
            shadows: device_local(device, u64::from(SHADOW_CELLS), "shadow table")?,
            regions: device_local(device, u64::from(TABLE_REGIONS), "bounce table regions")?,
            seconds: device_local(
                device,
                3 * u64::from(TABLE_COLUMNS * TABLE_ROWS),
                "second shadow jobs",
            )?,
            starts: device_local(
                device,
                2 * u64::from(TABLE_COLUMNS * TABLE_ROWS),
                "bounce table starts",
            )?,
            fix_sums: device_local(
                device,
                2 * u64::from(FIX_CELLS),
                "neural cache correction sums",
            )?,
            fixes: device_local(device, u64::from(FIX_CELLS), "neural cache corrections")?,
            dump: device.gpu_malloc(
                MemoryKind::Readback,
                u64::from(DUMP_WORDS * settings.dumps.max(1)),
                "bounce table records",
            )?,
            replay: device_local(
                device,
                u64::from(settings.keeps.max(1)),
                "neural cache kept samples",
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
            since: 0,
            restarts: false,
            forgets: false,
        }))
    }

    /// Writes slot `slot`'s roots.
    pub(crate) fn write(
        &mut self,
        slot: usize,
        frame: u64,
        clear: bool,
        step: f32,
        // The lights changed a moment ago: hold less.
        hinted: bool,
        // Frames since they did.
        changed: f32,
    ) -> GpuPtr<NeuralCacheGpu> {
        if clear {
            self.since = frame;
        }
        let s = &self.settings;
        self.restarts = s.restart > 0 && frame == self.since + s.restart;
        if s.report && (frame % 32 == 0 || frame < self.since + 64) {
            let r = &self.readback.as_slice().unwrap()[slot * STATS..][..STATS];
            log::info!(
                "neural cache frame {frame}: offered {} trained on {} scale {:.4e} loss {:.4}",
                r[0],
                r[1],
                r[2],
                r[3]
            );
            log::info!("neural cache spread {:?}", &r[4..]);
        }
        let entries = 1u32 << s.entries_log2;
        let table = s.mode & NEURAL_TABLE != 0 && s.mode & NEURAL_TABLE_PACKED == 0;
        // Voxels then hold next to nothing of the old light, so paths trace until they know the new one.
        let holds = if table && changed == 0.0 { 0.25 } else { 0.0 };
        self.forgets = holds > 0.0;
        let cache = self.roots.write(
            slot,
            NeuralCacheGpu {
                net: self.learner.network().gpu(),
                features: self.features.gpu().cast(),
                samples: self.samples.gpu(),
                state: self.state.gpu(),
                entry_mask: entries - 1,
                capacity: s.steps * s.batch * 5 / 4,
                base_log2: s.base_log2,
                lod_scale: s.lod_scale,
                mode: s.mode
                    | if s.facing != 0 { NEURAL_FACING } else { 0 }
                    | if s.logs != 0 { NEURAL_LOG } else { 0 }
                    | if s.tames != 0 { NEURAL_TABLE_TAMES } else { 0 },
                smoothest: s.smoothest,
                trust: if table && hinted {
                    s.trust.max(4.0)
                } else {
                    s.trust
                },
                guide: s.guide,
                bounces: self.bounces.gpu(),
                table: self.table.gpu().cast(),
                keys: self.keys.gpu(),
                starts: self.starts.gpu().cast(),
                most: s.most,
                shadow_keep: s.shadow_keep,
                walk_gain: s.walk_gain,
                walk_least: s.walk_least,
                shadows: self.shadows.gpu().cast(),
                shadow_size: s.shadow_size,
                brightest: s.brightest,
                wide: s.wide,
                near: s.near,
                now: (frame / 16) as u32 & 0xff,
                need: s.need,
                fix_sums: self.fix_sums.gpu().cast(),
                fixes: self.fixes.gpu().cast(),
                fix_need: s.fix_need,
                fix_most: s.fix_most,
                gloss: s.gloss,
                gloss_share: s.gloss_share,
                regions: self.regions.gpu(),
                drift: if hinted { -6.0 } else { s.drift },
                drift_frames: s.drift_frames,
                frame: frame as u32,
                hides: s.hides,
                step,
                known: s.known,
                unreached: s.unreached,
                again: s.again,
                again_least: s.again_least,
                doubt: s.doubt,
                ripe: s.ripe / 16,
                net_base: s.net_base,
                lose: s.lose / 100.0,
                dumps: s.dumps,
                dump: self.dump.gpu().cast(),
                seconds: self.seconds.gpu().cast(),
            },
        );
        let state = self.learner.state();
        for step in 0..s.steps {
            self.train_roots.write(
                slot * MAX_STEPS + step as usize,
                train::Root {
                    cache,
                    learner: self.learner.gpu(),
                    weights: state.weights.cast(),
                    masters: state.masters,
                    moments: state.moments,
                    means: state.means,
                    features: self.trained_features.gpu().cast(),
                    stamps: self.stamps.gpu(),
                    list: self.list.gpu(),
                    readback: self.readback.gpu().offset((slot * STATS) as u64),
                    entries,
                    iteration: step,
                    iterations: s.steps,
                    batch: s.batch,
                    rate: s.feature_rate,
                    mean: s.feature_mean,
                    floor: s.floor,
                    own: s.own,
                    seed: s.seed,
                    last: state.outputs.start,
                    count: state.outputs.end,
                    go: s.go / 100.0,
                    seen: s.seen / 100.0,
                    keeps: s.keeps,
                    replay: self.replay.gpu(),
                    fresh: u32::from(frame < self.since + s.fresh),
                    fade: s.fade,
                    holds,
                    _pad2: 0,
                },
            );
        }
        self.trains = clear || frame <= s.until && s.mode & (63 | NEURAL_GLOSS) != 0;
        cache
    }

    pub(crate) fn record(
        &mut self,
        list: &mut CommandList<'_>,
        p: &TrainPipelines,
        slot: usize,
        clear: bool,
        step: bool,
    ) {
        let s = &self.settings;
        let root = |step: u32| self.train_roots.at(slot * MAX_STEPS + step as usize);
        let next = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let capacity = s.steps * s.batch * 5 / 4;
        if clear || self.restarts {
            list.dispatch(&p.reset, root(0), [(1 << s.entries_log2) / 256, 1, 1]);
            list.dispatch(&p.forget, root(0), [capacity.div_ceil(64), 1, 1]);
            return;
        }
        if step || self.forgets {
            list.dispatch(&p.change, root(0), [(1 << s.entries_log2) / 256, 1, 1]);
            next(list);
        }
        if s.mode & NEURAL_TABLE_PACKED != 0 {
            list.dispatch(&p.regions, root(0), [TABLE_REGIONS / 64, 1, 1]);
        }
        if s.doubt > 0.0 {
            list.dispatch(&p.doubts, root(0), [1, 1, 1]);
        }
        if !self.trains {
            return;
        }
        list.dispatch(&p.measure, root(0), [capacity.div_ceil(64), 1, 1]);
        next(list);
        list.dispatch(&p.begin, root(0), [1, 1, 1]);
        next(list);
        if s.keeps > 0 {
            list.dispatch(&p.keep, root(0), [capacity.div_ceil(64), 1, 1]);
            next(list);
        }
        if s.fix_need > 0.0 {
            list.dispatch(&p.correct, root(0), [capacity.div_ceil(64), 1, 1]);
            next(list);
        }
        for step in 0..s.steps {
            list.dispatch(&p.gradients, root(step), [s.batch.div_ceil(32), 1, 1]);
            next(list);
            list.dispatch(
                &p.step_features,
                root(step),
                [(s.batch * 6).div_ceil(64), 1, 1],
            );
            self.learner.step(list, s.rate, s.mean, step + 1 == s.steps);
            list.dispatch(&p.next_step, root(step), [1, 1, 1]);
            next(list);
        }
        list.dispatch(&p.forget, root(0), [capacity.div_ceil(64), 1, 1]);
    }
}
