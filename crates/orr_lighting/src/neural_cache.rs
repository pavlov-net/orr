//! The neural radiance cache: its network, features and samples, and its training in the scene
//! pass. An experiment that environment variables turn on.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, Stages,
};

use crate::nn::{Learner, Network};
use crate::scene::{FRAME_SLOTS, Ring, Roots, device_local};
use crate::shaders::neural_cache::train;
use crate::shaders::neural_tables::{
    FIRST_LIT, FIRST_TILE_COLUMNS, FIRST_TILE_ROWS, FIX_CELLS, NEURAL_BOUNCE_COLUMNS,
    NEURAL_BOUNCE_ROWS, NEURAL_FIRST, NEURAL_GLOSS, NEURAL_INPUTS, NEURAL_KEEPS_FIRST,
    NEURAL_LAYERS, NEURAL_OUTPUTS, NEURAL_TABLE_PACKED, NEURAL_WIDTH, SHADOW_CELLS,
    TABLE_ALL_CELLS, TABLE_COLUMNS, TABLE_REGIONS, TABLE_ROWS,
};
use crate::shaders::types::{
    FirstHit, FirstTile, NeuralCacheGpu, NeuralSample, NeuralState, TableRegion,
};
use crate::{Error, KernelSet, pipeline};

/// Settings that replace the environment's, by the names there without `ORR_NRC_` in lower case, and
/// how many times they changed.
static ASKED: Mutex<(BTreeMap<String, String>, u64)> = Mutex::new((BTreeMap::new(), 0));

/// Percent that the light the world cache and the bounce table hold is multiplied by at the next frame,
/// once: as if the lights had just changed by its inverse.
pub static STEP_TRIAL: AtomicU32 = AtomicU32::new(100);

/// Under `NEURAL_KEEPS_FIRST`, the run of frames whose first surfaces go to the file of that number in
/// `ORR_FIRST_KEEP`, 0 for none.
pub static KEEP_FIRST: AtomicU32 = AtomicU32::new(0);
/// Percent of the pixels whose surfaces go there.
pub static KEEP_SHARE: AtomicU32 = AtomicU32::new(100);
/// Surfaces kept a pixel.
const MOST_MET: usize = 4;
/// What the light in those files is over, in nits.
const KEPT_UNIT: f32 = 1024.0;

/// `v` over `KEPT_UNIT` as `pack_rgb9e5` packs it.
fn rgb9e5(v: [f32; 3]) -> u32 {
    let v = v.map(|v| (v / KEPT_UNIT).clamp(0.0, 65408.0));
    let most = v[0].max(v[1]).max(v[2]).max(2f32.powi(-16));
    let mut e = most.log2().floor() as i32 + 1;
    if (most / 2f32.powi(e - 9)).round() > 511.0 {
        e += 1;
    }
    let [r, g, b] = v.map(|v| (v / 2f32.powi(e - 9)).round().min(511.0) as u32);
    r | g << 9 | b << 18 | ((e + 15) as u32) << 27
}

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
/// The shares of their running means that the network's weights and the voxels' features keep each step
/// for a while after the lights change.
const BUSY_MEAN: f32 = 0.95;
const BUSY_FEATURE_MEAN: f32 = 0.9;
const STATS: usize = 4;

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
    first_past: f32,
    drift_frames: f32,
    /// Whether one in 16 of the paths it answers for goes on for training alone.
    hides: u32,
    steps: u32,
    /// Steps in place of those from `start` frames after the last cut or change of the lights on, in
    /// every `every`th frame; 0 for the same.
    rest: u32,
    start: u64,
    /// Frames of `steps` steps and short running means after the lights change.
    busy: u64,
    /// How many times the network's own answer a sample may ask for, 0 for any.
    clip: f32,
    every: u64,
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
    /// Draws a diffuse ray is taken from by the network (NEURAL_GUIDE).
    guide: u32,
    /// The roughness below which a metal shows what it mirrors (NEURAL_KEEPS_FIRST).
    mirror: f32,
    /// How much darker answers get in creases a few pixels wide (`NeuralCacheGpu::first_crease`).
    first_crease: f32,
    first_sure: f32,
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
    readback: Allocation<f32>,
    firsts: Option<Firsts>,
    first_tiles: Allocation<FirstTile>,
    roots: Ring<NeuralCacheGpu>,
    train_roots: Roots<train::Root, { FRAME_SLOTS * MAX_STEPS }>,
    trains: bool,
    /// This frame's steps, and the frame the learning last started afresh.
    steps: u32,
    since: u64,
    began: u64,
    /// Whether the last frame's light caches held less because the lights had changed, when that began,
    /// and whether this frame learns faster for it.
    hinted: bool,
    changed: Option<u64>,
    busy: bool,
}

/// The first surfaces of a view's pixels, `ORR_NRC_PIXELS` of them, on their way to files.
struct Firsts {
    hits: Allocation<FirstHit>,
    readback: Allocation<FirstHit>,
    pixels: u64,
    /// The run of the last frame, and of the one each slot's readback holds.
    last: u32,
    held: [u32; FRAME_SLOTS],
    /// The run being added up, its frames so far and the surfaces each pixel met.
    run: u32,
    frames: u32,
    met: Vec<Vec<Met>>,
}

/// A surface that a pixel met, the light of its paths added up.
#[derive(Clone)]
struct Met {
    hit: FirstHit,
    light: [f64; 3],
    settled: [f64; 3],
    frames: u32,
}

impl Firsts {
    fn new(device: &Device) -> Result<Self, Error> {
        let pixels = var("ORR_NRC_PIXELS", 1920 * 1088);
        let keeps = var("ORR_NRC", 0) & NEURAL_KEEPS_FIRST != 0;
        Ok(Self {
            hits: device_local(device, pixels, "first surfaces")?,
            readback: device.gpu_malloc(
                MemoryKind::Readback,
                FRAME_SLOTS as u64 * if keeps { pixels } else { 1 },
                "first surfaces readback",
            )?,
            pixels,
            last: 0,
            held: [0; FRAME_SLOTS],
            run: 0,
            frames: 0,
            met: Vec::new(),
        })
    }

    /// Adds what `slot`'s last frame copied, which the GPU is done with, to its run.
    fn file(&mut self, slot: usize) {
        let run = std::mem::take(&mut self.held[slot]);
        if run != self.run {
            self.write();
            self.run = run;
        }
        if run == 0 {
            return;
        }
        let n = self.pixels as usize;
        let hits = &self.readback.as_slice().unwrap()[slot * n..][..n];
        self.frames += 1;
        self.met.resize(n, Vec::new());
        for (met, hit) in self.met.iter_mut().zip(hits) {
            if hit.kind & FIRST_LIT == 0 || hit.light.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let near = |a: [f32; 3], b: [f32; 3], by: f32| (0..3).all(|c| (a[c] - b[c]).abs() < by);
            let same = |m: &Met| {
                let most = hit.through.iter().fold(0.0, |a: f32, v| a.max(*v));
                (m.hit.normal, m.hit.view, m.hit.kind) == (hit.normal, hit.view, hit.kind)
                    && near(m.hit.position, hit.position, 1e-4)
                    && near(m.hit.through, hit.through, 1e-3 * most)
            };
            let into = met.iter().position(same);
            let into = into.unwrap_or_else(|| {
                met.push(Met {
                    hit: *hit,
                    light: [0.0; 3],
                    settled: [0.0; 3],
                    frames: 0,
                });
                met.len() - 1
            });
            let m = &mut met[into];
            for c in 0..3 {
                m.light[c] += f64::from(hit.light[c]);
                m.settled[c] += f64::from(hit.settled[c]);
            }
            m.frames += 1;
        }
    }

    /// Writes the run: 4 words of the frames, the pixels, the surfaces kept and 0; then 14 words a
    /// surface, up to `MOST_MET` a pixel for `KEEP_SHARE` percent of the pixels.
    fn write(&mut self) {
        if self.frames == 0 {
            return;
        }
        let share = KEEP_SHARE.load(Ordering::Relaxed);
        let mut draws = 0x9e37_79b9_u32 ^ self.run.wrapping_mul(0x85eb_ca51);
        let mut draw = || {
            draws ^= draws << 13;
            draws ^= draws >> 17;
            draws ^= draws << 5;
            draws
        };
        let mut out = vec![self.frames, self.pixels as u32, 0, 0];
        for (pixel, mut met) in std::mem::take(&mut self.met).into_iter().enumerate() {
            if draw() % 100 >= share {
                continue;
            }
            // Of more, some at random speak for them all.
            let all: u32 = met.iter().map(|m| m.frames).sum();
            let many = met.len() > MOST_MET;
            while met.len() > MOST_MET {
                let i = draw() as usize % met.len();
                met.swap_remove(i);
            }
            let kept: u32 = met.iter().map(|m| m.frames).sum();
            for m in met {
                let mean = |v: [f64; 3]| rgb9e5(v.map(|v| (v / f64::from(m.frames)) as f32));
                let weight = if many { all as f32 / kept as f32 } else { 1.0 };
                let h = m.hit;
                out.extend(h.position.map(f32::to_bits));
                out.extend([
                    h.normal,
                    h.geometric,
                    h.view,
                    h.diffuse,
                    h.specular,
                    mean(m.light),
                    mean(m.settled),
                    rgb9e5(h.before),
                    rgb9e5(h.through.map(|v| v * KEPT_UNIT)),
                    pixel as u32 | (h.kind & 15) << 24,
                    h.roughness & 0xffff | ((weight * m.frames as f32 * 16.0) as u32) << 16,
                ]);
            }
        }
        out[2] = (out.len() as u32 - 4) / 14;
        self.frames = 0;
        let dir = std::env::var_os("ORR_FIRST_KEEP").expect("ORR_FIRST_KEEP");
        let path = std::path::Path::new(&dir).join(format!("{:05}.first", self.run));
        std::fs::write(path, bytemuck::cast_slice(&out)).expect("ORR_FIRST_KEEP");
    }

    /// Copies what the last frame's paths left.
    fn copy(&mut self, list: &mut CommandList<'_>, slot: usize) {
        let run = std::mem::replace(&mut self.last, KEEP_FIRST.load(Ordering::Relaxed));
        self.held[slot] = run;
        if run == 0 {
            return;
        }
        let to = self.readback.gpu().offset(slot as u64 * self.pixels);
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        let bytes = self.pixels * size_of::<FirstHit>() as u64;
        list.copy(to.cast(), self.hits.gpu().cast(), bytes);
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
    }
}

pub(crate) struct TrainPipelines {
    reset: ComputePipeline,
    regions: ComputePipeline,
    first_tiles: ComputePipeline,
    change: ComputePipeline,
    measure: ComputePipeline,
    begin: ComputePipeline,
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
            first_tiles: kernel("first_tiles")?,
            change: kernel("change")?,
            measure: kernel("measure")?,
            begin: kernel("begin")?,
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

/// The side in pixels of the blocks that run one whole path each where the network lights the rest's
/// first surfaces (NEURAL_FIRST).
pub(crate) fn first_block() -> Option<u32> {
    (var("ORR_NRC", 0) & NEURAL_FIRST != 0).then(|| var("ORR_NRC_FIRST_BLOCK", 2))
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
            first_past: var("ORR_NRC_FIRST_PAST", 2.0),
            drift: var("ORR_NRC_DRIFT", 0.0),
            drift_frames: var("ORR_NRC_DFRAMES", 16.0),
            steps: var("ORR_NRC_STEPS", 4),
            rest: var("ORR_NRC_REST", 0),
            start: var("ORR_NRC_START", 64),
            busy: var("ORR_NRC_BUSY", 32),
            clip: var("ORR_NRC_CLIP", 0.0),
            every: var("ORR_NRC_EVERY", 1),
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
            report: var("ORR_NRC_REPORT", 0) != 0,
            until: var("ORR_NRC_UNTIL", u64::MAX),
            mirror: var("ORR_NRC_MIRROR", 0.25),
            first_crease: var("ORR_NRC_FIRST_CREASE", 0.0),
            first_sure: var("ORR_NRC_FIRST_SURE", 0.0),
        };
        assert!((1..=MAX_STEPS as u32).contains(&settings.steps));
        let entries = 1u64 << settings.entries_log2;
        let capacity = u64::from(settings.steps * settings.batch) * 5 / 4;
        let read = u64::from(settings.batch) * 6;
        let mut sizes = vec![NEURAL_WIDTH as usize; NEURAL_LAYERS as usize + 2];
        sizes[0] = NEURAL_INPUTS as usize;
        sizes[NEURAL_LAYERS as usize + 1] = NEURAL_OUTPUTS as usize;
        let from: String = var("ORR_NRC_FROM", String::new());
        let network = if from.is_empty() {
            Network::new(&sizes, settings.seed + 1)
        } else {
            std::fs::read(&from)
                .ok()
                .and_then(|b| Network::from_bytes(&b))
                .filter(|n| n.sizes == sizes)
                .unwrap_or_else(|| panic!("ORR_NRC_FROM: {from} holds no network of {sizes:?}"))
        };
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
            first_tiles: device_local(
                device,
                u64::from(FIRST_TILE_COLUMNS * FIRST_TILE_ROWS),
                "first surface tiles",
            )?,
            firsts: (settings.mode & (NEURAL_KEEPS_FIRST | NEURAL_FIRST) != 0)
                .then(|| Firsts::new(device))
                .transpose()?,
            roots: Ring::new(device, "neural cache roots")?,
            train_roots: Roots::new(device, "neural cache train roots")?,
            trains: true,
            steps: settings.steps,
            since: 0,
            began: 0,
            hinted: false,
            changed: None,
            busy: false,
            settings,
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
    ) -> GpuPtr<NeuralCacheGpu> {
        if clear {
            self.began = frame;
        }
        if clear || step != 1.0 {
            self.since = frame;
        }
        let s = &self.settings;
        if hinted && !self.hinted {
            self.changed = Some(frame);
        }
        self.hinted = hinted;
        self.busy = self.changed.is_some_and(|at| frame < at + s.busy);
        let rests = s.rest > 0 && frame >= self.since + s.start && !self.busy;
        self.steps = if rests { s.rest.min(s.steps) } else { s.steps };
        if s.report && (frame % 32 == 0 || frame < self.began + 100) {
            let r = &self.readback.as_slice().unwrap()[slot * STATS..][..STATS];
            log::info!(
                "neural cache frame {frame}: offered {} trained on {} scale {:.4e} loss {:.4}",
                r[0],
                r[1],
                r[2],
                r[3]
            );
        }
        if let Some(firsts) = &mut self.firsts {
            firsts.file(slot);
        }
        let entries = 1u32 << s.entries_log2;
        let cache = self.roots.write(
            slot,
            NeuralCacheGpu {
                net: self.learner.network().gpu(),
                features: self.features.gpu().cast(),
                samples: self.samples.gpu(),
                state: self.state.gpu(),
                entry_mask: entries - 1,
                capacity: self.steps * s.batch * 5 / 4,
                base_log2: s.base_log2,
                lod_scale: s.lod_scale,
                mode: s.mode,
                smoothest: s.smoothest,
                trust: s.trust,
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
                first_past: s.first_past,
                seconds: self.seconds.gpu().cast(),
                first_hits: self.firsts.as_ref().map_or(GpuPtr::NULL, |f| f.hits.gpu()),
                mirror: s.mirror,
                first_crease: s.first_crease,
                first_tiles: self.first_tiles.gpu(),
                first_sure: s.first_sure,
            },
        );
        let state = self.learner.state();
        for step in 0..self.steps {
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
                    iterations: self.steps,
                    batch: s.batch,
                    rate: s.feature_rate,
                    mean: if self.busy {
                        s.feature_mean.min(BUSY_FEATURE_MEAN)
                    } else {
                        s.feature_mean
                    },
                    floor: s.floor,
                    own: s.own,
                    seed: s.seed,
                    last: state.outputs.start,
                    count: state.outputs.end,
                    keep_slow: if self.busy { 0.75 } else { 0.96 },
                    clip: s.clip,
                    fresh: u32::from(self.busy || frame < self.since + s.start),
                    _pad0: 0,
                    _pad1: 0,
                },
            );
        }
        self.trains = clear || frame <= s.until && s.mode & (63 | NEURAL_GLOSS | NEURAL_FIRST) != 0;
        self.trains &= clear || !rests || frame.is_multiple_of(s.every);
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
        if let Some(firsts) = &mut self.firsts {
            firsts.copy(list, slot);
        }
        let s = &self.settings;
        let root = |step: u32| self.train_roots.at(slot * MAX_STEPS + step as usize);
        let next = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let capacity = self.steps * s.batch * 5 / 4;
        if clear {
            list.dispatch(&p.reset, root(0), [(1 << s.entries_log2) / 256, 1, 1]);
            list.dispatch(&p.forget, root(0), [capacity.div_ceil(64), 1, 1]);
            return;
        }
        if step {
            list.dispatch(&p.change, root(0), [(1 << s.entries_log2) / 256, 1, 1]);
            next(list);
        }
        if s.mode & NEURAL_TABLE_PACKED != 0 {
            list.dispatch(&p.regions, root(0), [TABLE_REGIONS / 64, 1, 1]);
        }
        if s.mode & NEURAL_FIRST != 0 && s.first_sure > 0.0 {
            let groups = (FIRST_TILE_COLUMNS * FIRST_TILE_ROWS).div_ceil(64);
            list.dispatch(&p.first_tiles, root(0), [groups, 1, 1]);
        }
        if !self.trains {
            return;
        }
        list.dispatch(&p.measure, root(0), [capacity.div_ceil(64), 1, 1]);
        next(list);
        list.dispatch(&p.begin, root(0), [1, 1, 1]);
        next(list);
        if s.fix_need > 0.0 {
            list.dispatch(&p.correct, root(0), [capacity.div_ceil(64), 1, 1]);
            next(list);
        }
        let mean = if self.busy {
            s.mean.min(BUSY_MEAN)
        } else {
            s.mean
        };
        for step in 0..self.steps {
            list.dispatch(&p.gradients, root(step), [s.batch.div_ceil(32), 1, 1]);
            next(list);
            list.dispatch(
                &p.step_features,
                root(step),
                [(s.batch * 6).div_ceil(64), 1, 1],
            );
            self.learner
                .step(list, s.rate, mean, step + 1 == self.steps);
            list.dispatch(&p.next_step, root(step), [1, 1, 1]);
            next(list);
        }
        list.dispatch(&p.forget, root(0), [capacity.div_ceil(64), 1, 1]);
    }
}
