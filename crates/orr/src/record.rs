//! Experiment: measures any program's view against the accumulation reference. With `ORR_REC` set
//! to a directory, the first history a program renders runs each setting of `ORR_REC_VARIANTS` in
//! turn, separated by `|`: a name, then after a colon `key=value` pairs separated by commas. The
//! setting named `ref` is the reference the others are compared with, and must come first. Each
//! runs `ORR_REC_WARM` frames (64), 16 with exact pass times and `ORR_REC_FRAMES` (32) whose
//! images count. With `yaw` (hundredths of a degree a frame) or `slide` (millimeters a frame, to the
//! right) the camera swings to and fro, and the images that count are those taken as it passes the
//! view's own place, one every 16 frames. With `play` the scene's clock swings the same way, in
//! programs that take it from [`play`]. With `cut` the camera
//! faces the other way for `away` frames (160) before each image, which is the `cut`th frame after
//! it turns back at once. The program exits after the last one. With
//! `ORR_REC_REF` the reference is kept in that file, and a later run of the same view takes it from
//! there in place of recording `ref`. `results.jsonl` in the directory gets a
//! line per setting.
//!
//! With `ORR_REC_SCRIPT` the lights change or things move while a setting runs, and every frame
//! counts. `record/script.rs` describes it.
//!
//! `flip_tiles` are the 95th and 99th percentile and the most of the FLIP over tiles of 16 pixels,
//! each the mean of the kept frames; every setting's tiles are in its `.tiles` file. Its `.light` file
//! has five more values a tile (`compare`).
//! With `ORR_REC_LINEAR` a setting's `.linear` file holds the luminance of its mean and of each kept
//! frame, 32-bit floats row by row.

use std::collections::{BTreeMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use orr_gpu::Device;
use orr_lighting::{
    CAUSTIC_TRIAL, CHANGED_TRIAL, FRESH_TRIAL, HINT_TRIAL, REPEAT_TRIAL, ReferenceSettings,
    SEEN_TRIAL, SNAP_TRIAL, UPDATE_BLOCK_TRIAL, ViewLighting, neural_cache,
};
use orr_math::{Quat, Vec3};
use orr_output::{
    Reconstruction, Screenshot, ScreenshotRequest, UpscaleMode, UpscaleQuality, ViewOutput,
};
use orr_scene::{FrameStats, ViewHistoryId};

use crate::LitView;

mod script;
pub use script::Moment;
use script::Script;

/// Frames with exact pass times.
const TIMED: u32 = 16;
/// Frames between a moving camera's passes of the view's own place.
const SWING: u32 = 16;
/// Frames before a reference's first counts: nothing it shows is kept from frame to frame but
/// where its photons start.
const REFERENCE_WARM: u32 = 8;
/// Pixels on a side of the tiles that bias is measured over.
const TILE: usize = 16;
/// Single frames kept for FLIP, unless `ORR_REC_KEPT` says.
const KEPT: usize = 4;
/// Share of the mean luminance added to a ratio's denominator.
const FLOOR: f64 = 0.01;

struct Variant {
    name: String,
    keys: Vec<(String, String)>,
    /// The script's frame a reference holds still at.
    at: Option<u32>,
}

impl Variant {
    fn get(&self, key: &str) -> Option<&str> {
        let found = self.keys.iter().find(|(k, _)| k == key);
        found.map(|(_, v)| v.as_str())
    }

    fn reference(&self) -> bool {
        self.name == "ref" || self.at.is_some()
    }
}

#[derive(Default)]
struct Images {
    size: [usize; 2],
    count: u32,
    /// Linear Rec.709, per pixel.
    sum: Vec<[f64; 3]>,
    /// Of luminance.
    squares: Vec<f64>,
    /// Per tile and color, the sum over frames of the tile's mean and of its square.
    tiles: Vec<[[f64; 2]; 3]>,
    kept: Vec<Vec<[f32; 3]>>,
    /// Each tile's luminance in the last image, and the sum of how much it changed from one image to
    /// the next.
    last: Vec<f64>,
    changes: Vec<f64>,
}

/// A reference's mean and what tells its noise.
struct Reference {
    size: [usize; 2],
    count: u32,
    mean: Vec<[f64; 3]>,
    tiles: Vec<[[f64; 2]; 3]>,
}

impl Reference {
    fn save(&self, path: &Path) {
        let head = [
            self.size[0] as f64,
            self.size[1] as f64,
            f64::from(self.count),
        ];
        let values = head
            .iter()
            .chain(self.mean.as_flattened())
            .chain(self.tiles.as_flattened().as_flattened());
        let bytes: Vec<u8> = values.flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).expect("ORR_REC_REF");
    }

    fn load(path: &Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        let values: Vec<f64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect();
        let (head, rest) = values.split_at(3);
        let size = [head[0] as usize, head[1] as usize];
        let (mean, tiles) = rest.split_at(3 * size[0] * size[1]);
        assert_eq!(
            tiles.len(),
            6 * size[0].div_ceil(TILE) * size[1].div_ceil(TILE),
            "ORR_REC_REF"
        );
        Some(Self {
            size,
            count: head[2] as u32,
            mean: mean.as_chunks::<3>().0.to_vec(),
            tiles: tiles.as_chunks::<2>().0.as_chunks::<3>().0.to_vec(),
        })
    }
}

struct Recorder {
    dir: PathBuf,
    variants: Vec<Variant>,
    warm: u32,
    frames: u32,
    kept_frames: usize,
    history: Option<ViewHistoryId>,
    at: usize,
    /// Lit frames of the variant so far.
    lit: u32,
    /// Frame ids whose image, and whose pass times, are to come.
    images: HashSet<u64>,
    timed: HashSet<u64>,
    passes: BTreeMap<&'static str, Vec<f64>>,
    totals: Vec<f64>,
    /// Caustic photons started, cells read and those of them newly read, of each image's frame.
    photons: [Vec<f64>; 3],
    now: Images,
    reference: Option<Arc<Reference>>,
    /// Where the reference is kept for later runs.
    kept: Option<PathBuf>,
    scores: Vec<std::thread::JoinHandle<String>>,
    script: Option<Script>,
}

fn recorder() -> Option<std::sync::MutexGuard<'static, Recorder>> {
    static RECORDER: OnceLock<Option<Mutex<Recorder>>> = OnceLock::new();
    let recorder = RECORDER.get_or_init(|| {
        let dir = PathBuf::from(std::env::var_os("ORR_REC").filter(|d| !d.is_empty())?);
        std::fs::create_dir_all(&dir).expect("ORR_REC");
        let number = |k: &str, or: u32| {
            std::env::var(k).map_or(or, |v| v.parse().unwrap_or_else(|_| panic!("{k}")))
        };
        let variants = std::env::var("ORR_REC_VARIANTS").unwrap_or_else(|_| "ref|base".into());
        let variants = variants.split('|').map(|v| {
            let (name, keys) = v.split_once(':').unwrap_or((v, ""));
            let keys = keys.split(',').filter(|k| !k.is_empty()).map(|k| {
                let (key, value) = k.split_once('=').expect("key=value");
                (key.trim().to_owned(), value.trim().to_owned())
            });
            Variant {
                name: name.trim().to_owned(),
                keys: keys.collect(),
                at: None,
            }
        });
        let mut variants: Vec<Variant> = variants.collect();
        let kept = std::env::var_os("ORR_REC_REF").map(PathBuf::from);
        let mut script = Script::from_env(&dir);
        let mut reference = None;
        if let Some(script) = &mut script {
            let asked = variants.iter().position(|v| v.name == "ref");
            let keys = asked.map_or_else(Vec::new, |at| variants.remove(at).keys);
            let missing = script.load(kept.as_deref());
            let references = missing.into_iter().map(|at| Variant {
                name: format!("ref{at}"),
                keys: keys.clone(),
                at: Some(at),
            });
            variants.splice(0..0, references);
        } else {
            reference = kept.as_deref().and_then(Reference::load).map(Arc::new);
        }
        if reference.is_some() {
            variants.retain(|v| !v.reference());
        }
        Some(Mutex::new(Recorder {
            dir,
            variants,
            warm: number("ORR_REC_WARM", 64),
            frames: number("ORR_REC_FRAMES", 32),
            kept_frames: number("ORR_REC_KEPT", KEPT as u32) as usize,
            history: None,
            at: 0,
            lit: 0,
            images: HashSet::new(),
            timed: HashSet::new(),
            passes: BTreeMap::new(),
            totals: Vec::new(),
            photons: Default::default(),
            now: Images::default(),
            reference,
            kept,
            scores: Vec::new(),
            script,
        }))
    });
    recorder.as_ref().map(|r| r.lock().expect("recorder"))
}

pub(crate) fn active() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| std::env::var_os("ORR_REC").is_some_and(|d| !d.is_empty()))
}

/// The lighting `v` asks for, over the program's own.
fn lighting(v: &Variant, own: &ViewLighting) -> ViewLighting {
    let mut l = *own;
    // With `own` the reference is the program's own lighting, to test what follows it.
    if v.reference() && v.get("own").is_none() {
        l.reference = Some(ReferenceSettings::default());
        l.max_bounces = 32;
        l.dielectric_depth = 64;
        l.sparse_paths = false;
        l.light_reuse = None;
        l.pixel_fraction = 1.0;
    }
    let mut caustics = [100; 3];
    let mut update_block = 0;
    let mut changed = 8;
    let mut snap = [0, 125];
    let mut hint = [0, 4, 0];
    let mut gate = 0;
    let mut fresh = 0;
    let mut repeat = 0;
    let mut regain = [0, 16, 4, 200, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut pre_exposure = 1;
    let mut exposure_ramp = 0;
    let mut mean = 0;
    let mut spill = [0, 200, 0];
    let mut flat = 0;
    let mut masks = [None; 3];
    let mut seen_prior = 0;
    let mut curve = [0, 1, 1, 0];
    let mut neural: BTreeMap<String, String> = [("mode".into(), "0".into())].into();
    for (key, value) in &v.keys {
        let int = || -> u32 { value.parse().unwrap_or_else(|_| panic!("{key}={value}")) };
        let real = || -> f32 { value.parse().unwrap_or_else(|_| panic!("{key}={value}")) };
        match key.as_str() {
            "seed" => l.seed = int(),
            "bounces" => l.max_bounces = int(),
            "depth" => l.dielectric_depth = int(),
            "pixels" => l.pixel_fraction = real(),
            "sparse" => l.sparse_paths = int() != 0,
            "sss" => l.sss_max_steps = int(),
            "di" => l.primary_di_candidates = int(),
            "bdi" => l.bounce_di_candidates = int(),
            "exp" => l.experiment |= int(),
            // Percent, in quarters.
            "seen" => l.experiment |= (int() / 25 + 1).min(3) << 2,
            // Hundredths; 0 for today's estimate of whether the sun reaches a tile.
            "seen_prior" => seen_prior |= int().min(4095),
            // Percent that a pixel of the tiles around counts for in it.
            "seen_near" => seen_prior |= int().min(255) << 12,
            // Pixels read the share of their own tile, not of the one they take lights from.
            "seen_own" => seen_prior |= int().min(1) << 31,
            // Two lights (`nrc=1572864`) only in tiles that the sun reaches in part; with `seen_own`.
            "seen_split" => seen_prior |= int().min(1) << 30,
            "walks" => l.experiment |= int() << 8,
            "view_roulette" => l.experiment |= int() << 12,
            "bounce_roulette" => l.experiment |= int() << 16,
            "photon_roulette" => l.experiment |= int() << 20,
            "overlap" => l.overlap = int(),
            "share" => l.local_light_share = real(),
            "pick" => l.local_resample = int(),
            "go" => l.bounce_percent = int(),
            "places" => {
                l.light_places = (int() > 0).then(|| orr_lighting::LightPlaces {
                    share: int(),
                    ..l.light_places.unwrap_or_default()
                });
            }
            "placepick" => {
                l.light_places = Some(orr_lighting::LightPlaces {
                    resample: int(),
                    ..l.light_places.unwrap_or_default()
                });
            }
            // Light samples reused with that many candidates a pixel, 0 for none.
            "reuse" => {
                l.light_reuse = (int() > 0).then(|| orr_lighting::LightReuse {
                    candidates: int(),
                    ..l.light_reuse.unwrap_or_default()
                })
            }
            "reuse_near" => {
                l.light_reuse = Some(orr_lighting::LightReuse {
                    neighbors: int(),
                    ..l.light_reuse.unwrap_or_default()
                })
            }
            "reuse_cap" => {
                l.light_reuse = Some(orr_lighting::LightReuse {
                    confidence_cap: real(),
                    ..l.light_reuse.unwrap_or_default()
                })
            }
            // 0: reuse keeps samples whose shadow ray found them blocked, which is unbiased.
            "reuse_drop" => {
                l.light_reuse = Some(orr_lighting::LightReuse {
                    drop_blocked: int() != 0,
                    ..l.light_reuse.unwrap_or_default()
                })
            }
            // Percent of the scene's own.
            "cell_photons" => caustics[0] = int(),
            "photon_history" => caustics[1] = int(),
            "photons" => caustics[2] = int(),
            "update_block" => update_block = int(),
            // Samples of history a world cache cell keeps while its light changes.
            "changed" => changed = int(),
            "hint" => hint[0] = int(),
            "hint_samples" => hint[1] = int(),
            "hint_gate" => gate = int(),
            "hint_fresh" => fresh = int(),
            "hint_grow" => hint[2] = int(),
            "snap" => snap[0] = int(),
            "snap_noise" => snap[1] = int(),
            // Launches of the view's paths a frame, averaged before any denoiser: what light with
            // little noise would give.
            "repeat" => repeat = int(),
            // What MetalFX is told the color is pre-exposed by.
            "mfx" => pre_exposure = int(),
            // Light of rare bright pixels handed to those up to that many pixels away, before the
            // denoiser; a pixel keeps that many hundredths of the mean around it.
            "spill" => spill[0] = int(),
            "spill_most" => spill[1] = int(),
            "spill_over" => spill[2] = int(),
            // Mean of that many frames in place of each before MetalFX, for a still camera.
            "mfx_mean" => mean = int(),
            // The sum of what `orr_metalfx::Trial` leaves out or replaces of MetalFX's inputs.
            "mfx_flat" => flat = int(),
            // An exposure texture, a denoise strength and a reactive mask of one value.
            "mfx_exposure" => masks[0] = Some(real()),
            "mfx_strength" => masks[1] = Some(real()),
            "mfx_reactive" => masks[2] = Some(real()),
            "mfx_ramp" => exposure_ramp = int(),
            // An exposure per region, frames it takes to change, frames MetalFX remembers, and
            // hundredths of a pixel a frame from which what moves keeps an exposure of 1.
            "mfx_region" => curve[0] = int(),
            "mfx_region_follow" => curve[1] = int(),
            "mfx_region_held" => curve[2] = int(),
            "mfx_region_fast" => curve[3] = int(),
            // Gives back what the denoiser takes of the light, remembering that many frames, 1 for 32.
            "regain" => regain[0] = if int() == 1 { 32 } else { int() },
            "regain_tile" => regain[1] = int(),
            "regain_prior" => regain[2] = int(),
            "regain_most" => regain[3] = int(),
            "regain_wide" => regain[4] = int(),
            "regain_change" => regain[5] = int(),
            "regain_pixel" => regain[6] = int(),
            "regain_frame" => regain[7] = int(),
            "regain_soft" => regain[8] = int(),
            "regain_level" => regain[9] = int(),
            "regain_fast" => regain[10] = int(),
            "regain_clean" => regain[11] = int(),
            "regain_twice" => regain[12] = int(),
            "stages" => l.stage_passes = int() != 0,
            "nrc" => drop(neural.insert("mode".into(), value.clone())),
            k if k.starts_with("nrc_") => drop(neural.insert(k[4..].into(), value.clone())),
            // `step`: percent of today's light that the caches hold once the variant is warm.
            "frames" | "warm" | "rr" | "yaw" | "slide" | "play" | "own" | "step" | "cut"
            | "away" => {}
            _ => panic!("unknown key {key}"),
        }
    }
    for (trial, percent) in CAUSTIC_TRIAL.iter().zip(caustics) {
        trial.store(percent, Ordering::Relaxed);
    }
    UPDATE_BLOCK_TRIAL.store(update_block, Ordering::Relaxed);
    CHANGED_TRIAL.store(changed, Ordering::Relaxed);
    for (trial, value) in SNAP_TRIAL
        .iter()
        .zip(snap)
        .chain(HINT_TRIAL.iter().zip(hint))
        .chain([(&orr_scene::BRIGHTNESS_GATE, gate), (&FRESH_TRIAL, fresh)])
    {
        trial.store(value, Ordering::Relaxed);
    }
    SEEN_TRIAL.store(seen_prior, Ordering::Relaxed);
    REPEAT_TRIAL.store(repeat, Ordering::Relaxed);
    for (trial, value) in orr_output::REGAIN_TRIAL.iter().zip(regain) {
        trial.store(value, Ordering::Relaxed);
    }
    #[cfg(all(target_vendor = "apple", feature = "metalfx"))]
    {
        orr_output::metalfx::PRE_EXPOSURE_TRIAL.store(pre_exposure, Ordering::Relaxed);
        orr_output::metalfx::PRE_EXPOSURE_RAMP.store(exposure_ramp, Ordering::Relaxed);
        *orr_output::metalfx::TRIAL.lock().expect("trial") = orr_output::metalfx::Trial {
            flat,
            pre_exposure: None,
            exposure: masks[0],
            strength: masks[1],
            reactive: masks[2],
        };
    }
    #[cfg(not(all(target_vendor = "apple", feature = "metalfx")))]
    let _ = (pre_exposure, exposure_ramp, flat, masks);
    orr_output::MEAN_TRIAL.store(mean, Ordering::Relaxed);
    for (trial, value) in orr_output::SPILL_TRIAL.iter().zip(spill) {
        trial.store(value, Ordering::Relaxed);
    }
    for (trial, value) in orr_output::CURVE_TRIAL.iter().zip(curve) {
        trial.store(value, Ordering::Relaxed);
    }
    // Each setting starts with an empty table.
    neural.insert("row".into(), v.name.clone());
    neural_cache::ask(neural);
    l
}

impl Recorder {
    fn variant(&self) -> &Variant {
        &self.variants[self.at]
    }

    fn number(&self, key: &str, or: u32) -> u32 {
        self.variant()
            .get(key)
            .map_or(or, |v| v.parse().expect("a number"))
    }

    fn warm(&self) -> u32 {
        self.number(
            "warm",
            if self.variant().at.is_some() {
                script::REFERENCE_WARM
            } else if self.variant().reference() {
                REFERENCE_WARM
            } else {
                self.warm
            },
        )
    }

    fn timed(&self) -> u32 {
        if self.variant().reference() || self.variant().get("step").is_some() {
            0
        } else {
            TIMED
        }
    }

    fn frames(&self) -> u32 {
        self.number(
            "frames",
            if self.variant().reference() {
                512
            } else {
                self.frames
            },
        )
    }

    /// Whether the variant runs the script, rather than holding still for a reference.
    fn plays(&self) -> bool {
        self.script.is_some() && !self.variant().reference()
    }

    /// The script's frame that the next lit frame shows.
    fn moment(&self) -> Option<Moment> {
        let script = self.script.as_ref()?;
        let first = self.warm() + self.timed();
        Some(match self.variants.get(self.at)?.at {
            Some(at) => script.still(at),
            None => script.moment(self.lit.saturating_sub(first)),
        })
    }

    fn shoots(&self) -> bool {
        let first = self.warm() + self.timed();
        (first..first + self.span()).contains(&self.lit)
            && (!self.moves() || (self.lit - first).is_multiple_of(SWING))
            && (self.cut() == 0 || (self.lit - first + 1).is_multiple_of(self.away() + self.cut()))
    }

    fn cut(&self) -> u32 {
        self.number("cut", 0)
    }

    fn away(&self) -> u32 {
        self.number("away", 160)
    }

    /// Whether the camera faces the other way, and whether it has just turned.
    fn turned(&self) -> (bool, bool) {
        let first = self.warm() + self.timed();
        if self.cut() == 0 || self.lit < first {
            return (false, false);
        }
        let at = (self.lit - first) % (self.away() + self.cut());
        (at < self.away(), at == 0 || at == self.away())
    }

    fn moves(&self) -> bool {
        !self.plays()
            && ["yaw", "slide", "play"]
                .iter()
                .any(|k| self.number(k, 0) > 0)
    }

    /// Frames from the first whose image counts to past the last.
    fn span(&self) -> u32 {
        if self.plays() {
            self.script.as_ref().expect("a script").frames()
        } else if self.cut() > 0 {
            self.frames() * (self.away() + self.cut())
        } else if self.moves() {
            self.frames() * SWING
        } else {
            self.frames()
        }
    }

    /// Frames' worth of motion the camera is away from the view's own place.
    fn swing(&self) -> f32 {
        let first = (self.warm() + self.timed()) as i32;
        let turn = SWING as i32;
        let at = (self.lit as i32 - first + turn / 2).rem_euclid(2 * turn) - turn / 2;
        (if at <= turn / 2 { at } else { turn - at }) as f32
    }

    fn times(&self) -> bool {
        if self.plays() {
            // A step came four frames before.
            let first = self.warm() + self.timed() + 24;
            return (first..first + TIMED).contains(&self.lit);
        }
        (self.warm()..self.warm() + self.timed()).contains(&self.lit)
    }

    fn image(&mut self, shot: &Screenshot) {
        if self.plays() {
            let name = self.variant().name.clone();
            self.script.as_mut().expect("a script").image(&name, shot);
            return;
        }
        let size = shot.size.map(|s| s as usize);
        let frames = self.frames() as usize;
        let now = &mut self.now;
        let columns = size[0].div_ceil(TILE);
        if now.count == 0 {
            now.size = size;
            now.sum = vec![[0.0; 3]; size[0] * size[1]];
            now.squares = vec![0.0; size[0] * size[1]];
            now.tiles = vec![[[0.0; 2]; 3]; columns * size[1].div_ceil(TILE)];
        }
        let pixels: Vec<[f32; 3]> = shot
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| [p[0], p[1], p[2]])
            .collect();
        let mut tiles = vec![[0.0; 3]; now.tiles.len()];
        for (i, p) in pixels.iter().enumerate() {
            let y = luminance(*p);
            now.squares[i] += y * y;
            let tile = &mut tiles[i / size[0] / TILE * columns + i % size[0] / TILE];
            for c in 0..3 {
                now.sum[i][c] += f64::from(p[c]);
                tile[c] += f64::from(p[c]);
            }
        }
        let lights: Vec<f64> = tiles.iter().map(|t| luminance(*t)).collect();
        if now.count == 0 {
            now.changes = vec![0.0; lights.len()];
        } else {
            let changes = now.changes.iter_mut().zip(&now.last).zip(&lights);
            changes.for_each(|((sum, a), b)| *sum += (b - a).abs());
        }
        now.last = lights;
        for (all, tile) in now.tiles.iter_mut().zip(&tiles) {
            for c in 0..3 {
                all[c][0] += tile[c];
                all[c][1] += tile[c] * tile[c];
            }
        }
        let every = frames.div_ceil(self.kept_frames).max(1);
        if (now.count as usize).is_multiple_of(every) {
            now.kept.push(pixels);
        }
        now.count += 1;
    }

    /// Closes the variant once its images and times are in.
    fn close(&mut self, device: &Device) {
        let done = self.warm() + self.timed() + self.span();
        if self.lit < done || !self.images.is_empty() || !self.timed.is_empty() {
            return;
        }
        if self.plays() {
            self.close_played(device);
            return;
        }
        let images = std::mem::take(&mut self.now);
        let n = f64::from(images.count);
        let mean: Vec<[f64; 3]> = images.sum.iter().map(|s| s.map(|v| v / n)).collect();
        let name = self.variant().name.clone();
        save(
            &self.dir.join(format!("{}-{name}-mean.png", self.at)),
            images.size,
            &mean,
            &mean,
        );
        if let Some(at) = self.variant().at {
            let new = Reference {
                size: images.size,
                count: images.count,
                mean,
                tiles: images.tiles,
            };
            let kept = self.kept.as_deref();
            self.script.as_mut().expect("a script").keep(at, new, kept);
            self.next(device);
            return;
        }
        let last: Vec<[f64; 3]> = images
            .kept
            .last()
            .expect("a frame")
            .iter()
            .map(|p| p.map(f64::from))
            .collect();
        save(
            &self.dir.join(format!("{}-{name}-frame.png", self.at)),
            images.size,
            &last,
            &mean,
        );
        if std::env::var_os("ORR_REC_LINEAR").is_some() {
            let mean = mean.iter().map(|p| luminance(*p) as f32);
            let kept = images.kept.iter().flatten().map(|p| luminance(*p) as f32);
            let bytes: Vec<u8> = mean.chain(kept).flat_map(f32::to_le_bytes).collect();
            std::fs::write(self.dir.join(format!("{}-{name}.linear", self.at)), bytes)
                .expect("ORR_REC_LINEAR");
        }
        let keys: Vec<String> = self
            .variant()
            .keys
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        let head = format!(
            "{{\"variant\":\"{name}\",\"keys\":\"{}\",\"extent\":[{},{}],\"frames\":{}",
            keys.join(","),
            images.size[0],
            images.size[1],
            images.count,
        );
        let tail = self.times_json();
        // Scored aside, so that the GPU goes on with the next setting.
        let reference = self.reference.clone();
        if self.variant().reference() {
            let new = Reference {
                size: images.size,
                count: images.count,
                mean: mean.clone(),
                tiles: images.tiles.clone(),
            };
            if let Some(path) = &self.kept {
                new.save(path);
            }
            self.reference = Some(Arc::new(new));
        }
        let bias = self.dir.join(format!("{}-{name}-bias.png", self.at));
        self.scores.push(std::thread::spawn(move || {
            let figures = reference.map_or_else(String::new, |r| score(&images, &mean, &r, &bias));
            format!("{head}{figures}{tail}")
        }));
        self.next(device);
    }

    /// JSON fields of the variant's photons and pass times, to the end of its line.
    fn times_json(&self) -> String {
        let median = |v: &[f64]| {
            let mut v = v.to_vec();
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let mut passes: Vec<(&str, f64)> = self
            .passes
            .iter()
            .map(|(k, v)| (*k, median(v)))
            .filter(|p| p.1 >= 0.02)
            .collect();
        passes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let passes: Vec<String> = passes
            .iter()
            .map(|(k, v)| format!("\"{k}\":{v:.3}"))
            .collect();
        format!(
            ",\"photons\":[{},{},{}],\"gpu_ms\":{:.3},\"passes\":{{{}}}}}",
            median(&self.photons[0]),
            median(&self.photons[1]),
            median(&self.photons[2]),
            median(&self.totals),
            passes.join(",")
        )
    }

    /// Files the variant that ran the script.
    fn close_played(&mut self, device: &Device) {
        let v = self.variant();
        let keys: Vec<String> = v.keys.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let head = format!(
            "{{\"variant\":\"{}\",\"keys\":\"{}\"",
            v.name,
            keys.join(",")
        );
        let tail = self.times_json();
        let score = self.script.as_mut().expect("a script").score();
        // Those before it are long done, and a run that is stopped keeps them.
        self.file();
        self.scores.push(std::thread::spawn(move || {
            format!("{head}{}{tail}", score.join().expect("the frames' scores"))
        }));
        self.next(device);
    }

    /// Writes the scores of the variants that ended.
    fn file(&mut self) {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("results.jsonl"))
            .expect("results");
        for score in self.scores.drain(..) {
            let line = score.join().expect("a score");
            log::info!("{line}");
            writeln!(file, "{line}").expect("results");
        }
    }

    /// Goes on to the next variant, or ends the program after the last.
    fn next(&mut self, device: &Device) {
        self.passes.clear();
        self.totals.clear();
        self.photons = Default::default();
        self.lit = 0;
        self.at += 1;
        if self.at == self.variants.len() {
            self.file();
            log::info!("recorded every setting");
            // What still runs may use what the exit frees.
            device
                .wait_submitted(std::time::Duration::from_secs(10))
                .expect("the last frames");
            std::process::exit(0);
        }
    }
}

fn luminance<T: Copy + Into<f64>>(p: [T; 3]) -> f64 {
    let [r, g, b] = p.map(Into::into);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// [`compare`], with an image of the bias at `path`: red too bright, blue too dark.
fn score(images: &Images, mean: &[[f64; 3]], reference: &Reference, path: &Path) -> String {
    let error: Vec<[f64; 3]> = mean
        .iter()
        .zip(&reference.mean)
        .map(|(a, b)| {
            let (a, b) = (luminance(*a), luminance(*b));
            let d = (a - b) / (b + 1e-9);
            [d.max(0.0), 0.0, (-d).max(0.0)]
        })
        .collect();
    let one = vec![[0.2; 3]; error.len()];
    save(path, images.size, &error, &one);
    compare(images, mean, reference, &path.with_extension("tiles"))
}

/// JSON fields of how `images`, whose mean is `mean`, compare with `reference`.
/// Each tile's FLIP goes to `tiles_file`, 32-bit floats row by row.
fn compare(images: &Images, mean: &[[f64; 3]], reference: &Reference, tiles_file: &Path) -> String {
    let truth = &reference.mean;
    assert_eq!(images.size, reference.size, "the reference's size");
    let n = f64::from(images.count);
    let count = truth.len() as f64;
    let light: f64 = truth.iter().map(|p| luminance(*p)).sum::<f64>() / count;
    let floor = FLOOR * light;
    let bias = mean.iter().map(|p| luminance(*p)).sum::<f64>() / count / light - 1.0;
    // Each tile's squared relative difference less the variance its two means have.
    let (width, columns) = (images.size[0], images.size[0].div_ceil(TILE));
    let variance = |[s, q]: [f64; 2], n: f64| ((q - s * s / n) / (n - 1.0)).max(0.0) / n;
    let (mut tile_bias, mut tile_abs, mut heavy) = (0.0, 0.0, 0);
    for (i, (a, b)) in images.tiles.iter().zip(&reference.tiles).enumerate() {
        let w = TILE.min(width - i % columns * TILE);
        let h = TILE.min(images.size[1] - i / columns * TILE);
        let area = (w * h) as f64;
        let m = f64::from(reference.count);
        let base = (0..3).map(|c| b[c][0] / m / area).sum::<f64>() / 3.0 + floor;
        let (mut square, mut spread) = (0.0, 0.0);
        for c in 0..3 {
            let d = (a[c][0] / n - b[c][0] / m) / area / base;
            square += d * d / 3.0;
            spread += (variance(a[c], n) + variance(b[c], m)) / (area * area * base * base) / 3.0;
        }
        let real = (square - spread).max(0.0);
        tile_bias += real;
        tile_abs += real.sqrt();
        heavy += u32::from(real.sqrt() > 0.05);
    }
    let tiles = images.tiles.len() as f64;
    // How much a tile's light changes from one image to the next: the median tile and the one that 95
    // of 100 stay under.
    let mut flicker: Vec<f64> = (images.changes.iter().zip(&images.tiles))
        .map(|(change, t)| {
            let light = luminance([t[0][0], t[1][0], t[2][0]]);
            change / (n - 1.0).max(1.0) / (light / n + floor * (TILE * TILE) as f64)
        })
        .collect();
    flicker.sort_by(f64::total_cmp);
    let flicker = [0.5, 0.95].map(|q| flicker[(q * (flicker.len() - 1) as f64) as usize]);
    let noise = mean
        .iter()
        .zip(&images.squares)
        .map(|(p, q)| {
            let y = luminance(*p);
            ((q - n * y * y) / (n - 1.0)).max(0.0).sqrt() / (y + floor)
        })
        .sum::<f64>()
        / count;
    let error = |frame: &mut dyn Iterator<Item = f64>| {
        let sum: f64 = frame
            .zip(truth)
            .map(|(a, b)| {
                let b = luminance(*b);
                ((a - b).abs() / (b + floor)).min(1.0)
            })
            .sum();
        sum / count
    };
    let kept = images.kept.len() as f64;
    let single = images
        .kept
        .iter()
        .map(|f| error(&mut f.iter().map(|p| luminance(*p))))
        .sum::<f64>()
        / kept;
    // How far a frame's mean over blocks of 1, 3, 6, 12 and 24 pixels on a side is from that of all
    // frames: what noise a denoiser that averages that many pixels leaves.
    let blocks = [1, 3, 6, 12, 24].map(|side: usize| {
        let across = width / side;
        let down = images.size[1] / side;
        let mut sum = 0.0;
        for f in &images.kept {
            for block in 0..across * down {
                let (x, y) = (block % across * side, block / across * side);
                let (mut now, mut all) = (0.0, 0.0);
                for i in (y..y + side).flat_map(|y| (x..x + side).map(move |x| y * width + x)) {
                    now += luminance(f[i]);
                    all += luminance(mean[i]);
                }
                let area = (side * side) as f64;
                sum += (now - all).abs() / (all + floor * area);
            }
        }
        sum / (kept * (across * down) as f64)
    });
    // The share of the light that lies over 4, 16 and 64 times what the reference has at its pixel:
    // what rare bright pixels carry.
    let spikes = [4.0, 16.0, 64.0].map(|most| {
        let (mut over, mut all) = (0.0, 0.0);
        for (p, truth) in images.kept.iter().flat_map(|f| f.iter().zip(truth)) {
            let y = luminance(*p);
            over += (y - most * (luminance(*truth) + floor)).max(0.0);
            all += y;
        }
        over / all.max(f64::MIN_POSITIVE)
    });
    // The bias of the darkest fifth of the reference's tiles, of the next, and so on; and the share
    // of all light that lies in the wrong tile once the image is as bright as the reference.
    let light_in = |tiles: &[[[f64; 2]; 3]], n: f64| -> Vec<f64> {
        let sums = |t: &[[f64; 2]; 3]| luminance([t[0][0], t[1][0], t[2][0]]) / n;
        tiles.iter().map(sums).collect()
    };
    let (own, right) = (
        light_in(&images.tiles, n),
        light_in(&reference.tiles, f64::from(reference.count)),
    );
    let mut order: Vec<usize> = (0..right.len()).collect();
    order.sort_by(|a, b| right[*a].total_cmp(&right[*b]));
    let bias_by_light: Vec<f64> = order
        .chunks(right.len().div_ceil(5))
        .map(|of| {
            let sum = |v: &[f64]| of.iter().map(|&i| v[i]).sum::<f64>();
            sum(&own) / sum(&right).max(f64::MIN_POSITIVE) - 1.0
        })
        .collect();
    let misplaced = own
        .iter()
        .zip(&right)
        .map(|(a, b)| (a / (1.0 + bias) - b).abs())
        .sum::<f64>()
        / 2.0
        / right.iter().sum::<f64>();
    // How much of the reference's steps from pixel to pixel the mean image has, in the logarithm
    // of the light: under 1 where edges and texture are softer.
    let down = images.size[1];
    let logs = |image: &[[f64; 3]]| -> Vec<f64> {
        let log = |p: &[f64; 3]| (luminance(*p).max(0.0) + floor).ln();
        image.iter().map(log).collect()
    };
    let (soft, sharp) = (logs(mean), logs(truth));
    let (mut both, mut square) = (0.0, 0.0);
    for i in 0..sharp.len() {
        let (x, y) = (i % width, i / width);
        for next in [
            (x + 1 < width).then_some(i + 1),
            (y + 1 < down).then_some(i + width),
        ] {
            if let Some(next) = next {
                let step = sharp[next] - sharp[i];
                both += step * (soft[next] - soft[i]);
                square += step * step;
            }
        }
    }
    let sharpness = both / square.max(f64::MIN_POSITIVE);
    let flat = |image: &[[f64; 3]]| -> Vec<f32> {
        image
            .iter()
            .flat_map(|p| p.map(|v| v.max(0.0) as f32))
            .collect()
    };
    let truth_flat = flat(truth);
    let flip = &|frame: &[f32]| flip_map(&truth_flat, frame, images.size);
    let (flips, flip_mean) = std::thread::scope(|scope| {
        let frames: Vec<_> = images
            .kept
            .iter()
            .map(|f| {
                let flat = f
                    .iter()
                    .flat_map(|p| p.map(|v| v.max(0.0)))
                    .collect::<Vec<_>>();
                scope.spawn(move || flip(&flat))
            })
            .collect();
        let mean = flip(&flat(mean));
        let flips: Vec<_> = frames
            .into_iter()
            .map(|f| f.join().expect("FLIP"))
            .collect();
        (flips, average(&mean))
    });
    // The kept frames' mean FLIP over each tile, for the worst places and to compare settings by.
    let mut worst = vec![0.0f64; images.tiles.len()];
    for (i, sum) in worst.iter_mut().enumerate() {
        let (x, y) = (i % columns * TILE, i / columns * TILE);
        let (w, h) = (TILE.min(width - x), TILE.min(images.size[1] - y));
        for map in &flips {
            for at in (y..y + h).flat_map(|y| (x..x + w).map(move |x| y * width + x)) {
                *sum += f64::from(map[at]) / (kept * (w * h) as f64);
            }
        }
    }
    let bytes: Vec<u8> = worst
        .iter()
        .flat_map(|v| (*v as f32).to_le_bytes())
        .collect();
    std::fs::write(tiles_file, bytes).expect("the tiles");
    // Each tile's light over the reference's, how uneven it is (standard deviation over mean) in the mean, in the
    // first kept frame and in the reference, and its flicker.
    let mut light_bytes = Vec::with_capacity(images.tiles.len() * 20);
    for i in 0..images.tiles.len() {
        let (x, y) = (i % columns * TILE, i / columns * TILE);
        let (w, h) = (TILE.min(width - x), TILE.min(images.size[1] - y));
        let of = |value: &dyn Fn(usize) -> f64| {
            let (mut sum, mut squares) = (0.0, 0.0);
            for at in (y..y + h).flat_map(|y| (x..x + w).map(move |x| y * width + x)) {
                let v = value(at);
                sum += v;
                squares += v * v;
            }
            let area = (w * h) as f64;
            let m = sum / area;
            (m, (squares / area - m * m).max(0.0).sqrt() / (m + floor))
        };
        let all = of(&|at| luminance(mean[at]));
        let one = of(&|at| luminance(images.kept[0][at]));
        let truth = of(&|at| luminance(truth[at]));
        let change = images.changes[i] / (n - 1.0).max(1.0) / ((w * h) as f64 * (all.0 + floor));
        for v in [all.0 / (truth.0 + 1e-9), all.1, one.1, truth.1, change] {
            light_bytes.extend((v as f32).to_le_bytes());
        }
    }
    std::fs::write(tiles_file.with_extension("light"), light_bytes).expect("the tiles");
    worst.sort_by(f64::total_cmp);
    let worst = [0.95, 0.99, 1.0].map(|q| worst[(q * (worst.len() - 1) as f64) as usize]);
    let flips: f32 = flips.iter().map(|f| average(f)).sum();
    format!(
        ",\"bias\":{bias:.5},\"tile_bias_rms\":{:.5},\"tile_bias_mean\":{:.5},\"tiles_over_5pct\":{:.4},\"noise\":{noise:.4},\"error_frame\":{single:.4},\"error_mean\":{:.4},\"flip_frame\":{:.4},\"flip_mean\":{:.4},\"flicker\":{:.5},\"flicker_95\":{:.5},\"flip_tiles\":{worst:.4?},\"blocks\":{blocks:.4?},\"spikes\":{spikes:.4?},\"bias_by_light\":{bias_by_light:.4?},\"misplaced\":{misplaced:.5},\"sharpness\":{sharpness:.4}",
        (tile_bias / tiles).sqrt(),
        tile_abs / tiles,
        f64::from(heavy) / tiles,
        error(&mut mean.iter().map(|p| luminance(*p))),
        f64::from(flips) / kept,
        flip_mean,
        flicker[0],
        flicker[1],
    )
}

/// Mean HDR-FLIP of linear Rec.709 `frame` against `reference`, at the reference's exposures.
fn hdr_flip(reference: &[f32], frame: &[f32], size: [usize; 2]) -> f32 {
    average(&flip_map(reference, frame, size))
}

fn average(map: &[f32]) -> f32 {
    (map.iter().map(|v| f64::from(*v)).sum::<f64>() / map.len() as f64) as f32
}

/// HDR-FLIP of each pixel.
fn flip_map(reference: &[f32], frame: &[f32], size: [usize; 2]) -> Vec<f32> {
    let image = |v: &[f32]| nv_flip::FlipImageRgbF32::with_data(size[0] as u32, size[1] as u32, v);
    let reference = image(reference);
    let (start, stop) = reference
        .compute_exposures(nv_flip::Tonemapper::Aces)
        .expect("exposures");
    let parameters = nv_flip::HdrFlipParameters {
        pixels_per_degree: nv_flip::DEFAULT_PIXELS_PER_DEGREE,
        tonemapper: nv_flip::Tonemapper::Aces,
        start_exposure: Some(start),
        stop_exposure: Some(stop),
        num_exposures: None,
    };
    let out = nv_flip::flip_hdr(&reference, &image(frame), &parameters).expect("HDR-FLIP");
    out.error_map.to_vec()
}

/// Writes `image` tone mapped by the mean luminance of `exposed`.
fn save(path: &Path, size: [usize; 2], image: &[[f64; 3]], exposed: &[[f64; 3]]) {
    let light = exposed.iter().map(|p| luminance(*p)).sum::<f64>() / exposed.len() as f64;
    let bytes: Vec<u8> = image
        .iter()
        .flat_map(|p| {
            p.map(|v| {
                let v = v.max(0.0) / light.max(1e-9) * 0.5;
                ((v / (1.0 + v)).powf(1.0 / 2.2) * 255.0).round() as u8
            })
        })
        .collect();
    let file = std::fs::File::create(path).expect("image");
    let mut enc = png::Encoder::new(
        std::io::BufWriter::new(file),
        size[0] as u32,
        size[1] as u32,
    );
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()
        .and_then(|mut w| w.write_image_data(&bytes))
        .expect("image");
}

/// The frame about to open: files what the last ones left, and says whether this one's passes are
/// timed exactly. `photons` are those the frame of `stats` started, the caustic cells its views
/// read and those of them newly read.
pub(crate) fn begin(
    device: &Device,
    stats: &FrameStats,
    photons: [u32; 3],
    mut shots: impl FnMut(ViewHistoryId, u64) -> Vec<Screenshot>,
) -> bool {
    let Some(mut r) = recorder() else {
        return false;
    };
    if let Some(history) = r.history {
        for shot in shots(history, stats.frame) {
            if r.images.remove(&shot.frame) {
                for (all, n) in r.photons.iter_mut().zip(photons) {
                    all.push(f64::from(n));
                }
                r.image(&shot);
            }
        }
    }
    if r.timed.remove(&stats.frame) {
        let mut frame: BTreeMap<&'static str, f64> = BTreeMap::new();
        for p in &stats.gpu {
            *frame.entry(p.name).or_default() += p.gpu_ms;
        }
        r.totals.push(frame.values().sum());
        for (name, ms) in frame {
            r.passes.entry(name).or_default().push(ms);
        }
    }
    r.timed.retain(|&f| f > stats.frame);
    r.close(device);
    r.times()
}

fn upscale(mode: UpscaleMode) -> Reconstruction {
    Reconstruction::Upscale(UpscaleQuality::Fixed(mode))
}

/// The view, lighting and output a render of `view` takes instead.
pub(crate) fn settings<'a>(
    view: &LitView<'a>,
    own: &ViewLighting,
    output: &ViewOutput,
) -> (LitView<'a>, ViewLighting, ViewOutput) {
    let (mut view, mut lit, mut output) = (*view, *own, output.clone());
    if let Some(mut r) = recorder()
        && *r.history.get_or_insert(view.history) == view.history
    {
        lit = lighting(r.variant(), own);
        if r.lit == 0 {
            // Nothing of the variant before.
            neural_cache::STEP_TRIAL.store(0, Ordering::Relaxed);
        } else if r.lit + 1 == r.warm() {
            neural_cache::STEP_TRIAL.store(r.number("step", 100), Ordering::Relaxed);
        }
        view.lens.shutter = 0.0;
        let (turned, now) = r.turned();
        view.camera_cut = r.lit == 0 || now;
        if turned {
            view.rotation *= Quat::from_rotation_y(std::f32::consts::PI);
        }
        if r.moves() {
            let swing = r.swing();
            let slide = view.rotation * Vec3::X * (1e-3 * r.number("slide", 0) as f32 * swing);
            view.position += slide.as_dvec3();
            let yaw = (0.01 * r.number("yaw", 0) as f32 * swing).to_radians();
            view.rotation *= Quat::from_rotation_y(yaw);
        }
        view.screenshot = r
            .shoots()
            .then_some(ScreenshotRequest::SceneReferred { rec709: true });
        match r.variant().get("rr") {
            Some("0") | None => output.reconstruction = Reconstruction::Off,
            Some("dlaa") => output.reconstruction = Reconstruction::Dlaa,
            Some("1") => output.reconstruction = Reconstruction::default(),
            Some("balanced") => output.reconstruction = upscale(UpscaleMode::Balanced),
            Some("performance") => output.reconstruction = upscale(UpscaleMode::Performance),
            Some("ultra") => output.reconstruction = upscale(UpscaleMode::UltraPerformance),
            Some(v) => panic!("rr={v}"),
        }
    }
    (view, lit, output)
}

/// Frames from the moment every image of a recording shows to the one the next frame shows: 0
/// without one, and to and fro with the camera's swing in a setting with `play`. A program that
/// takes its scene's clock from this moves the same way past the same image every time. Asked
/// after [`crate::Renderer::begin_frame`].
pub fn play() -> f32 {
    recorder().map_or(0.0, |r| match r.number("play", 0) {
        0 => 0.0,
        speed => r.swing() * speed as f32,
    })
}

/// Frame `id` rendered the view of `history` with the pipelines it asked for, or didn't (`exact`).
pub(crate) fn rendered(history: ViewHistoryId, id: u64, exact: bool) {
    let Some(mut r) = recorder() else {
        return;
    };
    if r.history != Some(history) || !exact {
        return;
    }
    if r.shoots() {
        r.images.insert(id);
    }
    if r.times() {
        r.timed.insert(id);
    }
    r.lit += 1;
}

/// What the script of a recorded run has the next frame show; none without one.
pub fn moment() -> Option<Moment> {
    recorder()?.moment()
}
