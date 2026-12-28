//! Experiment: measures any program's view against the accumulation reference. With `ORR_REC` set
//! to a directory, the first history a program renders runs each setting of `ORR_REC_VARIANTS` in
//! turn, separated by `|`: a name, then after a colon `key=value` pairs separated by commas. The
//! setting named `ref` is the reference the others are compared with, and must come first. Each
//! runs `ORR_REC_WARM` frames (64), 16 with exact pass times and `ORR_REC_FRAMES` (32) whose
//! images count. With `yaw` (hundredths of a degree a frame) or `slide` (millimeters a frame, to the
//! right) the camera swings to and fro, and the images that count are those taken as it passes the
//! view's own place, one every 16 frames. With `cut` the camera
//! faces the other way for `away` frames (160) before each image, which is the `cut`th frame after
//! it turns back at once. The program exits after the last one. With
//! `ORR_REC_REF` the reference is kept in that file, and a later run of the same view takes it from
//! there in place of recording `ref`. `results.jsonl` in the directory gets a
//! line per setting. `ORR_REC_BOX` adds the grain in boxes of the image to it: see `grains`.
//!
//! With `ORR_REC_SCRIPT` the lights change or things move while a setting runs, and every frame
//! counts. `record/script.rs` describes it.

use std::collections::{BTreeMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use orr_gpu::Device;
use orr_lighting::{CausticStats, HOLD_TRIAL, LightingDebugView, ReferenceSettings, ViewLighting};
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
/// Frames before the timed ones whose mean duration is a whole frame's, the GPU's work overlapping as
/// it does for a program.
const PACED: u32 = 64;
/// Frames between a moving camera's passes of the view's own place.
const SWING: u32 = 16;
/// Frames before a reference's first counts: nothing it shows is kept from frame to frame but
/// where its photons start.
const REFERENCE_WARM: u32 = 8;
/// Pixels on a side of the tiles that bias is measured over.
const TILE: usize = 16;
/// Single frames kept for FLIP.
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
    history: Option<ViewHistoryId>,
    at: usize,
    /// Lit frames of the variant so far.
    lit: u32,
    /// Frame ids whose image, and whose pass times, are to come.
    images: HashSet<u64>,
    timed: HashSet<u64>,
    /// The frames that pace a setting, and the time that any pass of each was at work on the GPU.
    overlapping: HashSet<u64>,
    busy: Vec<f64>,
    /// When the frames that pace a setting began, each and the one after them.
    paced: Vec<std::time::Instant>,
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
    /// The last frame whose caustics were filed.
    traced: u64,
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
            history: None,
            at: 0,
            lit: 0,
            images: HashSet::new(),
            timed: HashSet::new(),
            overlapping: HashSet::new(),
            busy: Vec::new(),
            paced: Vec::new(),
            passes: BTreeMap::new(),
            totals: Vec::new(),
            photons: Default::default(),
            now: Images::default(),
            reference,
            kept,
            scores: Vec::new(),
            script,
            traced: 0,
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
    if v.reference() {
        l.reference = Some(ReferenceSettings::default());
        l.max_bounces = 32;
        l.dielectric_depth = 64;
        l.sparse_paths = false;
        l.light_reuse = None;
        l.pixel_fraction = 1.0;
    }
    // Photons in every frame, and how the grid holds between shots where they are not.
    let mut hold = [0, 1, 240, 16, 40, 0, 100, 0, 0, 0, 50];
    for (key, value) in &v.keys {
        let int = || -> u32 { value.parse().unwrap_or_else(|_| panic!("{key}={value}")) };
        match key.as_str() {
            "seed" => l.seed = int(),
            "sparse" => l.sparse_paths = int() != 0,
            // Frames between photons while nothing changes, and while something always does.
            "hold" => hold[0] = int(),
            "hold_moving" => hold[1] = int(),
            "hold_steady" => hold[2] = int(),
            "hold_settled" => hold[3] = int(),
            // Tenths of a sigma.
            "hold_sigma" => hold[4] = int(),
            // A part of the photons in each frame between shots instead of none.
            "hold_spread" => hold[5] = int(),
            // Percent of the photons, and the least at casters that move.
            "hold_photons" => hold[6] = int(),
            "hold_least" => hold[7] = int(),
            // Frames of history for cells that few photons reach.
            "hold_faint" => hold[8] = int(),
            // Cells across which reads spread where photons are few, and how few, in hundredths.
            "hold_wide" => hold[9] = int(),
            "hold_few" => hold[10] = int(),
            "stages" => l.stage_passes = int() != 0,
            // The caustic photons' light alone.
            "caustics" if int() != 0 => l.debug_view = LightingDebugView::Caustics,
            "caustics" => {}
            "frames" | "warm" | "rr" | "yaw" | "slide" | "cut" | "away" | "roll" => {}
            _ => panic!("unknown key {key}"),
        }
    }
    for (trial, value) in HOLD_TRIAL.iter().zip(hold) {
        trial.store(value, Ordering::Relaxed);
    }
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
        if self.variant().reference() { 0 } else { TIMED }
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
            // `roll`: the script starts with the frames that pace the setting, to time it.
            None if self.number("roll", 0) != 0 => {
                script.moment(self.lit.saturating_sub(self.warm() - PACED))
            }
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
        !self.plays() && (self.number("yaw", 0) > 0 || self.number("slide", 0) > 0)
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
        for (all, tile) in now.tiles.iter_mut().zip(&tiles) {
            for c in 0..3 {
                all[c][0] += tile[c];
                all[c][1] += tile[c] * tile[c];
            }
        }
        let every = frames.div_ceil(KEPT).max(1);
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
            let grain = grains(&images, &mean);
            format!("{head}{figures}{grain}{tail}")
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
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let mut paces: Vec<f64> = self
            .paced
            .windows(2)
            .map(|t| 1e3 * (t[1] - t[0]).as_secs_f64())
            .collect();
        paces.sort_by(f64::total_cmp);
        // The share of the frames that ran photons.
        let shots = self.photons[0].iter().filter(|&&n| n > 0.0).count() as f64
            / self.photons[0].len().max(1) as f64;
        // A pass that some frames skip counts by its mean.
        let mut passes: Vec<(&str, f64)> = self
            .passes
            .iter()
            .map(|(k, v)| (*k, v.iter().sum::<f64>() / f64::from(TIMED)))
            .filter(|p| p.1 >= 0.02)
            .collect();
        passes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let passes: Vec<String> = passes
            .iter()
            .map(|(k, v)| format!("\"{k}\":{v:.3}"))
            .collect();
        format!(
            ",\"photons\":[{},{},{}],\"shots\":{:.4},\"photons_mean\":{:.0},\"frame_ms\":{:.3},\"slowest_ms\":{:.3},\"busy_ms\":{:.3},\"gpu_ms\":{:.3},\"passes\":{{{}}}}}",
            median(&self.photons[0]),
            median(&self.photons[1]),
            median(&self.photons[2]),
            shots,
            mean(&self.photons[0]),
            mean(&paces),
            // Of the slowest sixteenth.
            mean(&paces[paces.len() - paces.len().div_ceil(16)..]),
            median(&self.busy),
            mean(&self.totals),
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

    /// Adds the caustics of the frame of `stats` to `caustics.csv`: the setting, its frames so
    /// far, the frame, the photons and what the grid held.
    fn trace(&mut self, stats: &FrameStats, c: &CausticStats) {
        if self.traced == stats.frame || self.at == self.variants.len() {
            return;
        }
        self.traced = stats.frame;
        let (at, lit) = (self.at, self.lit);
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("caustics.csv"))
            .expect("the caustics");
        writeln!(
            file,
            "{at},{lit},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            stats.frame,
            c.started,
            c.deposits,
            c.read,
            c.fresh,
            c.changed,
            c.unsettled,
            c.restless,
            c.interval,
            c.layers,
            c.movers,
            c.still,
            c.occupied,
            c.finest
        )
        .expect("the caustics");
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
        self.busy.clear();
        self.paced.clear();
        self.overlapping.clear();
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
    compare(images, mean, reference)
}

/// JSON fields of how `images`, whose mean is `mean`, compare with `reference`.
fn compare(images: &Images, mean: &[[f64; 3]], reference: &Reference) -> String {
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
    // The tiles whose light is the most times the truth's, and where they lie.
    let mut over = Vec::new();
    for (i, (a, b)) in images.tiles.iter().zip(&reference.tiles).enumerate() {
        let w = TILE.min(width - i % columns * TILE);
        let h = TILE.min(images.size[1] - i / columns * TILE);
        let area = (w * h) as f64;
        let m = f64::from(reference.count);
        let base = (0..3).map(|c| b[c][0] / m / area).sum::<f64>() / 3.0 + floor;
        let light = (0..3).map(|c| a[c][0] / n / area).sum::<f64>() / 3.0 + floor;
        over.push((light / base, i % columns * TILE, i / columns * TILE));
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
    over.sort_by(|a, b| b.0.total_cmp(&a.0));
    let over: Vec<String> = over
        .iter()
        .take(3)
        .map(|(times, x, y)| format!("[{times:.2},{x},{y}]"))
        .collect();
    let tiles = images.tiles.len() as f64;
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
    let flat = |image: &[[f64; 3]]| -> Vec<f32> {
        image
            .iter()
            .flat_map(|p| p.map(|v| v.max(0.0) as f32))
            .collect()
    };
    let truth_flat = flat(truth);
    let flip = &|frame: &[f32]| hdr_flip(&truth_flat, frame, images.size);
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
        let flips: f32 = frames.into_iter().map(|f| f.join().expect("FLIP")).sum();
        (flips, mean)
    });
    format!(
        ",\"bias\":{bias:.5},\"tile_bias_rms\":{:.5},\"tile_bias_mean\":{:.5},\"tiles_over_5pct\":{:.4},\"brightest_tiles\":[{}],\"noise\":{noise:.4},\"error_frame\":{single:.4},\"error_mean\":{:.4},\"flip_frame\":{:.4},\"flip_mean\":{:.4}",
        (tile_bias / tiles).sqrt(),
        tile_abs / tiles,
        f64::from(heavy) / tiles,
        over.join(","),
        error(&mut mean.iter().map(|p| luminance(*p))),
        f64::from(flips) / kept,
        flip_mean,
    )
}

/// JSON field of the grain in each box of `ORR_REC_BOX`, `x0,y0,x1,y1` in pixels with `;` between
/// boxes: of the kept frames, and of the mean image.
fn grains(images: &Images, mean: &[[f64; 3]]) -> String {
    let Ok(boxes) = std::env::var("ORR_REC_BOX") else {
        return String::new();
    };
    let of_mean: Vec<f64> = mean.iter().map(|p| luminance(*p)).collect();
    let of_frames: Vec<Vec<f64>> = images
        .kept
        .iter()
        .map(|f| f.iter().map(|p| luminance(*p)).collect())
        .collect();
    let figures: Vec<String> = boxes
        .split(';')
        .map(|b| {
            let edges: Vec<usize> = b
                .split(',')
                .map(|v| v.parse().expect("ORR_REC_BOX"))
                .collect();
            let edges = edges.try_into().expect("four edges");
            let frames = of_frames.iter().map(|f| grain(f, images.size, edges));
            let frames = frames.sum::<f64>() / of_frames.len() as f64;
            format!("[{frames:.5},{:.5}]", grain(&of_mean, images.size, edges))
        })
        .collect();
    format!(",\"grain\":[{}]", figures.join(","))
}

/// How far the pixels of a box lie from the median of the 5x5 pixels around each, over the box's
/// mean.
fn grain(image: &[f64], size: [usize; 2], [x0, y0, x1, y1]: [usize; 4]) -> f64 {
    let (mut off, mut light) = (0.0, 0.0);
    for y in y0..y1.min(size[1]) {
        for x in x0..x1.min(size[0]) {
            let mut around: Vec<f64> = (y.saturating_sub(2)..(y + 3).min(size[1]))
                .flat_map(|v| {
                    let row = v * size[0];
                    &image[row + x.saturating_sub(2)..row + (x + 3).min(size[0])]
                })
                .copied()
                .collect();
            around.sort_by(f64::total_cmp);
            let here = image[y * size[0] + x];
            off += (here - around[around.len() / 2]).abs();
            light += here;
        }
    }
    off / light.max(1e-30)
}

/// Mean HDR-FLIP of linear Rec.709 `frame` against `reference`, at the reference's exposures.
fn hdr_flip(reference: &[f32], frame: &[f32], size: [usize; 2]) -> f32 {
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
    nv_flip::FlipPool::from_image(&out.error_map).mean()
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
/// timed exactly. `caustics` are those of the frame of `stats`.
pub(crate) fn begin(
    device: &Device,
    stats: &FrameStats,
    caustics: &CausticStats,
    mut shots: impl FnMut(ViewHistoryId, u64) -> Vec<Screenshot>,
) -> bool {
    let Some(mut r) = recorder() else {
        return false;
    };
    r.trace(stats, caustics);
    let photons = [caustics.started, caustics.read, caustics.fresh];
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
    if r.overlapping.remove(&stats.frame) {
        r.busy.push(busy(stats));
    }
    r.overlapping.retain(|&f| f > stats.frame);
    r.timed.retain(|&f| f > stats.frame);
    r.close(device);
    r.times()
}

/// Milliseconds that any pass of the frame was at work, passes that overlap counted once.
fn busy(stats: &FrameStats) -> f64 {
    let mut spans: Vec<_> = stats.gpu.iter().filter_map(|p| p.cpu).collect();
    spans.sort();
    let mut all = std::time::Duration::ZERO;
    let mut until = None;
    for (begin, end) in spans {
        let from = until.map_or(begin, |u| begin.max(u));
        if end > from {
            all += end - from;
            until = Some(end);
        }
    }
    1e3 * all.as_secs_f64()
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
    let warm = r.warm();
    if (warm.saturating_sub(PACED)..warm).contains(&r.lit) {
        r.overlapping.insert(id);
    }
    r.lit += 1;
    if (warm.saturating_sub(PACED)..=warm).contains(&r.lit) {
        r.paced.push(std::time::Instant::now());
    }
}

/// What the script of a recorded run has the next frame show; none without one.
pub fn moment() -> Option<Moment> {
    recorder()?.moment()
}
