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
//! line per setting.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use orr_gpu::Device;
use orr_lighting::{
    CAUSTIC_TRIAL, LAUNCH_PASSES, REPEAT_TRIAL, ReferenceSettings, UPDATE_BLOCK_TRIAL,
    ViewLighting, neural_cache,
};
use orr_math::{Quat, Vec3};
use orr_output::{
    Reconstruction, Screenshot, ScreenshotRequest, UpscaleMode, UpscaleQuality, ViewOutput,
};
use orr_scene::{
    BOUNCE_TRIAL, FrameStats, RT_ERROR_TRIAL, TRIAL_BOUNCE_TWICE, TRIAL_CONE_SHIFT,
    TRIAL_FLAT_NORMALS, TRIAL_GRAY, TRIAL_LITE, TRIAL_NO_SHADOWS, TRIAL_OWN_MIPS,
    TRIAL_REACH_SHIFT, TRIAL_SHADOW_SHIFT, ViewHistoryId,
};

use crate::LitView;

/// Frames with exact pass times.
const TIMED: u32 = 16;
/// Frames between a moving camera's passes of the view's own place.
const SWING: u32 = 16;
/// Frames before a reference's first counts: nothing it shows is kept from frame to frame but
/// where its photons start.
const REFERENCE_WARM: u32 = 8;
/// Pixels on a side of the tiles that bias is measured over.
const TILE: usize = 16;
/// Single frames kept for FLIP.
const KEPT: usize = 4;
/// Frames before the timed ones whose mean duration is a whole frame's, the GPU's work overlapping as
/// it does for a program.
const PACED: u32 = 40;
/// Least bytes of a label of device memory that a line lists.
const LISTED: u64 = 8 << 20;
/// Share of the mean luminance added to a ratio's denominator.
const FLOOR: f64 = 0.01;

struct Variant {
    name: String,
    keys: Vec<(String, String)>,
}

impl Variant {
    fn get(&self, key: &str) -> Option<&str> {
        let found = self.keys.iter().find(|(k, _)| k == key);
        found.map(|(_, v)| v.as_str())
    }

    fn reference(&self) -> bool {
        self.name == "ref"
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
    /// The figures of the last frame filed.
    before: Option<FrameStats>,
    /// Frames whose passes overlap, as `frame_ms` counts them, and of each the time that any pass was
    /// at work on the GPU and the time of the render thread.
    overlapping: HashSet<u64>,
    /// A line for each frame in frames.csv: what the denoiser took and what ran beside it.
    each: String,
    busy: Vec<f64>,
    cpu: Vec<f64>,
    passes: BTreeMap<&'static str, Vec<f64>>,
    totals: Vec<f64>,
    /// When the frames that pace a setting began, and how long each took.
    paced: Option<std::time::Instant>,
    pace: f64,
    /// The last frame's scales of the error thresholds geometry is chosen by, for memory and for
    /// the cuts rays trace.
    detail: [f32; 2],
    /// Caustic photons started, cells read and those of them newly read, of each image's frame.
    photons: [Vec<f64>; 3],
    now: Images,
    reference: Option<Arc<Reference>>,
    /// Where the reference is kept for later runs.
    kept: Option<PathBuf>,
    scores: Vec<std::thread::JoinHandle<String>>,
    /// Settings whose images are scored at once (`ORR_REC_SCORED`), which at 3840 x 2160 takes several
    /// gigabytes each.
    scored: u32,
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
            }
        });
        let mut variants: Vec<Variant> = variants.collect();
        let kept = std::env::var_os("ORR_REC_REF").map(PathBuf::from);
        let reference = kept.as_deref().and_then(Reference::load).map(Arc::new);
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
            before: None,
            overlapping: HashSet::new(),
            each: String::new(),
            busy: Vec::new(),
            cpu: Vec::new(),
            passes: BTreeMap::new(),
            totals: Vec::new(),
            paced: None,
            pace: 0.0,
            detail: [1.0; 2],
            photons: Default::default(),
            now: Images::default(),
            reference,
            kept,
            scores: Vec::new(),
            scored: number("ORR_REC_SCORED", 2).max(1),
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
        l.pixel_fill = 0;
    }
    let mut caustics = [100; 3];
    let mut update_block = 0;
    let mut repeat = 0;
    let mut regain = 0;
    let mut pre_exposure = 1;
    let mut trial = 0;
    let mut rt_error = 100;
    let mut launches = false;
    let mut neural: BTreeMap<String, String> = [("mode".into(), "0".into())].into();
    for (key, value) in &v.keys {
        let int = || -> u32 { value.parse().unwrap_or_else(|_| panic!("{key}={value}")) };
        let real = || -> f32 { value.parse().unwrap_or_else(|_| panic!("{key}={value}")) };
        match key.as_str() {
            "seed" => l.seed = int(),
            "bounces" => l.max_bounces = int(),
            "depth" => l.dielectric_depth = int(),
            "pixels" => l.pixel_fraction = real(),
            "fill" => l.pixel_fill = int(),
            "sparse" => l.sparse_paths = int() != 0,
            "sss" => l.sss_max_steps = int(),
            "di" => l.primary_di_candidates = int(),
            "bdi" => l.bounce_di_candidates = int(),
            "exp" => l.experiment |= int(),
            // Percent, in quarters.
            "seen" => l.experiment |= (int() / 25 + 1).min(3) << 2,
            "walks" => l.experiment |= int() << 8,
            "view_roulette" => l.experiment |= int() << 12,
            "bounce_roulette" => l.experiment |= int() << 16,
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
                });
            }
            "reuse_near" => {
                l.light_reuse = Some(orr_lighting::LightReuse {
                    neighbors: int(),
                    ..l.light_reuse.unwrap_or_default()
                });
            }
            "reuse_cap" => {
                l.light_reuse = Some(orr_lighting::LightReuse {
                    confidence_cap: real(),
                    ..l.light_reuse.unwrap_or_default()
                });
            }
            // Percent of the scene's own.
            "cell_photons" => caustics[0] = int(),
            "photon_history" => caustics[1] = int(),
            "photons" => caustics[2] = int(),
            "update_block" => update_block = int(),
            // Launches of the view's paths a frame, averaged before any denoiser: what light with
            // little noise would give.
            "repeat" => repeat = int(),
            // Gives back the light the denoiser takes away.
            "regain" => regain = int(),
            // What MetalFX is told the color is pre-exposed by.
            "mfx" => pre_exposure = int(),
            // 2 for a pass of each launch of the view's paths too.
            "stages" => {
                l.stage_passes = int() != 0;
                launches = int() == 2;
            }
            // Bounces whose cone spreads `cone` hundredths of a radian or more: textures at the
            // cone's own mips, no normal maps, a surface kept for each cluster, or a gray one.
            "cone" => trial |= int() << TRIAL_CONE_SHIFT,
            "ownmips" => trial |= int() * TRIAL_OWN_MIPS,
            "flat" => trial |= int() * TRIAL_FLAT_NORMALS,
            "lite" => trial |= int() * TRIAL_LITE,
            "gray" => trial |= int() * TRIAL_GRAY,
            // One more ray beside each bounce ray, and no shadow rays: what the two cost.
            "twice" => trial |= int() * TRIAL_BOUNCE_TWICE,
            "noshadow" => trial |= int() * TRIAL_NO_SHADOWS,
            // How far bounce and shadow rays reach, in meters.
            "reach" => trial |= int().min(255) << TRIAL_REACH_SHIFT,
            "shadow_reach" => trial |= int().min(255) << TRIAL_SHADOW_SHIFT,
            // Percent of the error, in pixels, of the geometry that rays trace.
            "rt" => rt_error = int(),
            // Whether the camera's own view is rasterized, not traced.
            "raster" => l.traced_primary = int() == 0,
            "nrc" => drop(neural.insert("mode".into(), value.clone())),
            k if k.starts_with("nrc_") => drop(neural.insert(k[4..].into(), value.clone())),
            // `step`: percent of today's light that the caches hold once the variant is warm.
            "frames" | "warm" | "rr" | "yaw" | "slide" | "step" | "cut" | "away" => {}
            _ => panic!("unknown key {key}"),
        }
    }
    for (trial, percent) in CAUSTIC_TRIAL.iter().zip(caustics) {
        trial.store(percent, Ordering::Relaxed);
    }
    UPDATE_BLOCK_TRIAL.store(update_block, Ordering::Relaxed);
    REPEAT_TRIAL.store(repeat, Ordering::Relaxed);
    BOUNCE_TRIAL.store(trial, Ordering::Relaxed);
    RT_ERROR_TRIAL.store(rt_error, Ordering::Relaxed);
    LAUNCH_PASSES.store(launches, Ordering::Relaxed);
    orr_output::REGAIN_TRIAL.store(regain, Ordering::Relaxed);
    #[cfg(all(target_vendor = "apple", feature = "metalfx"))]
    orr_output::metalfx::PRE_EXPOSURE_TRIAL.store(pre_exposure, Ordering::Relaxed);
    #[cfg(not(all(target_vendor = "apple", feature = "metalfx")))]
    let _ = pre_exposure;
    // Each setting starts with an empty table and a new network.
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
            if self.variant().reference() {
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
        self.number("yaw", 0) > 0 || self.number("slide", 0) > 0
    }

    /// Frames from the first whose image counts to past the last.
    fn span(&self) -> u32 {
        if self.cut() > 0 {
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
        (self.warm()..self.warm() + self.timed()).contains(&self.lit)
    }

    fn image(&mut self, shot: &Screenshot) {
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
        let mut pixels = vec![[0.0_f32; 3]; size[0] * size[1]];
        let mut tiles = vec![[0.0; 3]; now.tiles.len()];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(16));
        // Whole rows of tiles each.
        let rows = size[1].div_ceil(TILE).div_ceil(threads);
        let part = rows * TILE * size[0];
        std::thread::scope(|scope| {
            let parts = pixels
                .chunks_mut(part)
                .zip(shot.rgba.as_chunks::<4>().0.chunks(part))
                .zip(now.sum.chunks_mut(part))
                .zip(now.squares.chunks_mut(part))
                .zip(tiles.chunks_mut(rows * columns));
            for ((((pixels, rgba), sum), squares), tiles) in parts {
                scope.spawn(move || {
                    for (i, p) in rgba.iter().enumerate() {
                        let p = [p[0], p[1], p[2]];
                        pixels[i] = p;
                        let y = luminance(p);
                        squares[i] += y * y;
                        let tile = &mut tiles[i / size[0] / TILE * columns + i % size[0] / TILE];
                        for c in 0..3 {
                            sum[i][c] += f64::from(p[c]);
                            tile[c] += f64::from(p[c]);
                        }
                    }
                });
            }
        });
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

    /// Writes the line of the first setting whose score is to come.
    fn file_score(&mut self) {
        let line = self.scores.remove(0).join().expect("a score");
        log::info!("{line}");
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("results.jsonl"))
            .expect("results");
        writeln!(file, "{line}").expect("results");
    }

    /// Closes the variant once its images and times are in.
    fn close(&mut self, device: &Device) {
        let done = self.warm() + self.timed() + self.span();
        if self.lit < done || !self.images.is_empty() || !self.timed.is_empty() {
            return;
        }
        let images = std::mem::take(&mut self.now);
        let n = f64::from(images.count);
        let mean: Vec<[f64; 3]> = images.sum.iter().map(|s| s.map(|v| v / n)).collect();
        let name = self.variant().name.clone();
        // A setting of no frames is only timed.
        if let Some(last) = images.kept.last() {
            save(
                &self.dir.join(format!("{}-{name}-mean.png", self.at)),
                images.size,
                &mean,
                &mean,
            );
            let last: Vec<[f64; 3]> = last.iter().map(|p| p.map(f64::from)).collect();
            save(
                &self.dir.join(format!("{}-{name}-frame.png", self.at)),
                images.size,
                &last,
                &mean,
            );
        }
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
        let tail = format!(
            ",\"photons\":[{},{},{}],{},\"detail\":{:.2?},\"frame_ms\":{:.3},\"busy_ms\":{:.3},\"cpu_ms\":{:.3},\"gpu_ms\":{:.3},\"passes\":{{{}}}}}",
            median(&self.photons[0]),
            median(&self.photons[1]),
            median(&self.photons[2]),
            memory(device),
            self.detail,
            self.pace,
            median(&self.busy),
            median(&self.cpu),
            median(&self.totals),
            passes.join(",")
        );
        // Scored aside, so that the GPU goes on with the next setting.
        let reference = self.reference.clone().filter(|_| images.count > 0);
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
        while self.scores.len() >= self.scored as usize {
            self.file_score();
        }
        self.scores.push(std::thread::spawn(move || {
            let figures = reference.map_or_else(String::new, |r| score(&images, &mean, &r, &bias));
            format!("{head}{figures}{tail}")
        }));
        let each = std::mem::take(&mut self.each);
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("frames.csv"))
            .and_then(|mut file| file.write_all(each.as_bytes()))
            .expect("frames.csv");
        self.passes.clear();
        self.totals.clear();
        self.busy.clear();
        self.cpu.clear();
        self.photons = Default::default();
        self.lit = 0;
        self.at += 1;
        if self.at == self.variants.len() {
            while !self.scores.is_empty() {
                self.file_score();
            }
            log::info!("recorded every setting");
            // What still runs may use what the exit frees.
            device
                .wait_submitted(std::time::Duration::from_secs(10))
                .expect("the last frames");
            std::process::exit(0);
        }
    }
}

/// JSON fields of the device memory that lives: all of it, what the driver says the process holds, and
/// by label.
fn memory(device: &Device) -> String {
    let all = device.memory_breakdown();
    let local: Vec<_> = all
        .labels
        .iter()
        .filter(|l| l.kind == orr_gpu::MemoryKind::DeviceLocal)
        .collect();
    let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
    let labels: Vec<String> = local
        .iter()
        .filter(|l| l.bytes >= LISTED)
        .map(|l| format!("\"{}\":{:.0}", l.label.escape_default(), mib(l.bytes)))
        .collect();
    let used = all.heaps.iter().filter(|h| h.device_local);
    format!(
        "\"live_mib\":{:.0},\"used_mib\":{:.0},\"memory\":{{{}}}",
        mib(local.iter().map(|l| l.bytes).sum()),
        mib(used.map(|h| h.usage).sum()),
        labels.join(",")
    )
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
        ",\"bias\":{bias:.5},\"tile_bias_rms\":{:.5},\"tile_bias_mean\":{:.5},\"tiles_over_5pct\":{:.4},\"noise\":{noise:.4},\"error_frame\":{single:.4},\"error_mean\":{:.4},\"flip_frame\":{:.4},\"flip_mean\":{:.4},\"blocks\":{blocks:.4?}",
        (tile_bias / tiles).sqrt(),
        tile_abs / tiles,
        f64::from(heavy) / tiles,
        error(&mut mean.iter().map(|p| luminance(*p))),
        f64::from(flips) / kept,
        flip_mean,
    )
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
    // The denoiser runs beside the next frame's passes, whose figures come a frame later.
    let before = r.before.take().filter(|b| b.frame != stats.frame);
    let line = before
        .as_ref()
        .map_or_else(String::new, |b| denoiser(b, stats));
    r.before = Some(stats.clone());
    if !line.is_empty() {
        let (name, lit) = (r.variant().name.clone(), r.lit);
        let _ = writeln!(r.each, "{name},{lit},{line}");
    }
    if r.overlapping.remove(&stats.frame) {
        r.busy.push(busy(stats));
        let cpu: std::time::Duration = stats.cpu.iter().map(|(_, took)| *took).sum();
        r.cpu.push(1e3 * cpu.as_secs_f64());
    }
    r.overlapping.retain(|&f| f > stats.frame);
    r.detail = [stats.detail.memory_scale, stats.detail.rt_scale];
    r.timed.retain(|&f| f > stats.frame);
    r.close(device);
    r.times()
}

/// Of the denoiser's pass: its frame, when it began (seconds of the Unix clock), whether it was timed
/// on its own, its milliseconds, those of all passes together, and the milliseconds that others of its
/// frame and of `next` ran beside it, by name. Empty for a frame without one, or whose next one's
/// figures were never read.
fn denoiser(stats: &FrameStats, next: &FrameStats) -> String {
    if next.frame != stats.frame + 1 {
        return String::new();
    }
    let named = |p: &&orr_gpu::PassResult| matches!(p.name, "ray_reconstruction" | "metalfx");
    let Some(p) = stats.gpu.iter().find(named) else {
        return String::new();
    };
    let clock = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let mut began = clock;
    let mut beside = String::new();
    if let Some((from, to)) = p.cpu {
        began = clock.saturating_sub(from.elapsed());
        let passes = stats.gpu.iter().chain(&next.gpu);
        for (other, (a, b)) in passes.filter_map(|o| Some((o.name, o.cpu?))) {
            let shared = b.min(to).saturating_duration_since(a.max(from));
            if other != p.name && shared.as_micros() >= 20 {
                let _ = write!(beside, "{other}:{:.2};", 1e3 * shared.as_secs_f64());
            }
        }
    }
    let all: f64 = stats.gpu.iter().map(|p| p.gpu_ms).sum();
    format!(
        "{},{:.4},{},{:.3},{all:.3},{}",
        stats.frame,
        began.as_secs_f64(),
        u8::from(p.exact),
        p.gpu_ms,
        beside
    )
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
            Some("quality") => output.reconstruction = upscale(UpscaleMode::Quality),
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
    let timed = r.warm();
    if (timed.saturating_sub(PACED)..timed).contains(&r.lit) {
        r.overlapping.insert(id);
    }
    r.lit += 1;
    if r.lit + PACED == timed {
        r.paced = Some(std::time::Instant::now());
    } else if r.lit == timed {
        let took = r.paced.take().map_or(0.0, |t| t.elapsed().as_secs_f64());
        r.pace = 1e3 * took / f64::from(PACED);
    }
}
