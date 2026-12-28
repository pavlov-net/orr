//! What changes while a recorded setting runs. `ORR_REC_SCRIPT` is a kind and, after a colon, what
//! the program is to change ([`Moment::what`]), such as `step:sun`:
//!
//! - `step`: the lights fall to `ORR_REC_LOW` percent (25) at once at frame 20, and return at 140.
//! - `switch`: the same with the lights off.
//! - `fade`: they fall over 60 frames from frame 20 on, and return over 60 from 140 on.
//! - `blink`: from frame 20 on they are at `ORR_REC_LOW` percent for every other 15 frames.
//! - `flame`: from frame 20 on they flicker as a flame does, down to `ORR_REC_LOW` percent (50).
//! - `gutter`: from frame 20 on they flicker down to three tenths, and at 140 they go out.
//! - `city`: from frame 20 on each is on or off, for some seconds at a time that the program draws
//!   by [`Moment::seconds`]. Their truth is half their light, so they had better be far away.
//! - `move`: things move, and the lights stay.
//!
//! A second script of lights after a plus, such as `flame:torch+step:lamps`, changes others beside
//! them ([`Moment::beside`]).
//!
//! Light adds up, so two references, of the lights as they are and at their least, give the truth
//! of every frame of the first four. `move` has references at the frames of `ORR_REC_KEYS`, a list
//! with commas, and only those are judged. References are kept as `ORR_REC_REF` with their number
//! appended. With `ORR_REC_VIDEO`, the path of an ffmpeg, every setting's frames become a video,
//! encoded as `ORR_REC_CODEC` says.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use orr_output::Screenshot;

use super::{FLOOR, Reference, hdr_flip, luminance};

/// Frames before a reference's first counts: skies and photons follow what changed.
pub(super) const REFERENCE_WARM: u32 = 64;
/// The frames of the first change and the way back.
const DOWN: u32 = 20;
const UP: u32 = 140;
const FRAMES: u32 = 260;
/// Frames a fade takes, and a blink stays.
const FADE: u32 = 60;
const BLINK: u32 = 15;
/// Pixels on a side of the blocks that errors are measured over: about what the eye takes for a
/// patch of light rather than for grain.
const BLOCK: usize = 24;
/// Frames after a change whose FLIP is measured.
const AFTER: [u32; 9] = [0, 1, 2, 4, 8, 16, 32, 64, 110];

/// What a frame of a recorded run shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    /// What the lights that change are multiplied by.
    pub light: f32,
    /// How long things have moved.
    pub seconds: f64,
    /// Which of its changes the program makes.
    pub what: &'static str,
    /// Other lights that change, and what they are multiplied by.
    pub beside: Option<(&'static str, f32)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Step,
    Fade,
    Blink,
    Flame,
    City,
    Gutter,
    Move,
}

struct Truth {
    image: Reference,
    /// Luminance over blocks.
    blocks: Vec<f64>,
}

pub(super) struct Script {
    dir: PathBuf,
    kind: Kind,
    what: &'static str,
    low: f32,
    beside: Option<(Kind, &'static str, f32)>,
    keys: Vec<u32>,
    truths: BTreeMap<u32, Arc<Truth>>,
    ffmpeg: Option<PathBuf>,
    /// Where the frames of the running setting go, how many have, and what comes of them.
    playing: Option<(SyncSender<(u32, Vec<f32>)>, u32, JoinHandle<String>)>,
    /// Writes the video of the true frames.
    truth: Option<JoinHandle<()>>,
    shown_truth: bool,
}

/// What judges one setting's frames.
struct Judge {
    size: [usize; 2],
    truths: BTreeMap<u32, Arc<Truth>>,
    /// Per frame of the script, the references whose sum by weight is its truth.
    mixes: Vec<Vec<(u32, f64)>>,
    flips: Vec<u32>,
    exposure: f64,
    ffmpeg: Option<PathBuf>,
    file: PathBuf,
}

fn blocks(size: [usize; 2], luminance: impl Fn(usize) -> f64) -> Vec<f64> {
    let across = size[0].div_ceil(BLOCK);
    let mut sums = vec![[0.0, 0.0]; across * size[1].div_ceil(BLOCK)];
    for y in 0..size[1] {
        for x in 0..size[0] {
            let b = &mut sums[y / BLOCK * across + x / BLOCK];
            b[0] += luminance(y * size[0] + x);
            b[1] += 1.0;
        }
    }
    sums.iter().map(|[s, n]| s / n).collect()
}

/// How bright a flame is after `seconds`, from 0 to 1: smooth noise at three and nine changes a
/// second.
fn flame(seconds: f32) -> f32 {
    let noise = |x: f32, seed: u32| {
        let at = |i: u32| {
            let h = (i ^ seed).wrapping_mul(0x9E37_79B1);
            let h = (h ^ (h >> 15)).wrapping_mul(0x85EB_CA77);
            (h ^ (h >> 13)) as f32 / u32::MAX as f32
        };
        let u = x.fract();
        let u = u * u * (3.0 - 2.0 * u);
        at(x as u32) * (1.0 - u) + at(x as u32 + 1) * u
    };
    let sum = 0.5 * noise(3.0 * seconds, 0x1234) + 0.5 * noise(9.0 * seconds, 0xABCD_0000);
    ((sum - 0.5) * 1.6 + 0.5).clamp(0.0, 1.0)
}

impl Script {
    pub(super) fn from_env(dir: &Path) -> Option<Self> {
        let asked = std::env::var("ORR_REC_SCRIPT").ok()?;
        let percent = |v: String| v.parse::<f32>().expect("percent") / 100.0;
        let low = std::env::var("ORR_REC_LOW").ok().map(percent);
        let one = |asked: &str| {
            let (kind, what) = asked.split_once(':').unwrap_or((asked, ""));
            let what: &'static str = String::leak(what.to_owned());
            let dim = low.unwrap_or(0.25);
            match kind {
                "step" => (Kind::Step, what, dim),
                "switch" => (Kind::Step, what, 0.0),
                "fade" => (Kind::Fade, what, dim),
                "blink" => (Kind::Blink, what, dim),
                "flame" => (Kind::Flame, what, low.unwrap_or(0.5)),
                "gutter" => (Kind::Gutter, what, 0.0),
                "city" => (Kind::City, what, 0.0),
                "move" => (Kind::Move, what, 1.0),
                _ => panic!("ORR_REC_SCRIPT={asked}"),
            }
        };
        let (first, beside) = match asked.split_once('+') {
            Some((a, b)) => (one(a), Some(one(b))),
            None => (one(&asked), None),
        };
        let (kind, what, low) = first;
        let keys = std::env::var("ORR_REC_KEYS");
        let keys = keys.as_deref().unwrap_or("60,61,120,121,180,181");
        let keys = match kind {
            Kind::Move => keys
                .split(',')
                .map(|k| k.parse().expect("frames"))
                .collect(),
            _ if beside.is_some() => vec![0, 1, 2],
            _ => vec![0, 1],
        };
        Some(Self {
            dir: dir.to_owned(),
            kind,
            what,
            low,
            beside,
            keys,
            truths: BTreeMap::new(),
            ffmpeg: std::env::var_os("ORR_REC_VIDEO").map(PathBuf::from),
            playing: None,
            truth: None,
            shown_truth: false,
        })
    }

    /// Takes the references kept earlier, and returns the numbers of those still to render.
    pub(super) fn load(&mut self, kept: Option<&Path>) -> Vec<u32> {
        let mut missing = Vec::new();
        for &key in &self.keys.clone() {
            match kept.and_then(|k| Reference::load(&numbered(k, key))) {
                Some(r) => self.take(key, r),
                None => missing.push(key),
            }
        }
        missing
    }

    pub(super) fn keep(&mut self, key: u32, reference: Reference, kept: Option<&Path>) {
        if let Some(kept) = kept {
            reference.save(&numbered(kept, key));
        }
        self.take(key, reference);
    }

    fn take(&mut self, key: u32, image: Reference) {
        let blocks = blocks(image.size, |i| luminance(image.mean[i]));
        self.truths.insert(key, Arc::new(Truth { image, blocks }));
    }

    pub(super) fn frames(&self) -> u32 {
        match self.kind {
            Kind::Move => self.keys.iter().max().expect("a key") + 1,
            _ => FRAMES,
        }
    }

    /// How far the lights are from their least at `frame`, 1 as they were.
    fn level(kind: Kind, frame: u32) -> f32 {
        let past = |from: u32| (frame.saturating_sub(from) as f32 / FADE as f32).min(1.0);
        match kind {
            Kind::Step => f32::from(u8::from(!(DOWN..UP).contains(&frame))),
            Kind::Fade => 1.0 - past(DOWN) + past(UP),
            Kind::Blink if frame < DOWN => 1.0,
            Kind::Blink => ((frame - DOWN) / BLINK % 2) as f32,
            Kind::Flame if frame < DOWN => 1.0,
            Kind::Flame => flame((frame - DOWN) as f32 / 60.0),
            Kind::Gutter if frame < DOWN => 1.0,
            Kind::Gutter if frame >= UP => 0.0,
            Kind::Gutter => 0.3 + 0.7 * flame((frame - DOWN) as f32 / 60.0),
            Kind::City if frame < DOWN => 1.0,
            Kind::City => 0.5,
            Kind::Move => 1.0,
        }
    }

    pub(super) fn moment(&self, frame: u32) -> Moment {
        Moment {
            light: self.low + (1.0 - self.low) * Self::level(self.kind, frame),
            seconds: match self.kind {
                Kind::Move => f64::from(frame) / 60.0,
                Kind::City => f64::from(frame.saturating_sub(DOWN)) / 60.0,
                _ => 0.0,
            },
            what: self.what,
            beside: self
                .beside
                .map(|(kind, what, low)| (what, low + (1.0 - low) * Self::level(kind, frame))),
        }
    }

    /// What the reference numbered `key` shows.
    pub(super) fn still(&self, key: u32) -> Moment {
        match self.kind {
            Kind::Move => self.moment(key),
            _ => Moment {
                light: if key == 1 { self.low } else { 1.0 },
                seconds: 0.0,
                what: self.what,
                beside: self
                    .beside
                    .map(|(_, what, low)| (what, if key == 2 { low } else { 1.0 })),
            },
        }
    }

    fn mix(&self, frame: u32) -> Vec<(u32, f64)> {
        match self.kind {
            Kind::Move if self.keys.contains(&frame) => vec![(frame, 1.0)],
            Kind::Move => Vec::new(),
            _ => {
                let mut out = vec![(0, 1.0)];
                let kinds = [Some(self.kind), self.beside.map(|b| b.0)];
                for (key, kind) in [1, 2].into_iter().zip(kinds.into_iter().flatten()) {
                    let fallen = 1.0 - f64::from(Self::level(kind, frame));
                    out[0].1 -= fallen;
                    out.push((key, fallen));
                }
                out
            }
        }
    }

    fn judge(&self, size: [usize; 2], name: &str) -> Judge {
        let frames = self.frames();
        let bright = &self.truths[self.keys.first().expect("a key")].blocks;
        let mean = bright.iter().sum::<f64>() / bright.len() as f64;
        let flips = match self.kind {
            Kind::Move => self.keys.clone(),
            _ => [DOWN, UP]
                .iter()
                .flat_map(|at| AFTER.map(|a| at + a))
                .chain([DOWN - 1])
                .collect(),
        };
        Judge {
            size,
            truths: self.truths.clone(),
            mixes: (0..frames).map(|f| self.mix(f)).collect(),
            flips,
            exposure: 0.5 / mean,
            ffmpeg: self.ffmpeg.clone(),
            file: self.dir.join(format!("{name}.mp4")),
        }
    }

    pub(super) fn image(&mut self, name: &str, shot: &Screenshot) {
        if self.playing.is_none() {
            let size = shot.size.map(|s| s as usize);
            let judge = self.judge(size, name);
            // A few frames wait, so that reading back holds the renderer up less.
            let (send, receive) = sync_channel(8);
            let thread = std::thread::spawn(move || judge.run(&receive));
            self.playing = Some((send, 0, thread));
            if !std::mem::replace(&mut self.shown_truth, true)
                && self.kind != Kind::Move
                && self.ffmpeg.is_some()
            {
                let judge = self.judge(size, "truth");
                self.truth = Some(std::thread::spawn(move || judge.show_truth()));
            }
        }
        let (send, at, _) = self.playing.as_mut().expect("made above");
        send.send((*at, shot.rgba.clone())).expect("the judge");
        *at += 1;
    }

    /// The scores of the setting whose last frame has come, once they are done.
    pub(super) fn score(&mut self) -> JoinHandle<String> {
        if let Some(truth) = self.truth.take() {
            truth.join().expect("the video");
        }
        self.playing.take().expect("frames").2
    }
}

fn numbered(path: &Path, key: u32) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{key}"));
    name.into()
}

/// An ffmpeg that takes 8-bit frames of `size`.
fn encoder(ffmpeg: &Path, size: [usize; 2], file: &Path) -> Child {
    let codec = std::env::var("ORR_REC_CODEC");
    let codec = codec
        .as_deref()
        .unwrap_or("-c:v libx264 -preset veryfast -crf 12");
    Command::new(ffmpeg)
        .args(["-y", "-loglevel", "error", "-f", "rawvideo"])
        .args(["-pix_fmt", "rgb24", "-r", "60"])
        .args(["-s", &format!("{}x{}", size[0], size[1]), "-i", "-"])
        .args(codec.split_whitespace())
        .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv"])
        .args(["-colorspace", "bt709", "-color_primaries", "bt709"])
        .args(["-color_trc", "iec61966-2-1", "-pix_fmt", "yuv420p"])
        .arg(file)
        .stdin(Stdio::piped())
        .spawn()
        .expect("ORR_REC_VIDEO")
}

impl Judge {
    /// `rgba` tone mapped as the recorder's images are.
    fn shown(&self, rgba: &[f32]) -> Vec<u8> {
        const STEPS: usize = 1 << 14;
        let table: Vec<u8> = (0..=STEPS)
            .map(|i| ((i as f64 / STEPS as f64).powf(1.0 / 2.2) * 255.0).round() as u8)
            .collect();
        let exposure = self.exposure as f32;
        rgba.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| {
                [p[0], p[1], p[2]].map(|v| {
                    let v = v.max(0.0) * exposure;
                    table[(v / (1.0 + v) * STEPS as f32) as usize]
                })
            })
            .collect()
    }

    /// The true image of `frame` as RGB, if it has one.
    fn truth(&self, frame: u32) -> Option<Vec<f32>> {
        let mix = &self.mixes[frame as usize];
        let first = &self.truths[&mix.first()?.0].image.mean;
        let pixel = |i: usize| {
            let mut sum = [0.0; 3];
            for (key, weight) in mix {
                let p = self.truths[key].image.mean[i];
                for c in 0..3 {
                    sum[c] += weight * p[c];
                }
            }
            sum.map(|v| v.max(0.0) as f32)
        };
        Some((0..first.len()).flat_map(pixel).collect())
    }

    fn show_truth(&self) {
        let ffmpeg = self.ffmpeg.as_ref().expect("asked for");
        let mut child = encoder(ffmpeg, self.size, &self.file);
        let mut pipe = child.stdin.take().expect("piped");
        let mut last: Option<(&Vec<(u32, f64)>, Vec<u8>)> = None;
        for (frame, mix) in self.mixes.iter().enumerate() {
            if last.as_ref().is_none_or(|(of, _)| *of != mix) {
                let rgb = self.truth(frame as u32).expect("a truth");
                let rgba: Vec<f32> = rgb
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[1], p[2], 1.0])
                    .collect();
                last = Some((mix, self.shown(&rgba)));
            }
            pipe.write_all(&last.as_ref().expect("made above").1)
                .expect("the video");
        }
        drop(pipe);
        child.wait().expect("the video");
    }

    fn run(&self, frames: &Receiver<(u32, Vec<f32>)>) -> String {
        let mut video = self
            .ffmpeg
            .as_ref()
            .map(|f| encoder(f, self.size, &self.file));
        let mut rows: [Vec<Option<f64>>; 6] = Default::default();
        let mut before: Option<Vec<f64>> = None;
        let mut flips = Vec::new();
        while let Ok((frame, rgba)) = frames.recv() {
            if let Some(v) = &mut video {
                let pipe = v.stdin.as_mut().expect("piped");
                pipe.write_all(&self.shown(&rgba)).expect("the video");
            }
            let pixels = rgba.as_chunks::<4>().0;
            if frame % 20 == 19 && std::env::var_os("ORR_REC_DARK").is_some() {
                // Pixels by the power of two of their luminance, from 2^-40 on.
                let mut counts = BTreeMap::<i32, u32>::new();
                for p in pixels {
                    let y = luminance([p[0], p[1], p[2]]);
                    let bin = if y > 0.0 {
                        y.log2().floor().max(-40.0) as i32
                    } else {
                        -99
                    };
                    *counts.entry(bin + i32::from(y < 0.0) * -100).or_default() += 1;
                }
                println!("DARK {} frame {frame} {counts:?}", self.file.display());
            }
            let mix = &self.mixes[frame as usize];
            let mut row = [None; 6];
            let mut now = None;
            if !mix.is_empty() {
                let seen = blocks(self.size, |i| {
                    luminance([pixels[i][0], pixels[i][1], pixels[i][2]])
                });
                let n = seen.len() as f64;
                let truth: Vec<f64> = (0..seen.len())
                    .map(|i| mix.iter().map(|(k, w)| w * self.truths[k].blocks[i]).sum())
                    .collect();
                let light = truth.iter().sum::<f64>() / n;
                let errors: Vec<f64> = seen
                    .iter()
                    .zip(&truth)
                    .map(|(a, b)| (a - b) / (b + FLOOR * light))
                    .collect();
                let mut sizes: Vec<f64> = errors.iter().map(|e| e.abs()).collect();
                sizes.sort_by(f64::total_cmp);
                let jumps: Option<Vec<f64>> = before.as_ref().map(|b: &Vec<f64>| {
                    b.iter().zip(&errors).map(|(a, b)| (a - b).abs()).collect()
                });
                row = [
                    Some(seen.iter().sum::<f64>() / n / light - 1.0),
                    Some(sizes.iter().sum::<f64>() / n),
                    Some(sizes[sizes.len() / 2]),
                    Some(sizes[sizes.len() * 95 / 100]),
                    jumps.as_ref().map(|j| j.iter().sum::<f64>() / n),
                    jumps.map(|j| j.into_iter().fold(0.0, f64::max)),
                ];
                now = Some(errors);
            }
            before = now;
            for (all, one) in rows.iter_mut().zip(row) {
                all.push(one);
            }
            if self.flips.contains(&frame)
                && let Some(truth) = self.truth(frame)
            {
                let size = self.size;
                let image: Vec<f32> = pixels
                    .iter()
                    .flat_map(|p| [p[0], p[1], p[2]].map(|v| v.max(0.0)))
                    .collect();
                let flip = std::thread::spawn(move || hdr_flip(&truth, &image, size));
                flips.push((frame, flip));
            }
        }
        if let Some(mut v) = video {
            drop(v.stdin.take());
            v.wait().expect("the video");
        }
        let flips: Vec<String> = flips
            .into_iter()
            .map(|(f, v)| format!("\"{f}\":{:.4}", v.join().expect("FLIP")))
            .collect();
        let names = [
            "bias",
            "error",
            "error_median",
            "error_p95",
            "flicker",
            "jump",
        ];
        let mut out = format!(",\"extent\":{:?}", self.size);
        for (name, row) in names.iter().zip(&rows) {
            let row: Vec<String> = row
                .iter()
                .map(|v| v.map_or("null".into(), |v| format!("{v:.4}")))
                .collect();
            out += &format!(",\"{name}\":[{}]", row.join(","));
        }
        out + &format!(",\"flip\":{{{}}}", flips.join(","))
    }
}
