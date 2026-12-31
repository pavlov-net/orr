//! Temporal shots: scenes that change while they render, judged frame by frame. A shot's header
//! has a `shot` dictionary in place of an oracle:
//!
//! ```usda
//! dictionary shot = {
//!     int frames = 232
//!     string camera = "/World/CamA"
//!     int[] references = [0, 32, 73, 74, 75, 76, 112, 153, 154, 155, 156, 192]
//!     dictionary events = {
//!         dictionary up = { int frame = 32  string light = "/World/Panel"  double scale = 10 }
//!         dictionary slide = { int frame = 72  int until = 76 }
//!         dictionary cut = { int frame = 112  string camera = "/World/CamB" }
//!         dictionary dolly = { int frame = 152  int until = 156  string camera = "/World/CamC" }
//!         dictionary swap = { int frame = 192  bool reset = 1  string light = "/World/Key"  double scale = 4 }
//!     }
//!     dictionary gates = { double error_recovery = 2  string reason = "..." }
//! }
//! ```
//!
//! Frame `f` of a shot is the stage at time code `f`, at [`RATE`] time codes a second. An event happens
//! before its `frame` renders: `light` and `scale` set that light to `scale` times its authored
//! emission, `camera` cuts to that camera, `reset` resets the scene's lighting history, as an
//! application does when its world changes at once, and `until` says the stage's motion runs from
//! `frame` to `until`, still at both. A `camera` with an `until` isn't cut to: the view travels
//! from where it is at `frame` to that camera's pose at `until`, its position along a line and its
//! rotation along the shorter arc, each at a constant speed. `camera` at the top names the camera
//! the shot starts on, where the stage has several.
//!
//! The oracle is a render of the stage frozen at each frame `references` lists, with that frame's
//! lights and camera: one frame of each still state the shot passes through, and every
//! frame within a motion. A still frame is judged against the listed frame of its state, which
//! renders the same scene, and a frame within a motion against itself. Each frame's
//! error is its relMSE in luminance against its reference, debiased by the reference's noise:
//! the mean over pixels of `(x - a)(x - b) / (r + 0.01 r̄)²`, with `a` and `b` the means of the
//! reference's even and odd replicas, `r` their mean and `r̄` the image mean of `r`, as
//! `examples/src/quality.rs` floors its ratios. Taking out the reference's noise lets a moving
//! frame's reference render fewer samples than a still state's: it costs the error precision,
//! not accuracy.
//! Flicker is each frame's mean change from the frame before, over its luminance with the same
//! floor, as there too.
//!
//! The shipping stack, ray reconstruction with its history, is judged against the control arm:
//! ray reconstruction that drops its history every frame, which shows what it makes of each
//! frame alone. Around each event, over [`WINDOW`] frames: the error while it recovers and once
//! it has settled, and the flicker before and once settled, each as a ratio of sums over the
//! window, the shipping stack's over the control's. An event that cuts or resets also gates the
//! recovery's error against a cold start: a fresh view at the state after the event. Within a
//! motion, [`Trace::ghosting`] says how far the picture trails behind it, which isn't gated. Each
//! arm runs twice on independent seeds, and a cold start's ratio [`COLD_RUNS`] times, each side; a
//! ratio's noise is its standard error over the runs.

use std::collections::BTreeMap;

use orr_color::luminance;
use serde::Deserialize;

use super::gates::{Gate, GateState};
use super::image::Image;

/// The frames a second the harness renders at, and so the time codes a second of a shot's stage.
pub const RATE: f64 = 60.0;
/// Frames of each window an event is judged over.
pub const WINDOW: u32 = 16;
/// Frames a shot may run.
const MAX_FRAMES: u32 = 4096;
/// Runs of each side of a cold start's ratio, the shipping stack's and the cold start's. One
/// pair's ratio swings by about a sixth from seed to seed, so two pairs neither measure a ratio
/// near 1 nor estimate their own noise; this many put its standard error near 0.03.
pub const COLD_RUNS: usize = 32;
const _: () = assert!(COLD_RUNS >= 2, "a ratio's noise takes two runs or more");
/// Share of the mean luminance added to each pixel's denominator.
const FLOOR: f64 = 0.01;
/// Pixels on a side of the tiles the step lag is measured over.
const TILE: u32 = 16;
/// Frames whose mean decides when a tile has settled, so noise does not.
pub const LAG_SPAN: u32 = 8;

/// A shot's `shot` dictionary.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "RawShot")]
pub struct Shot {
    pub frames: u32,
    /// The camera prim the shot starts on; the stage's only camera where `None`.
    pub camera: Option<String>,
    /// The frames the oracle renders, ascending.
    pub references: Vec<u32>,
    /// In frame order.
    pub events: Vec<Event>,
    pub gates: ShotGates,
}

/// A change before frame `frame` renders.
#[derive(Clone, Debug)]
pub struct Event {
    /// Its key in the header.
    pub name: String,
    pub frame: u32,
    /// A light's prim path and its emission's scale from what the stage authors.
    pub light: Option<(String, f32)>,
    /// The camera prim it cuts to, or with an `until`, travels to.
    pub camera: Option<String>,
    /// Whether it resets the scene's lighting history.
    pub reset: bool,
    /// The frame the stage's motion that starts at `frame` comes to rest at.
    pub until: Option<u32>,
}

impl Event {
    /// The last frame the event changes the scene in.
    pub fn end(&self) -> u32 {
        self.until.unwrap_or(self.frame)
    }

    /// Whether the event cuts to another camera.
    pub fn cut(&self) -> bool {
        self.camera.is_some() && self.until.is_none()
    }

    /// Whether the event drops history at once, which a cold start then bounds.
    pub fn cold(&self) -> bool {
        self.cut() || self.reset
    }

    /// What it does, for the report.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if let Some((light, scale)) = &self.light {
            parts.push(format!("{light} ×{scale}"));
        }
        if let Some(camera) = &self.camera {
            let how = if self.cut() { "cut" } else { "travel" };
            parts.push(format!("{how} to {camera}"));
        }
        if self.reset {
            parts.push("lighting reset".into());
        }
        if let Some(until) = self.until {
            parts.push(format!("motion to {until}"));
        }
        format!("{} @{}: {}", self.name, self.frame, parts.join(", "))
    }
}

/// A shot's thresholds: ratios of the shipping stack's sums to the control arm's, and for an
/// event that cuts or resets, its recovery's error to a cold start's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    pub error_recovery: f64,
    pub error_settled: f64,
    pub flicker: f64,
    pub cold: f64,
}

/// Every shot's thresholds unless its header overrides them.
pub const THRESHOLDS: Thresholds = Thresholds {
    error_recovery: 1.0,
    error_settled: 0.5,
    flicker: 0.5,
    cold: 1.2,
};

/// Overrides of a shot's thresholds, with the reason.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct ShotGates {
    pub error_recovery: Option<f64>,
    pub error_settled: Option<f64>,
    pub flicker: Option<f64>,
    pub cold: Option<f64>,
    pub reason: Option<String>,
}

impl ShotGates {
    pub fn thresholds(&self) -> Thresholds {
        let t = THRESHOLDS;
        Thresholds {
            error_recovery: self.error_recovery.unwrap_or(t.error_recovery),
            error_settled: self.error_settled.unwrap_or(t.error_settled),
            flicker: self.flicker.unwrap_or(t.flicker),
            cold: self.cold.unwrap_or(t.cold),
        }
    }
}

#[derive(Deserialize)]
struct RawShot {
    frames: u32,
    camera: Option<String>,
    references: Vec<u32>,
    events: BTreeMap<String, RawEvent>,
    #[serde(default)]
    gates: ShotGates,
}

#[derive(Deserialize)]
struct RawEvent {
    frame: u32,
    light: Option<String>,
    scale: Option<f64>,
    camera: Option<String>,
    #[serde(default)]
    reset: bool,
    until: Option<u32>,
}

impl TryFrom<RawShot> for Shot {
    type Error = String;

    fn try_from(raw: RawShot) -> Result<Self, String> {
        if raw.frames > MAX_FRAMES {
            return Err(format!("{} frames is over {MAX_FRAMES}", raw.frames));
        }
        let mut events = Vec::new();
        for (name, e) in raw.events {
            let light = match (e.light, e.scale) {
                (Some(l), Some(s)) if s.is_finite() && s >= 0.0 && s <= f64::from(f32::MAX) => {
                    Some((l, s as f32))
                }
                (Some(_), Some(s)) => {
                    return Err(format!(
                        "event {name}'s scale {s} isn't a finite f32 of 0 or more"
                    ));
                }
                (None, None) => None,
                _ => return Err(format!("event {name} needs a light and a scale together")),
            };
            if let Some(until) = e.until
                && until <= e.frame
            {
                return Err(format!(
                    "event {name} ends its motion at {until}, before it starts"
                ));
            }
            if light.is_none() && e.camera.is_none() && !e.reset && e.until.is_none() {
                return Err(format!("event {name} changes nothing"));
            }
            events.push(Event {
                name,
                frame: e.frame,
                light,
                camera: e.camera,
                reset: e.reset,
                until: e.until,
            });
        }
        if events.is_empty() {
            return Err("the shot has no events".into());
        }
        events.sort_by_key(|e| e.frame);
        // Each event needs a still window before it and, after it has played out, a recovery
        // window and a settled one before the next.
        let mut still_from = 0;
        for (i, e) in events.iter().enumerate() {
            if e.frame < still_from + WINDOW {
                return Err(format!(
                    "event {} at frame {} leaves fewer than {WINDOW} still frames before it",
                    e.name, e.frame
                ));
            }
            let next = events.get(i + 1).map_or(raw.frames, |n| n.frame);
            if e.end() + 1 + 2 * WINDOW > next {
                return Err(format!(
                    "event {} needs {} frames after its last change before {}, and has {}",
                    e.name,
                    2 * WINDOW,
                    events.get(i + 1).map_or("the end", |n| &n.name),
                    next.saturating_sub(e.end() + 1)
                ));
            }
            still_from = e.end() + 1;
        }
        let mut references = raw.references;
        references.sort_unstable();
        references.dedup();
        if references.last().is_some_and(|&f| f >= raw.frames) {
            return Err(format!(
                "references {references:?} run past frame {}",
                raw.frames
            ));
        }
        let shot = Self {
            frames: raw.frames,
            camera: raw.camera,
            references,
            events,
            gates: raw.gates,
        };
        shot.reference_of()?;
        Ok(shot)
    }
}

/// What the scene is at a frame: each event's light at its scale, the camera, and the time its
/// stage is at.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    /// Lights by prim path, at their scales; lights no event has touched are as authored.
    pub lights: BTreeMap<String, f32>,
    /// `None`: the shot's first camera.
    pub camera: Option<String>,
    /// Where the view travels from `camera`, named as it is, and the share of the way it has come.
    pub travel: Option<(Option<String>, f64)>,
    /// Time code.
    pub time: u32,
}

/// The windows of an event, half-open frame ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Windows {
    pub before: (u32, u32),
    pub recovery: (u32, u32),
    pub settled: (u32, u32),
}

impl Shot {
    /// The state frame `f` renders.
    pub fn state(&self, f: u32) -> State {
        let mut state = State {
            lights: BTreeMap::new(),
            camera: None,
            travel: None,
            time: f,
        };
        for e in self.events.iter().take_while(|e| e.frame <= f) {
            if let Some((light, scale)) = &e.light {
                state.lights.insert(light.clone(), *scale);
            }
            if let Some(camera) = &e.camera {
                // The camera the shot starts on is `None` when the shot returns to it too.
                let to = (self.camera.as_ref() != Some(camera)).then(|| camera.clone());
                if f >= e.end() {
                    state.camera = to;
                } else if f > e.frame {
                    let share = f64::from(f - e.frame) / f64::from(e.end() - e.frame);
                    state.travel = Some((to, share));
                }
            }
        }
        state
    }

    /// Event `i`'s windows.
    pub fn windows(&self, i: usize) -> Windows {
        let e = &self.events[i];
        let next = self.events.get(i + 1).map_or(self.frames, |n| n.frame);
        Windows {
            before: (e.frame - WINDOW, e.frame),
            recovery: (e.frame, e.end() + 1 + WINDOW),
            settled: (next - WINDOW, next),
        }
    }

    /// Whether frame `f` lies within a motion, between its first frame and its last, where
    /// the stage is still at its poses before and after.
    fn moving(&self, f: u32) -> bool {
        self.events.iter().any(|e| e.frame < f && f < e.end())
    }

    /// Whether a motion moves the scene or the view between frame `f` and the one before.
    pub fn moved(&self, f: u32) -> bool {
        self.events.iter().any(|e| e.frame < f && f <= e.end())
    }

    /// Per frame, the index in `references` of the frame it is judged against: for a still
    /// frame, the listed still frame of its state; for a frame within a motion, itself.
    pub fn reference_of(&self) -> Result<Vec<usize>, String> {
        let key = |f: u32| {
            let mut s = self.state(f);
            // A light back at its authored emission is as one no event has touched.
            s.lights.retain(|_, &mut scale| scale != 1.0);
            let played = self
                .events
                .iter()
                .filter(|e| e.until.is_some_and(|u| u <= f))
                .count();
            (s.lights, s.camera, played)
        };
        let still: Vec<(usize, _)> = self
            .references
            .iter()
            .enumerate()
            .filter(|&(_, &g)| !self.moving(g))
            .map(|(i, &g)| (i, key(g)))
            .collect();
        (0..self.frames)
            .map(|f| {
                if self.moving(f) {
                    return self
                        .references
                        .binary_search(&f)
                        .map_err(|_| format!("frame {f} moves and isn't in references"));
                }
                let k = key(f);
                still
                    .iter()
                    .find(|(_, s)| *s == k)
                    .map(|&(i, _)| i)
                    .ok_or_else(|| format!("frame {f}'s state has no frame in references"))
            })
            .collect()
    }
}

/// A frozen state's reference in luminance: its two halves, and the weight of each pixel's
/// error.
pub struct Frozen {
    a: Vec<f32>,
    b: Vec<f32>,
    /// `1 / (r + 0.01 r̄)²`.
    weight: Vec<f64>,
    /// Mean luminance.
    pub mean: f64,
}

impl Frozen {
    /// From the means of the even replicas and the odd.
    pub fn new(runs: [&Image; 2]) -> Self {
        let [a, b] = runs.map(|r| luminances(r.rgb.iter().copied()));
        let mean = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| 0.5 * f64::from(x + y))
            .sum::<f64>()
            / a.len() as f64;
        let floor = FLOOR * mean;
        let weight = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| {
                let r = 0.5 * f64::from(x + y) + floor;
                1.0 / (r * r)
            })
            .collect();
        Self { a, b, weight, mean }
    }

    /// The debiased relMSE of `frame`.
    fn error(&self, frame: &[f32]) -> f64 {
        let sum: f64 = frame
            .iter()
            .zip(&self.a)
            .zip(&self.b)
            .zip(&self.weight)
            .map(|(((&x, &a), &b), &w)| f64::from(x - a) * f64::from(x - b) * w)
            .sum();
        sum / frame.len() as f64
    }

    /// Over the pixels, weighted as [`Self::error`] is: the sum of `frame`'s error times the change
    /// from this reference to `before`, and of that change squared. Each product takes its factors
    /// from different halves, whose noise is independent.
    fn trail(&self, frame: &[f32], before: &Self) -> [f64; 2] {
        let mut sums = [0.0; 2];
        for (i, &x) in frame.iter().enumerate() {
            let (a, b, w) = (self.a[i], self.b[i], self.weight[i]);
            let back = [before.a[i] - a, before.b[i] - b].map(f64::from);
            let error = [x - a, x - b].map(f64::from);
            sums[0] += 0.5 * w * (error[0] * back[1] + error[1] * back[0]);
            sums[1] += w * back[0] * back[1];
        }
        sums
    }
}

/// Each pixel's Rec.2020 luminance.
pub fn luminances(rgb: impl IntoIterator<Item = [f32; 3]>) -> Vec<f32> {
    rgb.into_iter()
        .map(|p| luminance(p.map(f64::from)) as f32)
        .collect()
}

/// One run of an arm, frame by frame from frame `first`.
#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub first: u32,
    pub width: u32,
    /// Against the frame's reference.
    pub error: Vec<f64>,
    /// From the frame before; `None` for the first.
    pub flicker: Vec<Option<f64>>,
    pub mean: Vec<f64>,
    /// The two sums [`Self::ghosting`] divides, for a frame a motion has moved since the one before.
    trail: Vec<Option<[f64; 2]>>,
    /// Each frame's tile means, in rows.
    pub tiles: Vec<Vec<f64>>,
    previous: Option<Vec<f32>>,
}

impl Trace {
    pub fn new(first: u32, width: u32) -> Self {
        Self {
            first,
            width,
            ..Self::default()
        }
    }

    /// Adds the next frame's luminance, and its reference, with the reference of the frame before
    /// where a motion has moved the scene or the view since.
    pub fn add(
        &mut self,
        frame: Vec<f32>,
        reference: &Frozen,
        before: Option<&Frozen>,
    ) -> Result<(), String> {
        let f = self.first as usize + self.mean.len();
        if let Some(i) = frame.iter().position(|v| !v.is_finite()) {
            return Err(format!("frame {f} has a pixel of {} at {i}", frame[i]));
        }
        let mean = frame.iter().map(|&v| f64::from(v)).sum::<f64>() / frame.len() as f64;
        self.flicker.push(self.previous.as_ref().map(|previous| {
            let floor = FLOOR * mean;
            let change: f64 = frame
                .iter()
                .zip(previous)
                .map(|(&a, &b)| {
                    // Zero only where both are, in a black frame, which hasn't changed there.
                    let scale = 0.5 * f64::from(a + b) + floor;
                    if scale > 0.0 {
                        f64::from((a - b).abs()) / scale
                    } else {
                        0.0
                    }
                })
                .sum();
            change / frame.len() as f64
        }));
        self.error.push(reference.error(&frame));
        self.trail
            .push(before.map(|before| reference.trail(&frame, before)));
        self.mean.push(mean);
        self.tiles.push(tile_means(self.width, &frame));
        self.previous = Some(frame);
        Ok(())
    }

    /// How far the picture trails behind the motion of `event`, in frames, over `runs`: 0 for a
    /// picture of its own frame and 1 for one of the frame before. It is the least squares fit of
    /// the frames' errors by the change back to the reference of the frame before, which is largest
    /// at the silhouettes that move. Noise doesn't count. A blur of the silhouettes does, in the
    /// control as well, so what the shipping stack leaves behind is what it reads over the control.
    /// `None` where nothing moves, or the runs don't hold the motion.
    pub fn ghosting(runs: &[Self], event: &Event) -> Option<f64> {
        let mut sums = [0.0; 2];
        for run in runs {
            let moved = run.span(&run.trail, (event.frame + 1, event.end() + 1));
            for [error, change] in moved.ok()?.iter().flatten() {
                sums[0] += error;
                sums[1] += change;
            }
        }
        (sums[1] > 0.0).then(|| sums[0] / sums[1])
    }

    /// The values of `window`'s frames, which the trace must hold.
    fn span<'a, T>(&self, values: &'a [T], (a, b): (u32, u32)) -> Result<&'a [T], String> {
        let (a, b) = (a.checked_sub(self.first), b.checked_sub(self.first));
        a.zip(b)
            .and_then(|(a, b)| values.get(a as usize..b as usize))
            .ok_or_else(|| {
                format!(
                    "a run of frames {}..{} doesn't hold the window",
                    self.first,
                    self.first as usize + values.len()
                )
            })
    }

    /// Sum of the errors over `window`.
    fn error_sum(&self, window: (u32, u32)) -> Result<f64, String> {
        Ok(self.span(&self.error, window)?.iter().sum())
    }

    /// Sum of the flicker over `window`'s frames after its first.
    fn flicker_sum(&self, window: (u32, u32)) -> Result<f64, String> {
        Ok(self
            .span(&self.flicker, (window.0 + 1, window.1))?
            .iter()
            .flatten()
            .sum())
    }
}

/// The mean of each `TILE`-pixel tile of a frame `width` wide, in rows.
fn tile_means(width: u32, frame: &[f32]) -> Vec<f64> {
    let columns = width.div_ceil(TILE) as usize;
    let rows = (frame.len() / width as usize).div_ceil(TILE as usize);
    let mut sums = vec![(0.0, 0u32); columns * rows];
    for (y, row) in frame.chunks_exact(width as usize).enumerate() {
        let first = (y / TILE as usize) * columns;
        for (x, &v) in row.iter().enumerate() {
            let tile = &mut sums[first + x / TILE as usize];
            tile.0 += f64::from(v);
            tile.1 += 1;
        }
    }
    sums.iter().map(|&(s, n)| s / f64::from(n)).collect()
}

/// One judged ratio.
#[derive(Clone, Debug)]
pub struct Ratio {
    /// The event and window, such as `up: recovery`.
    pub phase: String,
    /// Named `error`, `flicker` or `cold start`.
    pub gate: Gate,
    pub threshold: f64,
    /// The shipping stack's mean relMSE over the window, for an error.
    pub shipping_error: Option<f64>,
}

impl Ratio {
    pub fn state(&self) -> GateState {
        self.gate.state(self.threshold)
    }
}

/// The ratio `R` of `num`'s pooled sums to `den`'s over as many runs each, two or more, with
/// its standard error as its noise: the spread of the runs' `num - R den` over the mean `den`,
/// which for two runs of equal `den` is half the difference of their ratios; an error where
/// `den`'s pooled sum isn't positive, which leaves no ratio to judge.
fn ratio(name: &str, num: &[f64], den: &[f64]) -> Result<Gate, String> {
    if num.len() != den.len() || num.len() < 2 {
        return Err(format!(
            "the {name} ratio pairs {} runs with {}, not two or more of each",
            num.len(),
            den.len()
        ));
    }
    let (num_sum, den_sum) = (num.iter().sum::<f64>(), den.iter().sum::<f64>());
    let error = num_sum / den_sum;
    if !(den_sum > 0.0 && error.is_finite()) {
        return Err(format!(
            "the {name} ratio is {num_sum} over {den_sum}, which has no value to judge"
        ));
    }
    let runs = num.len() as f64;
    let spread: f64 = num
        .iter()
        .zip(den)
        .map(|(n, d)| (n - error * d).powi(2))
        .sum();
    let noise = (spread / (runs * (runs - 1.0))).sqrt() / (den_sum / runs);
    Ok(Gate {
        name: name.into(),
        error,
        bias: None,
        noise,
        channels: None,
        expected: None,
    })
}

/// `sum` of each run.
fn sums(runs: &[Trace], sum: impl Fn(&Trace) -> Result<f64, String>) -> Result<Vec<f64>, String> {
    runs.iter().map(sum).collect()
}

/// The runs that judge the recoveries of a shot's events that cut or reset.
#[derive(Clone, Debug, Default)]
pub struct ColdRuns {
    /// The shipping stack's, through the last such event's recovery window at least.
    pub shipping: Vec<Trace>,
    /// By event, its cold starts' over its recovery window, as many as `shipping`.
    pub starts: BTreeMap<usize, Vec<Trace>>,
}

/// The ratios of a shot's runs: the shipping stack's and the control arm's, and per event that
/// cuts or resets, the shipping stack's and its cold starts' over its recovery window.
pub fn judge(
    shot: &Shot,
    shipping: &[Trace; 2],
    control: &[Trace; 2],
    cold: &ColdRuns,
) -> Result<Vec<Ratio>, String> {
    let t = shot.gates.thresholds();
    let mut ratios = Vec::new();
    for (i, e) in shot.events.iter().enumerate() {
        let w = shot.windows(i);
        for (phase, window, threshold) in [
            ("recovery", w.recovery, t.error_recovery),
            ("settled", w.settled, t.error_settled),
        ] {
            let ship = sums(shipping, |r| r.error_sum(window))?;
            let ctrl = sums(control, |r| r.error_sum(window))?;
            ratios.push(Ratio {
                phase: format!("{}: {phase}", e.name),
                gate: ratio("error", &ship, &ctrl)?,
                threshold,
                shipping_error: Some(
                    ship.iter().sum::<f64>() / (ship.len() as f64 * f64::from(window.1 - window.0)),
                ),
            });
        }
        for (phase, window) in [("before", w.before), ("settled", w.settled)] {
            ratios.push(Ratio {
                phase: format!("{}: {phase}", e.name),
                gate: ratio(
                    "flicker",
                    &sums(shipping, |r| r.flicker_sum(window))?,
                    &sums(control, |r| r.flicker_sum(window))?,
                )?,
                threshold: t.flicker,
                shipping_error: None,
            });
        }
        if e.cold() {
            let starts = cold
                .starts
                .get(&i)
                .ok_or_else(|| format!("event {} has no cold start", e.name))?;
            let window = (e.frame, e.frame + WINDOW);
            ratios.push(Ratio {
                phase: format!("{}: recovery", e.name),
                gate: ratio(
                    "cold start",
                    &sums(&cold.shipping, |r| r.error_sum(window))?,
                    &sums(starts, |r| r.error_sum(window))?,
                )?,
                threshold: t.cold,
                shipping_error: None,
            });
        }
    }
    Ok(ratios)
}

/// How a run follows event `i`, reported but not gated.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// Per tile that the event moves by 5% or more, the frames after the event until the mean
    /// of the next [`LAG_SPAN`] comes within 10% of the change of where it settles; sorted.
    pub lags: Vec<u32>,
    /// How far the image mean passes where it settles, as a share of its change.
    pub overshoot: Option<f64>,
}

/// `trace`'s step response to event `i` of `shot`, as `examples/src/quality.rs` measures it.
pub fn step(shot: &Shot, i: usize, trace: &Trace) -> Step {
    let w = shot.windows(i);
    let span = |values: &dyn Fn(u32) -> f64, (a, b): (u32, u32)| {
        (a..b).map(values).sum::<f64>() / f64::from(b - a)
    };
    let frame = |f: u32| (f - trace.first) as usize;
    let tiles = trace.tiles.first().map_or(0, Vec::len);
    let e = shot.events[i].frame;
    let mut lags: Vec<u32> = (0..tiles)
        .filter_map(|t| {
            let tile = |f: u32| trace.tiles[frame(f)][t];
            let before = span(&tile, w.before);
            let after = span(&tile, w.settled);
            let change = (after - before).abs();
            if change < 0.05 * before.abs().max(after.abs()) {
                return None;
            }
            let lag = (e..=w.settled.1 - LAG_SPAN)
                .position(|f| (span(&tile, (f, f + LAG_SPAN)) - after).abs() <= 0.1 * change)
                .map_or(w.settled.1 - e, |k| k as u32);
            Some(lag)
        })
        .collect();
    lags.sort_unstable();
    let mean = |f: u32| trace.mean[frame(f)];
    let (before, after) = (span(&mean, w.before), span(&mean, w.settled));
    let change = after - before;
    let overshoot = (change.abs() >= 0.05 * before.abs().max(after.abs())).then(|| {
        (w.recovery.0..w.recovery.1)
            .map(|f| (mean(f) - after) * change.signum() / change.abs())
            .fold(0.0, f64::max)
    });
    Step { lags, overshoot }
}
