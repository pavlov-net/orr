//! A view's grade read from a text file the run rereads whenever it changes, so a look can be
//! edited while the scene shows it.
//!
//! Each line is a setting; `#` starts a comment. Stops count from middle gray (exposed 0.18).
//!
//! - `exposure EV`: a bias in stops.
//! - `saturation S`: scales color away from gray, keeping luminance; 1 leaves it.
//! - `all IN OUT IN OUT ...`, `red ...`, `green ...`, `blue ...`: a tone curve through knots of
//!   input and output stops (`orr::output::GradeCurve`), on every channel or on one channel of
//!   linear Rec.2020. A later line replaces an earlier one's curve on the channels it names.
//!
//! The file can also change GT7, the tonemapper after the grade (`orr::output::Gt7Params`), from
//! the example's own settings: `toe S` (the toe's exponent), `toe_end X` (where the toe ends, in
//! frame-buffer units), `shoulder F` (where the shoulder starts, as a fraction of the display's
//! peak), `convergence A` (how fast the shoulder converges on the peak) and `chroma B` (how much
//! of the chroma-preserving mapping it blends against the per-channel curve).

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use orr::output::{Grade, GradeCurve, Gt7Params};
use orr_color::RgbPrimaries;

use crate::window::KeyCode;

/// What a new grade file holds: a cinematic look, contrast with faded blacks, teal shadows and
/// orange highlights.
const STARTER: &str = include_str!("../grades/cinematic.grade");

/// A grade file, its last good grade and tonemapper settings, and whether the view shows the
/// grade.
pub struct GradeFile {
    path: PathBuf,
    /// The modification time at the last read, `None` inside when the file had none; `None`
    /// before the first read.
    modified: Option<Option<SystemTime>>,
    /// The tonemapper's settings where the file names none.
    base: Gt7Params,
    grade: Grade,
    tonemap: Gt7Params,
    on: bool,
    /// What went wrong with the last read, until a read succeeds.
    error: Option<String>,
}

impl GradeFile {
    /// Reads `path`, writing a starter grade there first if it doesn't exist; `tonemap` is the
    /// tonemapper's settings where the file names none.
    pub fn new(path: &Path, tonemap: Gt7Params) -> Self {
        if !path.exists() {
            match std::fs::write(path, STARTER) {
                Ok(()) => log::info!("wrote a starter grade to {}", path.display()),
                Err(e) => log::warn!("{}: {e}", path.display()),
            }
        }
        let mut file = Self {
            path: path.to_owned(),
            modified: None,
            base: tonemap,
            grade: Grade::default(),
            tonemap,
            on: true,
            error: None,
        };
        file.poll();
        file
    }

    /// Rereads the file if it changed since the last read.
    pub fn poll(&mut self) {
        let modified = std::fs::metadata(&self.path)
            .and_then(|m| m.modified())
            .ok();
        if self.modified == Some(modified) {
            return;
        }
        self.modified = Some(modified);
        let read = std::fs::read_to_string(&self.path).map_err(|e| e.to_string());
        match read.and_then(|text| parse(&text, self.base)) {
            Ok((grade, tonemap)) => {
                log::info!("grade from {}", self.path.display());
                self.grade = grade;
                self.tonemap = tonemap;
                self.error = None;
            }
            Err(e) => {
                log::warn!("{}: {e}", self.path.display());
                self.error = Some(e);
            }
        }
    }

    /// C shows the view with or without the grade.
    pub fn key(&mut self, key: KeyCode) {
        if key == KeyCode::KeyC {
            self.on = !self.on;
        }
    }

    /// The grade the view shows.
    pub fn grade(&self) -> Grade {
        if self.on {
            self.grade.clone()
        } else {
            Grade::default()
        }
    }

    /// The tonemapper's settings: the file's with the grade, the example's own without it.
    pub fn tonemap(&self) -> Gt7Params {
        if self.on { self.tonemap } else { self.base }
    }

    /// A line for an overlay.
    pub fn status(&self) -> String {
        let state = if self.on { "graded" } else { "ungraded (C)" };
        match &self.error {
            Some(e) => format!("{state}; grade file: {e}"),
            None => state.to_owned(),
        }
    }
}

/// Whether the grade file at `path` reads.
#[cfg(test)]
pub(crate) fn check(path: &Path) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&text, Gt7Params::default())
        .map(drop)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The grade and tonemapper settings `text` describes, the tonemapper's from `tonemap`.
fn parse(text: &str, mut tonemap: Gt7Params) -> Result<(Grade, Gt7Params), String> {
    let mut grade = Grade::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default();
        let mut words = line.split_whitespace();
        let Some(key) = words.next() else {
            continue;
        };
        let numbers = words
            .map(|w| match w.parse::<f32>() {
                Ok(v) if v.is_finite() => Ok(v),
                _ => Err(format!("line {}: {w} isn't a finite number", n + 1)),
            })
            .collect::<Result<Vec<f32>, String>>()?;
        let one = || match numbers[..] {
            [v] => Ok(v),
            _ => Err(format!("line {}: {key} takes one number", n + 1)),
        };
        // GT7's curve divides by `1 - convergence` and by the toe's end, and needs the shoulder
        // inside the peak.
        let within = |range: &dyn Fn(f32) -> bool, says: &str| {
            let v = one()?;
            if range(v) {
                Ok(v)
            } else {
                Err(format!("line {}: {key} must be {says}", n + 1))
            }
        };
        match key {
            "exposure" => grade.exposure_ev = one()?,
            "saturation" => grade.matrix = saturation(one()?),
            "toe" => tonemap.toe_strength = within(&|v| v > 0.0, "above 0")?,
            "toe_end" => tonemap.mid_point = within(&|v| v > 0.0, "above 0")?,
            "shoulder" => tonemap.linear_section = within(&|v| v > 0.0 && v < 1.0, "in (0, 1)")?,
            "convergence" => tonemap.alpha = within(&|v| (0.0..1.0).contains(&v), "in [0, 1)")?,
            "chroma" => tonemap.blend_ratio = within(&|v| (0.0..=1.0).contains(&v), "in [0, 1]")?,
            "all" | "red" | "green" | "blue" => {
                if numbers.len() % 2 != 0 {
                    return Err(format!(
                        "line {}: {key} takes input and output pairs",
                        n + 1
                    ));
                }
                let knots: Vec<(f32, f32)> = numbers.chunks(2).map(|p| (p[0], p[1])).collect();
                let mut inputs: Vec<f32> = knots.iter().map(|k| k.0).collect();
                inputs.sort_by(f32::total_cmp);
                if inputs.windows(2).any(|w| w[0] == w[1]) {
                    return Err(format!("line {}: two knots share an input", n + 1));
                }
                let curve = GradeCurve::new(knots);
                let channels = match key {
                    "red" => 0..1,
                    "green" => 1..2,
                    "blue" => 2..3,
                    _ => 0..3,
                };
                for c in channels {
                    grade.curves[c] = curve.clone();
                }
            }
            _ => return Err(format!("line {}: unknown setting {key}", n + 1)),
        }
    }
    Ok((grade, tonemap))
}

/// The matrix scaling linear Rec.2020 color away from its luminance by `s`.
fn saturation(s: f32) -> [[f32; 3]; 3] {
    let w = RgbPrimaries::REC2020
        .luminance_weights()
        .as_vec3()
        .to_array();
    std::array::from_fn(|row| {
        std::array::from_fn(|col| (1.0 - s) * w[col] + if row == col { s } else { 0.0 })
    })
}
