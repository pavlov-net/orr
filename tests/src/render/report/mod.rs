//! The render suite's static HTML report, written to `target/orr-reports/render-<rev>/`.
//!
//! Failures come first, then not assessed, then passes. Each scene card shows its oracle,
//! orr mean, 16x amplified difference, HDR-FLIP heatmap, region-mean differences and a
//! flip-book toggling the two images, with verdicts, thresholds, run-to-run noise, predicted
//! mask and oracle agreement. Real time adds its single-frame error per tile, and its change from
//! an earlier run where one is given. Shot cards show step response and ratios to the control arm
//! and reference. The coverage list covers every cooked scene type, field and kernel gate bit with
//! its scenes and verdicts.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::process::Command;

use minijinja::value::Serde;
use minijinja::{AutoEscape, Environment, UndefinedBehavior};
use orr_color::{RgbPrimaries, luminance, srgb8_encode};
use orr_math::{DMat3, DVec3};
use serde::Serialize;

use super::compare::Then;
use super::coverage::Cover;
use super::gates::{FlipGate, Gate, GateState, Measured, Thresholds, Verdict};
use super::image::Image;
use super::masks::{GateBit, bit_names};
use super::playlist::workspace_root;
use super::run::Outcome;
use super::single_frame::{Figure, SingleFrame};

const INDEX_HTML: &str = include_str!("index.html");
const STYLE_CSS: &str = include_str!("style.css");
const REPORT_JS: &str = include_str!("report.js");

/// `git rev-parse --short HEAD` in the repository, or `"unknown"`.
pub fn git_rev() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(workspace_root())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(
            || "unknown".into(),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_owned(),
        )
}

/// Where reports go (`target/orr-reports/`).
pub fn report_dir() -> PathBuf {
    workspace_root().join("target").join("orr-reports")
}

/// Everything rendered into a render suite HTML report.
#[derive(Clone, Debug)]
pub struct RunReport {
    pub rev: String,
    pub playlist: String,
    pub local: bool,
    pub frames: u32,
    pub warmup: u32,
    pub specialize: bool,
    pub device_seconds: Option<f64>,
    pub startup_seconds: Option<f64>,
    pub mask_union: Option<Outcome>,
    /// Whether the single-frame figures are set against an earlier run's, or why they can't
    /// be.
    pub compared_with: Option<Result<(), String>>,
    pub scenes: Vec<SceneReport>,
    pub shots: Vec<ShotReport>,
    pub coverage: Vec<(String, Cover)>,
    pub mask_bits: Vec<GateBit>,
}

/// What a scene's oracle agreement says.
#[derive(Clone, Debug)]
pub enum OracleAgreement {
    /// Analytical closed form (e.g. uniform furnace).
    ClosedForm { radiance: f64 },
    /// One external oracle (provisional until a second oracle agrees).
    SingleOracle {
        oracle: String,
        provisional: bool,
        replicas: Option<usize>,
        max_region_noise: Option<f64>,
    },
    /// Two or more external oracles compared against each other.
    MultiOracle {
        oracles: Vec<String>,
        flip_p99: f64,
        max_region_diff: f64,
        ambiguous: bool,
    },
}

/// Relative image paths inside the report directory for one mode comparison.
#[derive(Clone, Debug, Default)]
pub struct ModeImages {
    pub reference: Option<String>,
    pub orr: Option<String>,
    pub diff_16x: Option<String>,
    pub flip_heatmap: Option<String>,
}

/// One mode's measurements and images for a scene (`reference` vs oracle or `real_time` vs
/// `reference`).
#[derive(Clone, Debug)]
pub struct ModeReport {
    pub label: String,
    /// Display name for the truth side (e.g. `"Cycles"`, `"Closed form"`, `"orr reference"`).
    pub reference_label: String,
    /// Display name for the rendered side (e.g. `"orr reference"`, `"orr real-time"`).
    pub candidate_label: String,
    pub verdict: Verdict,
    /// True when the comparison is against a provisional reference; a failure is tagged
    /// "check the reference first".
    pub provisional: bool,
    pub thresholds: Thresholds,
    pub override_reason: Option<String>,
    /// The scene's known difference, if it has one: its reason, and whether it is stale.
    pub known: Option<KnownNote>,
    pub measured: Option<Measured>,
    pub settle_frames: Option<u32>,
    pub ms_per_frame: Option<f64>,
    pub path_mask: Option<u64>,
    pub images: Option<ModeImages>,
    /// Real time's single-frame figures, or why they couldn't be measured.
    pub single_frame: Option<Result<SingleFrame, String>>,
    /// An earlier run's single-frame figures, or why they don't compare.
    pub earlier: Option<Result<Then, String>>,
}

/// A scene's known difference as the report shows it ([`super::known`]).
#[derive(Clone, Debug)]
pub struct KnownNote {
    pub reason: String,
    /// The renderer it was measured against.
    pub renderer: String,
    /// Measured against other reference renders than this run's, so not applied.
    pub stale: bool,
}

/// One scene card in the report.
#[derive(Clone, Debug)]
pub struct SceneReport {
    pub path: String,
    pub name: String,
    /// The stage's root-layer `doc` metadata, if any.
    pub doc: Option<String>,
    pub tags: Vec<String>,
    pub extent: Option<[u32; 2]>,
    pub outcome: Outcome,
    pub oracle: Option<OracleAgreement>,
    pub cook_seconds: Option<f64>,
    pub reference: Option<ModeReport>,
    pub real_time: Option<ModeReport>,
    /// Failure or skip reason when the scene never reached mode judgment.
    pub error: Option<String>,
}

impl SceneReport {
    /// Combined predicted path mask across reference and real-time modes.
    pub fn combined_mask(&self) -> Option<u64> {
        let r = self.reference.as_ref().and_then(|m| m.path_mask);
        let t = self.real_time.as_ref().and_then(|m| m.path_mask);
        match (r, t) {
            (Some(a), Some(b)) => Some(a | b),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    fn has_provisional_fail(&self) -> bool {
        [self.reference.as_ref(), self.real_time.as_ref()]
            .into_iter()
            .flatten()
            .any(|m| m.provisional && matches!(m.verdict, Verdict::Fail(_)))
    }

    /// Whether any gate reads known, though another gate may fail the scene.
    fn has_known_gate(&self) -> bool {
        [self.reference.as_ref(), self.real_time.as_ref()]
            .into_iter()
            .flatten()
            .any(|m| {
                let t = m.thresholds;
                m.measured.as_ref().is_some_and(|me| {
                    me.flip.state(t.flip_p99) == GateState::Known
                        || me
                            .regions
                            .iter()
                            .any(|g| g.state(t.region_tolerance) == GateState::Known)
                })
            })
    }
}

/// One frame's luminance/error reading in a temporal shot's step response.
#[derive(Clone, Debug)]
pub struct StepSample {
    pub frame: u32,
    pub shipping: f64,
    pub control: f64,
    pub reference: f64,
}

/// Step-response summary for a temporal shot.
#[derive(Clone, Debug)]
pub struct StepResponse {
    pub event_frame: u32,
    pub lag_median: Option<u32>,
    pub lag_p90: Option<u32>,
    pub overshoot: Option<f64>,
    pub ghosting: Option<f64>,
    pub samples: Vec<StepSample>,
}

/// One gated ratio of the shipping temporal stack to the control arm, with the shipping stack's
/// own error against the reference where the ratio is of errors.
#[derive(Clone, Debug)]
pub struct ShotRatio {
    pub name: String,
    pub phase: String,
    pub to_control: Option<f64>,
    /// The shipping stack's mean relMSE against the reference over the window.
    pub to_reference: Option<f64>,
    pub threshold: Option<f64>,
    pub passed: bool,
}

/// One temporal shot card (e.g. D02, D03, D04, D09).
#[derive(Clone, Debug)]
pub struct ShotReport {
    pub id: String,
    pub name: String,
    pub event: String,
    pub outcome: Outcome,
    pub control_arm: String,
    pub preset: Option<String>,
    pub step_response: StepResponse,
    pub ratios: Vec<ShotRatio>,
}

/// Gain that puts the median positive Rec.2020 luminance of `image` at 0.25 before ACES
/// tonemapping, so dark backgrounds and bright emitters do not crush or blow out the scene.
pub fn display_gain(image: &Image) -> f64 {
    let mut pos: Vec<f64> = image
        .rgb
        .iter()
        .filter_map(|p| {
            if !p.iter().all(|v| v.is_finite()) {
                return None;
            }
            let y = luminance(p.map(f64::from));
            (y > 0.0).then_some(y)
        })
        .collect();
    if pos.is_empty() {
        return 1.0;
    }
    let mid = pos.len() / 2;
    let (_, &mut median, _) = pos.select_nth_unstable_by(mid, f64::total_cmp);
    let gain = 0.25 / median;
    if gain.is_finite() { gain } else { 1.0 }
}

fn tonemap_with_matrix(rgb: [f32; 3], gain: f64, to_rec709: &DMat3) -> Option<[f32; 3]> {
    if !rgb.iter().all(|v| v.is_finite()) {
        return None;
    }
    let r709 = (*to_rec709 * DVec3::from(rgb.map(f64::from))).to_array();
    let mapped = r709.map(|c| {
        let x = c.max(0.0) * gain;
        // Narkowicz ACES is strictly increasing on [0, inf) and crosses 1.0 near x = 7.242.
        if x >= 8.0 {
            return 1.0;
        }
        let num = x * (2.51 * x + 0.03);
        let den = x * (2.43 * x + 0.59) + 0.14;
        (num / den).clamp(0.0, 1.0) as f32
    });
    Some(mapped)
}

/// Tone-maps `image` at `gain` to tightly packed RGB8 sRGB pixels. Non-finite pixels render as
/// magenta so broken frames remain inspectable.
pub fn render_display_rgb8(image: &Image, gain: f64) -> Vec<u8> {
    let to_rec709 = RgbPrimaries::REC2020.matrix_to(RgbPrimaries::REC709);
    let mut out = Vec::with_capacity(image.rgb.len() * 3);
    for &p in &image.rgb {
        match tonemap_with_matrix(p, gain, &to_rec709) {
            Some(rgb) => {
                for c in rgb {
                    out.push(srgb8_encode(c));
                }
            }
            None => out.extend_from_slice(&[255, 0, 255]),
        }
    }
    out
}

/// 16x amplified per-channel absolute difference between `reference` and `test` in shared
/// tone-mapped space, encoded as RGB8 sRGB.
pub fn render_diff_16x_rgb8(reference: &Image, test: &Image, gain: f64) -> Vec<u8> {
    assert_eq!(reference.size, test.size, "diff images share a size");
    let to_rec709 = RgbPrimaries::REC2020.matrix_to(RgbPrimaries::REC709);
    let mut out = Vec::with_capacity(reference.rgb.len() * 3);
    for (&r, &t) in reference.rgb.iter().zip(&test.rgb) {
        match (
            tonemap_with_matrix(r, gain, &to_rec709),
            tonemap_with_matrix(t, gain, &to_rec709),
        ) {
            (Some(rr), Some(tt)) => {
                for c in 0..3 {
                    let d = ((tt[c] - rr[c]).abs() * 16.0).clamp(0.0, 1.0);
                    out.push(srgb8_encode(d));
                }
            }
            _ => out.extend_from_slice(&[255, 0, 255]),
        }
    }
    out
}

/// Writes tightly packed RGB8 sRGB pixels as a 24-bit PNG tagged with an `sRGB` chunk.
pub fn write_png_rgb8(path: &Path, size: [u32; 2], rgb8: &[u8]) -> Result<(), String> {
    let expected = size[0] as usize * size[1] as usize * 3;
    assert_eq!(rgb8.len(), expected, "RGB8 buffer doesn't match size");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let file = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), size[0], size[1]);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    writer
        .write_image_data(rgb8)
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn scene_slug(path: &str) -> String {
    path.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn scene_anchor(path: &str) -> String {
    format!("scene-{}", scene_slug(path))
}

/// Writes reference, orr mean, 16x difference, and optional HDR-FLIP heatmap PNGs under
/// `<report_root>/images/<scene_slug>/` and returns their relative HTML paths.
pub fn write_mode_images(
    report_root: &Path,
    scene_path: &str,
    mode_slug: &str,
    reference: &Image,
    orr_mean: &Image,
    flip_heatmap_rgb8: Option<&[u8]>,
) -> Result<ModeImages, String> {
    let slug = scene_slug(scene_path);
    let rel_dir = format!("images/{slug}");
    let dir = report_root.join("images").join(&slug);
    let gain = display_gain(reference);

    let ref_name = format!("{mode_slug}-reference.png");
    let orr_name = format!("{mode_slug}-orr.png");
    let diff_name = format!("{mode_slug}-diff16x.png");

    write_png_rgb8(
        &dir.join(&ref_name),
        reference.size,
        &render_display_rgb8(reference, gain),
    )?;
    write_png_rgb8(
        &dir.join(&orr_name),
        orr_mean.size,
        &render_display_rgb8(orr_mean, gain),
    )?;
    write_png_rgb8(
        &dir.join(&diff_name),
        orr_mean.size,
        &render_diff_16x_rgb8(reference, orr_mean, gain),
    )?;

    let flip_heatmap = match flip_heatmap_rgb8 {
        Some(rgb) => {
            let flip_name = format!("{mode_slug}-flip.png");
            write_png_rgb8(&dir.join(&flip_name), orr_mean.size, rgb)?;
            Some(format!("{rel_dir}/{flip_name}"))
        }
        None => None,
    };

    Ok(ModeImages {
        reference: Some(format!("{rel_dir}/{ref_name}")),
        orr: Some(format!("{rel_dir}/{orr_name}")),
        diff_16x: Some(format!("{rel_dir}/{diff_name}")),
        flip_heatmap,
    })
}

/// Writes only the orr mean PNG when no reference image is available.
pub fn write_orr_only_image(
    report_root: &Path,
    scene_path: &str,
    mode_slug: &str,
    orr_mean: &Image,
) -> Result<ModeImages, String> {
    let slug = scene_slug(scene_path);
    let rel_dir = format!("images/{slug}");
    let dir = report_root.join("images").join(&slug);
    let gain = display_gain(orr_mean);
    let orr_name = format!("{mode_slug}-orr.png");
    write_png_rgb8(
        &dir.join(&orr_name),
        orr_mean.size,
        &render_display_rgb8(orr_mean, gain),
    )?;
    Ok(ModeImages {
        reference: None,
        orr: Some(format!("{rel_dir}/{orr_name}")),
        diff_16x: None,
        flip_heatmap: None,
    })
}

/// Writes `index.html` into `dir` and returns its path.
pub fn write_report(report: &RunReport, dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join("index.html");
    let html = render_html(report);
    std::fs::write(&path, html).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// Renders the full static HTML page for `report` through `minijinja` with HTML auto-escaping.
pub fn render_html(report: &RunReport) -> String {
    let ctx = PageContext::from_report(report);
    let mut env = Environment::new();
    env.set_auto_escape_callback(|_| AutoEscape::Html);
    env.set_undefined_behavior(UndefinedBehavior::Strict);
    env.add_template("index.html", INDEX_HTML)
        .expect("valid report HTML template");
    env.get_template("index.html")
        .expect("index.html registered")
        .render(Serde(&ctx))
        .expect("rendering report template")
}

#[derive(Serialize)]
struct PageContext {
    style_css: &'static str,
    report_js: &'static str,
    rev: String,
    playlist: String,
    source: &'static str,
    frames: u32,
    warmup: u32,
    specialize: bool,
    startup: Option<StartupVm>,
    mask_union: Option<MaskUnionVm>,
    compared_with: Option<ComparedVm>,
    total_cards: usize,
    total_failed: usize,
    total_unassessed: usize,
    total_known: usize,
    total_passed: usize,
    scenes: Vec<SceneVm>,
    shots: Vec<ShotVm>,
    coverage: CoverageVm,
}

#[derive(Serialize)]
struct StartupVm {
    device: String,
    kernels: String,
}

#[derive(Serialize)]
struct ComparedVm {
    /// Why there's no earlier run to compare with.
    error: Option<String>,
    /// The scenes with single-frame figures, and how many of them compared.
    measured: usize,
    compared: usize,
}

#[derive(Serialize)]
struct MaskUnionVm {
    cls: &'static str,
    label: &'static str,
    detail: Option<String>,
}

#[derive(Serialize)]
struct SceneVm {
    anchor: String,
    cls: &'static str,
    label: &'static str,
    name: String,
    doc: Option<String>,
    extent: Option<String>,
    cook: Option<String>,
    tags: Vec<String>,
    provisional_fail: bool,
    /// Some gate reads known, though another may fail the scene.
    has_known: bool,
    oracle: Option<OracleVm>,
    error: Option<String>,
    modes: Vec<ModeVm>,
}

#[derive(Serialize)]
struct OracleVm {
    text: String,
    ambiguous: bool,
}

#[derive(Serialize)]
struct ModeVm {
    cls: &'static str,
    verdict_label: &'static str,
    label: String,
    ref_label: String,
    cand_label: String,
    provisional_fail: bool,
    stats: String,
    summary: Option<String>,
    thresholds: String,
    override_reason: Option<String>,
    known: Option<String>,
    flip: Option<FlipVm>,
    worst_region: String,
    worst_color: Option<WorstColorVm>,
    mask: Option<MaskVm>,
    flipbook: Option<FlipbookVm>,
    regions: Option<RegionsVm>,
    single_frame: Option<SingleFrameVm>,
    /// Why real time's single frames couldn't be measured.
    single_frame_error: Option<String>,
    strip: Vec<StripImageVm>,
}

#[derive(Serialize)]
struct SingleFrameVm {
    frames: u32,
    /// The whole image's figures.
    whole: String,
    /// Against the earlier run, with a class saying which way it went.
    change: Option<ChangeVm>,
    /// Why the earlier run's figures don't compare.
    not_compared: Option<String>,
    cols: usize,
    rows: usize,
    cells: Vec<TileCellVm>,
}

#[derive(Serialize)]
struct ChangeVm {
    cls: &'static str,
    text: String,
}

#[derive(Serialize)]
struct FlipVm {
    p99: String,
    floor: String,
    floor_high: String,
    mean: String,
}

#[derive(Serialize)]
struct WorstColorVm {
    name: String,
    error: String,
    noise: String,
}

#[derive(Serialize)]
struct MaskVm {
    hex: String,
    bits: String,
}

#[derive(Serialize)]
struct FlipbookVm {
    ref_src: String,
    orr_src: String,
    grid: Option<OverlayGridVm>,
}

#[derive(Serialize)]
struct OverlayGridVm {
    cols: usize,
    rows: usize,
    show_by_default: bool,
    flagged: Vec<OverlayTileVm>,
}

#[derive(Serialize)]
struct OverlayTileVm {
    cls: &'static str,
    x: usize,
    y: usize,
}

#[derive(Serialize)]
struct StripImageVm {
    src: String,
    caption: String,
}

#[derive(Serialize)]
struct RegionsVm {
    delta_e_limit: String,
    region_limit: String,
    colors: Vec<GateRowVm>,
    authored: Vec<GateRowVm>,
    tiles: Option<TilesVm>,
}

#[derive(Serialize)]
struct GateRowVm {
    cls: &'static str,
    coord: Option<String>,
    name: String,
    value: String,
    noise: String,
    status: &'static str,
}

#[derive(Serialize)]
struct TilesVm {
    cols: usize,
    rows: usize,
    cells: Vec<TileCellVm>,
    table_heading: &'static str,
    notable: Vec<GateRowVm>,
}

#[derive(Serialize)]
struct TileCellVm {
    cls: &'static str,
    coord: Option<String>,
    bg: String,
    title: String,
    text: String,
}

#[derive(Serialize)]
struct ShotVm {
    slug: String,
    cls: &'static str,
    label: &'static str,
    id: String,
    name: String,
    event: String,
    control_arm: String,
    preset: Option<String>,
    reason: Option<String>,
    event_frame: u32,
    lag_median: String,
    lag_p90: String,
    overshoot: Option<String>,
    ghosting: Option<String>,
    chart: Option<StepChartVm>,
    ratios: Vec<ShotRatioVm>,
}

#[derive(Serialize)]
struct StepChartVm {
    w: String,
    h: String,
    pad_l: String,
    pad_t: String,
    plot_w: String,
    plot_h: String,
    plot_bottom: String,
    event_x: Option<String>,
    max_y: String,
    max_x: String,
    label_y: String,
    min_v: String,
    max_v: String,
    min_f: u32,
    max_f: u32,
    shipping_pts: String,
    control_pts: String,
    reference_pts: String,
}

#[derive(Serialize)]
struct ShotRatioVm {
    cls: &'static str,
    name: String,
    phase: String,
    to_control: String,
    to_reference: String,
    threshold: String,
    status: &'static str,
}

#[derive(Serialize)]
struct CoverageVm {
    covered_fields: usize,
    uncovered_fields: usize,
    groups: Vec<CoverageGroupVm>,
    covered_bits: usize,
    exempt_bits: usize,
    missing_bits: usize,
    bits: Vec<GateBitRowVm>,
}

#[derive(Serialize)]
struct CoverageGroupVm {
    ty: String,
    rows: Vec<CoverageRowVm>,
}

#[derive(Serialize)]
struct CoverageRowVm {
    cls: &'static str,
    field: String,
    status: &'static str,
    chips: Vec<SceneChipVm>,
    note: Option<String>,
}

#[derive(Serialize)]
struct GateBitRowVm {
    cls: &'static str,
    name: String,
    status: &'static str,
    chips: Vec<SceneChipVm>,
    note: Option<String>,
}

#[derive(Serialize)]
struct SceneChipVm {
    cls: &'static str,
    anchor: Option<String>,
    path: String,
    verdict: &'static str,
}

impl PageContext {
    fn from_report(report: &RunReport) -> Self {
        let mut sorted_scenes: Vec<&SceneReport> = report.scenes.iter().collect();
        sorted_scenes.sort_by(|a, b| {
            outcome_rank(&a.outcome)
                .cmp(&outcome_rank(&b.outcome))
                .then_with(|| a.name.cmp(&b.name))
        });

        let mut sorted_shots: Vec<&ShotReport> = report.shots.iter().collect();
        sorted_shots.sort_by(|a, b| {
            outcome_rank(&a.outcome)
                .cmp(&outcome_rank(&b.outcome))
                .then_with(|| a.id.cmp(&b.id))
                .then_with(|| a.name.cmp(&b.name))
        });

        let (mut total_failed, mut total_unassessed, mut total_known, mut total_passed) =
            (0, 0, 0, 0);
        for o in sorted_scenes
            .iter()
            .map(|s| &s.outcome)
            .chain(sorted_shots.iter().map(|s| &s.outcome))
        {
            match o {
                Outcome::Failed(_) => total_failed += 1,
                Outcome::Ignored(_) => total_unassessed += 1,
                Outcome::Known(_) => total_known += 1,
                Outcome::Ok => total_passed += 1,
            }
        }
        // The known filter also shows scenes another gate fails.
        total_known += sorted_scenes
            .iter()
            .filter(|s| !matches!(s.outcome, Outcome::Known(_)) && s.has_known_gate())
            .count();

        let startup = match (report.device_seconds, report.startup_seconds) {
            (Some(d), Some(s)) => Some(StartupVm {
                device: format!("{d:.2}s"),
                kernels: format!("{s:.2}s"),
            }),
            _ => None,
        };
        let mask_union = report.mask_union.as_ref().map(|u| MaskUnionVm {
            cls: outcome_class(u),
            label: outcome_label(u),
            detail: match u {
                Outcome::Failed(why) | Outcome::Ignored(why) | Outcome::Known(why) => {
                    Some(why.clone())
                }
                Outcome::Ok => None,
            },
        });

        let scenes = sorted_scenes
            .iter()
            .map(|s| SceneVm::from_scene(s))
            .collect();
        let shots = sorted_shots.iter().map(|s| ShotVm::from_shot(s)).collect();
        let coverage = CoverageVm::from_report(report, &sorted_scenes);

        Self {
            style_css: STYLE_CSS,
            report_js: REPORT_JS,
            rev: report.rev.clone(),
            playlist: report.playlist.clone(),
            source: if report.local { "local" } else { "pinned" },
            frames: report.frames,
            warmup: report.warmup,
            specialize: report.specialize,
            startup,
            mask_union,
            compared_with: report.compared_with.as_ref().map(|c| {
                let modes = || report.scenes.iter().filter_map(|s| s.real_time.as_ref());
                ComparedVm {
                    error: c.as_ref().err().cloned(),
                    measured: modes()
                        .filter(|m| matches!(m.single_frame, Some(Ok(_))))
                        .count(),
                    compared: modes().filter(|m| matches!(m.earlier, Some(Ok(_)))).count(),
                }
            }),
            total_cards: sorted_scenes.len() + sorted_shots.len(),
            total_failed,
            total_unassessed,
            total_known,
            total_passed,
            scenes,
            shots,
            coverage,
        }
    }
}

impl SceneVm {
    fn from_scene(scene: &SceneReport) -> Self {
        let modes = [scene.reference.as_ref(), scene.real_time.as_ref()]
            .into_iter()
            .flatten()
            .map(ModeVm::from_mode)
            .collect();
        Self {
            anchor: scene_anchor(&scene.path),
            cls: outcome_class(&scene.outcome),
            label: outcome_label(&scene.outcome),
            name: scene.name.clone(),
            doc: scene.doc.clone(),
            extent: scene.extent.map(|[w, h]| format!("{w}×{h}")),
            cook: scene.cook_seconds.map(|c| format!("{c:.3}s")),
            tags: scene.tags.clone(),
            provisional_fail: scene.has_provisional_fail(),
            has_known: scene.has_known_gate(),
            oracle: scene.oracle.as_ref().map(OracleVm::from_oracle),
            error: scene.error.clone(),
            modes,
        }
    }
}

impl OracleVm {
    fn from_oracle(oracle: &OracleAgreement) -> Self {
        match oracle {
            OracleAgreement::ClosedForm { radiance } => Self {
                text: format!("closed form (radiance {radiance:.4} cd/m²)"),
                ambiguous: false,
            },
            OracleAgreement::SingleOracle {
                oracle,
                provisional,
                replicas,
                max_region_noise,
            } => {
                let mut parts = vec![oracle.clone()];
                if *provisional {
                    parts.push("provisional (single oracle)".into());
                }
                if let Some(n) = replicas {
                    parts.push(format!("{n} replicas"));
                }
                if let Some(r) = max_region_noise {
                    parts.push(format!("max replica region noise ±{:.2}%", r * 100.0));
                }
                Self {
                    text: parts.join(" · "),
                    ambiguous: false,
                }
            }
            OracleAgreement::MultiOracle {
                oracles,
                flip_p99,
                max_region_diff,
                ambiguous,
            } => Self {
                text: format!(
                    "{} · inter-oracle FLIP p99 {flip_p99:.4}, max region diff {:.2}%",
                    oracles.join(" vs "),
                    max_region_diff * 100.0
                ),
                ambiguous: *ambiguous,
            },
        }
    }
}

impl ModeVm {
    fn from_mode(mode: &ModeReport) -> Self {
        let mut stats = Vec::new();
        if let Some(ms) = mode.ms_per_frame {
            stats.push(format!("{ms:.2} ms/frame"));
        }
        if let Some(settle) = mode.settle_frames {
            stats.push(format!("settle {settle} frames"));
        }

        let thresholds = format!(
            "FLIP p99 ≤ {:.3} · region ≤ {:.1}% · ΔE ≤ {:.2}",
            mode.thresholds.flip_p99,
            mode.thresholds.region_tolerance * 100.0,
            mode.thresholds.delta_e
        );

        let flip = mode.measured.as_ref().map(|m| FlipVm {
            p99: fmt_flip(&m.flip),
            floor: format!("{:.4}", m.flip.floor),
            floor_high: format!("{:.4}", m.flip.floor_high),
            mean: format!("{:.4}", m.flip_mean),
        });
        let worst_region = mode.measured.as_ref().map_or_else(String::new, |m| {
            m.regions
                .iter()
                .max_by(|a, b| a.judged().total_cmp(&b.judged()))
                .map_or_else(
                    || "none".into(),
                    |g| {
                        format!(
                            "{} {} (±{:.2}% noise)",
                            g.name,
                            fmt_gate(g),
                            g.noise * 100.0
                        )
                    },
                )
        });
        let worst_color = mode.measured.as_ref().and_then(|m| {
            m.colors
                .iter()
                .max_by(|a, b| a.error.total_cmp(&b.error))
                .map(|c| WorstColorVm {
                    name: c.name.clone(),
                    error: format!("{:.3}", c.error),
                    noise: format!("{:.3}", c.noise),
                })
        });
        let mask = mode.path_mask.map(|m| {
            let names = bit_names(m);
            MaskVm {
                hex: format!("{m:#018x}"),
                bits: if names.is_empty() {
                    "none".into()
                } else {
                    names.join(", ")
                },
            }
        });

        let flipbook = mode.images.as_ref().and_then(|imgs| {
            let (ref_src, orr_src) = (imgs.reference.as_ref()?, imgs.orr.as_ref()?);
            let grid = mode
                .measured
                .as_ref()
                .and_then(|m| build_overlay_grid(m, mode.thresholds));
            Some(FlipbookVm {
                ref_src: ref_src.clone(),
                orr_src: orr_src.clone(),
                grid,
            })
        });

        let regions = mode
            .measured
            .as_ref()
            .map(|m| build_regions(m, mode.thresholds));
        let single_frame = match &mode.single_frame {
            Some(Ok(now)) => Some(build_single_frame(now, mode.earlier.as_ref())),
            _ => None,
        };
        let single_frame_error = match &mode.single_frame {
            Some(Err(why)) => Some(why.clone()),
            _ => None,
        };

        let strip = mode.images.as_ref().map_or_else(Vec::new, |imgs| {
            [
                (mode.reference_label.as_str(), &imgs.reference),
                (mode.candidate_label.as_str(), &imgs.orr),
                ("16× diff", &imgs.diff_16x),
                ("HDR-FLIP", &imgs.flip_heatmap),
            ]
            .into_iter()
            .filter_map(|(caption, src)| {
                src.as_ref().map(|s| StripImageVm {
                    src: s.clone(),
                    caption: caption.to_owned(),
                })
            })
            .collect()
        });

        Self {
            cls: verdict_class(&mode.verdict),
            verdict_label: verdict_label(&mode.verdict),
            label: mode.label.clone(),
            ref_label: mode.reference_label.clone(),
            cand_label: mode.candidate_label.clone(),
            provisional_fail: mode.provisional && matches!(mode.verdict, Verdict::Fail(_)),
            stats: stats.join(" · "),
            summary: summarize_mode_verdict(&mode.verdict, mode.measured.as_ref(), mode.thresholds),
            thresholds,
            override_reason: mode.override_reason.clone(),
            known: mode.known.as_ref().map(|k| {
                let reason = k.reason.split_whitespace().collect::<Vec<_>>().join(" ");
                if k.stale {
                    format!(
                        "A known difference for this scene was measured against other reference \
                         renders ({}), so its gates are judged as any other's: {reason}",
                        k.renderer
                    )
                } else {
                    format!("Measured against {}: {reason}", k.renderer)
                }
            }),
            flip,
            worst_region,
            worst_color,
            mask,
            flipbook,
            regions,
            single_frame,
            single_frame_error,
            strip,
        }
    }
}

/// Which way a figure moved from `then` to `now`, lower being better: `same` within
/// [`CHANGE_SIGMAS`] of `noise`, the standard error of the difference, and a further `allowed`.
fn moved(now: f64, then: f64, noise: f64, allowed: f64) -> &'static str {
    if (now - then).abs() <= CHANGE_SIGMAS * noise + allowed {
        "same"
    } else if now < then {
        "better"
    } else {
        "worse"
    }
}

/// Standard errors a single-frame figure must move to count as changed: one unchanged tile in
/// about 370 does by chance.
const CHANGE_SIGMAS: f64 = 3.0;

/// The change from `then` to `now` as a signed percentage of `then`. A tile can be black in both
/// modes, which leaves nothing to take a percentage of.
fn percent_change(now: f64, then: f64) -> String {
    if then == 0.0 {
        return if now == 0.0 { "±0%" } else { "from 0" }.into();
    }
    format!("{:+.1}%", (now / then - 1.0) * 100.0)
}

/// The class of a change between two figures, judged on their mean squares, which noise can
/// leave under zero where their RMS can't follow. A change within real time's rounding to half
/// floats, which a slightly different exposure moves, isn't one.
fn moved_figure(now: &Figure, then: &Figure) -> &'static str {
    let noise = now.noise.hypot(then.noise);
    moved(
        now.mean_square,
        then.mean_square,
        noise,
        now.rounding.max(then.rounding),
    )
}

fn build_single_frame(now: &SingleFrame, earlier: Option<&Result<Then, String>>) -> SingleFrameVm {
    let w = &now.whole;
    let whole = format!(
        "RMS {:.2}% (reference mean's own {:.2}%) · {:.2} ms/frame · efficiency {:.4}",
        w.rms * 100.0,
        w.reference_rms * 100.0,
        now.ms_per_frame,
        w.efficiency
    );
    let then = earlier.and_then(|e| e.as_ref().ok());
    let change = then.map(|then| {
        let (t, ms) = (&then.figures.whole, then.figures.ms_per_frame);
        let time = if then.same_gpu {
            format!(
                "{ms:.2} → {:.2} ms/frame ({}) · efficiency {:.4} → {:.4} ({})",
                now.ms_per_frame,
                percent_change(now.ms_per_frame, ms),
                t.efficiency,
                w.efficiency,
                percent_change(w.efficiency, t.efficiency)
            )
        } else {
            "frame time from another GPU or driver".into()
        };
        ChangeVm {
            cls: moved_figure(w, t),
            text: format!(
                "{}: RMS {:.2}% → {:.2}% ({}) · {time}",
                then.rev,
                t.rms * 100.0,
                w.rms * 100.0,
                percent_change(w.rms, t.rms),
            ),
        }
    });
    let coords: Vec<Option<(usize, usize)>> = now
        .tiles
        .iter()
        .map(|t| parse_tile_coord(&t.name))
        .collect();
    let cols = coords
        .iter()
        .flatten()
        .map(|c| c.0)
        .max()
        .map_or(0, |x| x + 1);
    let rows = coords
        .iter()
        .flatten()
        .map(|c| c.1)
        .max()
        .map_or(0, |y| y + 1);
    let largest = now.tiles.iter().map(|t| t.figure.rms).fold(0.0, f64::max);
    let figures = |f: &Figure| {
        format!(
            "RMS {:.2}%, mean square {:.3e} ± {:.1e} with half-float rounding up to {:.1e}, \
             reference mean's own RMS {:.2}%",
            f.rms * 100.0,
            f.mean_square,
            f.noise,
            f.rounding,
            f.reference_rms * 100.0
        )
    };
    let mut by_coord: HashMap<(usize, usize), TileCellVm> = now
        .tiles
        .iter()
        .zip(coords)
        .enumerate()
        .filter_map(|(i, (tile, at))| Some((i, tile, at?)))
        .map(|(i, tile, at)| {
            let f = &tile.figure;
            let coord = Some(format!("{},{}", at.0, at.1));
            // The earlier run measured the same tiles in the same order.
            let cell = match then.map(|t| &t.figures.tiles[i].figure) {
                Some(t) => {
                    let cls = moved_figure(f, t);
                    // Halving or doubling the error saturates the color; a change from 0 does.
                    let ratio = if t.rms > 0.0 { f.rms / t.rms } else { 2.0 };
                    // At least a tint, so that a change outside the noise never reads as plain.
                    let alpha = (ratio.log2().abs().min(1.0) * 0.78).max(0.2) as f32;
                    let bg = match cls {
                        "better" => format!("rgba(63, 185, 80, {alpha:.2})"),
                        "worse" => format!("rgba(220, 68, 55, {alpha:.2})"),
                        _ => String::new(),
                    };
                    TileCellVm {
                        cls,
                        coord,
                        bg,
                        title: format!("{}: now {}; then {}", tile.name, figures(f), figures(t)),
                        text: percent_change(f.rms, t.rms),
                    }
                }
                None => {
                    let alpha = if largest > 0.0 {
                        (f.rms / largest * 0.78) as f32
                    } else {
                        0.0
                    };
                    TileCellVm {
                        cls: "",
                        coord,
                        bg: format!("rgba(140, 120, 220, {alpha:.2})"),
                        title: format!("{}: {}", tile.name, figures(f)),
                        text: format!("{:.1}%", f.rms * 100.0),
                    }
                }
            };
            (at, cell)
        })
        .collect();
    // Row by row, with a blank where the grid has no tile.
    let cells = (0..rows)
        .flat_map(|y| (0..cols).map(move |x| (x, y)))
        .map(|at| {
            by_coord.remove(&at).unwrap_or_else(|| TileCellVm {
                cls: "empty",
                coord: None,
                bg: String::new(),
                title: String::new(),
                text: "—".into(),
            })
        })
        .collect();
    SingleFrameVm {
        frames: now.frames,
        whole,
        change,
        not_compared: earlier.and_then(|e| e.as_ref().err().cloned()),
        cols,
        rows,
        cells,
    }
}

fn build_overlay_grid(measured: &Measured, thresholds: Thresholds) -> Option<OverlayGridVm> {
    let tiles: Vec<((usize, usize), &Gate)> = measured
        .regions
        .iter()
        .filter_map(|g| parse_tile_coord(&g.name).map(|c| (c, g)))
        .collect();
    if tiles.is_empty() {
        return None;
    }
    let cols = tiles.iter().map(|((x, _), _)| *x).max().unwrap_or(0) + 1;
    let rows = tiles.iter().map(|((_, y), _)| *y).max().unwrap_or(0) + 1;
    let mut flagged = Vec::new();
    for ((x, y), g) in tiles {
        let st = g.state(thresholds.region_tolerance);
        if st == GateState::Pass {
            continue;
        }
        flagged.push(OverlayTileVm {
            cls: gate_state_class(st),
            x,
            y,
        });
    }
    Some(OverlayGridVm {
        cols,
        rows,
        show_by_default: !flagged.is_empty(),
        flagged,
    })
}

fn build_regions(measured: &Measured, thresholds: Thresholds) -> RegionsVm {
    let mut authored = Vec::new();
    let mut raw_tiles: Vec<((usize, usize), &Gate)> = Vec::new();
    for g in &measured.regions {
        if let Some(coord) = parse_tile_coord(&g.name) {
            raw_tiles.push((coord, g));
        } else {
            let st = g.state(thresholds.region_tolerance);
            authored.push(GateRowVm {
                cls: gate_state_class(st),
                coord: None,
                name: g.name.clone(),
                value: fmt_gate(g),
                noise: format!("±{:.2}%", g.noise * 100.0),
                status: gate_state_label(st),
            });
        }
    }

    let colors = measured
        .colors
        .iter()
        .map(|g| {
            let st = g.state(thresholds.delta_e);
            GateRowVm {
                cls: gate_state_class(st),
                coord: None,
                name: g.name.clone(),
                value: format!("{:.3}", g.error),
                noise: format!("{:.3}", g.noise),
                status: gate_state_label(st),
            }
        })
        .collect();

    let tiles = if raw_tiles.is_empty() {
        None
    } else {
        let cols = raw_tiles.iter().map(|((x, _), _)| *x).max().unwrap_or(0) + 1;
        let rows = raw_tiles.iter().map(|((_, y), _)| *y).max().unwrap_or(0) + 1;
        let by_coord: HashMap<(usize, usize), &Gate> = raw_tiles.iter().copied().collect();
        let mut cells = Vec::with_capacity(cols * rows);
        for y in 0..rows {
            for x in 0..cols {
                if let Some(g) = by_coord.get(&(x, y)) {
                    let st = g.state(thresholds.region_tolerance);
                    // A known tile shades by how far it strays from its figure.
                    let signed = g.judged_signed();
                    let alpha = ((signed.abs() / (thresholds.region_tolerance * 4.0))
                        .clamp(0.0, 1.0)
                        * 0.78) as f32;
                    let bg = if signed >= 0.0 {
                        format!("rgba(220, 68, 55, {alpha:.2})")
                    } else {
                        format!("rgba(66, 133, 244, {alpha:.2})")
                    };
                    cells.push(TileCellVm {
                        cls: gate_state_class(st),
                        coord: Some(format!("{x},{y}")),
                        bg,
                        title: format!(
                            "{}: {}, noise ±{:.2}%, limit ±{:.1}% ({})",
                            g.name,
                            fmt_gate(g),
                            g.noise * 100.0,
                            thresholds.region_tolerance * 100.0,
                            gate_state_label(st)
                        ),
                        text: format!("{:+.1}%", g.bias.unwrap_or(g.error) * 100.0),
                    });
                } else {
                    cells.push(TileCellVm {
                        cls: "empty",
                        coord: None,
                        bg: String::new(),
                        title: String::new(),
                        text: "—".into(),
                    });
                }
            }
        }
        let mut ranked: Vec<&Gate> = raw_tiles.iter().map(|(_, g)| *g).collect();
        ranked.sort_by(|a, b| b.judged().total_cmp(&a.judged()));
        let state = |g: &Gate| g.state(thresholds.region_tolerance);
        // The worst failing and underpowered tiles, then every known one.
        let mut flagged: Vec<&Gate> = ranked
            .iter()
            .copied()
            .filter(|g| matches!(state(g), GateState::Fail | GateState::Underpowered))
            .take(12)
            .collect();
        flagged.extend(ranked.iter().filter(|g| state(g) == GateState::Known));
        let (table_heading, shown) = if flagged.is_empty() {
            ("Largest tile differences", &ranked[..ranked.len().min(6)])
        } else {
            ("Worst failing, underpowered or known tiles", &flagged[..])
        };
        let notable = shown
            .iter()
            .map(|g| {
                let st = g.state(thresholds.region_tolerance);
                GateRowVm {
                    cls: gate_state_class(st),
                    coord: parse_tile_coord(&g.name).map(|(x, y)| format!("{x},{y}")),
                    name: g.name.clone(),
                    value: fmt_gate(g),
                    noise: format!("±{:.2}%", g.judged_with_noise().1 * 100.0),
                    status: gate_state_label(st),
                }
            })
            .collect();
        Some(TilesVm {
            cols,
            rows,
            cells,
            table_heading,
            notable,
        })
    };

    RegionsVm {
        delta_e_limit: format!("{:.2}", thresholds.delta_e),
        region_limit: format!("{:.1}%", thresholds.region_tolerance * 100.0),
        colors,
        authored,
        tiles,
    }
}

impl ShotVm {
    fn from_shot(shot: &ShotReport) -> Self {
        let sr = &shot.step_response;
        Self {
            slug: scene_slug(&shot.id),
            cls: outcome_class(&shot.outcome),
            label: outcome_label(&shot.outcome),
            id: shot.id.clone(),
            name: shot.name.clone(),
            event: shot.event.clone(),
            control_arm: shot.control_arm.clone(),
            preset: shot.preset.clone(),
            reason: match &shot.outcome {
                Outcome::Failed(why) | Outcome::Ignored(why) | Outcome::Known(why) => {
                    Some(why.clone())
                }
                Outcome::Ok => None,
            },
            event_frame: sr.event_frame,
            lag_median: sr
                .lag_median
                .map_or_else(|| "—".into(), |v| format!("{v} frames")),
            lag_p90: sr
                .lag_p90
                .map_or_else(|| "—".into(), |v| format!("{v} frames")),
            overshoot: sr.overshoot.map(|v| format!("{v:.3}")),
            ghosting: sr.ghosting.map(|v| format!("{v:.3}")),
            chart: build_step_chart(sr),
            ratios: shot
                .ratios
                .iter()
                .map(|r| ShotRatioVm {
                    cls: if r.passed { "pass" } else { "fail" },
                    name: r.name.clone(),
                    phase: r.phase.clone(),
                    to_control: r
                        .to_control
                        .map_or_else(|| "—".into(), |v| format!("{v:.3}×")),
                    to_reference: r
                        .to_reference
                        .map_or_else(|| "—".into(), |v| format!("{v:.4}")),
                    threshold: r
                        .threshold
                        .map_or_else(|| "—".into(), |v| format!("≤ {v:.3}")),
                    status: if r.passed { "pass" } else { "fail" },
                })
                .collect(),
        }
    }
}

fn build_step_chart(sr: &StepResponse) -> Option<StepChartVm> {
    if sr.samples.is_empty() {
        return None;
    }
    const W: f64 = 640.0;
    const H: f64 = 180.0;
    const PAD_L: f64 = 44.0;
    const PAD_R: f64 = 16.0;
    const PAD_T: f64 = 16.0;
    const PAD_B: f64 = 26.0;

    let min_f = sr.samples.iter().map(|s| s.frame).min().unwrap_or(0);
    let max_f = sr
        .samples
        .iter()
        .map(|s| s.frame)
        .max()
        .unwrap_or(min_f + 1)
        .max(min_f + 1);
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for s in &sr.samples {
        for v in [s.shipping, s.control, s.reference] {
            if v.is_finite() {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        return None;
    }
    if (max_v - min_v).abs() < 1e-9 {
        max_v = min_v + 1.0;
    }
    let plot_w = W - PAD_L - PAD_R;
    let plot_h = H - PAD_T - PAD_B;
    let x_of = |frame: u32| -> f64 {
        PAD_L + f64::from(frame.saturating_sub(min_f)) / f64::from(max_f - min_f) * plot_w
    };
    let y_of = |v: f64| -> f64 { PAD_T + (1.0 - (v - min_v) / (max_v - min_v)) * plot_h };
    let poly = |pick: fn(&StepSample) -> f64| -> String {
        sr.samples
            .iter()
            .filter_map(|s| {
                let v = pick(s);
                v.is_finite()
                    .then(|| format!("{:.1},{:.1}", x_of(s.frame), y_of(v)))
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let event_x = (sr.event_frame >= min_f && sr.event_frame <= max_f)
        .then(|| format!("{:.1}", x_of(sr.event_frame)));

    Some(StepChartVm {
        w: format!("{W:.0}"),
        h: format!("{H:.0}"),
        pad_l: format!("{PAD_L:.0}"),
        pad_t: format!("{PAD_T:.0}"),
        plot_w: format!("{plot_w:.0}"),
        plot_h: format!("{plot_h:.0}"),
        plot_bottom: format!("{:.1}", PAD_T + plot_h),
        event_x,
        max_y: format!("{:.1}", PAD_T + 8.0),
        max_x: format!("{:.1}", W - PAD_R),
        label_y: format!("{:.1}", H - 6.0),
        min_v: format!("{min_v:.2}"),
        max_v: format!("{max_v:.2}"),
        min_f,
        max_f,
        shipping_pts: poly(|s| s.shipping),
        control_pts: poly(|s| s.control),
        reference_pts: poly(|s| s.reference),
    })
}

impl CoverageVm {
    fn from_report(report: &RunReport, scenes: &[&SceneReport]) -> Self {
        let by_path: HashMap<&str, &SceneReport> =
            scenes.iter().map(|s| (s.path.as_str(), *s)).collect();

        let covered_fields = report
            .coverage
            .iter()
            .filter(|(_, c)| !matches!(c, Cover::Uncovered(_)))
            .count();
        let uncovered_fields = report.coverage.len() - covered_fields;

        let mut grouped: BTreeMap<&str, Vec<(&str, Cover)>> = BTreeMap::new();
        for (entry, cover) in &report.coverage {
            let (ty, field) = entry.rsplit_once('.').unwrap_or(("", entry.as_str()));
            grouped.entry(ty).or_default().push((field, *cover));
        }

        let groups = grouped
            .into_iter()
            .map(|(ty, entries)| {
                let rows = entries
                    .into_iter()
                    .map(|(field, cover)| match cover {
                        Cover::Every => {
                            let chips: Vec<SceneChipVm> =
                                scenes.iter().map(|s| chip_of(s)).collect();
                            let cls = match scenes.iter().map(|s| outcome_rank(&s.outcome)).min() {
                                Some(0) => "fail",
                                Some(1) | None => "unassessed",
                                Some(_) => "pass",
                            };
                            let note = chips.is_empty().then(|| "no scenes in run".into());
                            CoverageRowVm {
                                cls,
                                field: field.to_owned(),
                                status: "every scene",
                                chips,
                                note,
                            }
                        }
                        Cover::By(paths) => {
                            let mut worst = 2u8;
                            let mut ran_any = false;
                            let mut chips = Vec::with_capacity(paths.len());
                            for path in paths {
                                if let Some(s) = by_path.get(path) {
                                    ran_any = true;
                                    worst = worst.min(outcome_rank(&s.outcome));
                                    chips.push(chip_of(s));
                                } else {
                                    chips.push(SceneChipVm {
                                        cls: "not-run",
                                        anchor: None,
                                        path: (*path).to_owned(),
                                        verdict: "",
                                    });
                                }
                            }
                            let cls = if !ran_any {
                                "unassessed"
                            } else if worst == 0 {
                                "fail"
                            } else if worst == 1 {
                                "unassessed"
                            } else {
                                "pass"
                            };
                            CoverageRowVm {
                                cls,
                                field: field.to_owned(),
                                status: "covered",
                                chips,
                                note: None,
                            }
                        }
                        Cover::Uncovered(reason) => CoverageRowVm {
                            cls: "uncovered",
                            field: field.to_owned(),
                            status: "uncovered",
                            chips: Vec::new(),
                            note: Some(reason.to_owned()),
                        },
                    })
                    .collect();
                CoverageGroupVm {
                    ty: ty.to_owned(),
                    rows,
                }
            })
            .collect();

        let mut covered_bits = 0usize;
        let mut exempt_bits = 0usize;
        let mut missing_bits = 0usize;
        let bits = report
            .mask_bits
            .iter()
            .map(|bit| {
                let hit: Vec<&SceneReport> = scenes
                    .iter()
                    .copied()
                    .filter(|s| s.combined_mask().is_some_and(|m| m & bit.mask != 0))
                    .collect();
                if !hit.is_empty() {
                    covered_bits += 1;
                    let worst = hit
                        .iter()
                        .map(|s| outcome_rank(&s.outcome))
                        .min()
                        .unwrap_or(2);
                    let cls = match worst {
                        0 => "fail",
                        1 => "unassessed",
                        _ => "pass",
                    };
                    GateBitRowVm {
                        cls,
                        name: bit.name.to_owned(),
                        status: "covered",
                        chips: hit.into_iter().map(chip_of).collect(),
                        note: None,
                    }
                } else if let Some(why) = bit.exempt {
                    exempt_bits += 1;
                    GateBitRowVm {
                        cls: "uncovered",
                        name: bit.name.to_owned(),
                        status: "exempt",
                        chips: Vec::new(),
                        note: Some(why.to_owned()),
                    }
                } else {
                    missing_bits += 1;
                    GateBitRowVm {
                        cls: "fail",
                        name: bit.name.to_owned(),
                        status: "missing",
                        chips: Vec::new(),
                        note: Some("no scene in this run sets this bit".into()),
                    }
                }
            })
            .collect();

        Self {
            covered_fields,
            uncovered_fields,
            groups,
            covered_bits,
            exempt_bits,
            missing_bits,
            bits,
        }
    }
}

fn chip_of(s: &SceneReport) -> SceneChipVm {
    SceneChipVm {
        cls: outcome_class(&s.outcome),
        anchor: Some(scene_anchor(&s.path)),
        path: s.path.clone(),
        verdict: outcome_label(&s.outcome),
    }
}

fn outcome_rank(outcome: &Outcome) -> u8 {
    match outcome {
        Outcome::Failed(_) => 0,
        Outcome::Ignored(_) => 1,
        Outcome::Known(_) => 2,
        Outcome::Ok => 3,
    }
}

fn outcome_class(outcome: &Outcome) -> &'static str {
    match outcome {
        Outcome::Failed(_) => "fail",
        Outcome::Ignored(_) => "unassessed",
        Outcome::Known(_) => "known",
        Outcome::Ok => "pass",
    }
}

fn outcome_label(outcome: &Outcome) -> &'static str {
    match outcome {
        Outcome::Failed(_) => "FAIL",
        Outcome::Ignored(_) => "NOT ASSESSED",
        Outcome::Known(_) => "KNOWN",
        Outcome::Ok => "PASS",
    }
}

fn verdict_class(verdict: &Verdict) -> &'static str {
    match verdict {
        Verdict::Fail(_) => "fail",
        Verdict::NotAssessed(_) => "unassessed",
        Verdict::Known(_) => "known",
        Verdict::Pass => "pass",
    }
}

fn verdict_label(verdict: &Verdict) -> &'static str {
    match verdict {
        Verdict::Fail(_) => "FAIL",
        Verdict::NotAssessed(_) => "NOT ASSESSED",
        Verdict::Known(_) => "KNOWN",
        Verdict::Pass => "PASS",
    }
}

fn gate_state_class(s: GateState) -> &'static str {
    match s {
        GateState::Fail => "fail",
        GateState::Underpowered => "unassessed",
        GateState::Known => "known",
        GateState::Pass => "pass",
    }
}

fn gate_state_label(s: GateState) -> &'static str {
    match s {
        GateState::Fail => "fail",
        GateState::Underpowered => "underpowered",
        GateState::Known => "known",
        GateState::Pass => "pass",
    }
}

fn fmt_pct(bias: Option<f64>, error: f64) -> String {
    match bias {
        Some(b) => format!("{:+.2}%", b * 100.0),
        None => format!("{:.2}%", error * 100.0),
    }
}

/// A region gate's error, and the figure a known difference expects of it, if one does.
fn fmt_gate(g: &Gate) -> String {
    match (g.expected, g.channels) {
        (Some(x), Some(c)) => format!(
            "{} (known {})",
            fmt_channels(c.map(|c| c.bias)),
            fmt_channels(x)
        ),
        _ => fmt_pct(g.bias, g.error),
    }
}

/// Three channels' signed shares, as percentages.
fn fmt_channels(x: [f64; 3]) -> String {
    format!(
        "{:+.2}/{:+.2}/{:+.2}%",
        x[0] * 100.0,
        x[1] * 100.0,
        x[2] * 100.0
    )
}

/// HDR-FLIP's p99, and the figure a known difference expects of it, if one does.
fn fmt_flip(f: &FlipGate) -> String {
    match f.expected {
        Some(x) => format!("{:.4} (known {x:.4})", f.error),
        None => format!("{:.4}", f.error),
    }
}

fn parse_tile_coord(name: &str) -> Option<(usize, usize)> {
    let rest = name.strip_prefix("tile ")?;
    let (x, y) = rest.split_once(',')?;
    Some((x.parse().ok()?, y.parse().ok()?))
}

/// One-line summary of what failed or was underpowered, instead of dumping every tile into a
/// wall of text. Falls back to the verdict's raw reason when no structured measurement exists.
fn summarize_mode_verdict(
    verdict: &Verdict,
    measured: Option<&Measured>,
    thresholds: Thresholds,
) -> Option<String> {
    let raw = match verdict {
        Verdict::Pass => return None,
        Verdict::Known(why) => return Some(why.clone()),
        Verdict::Fail(why) | Verdict::NotAssessed(why) => why,
    };
    let Some(m) = measured else {
        return Some(raw.clone());
    };

    let mut failed_parts = Vec::new();
    let mut noisy_parts = Vec::new();

    match m.flip.state(thresholds.flip_p99) {
        GateState::Fail => failed_parts.push(format!(
            "HDR-FLIP p99 {} (limit {}, fails past {:.4} at noise floor {:.4})",
            fmt_flip(&m.flip),
            thresholds.flip_p99,
            m.flip.bound(thresholds.flip_p99),
            m.flip.floor
        )),
        GateState::Underpowered => noisy_parts.push(format!(
            "HDR-FLIP p99 {} over limit {} but within {:.4} (noise floor {:.4})",
            fmt_flip(&m.flip),
            thresholds.flip_p99,
            m.flip.bound(thresholds.flip_p99),
            m.flip.floor
        )),
        GateState::Pass | GateState::Known => {}
    }

    let mut fail_colors = Vec::new();
    let mut noisy_colors = 0usize;
    for g in &m.colors {
        match g.state(thresholds.delta_e) {
            GateState::Fail => fail_colors.push(format!("{} (ΔE {:.2})", g.name, g.error)),
            GateState::Underpowered => noisy_colors += 1,
            GateState::Pass | GateState::Known => {}
        }
    }
    if !fail_colors.is_empty() {
        let shown = fail_colors[..fail_colors.len().min(3)].join(", ");
        if fail_colors.len() > 3 {
            failed_parts.push(format!(
                "{} color patches ({shown}, +{} more)",
                fail_colors.len(),
                fail_colors.len() - 3
            ));
        } else {
            failed_parts.push(format!("color {shown}"));
        }
    }
    if noisy_colors > 0 {
        noisy_parts.push(format!(
            "{noisy_colors} color {}",
            if noisy_colors == 1 {
                "patch"
            } else {
                "patches"
            }
        ));
    }

    let mut fail_authored = Vec::new();
    let mut noisy_authored = 0usize;
    let mut total_tiles = 0usize;
    let mut fail_tiles = 0usize;
    let mut noisy_tiles = 0usize;
    let mut known_tiles = 0usize;
    let mut worst_fail_tile: Option<&Gate> = None;
    for g in &m.regions {
        let st = g.state(thresholds.region_tolerance);
        if parse_tile_coord(&g.name).is_some() {
            total_tiles += 1;
            match st {
                GateState::Fail => {
                    fail_tiles += 1;
                    if worst_fail_tile.is_none_or(|w| g.judged() > w.judged()) {
                        worst_fail_tile = Some(g);
                    }
                }
                GateState::Underpowered => noisy_tiles += 1,
                GateState::Known => known_tiles += 1,
                GateState::Pass => {}
            }
        } else {
            match st {
                GateState::Fail => {
                    fail_authored.push(format!("{} ({})", g.name, fmt_gate(g)));
                }
                GateState::Underpowered => noisy_authored += 1,
                GateState::Pass | GateState::Known => {}
            }
        }
    }
    if !fail_authored.is_empty() {
        failed_parts.push(fail_authored.join(", "));
    }
    if noisy_authored > 0 {
        noisy_parts.push(format!(
            "{noisy_authored} authored {}",
            if noisy_authored == 1 {
                "region"
            } else {
                "regions"
            }
        ));
    }
    if fail_tiles > 0 {
        let worst = worst_fail_tile.map_or_else(String::new, |w| {
            format!(
                "; worst {}: {} vs ±{:.1}% limit",
                w.name,
                fmt_gate(w),
                thresholds.region_tolerance * 100.0
            )
        });
        let known = if known_tiles > 0 {
            format!(", {known_tiles} known")
        } else {
            String::new()
        };
        failed_parts.push(format!(
            "{fail_tiles}/{total_tiles} {} failed{known}{worst}",
            if fail_tiles == 1 { "tile" } else { "tiles" }
        ));
    }
    if noisy_tiles > 0 {
        noisy_parts.push(format!(
            "{noisy_tiles} {}",
            if noisy_tiles == 1 { "tile" } else { "tiles" }
        ));
    }

    let mut chunks = Vec::new();
    if !failed_parts.is_empty() {
        chunks.push(format!("Failed: {}", failed_parts.join(" · ")));
    }
    if !noisy_parts.is_empty() {
        chunks.push(format!("Underpowered: {}", noisy_parts.join(", ")));
    }
    if chunks.is_empty() {
        Some(raw.clone())
    } else {
        Some(chunks.join(" — "))
    }
}
