//! The render suite's static HTML report, written to `target/orr-reports/render-<rev>/` or the
//! folder [`run_report_dir`] names for the run.
//!
//! A sidebar lists every scene and shot by status, failures first, with filters; the main area
//! shows one at a time. A scene has a tab per comparison (orr reference against its oracle, real
//! time against it, and real time against orr reference), laid out for finding what is wrong: its failing and underpowered gates
//! worst first, the image with orr, the reference, a 16x amplified difference and the HDR-FLIP
//! heatmap under overlays of region-mean differences, real time's single-frame error (and its
//! change from an earlier run where one is given) and the named regions, and an inspector that
//! zooms each view into the region a problem or a click picks. Every gate, timing, oracle
//! agreement and the predicted mask stay folded. Shots show their ratios to the control arm and
//! reference and their step response. The coverage page covers every cooked scene type, field and
//! kernel gate bit with its scenes and verdicts. `results.json` beside the page holds the same
//! verdicts as data ([`render_results`]).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use minijinja::value::Serde;
use minijinja::{AutoEscape, Environment, UndefinedBehavior};
use orr_color::{RgbPrimaries, luminance, srgb8_encode};
use orr_math::{DMat3, DVec3};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::compare::Then;
use super::coverage::Cover;
use super::gates::{FlipGate, Gate, GateState, Measured, Patch, Region, Thresholds, Verdict};
use super::image::Image;
use super::masks::{GateBit, bit_names};
use super::run::{Outcome, RunKind};
use super::single_frame::{Figure, SingleFrame};
use crate::libtest::Args;

mod results;

pub use results::{problem_lines, render_results};
pub use test_util::dirs::git_rev;

const INDEX_HTML: &str = include_str!("index.html");
const STYLE_CSS: &str = include_str!("style.css");
const REPORT_JS: &str = include_str!("report.js");

/// The lowercase hex sha256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Where reports go: `target/orr-reports/`, or [`test_util::dirs::outputs`]' place for them.
pub fn report_dir() -> PathBuf {
    test_util::dirs::outputs("orr-reports")
}

/// The longest report folder name [`run_report_dir`] gives, which keeps the images' paths within
/// Windows' 260 characters.
const MAX_RUN_NAME: usize = 72;

/// Where a run's report goes: `render-<rev>` under [`report_dir`], then the run's
/// kind unless it is quick, and `-local` for local playlists. A run with filters or skips ends the
/// name in as much of its filters as fits and a hash of its arguments, so that it leaves other
/// runs' reports alone.
pub fn run_report_dir(rev: &str, kind: RunKind, local: bool, args: &Args) -> PathBuf {
    let mut name = format!("render-{rev}");
    if kind != RunKind::Quick {
        name.push('-');
        name.push_str(kind.name());
    }
    if local {
        name.push_str("-local");
    }
    if !args.filters.is_empty() || !args.skips.is_empty() {
        // Each argument after its kind and before a NUL, which no argument holds, so that other
        // arguments give another folder.
        let mut raw = Vec::new();
        let skips = args.skips.iter().map(|s| (b'-', s));
        for (kind, a) in args.filters.iter().map(|f| (b'+', f)).chain(skips) {
            raw.push(kind);
            raw.extend_from_slice(a.as_bytes());
            raw.push(0);
        }
        raw.push(u8::from(args.exact));
        let hash = format!("-{}", &sha256_hex(&raw)[..8]);
        let mut picked = args
            .filters
            .iter()
            .map(|f| scene_slug(f))
            .filter(|f| !f.is_empty())
            .collect::<Vec<_>>()
            .join("-");
        picked.truncate(MAX_RUN_NAME.saturating_sub(name.len() + hash.len() + 1));
        let picked = picked.trim_end_matches(['-', '_']);
        if !picked.is_empty() {
            name.push('-');
            name.push_str(picked);
        }
        name.push_str(&hash);
    }
    report_dir().join(name)
}

/// Everything rendered into a render suite HTML report.
#[derive(Clone, Debug)]
pub struct RunReport {
    pub rev: String,
    pub kind: RunKind,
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
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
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
#[derive(Clone, Debug, Default, Serialize)]
pub struct ModeImages {
    pub reference: Option<String>,
    pub orr: Option<String>,
    pub diff_16x: Option<String>,
    pub flip_heatmap: Option<String>,
}

/// One comparison's measurements and images for a scene: a mode's against the oracle, or real
/// time's against reference mode.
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
    /// The scene's known difference, if it has one.
    pub known: Option<KnownNote>,
    pub measured: Option<Measured>,
    pub settle_frames: Option<u32>,
    pub ms_per_frame: Option<f64>,
    pub path_mask: Option<u128>,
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
}

impl KnownNote {
    /// The reason on one line, as the known differences' file wraps it.
    fn reason_line(&self) -> String {
        self.reason.split_whitespace().collect::<Vec<_>>().join(" ")
    }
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
    /// Real time against orr's own reference mode, where both rendered.
    pub real_time_vs_reference: Option<ModeReport>,
    /// The regions its gates measured, which the report draws on its image.
    pub regions: Vec<Region>,
    /// Failure or skip reason when the scene never reached mode judgment.
    pub error: Option<String>,
}

impl SceneReport {
    /// Every comparison it has.
    fn comparisons(&self) -> impl Iterator<Item = &ModeReport> {
        [
            &self.reference,
            &self.real_time,
            &self.real_time_vs_reference,
        ]
        .into_iter()
        .flatten()
    }

    /// Combined predicted path mask across reference and real-time modes.
    pub fn combined_mask(&self) -> Option<u128> {
        self.comparisons()
            .filter_map(|m| m.path_mask)
            .reduce(|a, b| a | b)
    }

    fn has_provisional_fail(&self) -> bool {
        self.comparisons()
            .any(|m| m.provisional && matches!(m.verdict, Verdict::Fail(_)))
    }

    /// Whether any gate reads known, though another gate may fail the scene.
    fn has_known_gate(&self) -> bool {
        self.comparisons().any(|m| {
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
#[derive(Clone, Debug, Serialize)]
pub struct StepSample {
    pub frame: u32,
    pub shipping: f64,
    pub control: f64,
    pub reference: f64,
}

/// Step-response summary for a temporal shot.
#[derive(Clone, Debug, Serialize)]
pub struct StepResponse {
    pub event_frame: u32,
    pub lag_median: Option<u32>,
    pub lag_p90: Option<u32>,
    pub overshoot: Option<f64>,
    /// Per motion, the event and how many frames the shipping stack's and the control's pictures
    /// trail behind it.
    pub ghosting: Vec<(String, [f64; 2])>,
    pub samples: Vec<StepSample>,
}

/// One gated ratio of the shipping temporal stack to the control arm, with the shipping stack's
/// own error against the reference where the ratio is of errors.
#[derive(Clone, Debug, Serialize)]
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

/// Writes `index.html` and `results.json` into `dir` and returns the page's path.
pub fn write_report(report: &RunReport, dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join("index.html");
    std::fs::write(&path, render_html(report)).map_err(|e| format!("{}: {e}", path.display()))?;
    let results = dir.join("results.json");
    std::fs::write(&results, render_results(report))
        .map_err(|e| format!("{}: {e}", results.display()))?;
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
    kind: &'static str,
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
    /// The worst problem of the worst mode, for the sidebar.
    headline: Option<String>,
    /// The doc's first line, and the rest, which stays folded.
    doc_lead: Option<String>,
    doc_more: Option<String>,
    extent: Option<String>,
    cook: Option<String>,
    tags: Vec<String>,
    provisional_fail: bool,
    /// Some gate reads known, though another may fail the scene.
    has_known: bool,
    /// The oracles disagree where the spec leaves the answer open.
    ambiguous: bool,
    error: Option<String>,
    modes: Vec<ModeVm>,
}

#[derive(Serialize)]
struct ModeVm {
    /// The tab's key, the same in every scene so that a chosen tab carries to the next scene.
    slug: &'static str,
    /// The sidebar's mark for the mode.
    short: &'static str,
    cls: &'static str,
    verdict_label: &'static str,
    label: String,
    provisional_fail: bool,
    /// The verdict's reason where nothing was measured; the problems say why otherwise.
    reason: Option<String>,
    /// Where another mode's failure explains this one's.
    upstream: Option<String>,
    /// Failing and underpowered gates, worst first.
    problems: Vec<ProblemVm>,
    /// The gates that pass, in one line.
    passing: Option<String>,
    override_reason: Option<String>,
    /// The scene's known difference: why its gates are judged against expected figures.
    known: Option<String>,
    /// Real time's single-frame figures, which gate nothing.
    single_frame: Vec<InfoVm>,
    viewer: Option<ViewerVm>,
    /// What the page's script draws on the image and shows in the inspector, as JSON.
    data: Option<String>,
    /// Every gate, worst first.
    gates: Vec<GateRowVm>,
    stats: String,
    oracle: Option<String>,
    mask: Option<MaskVm>,
}

#[derive(Serialize)]
struct ProblemVm {
    cls: &'static str,
    status: &'static str,
    name: String,
    value: String,
    detail: String,
    /// The region it selects on the image, or `flip` for the HDR-FLIP view.
    target: String,
}

#[derive(Serialize)]
struct InfoVm {
    cls: &'static str,
    name: String,
    value: String,
    detail: Option<String>,
}

#[derive(Serialize)]
struct MaskVm {
    hex: String,
    bits: Vec<&'static str>,
}

#[derive(Serialize)]
struct ViewerVm {
    /// The candidate first and the reference second, which space swaps.
    views: Vec<ViewVm>,
    /// The image's width / height.
    aspect: Option<String>,
}

#[derive(Serialize)]
struct ViewVm {
    label: String,
    src: String,
}

#[derive(Serialize)]
struct GateRowVm {
    cls: &'static str,
    kind: &'static str,
    name: String,
    value: String,
    noise: String,
    limit: String,
    status: &'static str,
}

/// The JSON behind a mode's overlays and inspector.
#[derive(Serialize)]
struct ModeDataVm {
    extent: [u32; 2],
    /// Every region with a rectangle: tiles, then authored and color regions.
    regions: Vec<RegionDataVm>,
    /// The region the inspector opens on where no problem names one.
    select: Option<String>,
    single_frame: Option<SingleFrameDataVm>,
}

#[derive(Serialize)]
struct RegionDataVm {
    name: String,
    kind: &'static str,
    /// `[x0, y0, x1, y1]` in pixels, half-open.
    rect: [u32; 4],
    state: &'static str,
    status: &'static str,
    value: String,
    noise: String,
    limit: String,
    /// The tile's tint on the heat map: red brighter, blue darker.
    heat: Option<String>,
    /// The tile's figure on the heat map.
    short: String,
}

#[derive(Serialize)]
struct SingleFrameDataVm {
    legend: String,
    tiles: Vec<SingleTileVm>,
}

#[derive(Serialize)]
struct SingleTileVm {
    name: String,
    cls: &'static str,
    tint: String,
    short: String,
    detail: String,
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
    ghosting: Vec<String>,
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

/// `report`'s scenes and shots in the page's order: failures first, then by name.
fn ordered(report: &RunReport) -> (Vec<&SceneReport>, Vec<&ShotReport>) {
    let mut scenes: Vec<&SceneReport> = report.scenes.iter().collect();
    scenes.sort_by(|a, b| {
        outcome_rank(&a.outcome)
            .cmp(&outcome_rank(&b.outcome))
            .then_with(|| a.name.cmp(&b.name))
    });
    let mut shots: Vec<&ShotReport> = report.shots.iter().collect();
    shots.sort_by(|a, b| {
        outcome_rank(&a.outcome)
            .cmp(&outcome_rank(&b.outcome))
            .then_with(|| a.id.cmp(&b.id))
            .then_with(|| a.name.cmp(&b.name))
    });
    (scenes, shots)
}

impl PageContext {
    fn from_report(report: &RunReport) -> Self {
        let (sorted_scenes, sorted_shots) = ordered(report);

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
            kind: report.kind.name(),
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
        let oracle = scene.oracle.as_ref().map(oracle_text);
        let ambiguous = matches!(
            scene.oracle,
            Some(OracleAgreement::MultiOracle {
                ambiguous: true,
                ..
            })
        );
        let rects: HashMap<&str, [u32; 4]> = scene
            .regions
            .iter()
            .map(|r| (r.name.as_str(), r.rect))
            .collect();
        let upstream = scene
            .reference
            .as_ref()
            .filter(|m| matches!(m.verdict, Verdict::Fail(_)))
            .map(|m| {
                format!(
                    "orr reference fails against {} too, so the cause may not be real time's: \
                     start with that tab.",
                    m.reference_label
                )
            });
        let at = Placement {
            extent: scene.extent,
            rects: &rects,
        };
        let modes: Vec<ModeVm> = [
            scene
                .reference
                .as_ref()
                .map(|m| ModeVm::from_mode(m, ("reference", "ref"), &at, oracle, None)),
            scene
                .real_time
                .as_ref()
                .map(|m| ModeVm::from_mode(m, ("real-time", "rt"), &at, None, upstream.clone())),
            scene.real_time_vs_reference.as_ref().map(|m| {
                ModeVm::from_mode(m, ("real-time-reference", "rt/ref"), &at, None, upstream)
            }),
        ]
        .into_iter()
        .flatten()
        .collect();
        let headline = modes
            .iter()
            .filter(|m| m.cls != "pass")
            .min_by_key(|m| class_rank(m.cls))
            .and_then(|m| {
                let what = match m.problems.first() {
                    Some(p) => format!("{} {}", p.name, p.value),
                    None => m.reason.clone()?,
                };
                Some(format!("{}: {what}", m.short))
            })
            .or_else(|| {
                let error = scene.error.as_deref()?;
                error
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty())
                    .map(str::to_owned)
            });
        let (doc_lead, doc_more) = match scene.doc.as_deref() {
            Some(doc) => {
                let (lead, more) = doc.split_once('\n').unwrap_or((doc, ""));
                let more = more.trim();
                (
                    Some(lead.trim().to_owned()),
                    (!more.is_empty()).then(|| more.to_owned()),
                )
            }
            None => (None, None),
        };
        Self {
            anchor: scene_anchor(&scene.path),
            cls: outcome_class(&scene.outcome),
            label: outcome_label(&scene.outcome),
            name: scene.name.clone(),
            headline,
            doc_lead,
            doc_more,
            extent: scene.extent.map(|[w, h]| format!("{w}×{h}")),
            cook: scene.cook_seconds.map(|c| format!("{c:.3}s")),
            tags: scene.tags.clone(),
            provisional_fail: scene.has_provisional_fail(),
            has_known: scene.has_known_gate(),
            ambiguous,
            error: scene.error.clone(),
            modes,
        }
    }
}

/// Where a scene's regions are on its image.
struct Placement<'a> {
    extent: Option<[u32; 2]>,
    rects: &'a HashMap<&'a str, [u32; 4]>,
}

fn oracle_text(oracle: &OracleAgreement) -> String {
    match oracle {
        OracleAgreement::ClosedForm { radiance } => {
            format!("closed form (radiance {radiance:.4} cd/m²)")
        }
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
            parts.join(" · ")
        }
        OracleAgreement::MultiOracle {
            oracles,
            flip_p99,
            max_region_diff,
            ambiguous,
        } => format!(
            "{} · inter-oracle FLIP p99 {flip_p99:.4}, max region diff {:.2}%{}",
            oracles.join(" vs "),
            max_region_diff * 100.0,
            if *ambiguous { " · spec-ambiguous" } else { "" }
        ),
    }
}

/// What kind of region a gate judges, and its threshold.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Tile,
    Authored,
    Color,
    /// The worst patch.
    Patch,
}

impl Kind {
    /// A region gate's kind; color regions are measured apart.
    fn of(g: &Gate) -> Self {
        if parse_tile_coord(&g.name).is_some() {
            Self::Tile
        } else {
            Self::Authored
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Tile => "tile",
            Self::Authored => "region",
            Self::Color => "color",
            Self::Patch => "patch",
        }
    }

    fn limit(self, g: &Gate, t: Thresholds) -> f64 {
        g.limit(match self {
            Self::Color => t.delta_e,
            Self::Patch => t.patch_tolerance,
            Self::Tile | Self::Authored => t.region_tolerance,
        })
    }

    fn state(self, g: &Gate, t: Thresholds) -> GateState {
        let limit = self.limit(g, t);
        match self {
            Self::Patch => Patch::state(g, limit),
            Self::Tile | Self::Authored | Self::Color => g.state(limit),
        }
    }

    fn limit_text(self, g: &Gate, t: Thresholds) -> String {
        let limit = self.limit(g, t);
        match self {
            Self::Color => format!("ΔE ≤ {limit:.2}"),
            Self::Tile | Self::Authored | Self::Patch => format!("±{:.1}%", limit * 100.0),
        }
    }

    fn value(self, g: &Gate) -> String {
        match self {
            Self::Color => format!("ΔE {:.2}", g.error),
            Self::Tile | Self::Authored | Self::Patch => fmt_gate(g),
        }
    }

    /// The noise of what the gate is judged on: against a known difference, the channel that
    /// strays furthest from its figure.
    fn noise(self, g: &Gate) -> String {
        match self {
            Self::Color => format!("±{:.2}", g.noise),
            Self::Tile | Self::Authored | Self::Patch => {
                format!("±{:.2}%", g.judged_with_noise().1 * 100.0)
            }
        }
    }
}

/// Every gate with its kind, and where it lies if it isn't one of the scene's regions: tiles, then
/// authored regions, then color regions, then the worst patch.
fn kinds(m: &Measured) -> impl Iterator<Item = (Kind, &Gate, Option<[u32; 4]>)> {
    let regions = m.regions.iter().map(|g| (Kind::of(g), g, None));
    let tiles = regions.clone().filter(|(k, ..)| *k == Kind::Tile);
    let authored = regions.filter(|(k, ..)| *k == Kind::Authored);
    let colors = m.colors.iter().map(|g| (Kind::Color, g, None));
    let patch = m.patch.iter().map(|p| (Kind::Patch, &p.gate, Some(p.rect)));
    tiles.chain(authored).chain(colors).chain(patch)
}

impl ModeVm {
    fn from_mode(
        mode: &ModeReport,
        (slug, short): (&'static str, &'static str),
        at: &Placement,
        oracle: Option<String>,
        upstream: Option<String>,
    ) -> Self {
        let t = mode.thresholds;
        let mut stats = Vec::new();
        if let Some(ms) = mode.ms_per_frame {
            stats.push(format!("{ms:.2} ms/frame"));
        }
        if let Some(settle) = mode.settle_frames {
            stats.push(format!("settle {settle} frames"));
        }
        let mask = mode.path_mask.map(|m| MaskVm {
            hex: format!("{m:#026x}"),
            bits: bit_names(m),
        });
        let viewer = mode.images.as_ref().and_then(|imgs| {
            let views: Vec<ViewVm> = [
                (mode.candidate_label.as_str(), &imgs.orr),
                (mode.reference_label.as_str(), &imgs.reference),
                ("16× difference", &imgs.diff_16x),
                ("HDR-FLIP", &imgs.flip_heatmap),
            ]
            .into_iter()
            .filter_map(|(label, src)| {
                src.as_ref().map(|s| ViewVm {
                    label: label.to_owned(),
                    src: s.clone(),
                })
            })
            .collect();
            (!views.is_empty()).then(|| ViewerVm {
                views,
                aspect: at.extent.map(|[w, h]| format!("{w} / {h}")),
            })
        });

        let (single_frame, single_data) = match &mode.single_frame {
            Some(Ok(now)) => build_single_frame(now, mode.earlier.as_ref()),
            Some(Err(why)) => (
                vec![InfoVm {
                    cls: "",
                    name: "Single frame".into(),
                    value: "not measured".into(),
                    detail: Some(why.clone()),
                }],
                None,
            ),
            None => (Vec::new(), None),
        };
        let placed = || {
            mode.measured
                .iter()
                .flat_map(kinds)
                .filter_map(|(k, g, rect)| {
                    let rect = rect.or_else(|| at.rects.get(g.name.as_str()).copied())?;
                    Some((k, g, rect, k.state(g, t)))
                })
        };
        let regions: Vec<RegionDataVm> = placed()
            .map(|(k, g, rect, _)| region_data(k, g, rect, t))
            .collect();
        // Where nothing fails, the worst tile, whose overlay shows the whole image.
        let worst = |tiles_only: bool| {
            placed()
                .filter(|(k, ..)| !tiles_only || *k == Kind::Tile)
                .min_by(|a, b| {
                    let past = |k: Kind, g: &Gate| sigmas_past(g, k.limit(g, t));
                    by_severity((a.3, past(a.0, a.1)), (b.3, past(b.0, b.1)))
                })
                .map(|(_, g, ..)| g.name.clone())
        };
        let select = worst(true).or_else(|| worst(false));
        let data = at
            .extent
            .filter(|_| !regions.is_empty() || single_data.is_some())
            .map(|extent| {
                let data = ModeDataVm {
                    extent,
                    regions,
                    select,
                    single_frame: single_data,
                };
                // Inside a script element, `</` or `<!--` can end or bend it; no `<` is safest.
                serde_json::to_string(&data)
                    .expect("report data serializes")
                    .replace('<', "\\u003c")
            });

        let (problems, passing, gates) = match &mode.measured {
            Some(m) => build_gates(m, t),
            None => (Vec::new(), None, Vec::new()),
        };
        Self {
            slug,
            short,
            cls: verdict_class(&mode.verdict),
            verdict_label: verdict_label(&mode.verdict),
            label: mode.label.clone(),
            provisional_fail: mode.provisional && matches!(mode.verdict, Verdict::Fail(_)),
            reason: match &mode.verdict {
                Verdict::Fail(why) | Verdict::NotAssessed(why) if mode.measured.is_none() => {
                    Some(why.clone())
                }
                _ => None,
            },
            upstream: upstream.filter(|_| !matches!(mode.verdict, Verdict::Pass)),
            problems,
            passing,
            override_reason: mode.override_reason.clone(),
            known: mode
                .known
                .as_ref()
                .map(|k| format!("Measured against {}: {}", k.renderer, k.reason_line())),
            single_frame,
            viewer,
            data,
            gates,
            stats: stats.join(" · "),
            oracle,
            mask,
        }
    }
}

fn region_data(k: Kind, g: &Gate, rect: [u32; 4], t: Thresholds) -> RegionDataVm {
    let st = k.state(g, t);
    let heat = (k == Kind::Tile).then(|| {
        // A known tile shades by how far it strays from its figure.
        let signed = g.judged_signed();
        let alpha = ((signed.abs() / (t.region_tolerance * 4.0)).clamp(0.0, 1.0) * 0.55) as f32;
        if signed >= 0.0 {
            format!("rgba(220, 68, 55, {alpha:.2})")
        } else {
            format!("rgba(66, 133, 244, {alpha:.2})")
        }
    });
    RegionDataVm {
        name: g.name.clone(),
        kind: k.name(),
        rect,
        state: gate_state_class(st),
        status: gate_state_label(st),
        value: k.value(g),
        noise: k.noise(g),
        limit: k.limit_text(g, t),
        heat,
        short: match k {
            Kind::Color => format!("{:.2}", g.error),
            Kind::Tile | Kind::Authored | Kind::Patch => {
                format!("{:+.1}%", g.bias.unwrap_or(g.error) * 100.0)
            }
        },
    }
}

/// How many standard errors `g` lies past `limit`, infinite either way where it measured no noise.
/// Against a known difference, its distance from its figure is what lies past.
fn sigmas_past(g: &Gate, limit: f64) -> f64 {
    let (error, noise) = g.judged_with_noise();
    let over = error - limit;
    if noise > 0.0 {
        over / noise
    } else if over == 0.0 {
        0.0
    } else {
        f64::INFINITY.copysign(over)
    }
}

/// The problems, worst first, the passing gates in a line, and every gate for the full table.
fn build_gates(m: &Measured, t: Thresholds) -> (Vec<ProblemVm>, Option<String>, Vec<GateRowVm>) {
    let flip_state = m.flip.state(t.flip_p99);
    let limit = m.flip.limit(t.flip_p99);
    let bound = m.flip.bound(t.flip_p99);
    // HDR-FLIP leads its state.
    let mut ranked: Vec<(GateState, f64, ProblemVm)> = Vec::new();
    if flip_state != GateState::Pass {
        ranked.push((
            flip_state,
            f64::INFINITY,
            ProblemVm {
                cls: gate_state_class(flip_state),
                status: gate_state_label(flip_state),
                name: "HDR-FLIP p99".into(),
                value: fmt_flip(&m.flip),
                detail: if flip_state == GateState::Known {
                    format!("within {limit:.3} of the known difference's figure")
                } else if flip_state == GateState::Fail {
                    format!(
                        "fails past {bound:.4}: limit {limit:.3} over a noise floor of {:.4}",
                        m.flip.floor
                    )
                } else {
                    format!(
                        "over the limit {limit:.3}, but under {bound:.4}, where noise alone can reach"
                    )
                },
                target: "flip".into(),
            },
        ));
    }
    let mut pass_counts: Vec<(Kind, usize, usize)> = Vec::new();
    let mut rows = vec![(
        flip_state,
        f64::INFINITY,
        GateRowVm {
            cls: gate_state_class(flip_state),
            kind: "HDR-FLIP",
            name: "p99".into(),
            value: format!("{} (mean {:.4})", fmt_flip(&m.flip), m.flip_mean),
            noise: format!("floor {:.4}, up to {:.4}", m.flip.floor, m.flip.floor_high),
            limit: format!("≤ {limit:.3}"),
            status: gate_state_label(flip_state),
        },
    )];
    for (k, g, _) in kinds(m) {
        let limit = k.limit(g, t);
        let st = k.state(g, t);
        let sigmas = sigmas_past(g, limit);
        match pass_counts.iter_mut().find(|(kind, ..)| *kind == k) {
            Some((_, pass, all)) => {
                *pass += usize::from(st == GateState::Pass);
                *all += 1;
            }
            None => pass_counts.push((k, usize::from(st == GateState::Pass), 1)),
        }
        rows.push((
            st,
            sigmas,
            GateRowVm {
                cls: gate_state_class(st),
                kind: k.name(),
                name: g.name.clone(),
                value: k.value(g),
                noise: k.noise(g),
                limit: k.limit_text(g, t),
                status: gate_state_label(st),
            },
        ));
        if st == GateState::Pass {
            continue;
        }
        let known = g.expected.is_some();
        let direction = match (k, g.bias, known) {
            (Kind::Color, ..) | (_, None, _) => "",
            (.., true) if g.judged_signed() >= 0.0 => "brighter than its known figure; ",
            (.., true) => "darker than its known figure; ",
            (_, Some(b), _) if b >= 0.0 => "brighter; ",
            _ => "darker; ",
        };
        let detail = if st == GateState::Known {
            format!(
                "a known difference: within {} of its expected figure",
                k.limit_text(g, t)
            )
        } else if st == GateState::Fail && !sigmas.is_finite() {
            format!(
                "{direction}past the limit {} with no measured noise",
                k.limit_text(g, t)
            )
        } else if st == GateState::Fail {
            format!(
                "{direction}{sigmas:.1} standard errors past the limit {}",
                k.limit_text(g, t)
            )
        } else if g.judged() > limit {
            format!(
                "{direction}over the limit {} by less than its noise can explain",
                k.limit_text(g, t)
            )
        } else {
            format!(
                "{direction}too noisy to judge against the limit {}",
                k.limit_text(g, t)
            )
        };
        ranked.push((
            st,
            sigmas,
            ProblemVm {
                cls: gate_state_class(st),
                status: gate_state_label(st),
                name: g.name.clone(),
                // A known gate's channels are in the table; here, how far it strays.
                value: if st == GateState::Known {
                    format!(
                        "{:+.2}% from known {}",
                        g.judged_signed() * 100.0,
                        k.noise(g)
                    )
                } else {
                    format!("{} {}", k.value(g), k.noise(g))
                },
                detail,
                target: g.name.clone(),
            },
        ));
    }
    ranked.sort_by(|a, b| by_severity((a.0, a.1), (b.0, b.1)));
    rows.sort_by(|a, b| by_severity((a.0, a.1), (b.0, b.1)));

    let mut passing = Vec::new();
    if flip_state == GateState::Pass {
        passing.push(format!(
            "HDR-FLIP p99 {:.4} ≤ {:.3}",
            m.flip.error, t.flip_p99
        ));
    }
    if flip_state == GateState::Known {
        passing.push(format!("HDR-FLIP p99 {} known", fmt_flip(&m.flip)));
    }
    for (k, pass, all) in pass_counts.into_iter().filter(|(_, pass, _)| *pass > 0) {
        let noun = match k {
            Kind::Tile => "tiles",
            Kind::Authored => "authored regions",
            Kind::Color => "color regions",
            Kind::Patch => {
                passing.push("every patch".into());
                continue;
            }
        };
        passing.push(if pass == all {
            format!("all {all} {noun}")
        } else {
            format!("{pass} of {all} {noun}")
        });
    }
    (
        ranked.into_iter().map(|(.., p)| p).collect(),
        (!passing.is_empty()).then(|| format!("Passing: {}", passing.join(" · "))),
        rows.into_iter().map(|(.., r)| r).collect(),
    )
}

/// Fails first, then underpowered, then known, then passes; within each, the most standard errors past its
/// limit first.
fn by_severity(a: (GateState, f64), b: (GateState, f64)) -> std::cmp::Ordering {
    state_rank(a.0)
        .cmp(&state_rank(b.0))
        .then(b.1.total_cmp(&a.1))
}

fn state_rank(s: GateState) -> u8 {
    match s {
        GateState::Fail => 0,
        GateState::Underpowered => 1,
        GateState::Known => 2,
        GateState::Pass => 3,
    }
}

fn class_rank(cls: &str) -> u8 {
    match cls {
        "fail" => 0,
        "unassessed" => 1,
        "known" => 2,
        _ => 3,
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

/// Real time's single-frame lines, which gate nothing, and each tile's figure for the overlay.
fn build_single_frame(
    now: &SingleFrame,
    earlier: Option<&Result<Then, String>>,
) -> (Vec<InfoVm>, Option<SingleFrameDataVm>) {
    let w = &now.whole;
    let mut lines = vec![InfoVm {
        cls: "",
        name: "Single frame".into(),
        value: format!("RMS {:.2}%", w.rms * 100.0),
        detail: Some(format!(
            "reference mean's own {:.2}% · {:.2} ms/frame · efficiency {:.4}",
            w.reference_rms * 100.0,
            now.ms_per_frame,
            w.efficiency
        )),
    }];
    let then = earlier.and_then(|e| e.as_ref().ok());
    match earlier {
        Some(Ok(then)) => {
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
            lines.push(InfoVm {
                cls: moved_figure(w, t),
                name: format!("Since {}", then.rev),
                value: format!(
                    "RMS {:.2}% → {:.2}% ({}, {})",
                    t.rms * 100.0,
                    w.rms * 100.0,
                    percent_change(w.rms, t.rms),
                    moved_figure(w, t)
                ),
                detail: Some(time),
            });
        }
        Some(Err(why)) => lines.push(InfoVm {
            cls: "",
            name: "Since an earlier run".into(),
            value: "not compared".into(),
            detail: Some(why.clone()),
        }),
        None => {}
    }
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
    let tiles = now
        .tiles
        .iter()
        .enumerate()
        .map(|(i, tile)| {
            let f = &tile.figure;
            // The earlier run measured the same tiles in the same order.
            match then.map(|t| &t.figures.tiles[i].figure) {
                Some(t) => {
                    let cls = moved_figure(f, t);
                    // Halving or doubling the error saturates the color; a change from 0 does.
                    let ratio = if t.rms > 0.0 { f.rms / t.rms } else { 2.0 };
                    // At least a tint, so that a change outside the noise never reads as plain.
                    let alpha = (ratio.log2().abs().min(1.0) * 0.7).max(0.2) as f32;
                    SingleTileVm {
                        name: tile.name.clone(),
                        cls,
                        tint: match cls {
                            "better" => format!("rgba(63, 185, 80, {alpha:.2})"),
                            "worse" => format!("rgba(220, 68, 55, {alpha:.2})"),
                            _ => String::new(),
                        },
                        short: percent_change(f.rms, t.rms),
                        detail: format!("now {}; then {} ({cls})", figures(f), figures(t)),
                    }
                }
                None => {
                    let alpha = if largest > 0.0 {
                        (f.rms / largest * 0.7) as f32
                    } else {
                        0.0
                    };
                    SingleTileVm {
                        name: tile.name.clone(),
                        cls: "",
                        tint: format!("rgba(140, 120, 220, {alpha:.2})"),
                        short: format!("{:.1}%", f.rms * 100.0),
                        detail: figures(f),
                    }
                }
            }
        })
        .collect();
    let legend = match then {
        Some(then) => format!(
            "Change in each tile's single-frame RMS error since {}: green lower, red higher, \
             plain within noise.",
            then.rev
        ),
        None => format!(
            "Each tile's RMS error of one frame against the reference mean, over {} frames a run.",
            now.frames
        ),
    };
    (lines, Some(SingleFrameDataVm { legend, tiles }))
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
            ghosting: sr
                .ghosting
                .iter()
                .map(|(event, [ours, control])| {
                    format!("{event}: {ours:.3} frames behind, control {control:.3}")
                })
                .collect(),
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
                            let cls = rating(scenes.iter().copied());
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
                            let mut chips = Vec::with_capacity(paths.len());
                            for path in paths {
                                if let Some(s) = by_path.get(path) {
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
                            let cls = rating(paths.iter().filter_map(|p| by_path.get(p).copied()));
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

/// A covered field's rating over the scenes that cover it: a scene that didn't run, such as one
/// waiting on a feature or too noisy to judge, assesses nothing.
fn rating<'a>(scenes: impl Iterator<Item = &'a SceneReport>) -> &'static str {
    let assessed = scenes.filter(|s| !matches!(s.outcome, Outcome::Ignored(_)));
    match assessed.map(|s| outcome_rank(&s.outcome)).min() {
        Some(0) => "fail",
        None => "unassessed",
        Some(_) => "pass",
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
            fmt_channels(x.figure)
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
        Some(x) => format!("{:.4} (known {:.4})", f.error, x.figure),
        None => format!("{:.4}", f.error),
    }
}

fn parse_tile_coord(name: &str) -> Option<(usize, usize)> {
    let rest = name.strip_prefix("tile ")?;
    let (x, y) = rest.split_once(',')?;
    Some((x.parse().ok()?, y.parse().ok()?))
}
