//! `results.json`, written beside the report's `index.html`: every verdict the page shows, as
//! data a script can read without the page. Scenes and shots come in the page's order, failures
//! first, and each mode lists every gate worst first, with its status as the page judges it.
//!
//! A region gate's figures are shares of its reference's luminance, or of 5% of the whole
//! image's mean where the region is darker, signed where they have a sign: `bias` is positive
//! where orr is brighter than what it is compared with. A color region's are CIE76 differences,
//! and HDR-FLIP's are the p99 of its per-pixel error. `sigmas` is how many standard errors a
//! gate lies past its limit, absent where it measured no noise. A gate with an `expected` figure
//! is judged by `judged`, its distance from that figure, rather than by `error`.
//! Statuses are `fail`, `not_assessed`, `known` or `pass` for scenes, shots and modes, and
//! `fail`, `underpowered`, `known` or `pass` for gates. Image paths are relative to the file.

use serde::Serialize;

use super::{
    CoverageVm, ModeImages, ModeReport, OracleAgreement, RunReport, SceneReport, ShotRatio,
    ShotReport, StepResponse, build_gates, by_severity, gate_state_label, kinds, ordered,
    sigmas_past,
};
use crate::render::compare::Then;
use crate::render::gates::{FlipGate, Gate, GateState, Measured, Thresholds, Verdict};
use crate::render::masks::bit_names;
use crate::render::run::Outcome;
use crate::render::single_frame::SingleFrame;

/// The most problems [`problem_lines`] lists for a mode.
const PROBLEM_LINES: usize = 5;

/// `scene`'s problems in each mode that fails or isn't assessed, worst first, as the page words
/// them: what a run prints under the scene's test line.
pub fn problem_lines(scene: &SceneReport) -> Vec<String> {
    let mut lines = Vec::new();
    for mode in scene.comparisons() {
        let Some(m) = &mode.measured else { continue };
        if matches!(mode.verdict, Verdict::Pass | Verdict::Known(_)) {
            continue;
        }
        let (problems, ..) = build_gates(m, mode.thresholds);
        let label = &mode.label;
        for p in problems.iter().take(PROBLEM_LINES) {
            lines.push(format!(
                "{label}: {} {} {}: {}",
                p.status, p.name, p.value, p.detail
            ));
        }
        if problems.len() > PROBLEM_LINES {
            lines.push(format!(
                "{label}: and {} more",
                problems.len() - PROBLEM_LINES
            ));
        }
    }
    lines
}

/// Renders `report`'s results as pretty-printed JSON.
pub fn render_results(report: &RunReport) -> String {
    serde_json::to_string_pretty(&Results::of(report)).expect("results serialize")
}

#[derive(Serialize)]
struct Results<'a> {
    rev: &'a str,
    playlist: &'a str,
    /// `pinned` releases, or `local` playlists that may be work in progress.
    source: &'static str,
    frames: u32,
    warmup: u32,
    specialize: bool,
    device_seconds: Option<f64>,
    startup_seconds: Option<f64>,
    /// Scenes and shots by their own status. The page's known filter also lists scenes that
    /// fail with a known gate.
    totals: Totals,
    mask_union: Option<&'a Outcome>,
    /// Why real time's single-frame figures aren't set against an earlier run, where one was
    /// asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    compared_with_error: Option<&'a str>,
    scenes: Vec<SceneResult<'a>>,
    shots: Vec<ShotResult<'a>>,
    /// The page's coverage table: each cooked field and kernel gate bit, with the scenes that
    /// cover it and their verdicts, rated by the worst (`cls`).
    coverage: CoverageVm,
}

#[derive(Default, Serialize)]
struct Totals {
    fail: usize,
    not_assessed: usize,
    known: usize,
    pass: usize,
}

#[derive(Serialize)]
struct SceneResult<'a> {
    path: &'a str,
    name: &'a str,
    #[serde(flatten)]
    outcome: &'a Outcome,
    doc: Option<&'a str>,
    tags: &'a [String],
    extent: Option<[u32; 2]>,
    oracle: Option<&'a OracleAgreement>,
    cook_seconds: Option<f64>,
    /// Why the scene never reached judgment, where it didn't.
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a str>,
    /// orr's reference mode against the oracle.
    reference: Option<ModeResult<'a>>,
    /// orr's real time against the oracle.
    real_time: Option<ModeResult<'a>>,
    /// orr's real time against its own reference mode, in a run that renders both.
    real_time_vs_reference: Option<ModeResult<'a>>,
}

#[derive(Serialize)]
struct ModeResult<'a> {
    #[serde(flatten)]
    verdict: &'a Verdict,
    /// What orr is compared with, e.g. `Cycles`, `Closed form` or `orr reference`.
    against: &'a str,
    /// Whether that is a single external oracle, so that a failure may be the oracle's: the
    /// page tags such a failure "check the reference first".
    provisional: bool,
    thresholds: Thresholds,
    #[serde(skip_serializing_if = "Option::is_none")]
    override_reason: Option<&'a str>,
    /// The scene's known difference, whose gates are judged against expected figures.
    #[serde(skip_serializing_if = "Option::is_none")]
    known: Option<Known<'a>>,
    ms_per_frame: Option<f64>,
    settle_frames: Option<u32>,
    /// The kernel gate bits the scene's paths may take.
    path_bits: Option<Vec<&'static str>>,
    images: Option<&'a ModeImages>,
    flip: Option<FlipResult<'a>>,
    /// Every region gate, worst first.
    gates: Vec<GateResult<'a>>,
    /// Real time's single-frame figures, which gate nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    single_frame: Option<Measurement<'a, &'a SingleFrame>>,
    /// The same figures from an earlier run.
    #[serde(skip_serializing_if = "Option::is_none")]
    earlier: Option<Measurement<'a, &'a Then>>,
}

/// A known difference: the renderer it was measured against, and why it differs.
#[derive(Serialize)]
struct Known<'a> {
    renderer: &'a str,
    reason: String,
}

/// A measurement, or why it couldn't be made.
#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Measurement<'a, T> {
    Measured(T),
    Error(&'a str),
}

impl<'a, T> Measurement<'a, &'a T> {
    fn of(r: &'a Result<T, String>) -> Self {
        match r {
            Ok(v) => Self::Measured(v),
            Err(why) => Self::Error(why),
        }
    }
}

#[derive(Serialize)]
struct FlipResult<'a> {
    status: &'static str,
    #[serde(flatten)]
    gate: &'a FlipGate,
    mean: f64,
    /// Against a known difference, the error's distance from its figure, which the status is
    /// judged on.
    #[serde(skip_serializing_if = "Option::is_none")]
    judged: Option<f64>,
    /// The error, or `judged`, past which the gate fails.
    bound: f64,
}

#[derive(Serialize)]
struct GateResult<'a> {
    /// `tile`, `region` (authored), `color`, or `patch`, the worst one.
    kind: &'static str,
    status: &'static str,
    #[serde(flatten)]
    gate: &'a Gate,
    limit: f64,
    /// Against a known difference, the furthest channel's distance from its figure, and that
    /// channel's noise, which the status and `sigmas` are judged on.
    #[serde(skip_serializing_if = "Option::is_none")]
    judged: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sigmas: Option<f64>,
    /// `[x0, y0, x1, y1]` in pixels, half-open.
    rect: Option<[u32; 4]>,
}

#[derive(Serialize)]
struct ShotResult<'a> {
    id: &'a str,
    name: &'a str,
    event: &'a str,
    #[serde(flatten)]
    outcome: &'a Outcome,
    control_arm: &'a str,
    preset: Option<&'a str>,
    step_response: &'a StepResponse,
    ratios: &'a [ShotRatio],
}

impl<'a> Results<'a> {
    fn of(report: &'a RunReport) -> Self {
        let (scenes, shots) = ordered(report);
        let coverage = CoverageVm::from_report(report, &scenes);
        let mut totals = Totals::default();
        for o in scenes
            .iter()
            .map(|s| &s.outcome)
            .chain(shots.iter().map(|s| &s.outcome))
        {
            *match o {
                Outcome::Failed(_) => &mut totals.fail,
                Outcome::Ignored(_) => &mut totals.not_assessed,
                Outcome::Known(_) => &mut totals.known,
                Outcome::Ok => &mut totals.pass,
            } += 1;
        }
        Self {
            rev: &report.rev,
            playlist: &report.playlist,
            source: if report.local { "local" } else { "pinned" },
            frames: report.frames,
            warmup: report.warmup,
            specialize: report.specialize,
            device_seconds: report.device_seconds,
            startup_seconds: report.startup_seconds,
            totals,
            mask_union: report.mask_union.as_ref(),
            compared_with_error: report
                .compared_with
                .as_ref()
                .and_then(|c| c.as_ref().err())
                .map(String::as_str),
            scenes: scenes.into_iter().map(SceneResult::of).collect(),
            shots: shots.into_iter().map(ShotResult::of).collect(),
            coverage,
        }
    }
}

impl<'a> SceneResult<'a> {
    fn of(scene: &'a SceneReport) -> Self {
        let mode = |m: &'a ModeReport| ModeResult::of(m, scene);
        Self {
            path: &scene.path,
            name: &scene.name,
            outcome: &scene.outcome,
            doc: scene.doc.as_deref(),
            tags: &scene.tags,
            extent: scene.extent,
            oracle: scene.oracle.as_ref(),
            cook_seconds: scene.cook_seconds,
            error: scene.error.as_deref(),
            reference: scene.reference.as_ref().map(mode),
            real_time: scene.real_time.as_ref().map(mode),
            real_time_vs_reference: scene.real_time_vs_reference.as_ref().map(mode),
        }
    }
}

impl<'a> ModeResult<'a> {
    fn of(mode: &'a ModeReport, scene: &'a SceneReport) -> Self {
        let t = mode.thresholds;
        Self {
            verdict: &mode.verdict,
            against: &mode.reference_label,
            provisional: mode.provisional,
            thresholds: t,
            override_reason: mode.override_reason.as_deref(),
            known: mode.known.as_ref().map(|k| Known {
                renderer: &k.renderer,
                reason: k.reason_line(),
            }),
            ms_per_frame: mode.ms_per_frame,
            settle_frames: mode.settle_frames,
            path_bits: mode.path_mask.map(bit_names),
            images: mode.images.as_ref(),
            flip: mode.measured.as_ref().map(|m| FlipResult {
                status: gate_state_label(m.flip.state(t.flip_p99)),
                gate: &m.flip,
                mean: m.flip_mean,
                judged: m.flip.expected.map(|_| m.flip.judged()),
                bound: m.flip.bound(t.flip_p99),
            }),
            gates: mode
                .measured
                .as_ref()
                .map_or_default(|m| gates(m, t, scene)),
            single_frame: mode.single_frame.as_ref().map(Measurement::of),
            earlier: mode.earlier.as_ref().map(Measurement::of),
        }
    }
}

/// `m`'s region gates in `scene`, worst first.
fn gates<'a>(m: &'a Measured, t: Thresholds, scene: &SceneReport) -> Vec<GateResult<'a>> {
    let mut gates: Vec<(GateState, f64, GateResult)> = kinds(m)
        .map(|(k, g, rect)| {
            let limit = k.limit(g, t);
            let state = k.state(g, t);
            let sigmas = sigmas_past(g, limit);
            let (judged, noise) = g.judged_with_noise();
            let gate = GateResult {
                kind: k.name(),
                status: gate_state_label(state),
                gate: g,
                limit,
                judged: g.expected.map(|_| [judged, noise]),
                sigmas: (noise > 0.0).then_some(sigmas),
                rect: rect.or_else(|| {
                    let region = scene.regions.iter().find(|r| r.name == g.name)?;
                    Some(region.rect)
                }),
            };
            (state, sigmas, gate)
        })
        .collect();
    gates.sort_by(|a, b| by_severity((a.0, a.1), (b.0, b.1)));
    gates.into_iter().map(|(.., g)| g).collect()
}

impl<'a> ShotResult<'a> {
    fn of(shot: &'a ShotReport) -> Self {
        Self {
            id: &shot.id,
            name: &shot.name,
            event: &shot.event,
            outcome: &shot.outcome,
            control_arm: &shot.control_arm,
            preset: shot.preset.as_deref(),
            step_response: &shot.step_response,
            ratios: &shot.ratios,
        }
    }
}
