//! The render area's scenes on the GPU: each rendered by orr twice in real time without
//! reconstruction and gated against its oracle. The complete test renders each twice in reference
//! mode too, and gates that against the oracle and real time against its mean, which tell an error
//! both modes share from one of real time's own. Temporal shots run after the scenes, with ray
//! reconstruction ([`shot`]). Each scene's record and mean images go to `render/<path>.run/`, the run's timings to
//! `render/run.json`, and the HTML report and its `results.json` to `orr-reports/render-<rev>/`,
//! named also by the playlist and filters where the run has them ([`run_report_dir`]). Those are in
//! `bazel-testlogs/tests/render/quick_test/test.outputs/`, or for `bazel run`, in `target/`. Under
//! each scene's test line, the run prints the worst gates of each mode that fails or isn't
//! assessed, and at its end the report's path.
//!
//! `bazelisk test //tests/render:quick_test [--test_arg=FILTER...]`: a filter picks scenes by id,
//! path or tag; `//tests/render:complete_test` runs the complete playlist with its budget, and
//! `:denoised_test` renders its still scenes with ray reconstruction and reports how far from their
//! oracles they are.
//! `ORR_PLAYLISTS` names a directory of local playlists to run instead of the pinned ones.
//! `ORR_RENDER_COMPARE` names a copy of an earlier run's `render/`, whose single-frame figures the
//! report sets this run's against. Give either to `bazel run`: `bazel test` doesn't see that the
//! files in them changed, and may repeat an earlier result.

mod cooks;
mod scene;
mod shot;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use orr::Renderer;
use orr::gpu::{Device, DeviceDesc, DeviceHooks, QueueRequest};
use orr::scene::RendererDesc;
use serde_json::json;
#[cfg(all(feature = "anr", not(target_vendor = "apple")))]
use test_util::denoiser::{self, Denoiser};
use tests::libtest::Args;
use tests::render::compare::{COMPARE_VAR, Earlier, RunInfo, records, requested};
use tests::render::gates::{
    GateState, Region, Thresholds, Truth, Verdict, judge, mean_luminance, measure, noise, unusable,
};
use tests::render::image::Image;
use tests::render::known::{self, Difference};
use tests::render::reference::{Missing, Reference};
use tests::render::report::{
    KnownNote, ModeReport, OracleAgreement, RunReport, SceneReport, ShotRatio, ShotReport,
    StepResponse, StepSample, git_rev, problem_lines, run_report_dir, write_mode_images,
    write_orr_only_image, write_report,
};
use tests::render::run::{Outcome, RunKind, Tally};
use tests::render::scene::{Oracle, Override, Scene};
use tests::render::shot::{self as shots, Frozen, Shot};
use tests::render::single_frame;
use tests::render::{coverage, local, masks, scenes};

use scene::{Budget, COMPLETE, DENOISED, ModeRuns, QUICK, Rendered, Stage};
use shot::{Rr, ShotRuns};

/// The test name of the run as a whole: loading the playlist, starting the renderer and
/// writing the run's timings.
const PLAYLIST: &str = "playlist";

/// The test name of the run's teardown, which fails only if it hangs or the GPU doesn't drain.
const TEARDOWN: &str = "teardown";

/// How long startup may take. Startup with no cached pipelines compiles every path kernel in the
/// driver, which a scene's deadline doesn't allow for.
const STARTUP_DEADLINE: Duration = Duration::from_secs(3600);

fn main() -> ExitCode {
    if log::set_logger(&StderrLog).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }
    let args = Args::from_env();
    let watch = Watchdog::start();
    let loaded = RunKind::from_env().and_then(|kind| Ok((kind, scenes(kind != RunKind::Quick)?)));
    let (kind, (all, broken)) = match loaded {
        Ok(s) => s,
        Err(e) => {
            watch.done(PLAYLIST, &Outcome::Failed(e));
            return watch.end();
        }
    };
    let mut picked: Vec<&Scene> = all
        .iter()
        .filter(|s| args.takes(&s.name(), |f, exact| s.picked_by(f, exact)))
        // The shots render with ray reconstruction in the other kinds.
        .filter(|s| kind != RunKind::Denoised || s.header.shot.is_none())
        .collect();
    let broken: Vec<_> = broken.iter().filter(|b| args.takes_name(&b.path)).collect();
    let union = args.takes_name(masks::NAME);
    if args.list {
        for s in &picked {
            Tally::list(&s.name());
        }
        for b in &broken {
            Tally::list(&b.path);
        }
        if union {
            Tally::list(masks::NAME);
        }
        return ExitCode::SUCCESS;
    }
    let out = test_util::dirs::outputs("render");
    let rev = git_rev();
    let report_root = run_report_dir(&rev, kind, local(), &args);
    // Before the records go, so that they stay for a run that compares with a copy instead.
    if let Some(dir) = requested()
        && let (Ok(d), Ok(o)) = (dir.canonicalize(), out.canonicalize())
        && d == o
    {
        watch.done(
            PLAYLIST,
            &Outcome::Failed(format!(
                "{COMPARE_VAR} names this run's own directory, {}, which the run rewrites; copy \
                 it elsewhere and name the copy",
                dir.display()
            )),
        );
        return watch.end();
    }
    // A test that ends before its record leaves none, not the last run's.
    let paths = picked
        .iter()
        .map(|s| &s.path)
        .chain(broken.iter().map(|b| &b.path));
    for path in paths {
        let _ = std::fs::remove_dir_all(records(&out, path));
    }
    let mut scene_reports = Vec::new();
    picked.retain(|s| match coverage::waiting(&s.path) {
        Some(why) => {
            not_run(&watch, &[*s], why, &mut scene_reports);
            false
        }
        None => true,
    });
    for b in &broken {
        let outcome = Outcome::Failed(b.error.clone());
        watch.add(&b.path, &outcome);
        scene_reports.push(SceneReport {
            path: b.path.clone(),
            name: b.path.clone(),
            doc: None,
            tags: Vec::new(),
            extent: None,
            outcome,
            oracle: None,
            cook_seconds: None,
            reference: None,
            real_time: None,
            real_time_vs_reference: None,
            regions: Vec::new(),
            error: Some(b.error.clone()),
        });
    }
    // The union is the quick playlist's: it needs every one of its scenes' masks, so it's only
    // assessed when they all render.
    let unpicked: Vec<String> = all
        .iter()
        .filter(|q| q.header.shot.is_none() && !picked.iter().any(|p| std::ptr::eq(*p, *q)))
        .map(Scene::name)
        .collect();
    let mut mask_union = None;
    let union = union && {
        if kind != RunKind::Quick {
            let outcome = Outcome::Ignored("the quick playlist's run checks it".to_owned());
            watch.add(masks::NAME, &outcome);
            mask_union = Some(outcome);
        } else if !unpicked.is_empty() {
            let outcome = Outcome::Ignored(format!("it needs {} picked too", unpicked.join(", ")));
            watch.add(masks::NAME, &outcome);
            mask_union = Some(outcome);
        }
        kind == RunKind::Quick && unpicked.is_empty()
    };
    let budget = match kind {
        RunKind::Quick => QUICK,
        RunKind::Complete => COMPLETE,
        RunKind::Denoised => DENOISED,
    };
    // The union is of the still scenes' masks.
    let quick: Vec<&Scene> = all.iter().filter(|s| s.header.shot.is_none()).collect();
    let union = union.then_some(quick.as_slice());
    let mut shot_reports = Vec::new();
    let (device_seconds, startup_seconds, run, contents) = if picked.is_empty() {
        if let Some(quick) = union {
            mask_union = Some(count_union(&watch, quick, Some(&[])));
        }
        (None, None, None, HashMap::new())
    } else {
        let stats = render(
            &watch,
            &picked,
            union,
            budget,
            (&rev, kind),
            &out,
            &report_root,
            &mut scene_reports,
            &mut shot_reports,
        );
        if stats.mask_union.is_some() {
            mask_union = stats.mask_union;
        }
        (
            stats.device_seconds,
            stats.startup_seconds,
            stats.run,
            stats.contents,
        )
    };
    let earlier = match run {
        Some(run) => Earlier::from_env(&out, run),
        None => requested().map(|_| Err("this run rendered nothing".into())),
    };
    let compared_with = earlier.map(|earlier| {
        let earlier = earlier?;
        for s in &mut scene_reports {
            let (Some(extent), Some(content)) = (s.extent, contents.get(&s.path)) else {
                continue;
            };
            let Some(m) = &mut s.real_time else { continue };
            if let Some(Ok(now)) = &m.single_frame {
                m.earlier = Some(match content {
                    Ok(content) => earlier.scene(&s.path, content, extent, now),
                    Err(why) => Err(format!("its files couldn't be hashed: {why}")),
                });
            }
        }
        Ok(())
    });
    let run_report = RunReport {
        rev,
        kind,
        local: local(),
        frames: budget.frames,
        warmup: budget.warmup,
        specialize: budget.specialize,
        device_seconds,
        startup_seconds,
        mask_union,
        compared_with,
        scenes: scene_reports,
        shots: shot_reports,
        coverage: coverage::table(),
        mask_bits: masks::BITS.to_vec(),
    };
    match write_report(&run_report, &report_root) {
        // Not a test of its own, so that a run's count holds its scenes alone; xtask repeats it.
        Ok(path) => watch.note(&format!("report: {}", path.display())),
        Err(e) => watch.done(PLAYLIST, &Outcome::Failed(e)),
    }
    watch.end()
}

struct RenderStats {
    device_seconds: Option<f64>,
    startup_seconds: Option<f64>,
    mask_union: Option<Outcome>,
    /// What rendered the scenes, once the device started.
    run: Option<RunInfo>,
    /// The [`scene::Rendered::content`] of each scene rendered, by path.
    contents: HashMap<String, Result<String, String>>,
}

/// Counts the mask union of `quick`, the quick scenes, from their masks; `None` when startup
/// failed.
fn count_union(watch: &Watchdog, quick: &[&Scene], masks: Option<&[(String, u128)]>) -> Outcome {
    let outcome = match masks {
        None if !quick.is_empty() => Outcome::Ignored("startup failed".into()),
        masks => masks::check(quick, masks.unwrap_or_default()),
    };
    watch.add(masks::NAME, &outcome);
    outcome
}

/// Starts the renderer, renders and judges `picked` at the revision and of the kind `run` names,
/// counts the mask union of `union`'s quick scenes if picked, writes the run's timings and tears
/// down. Everything is counted before the teardown, which a failed driver can hang.
#[allow(clippy::too_many_arguments)]
fn render(
    watch: &Watchdog,
    picked: &[&Scene],
    union: Option<&[&Scene]>,
    budget: Budget,
    (rev, kind): (&str, RunKind),
    out: &Path,
    report_root: &Path,
    scene_reports: &mut Vec<SceneReport>,
    shot_reports: &mut Vec<ShotReport>,
) -> RenderStats {
    let _ = std::fs::remove_file(out.join("run.json"));
    watch.watch(PLAYLIST, STARTUP_DEADLINE);
    let shot_scenes: Vec<(&Scene, &Shot)> = picked
        .iter()
        .filter_map(|s| Some((*s, s.header.shot.as_ref()?)))
        .collect();
    let picked: Vec<&Scene> = picked
        .iter()
        .copied()
        .filter(|s| s.header.shot.is_none())
        .collect();
    let picked = picked.as_slice();
    let failed = |e: String,
                  scene_reports: &mut Vec<SceneReport>,
                  shot_reports: &mut Vec<ShotReport>|
     -> RenderStats {
        watch.done(PLAYLIST, &Outcome::Failed(e));
        not_run(watch, picked, "startup failed", scene_reports);
        shots_not_run(watch, &shot_scenes, "startup failed", shot_reports);
        let mask_union = union.map(|quick| count_union(watch, quick, None));
        RenderStats {
            device_seconds: None,
            startup_seconds: None,
            mask_union,
            run: None,
            contents: HashMap::new(),
        }
    };
    let started = Instant::now();
    let gpu = match device() {
        Ok(d) => d,
        Err(e) => return failed(e, scene_reports, shot_reports),
    };
    let device_seconds = started.elapsed().as_secs_f64();
    let caps = gpu.caps();
    let budget = Budget {
        deadline: budget.deadline * if caps.cpu { 12 } else { 1 },
        ..budget
    };
    let run = RunInfo {
        rev: rev.to_owned(),
        kind,
        frames: budget.frames,
        warmup: budget.warmup,
        specialize: budget.specialize,
        gpu: format!("{} ({})", caps.device_name, caps.driver),
    };
    let cooks = match cooks::directory() {
        Ok(d) => d,
        Err(e) => {
            return failed(
                format!("the cooked scenes: {e}"),
                scene_reports,
                shot_reports,
            );
        }
    };
    let started = Instant::now();
    let desc = RendererDesc::default();
    let renderer = match Renderer::new(gpu, desc) {
        Ok(r) => r,
        Err(e) => return failed(format!("renderer: {e}"), scene_reports, shot_reports),
    };
    let workers = Workers::start(&renderer);
    let mut stage = Stage::new(gpu, renderer, desc.frames_in_flight, cooks);
    let ready = paths_ready(&mut stage.renderer).and_then(|()| {
        if budget.denoised {
            shot::reconstruct(&mut stage.renderer)?;
        }
        Ok(())
    });
    if let Err(e) = ready {
        let stats = failed(e, scene_reports, shot_reports);
        watch.watch(TEARDOWN, budget.deadline);
        drop(stage);
        drop(workers);
        return stats;
    }
    let startup_seconds = started.elapsed().as_secs_f64();
    log::info!(
        "device in {device_seconds:.2} s, renderer and path kernels in {startup_seconds:.2} s"
    );

    let mut masks = Vec::new();
    let mut contents = HashMap::new();
    let mut timings = Vec::new();
    for (i, scene) in picked.iter().enumerate() {
        watch.watch(&scene.name(), budget.deadline);
        let validation = gpu.validation_messages();
        let oracle = oracle(scene);
        let luminance = oracle.as_ref().ok().map(|o| mean_luminance(&o.mean));
        let rendered = stage.render(scene, budget, luminance);
        let (mut outcome, mut report) = match &rendered {
            // A panic measuring one scene fails that scene, not the run.
            Ok(r) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                judge_scene(scene, &oracle, r, &run, out, report_root)
            }))
            .unwrap_or_else(|_| {
                let why = "measuring it panicked (see the log)".to_owned();
                let outcome = Outcome::Failed(why.clone());
                (
                    outcome.clone(),
                    bare_scene_report(scene, outcome, Some(why)),
                )
            }),
            Err(e) => {
                let outcome = Outcome::Failed(e.clone());
                (
                    outcome.clone(),
                    bare_scene_report(scene, outcome, Some(e.clone())),
                )
            }
        };
        let messages = gpu.validation_messages() - validation;
        if messages > 0 {
            let why = format!("{messages} validation messages (see the log)");
            outcome = failing(outcome, why.clone());
            append_error(&mut report.error, &why);
        }
        if gpu.is_lost() {
            let why = "the device was lost".to_owned();
            outcome = failing(outcome, why.clone());
            append_error(&mut report.error, &why);
        }
        report.outcome = outcome.clone();
        let problems = problem_lines(&report);
        scene_reports.push(report);
        if let Ok(r) = &rendered {
            let (reference, real_time) = (r.reference.as_ref(), r.real_time.as_ref().ok());
            timings.push(json!({
                "scene": scene.name(),
                "extent": scene.header.extent,
                "cook_seconds": r.cook_seconds,
                "settle_frames": [reference.map(|m| m.settle_frames), real_time.map(|m| m.settle_frames)],
                "frames": [reference.map(|m| m.frames), real_time.map(|m| m.frames)],
                "reference_ms_per_frame": reference.map(|m| m.ms_per_frame),
                "real_time_ms_per_frame": real_time.map(|m| m.ms_per_frame),
            }));
            // A scene without its oracle may not have rendered, and then has no mask.
            if oracle.is_ok() || reference.or(real_time).is_some() {
                let mask = real_time.map_or(0, |m| m.mask) | reference.map_or(0, |m| m.mask);
                masks.push((scene.name(), mask));
            }
            contents.insert(scene.path.clone(), r.content.clone());
        }
        watch.done_noted(&scene.name(), &outcome, &problems);
        if gpu.is_lost() {
            // What has finished keeps its record; nothing more can render.
            not_run(
                watch,
                &picked[i + 1..],
                "the device was lost",
                scene_reports,
            );
            break;
        }
    }
    if !shot_scenes.is_empty() {
        if gpu.is_lost() {
            shots_not_run(watch, &shot_scenes, "the device was lost", shot_reports);
        } else {
            match shot::reconstruct(&mut stage.renderer) {
                Ok(rr) => render_shots(
                    watch,
                    &mut stage,
                    &shot_scenes,
                    budget,
                    out,
                    &rr,
                    &mut timings,
                    shot_reports,
                ),
                Err(e) => shots_not_run(watch, &shot_scenes, &e, shot_reports),
            }
        }
    }
    let mask_union = union.map(|quick| count_union(watch, quick, Some(&masks)));
    watch.watch(PLAYLIST, budget.deadline);
    let record = json!({
        "run": run,
        "device_seconds": device_seconds,
        "startup_seconds": startup_seconds,
        "scenes": timings,
    });
    if let Err(e) = write_json(&out.join("run.json"), &record) {
        watch.done(PLAYLIST, &Outcome::Failed(e));
    }
    watch.watch(TEARDOWN, budget.deadline);
    let drained = if gpu.is_lost() {
        Ok(())
    } else {
        stage.wait(Duration::from_secs(30))
    };
    if let Err(e) = &drained {
        // Logged now as well, in case the drop then hangs.
        log::error!("{e}");
    }
    drop(stage);
    drop(workers);
    if let Err(e) = drained {
        watch.done(TEARDOWN, &Outcome::Failed(e));
    }
    RenderStats {
        device_seconds: Some(device_seconds),
        startup_seconds: Some(startup_seconds),
        mask_union,
        run: Some(run),
        contents,
    }
}

fn append_error(slot: &mut Option<String>, msg: &str) {
    match slot {
        Some(existing) => {
            existing.push('\n');
            existing.push_str(msg);
        }
        None => *slot = Some(msg.to_owned()),
    }
}

fn bare_scene_report(scene: &Scene, outcome: Outcome, error: Option<String>) -> SceneReport {
    let oracle = match scene.header.oracle {
        Oracle::Furnace(radiance) => Some(OracleAgreement::ClosedForm { radiance }),
        Oracle::Rendered => Some(OracleAgreement::SingleOracle {
            oracle: RENDERED.into(),
            provisional: true,
            replicas: None,
            max_region_noise: None,
        }),
    };
    SceneReport {
        path: scene.path.clone(),
        name: scene.name(),
        doc: scene.doc.clone(),
        tags: scene.header.tags.clone(),
        extent: Some(scene.header.extent),
        outcome,
        oracle,
        cook_seconds: None,
        reference: None,
        real_time: None,
        real_time_vs_reference: None,
        regions: Vec::new(),
        error,
    }
}

/// Renders and judges each of `shots`, after the still scenes.
#[allow(clippy::too_many_arguments)]
fn render_shots(
    watch: &Watchdog,
    stage: &mut Stage,
    shots: &[(&Scene, &Shot)],
    budget: Budget,
    out: &Path,
    rr: &Rr,
    timings: &mut Vec<serde_json::Value>,
    shot_reports: &mut Vec<ShotReport>,
) {
    let gpu = stage.gpu;
    for (i, &(scene, shot)) in shots.iter().enumerate() {
        watch.watch(&scene.name(), budget.deadline);
        let validation = gpu.validation_messages();
        let report = match shot_references(scene) {
            Err(outcome) => bare_shot_report(scene, shot, outcome),
            Ok(refs) => {
                let rendered = stage.render_shot((scene, shot), refs, budget, rr);
                let mut report = match &rendered {
                    Ok((_, runs)) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        judge_shot(scene, shot, runs, *rr.preset.lock().unwrap(), out)
                    }))
                    .unwrap_or_else(|_| {
                        let why = "measuring it panicked (see the log)".to_owned();
                        bare_shot_report(scene, shot, Outcome::Failed(why))
                    }),
                    Err(e) => bare_shot_report(scene, shot, Outcome::Failed(e.clone())),
                };
                let messages = gpu.validation_messages() - validation;
                if messages > 0 {
                    let why = format!("{messages} validation messages (see the log)");
                    report.outcome = failing(report.outcome, why);
                }
                if gpu.is_lost() {
                    report.outcome = failing(report.outcome, "the device was lost".into());
                }
                if let Ok((cook_seconds, _)) = &rendered {
                    timings.push(json!({
                        "scene": scene.name(),
                        "extent": scene.header.extent,
                        "cook_seconds": cook_seconds,
                    }));
                }
                report
            }
        };
        watch.done(&scene.name(), &report.outcome);
        shot_reports.push(report);
        if gpu.is_lost() {
            shots_not_run(watch, &shots[i + 1..], "the device was lost", shot_reports);
            break;
        }
    }
}

/// The references of the shot's states, or why it has none.
fn shot_references(scene: &Scene) -> Result<Vec<Frozen>, Outcome> {
    let reference = load_reference(scene).map_err(|v| match v {
        Verdict::NotAssessed(why) => Outcome::Ignored(why),
        Verdict::Fail(why) => Outcome::Failed(why),
        Verdict::Pass | Verdict::Known(_) => {
            unreachable!("a reference that can't load passes nothing")
        }
    })?;
    let refs = reference.state_halves();
    Ok(refs.iter().map(|[a, b]| Frozen::new([a, b])).collect())
}

/// The shot's verdict and report from its runs; writes its record first.
fn judge_shot(
    scene: &Scene,
    shot: &Shot,
    runs: &ShotRuns,
    preset: Option<char>,
    out: &Path,
) -> ShotReport {
    let mut report = bare_shot_report(scene, shot, Outcome::Ok);
    report.preset = preset.map(|p| format!("preset {p}"));
    let ratios = match shots::judge(shot, &runs.shipping, &runs.control, &runs.cold) {
        Ok(r) => r,
        Err(e) => {
            report.outcome = Outcome::Failed(e);
            return report;
        }
    };
    let (mut fails, mut noisy) = (Vec::new(), Vec::new());
    for r in &ratios {
        let what = format!(
            "{} {}: {:.3} ± {:.3} against {}",
            r.gate.name, r.phase, r.gate.error, r.gate.noise, r.threshold
        );
        match r.state() {
            GateState::Fail => fails.push(what),
            GateState::Underpowered => noisy.push(what),
            GateState::Pass | GateState::Known => {}
        }
    }
    report.outcome = if !fails.is_empty() {
        Outcome::Failed(listed(fails))
    } else if !noisy.is_empty() {
        Outcome::Ignored(format!("too noisy to tell: {}", listed(noisy)))
    } else {
        Outcome::Ok
    };
    report.ratios = ratios
        .iter()
        .map(|r| ShotRatio {
            name: r.gate.name.clone(),
            phase: r.phase.clone(),
            to_control: Some(r.gate.error),
            to_reference: r.shipping_error,
            threshold: Some(r.threshold),
            passed: r.state() != GateState::Fail,
        })
        .collect();
    let step = shots::step(shot, 0, &runs.shipping[0]);
    let ghosting: Vec<_> = shot
        .events
        .iter()
        .filter_map(|e| {
            let of = |runs| shots::Trace::ghosting(runs, e);
            Some((e.name.clone(), [of(&runs.shipping)?, of(&runs.control)?]))
        })
        .collect();
    let percentile = |p: usize| {
        step.lags
            .get((step.lags.len() * p / 100).min(step.lags.len().saturating_sub(1)))
            .copied()
    };
    report.step_response = StepResponse {
        event_frame: shot.events[0].frame,
        lag_median: percentile(50),
        lag_p90: percentile(90),
        overshoot: step.overshoot,
        ghosting: ghosting.clone(),
        samples: (0..shot.frames as usize)
            .map(|f| StepSample {
                frame: f as u32,
                shipping: runs.shipping[0].mean[f],
                control: runs.control[0].mean[f],
                reference: runs.reference_means[f],
            })
            .collect(),
    };
    let trace = |t: &shots::Trace| json!({ "error": t.error, "flicker": t.flicker, "mean": t.mean, "first": t.first });
    let record = json!({
        "shot": scene.name(),
        "preset": preset.map(String::from),
        "ratios": ratios.iter().map(|r| json!({
            "name": r.gate.name,
            "phase": r.phase,
            "ratio": r.gate.error,
            "noise": r.gate.noise,
            "threshold": r.threshold,
            "shipping_error": r.shipping_error,
        })).collect::<Vec<_>>(),
        "shipping": runs.shipping.each_ref().map(trace),
        "control": runs.control.each_ref().map(trace),
        "cold_shipping": runs.cold.shipping.iter().map(trace).collect::<Vec<_>>(),
        "cold": runs.cold.starts.iter().map(|(i, t)| (shot.events[*i].name.clone(), t.iter().map(trace).collect::<Vec<_>>())).collect::<std::collections::BTreeMap<_, _>>(),
        "reference_means": runs.reference_means,
        "ghosting": ghosting,
    });
    if let Err(e) = write_json(&records(out, &scene.path).join("shot.json"), &record) {
        report.outcome = failing(report.outcome, e);
    }
    report
}

fn bare_shot_report(scene: &Scene, shot: &Shot, outcome: Outcome) -> ShotReport {
    ShotReport {
        id: scene.header.id.clone(),
        name: scene.path.clone(),
        event: shot
            .events
            .iter()
            .map(shots::Event::describe)
            .collect::<Vec<_>>()
            .join("; "),
        outcome,
        control_arm: "ray reconstruction dropping its history every frame".into(),
        preset: None,
        step_response: StepResponse {
            event_frame: shot.events[0].frame,
            lag_median: None,
            lag_p90: None,
            overshoot: None,
            ghosting: Vec::new(),
            samples: Vec::new(),
        },
        ratios: Vec::new(),
    }
}

/// Counts the shots a run didn't reach as not assessed.
fn shots_not_run(
    watch: &Watchdog,
    shots: &[(&Scene, &Shot)],
    why: &str,
    reports: &mut Vec<ShotReport>,
) {
    for &(scene, shot) in shots {
        let outcome = Outcome::Ignored(why.into());
        watch.add(&scene.name(), &outcome);
        reports.push(bare_shot_report(scene, shot, outcome));
    }
}

/// Counts the scenes a run didn't reach as not assessed.
fn not_run(watch: &Watchdog, scenes: &[&Scene], why: &str, scene_reports: &mut Vec<SceneReport>) {
    for scene in scenes {
        let outcome = Outcome::Ignored(why.into());
        watch.add(&scene.name(), &outcome);
        scene_reports.push(bare_scene_report(scene, outcome, Some(why.into())));
    }
}

/// The test device: every queue kind, with the pipeline store `ORR_TEST_PIPELINE_STORE` names and
/// the validation and diagnostics the environment asks for.
fn device() -> Result<&'static Device, String> {
    let store = std::env::var_os("ORR_TEST_PIPELINE_STORE").map(PathBuf::from);
    let records = test_util::dirs::compile_records();
    #[cfg(all(feature = "anr", not(target_vendor = "apple")))]
    let anr = orr::output::anr::AnrSdk::device_hooks();
    let asked: &[Option<&dyn DeviceHooks>] = &[
        #[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
        Some(&orr::output::dlss::DlssSdk::device_hooks(shot::PROJECT_ID)),
        #[cfg(all(feature = "anr", not(target_vendor = "apple")))]
        (denoiser::asked() == Denoiser::Anr).then_some(&anr),
    ];
    let hooks: Vec<_> = asked.iter().copied().flatten().collect();
    let desc = DeviceDesc {
        name: "orr-render-test",
        pipeline_store: store.as_deref(),
        compile_records: records.as_deref(),
        hooks: &hooks,
        queues: QueueRequest {
            render_compute: true,
            async_compute: true,
            copy: true,
            present: true,
        },
        ..DeviceDesc::from_env().map_err(|e| e.to_string())?
    };
    let device = Device::new(&desc).map_err(|e| format!("device: {e}"))?;
    Ok(Box::leak(Box::new(device)))
}

/// Starts the path kernels and waits until they are ready, so no scene's frames count their
/// compile.
fn paths_ready(renderer: &mut Renderer) -> Result<(), String> {
    let history = renderer
        .create_view_history()
        .map_err(|e| format!("view history: {e}"))?;
    let ready = renderer
        .wait_paths()
        .map_err(|e| format!("path kernels: {e}"));
    renderer.destroy_view_history(history);
    ready
}

/// One of a scene's comparisons: a mode's runs against an image.
struct Comparison<'a> {
    /// What its images' names start with.
    slug: &'static str,
    candidate: &'static str,
    against: &'a str,
    runs: &'a ModeRuns,
    /// Whether what it is compared with may itself be wrong.
    provisional: bool,
    thresholds: Thresholds,
    gates: Option<&'a Override>,
    regions: &'a [Region],
    known: Option<&'a Difference>,
    /// Whether the runs are reference mode's, whose error a known difference states whole.
    reference_mode: bool,
}

impl Comparison<'_> {
    /// Judges the runs against `truth`, or takes the verdict that says why there is none, and
    /// writes the report's images; any that couldn't be written go to `errors`.
    fn judge(
        &self,
        scene: &Scene,
        truth: Result<Truth<'_>, Verdict>,
        report_root: &Path,
        errors: &mut Vec<String>,
    ) -> ModeReport {
        let [a, b] = &self.runs.runs;
        let mean = self.runs.mean();
        // A run orr renders black or with NaN fails as it is, before anything measures it.
        let truth = match unusable(a).or_else(|| unusable(b)) {
            Some(why) => Err(Verdict::Fail(format!("a run {why}"))),
            None => truth,
        };
        let (measured, verdict, images) = match truth {
            Ok(truth) => {
                let known = self.known.map_or_else(Vec::new, |d| d.rects(self.regions));
                let (mut measured, heatmap) = measure([a, b], &truth, self.regions, &known);
                let missing = self.known.map_or_else(Vec::new, |d| {
                    known::apply(&mut measured, d, self.reference_mode)
                });
                let mut verdict = judge(&measured, &self.thresholds);
                if !missing.is_empty() {
                    let why = format!(
                        "the known difference names gates the scene doesn't have: {}",
                        missing.join(", ")
                    );
                    verdict = failed(verdict, why);
                }
                let images = write_mode_images(
                    report_root,
                    &scene.path,
                    self.slug,
                    truth.image,
                    &mean,
                    Some(&heatmap),
                );
                (Some(measured), verdict, images)
            }
            Err(verdict) => {
                let images = write_orr_only_image(report_root, &scene.path, self.slug, &mean);
                (None, verdict, images)
            }
        };
        ModeReport {
            label: format!("{} vs {}", self.candidate, self.against),
            reference_label: self.against.to_owned(),
            candidate_label: self.candidate.to_owned(),
            verdict,
            provisional: self.provisional,
            thresholds: self.thresholds,
            override_reason: self.gates.map(|o| o.reason.clone()),
            known: self.known.map(|d| KnownNote {
                reason: d.reason.clone(),
                renderer: d.renderer.clone(),
            }),
            measured,
            settle_frames: Some(self.runs.settle_frames),
            ms_per_frame: Some(self.runs.ms_per_frame),
            path_mask: Some(self.runs.mask),
            images: images.map_err(|e| errors.push(e)).ok(),
            single_frame: None,
            earlier: None,
        }
    }
}

/// A denoised picture's report, which doesn't fail for what it measured.
fn reported(mut report: ModeReport) -> ModeReport {
    if let (Some(_), Verdict::Fail(why)) = (&report.measured, &report.verdict) {
        report.verdict = Verdict::NotAssessed(format!(
            "past real time's limits, which a denoised picture isn't held to: {why}"
        ));
    }
    report
}

/// `verdict` with a failure added.
fn failed(verdict: Verdict, why: String) -> Verdict {
    Verdict::Fail(match verdict {
        Verdict::Fail(fails) => format!("{fails}; {why}"),
        Verdict::NotAssessed(noisy) => format!("{why}; {noisy}"),
        Verdict::Pass | Verdict::Known(_) => why,
    })
}

/// The scene's verdicts and report from what it rendered; writes its record, EXRs and report
/// PNGs first.
fn judge_scene(
    scene: &Scene,
    oracle: &Result<OracleImage, Verdict>,
    rendered: &Rendered,
    run: &RunInfo,
    out: &Path,
    report_root: &Path,
) -> (Outcome, SceneReport) {
    let h = &scene.header;
    let reference = rendered.reference.as_ref();
    let real_time = rendered.real_time.as_ref();
    let denoised = run.kind == RunKind::Denoised;
    let mut errors = Vec::new();
    let dir = records(out, &scene.path);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        errors.push(format!("{}: {e}", dir.display()));
    }
    let modes = [
        ("reference.exr", reference),
        ("real_time.exr", real_time.ok()),
    ];
    for (name, runs) in modes {
        if let Some(r) = runs {
            let written = r.mean().write_exr(&dir.join(name));
            errors.extend(written.err());
        }
    }
    let regions = Region::all(&h.regions, h.extent);
    let provisional = matches!(h.oracle, Oracle::Rendered);
    // A known difference applies to rendered references alone.
    let differences = if provisional {
        known::differences()
    } else {
        Ok(Vec::new())
    };
    let known = differences
        .as_ref()
        .ok()
        .and_then(|d| known::lookup(d, &scene.path));
    let oracle_label = oracle.as_ref().map_or(RENDERED, |o| &o.label);
    let blurred = real_time.is_ok_and(|r| r.blurred);
    let [reference_thresholds, real_time_thresholds] = h.gates.thresholds(blurred);
    let truth = || match (oracle, &differences) {
        (Err(v), _) => Err(v.clone()),
        (Ok(_), Err(e)) => Err(Verdict::Fail(e.clone())),
        (Ok(o), Ok(_)) => Ok(Truth {
            image: &o.mean,
            halves: o.halves.as_ref().map(|[a, b]| [a, b]),
        }),
    };
    let against_oracle = |runs| Comparison {
        slug: "reference",
        candidate: "orr reference",
        against: oracle_label,
        runs,
        provisional,
        thresholds: reference_thresholds,
        gates: h.gates.reference.as_ref(),
        regions: &regions,
        known,
        reference_mode: true,
    };
    let reference_report =
        reference.map(|runs| against_oracle(runs).judge(scene, truth(), report_root, &mut errors));
    let in_real_time = |runs| Comparison {
        slug: "real_time",
        candidate: if denoised {
            "orr denoised"
        } else {
            "orr real-time"
        },
        thresholds: real_time_thresholds,
        gates: h.gates.real_time.as_ref(),
        reference_mode: false,
        ..against_oracle(runs)
    };
    let real_time_report = real_time.ok().map(|runs| {
        let report = in_real_time(runs).judge(scene, truth(), report_root, &mut errors);
        if denoised {
            return reported(report);
        }
        let single_frame = match (&runs.singles, oracle) {
            (Err(why), _) => Err(why.clone()),
            (_, Err(_)) => Err("its reference can't be used".to_owned()),
            (Ok([a, b]), Ok(o)) => {
                let halves = o.halves.as_ref().map_or([&o.mean; 2], |[h0, h1]| [h0, h1]);
                Ok(single_frame::measure(
                    [a, b],
                    single_frame::GAP,
                    halves,
                    runs.ms_per_frame,
                ))
            }
        };
        ModeReport {
            single_frame: Some(single_frame),
            ..report
        }
    });
    let shortcuts_report = reference.zip(real_time.ok()).map(|(reference, runs)| {
        // A color region keeps its closed form against reference mode too: the real-time path's own
        // quantization is what it judges.
        let plain: Vec<Region> = regions
            .iter()
            .map(|r| Region {
                expect: r.expect.filter(|_| r.white.is_some()),
                ..r.clone()
            })
            .collect();
        let [a, b] = &reference.runs;
        let mean = reference.mean();
        let truth = match unusable(&mean) {
            Some(why) => Err(Verdict::Fail(format!("reference mode's mean {why}"))),
            None => Ok(Truth {
                image: &mean,
                halves: Some([a, b]),
            }),
        };
        Comparison {
            slug: "real_time_vs_reference",
            against: "orr reference",
            provisional: false,
            regions: &plain,
            known: None,
            ..in_real_time(runs)
        }
        .judge(scene, truth, report_root, &mut errors)
    });
    // Without its oracle a scene may have no run to carry the oracle's verdict.
    let no_real_time = real_time.err().map(|why| match oracle {
        Err(v) => v.clone(),
        Ok(_) => Verdict::NotAssessed(why.clone()),
    });
    let verdict = |r: &'_ Option<ModeReport>| r.as_ref().map(|r| r.verdict.clone());
    let verdicts: Vec<(&str, Verdict)> = [
        ("reference", verdict(&reference_report)),
        ("real time", verdict(&real_time_report).or(no_real_time)),
        (
            "real time against reference mode",
            verdict(&shortcuts_report),
        ),
    ]
    .into_iter()
    .filter_map(|(name, v)| Some((name, v?)))
    .collect();
    let mode_json = |runs: Option<&ModeRuns>, report: &Option<ModeReport>| {
        let report = report.as_ref();
        json!({
            "verdict": report.map(|r| &r.verdict),
            "thresholds": report.map(|r| r.thresholds),
            "measured": report.and_then(|r| r.measured.as_ref()),
            "frames": runs.map(|r| r.frames),
            "settle_frames": runs.map(|r| r.settle_frames),
            "ms_per_frame": runs.map(|r| r.ms_per_frame),
            "path_mask": runs.map(|r| format!("{:#026x}", r.mask)),
        })
    };
    let mut real_time_json = mode_json(real_time.ok(), &real_time_report);
    let single_frame = real_time_report
        .as_ref()
        .and_then(|r| r.single_frame.as_ref());
    real_time_json["single_frame"] = json!(single_frame.and_then(|s| s.as_ref().ok()));
    real_time_json["single_frame_error"] = json!(single_frame.and_then(|s| s.as_ref().err()));
    let record = json!({
        "scene": scene.name(),
        "run": run,
        "content": rendered.content.as_ref().ok(),
        "extent": h.extent,
        "cook_seconds": rendered.cook_seconds,
        "reference": mode_json(reference, &reference_report),
        "real_time": real_time_json,
        "real_time_vs_reference": mode_json(real_time.ok(), &shortcuts_report),
    });
    errors.extend(write_json(&dir.join("record.json"), &record).err());
    let mut outcome = combine(&verdicts);
    let mut error = None;
    for e in errors {
        outcome = failing(outcome, e.clone());
        append_error(&mut error, &e);
    }
    let scene_report = SceneReport {
        cook_seconds: Some(rendered.cook_seconds),
        reference: reference_report,
        real_time: real_time_report,
        real_time_vs_reference: shortcuts_report,
        regions,
        ..bare_scene_report(scene, outcome.clone(), error)
    };
    let scene_report = match oracle {
        Ok(o) => SceneReport {
            oracle: Some(o.agreement(&scene_report.regions)),
            ..scene_report
        },
        Err(_) => scene_report,
    };
    (outcome, scene_report)
}

/// The report's name for renders whose renderer isn't known.
const RENDERED: &str = "Rendered reference";

/// What a still scene is judged against.
struct OracleImage {
    /// The renders' mean, or the closed form.
    mean: Image,
    /// The means of the renders' two halves, the even replicas and the odd.
    halves: Option<[Image; 2]>,
    /// The renders' count, or 0 for a closed form.
    replicas: usize,
    /// The report's name for it.
    label: String,
}

impl OracleImage {
    /// What the report says of it, with the most noise it has in any of `regions`.
    fn agreement(&self, regions: &[Region]) -> OracleAgreement {
        let Some([h0, h1]) = &self.halves else {
            return OracleAgreement::ClosedForm {
                radiance: f64::from(self.mean.at(0, 0)[0]),
            };
        };
        let max_region_noise = noise([h0, h1], &self.mean, regions)
            .iter()
            .flatten()
            .copied()
            .fold(0.0_f64, f64::max);
        OracleAgreement::SingleOracle {
            oracle: self.label.clone(),
            provisional: true,
            replicas: Some(self.replicas),
            max_region_noise: Some(max_region_noise),
        }
    }
}

/// The scene's reference renders, or the verdict when they can't be used.
fn load_reference(scene: &Scene) -> Result<Reference, Verdict> {
    Reference::load(scene).map_err(|missing| match missing {
        // A checkout may not have rendered its references yet; a release must have.
        Missing::Absent if local() => {
            Verdict::NotAssessed("the playlist lists no reference renders".into())
        }
        Missing::Absent => Verdict::Fail("the release has no reference renders".into()),
        Missing::Broken(why) => Verdict::Fail(format!("broken reference: {why}")),
    })
}

/// What the still scene is judged against, or the verdict when it can't be used.
fn oracle(scene: &Scene) -> Result<OracleImage, Verdict> {
    if let Oracle::Furnace(radiance) = scene.header.oracle {
        return Ok(OracleImage {
            mean: Image::constant(scene.header.extent, [radiance as f32; 3]),
            halves: None,
            replicas: 0,
            label: "Closed form".into(),
        });
    }
    let reference = load_reference(scene)?;
    let mean = reference.mean();
    if let Some(why) = unusable(&mean) {
        return Err(Verdict::Fail(format!("the reference {why}")));
    }
    let halves = reference
        .state_halves()
        .pop()
        .expect("a still scene is one state");
    Ok(OracleImage {
        mean,
        halves: Some(halves),
        replicas: reference.replicas.len(),
        label: reference.renderer.unwrap_or_else(|| RENDERED.into()),
    })
}

/// One outcome from the modes' verdicts: failed if any failed, with every reason, else not
/// assessed if any was.
fn combine(verdicts: &[(&str, Verdict)]) -> Outcome {
    let mut failed = Vec::new();
    let mut unassessed = Vec::new();
    let mut known = Vec::new();
    for (mode, v) in verdicts {
        match v {
            Verdict::Fail(why) => failed.push(format!("{mode}: {why}")),
            Verdict::NotAssessed(why) => unassessed.push((*mode, why)),
            Verdict::Known(why) => known.push(format!("{mode}: {why}")),
            Verdict::Pass => {}
        }
    }
    if failed.is_empty() {
        if unassessed.is_empty() {
            return if known.is_empty() {
                Outcome::Ok
            } else {
                Outcome::Known(listed(known))
            };
        }
        let unassessed = unassessed.iter().map(|(m, why)| format!("{m}: {why}"));
        return Outcome::Ignored(listed(unassessed));
    }
    let unassessed = unassessed
        .iter()
        .map(|(m, why)| format!("{m}: not assessed, {why}"));
    Outcome::Failed(listed(failed.into_iter().chain(unassessed)))
}

/// Reasons one to a line, which the tally indents under the test's.
fn listed(reasons: impl IntoIterator<Item = String>) -> String {
    reasons.into_iter().collect::<Vec<_>>().join("\n")
}

/// `outcome` with `failure` added: a failure beside its other reasons.
fn failing(outcome: Outcome, failure: String) -> Outcome {
    match outcome {
        Outcome::Failed(why) => Outcome::Failed(listed([why, failure])),
        Outcome::Ignored(why) => Outcome::Failed(listed([failure, format!("not assessed, {why}")])),
        Outcome::Ok | Outcome::Known(_) => Outcome::Failed(failure),
    }
}

fn write_json(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(path.parent().unwrap_or(path))
        .and_then(|()| std::fs::write(path, text + "\n"))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Fails a test that runs past its deadline and ends the run with the summary, since a stuck
/// GPU or loader can't be taken back. Counts every outcome, so that a test that ends as its
/// deadline passes is counted once.
struct Watchdog {
    state: Arc<Mutex<Watched>>,
}

#[derive(Default)]
struct Watched {
    tally: Tally,
    /// The test on the clock, its deadline and when that passes.
    current: Option<(String, Duration, Instant)>,
}

impl Watchdog {
    fn start() -> Self {
        let state: Arc<Mutex<Watched>> = Arc::default();
        let watched = Arc::clone(&state);
        std::thread::Builder::new()
            .name("render watchdog".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let mut w = watched.lock().unwrap();
                    let over = w
                        .current
                        .as_ref()
                        .filter(|(.., by)| Instant::now() > *by)
                        .map(|(name, deadline, _)| (name.clone(), *deadline));
                    if let Some((name, deadline)) = over {
                        let why = format!("still running after {deadline:?}");
                        w.tally.add(&name, &Outcome::Failed(why), &[]);
                        let _ = w.tally.finish();
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        // Without unwinding or exit handlers, which a stuck driver can hang.
                        std::process::abort();
                    }
                }
            })
            .expect("spawning the watchdog");
        Self { state }
    }

    fn watch(&self, name: &str, deadline: Duration) {
        let by = Instant::now() + deadline;
        self.state.lock().unwrap().current = Some((name.to_owned(), deadline, by));
    }

    /// Counts an outcome without touching the clock.
    fn add(&self, name: &str, outcome: &Outcome) {
        self.state.lock().unwrap().tally.add(name, outcome, &[]);
    }

    /// Counts the outcome of the test on the clock, which stops it.
    fn done(&self, name: &str, outcome: &Outcome) {
        self.done_noted(name, outcome, &[]);
    }

    /// [`Self::done`], with `notes` under the test's line.
    fn done_noted(&self, name: &str, outcome: &Outcome, notes: &[String]) {
        let mut w = self.state.lock().unwrap();
        w.current = None;
        w.tally.add(name, outcome, notes);
    }

    /// Prints `line` between the tests' lines.
    #[allow(clippy::print_stdout)]
    fn note(&self, line: &str) {
        let _w = self.state.lock().unwrap();
        println!("{line}");
    }

    /// Stops the clock and prints the summary.
    fn end(&self) -> ExitCode {
        let mut w = self.state.lock().unwrap();
        w.current = None;
        w.tally.finish()
    }
}

/// Loading worker threads, one per hardware thread but the one that renders, two at least.
struct Workers {
    loading: Arc<orr::scene::Loading>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Workers {
    fn start(renderer: &Renderer) -> Self {
        let loading = renderer.loading();
        let count = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .saturating_sub(1)
            .max(2);
        let threads = (0..count)
            .map(|i| {
                let l = Arc::clone(&loading);
                std::thread::Builder::new()
                    .name(format!("loading worker {i}"))
                    .spawn(move || l.run_worker())
                    .expect("spawning a loading worker")
            })
            .collect();
        Self { loading, threads }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.loading.stop_workers();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Logs to stderr, where Bazel keeps it with the test's output.
struct StderrLog;

impl log::Log for StderrLog {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::max_level()
    }

    #[allow(clippy::print_stderr)]
    fn log(&self, r: &log::Record<'_>) {
        if self.enabled(r.metadata()) {
            eprintln!("{} {}", r.level(), r.args());
        }
    }

    fn flush(&self) {}
}
