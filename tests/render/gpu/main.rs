//! The render area's scenes on the GPU: each rendered by orr twice in reference mode and twice in
//! real time without reconstruction, then gated against its oracle and, in real time, against
//! orr's own reference mean. Each scene's record and mean images go to `target/render/<path>.run/`,
//! and the run's timings to `target/render/run.json`.
//!
//! `cargo run -p xtask -- test render -- [FILTER...] [--complete]`: a filter picks scenes by id,
//! path or tag; `--complete` runs the complete playlist with its budget. `ORR_ASSETS` names a
//! local orr_assets checkout to run instead of the pinned playlists.

mod masks;
mod scene;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use orr::orr_gpu::{Device, DeviceDesc, QueueRequest};
use orr::{Renderer, RendererDesc};
use serde_json::json;
use tests::render::gates::{
    REAL_TIME, REFERENCE, Region, Thresholds, Verdict, judge, measure, unusable,
};
use tests::render::image::Image;
use tests::render::playlist::workspace_root;
use tests::render::reference::{Missing, Reference};
use tests::render::run::{Args, Outcome, Tally};
use tests::render::scene::{Override, Scene};
use tests::render::{Files, local, scenes};

use scene::{COMPLETE, QUICK, Rendered, Stage};

/// The test name of the run as a whole: loading the playlist, starting the renderer and
/// writing the run's timings.
const PLAYLIST: &str = "playlist";

/// The test name of the run's teardown, which fails only if it hangs or the GPU doesn't drain.
const TEARDOWN: &str = "teardown";

/// How long startup may take. Startup with an empty pipeline store compiles every
/// path kernel in the driver, which a scene's deadline doesn't allow for.
const STARTUP_DEADLINE: Duration = Duration::from_secs(1800);

fn main() -> ExitCode {
    if log::set_logger(&StderrLog).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }
    let args = Args::from_env();
    let tally = Arc::new(Mutex::new(Tally::default()));
    let files = if args.list {
        Files::Headers
    } else {
        Files::All
    };
    let (all, broken) = match scenes(args.complete, files) {
        Ok(Some(s)) => s,
        Ok(None) => return finish(&tally, PLAYLIST, Outcome::Ignored("nothing pinned".into())),
        Err(e) => return finish(&tally, PLAYLIST, Outcome::Failed(e)),
    };
    let picked: Vec<&Scene> = all
        .iter()
        .filter(|s| args.takes(&s.name(), |f, exact| s.picked_by(f, exact)))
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
    let out = workspace_root().join("target").join("render");
    for b in &broken {
        let _ = std::fs::remove_dir_all(records(&out, &b.path));
        tally
            .lock()
            .unwrap()
            .add(&b.path, &Outcome::Failed(b.error.clone()));
    }
    // The union needs every quick scene's mask, so it's only assessed when they all render.
    let union = union && {
        let quick: Vec<&Scene> = all.iter().filter(|s| s.quick()).collect();
        let unpicked: Vec<String> = quick
            .iter()
            .filter(|q| !picked.iter().any(|p| std::ptr::eq(*p, **q)))
            .map(|q| q.name())
            .collect();
        let why = if quick.is_empty() {
            Some("the playlist has no quick scenes".to_string())
        } else if !unpicked.is_empty() {
            Some(format!("it needs {} picked too", unpicked.join(", ")))
        } else {
            None
        };
        if let Some(why) = &why {
            tally
                .lock()
                .unwrap()
                .add(masks::NAME, &Outcome::Ignored(why.clone()));
        }
        why.is_none()
    };
    if picked.is_empty() && !union {
        return done(&tally);
    }
    let budget = if args.complete { COMPLETE } else { QUICK };
    let _ = std::fs::remove_file(out.join("run.json"));

    let watch = Watchdog::start(Arc::clone(&tally));
    watch.watch(PLAYLIST, STARTUP_DEADLINE);
    let failed = |e: String| {
        watch.done(PLAYLIST, &Outcome::Failed(e));
        not_run(&tally, &picked, union, &out, "startup failed");
    };
    let started = Instant::now();
    let gpu = match device() {
        Ok(d) => d,
        Err(e) => {
            failed(e);
            return watch.end();
        }
    };
    let device_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let desc = RendererDesc::default();
    let renderer = match Renderer::new(gpu, desc) {
        Ok(r) => r,
        Err(e) => {
            failed(format!("renderer: {e}"));
            return watch.end();
        }
    };
    let workers = Workers::start(&renderer);
    let mut stage = Stage::new(gpu, renderer, desc.frames_in_flight);
    if let Err(e) = paths_ready(&mut stage.renderer) {
        // Counted before the teardown, which gets its own clock, since a failed driver can
        // hang it.
        failed(e);
        watch.watch(TEARDOWN, budget.deadline);
        drop(stage);
        drop(workers);
        return watch.end();
    }
    let startup_seconds = started.elapsed().as_secs_f64();
    log::info!(
        "device in {device_seconds:.2} s, renderer and path kernels in {startup_seconds:.2} s"
    );

    let mut masks = Vec::new();
    let mut timings = Vec::new();
    let mut ran = picked.len();
    for (i, scene) in picked.iter().enumerate() {
        watch.watch(&scene.name(), budget.deadline);
        // A scene that fails before its record leaves none, not the last run's.
        let _ = std::fs::remove_dir_all(records(&out, &scene.path));
        let validation = gpu.validation_messages();
        let rendered = stage.render(scene, budget, &out.join("cook-cache"));
        let mut outcome = match &rendered {
            // A panic measuring one scene fails that scene, not the run.
            Ok(r) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                judge_scene(scene, r, &out)
            }))
            .unwrap_or_else(|_| Outcome::Failed("measuring it panicked (see the log)".into())),
            Err(e) => Outcome::Failed(e.clone()),
        };
        let messages = gpu.validation_messages() - validation;
        if messages > 0 {
            let why = format!("{messages} validation messages (see the log)");
            outcome = failing(outcome, why);
        }
        if gpu.is_lost() {
            outcome = failing(outcome, "the device was lost".into());
        }
        if let Ok(r) = &rendered {
            let ms = |m: usize| r.modes[m].as_ref().map(|m| m.ms_per_frame);
            timings.push(json!({
                "scene": scene.name(),
                "extent": scene.header.extent,
                "cook_seconds": r.cook_seconds,
                "settle_frames": r.settle_frames,
                "reference_ms_per_frame": ms(0),
                "real_time_ms_per_frame": ms(1),
            }));
            if scene.quick() {
                masks.push((
                    scene.name(),
                    r.modes.iter().flatten().fold(0, |u, m| u | m.mask),
                ));
            }
        } else if scene.quick() {
            masks.push((scene.name(), 0));
        }
        watch.done(&scene.name(), &outcome);
        if gpu.is_lost() {
            // What has finished keeps its record; nothing more can render.
            ran = i + 1;
            break;
        }
    }
    watch.watch(PLAYLIST, budget.deadline);
    if gpu.is_lost() {
        not_run(&tally, &picked[ran..], union, &out, "the device was lost");
    } else if union {
        let quick: Vec<&Scene> = all.iter().filter(|s| s.quick()).collect();
        let outcome = masks::check(&quick, &masks);
        tally.lock().unwrap().add(masks::NAME, &outcome);
    }
    let run = json!({
        "complete": args.complete,
        "budget": {
            "frames": budget.frames,
            "warmup": budget.warmup,
            "specialize": budget.specialize,
        },
        "device_seconds": device_seconds,
        "startup_seconds": startup_seconds,
        "scenes": timings,
    });
    let written = write_json(&out.join("run.json"), &run);
    watch.watch(TEARDOWN, budget.deadline);
    if let Err(e) = written {
        tally.lock().unwrap().add(PLAYLIST, &Outcome::Failed(e));
    }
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
    watch.end()
}

/// Where a scene's record and images go: `<path>.run`, so that no scene's sits inside another's.
fn records(out: &Path, path: &str) -> PathBuf {
    out.join(format!("{path}.run"))
}

/// Counts the scenes a run didn't reach, and the mask union if picked, as not assessed, and
/// removes their last records.
fn not_run(tally: &Mutex<Tally>, scenes: &[&Scene], union: bool, out: &Path, why: &str) {
    for scene in scenes {
        let _ = std::fs::remove_dir_all(records(out, &scene.path));
    }
    let outcome = Outcome::Ignored(why.into());
    let mut t = tally.lock().unwrap();
    for scene in scenes {
        t.add(&scene.name(), &outcome);
    }
    if union {
        t.add(masks::NAME, &outcome);
    }
}

/// The test device: every queue kind, the pipeline store and compile records the test runner
/// names.
fn device() -> Result<&'static Device, String> {
    let store = std::env::var_os("ORR_TEST_PIPELINE_STORE").map(PathBuf::from);
    let records = std::env::var_os("ORR_TEST_COMPILE_RECORDS").map(PathBuf::from);
    let desc = DeviceDesc {
        name: "orr-render-test",
        pipeline_store: store.as_deref(),
        compile_records: records.as_deref(),
        queues: QueueRequest {
            render_compute: true,
            async_compute: true,
            copy: true,
            present: true,
        },
        ..DeviceDesc::default()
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

/// The scene's verdicts from what it rendered; writes its record and mean images first.
fn judge_scene(scene: &Scene, rendered: &Rendered, out: &Path) -> Outcome {
    let h = &scene.header;
    let [Some(reference_runs), real_time_runs] = &rendered.modes else {
        return Outcome::Failed("reference mode didn't render".into());
    };
    let [ra, rb] = &reference_runs.runs;
    let orr_mean = Image::mean(&[ra, rb]);
    let real_time_mean = real_time_runs
        .as_ref()
        .map(|r| Image::mean(&[&r.runs[0], &r.runs[1]]));
    let dir = records(out, &scene.path);
    let written = std::fs::create_dir_all(&dir)
        .map_err(|e| format!("{}: {e}", dir.display()))
        .and_then(|()| orr_mean.write_exr(&dir.join("reference.exr")))
        .and_then(|()| match &real_time_mean {
            Some(m) => m.write_exr(&dir.join("real_time.exr")),
            None => Ok(()),
        });
    if let Err(e) = written {
        return Outcome::Failed(e);
    }
    // A run orr renders black or with NaN fails as it is, before anything measures it.
    let runs = [("reference", ra), ("reference", rb)].into_iter().chain(
        real_time_runs
            .iter()
            .flat_map(|r| [("real time", &r.runs[0]), ("real time", &r.runs[1])]),
    );
    for (mode, run) in runs {
        if let Some(why) = unusable(run) {
            return Outcome::Failed(format!("{mode}: a run {why}"));
        }
    }

    let regions = Region::all(&h.regions, h.extent);
    // Reference mode against the oracle, whose own noise adds where it is measured.
    let oracle = match (h.furnace, h.karma.is_some()) {
        (Some(radiance), _) => Ok((Image::constant(h.extent, [radiance as f32; 3]), None)),
        (None, true) => match Reference::load(scene) {
            Ok(r) => {
                let mean = r.mean();
                match unusable(&mean) {
                    Some(why) => Err(Verdict::Fail(format!("the reference {why}"))),
                    None => {
                        // The mean's noise from its halves: the even replicas and the odd.
                        let half = |k| {
                            Image::mean(&r.replicas.iter().skip(k).step_by(2).collect::<Vec<_>>())
                        };
                        let noise = measure(&half(0), &half(1), &mean, &regions, None);
                        Ok((mean, Some(noise)))
                    }
                }
            }
            // A checkout may not have rendered its references yet; a release must have.
            Err(Missing::Absent) if local() => {
                Err(Verdict::NotAssessed("no reference renders".into()))
            }
            Err(Missing::Absent) => {
                Err(Verdict::Fail("the release has no reference renders".into()))
            }
            Err(Missing::Broken(why)) => Err(Verdict::Fail(format!("broken reference: {why}"))),
        },
        (None, false) => unreachable!("the header names an oracle"),
    };
    let reference_thresholds = thresholds(REFERENCE, h.gates.reference.as_ref());
    let (reference_measured, reference_verdict) = match oracle {
        Ok((truth, noise)) => {
            let measured = measure(ra, rb, &truth, &regions, noise.as_ref());
            let verdict = judge(&measured, &reference_thresholds);
            (Some(measured), verdict)
        }
        Err(v) => (None, v),
    };

    // Real time against orr's reference mean, whose noise adds to its own.
    let real_time_thresholds = thresholds(REAL_TIME, h.gates.real_time.as_ref());
    let (real_time_measured, real_time_verdict) = match real_time_runs {
        Some(runs) => {
            let plain: Vec<Region> = regions
                .iter()
                .map(|r| Region {
                    expect: None,
                    ..r.clone()
                })
                .collect();
            let noise = measure(ra, rb, &orr_mean, &plain, None);
            let [ta, tb] = &runs.runs;
            let measured = measure(ta, tb, &orr_mean, &plain, Some(&noise));
            let verdict = judge(&measured, &real_time_thresholds);
            (Some(measured), verdict)
        }
        None => (None, Verdict::NotAssessed(rendered.skipped.join("; "))),
    };

    let outcome = combine(&[
        ("reference", &reference_verdict),
        ("real time", &real_time_verdict),
    ]);
    let mode = |runs: Option<&scene::ModeRuns>, thresholds, measured, verdict| {
        json!({
            "verdict": verdict,
            "thresholds": thresholds,
            "measured": measured,
            "ms_per_frame": runs.map(|r| r.ms_per_frame),
            "path_mask": runs.map(|r| format!("{:#018x}", r.mask)),
        })
    };
    let record = json!({
        "scene": scene.name(),
        "cook_seconds": rendered.cook_seconds,
        "settle_frames": rendered.settle_frames,
        "reference": mode(Some(reference_runs), reference_thresholds, reference_measured, reference_verdict),
        "real_time": mode(real_time_runs.as_ref(), real_time_thresholds, real_time_measured, real_time_verdict),
    });
    match write_json(&dir.join("record.json"), &record) {
        Ok(()) => outcome,
        Err(e) => failing(outcome, e),
    }
}

/// A mode's thresholds: orr's, with the header's override.
fn thresholds(defaults: Thresholds, header: Option<&Override>) -> Thresholds {
    header.map_or(defaults, |o| o.apply(defaults))
}

/// One outcome from the modes' verdicts: failed if any failed, with every reason, else not
/// assessed if any was.
fn combine(verdicts: &[(&str, &Verdict)]) -> Outcome {
    let mut failed = Vec::new();
    let mut unassessed = Vec::new();
    for (mode, v) in verdicts {
        match v {
            Verdict::Fail(why) => failed.push(format!("{mode}: {why}")),
            Verdict::NotAssessed(why) => unassessed.push((*mode, why)),
            Verdict::Pass => {}
        }
    }
    if failed.is_empty() {
        if unassessed.is_empty() {
            return Outcome::Ok;
        }
        let unassessed = unassessed.iter().map(|(m, why)| format!("{m}: {why}"));
        return Outcome::Ignored(listed(unassessed));
    }
    let unassessed = unassessed
        .iter()
        .map(|(m, why)| format!("{m}: not assessed, {why}"));
    Outcome::Failed(listed(failed.into_iter().chain(unassessed)))
}

/// Reasons one to a line under the test's, as the tally indents a reason.
fn listed(reasons: impl Iterator<Item = String>) -> String {
    reasons.collect::<Vec<_>>().join("\n    ")
}

/// `outcome` with `failure` added: a failure beside its other reasons.
fn failing(outcome: Outcome, failure: String) -> Outcome {
    match outcome {
        Outcome::Failed(why) => Outcome::Failed(listed([why, failure].into_iter())),
        Outcome::Ignored(why) => Outcome::Failed(listed(
            [failure, format!("not assessed, {why}")].into_iter(),
        )),
        Outcome::Ok => Outcome::Failed(failure),
    }
}

fn write_json(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(path.parent().unwrap_or(path))
        .and_then(|()| std::fs::write(path, text + "\n"))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Adds `outcome` as the only test and ends a run that has no watchdog yet.
fn finish(tally: &Mutex<Tally>, name: &str, outcome: Outcome) -> ExitCode {
    tally.lock().unwrap().add(name, &outcome);
    done(tally)
}

fn done(tally: &Mutex<Tally>) -> ExitCode {
    if tally.lock().unwrap().finish() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Fails a scene that runs past its deadline and ends the run with the summary, since a stuck
/// GPU or loader can't be taken back.
struct Watchdog {
    tally: Arc<Mutex<Tally>>,
    current: Arc<Mutex<Option<(String, Duration, Instant)>>>,
}

impl Watchdog {
    fn start(tally: Arc<Mutex<Tally>>) -> Self {
        let current: Arc<Mutex<Option<(String, Duration, Instant)>>> = Arc::default();
        let (watched, summary) = (Arc::clone(&current), Arc::clone(&tally));
        std::thread::Builder::new()
            .name("render watchdog".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    // The tally's lock first, as [`Watchdog::done`] takes it, so a scene
                    // that ends now isn't counted twice.
                    let mut t = summary.lock().unwrap();
                    let over = watched
                        .lock()
                        .unwrap()
                        .as_ref()
                        .filter(|(.., by)| Instant::now() > *by)
                        .map(|(name, deadline, _)| (name.clone(), *deadline));
                    if let Some((name, deadline)) = over {
                        let why = format!("still running after {deadline:?}");
                        t.add(&name, &Outcome::Failed(why));
                        t.finish();
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        // Without unwinding or exit handlers, which a stuck driver can hang.
                        std::process::abort();
                    }
                }
            })
            .expect("spawning the watchdog");
        Self { tally, current }
    }

    fn watch(&self, name: &str, deadline: Duration) {
        let by = Instant::now() + deadline;
        *self.current.lock().unwrap() = Some((name.to_owned(), deadline, by));
    }

    /// Counts the scene's outcome, which stops its clock.
    fn done(&self, name: &str, outcome: &Outcome) {
        let mut t = self.tally.lock().unwrap();
        *self.current.lock().unwrap() = None;
        t.add(name, outcome);
    }

    /// Stops the clock and prints the summary, under one lock so the summary is the only one.
    fn end(&self) -> ExitCode {
        let t = self.tally.lock().unwrap();
        *self.current.lock().unwrap() = None;
        if t.finish() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        }
    }
}

/// Loading worker threads, one per hardware thread but the one that renders, two at least.
struct Workers {
    loading: Arc<orr::Loading>,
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

/// Logs to stderr, where the test runner keeps it with the test's output.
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
