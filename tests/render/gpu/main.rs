//! The render area's scenes on the GPU: each rendered by orr twice in reference mode and twice in
//! real time without reconstruction, then gated against its oracle and, in real time, against
//! orr's own reference mean. Each scene's record and mean images go to `target/render/<path>.run/`,
//! and the run's timings to `target/render/run.json`.
//!
//! `cargo run -p xtask -- test render -- [FILTER...] [--complete]`: a filter picks scenes by id,
//! path or tag; `--complete` runs the complete playlist with its budget. `ORR_PLAYLISTS` names a
//! directory of local playlists to run instead of the pinned ones.

mod masks;
mod scene;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use orr::orr_gpu::{Device, DeviceDesc, QueueRequest};
use orr::{Renderer, RendererDesc};
use serde_json::json;
use tests::render::gates::{Noise, Region, Verdict, judge, measure, noise, unusable};
use tests::render::image::Image;
use tests::render::playlist::workspace_root;
use tests::render::reference::{Missing, Reference};
use tests::render::run::{Args, Outcome, Tally};
use tests::render::scene::{Oracle, Scene};
use tests::render::{Files, local, scenes};

use scene::{Budget, COMPLETE, ModeRuns, QUICK, Rendered, Stage};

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
    let watch = Watchdog::start();
    let files = if args.list {
        Files::Headers
    } else {
        Files::All
    };
    let (all, broken) = match scenes(args.complete, files) {
        Ok(Some(s)) => s,
        Ok(None) => {
            watch.done(PLAYLIST, &Outcome::Ignored("nothing pinned".into()));
            return watch.end();
        }
        Err(e) => {
            watch.done(PLAYLIST, &Outcome::Failed(e));
            return watch.end();
        }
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
    // A test that ends before its record leaves none, not the last run's.
    let paths = picked
        .iter()
        .map(|s| &s.path)
        .chain(broken.iter().map(|b| &b.path));
    for path in paths {
        let _ = std::fs::remove_dir_all(records(&out, path));
    }
    for b in &broken {
        watch.add(&b.path, &Outcome::Failed(b.error.clone()));
    }
    // The union is the quick playlist's: it needs every one of its scenes' masks, so it's only
    // assessed when they all render.
    let unpicked: Vec<String> = all
        .iter()
        .filter(|q| !picked.iter().any(|p| std::ptr::eq(*p, *q)))
        .map(Scene::name)
        .collect();
    let union = union && {
        if args.complete {
            let why = "the quick playlist's run checks it".to_owned();
            watch.add(masks::NAME, &Outcome::Ignored(why));
        } else if !unpicked.is_empty() {
            let why = format!("it needs {} picked too", unpicked.join(", "));
            watch.add(masks::NAME, &Outcome::Ignored(why));
        }
        !args.complete && unpicked.is_empty()
    };
    let budget = if args.complete { COMPLETE } else { QUICK };
    let quick: Vec<&Scene> = all.iter().collect();
    let union = union.then_some(quick.as_slice());
    if picked.is_empty() {
        if let Some(quick) = union {
            count_union(&watch, quick, Some(&[]));
        }
    } else {
        render(&watch, &picked, union, budget, args.complete, &out);
    }
    watch.end()
}

/// Counts the mask union of `quick`, the quick scenes, from their masks; `None` when startup
/// failed.
fn count_union(watch: &Watchdog, quick: &[&Scene], masks: Option<&[(String, u64)]>) {
    let outcome = match masks {
        None if !quick.is_empty() => Outcome::Ignored("startup failed".into()),
        masks => masks::check(quick, masks.unwrap_or_default()),
    };
    watch.add(masks::NAME, &outcome);
}

/// Starts the renderer, renders and judges `picked`, counts the mask union of `union`'s quick
/// scenes if picked, writes the run's timings and tears down. Everything is counted before the
/// teardown, which a failed driver can hang.
fn render(
    watch: &Watchdog,
    picked: &[&Scene],
    union: Option<&[&Scene]>,
    budget: Budget,
    complete: bool,
    out: &Path,
) {
    let _ = std::fs::remove_file(out.join("run.json"));
    watch.watch(PLAYLIST, STARTUP_DEADLINE);
    let failed = |e: String| {
        watch.done(PLAYLIST, &Outcome::Failed(e));
        not_run(watch, picked, "startup failed");
        if let Some(quick) = union {
            count_union(watch, quick, None);
        }
    };
    let started = Instant::now();
    let gpu = match device() {
        Ok(d) => d,
        Err(e) => {
            failed(e);
            return;
        }
    };
    let device_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let desc = RendererDesc::default();
    let renderer = match Renderer::new(gpu, desc) {
        Ok(r) => r,
        Err(e) => {
            failed(format!("renderer: {e}"));
            return;
        }
    };
    let workers = Workers::start(&renderer);
    let mut stage = Stage::new(gpu, renderer, desc.frames_in_flight);
    if let Err(e) = paths_ready(&mut stage.renderer) {
        failed(e);
        watch.watch(TEARDOWN, budget.deadline);
        drop(stage);
        drop(workers);
        return;
    }
    let startup_seconds = started.elapsed().as_secs_f64();
    log::info!(
        "device in {device_seconds:.2} s, renderer and path kernels in {startup_seconds:.2} s"
    );

    let mut masks = Vec::new();
    let mut timings = Vec::new();
    for (i, scene) in picked.iter().enumerate() {
        watch.watch(&scene.name(), budget.deadline);
        let validation = gpu.validation_messages();
        let rendered = stage.render(scene, budget, &out.join("cook-cache"));
        let mut outcome = match &rendered {
            // A panic measuring one scene fails that scene, not the run.
            Ok(r) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                judge_scene(scene, r, out)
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
            let real_time = r.real_time.as_ref().ok();
            timings.push(json!({
                "scene": scene.name(),
                "extent": scene.header.extent,
                "cook_seconds": r.cook_seconds,
                "settle_frames": [r.reference.settle_frames, real_time.map(|m| m.settle_frames)],
                "reference_ms_per_frame": r.reference.ms_per_frame,
                "real_time_ms_per_frame": real_time.map(|m| m.ms_per_frame),
            }));
            let mask = real_time.map_or(0, |m| m.mask) | r.reference.mask;
            masks.push((scene.name(), mask));
        }
        watch.done(&scene.name(), &outcome);
        if gpu.is_lost() {
            // What has finished keeps its record; nothing more can render.
            not_run(watch, &picked[i + 1..], "the device was lost");
            break;
        }
    }
    if let Some(quick) = union {
        count_union(watch, quick, Some(&masks));
    }
    watch.watch(PLAYLIST, budget.deadline);
    let run = json!({
        "complete": complete,
        "budget": {
            "frames": budget.frames,
            "warmup": budget.warmup,
            "specialize": budget.specialize,
        },
        "device_seconds": device_seconds,
        "startup_seconds": startup_seconds,
        "scenes": timings,
    });
    if let Err(e) = write_json(&out.join("run.json"), &run) {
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
}

/// Where a scene's record and images go: `<path>.run`, so that no scene's sits inside another's.
fn records(out: &Path, path: &str) -> PathBuf {
    out.join(format!("{path}.run"))
}

/// Counts the scenes a run didn't reach as not assessed.
fn not_run(watch: &Watchdog, scenes: &[&Scene], why: &str) {
    for scene in scenes {
        watch.add(&scene.name(), &Outcome::Ignored(why.into()));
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
    let [ra, rb] = &rendered.reference.runs;
    let orr_mean = Image::mean(&[ra, rb]);
    let real_time = rendered.real_time.as_ref().ok();
    let real_time_mean = real_time.map(|r| Image::mean(&[&r.runs[0], &r.runs[1]]));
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
        real_time
            .iter()
            .flat_map(|r| [("real time", &r.runs[0]), ("real time", &r.runs[1])]),
    );
    for (mode, run) in runs {
        if let Some(why) = unusable(run) {
            return Outcome::Failed(format!("{mode}: a run {why}"));
        }
    }
    let regions = Region::all(&h.regions, h.extent);
    let [reference_thresholds, real_time_thresholds] = h.gates.thresholds();
    // Reference mode against the oracle, whose own noise adds where it is measured.
    let oracle = match h.oracle {
        Oracle::Furnace(radiance) => Ok((Image::constant(h.extent, [radiance as f32; 3]), None)),
        Oracle::Karma => karma(scene, &regions),
    };
    let (reference_measured, reference_verdict) = match oracle {
        Ok((truth, noise)) => {
            let measured = measure(ra, rb, &truth, &regions, noise.as_ref());
            let verdict = judge(&measured, &reference_thresholds);
            (Some(measured), verdict)
        }
        Err(v) => (None, v),
    };

    // Real time against orr's reference mean, whose noise adds to its own.
    let (real_time_measured, real_time_verdict) = match &rendered.real_time {
        Ok(_) if let Some(why) = unusable(&orr_mean) => {
            (None, Verdict::Fail(format!("reference mode's mean {why}")))
        }
        Ok(runs) => {
            // A color region keeps its closed form: the real-time path's own quantization is
            // what it judges.
            let plain: Vec<Region> = regions
                .iter()
                .map(|r| Region {
                    expect: r.expect.filter(|_| r.white.is_some()),
                    ..r.clone()
                })
                .collect();
            let reference_noise = noise(ra, rb, &orr_mean, &plain);
            let [ta, tb] = &runs.runs;
            let measured = measure(ta, tb, &orr_mean, &plain, Some(&reference_noise));
            let verdict = judge(&measured, &real_time_thresholds);
            (Some(measured), verdict)
        }
        Err(why) => (None, Verdict::NotAssessed(why.clone())),
    };

    let outcome = combine(&[
        ("reference", &reference_verdict),
        ("real time", &real_time_verdict),
    ]);
    let mode = |runs: Option<&ModeRuns>, thresholds, measured, verdict| {
        json!({
            "verdict": verdict,
            "thresholds": thresholds,
            "measured": measured,
            "settle_frames": runs.map(|r| r.settle_frames),
            "ms_per_frame": runs.map(|r| r.ms_per_frame),
            "path_mask": runs.map(|r| format!("{:#018x}", r.mask)),
        })
    };
    let record = json!({
        "scene": scene.name(),
        "cook_seconds": rendered.cook_seconds,
        "reference": mode(Some(&rendered.reference), reference_thresholds, reference_measured, reference_verdict),
        "real_time": mode(real_time, real_time_thresholds, real_time_measured, real_time_verdict),
    });
    match write_json(&dir.join("record.json"), &record) {
        Ok(()) => outcome,
        Err(e) => failing(outcome, e),
    }
}

/// The mean of the scene's Karma renders and its noise, or the verdict when they can't be used.
fn karma(scene: &Scene, regions: &[Region]) -> Result<(Image, Option<Noise>), Verdict> {
    let reference = match Reference::load(scene) {
        Ok(r) => r,
        // A checkout may not have rendered its references yet; a release must have.
        Err(Missing::Absent) if local() => {
            let why = "the playlist lists no reference renders".to_owned();
            return Err(Verdict::NotAssessed(why));
        }
        Err(Missing::Absent) => {
            return Err(Verdict::Fail("the release has no reference renders".into()));
        }
        Err(Missing::Broken(why)) => return Err(Verdict::Fail(format!("broken reference: {why}"))),
    };
    let mean = reference.mean();
    if let Some(why) = unusable(&mean) {
        return Err(Verdict::Fail(format!("the reference {why}")));
    }
    // The mean's noise from its halves: the even replicas and the odd.
    let half = |k| {
        let replicas: Vec<&Image> = reference.replicas.iter().skip(k).step_by(2).collect();
        Image::mean(&replicas)
    };
    let noise = noise(&half(0), &half(1), &mean, regions);
    Ok((mean, Some(noise)))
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
fn listed(reasons: impl IntoIterator<Item = String>) -> String {
    reasons.into_iter().collect::<Vec<_>>().join("\n    ")
}

/// `outcome` with `failure` added: a failure beside its other reasons.
fn failing(outcome: Outcome, failure: String) -> Outcome {
    match outcome {
        Outcome::Failed(why) => Outcome::Failed(listed([why, failure])),
        Outcome::Ignored(why) => Outcome::Failed(listed([failure, format!("not assessed, {why}")])),
        Outcome::Ok => Outcome::Failed(failure),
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
                        w.tally.add(&name, &Outcome::Failed(why));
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
        self.state.lock().unwrap().tally.add(name, outcome);
    }

    /// Counts the outcome of the test on the clock, which stops it.
    fn done(&self, name: &str, outcome: &Outcome) {
        let mut w = self.state.lock().unwrap();
        w.current = None;
        w.tally.add(name, outcome);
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
