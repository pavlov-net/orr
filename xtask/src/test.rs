//! Builds the tests once, then runs the targets that need no GPU under cargo-nextest, a process
//! per test, and the rest directly, a few at a time.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::env;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, ExitStatus, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::compiles::{self, Records};
use crate::load;

const HELP: &str = "\
Builds the tests once, then runs the targets that need no GPU under cargo-nextest, a process
per test with .config/nextest.toml's settings, and then the rest directly, a few at a time.

usage: cargo run -p xtask -- test [OPTIONS] [FILTER...] [-- TEST_ARGS...]

  FILTER         run only targets whose name contains it, such as lighting_suite.path,
                 orr_cook. or doc; the name of an area of the tests package runs only
                 the targets in that area's directory
  --skip FILTER  leave out the targets FILTER would run; repeatable
  --fast         leave out the slow targets
  --no-gpu       leave out the targets that need a GPU or a display
  --complete     run the render area's complete playlist with its budget, not the quick one
  --jobs N       targets to run directly at once (default 3)
  --list         print the selected targets and stop
  TEST_ARGS      passed to every test executable and to nextest, which takes only libtest's
                 test filters, --ignored, --include-ignored and --nocapture

nextest reads its settings from .config/nextest.toml and its NEXTEST_ variables:
NEXTEST_PROFILE=ci also prints every test's time and writes target/nextest/ci/junit.xml, and
NEXTEST_TEST_THREADS sets how many tests run at once.

Before it builds, it fetches the render playlists the selected render targets read, where they
aren't yet; `cargo run -p setup` fetches everything else the build and tests read.

When a selected target needs a GPU, it then compiles into the kernel store the code of every
module the build scripts list, in the variant a device asks for (see `kernels --help`), which
the test processes would each compile on first use.

ORR_TEST_WRAPPER is a command, split on spaces, that every test executable runs under,
under nextest as the host's target runner. It is the place for a time limit: the runner
sets none. Doc tests run without it.

ORR_TEST_PIPELINE_STORE is the directory where test devices keep compiled pipelines, shared
by targets, worktrees and commits. It defaults to target/test-pipelines in the main checkout.

nextest prints its tests' results as they finish. Each target run directly writes its output
to target/test-logs/<target>.log, and a line for each pipeline its test devices create,
compiled or from a cache, in orr_gpu::CompileRecord's format, to
target/test-logs/<target>.compiles, which ORR_TEST_COMPILE_RECORDS names to them. The
summary lists the costliest of the run's compiles and how busy the machine was. Exits 0 when
every selected target passes, 1 when one fails, and 2 when the tests can't be built or run;
compile times never fail a run.
";

/// More GPU runs at once have coincided with device resets, and gain little: the driver's
/// pipeline compiles dominate and already use many threads.
const DEFAULT_JOBS: usize = 3;

/// Targets that take much longer than the rest, longest first. They start first, so the
/// run doesn't end on one of them, and `--fast` leaves them out.
const SLOW: &[&str] = &[
    "lighting_suite.linked",
    "tests.scene",
    "orr_examples.screenshots",
    "lighting_suite.dielectric",
    "tests.shaders_gpu",
    "lighting_suite.media",
    "lighting_suite.subsurface",
    "lighting_suite.world_cache",
    "atmosphere_suite.rendered_medium",
    "lighting_suite.path",
    "lighting_suite.alpha",
    "lighting_suite.guides",
    "orr_atmosphere.reference",
];

/// Packages whose integration tests all need a GPU. Their libraries' tests don't.
const GPU_PACKAGES: &[&str] = &["atmosphere_suite", "lighting_suite"];

/// The other targets that need a GPU, or for the `orr_window` watches, a real display.
const GPU_TARGETS: &[&str] = &[
    "orr_examples.screenshots",
    "lighting_math.gpu",
    "orr_dlss.fg",
    "orr_dlss.mock",
    "orr_dlss.rr",
    "orr_metalfx.conventions",
    "orr_metalfx.interpolation",
    "orr_metalfx.lib",
    "orr_window.appkit_watch",
    "orr_window.display_watch",
    "shader_math.gpu",
];

/// The suffix of the [`AREA_PACKAGE`] targets that need no GPU, `<area>_cpu`. Every other
/// target of the package needs one, or a display.
const CPU_AREA_TARGET: &str = "_cpu";

fn needs_gpu(name: &str) -> bool {
    GPU_TARGETS.contains(&name)
        || name.split_once('.').is_some_and(|(package, target)| {
            target != "lib"
                && (GPU_PACKAGES.contains(&package)
                    || package == AREA_PACKAGE && !target.ends_with(CPU_AREA_TARGET))
        })
}

/// Whether nextest runs the target: it needs no GPU, and the workspace pass builds it. Run a
/// process per test, a GPU target would create a device for every test, so those run directly, a
/// process per target.
fn under_nextest(name: &str) -> bool {
    !needs_gpu(name) && workspace_pass_builds(name)
}

/// Whether the workspace pass builds the target, not a pass of its own.
fn workspace_pass_builds(name: &str) -> bool {
    PASSES.iter().all(|p| p.only != Some(name))
}

/// The package whose test targets are grouped into areas, one directory each.
const AREA_PACKAGE: &str = "tests";

/// What the workspace pass and the doc tests build.
const WORKSPACE: &[&str] = &["--workspace", "--features", "lighting_math/gpu"];

/// One `cargo test --no-run`.
struct Pass {
    args: &'static [&'static str],
    /// The one target this pass is for. Without it the pass builds every selected target.
    only: Option<&'static str>,
}

/// Features the workspace build leaves off are turned on here. The workspace pass enables
/// the ones that only add tests; features that replace behavior get a pass of their own,
/// whose target takes the place of the workspace pass's build. Every pass selects the whole
/// workspace, so dependencies resolve to the same features and build once.
const PASSES: &[Pass] = &[
    Pass {
        args: WORKSPACE,
        only: None,
    },
    Pass {
        args: &[
            "--workspace",
            "--features",
            "lighting_math/gpu,orr_dlss/mock",
            "--test",
            "mock",
        ],
        only: Some("orr_dlss.mock"),
    },
];

/// The name of the doc tests' job. `cargo test` runs them, for the whole workspace.
const DOC: &str = "doc";

struct Options {
    filters: Vec<String>,
    skips: Vec<String>,
    /// The area of each [`AREA_PACKAGE`] target, by target name.
    areas: BTreeMap<String, String>,
    fast: bool,
    /// The render area's complete playlist.
    complete: bool,
    no_gpu: bool,
    jobs: usize,
    list: bool,
    test_args: Vec<String>,
}

impl Options {
    fn parse(args: Vec<String>) -> Result<Option<Self>, String> {
        let mut options = Self {
            filters: Vec::new(),
            skips: Vec::new(),
            areas: BTreeMap::new(),
            fast: false,
            complete: false,
            no_gpu: false,
            jobs: DEFAULT_JOBS,
            list: false,
            test_args: Vec::new(),
        };
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => return Ok(None),
                "--fast" => options.fast = true,
                "--complete" => options.complete = true,
                "--no-gpu" => options.no_gpu = true,
                "--list" => options.list = true,
                "--skip" => options
                    .skips
                    .push(args.next().ok_or("--skip needs a filter")?),
                "--jobs" => {
                    options.jobs = args
                        .next()
                        .and_then(|n| n.parse().ok())
                        .filter(|&n| n > 0)
                        .ok_or("--jobs needs a positive number")?;
                }
                "--" => options.test_args.extend(args.by_ref()),
                flag if flag.starts_with('-') => return Err(format!("unknown option {flag}")),
                _ => options.filters.push(arg),
            }
        }
        Ok(Some(options))
    }

    /// Whether `filter` picks the target `name`: an area's name picks that area's targets,
    /// not every target whose name contains it.
    fn picks(&self, filter: &str, name: &str) -> bool {
        if self.areas.values().any(|area| area == filter) {
            self.areas.get(name).is_some_and(|area| area == filter)
        } else {
            name.contains(filter)
        }
    }

    fn selects(&self, name: &str) -> bool {
        (self.filters.is_empty() || self.filters.iter().any(|f| self.picks(f, name)))
            && !self.skips.iter().any(|f| self.picks(f, name))
            && !(self.fast && SLOW.contains(&name))
            && !(self.no_gpu && needs_gpu(name))
    }

    fn narrowed(&self) -> bool {
        self.fast || self.no_gpu || !self.filters.is_empty() || !self.skips.is_empty()
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Lib,
    Bin,
    Test,
    Example,
    Bench,
    BuildScript,
}

/// A target `cargo test` runs.
struct Target {
    name: String,
    package: String,
    kind: Kind,
    /// The name cargo selects it by.
    cargo_name: String,
    dir: PathBuf,
    required_features: Vec<String>,
    exe: Option<PathBuf>,
}

impl Target {
    /// nextest's name for the target's test binary; build scripts have none.
    fn binary_id(&self) -> Option<String> {
        let (package, name) = (&self.package, &self.cargo_name);
        Some(match self.kind {
            Kind::Lib => package.clone(),
            Kind::Test => format!("{package}::{name}"),
            Kind::Bin => format!("{package}::bin/{name}"),
            Kind::Example => format!("{package}::example/{name}"),
            Kind::Bench => format!("{package}::bench/{name}"),
            Kind::BuildScript => return None,
        })
    }
}

struct Workspace {
    root: PathBuf,
    logs: PathBuf,
    /// Package names by package id.
    packages: BTreeMap<String, String>,
    /// Every feature each package declares.
    features: BTreeMap<String, BTreeSet<String>>,
    targets: Vec<Target>,
    /// The area of each [`AREA_PACKAGE`] target, by target name.
    areas: BTreeMap<String, String>,
    /// Library, binary and test targets marked `test = false`.
    untested: Vec<String>,
    /// Examples and benches, which `cargo test` doesn't run.
    not_tests: usize,
}

impl Workspace {
    fn selected<'a>(&'a self, options: &'a Options) -> impl Iterator<Item = &'a Target> {
        self.targets
            .iter()
            .filter(move |t| options.selects(&t.name))
    }
}

fn kind_of(target: &Value) -> Kind {
    match target["kind"][0].as_str() {
        Some("test") => Kind::Test,
        Some("bin") => Kind::Bin,
        Some("example") => Kind::Example,
        Some("bench") => Kind::Bench,
        Some("custom-build") => Kind::BuildScript,
        _ => Kind::Lib,
    }
}

fn target_name(package: &str, target: &Value) -> String {
    let name = target["name"].as_str().unwrap_or_default();
    match kind_of(target) {
        Kind::Lib => format!("{package}.lib"),
        Kind::Bin => format!("{package}.bin.{name}"),
        Kind::Test => format!("{package}.{name}"),
        Kind::Example | Kind::Bench | Kind::BuildScript => format!("{package}.other.{name}"),
    }
}

/// The area of an [`AREA_PACKAGE`] test target: the directory under the package that holds
/// its source, `render` for `render/main.rs`.
fn area_of(package: &str, dir: &Path, target: &Value) -> Option<String> {
    if package != AREA_PACKAGE || !matches!(kind_of(target), Kind::Test) {
        return None;
    }
    let source = Path::new(target["src_path"].as_str()?)
        .strip_prefix(dir)
        .ok()?;
    let mut parts = source.components();
    let area = parts.next()?;
    parts.next()?;
    Some(area.as_os_str().to_str()?.to_owned())
}

fn strings(value: &Value) -> Vec<String> {
    let items = value.as_array().map_or_default(Vec::as_slice);
    items
        .iter()
        .filter_map(|s| s.as_str().map(str::to_owned))
        .collect()
}

pub(crate) fn cargo() -> Command {
    Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}

/// `cargo metadata` of the workspace's own packages.
pub(crate) fn metadata() -> Result<Value, String> {
    let output = cargo()
        .args(["metadata", "--no-deps", "--locked", "--format-version=1"])
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!("cargo metadata: {}", output.status));
    }
    serde_json::from_slice(&output.stdout).map_err(|e| format!("cargo metadata: {e}"))
}

fn workspace() -> Result<Workspace, String> {
    let meta = metadata()?;
    let mut ws = Workspace {
        root: meta["workspace_root"].as_str().unwrap_or(".").into(),
        logs: Path::new(meta["target_directory"].as_str().unwrap_or("target")).join("test-logs"),
        packages: BTreeMap::new(),
        features: BTreeMap::new(),
        targets: Vec::new(),
        areas: BTreeMap::new(),
        untested: Vec::new(),
        not_tests: 0,
    };
    for package in meta["packages"].as_array().into_iter().flatten() {
        let name = package["name"].as_str().unwrap_or_default();
        let id = package["id"].as_str().unwrap_or_default();
        ws.packages.insert(id.to_owned(), name.to_owned());
        let declared = package["features"].as_object().into_iter().flatten();
        ws.features.insert(
            name.to_owned(),
            declared
                .map(|(feature, _)| feature.clone())
                .filter(|feature| feature != "default")
                .collect(),
        );
        let manifest = Path::new(package["manifest_path"].as_str().unwrap_or_default());
        let dir = manifest.parent().unwrap_or(manifest);
        for target in package["targets"].as_array().into_iter().flatten() {
            let kind = kind_of(target);
            if target["test"].as_bool() == Some(true) {
                let target_name = target_name(name, target);
                if let Some(area) = area_of(name, dir, target) {
                    ws.areas.insert(target_name.clone(), area);
                }
                ws.targets.push(Target {
                    name: target_name,
                    package: name.to_owned(),
                    kind,
                    cargo_name: target["name"].as_str().unwrap_or_default().to_owned(),
                    dir: dir.to_owned(),
                    required_features: strings(&target["required-features"]),
                    exe: None,
                });
            } else {
                match kind {
                    Kind::Lib | Kind::Bin | Kind::Test => {
                        ws.untested.push(target_name(name, target));
                    }
                    Kind::Example | Kind::Bench => ws.not_tests += 1,
                    Kind::BuildScript => {}
                }
            }
        }
    }
    Ok(ws)
}

/// The features the workspace pass turns on in each workspace package, by package name.
fn features_on(ws: &Workspace) -> Result<BTreeMap<String, BTreeSet<String>>, String> {
    let features: Vec<&str> = WORKSPACE
        .iter()
        .copied()
        .filter(|a| *a != "--workspace")
        .collect();
    let output = cargo()
        .args(["metadata", "--locked", "--format-version=1"])
        .args(features)
        .current_dir(&ws.root)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!("cargo metadata: {}", output.status));
    }
    let meta: Value =
        serde_json::from_slice(&output.stdout).map_err(|e| format!("cargo metadata: {e}"))?;
    Ok(meta["resolve"]["nodes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|node| {
            let name = ws.packages.get(node["id"].as_str()?)?;
            Some((
                name.clone(),
                strings(&node["features"]).into_iter().collect(),
            ))
        })
        .collect())
}

/// Cargo's target selection for the selected targets.
fn selection(targets: &[&Target]) -> Vec<String> {
    let mut args = BTreeSet::new();
    for target in targets {
        let flag = match target.kind {
            Kind::Lib => {
                args.insert(vec!["--lib".to_owned()]);
                continue;
            }
            Kind::Bin => "--bin",
            Kind::Test => "--test",
            Kind::Example => "--example",
            Kind::Bench => "--bench",
            Kind::BuildScript => continue,
        };
        args.insert(vec![flag.to_owned(), target.cargo_name.clone()]);
    }
    args.into_iter().flatten().collect()
}

/// What [`build`] built besides the executables.
struct Built {
    /// The features each package's tests built with.
    features: BTreeMap<String, BTreeSet<String>>,
    /// The kernel manifests the build scripts wrote.
    manifests: BTreeSet<PathBuf>,
}

/// Builds the selected targets and fills in their executables.
fn build(ws: &mut Workspace, options: &Options) -> Result<Built, String> {
    let shared: Vec<&Target> = ws
        .selected(options)
        .filter(|t| workspace_pass_builds(&t.name))
        .collect();
    // With every target selected cargo chooses, so the build also covers what `cargo test`
    // builds without running, such as examples. A named target whose required features the
    // build leaves off fails the build, where cargo skips it unnamed.
    let narrow = if ws.selected(options).count() < ws.targets.len() {
        let on = features_on(ws)?;
        let named: Vec<&Target> = shared
            .iter()
            .copied()
            .filter(|t| {
                t.required_features
                    .iter()
                    .all(|f| on.get(&t.package).is_some_and(|on| on.contains(f)))
            })
            .collect();
        Some(selection(&named))
    } else {
        None
    };
    let mut exes = BTreeMap::new();
    let mut features: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut manifests = BTreeSet::new();
    for pass in PASSES {
        if pass
            .only
            .map_or(shared.is_empty(), |only| !options.selects(only))
        {
            continue;
        }
        let mut command = cargo();
        command
            .args(["test", "--no-run", "--locked", "--message-format=json"])
            .args(pass.args)
            .current_dir(&ws.root)
            .stdout(Stdio::piped());
        if pass.only.is_none()
            && let Some(narrow) = &narrow
        {
            command.args(narrow);
        }
        let mut child = command.spawn().map_err(|e| format!("cargo test: {e}"))?;
        let stdout = child.stdout.take().ok_or("cargo test: no stdout")?;
        for line in BufReader::new(stdout).lines() {
            let line = line.map_err(|e| format!("cargo test: {e}"))?;
            let Ok(message) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            match message["reason"].as_str() {
                Some("compiler-message") => {
                    eprint!("{}", message["message"]["rendered"].as_str().unwrap_or(""));
                }
                Some("build-script-executed") => {
                    manifests.extend(crate::kernels::manifests_of(&message));
                }
                Some("compiler-artifact") if message["profile"]["test"] == true => {
                    let package = message["package_id"]
                        .as_str()
                        .and_then(|id| ws.packages.get(id));
                    let (Some(package), Some(exe)) = (package, message["executable"].as_str())
                    else {
                        continue;
                    };
                    let name = target_name(package, &message["target"]);
                    if pass.only.is_none_or(|only| only == name) {
                        exes.insert(name, PathBuf::from(exe));
                        features
                            .entry(package.clone())
                            .or_default()
                            .extend(strings(&message["features"]));
                    }
                }
                _ => {}
            }
        }
        let status = child.wait().map_err(|e| format!("cargo test: {e}"))?;
        if !status.success() {
            return Err(format!("the test build failed: {status}"));
        }
    }
    for target in &mut ws.targets {
        target.exe = exes.remove(&target.name);
    }
    Ok(Built {
        features,
        manifests,
    })
}

/// Fails unless cargo-nextest is installed and as new as `.config/nextest.toml` requires,
/// before the build rather than after it.
fn check_nextest() -> Result<(), String> {
    let pins = setup::Pins::load()?;
    let nextest = pins
        .tools
        .get("cargo-nextest")
        .ok_or("Cargo.toml pins no cargo-nextest")?;
    nextest.check("cargo-nextest").map(drop)
}

/// Cargo's runner variable for the host, which nextest runs the tests it builds under.
fn host_runner_var(ws: &Workspace) -> Result<String, String> {
    let output = Command::new(env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
        .args(["--print", "host-tuple"])
        .current_dir(&ws.root)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("rustc: {e}"))?;
    if !output.status.success() {
        return Err(format!("rustc --print host-tuple: {}", output.status));
    }
    let host = String::from_utf8_lossy(&output.stdout)
        .trim()
        .to_uppercase()
        .replace(['-', '.'], "_");
    Ok(format!("CARGO_TARGET_{host}_RUNNER"))
}

/// Fetches the pinned playlists where they aren't yet when a render target runs, so the tests
/// never download and a pin bump needs no separate step.
#[expect(clippy::print_stdout, reason = "it reports what it downloads")]
fn fetch_playlists(ws: &Workspace, options: &Options) -> Result<(), String> {
    let render = ws
        .selected(options)
        .any(|t| t.name.starts_with("tests.render_"));
    if !render || env::var_os(setup::playlist::PLAYLISTS_VAR).is_some() {
        return Ok(());
    }
    for (name, pin) in &setup::Pins::load()?.playlists {
        if pin.fetch(name, setup::playlist::needs(name, options.complete))? {
            println!("fetched playlist {name}");
        }
    }
    Ok(())
}

/// nextest's exit code when its tests ran and some failed.
const NEXTEST_FAILED: i32 = 100;

/// Runs `targets` under nextest, after the build: with the workspace pass's arguments, cargo
/// finds them built. Whether every test passed, or why they didn't all run.
fn run_nextest(
    ws: &Workspace,
    targets: &[&Target],
    test_args: &[String],
    wrapper: &str,
) -> Result<bool, String> {
    // The binaries' filter keeps out the targets cargo's `--lib` selects beyond these.
    let filterset = targets
        .iter()
        .filter_map(|t| t.binary_id())
        .map(|id| format!("binary_id(={id})"))
        .collect::<Vec<_>>()
        .join(" | ");
    let mut command = cargo();
    command
        .args([
            "nextest",
            "run",
            "--locked",
            "--cargo-quiet",
            "--no-tests=pass",
        ])
        .args(WORKSPACE)
        .args(selection(targets))
        .args(["-E", &filterset])
        .arg("--")
        .args(test_args)
        .current_dir(&ws.root)
        .stdin(Stdio::null());
    if !wrapper.is_empty() {
        command.env(host_runner_var(ws)?, wrapper);
    }
    let status = command
        .status()
        .map_err(|e| format!("cargo nextest: {e}"))?;
    match status.code() {
        Some(0) => Ok(true),
        Some(NEXTEST_FAILED) => Ok(false),
        _ => Err(format!("its tests didn't all run: {status}")),
    }
}

struct Job {
    name: String,
    command: Command,
}

/// Asks the render area for its complete playlist: `tests::render::run::COMPLETE_VAR`.
const COMPLETE_VAR: &str = "ORR_RENDER_COMPLETE";

/// Names the directory of the pipeline store to test devices.
const STORE_VAR: &str = "ORR_TEST_PIPELINE_STORE";

/// Names to test devices the file they add a line to for each pipeline they compile.
const RECORDS_VAR: &str = "ORR_TEST_COMPILE_RECORDS";

/// How long the pipeline store keeps a pipeline no worktree has used. Every run marks the files
/// its pipelines come from, so a worktree that runs keeps its pipelines; the rest are kernel
/// versions no worktree builds any more.
const STORE_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// The most the pipeline store keeps, which bounds its disk use when many kernel versions run
/// within [`STORE_AGE`].
const STORE_BYTES: u64 = 16 << 30;

/// The pipeline store test devices share: `STORE_VAR` if set, else one directory for every
/// worktree of the clone, or in the workspace outside a clone. NVIDIA's driver keeps its shader
/// cache per executable file name, and a process can't read the cache of another that is running,
/// so targets that build the same kernels would each compile them, for many minutes.
fn pipeline_store(ws: &Workspace) -> Result<PathBuf, String> {
    if let Some(dir) = env::var_os(STORE_VAR) {
        // Each test runs in its package's directory, which a relative path would follow.
        return std::path::absolute(dir).map_err(|e| format!("{STORE_VAR}: {e}"));
    }
    let git = Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .current_dir(&ws.root)
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| PathBuf::from(String::from_utf8_lossy(&output.stdout).trim()));
    // A tree that isn't a clone has no other worktree to share with.
    let clone = git.as_deref().and_then(Path::parent).unwrap_or(&ws.root);
    Ok(clone.join("target").join("test-pipelines"))
}

/// Each executable runs as under `cargo test`: in its package's directory, with
/// `CARGO_MANIFEST_DIR` and `CARGO_PKG_NAME` set and the dependency directory on `PATH`, and
/// with the pipeline store in `STORE_VAR`.
fn test_job(
    target: &Target,
    exe: &Path,
    store: &Path,
    wrapper: &[String],
    test_args: &[String],
) -> Job {
    let mut command = match wrapper {
        [program, args @ ..] => {
            let mut command = Command::new(program);
            command.args(args).arg(exe);
            command
        }
        [] => Command::new(exe),
    };
    let path = env::var_os("PATH").unwrap_or_default();
    let paths = exe
        .parent()
        .map(Path::to_owned)
        .into_iter()
        .chain(env::split_paths(&path));
    command
        .args(test_args)
        .current_dir(&target.dir)
        .env("CARGO_MANIFEST_DIR", &target.dir)
        .env("CARGO_PKG_NAME", &target.package)
        .env(STORE_VAR, store)
        .env(
            "PATH",
            env::join_paths(paths).unwrap_or_else(|_| OsString::from(&path)),
        );
    Job {
        name: target.name.clone(),
        command,
    }
}

/// Doc tests go through cargo without the wrapper: rustdoc compiles them as they run, which
/// no `--no-run` build can do first, and none of them touches the GPU.
fn doc_job(ws: &Workspace, test_args: &[String]) -> Job {
    let mut command = cargo();
    command
        .args(["test", "--doc", "--locked", "--no-fail-fast"])
        .args(WORKSPACE)
        .current_dir(&ws.root);
    if !test_args.is_empty() {
        command.arg("--").args(test_args);
    }
    Job {
        name: DOC.to_owned(),
        command,
    }
}

/// Slow targets first, longest first, then the rest by name.
fn schedule(jobs: &mut [Job]) {
    let rank = |job: &Job| {
        SLOW.iter()
            .position(|name| *name == job.name)
            .unwrap_or(SLOW.len())
    };
    jobs.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.name.cmp(&b.name)));
}

#[derive(Default, PartialEq, Debug)]
struct LogSummary {
    passed: u64,
    failed: u64,
    ignored: u64,
    /// Each failed test with the indented lines under it, which a target without libtest's
    /// harness prints to say why.
    failed_tests: Vec<(String, Vec<String>)>,
    /// Each other test that has indented lines under it, as its line reads after `test `.
    noted_tests: Vec<(String, Vec<String>)>,
    /// The reports a target names on lines starting `report: `, as the render targets print.
    reports: Vec<String>,
}

/// Adds up libtest's result lines. The doc job prints one per package.
fn read_log(text: &str) -> LogSummary {
    let mut summary = LogSummary::default();
    // Whether the test whose indented lines follow, the last of its list, failed.
    let mut under: Option<bool> = None;
    for line in text.lines() {
        if let Some(detail) = line.strip_prefix("    ")
            && let Some(failed) = under
        {
            let tests = if failed {
                &mut summary.failed_tests
            } else {
                &mut summary.noted_tests
            };
            if let Some((_, details)) = tests.last_mut() {
                details.push(detail.to_owned());
            }
            continue;
        }
        under = None;
        if let Some(report) = line.strip_prefix("report: ") {
            summary.reports.push(report.to_owned());
        } else if let Some(result) = line.strip_prefix("test result: ") {
            for part in result.split(['.', ';']) {
                let mut words = part.split_whitespace();
                let count = words.next().and_then(|n| n.parse::<u64>().ok());
                match (count, words.next()) {
                    (Some(n), Some("passed")) => summary.passed += n,
                    (Some(n), Some("failed")) => summary.failed += n,
                    (Some(n), Some("ignored")) => summary.ignored += n,
                    _ => {}
                }
            }
        } else if let Some(test) = line.strip_prefix("test ") {
            let (failed, name, tests) = match test.strip_suffix(" ... FAILED") {
                Some(name) => (true, name, &mut summary.failed_tests),
                None => (false, test, &mut summary.noted_tests),
            };
            tests.push((name.to_owned(), Vec::new()));
            under = Some(failed);
        }
    }
    summary
        .noted_tests
        .retain(|(_, details)| !details.is_empty());
    summary
}

/// Prints each test with its lines under it, as the summary lists them.
#[expect(clippy::print_stdout, reason = "part of the summary")]
fn print_tests(tests: &[(String, Vec<String>)]) {
    for (test, details) in tests {
        println!("    {test}");
        for detail in details {
            println!("      {detail}");
        }
    }
}

struct Outcome {
    name: String,
    log: PathBuf,
    status: Result<ExitStatus, String>,
    time: Duration,
    summary: LogSummary,
    records: Records,
}

impl Outcome {
    fn ok(&self) -> bool {
        self.status.as_ref().is_ok_and(ExitStatus::success)
    }

    fn describe_status(&self) -> String {
        match &self.status {
            Ok(status) => status.to_string(),
            Err(e) => e.clone(),
        }
    }
}

fn run_job(mut job: Job, logs: &Path) -> Outcome {
    let log = logs.join(format!("{}.log", job.name));
    let records = logs.join(format!("{}.compiles", job.name));
    job.command.env(RECORDS_VAR, &records);
    let start = Instant::now();
    // Test devices add to the records, so this run's start empty.
    let status = File::create(&records)
        .and_then(|_| File::create(&log))
        .and_then(|out| Ok((out.try_clone()?, out)))
        .and_then(|(stdout, stderr)| {
            job.command
                .stdin(Stdio::null())
                .stdout(stdout)
                .stderr(stderr)
                .status()
        })
        .map_err(|e| e.to_string());
    let time = start.elapsed();
    let text = fs::read(&log).unwrap_or_default();
    let records = fs::read(&records).unwrap_or_default();
    Outcome {
        records: compiles::read(&job.name, &String::from_utf8_lossy(&records)),
        name: job.name,
        log,
        status,
        time,
        summary: read_log(&String::from_utf8_lossy(&text)),
    }
}

fn run_jobs(jobs: Vec<Job>, threads: usize, logs: &Path) -> Vec<Outcome> {
    let total = jobs.len();
    let queue = Mutex::new(VecDeque::from(jobs));
    let outcomes = Mutex::new(Vec::with_capacity(total));
    let next = || queue.lock().unwrap().pop_front();
    thread::scope(|scope| {
        for _ in 0..threads.min(total) {
            scope.spawn(|| {
                while let Some(job) = next() {
                    let outcome = run_job(job, logs);
                    let mut outcomes = outcomes.lock().unwrap();
                    println!(
                        "[{:>3}/{total}] {:>7.1} s  {:<6} {}",
                        outcomes.len() + 1,
                        outcome.time.as_secs_f64(),
                        if outcome.ok() { "ok" } else { "FAILED" },
                        outcome.name,
                    );
                    outcomes.push(outcome);
                }
            });
        }
    });
    outcomes.into_inner().unwrap()
}

/// What the run leaves untested, as lines for the summary.
fn skipped(
    ws: &Workspace,
    options: &Options,
    built_features: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<String> {
    let mut lines = Vec::new();
    let mut left_out = usize::from(!options.selects(DOC));
    for target in &ws.targets {
        if !options.selects(&target.name) {
            left_out += 1;
        } else if target.exe.is_none() {
            lines.push(if target.required_features.is_empty() {
                format!("{}: cargo built no executable for it", target.name)
            } else {
                format!(
                    "{}: needs features {}",
                    target.name,
                    target.required_features.join(", ")
                )
            });
        }
    }
    if left_out > 0 {
        lines.push(format!("{left_out} targets left out by the options"));
    }
    for name in &ws.untested {
        lines.push(format!("{name}: test = false in its manifest"));
    }
    if !options.narrowed() {
        let off: Vec<String> = ws
            .features
            .iter()
            .flat_map(|(package, declared)| {
                let on = built_features.get(package);
                declared
                    .iter()
                    .filter(move |f| on.is_none_or(|on| !on.contains(*f)))
                    .map(move |f| format!("{package}/{f}"))
            })
            .collect();
        if !off.is_empty() {
            lines.push(format!("features no test built with: {}", off.join(", ")));
        }
    }
    if ws.not_tests > 0 {
        lines.push(format!(
            "{} examples and benches, which cargo test doesn't run",
            ws.not_tests
        ));
    }
    lines
}

fn report(
    outcomes: &mut [Outcome],
    nextest: Option<&Result<bool, String>>,
    skipped: &[String],
    build: Duration,
    wall: Duration,
    load: Option<&load::Load>,
) {
    outcomes.sort_by_key(|outcome| Reverse(outcome.time));
    if !outcomes.is_empty() {
        println!("\nslowest run directly:");
    }
    for outcome in outcomes.iter().take(10) {
        println!("  {:>7.1} s  {}", outcome.time.as_secs_f64(), outcome.name);
    }
    if !skipped.is_empty() {
        println!("\nnot run:");
        for line in skipped {
            println!("  {line}");
        }
    }
    let failed: Vec<&Outcome> = outcomes.iter().filter(|o| !o.ok()).collect();
    let nextest_failed = match nextest {
        Some(Ok(false)) => Some("tests failed, listed above".to_owned()),
        Some(Err(e)) => Some(e.clone()),
        Some(Ok(true)) | None => None,
    };
    if !failed.is_empty() || nextest_failed.is_some() {
        println!("\nfailed:");
    }
    if let Some(why) = nextest_failed {
        println!("  under nextest: {why}");
    }
    for outcome in &failed {
        println!(
            "  {}: {}, log {}",
            outcome.name,
            outcome.describe_status(),
            outcome.log.display()
        );
        print_tests(&outcome.summary.failed_tests);
    }
    let noted: Vec<_> = outcomes
        .iter()
        .filter(|o| !o.summary.noted_tests.is_empty())
        .collect();
    if !noted.is_empty() {
        println!("\nnoted:");
    }
    for outcome in noted {
        println!("  {}:", outcome.name);
        print_tests(&outcome.summary.noted_tests);
    }
    for outcome in outcomes.iter() {
        for report in &outcome.summary.reports {
            println!("{} report: {report}", outcome.name);
        }
    }
    let count = |f: fn(&LogSummary) -> u64| outcomes.iter().map(|o| f(&o.summary)).sum::<u64>();
    let total: Duration = outcomes.iter().map(|o| o.time).sum();
    println!();
    if !outcomes.is_empty() {
        println!(
            "{} targets run directly: {} ok, {} failed. Tests: {} passed, {} failed, {} ignored.",
            outcomes.len(),
            outcomes.len() - failed.len(),
            failed.len(),
            count(|s| s.passed),
            count(|s| s.failed),
            count(|s| s.ignored),
        );
    }
    if outcomes.is_empty() {
        println!("Build {:.0} s.", build.as_secs_f64());
    } else {
        println!(
            "Build {:.0} s, run directly {:.0} s, {:.0} s summed over those targets.",
            build.as_secs_f64(),
            wall.as_secs_f64(),
            total.as_secs_f64(),
        );
    }
    let mut unread = 0;
    let mut loaded = 0;
    let mut compiled = Vec::new();
    for outcome in outcomes.iter_mut() {
        let records = std::mem::take(&mut outcome.records);
        unread += records.unread;
        loaded += records.hits.len();
        compiled.extend(records.compiles);
    }
    print!("{}", compiles::report(compiled, loaded, unread, load));
}

pub(crate) fn run(args: Vec<String>) -> ExitCode {
    match try_run(args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

fn try_run(args: Vec<String>) -> Result<ExitCode, String> {
    let Some(mut options) = Options::parse(args)? else {
        print!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    };
    let mut ws = workspace()?;
    options.areas = std::mem::take(&mut ws.areas);
    let doc = options.selects(DOC);
    if options.list {
        let names = ws.selected(&options).map(|t| t.name.as_str());
        for name in names.chain(doc.then_some(DOC)) {
            println!("{name}");
        }
        return Ok(ExitCode::SUCCESS);
    }
    if !doc && ws.selected(&options).next().is_none() {
        return Err("no target matches".to_owned());
    }

    if ws.selected(&options).any(|t| under_nextest(&t.name)) {
        check_nextest()?;
    }
    fetch_playlists(&ws, &options)?;

    let start = Instant::now();
    let Built {
        features,
        manifests,
    } = build(&mut ws, &options)?;
    // GPU test processes run apart, so the code they would each compile on first use compiles
    // here, on every CPU, once. The others compile the few modules they read themselves.
    if ws.selected(&options).any(|t| needs_gpu(&t.name)) {
        let manifests: Vec<PathBuf> = manifests.into_iter().collect();
        let requested = orr_shaders::Variant::requested().map_err(|e| e.to_string())?;
        // Metal devices have no micromaps, cooperative vectors or shader aborts. A Vulkan
        // device's features are unknown until one is made: this compiles what a device with
        // all of them runs.
        let variant = if cfg!(target_vendor = "apple") {
            requested.narrowed(false, false, false)
        } else {
            requested
        };
        let jobs = crate::kernels::default_jobs();
        let store = orr_shaders::kernel_store().map_err(|e| e.to_string())?;
        crate::kernels::precompile(&manifests, &[variant], jobs, &store)?;
    }
    let build_time = start.elapsed();

    let wrapper = env::var("ORR_TEST_WRAPPER").unwrap_or_default();
    let (nextest_targets, direct): (Vec<&Target>, Vec<&Target>) = ws
        .selected(&options)
        .filter(|t| t.exe.is_some())
        .partition(|t| under_nextest(&t.name));
    let nextest = (!nextest_targets.is_empty())
        .then(|| run_nextest(&ws, &nextest_targets, &options.test_args, &wrapper));

    let wrapper: Vec<String> = wrapper.split_whitespace().map(str::to_owned).collect();

    let store = pipeline_store(&ws)?;
    orr_gpu::trim_pipeline_store(&store, STORE_AGE, STORE_BYTES).map_err(|e| e.to_string())?;
    let mut jobs: Vec<Job> = direct
        .iter()
        .filter_map(|t| {
            let exe = t.exe.as_ref()?;
            Some(test_job(t, exe, &store, &wrapper, &options.test_args))
        })
        .collect();
    if doc {
        jobs.push(doc_job(&ws, &options.test_args));
    }
    if options.complete {
        for job in &mut jobs {
            job.command.env(COMPLETE_VAR, "1");
        }
    }
    schedule(&mut jobs);

    fs::create_dir_all(&ws.logs).map_err(|e| format!("{}: {e}", ws.logs.display()))?;
    let start = Instant::now();
    let load = load::Start::now();
    let mut outcomes = run_jobs(jobs, options.jobs, &ws.logs);
    let wall = start.elapsed();
    let load = load.load();

    let not_run = skipped(&ws, &options, &features);
    report(
        &mut outcomes,
        nextest.as_ref(),
        &not_run,
        build_time,
        wall,
        load.as_ref(),
    );
    let unbuilt = ws
        .selected(&options)
        .any(|t| t.exe.is_none() && t.required_features.is_empty());
    let not_started = outcomes.iter().any(|o| o.status.is_err());
    let nextest_unrun = nextest.as_ref().is_some_and(Result::is_err);
    let nothing_ran = outcomes.is_empty() && nextest.is_none();
    Ok(if unbuilt || not_started || nextest_unrun || nothing_ran {
        ExitCode::from(2)
    } else if outcomes.iter().all(Outcome::ok) && nextest.as_ref().is_none_or(|r| r == &Ok(true)) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logs_add_up_across_result_lines() {
        let log = "\
running 3 tests
test a::passes ... ok
test a::breaks ... FAILED
    it broke
    tile 1,5 -3.75%
test b::skipped ... ignored, needs a device
test b::underpowered ... ignored, under noise
    tile 0,0 +2.00%
test b::underpowered ... ignored, under noise
    tile 1,1 +3.00%
report: target/reports/a

test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 2 filtered out; finished in 0.50s

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
";
        assert_eq!(
            read_log(log),
            LogSummary {
                passed: 5,
                failed: 1,
                ignored: 1,
                failed_tests: vec![(
                    "a::breaks".to_owned(),
                    vec!["it broke".to_owned(), "tile 1,5 -3.75%".to_owned()],
                )],
                // One entry per run of a test, as the doc job can repeat a name.
                noted_tests: vec![
                    (
                        "b::underpowered ... ignored, under noise".to_owned(),
                        vec!["tile 0,0 +2.00%".to_owned()],
                    ),
                    (
                        "b::underpowered ... ignored, under noise".to_owned(),
                        vec!["tile 1,1 +3.00%".to_owned()],
                    ),
                ],
                reports: vec!["target/reports/a".to_owned()],
            }
        );
    }
}
