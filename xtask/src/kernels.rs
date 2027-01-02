//! `kernels`: compiles the code of every module the workspace's build scripts list into a kernel
//! store.

use std::collections::{BTreeSet, HashSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{ExitCode, Stdio};
use std::sync::Mutex;
use std::time::Instant;
use std::{env, fs, io, thread};

use orr_shaders::build::{MANIFEST_VAR_PREFIX, Manifest, real_path};
use orr_shaders::{DebugInfo, Variant};
use serde_json::Value;

use crate::cargo::cargo;

const HELP: &str = "\
Runs the workspace's build scripts with `cargo check --workspace --all-targets`, then compiles
the code of every module their manifests list into a kernel store, where a program that reads
that store finds it instead of compiling the module.

usage: cargo run -p xtask -- kernels [OPTIONS] [-- CARGO_ARGS...]

  --variant SPEC  compile this variant: a comma-separated list of omm, cv, cvtraining, clusters,
                  floatadd, asserts and debug=off|lines|embedded|separate, such as omm,cv,debug=lines;
                  repeatable.
                  By default the variant a device asks for (Variant::requested, which the
                  ORR_SHADER_ variables override)
  --narrowed      also every variant a device can narrow these to, with some of omm, cv,
                  cvtraining, clusters, floatadd and asserts left out
  --store DIR     compile into the store in DIR, which a program given it
                  (orr_shaders::add_store, or ORR_KERNEL_STORE) reads code from
  --built DIR     take the manifests in DIR, which a build script wrote, instead of running
                  every build script
  --jobs N        modules compiled at once (default CARGO_BUILD_JOBS, else the CPUs)
  CARGO_ARGS      passed to cargo check, such as --target or --release

The store is otherwise the one the tests and examples share: ORR_KERNEL_STORE, else
orr/kernels in your cache directory. Exits 0 when every module compiles, 1 when one fails, and 2
when the build scripts fail.
";

struct Options {
    variants: Vec<Variant>,
    narrowed: bool,
    store: Option<PathBuf>,
    built: Option<PathBuf>,
    jobs: usize,
    cargo_args: Vec<String>,
}

pub(crate) fn run(args: Vec<String>) -> ExitCode {
    let options = match parse(args) {
        Ok(Some(o)) => o,
        Ok(None) => {
            print!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let manifests = match &options.built {
        Some(dir) => built(&real_path(dir)),
        None => manifests(&options.cargo_args),
    };
    let manifests = match manifests {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let mut variants = options.variants;
    if options.narrowed {
        variants = narrowings(&variants);
    }
    let store = options
        .store
        .unwrap_or_else(|| test_util::dirs::store("ORR_KERNEL_STORE", "kernels"));
    match precompile(&manifests, &variants, options.jobs, &store) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn parse(args: Vec<String>) -> Result<Option<Options>, String> {
    let mut options = Options {
        variants: Vec::new(),
        narrowed: false,
        store: None,
        built: None,
        jobs: default_jobs(),
        cargo_args: Vec::new(),
    };
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(None),
            "--narrowed" => options.narrowed = true,
            "--variant" => {
                let spec = args.next().ok_or("--variant needs a variant")?;
                options.variants.push(variant(&spec)?);
            }
            "--store" => {
                options.store = Some(args.next().ok_or("--store needs a directory")?.into());
            }
            "--built" => {
                options.built = Some(args.next().ok_or("--built needs a directory")?.into());
            }
            "--jobs" => {
                options.jobs = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .filter(|&n| n > 0)
                    .ok_or("--jobs needs a positive number")?;
            }
            "--" => options.cargo_args.extend(args.by_ref()),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if options.variants.is_empty() {
        options
            .variants
            .push(Variant::requested().map_err(|e| e.to_string())?);
    }
    Ok(Some(options))
}

/// `CARGO_BUILD_JOBS`, which bounds the memory builds take, else the CPUs.
fn default_jobs() -> usize {
    env::var("CARGO_BUILD_JOBS")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from))
}

/// The variant `spec` names.
fn variant(spec: &str) -> Result<Variant, String> {
    let mut v = Variant::PLAIN;
    for part in spec.split(',').filter(|p| !p.is_empty()) {
        match part {
            "omm" => v.micromaps = true,
            "cv" => v.cooperative_vectors = true,
            "cvtraining" => v.cooperative_vector_training = true,
            "clusters" => v.cluster_structures = true,
            "floatadd" => v.float_atomic_add = true,
            "asserts" => v.asserts = true,
            _ => {
                v.debug = part
                    .strip_prefix("debug=")
                    .and_then(DebugInfo::parse)
                    .ok_or_else(|| format!("{part:?} in variant {spec:?} names nothing"))?;
            }
        }
    }
    Ok(v)
}

/// `variants` and every variant a device can make of one by leaving out features.
fn narrowings(variants: &[Variant]) -> Vec<Variant> {
    let mut out = Vec::new();
    for v in variants {
        for mask in 0..64u8 {
            let n = v.narrowed(Variant {
                micromaps: mask & 1 == 0,
                cooperative_vectors: mask & 2 == 0,
                // A device that trains them has them.
                cooperative_vector_training: mask & (2 | 16) == 0,
                asserts: mask & 4 == 0,
                float_atomic_add: mask & 8 == 0,
                // Last, as only this one takes other sessions.
                cluster_structures: mask & 32 == 0,
                debug: v.debug,
            });
            if !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out
}

/// The manifest of every build script `cargo check` runs with `args` that compiles kernels.
fn manifests(args: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut args = args.to_vec();
    args.extend(["--workspace".into(), "--all-targets".into()]);
    Ok(check(&args)?.into_iter().collect())
}

/// The manifests in `dir` and the directories under it.
fn built(dir: &Path) -> Result<Vec<PathBuf>, String> {
    fn find(dir: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                find(&path, found)?;
            } else if path.ends_with("shaders.manifest.json") {
                found.push(path);
            }
        }
        Ok(())
    }
    let mut found = Vec::new();
    find(dir, &mut found).map_err(|e| format!("{}: {e}", dir.display()))?;
    if found.is_empty() {
        return Err(format!("{} holds no manifest", dir.display()));
    }
    Ok(found)
}

/// Runs `cargo check` with `args`, showing its compiler messages, and returns the kernel
/// manifest of each build script it ran that compiles kernels.
pub(crate) fn check(args: &[String]) -> Result<BTreeSet<PathBuf>, String> {
    let mut child = cargo()
        .args(["check", "--locked", "--message-format=json"])
        .args(args)
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cargo check: {e}"))?;
    let stdout = child.stdout.take().ok_or("cargo check: no stdout")?;
    let mut found = BTreeSet::new();
    for line in BufReader::new(stdout).lines() {
        let line = line.map_err(|e| format!("cargo check: {e}"))?;
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        match message["reason"].as_str() {
            Some("compiler-message") => {
                eprint!("{}", message["message"]["rendered"].as_str().unwrap_or(""));
            }
            Some("build-script-executed") => found.extend(manifests_of(&message)),
            _ => {}
        }
    }
    let status = child.wait().map_err(|e| format!("cargo check: {e}"))?;
    if !status.success() {
        return Err(format!("cargo check failed: {status}"));
    }
    Ok(found)
}

/// The kernel manifests the build script of `message`, a `build-script-executed` message, wrote.
fn manifests_of(message: &Value) -> impl Iterator<Item = PathBuf> {
    message["env"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|pair| {
            let name = pair[0].as_str()?;
            let path = pair[1].as_str()?;
            name.starts_with(MANIFEST_VAR_PREFIX)
                .then(|| PathBuf::from(path))
        })
}

/// Makes sure the store in `store` holds `variants` of every module of `manifests`, compiling
/// `jobs` at once.
fn precompile(
    manifests: &[PathBuf],
    variants: &[Variant],
    jobs: usize,
    store: &Path,
) -> Result<(), String> {
    let started = Instant::now();
    let read: Vec<Manifest> = manifests
        .iter()
        .map(|m| Manifest::read(m).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    // A module two builds list, as one crate's kernel a test crate links again, compiles once.
    let mut seen = HashSet::new();
    let mut work = Vec::new();
    for (i, manifest) in read.iter().enumerate() {
        for (j, module) in manifest.modules().iter().enumerate() {
            let key = manifest.key(module);
            for (v, variant) in variants.iter().enumerate() {
                if seen.insert(variant.key(&key)) {
                    work.push((i, module.linked(), v, j));
                }
            }
        }
    }
    // A thread keeps its last sessions, which modules of one recipe taken in this order share, in
    // one variant or in some that differ little.
    work.sort_unstable();
    let total = work.len();
    let work = Mutex::new(work);
    let failed: Mutex<Vec<String>> = Mutex::new(Vec::new());
    thread::scope(|s| {
        for _ in 0..jobs.min(total) {
            s.spawn(|| {
                loop {
                    let Some((i, _, v, j)) = work.lock().expect("work").pop() else {
                        break;
                    };
                    let variant = variants[v];
                    let module = &read[i].modules()[j];
                    if let Err(e) = read[i].code(store, module, variant) {
                        failed
                            .lock()
                            .expect("failed")
                            .push(format!("{} ({variant}): {e}", module.name()));
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().expect("failed");
    println!(
        "kernels: {} of {total} module variants in {}, {:.0} s",
        total - failed.len(),
        store.display(),
        started.elapsed().as_secs_f64()
    );
    if failed.is_empty() {
        Ok(())
    } else {
        Err(failed.join("\n"))
    }
}
