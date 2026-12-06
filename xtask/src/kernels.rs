//! `kernels`: compiles the code of every module the workspace's build scripts list, into the
//! kernel store and optionally a pack.

use std::collections::{BTreeSet, HashSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{ExitCode, Stdio};
use std::sync::Mutex;
use std::time::Instant;
use std::{env, thread};

use orr_shaders::build::{MANIFEST_VAR_PREFIX, Manifest, write_pack};
use orr_shaders::{Code, DebugInfo, Variant};
use serde_json::Value;

use crate::test::cargo;

const HELP: &str = "\
Runs the workspace's build scripts with `cargo check --workspace --all-targets`, then compiles
the code of every module their manifests list into the kernel store, which programs and test
runs read before compiling a module themselves.

usage: cargo run -p xtask -- kernels [OPTIONS] [-- CARGO_ARGS...]

  --variant SPEC  compile this variant: a comma-separated list of omm, cv, asserts and
                  debug=off|lines|embedded|separate, such as omm,cv,debug=lines; repeatable.
                  By default the variant a device asks for (Variant::requested, which the
                  ORR_SHADER_ variables override)
  --narrowed      also every variant a device can narrow these to, with some of omm, cv and
                  asserts left out
  --pack FILE     also write every variant compiled or found to a kernel pack, which a program
                  given it (ORR_KERNEL_PACKS or orr_shaders::add_pack) reads before the store
  --jobs N        modules compiled at once (default CARGO_BUILD_JOBS, else the CPUs)
  CARGO_ARGS      passed to cargo check, such as --target or --release

The kernel store is ORR_KERNEL_STORE, else orr/kernels in the user's cache directory. Exits 0
when every module compiles, 1 when one fails, and 2 when the build scripts fail.
";

struct Options {
    variants: Vec<Variant>,
    narrowed: bool,
    pack: Option<PathBuf>,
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
    let manifests = match manifests(&options.cargo_args) {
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
    match precompile(&manifests, &variants, options.jobs, options.pack.as_deref()) {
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
        pack: None,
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
            "--pack" => options.pack = Some(args.next().ok_or("--pack needs a file")?.into()),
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
pub(crate) fn default_jobs() -> usize {
    env::var("CARGO_BUILD_JOBS")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from))
}

/// The variant `spec` names.
fn variant(spec: &str) -> Result<Variant, String> {
    let mut v = Variant {
        micromaps: false,
        cooperative_vectors: false,
        asserts: false,
        debug: DebugInfo::Off,
    };
    for part in spec.split(',').filter(|p| !p.is_empty()) {
        match part {
            "omm" => v.micromaps = true,
            "cv" => v.cooperative_vectors = true,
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
        for mask in 0..8u8 {
            let n = Variant {
                micromaps: v.micromaps && mask & 1 == 0,
                cooperative_vectors: v.cooperative_vectors && mask & 2 == 0,
                asserts: v.asserts && mask & 4 == 0,
                debug: v.debug,
            };
            if !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out
}

/// The manifest of every build script `cargo check` runs with `args` that compiles kernels.
fn manifests(args: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut child = cargo()
        .args([
            "check",
            "--workspace",
            "--all-targets",
            "--locked",
            "--message-format=json",
        ])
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
    Ok(found.into_iter().collect())
}

/// The kernel manifests the build script of `message`, a `build-script-executed` message, wrote.
pub(crate) fn manifests_of(message: &Value) -> impl Iterator<Item = PathBuf> {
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

/// Makes sure the kernel store holds `variants` of every module of `manifests`, compiling
/// `jobs` at once, and with `pack` writes them all to that pack.
pub(crate) fn precompile(
    manifests: &[PathBuf],
    variants: &[Variant],
    jobs: usize,
    pack: Option<&Path>,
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
            for &variant in variants {
                if seen.insert(variant.key(module.key())) {
                    work.push((i, j, variant));
                }
            }
        }
    }
    let total = work.len();
    let work = Mutex::new(work);
    let done: Mutex<Vec<(usize, usize, Variant, Code)>> = Mutex::new(Vec::new());
    let failed: Mutex<Vec<String>> = Mutex::new(Vec::new());
    thread::scope(|s| {
        for _ in 0..jobs.min(total) {
            s.spawn(|| {
                loop {
                    let Some((i, j, variant)) = work.lock().expect("work").pop() else {
                        break;
                    };
                    let module = &read[i].modules()[j];
                    match read[i].code(module, variant) {
                        Ok(code) if pack.is_some() => {
                            done.lock().expect("done").push((i, j, variant, code));
                        }
                        Ok(_) => {}
                        Err(e) => failed
                            .lock()
                            .expect("failed")
                            .push(format!("{} ({variant}): {e}", module.name())),
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().expect("failed");
    println!(
        "kernels: {} of {total} module variants in the store, {:.0} s",
        total - failed.len(),
        started.elapsed().as_secs_f64()
    );
    if !failed.is_empty() {
        return Err(failed.join("\n"));
    }
    if let Some(pack) = pack {
        let done = done.into_inner().expect("done");
        let codes: Vec<_> = done
            .iter()
            .map(|(i, j, variant, code)| (&read[*i].modules()[*j], *variant, code))
            .collect();
        write_pack(pack, &codes).map_err(|e| e.to_string())?;
        println!("kernels: wrote {} to {}", codes.len(), pack.display());
    }
    Ok(())
}
