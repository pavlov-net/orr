//! The directories orr's tests, examples and xtask write to or share, under Bazel and Cargo.

#![allow(missing_docs, reason = "not an API")]

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

/// `var`'s value, when it is set and not empty.
fn var(var: &str) -> Option<PathBuf> {
    env::var_os(var).filter(|v| !v.is_empty()).map(Into::into)
}

/// A directory for a test's files, which no other test target writes to. Bazel deletes its own;
/// under Cargo it stays, for the next run to write over.
pub fn scratch() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = var("TEST_TMPDIR").unwrap_or_else(|| {
            let exe = env::current_exe().expect("the test's path");
            exe.with_extension("tmp")
        });
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        dir
    })
}

/// An empty directory `name` in [`scratch`].
pub fn fresh(name: impl AsRef<Path>) -> PathBuf {
    let dir = scratch().join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    dir
}

/// The checkout, for a program that writes to it or asks git about it. `bazel test` hides it.
pub fn workspace() -> Option<PathBuf> {
    if let Some(dir) = var("BUILD_WORKSPACE_DIRECTORY") {
        return Some(dir);
    }
    if var("TEST_SRCDIR").is_some() {
        return None;
    }
    let dir = env::current_dir().ok()?;
    dir.ancestors()
        .find(|d| d.join("Cargo.lock").exists())
        .map(Path::to_path_buf)
}

/// `git rev-parse --short HEAD` in the checkout, or "unknown", as under `bazel test`.
pub fn git_rev() -> String {
    workspace()
        .and_then(|root| {
            Command::new("git")
                .args(["rev-parse", "--short", "HEAD"])
                .current_dir(root)
                .output()
                .ok()
        })
        .filter(|o| o.status.success())
        .map_or_else(
            || "unknown".into(),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_owned(),
        )
}

/// Where a run keeps `name`, which a person reads afterwards: `target/<name>` in the checkout,
/// or under `bazel test`, the test's `test.outputs/<name>` in `bazel-testlogs`.
pub fn outputs(name: &str) -> PathBuf {
    match workspace() {
        Some(dir) => dir.join("target").join(name),
        None => var("TEST_UNDECLARED_OUTPUTS_DIR")
            .unwrap_or_else(|| scratch().to_path_buf())
            .join(name),
    }
}

/// The file a test's devices add a line to for each pipeline they compile, which
/// `xtask compiles` reads. Only `bazel test` keeps it apart for each run.
pub fn compile_records() -> Option<PathBuf> {
    var("TEST_UNDECLARED_OUTPUTS_DIR").map(|dir| dir.join(COMPILE_RECORDS))
}

/// The name of a test's [`compile_records`], as orr_scene's test device names it too.
pub const COMPILE_RECORDS: &str = "compiles.txt";

/// The file or directory a person names in `named_by`, if they do: absolute, or else from the
/// checkout.
pub fn given(named_by: &str) -> Option<PathBuf> {
    let path = var(named_by)?;
    if path.is_absolute() {
        return Some(path);
    }
    let root = workspace().unwrap_or_else(|| {
        panic!("{named_by} has to be an absolute path under `bazel test`, which hides the checkout")
    });
    Some(root.join(path))
}

/// The file or directory `named_by` names, which Bazel fetches for the test and names in it.
pub fn data(named_by: &str) -> PathBuf {
    let path = var(named_by)
        .unwrap_or_else(|| panic!("{named_by} is unset; `bazel test` fetches what it names"));
    file(path)
}

/// Where a file or directory that Bazel gives the program is, by the path Bazel names it with.
pub fn file(path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        return path;
    }
    // On Windows a program has no directory of its files. `<dir>=<name>` entries say which
    // directory has the files of each name.
    let map = env::var("ORR_PATH_MAP").unwrap_or_default();
    map.split(';')
        .filter_map(|entry| entry.rsplit_once('='))
        .filter_map(|(dir, name)| Some(Path::new(dir).join(path.strip_prefix(name).ok()?)))
        .find(|p| p.exists())
        .unwrap_or(path)
}

/// The variable `xtask regen` sets to 1, for the tests that check a committed source to rewrite it.
pub const REGEN_VAR: &str = "ORR_REGEN";

/// Whether [`REGEN_VAR`] is set.
pub fn regen() -> bool {
    env::var_os(REGEN_VAR).is_some_and(|v| v == "1")
}

/// Checks a committed source, `path` from the workspace root, against `generated`, or if [`regen`],
/// rewrites it.
pub fn check_or_regen(path: &str, generated: &str) {
    let root = workspace();
    let file = root.map_or_else(|| PathBuf::from(path), |root| root.join(path));
    if regen() {
        std::fs::write(&file, generated).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        return;
    }
    let committed =
        std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let different = generated
        .lines()
        .zip(committed.lines())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| generated.lines().count().min(committed.lines().count()));
    assert!(
        generated == committed,
        "{path} differs from what generates it (first at line {different}); \
         `cargo run -p xtask -- regen` rewrites it"
    );
}

/// How long a [`store`] keeps a pipeline or kernel nothing has used. Every run marks the files it
/// reads, so a worktree that runs keeps its own; the rest are kernel versions no worktree builds
/// any more.
pub const STORE_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// The most each store keeps, which bounds its disk use when many kernel versions run within
/// [`STORE_AGE`].
pub const STORE_BYTES: u64 = 16 << 30;

/// The store of compiled pipelines or kernels that tests, `xtask kernels` and the examples share:
/// the one the variable `named_by` names if it is set, else `name` in the directory `ORR_CACHE`
/// names, else in the user's cache directory, as `bazel/host_tools.bzl` names it to the tests.
///
/// NVIDIA's driver keeps its shader cache per executable file name, and a process can't read the
/// cache of another that is running, so without a store, programs that build the same kernels
/// would each compile them, for many minutes; and a worktree whose kernels match another's finds
/// their code and pipelines.
pub fn store(named_by: &str, name: &str) -> PathBuf {
    if let Some(dir) = var(named_by).or_else(|| Some(var("ORR_CACHE")?.join(name))) {
        return std::path::absolute(&dir).unwrap_or(dir);
    }
    let cache = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        env::home_dir().map(|home| home.join("Library/Caches"))
    } else {
        var("XDG_CACHE_HOME").or_else(|| env::home_dir().map(|home| home.join(".cache")))
    };
    cache.unwrap_or_else(env::temp_dir).join("orr").join(name)
}
