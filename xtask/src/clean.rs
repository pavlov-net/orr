//! `clean`: deletes what Bazel built in worktrees that are gone.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::bazel::{bazel, info};

const HELP: &str = "\
Deletes Bazel's output directory of every workspace whose own directory is gone, such as a
removed worktree's. Bazel gives each workspace one and never deletes it. What this and the
other worktrees share, the disk cache `.bazelrc` names, stays, and Bazel keeps that within the
size and age `.bazelrc` gives.

usage: cargo run -p xtask -- clean
";

/// The file in a workspace's output directory that holds the workspace's path.
const OWNER: &str = "DO_NOT_BUILD_HERE";

pub(crate) fn run(args: Vec<String>) -> ExitCode {
    if !args.is_empty() {
        return crate::help(&args, HELP);
    }
    match clean() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn clean() -> Result<(), String> {
    let own = info("output_base")?;
    let root = own
        .parent()
        .ok_or("Bazel's output directory has no parent")?;
    let entries = fs::read_dir(root).map_err(|e| format!("{}: {e}", root.display()))?;
    let mut failed = Vec::new();
    for entry in entries {
        let base = entry
            .map_err(|e| format!("{}: {e}", root.display()))?
            .path();
        // Bazel keeps other things beside these, such as its own installation.
        let Ok(owner) = fs::read_to_string(base.join(OWNER)) else {
            continue;
        };
        let owner = PathBuf::from(owner.trim_end());
        if base == own || !matches!(owner.try_exists(), Ok(false)) {
            continue;
        }
        println!("{}, of {}", base.display(), owner.display());
        // Bazel stops a server still running there, and can delete files it made read-only.
        let status = bazel()
            .arg(format!("--output_base={}", base.display()))
            // Without the option, it also deletes the `bazel-*` links of the workspace it runs in.
            .args(["clean", "--expunge", "--symlink_prefix=/"])
            .status()
            .map_err(|e| format!("bazel clean: {e}"))?;
        if !status.success() {
            failed.push(format!("{}: {status}", base.display()));
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(failed.join("\n"))
    }
}
