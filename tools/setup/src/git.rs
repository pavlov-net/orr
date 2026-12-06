//! Repositories at a pinned commit, fetched shallow.

use std::path::Path;
use std::process::Command;

use crate::fetch::{self, Failure};
use crate::{Git, Result};

/// git with no prompts, its own or Git Credential Manager's on Windows, so a refusal fails at
/// once instead of asking for a username.
fn git(dir: &Path) -> Command {
    let mut command = Command::new("git");
    command
        .arg("-C")
        .arg(dir)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GCM_INTERACTIVE", "never");
    command
}

fn run(dir: &Path, args: &[&str]) -> std::result::Result<(), String> {
    let status = git(dir)
        .args(args)
        .status()
        .map_err(|e| format!("git: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "git -C {} {} failed: {status}",
            dir.display(),
            args.join(" ")
        ))
    }
}

/// [`run`] for a command that reaches the network, where GitHub sometimes turns away an
/// anonymous fetch for a moment.
fn run_retried(dir: &Path, args: &[&str]) -> Result<()> {
    fetch::retry(|| run(dir, args).map_err(Failure::Transient))
}

fn head(dir: &Path) -> Option<String> {
    let out = git(dir).args(["rev-parse", "HEAD"]).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// Checks `pin` out into `dir` unless it is there, and returns whether it fetched: git checks
/// every object against its hash, so the commit is the digest. Paths limit the checkout to them,
/// and only their blobs download.
pub(crate) fn fetch(pin: &Git, dir: &Path) -> Result<bool> {
    if head(dir).as_deref() == Some(pin.commit.as_str()) {
        return Ok(false);
    }
    fetch::clear(dir)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    run(dir, &["init", "-q"])?;
    if pin.paths.is_empty() {
        run_retried(
            dir,
            &["fetch", "-q", "--depth", "1", &pin.repo, &pin.commit],
        )?;
    } else {
        run(dir, &["remote", "add", "origin", &pin.repo])?;
        let mut sparse = vec!["sparse-checkout", "set"];
        sparse.extend(pin.paths.iter().map(String::as_str));
        run(dir, &sparse)?;
        let fetch = [
            "fetch",
            "-q",
            "--depth",
            "1",
            "--filter=blob:none",
            "origin",
            &pin.commit,
        ];
        run_retried(dir, &fetch)?;
    }
    run(
        dir,
        &[
            "-c",
            "advice.detachedHead=false",
            "checkout",
            "-q",
            "FETCH_HEAD",
        ],
    )?;
    for submodule in &pin.submodules {
        // The superproject pins each submodule's commit, which git checks out.
        let update = ["submodule", "update", "-q", "--init", "--depth", "1"];
        let mut this = update.to_vec();
        this.push(submodule);
        run_retried(dir, &this)?;
        run_retried(&dir.join(submodule), &update)?;
    }
    Ok(true)
}
