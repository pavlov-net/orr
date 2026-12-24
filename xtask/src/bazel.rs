//! What the tasks ask Bazel.

use std::path::PathBuf;
use std::process::Command;

pub(crate) fn bazel() -> Command {
    Command::new("bazelisk")
}

/// The path `bazel info` gives for `key`.
pub(crate) fn info(key: &str) -> Result<PathBuf, String> {
    let path = crate::stdout(bazel().args(["info", key]), "bazel info")?;
    let path = String::from_utf8(path).map_err(|e| format!("bazel info: {e}"))?;
    Ok(PathBuf::from(path.trim_end()))
}
