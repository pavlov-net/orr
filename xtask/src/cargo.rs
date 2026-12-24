//! What the tasks ask Cargo.

use std::env;
use std::process::Command;

use serde_json::Value;

pub(crate) fn cargo() -> Command {
    Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}

/// `cargo metadata` of the workspace's own packages.
pub(crate) fn metadata() -> Result<Value, String> {
    let args = ["metadata", "--no-deps", "--locked", "--format-version=1"];
    let json = crate::stdout(cargo().args(args), "cargo metadata")?;
    serde_json::from_slice(&json).map_err(|e| format!("cargo metadata: {e}"))
}

/// Whether `cargo publish` publishes the package, from its `cargo metadata` entry: `publish =
/// false` reads as an empty list.
pub(crate) fn published(package: &Value) -> bool {
    package["publish"].as_array().is_none_or(|p| !p.is_empty())
}
