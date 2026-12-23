//! Playlists, the scene sets the suite runs, which orr_assets writes. A playlist lists its
//! scenes and each one's files by paths relative to the playlist, so the same file serves a
//! release and a local run.
//!
//! ```toml
//! # quick.toml
//! [[scene]]
//! name = "lights/rect"
//! stage = "lights/rect/rect.usda"
//! replicas = ["lights/rect/0.exr", "lights/rect/1.exr"]
//! sidecar = "lights/rect/sidecar.json"
//!
//! # Released playlists only: every file of the release by its path, including those a stage
//! # reads, and its sha256, which names its release asset.
//! [sha256]
//! "lights/rect/rect.usda" = "<sha256>"
//! ```
//!
//! MODULE.bazel pins an orr_assets release by its tag and the sha256 of its two playlists,
//! `quick.toml` and `complete.toml`, and `bazel/playlists.bzl` downloads them and the files a run
//! takes, each checked against its sha256.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

use serde::Deserialize;

/// The variable naming a directory of local playlists, `quick.toml` and `complete.toml`, to run
/// instead of the pinned ones.
pub const PLAYLISTS_VAR: &str = "ORR_PLAYLISTS";

/// The variable naming the directory of the pinned playlists, which `tests/BUILD.bazel` sets.
pub const RELEASED_VAR: &str = "ORR_RELEASED_PLAYLISTS";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Playlist {
    #[serde(rename = "scene", default)]
    pub scenes: Vec<Entry>,
    /// A released playlist's files, by path, and their sha256.
    #[serde(default, rename = "sha256")]
    _sha256: BTreeMap<String, String>,
}

/// A scene of a playlist, its paths relative to the playlist.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// What the run calls it, such as `lights/rect`.
    pub name: String,
    pub stage: String,
    /// Its reference renders, in replica order; none until they are rendered.
    #[serde(default)]
    pub replicas: Vec<String>,
    /// The record the script that rendered them keeps.
    pub sidecar: Option<String>,
}

impl Playlist {
    /// The playlist at `path`.
    pub fn read(path: &Path) -> Result<Self, String> {
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let text = std::fs::read_to_string(path).map_err(|e| fail(&e))?;
        let playlist: Self = toml::from_str(&text).map_err(|e| fail(&e))?;
        if playlist.scenes.is_empty() {
            return Err(fail(&"lists no scenes"));
        }
        let mut names = BTreeSet::new();
        for e in &playlist.scenes {
            // A name is a path under the run's records, which the run clears.
            if !inside(&e.name) {
                return Err(fail(&format_args!(
                    "names a scene {:?}, which isn't a relative path that stays in its directory",
                    e.name
                )));
            }
            if !names.insert(&e.name) {
                return Err(fail(&format_args!("names scene {} twice", e.name)));
            }
        }
        Ok(playlist)
    }
}

/// Whether `path` is a relative path that stays inside the directory it is relative to.
fn inside(path: &str) -> bool {
    !path.is_empty()
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}
