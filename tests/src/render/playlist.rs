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
//! `tests/render/playlists.lock` pins the quick and complete playlists, each a release asset
//! of orr_assets, by tag and sha256:
//!
//! ```toml
//! [[playlist]]
//! name = "quick"
//! tag = "render-2026.12.01"
//! sha256 = "<the sha256 of quick.toml>"
//! ```
//!
//! A released playlist's files download on demand into `.tools/render/blobs/`, checked against
//! their hashes, and its tree is made of links to them under `.tools/render/<playlist sha256>/`,
//! at their paths, so a stage's relative references resolve as they do in the release.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

use serde::Deserialize;
use sha2::{Digest, Sha256};

const RELEASES: &str = "https://github.com/pavlov-net/orr_assets/releases/download";

/// The environment variable naming a directory of local playlists, `quick.toml` and
/// `complete.toml`, to run instead of the pins.
pub const PLAYLISTS_VAR: &str = "ORR_PLAYLISTS";

/// How long one download may take.
const DOWNLOAD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lock {
    #[serde(rename = "playlist", default)]
    pub playlists: Vec<Pin>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pin {
    /// `quick` or `complete`.
    pub name: String,
    pub tag: String,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Playlist {
    #[serde(rename = "scene", default)]
    pub scenes: Vec<Entry>,
    /// A released playlist's files, by path, and their sha256.
    #[serde(default)]
    pub sha256: BTreeMap<String, String>,
}

/// A scene of a playlist, its paths relative to the playlist.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// What the run calls it, such as `lights/rect`.
    pub name: String,
    pub stage: String,
    /// Its Karma renders, in replica order; none until they are rendered.
    #[serde(default)]
    pub replicas: Vec<String>,
    /// The Karma script's record of its renders.
    pub sidecar: Option<String>,
}

impl Entry {
    /// The paths it lists.
    pub fn paths(&self) -> impl Iterator<Item = &String> {
        std::iter::once(&self.stage)
            .chain(&self.replicas)
            .chain(&self.sidecar)
    }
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
            // A name is a path under target/render, which the run clears.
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

/// The workspace root, which holds `.tools/`.
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the tests package sits in the workspace")
        .to_owned()
}

fn tools() -> PathBuf {
    workspace_root().join(".tools").join("render")
}

impl Lock {
    /// `tests/render/playlists.lock`.
    pub fn load() -> Result<Self, String> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("render/playlists.lock");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn pin(&self, name: &str) -> Option<&Pin> {
        self.playlists.iter().find(|p| p.name == name)
    }
}

impl Pin {
    /// The playlist, downloaded once and checked against the pin, with every path it lists
    /// inside its tree and hashed.
    pub fn fetch(&self) -> Result<Playlist, String> {
        let playlist = Playlist::read(&blob(&self.tag, &self.sha256)?)
            .map_err(|e| format!("playlist {}: {e}", self.name))?;
        let listed = playlist.sha256.keys().map(String::as_str);
        let named = playlist
            .scenes
            .iter()
            .flat_map(|e| e.paths().map(String::as_str));
        for path in listed.chain(named) {
            if !inside(path) {
                return Err(format!(
                    "playlist {} names {path}, outside its tree",
                    self.name
                ));
            }
            if !playlist.sha256.contains_key(path) {
                return Err(format!("playlist {} has no sha256 for {path}", self.name));
            }
        }
        Ok(playlist)
    }

    /// The tree of the playlist's files that `wanted` takes, downloaded where missing; returns
    /// its root, which the playlist's paths are relative to.
    pub fn tree(
        &self,
        playlist: &Playlist,
        wanted: impl Fn(&str) -> bool,
    ) -> Result<PathBuf, String> {
        let root = tools().join(&self.sha256);
        for (path, sha256) in playlist.sha256.iter().filter(|(p, _)| wanted(p)) {
            let to = root.join(path);
            if to.exists() {
                continue;
            }
            let from = blob(&self.tag, sha256)?;
            if let Some(dir) = to.parent() {
                std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            }
            // render_cpu and render_gpu run at once and may both link a file.
            match std::fs::hard_link(&from, &to) {
                Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => {
                    return Err(format!("{}: {e}", to.display()));
                }
                _ => {}
            }
        }
        Ok(root)
    }
}

/// The file of release asset `sha256` of release `tag`, downloaded and checked if it isn't yet.
fn blob(tag: &str, sha256: &str) -> Result<PathBuf, String> {
    let path = tools().join("blobs").join(sha256);
    if path.exists() {
        return Ok(path);
    }
    let url = format!("{RELEASES}/{tag}/{sha256}");
    // One agent, so that downloads reuse their connections.
    static AGENT: LazyLock<ureq::Agent> = LazyLock::new(ureq::Agent::new_with_defaults);
    let mut bytes = Vec::new();
    AGENT
        .get(&url)
        .config()
        .timeout_global(Some(DOWNLOAD_TIMEOUT))
        .build()
        .call()
        .map_err(|e| format!("{url}: {e}"))?
        .body_mut()
        .as_reader()
        .read_to_end(&mut bytes)
        .map_err(|e| format!("{url}: {e}"))?;
    let got = sha256_hex(&bytes);
    if got != sha256 {
        return Err(format!("{url} has sha256 {got}"));
    }
    let dir = path.parent().expect("blobs directory");
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // Another process may fetch the same blob: each writes its own file and renames it.
    let partial = dir.join(format!("{sha256}.{}", std::process::id()));
    std::fs::write(&partial, &bytes).map_err(|e| format!("{}: {e}", partial.display()))?;
    if let Err(e) = std::fs::rename(&partial, &path) {
        // On Windows a rename fails onto a file another process holds open: the blob it wrote.
        let _ = std::fs::remove_file(&partial);
        if !path.exists() {
            return Err(format!("{}: {e}", path.display()));
        }
    }
    Ok(path)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
