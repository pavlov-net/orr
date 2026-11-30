//! The released scene sets the suite runs: `tests/render/playlists.lock` pins each playlist,
//! a release asset of orr_assets, by tag and sha256, and a playlist names every file its scenes
//! need by path and sha256.
//!
//! ```toml
//! # playlists.lock
//! [[playlist]]
//! name = "quick"
//! tag = "render-2026.12.01"
//! sha256 = "<the sha256 of quick.toml>"
//!
//! # quick.toml, an asset of that release
//! [files]
//! "scenes/lights/rect.toml" = "<sha256>"
//! "scenes/lights/rect.usda" = "<sha256>"
//! "scenes/lights/rect.ref/0.exr" = "<sha256>"
//! ```
//!
//! Every asset of a release is named by its sha256. Files download on demand into
//! `.tools/render/blobs/`, checked against their hashes, and a playlist's tree is made of links
//! to them under `.tools/render/<playlist sha256>/`, laid out as in an orr_assets checkout, so a
//! stage's relative references resolve the same in both.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use serde::Deserialize;
use sha2::{Digest, Sha256};

const RELEASES: &str = "https://github.com/pavlov-net/orr_assets/releases/download";

/// The environment variable naming a local orr_assets checkout to run instead of the pins.
pub const ASSETS_VAR: &str = "ORR_ASSETS";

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
    /// Each file's path in the checkout layout and its sha256.
    pub files: BTreeMap<String, String>,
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
    /// The playlist, downloaded once and checked against the pin.
    pub fn fetch(&self) -> Result<Playlist, String> {
        let fail = |e: &dyn std::fmt::Display| format!("playlist {}: {e}", self.name);
        let bytes = std::fs::read(blob(&self.tag, &self.sha256)?).map_err(|e| fail(&e))?;
        let text = String::from_utf8(bytes).map_err(|e| fail(&e))?;
        toml::from_str(&text).map_err(|e| fail(&e))
    }

    /// The tree of the playlist's files that `wanted` takes, by path, downloaded where missing;
    /// returns its root, which [`super::scene::scenes_in`] reads.
    pub fn tree(
        &self,
        playlist: &Playlist,
        wanted: impl Fn(&str) -> bool,
    ) -> Result<PathBuf, String> {
        let root = tools().join(&self.sha256);
        for (path, sha256) in playlist.files.iter().filter(|(p, _)| wanted(p)) {
            let inside = Path::new(path)
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)));
            if !inside {
                return Err(format!(
                    "playlist {} names {path}, outside its tree",
                    self.name
                ));
            }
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
