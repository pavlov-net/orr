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
//! `[workspace.metadata.setup.playlists]` in the workspace's `Cargo.toml` pins the quick and
//! complete playlists of an orr_assets release by its tag and their sha256. A release's assets are its playlists, `quick.toml` and
//! `complete.toml`; `SHA256SUMS`, their sha256s; and every other file once, named by its
//! sha256. Renovate finds a pinned sha256 in `SHA256SUMS` and bumps it to the same playlist's
//! in each new release:
//!
//! ```toml
//! quick = { tag = "render-2026.12.01", sha256 = "<the sha256 of quick.toml>" }
//! ```
//!
//! `cargo run -p setup -- --dev`, and `xtask test` before it runs the render area, download a released
//! playlist to `.tools/render/<playlist sha256>.toml` and the files a run takes to
//! `.tools/render/<playlist sha256>/`, at their paths, so a stage's relative references resolve
//! as they do in the release. Each is checked against its sha256. The tests only read them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Deserialize;

use crate::{Result, fetch, tools_dir};

const RELEASES: &str = "https://github.com/pavlov-net/orr_assets/releases/download";

/// The environment variable naming a directory of local playlists, `quick.toml` and
/// `complete.toml`, to run instead of the pins.
pub const PLAYLISTS_VAR: &str = "ORR_PLAYLISTS";

/// Which files of a pinned playlist a run needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Files {
    /// The stages alone, to read their headers.
    Headers,
    /// Everything the scenes render and compare with.
    All,
}

/// What a run of the render area reads of playlist `name`: every file of quick, which
/// `render_gpu` runs, and of complete when it runs that; else complete's stages, which
/// `render_cpu` reads.
pub fn needs(name: &str, complete: bool) -> Files {
    if name == "quick" || complete {
        Files::All
    } else {
        Files::Headers
    }
}

/// A playlist of an orr_assets release, by its sha256.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pin {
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
    /// Its reference renders, in replica order; none until they are rendered.
    #[serde(default)]
    pub replicas: Vec<String>,
    /// The record the script that rendered them keeps.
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
    pub fn read(path: &Path) -> Result<Self> {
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

    /// Whether `files` takes the file at `path`.
    pub fn takes(&self, files: Files, path: &str) -> bool {
        files == Files::All || self.scenes.iter().any(|e| e.stage == path)
    }
}

/// Whether `path` is a relative path that stays inside the directory it is relative to.
fn inside(path: &str) -> bool {
    !path.is_empty()
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// Whether `text` is a sha256 in lowercase hex.
fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl Pin {
    fn file(&self) -> PathBuf {
        tools_dir()
            .join("render")
            .join(format!("{}.toml", self.sha256))
    }

    /// The directory the playlist's paths are relative to.
    pub fn root(&self) -> PathBuf {
        tools_dir().join("render").join(&self.sha256)
    }

    /// The fetched playlist `name`, with every path it lists inside its tree and hashed.
    pub fn playlist(&self, name: &str) -> Result<Playlist> {
        let file = self.file();
        if !file.exists() {
            return Err(format!(
                "playlist {name} isn't fetched: `cargo run -p setup -- --dev` fetches it"
            ));
        }
        let playlist = Playlist::read(&file).map_err(|e| format!("playlist {name}: {e}"))?;
        let listed = playlist.sha256.keys().map(String::as_str);
        let named = playlist
            .scenes
            .iter()
            .flat_map(|e| e.paths().map(String::as_str));
        for path in listed.chain(named) {
            if !inside(path) {
                return Err(format!("playlist {name} names {path}, outside its tree"));
            }
            match playlist.sha256.get(path) {
                None => return Err(format!("playlist {name} has no sha256 for {path}")),
                // It names a release asset.
                Some(sha256) if !is_sha256(sha256) => {
                    return Err(format!("playlist {name} has sha256 {sha256:?} for {path}"));
                }
                Some(_) => {}
            }
        }
        Ok(playlist)
    }

    /// The root of the playlist's tree, once every file `files` takes is there.
    pub fn tree(&self, name: &str, playlist: &Playlist, files: Files) -> Result<PathBuf> {
        let root = self.root();
        for path in playlist.sha256.keys().filter(|p| playlist.takes(files, p)) {
            if !root.join(path).exists() {
                return Err(format!(
                    "{path} of playlist {name} isn't fetched: `cargo run -p setup -- --dev` fetches it"
                ));
            }
        }
        Ok(root)
    }

    /// Downloads playlist `name` and the files `files` takes, where they aren't yet; whether it
    /// downloaded any.
    pub fn fetch(&self, name: &str, files: Files) -> Result<bool> {
        /// Downloads that run at once.
        const CONNECTIONS: usize = 8;
        if !is_sha256(&self.sha256) {
            return Err(format!(
                "playlist {name} is pinned to sha256 {:?}",
                self.sha256
            ));
        }
        let fetched = self.download(&format!("{name}.toml"), &self.sha256, &self.file())?;
        let playlist = self.playlist(name)?;
        let root = self.root();
        let missing: Vec<(&String, PathBuf)> = playlist
            .sha256
            .iter()
            .filter(|(path, _)| playlist.takes(files, path))
            .map(|(path, sha256)| (sha256, root.join(path)))
            .filter(|(_, to)| !to.exists())
            .collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let workers: Vec<_> = (0..CONNECTIONS.min(missing.len()))
                .map(|_| {
                    s.spawn(|| {
                        while let Some((sha256, to)) =
                            missing.get(next.fetch_add(1, Ordering::Relaxed))
                        {
                            self.download(sha256, sha256, to)?;
                        }
                        Ok::<_, String>(())
                    })
                })
                .collect();
            workers
                .into_iter()
                .try_for_each(|w| w.join().expect("a download thread"))
        })?;
        Ok(fetched || !missing.is_empty())
    }

    /// Downloads the release's asset `asset`, whose sha256 is `sha256`, to `to` unless it is
    /// there; whether it downloaded.
    fn download(&self, asset: &str, sha256: &str, to: &Path) -> Result<bool> {
        if to.exists() {
            return Ok(false);
        }
        let url = format!("{RELEASES}/{}/{asset}", self.tag);
        fetch::write(to, &fetch::checked(&url, sha256)?)?;
        Ok(true)
    }
}
