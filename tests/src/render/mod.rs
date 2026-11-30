//! The render area: scenes from orr_assets rendered by orr and compared with their oracles.
//! `render_gpu` renders them and `render_cpu` checks what needs no GPU.

pub mod flip;
pub mod gates;
pub mod image;
pub mod playlist;
pub mod reference;
pub mod run;
pub mod scene;

use std::path::PathBuf;

use playlist::{ASSETS_VAR, Lock};
use scene::{Loaded, scenes_in};

/// Which files of a pinned playlist a run needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Files {
    /// The stages alone, to read their headers.
    Headers,
    /// Everything the scenes render and compare with.
    All,
}

/// Whether the scenes come from the local checkout [`ASSETS_VAR`] names, which may be work in
/// progress, rather than a pinned release.
pub fn local() -> bool {
    std::env::var_os(ASSETS_VAR).is_some()
}

/// The scenes a run renders: those of the checkout [`ASSETS_VAR`] names, tagged `quick` unless
/// `complete`, or else those of the pinned quick or complete playlist; with the stages whose
/// header fails to load. `None` when that playlist has no pin.
pub fn scenes(complete: bool, files: Files) -> Result<Option<Loaded>, String> {
    if let Some(dir) = std::env::var_os(ASSETS_VAR) {
        let (scenes, broken) = scenes_in(&PathBuf::from(dir))?;
        let scenes = scenes
            .into_iter()
            .filter(|s| complete || s.quick())
            .collect();
        return Ok(Some((scenes, broken)));
    }
    let lock = Lock::load()?;
    let name = if complete { "complete" } else { "quick" };
    let Some(pin) = lock.pin(name) else {
        return Ok(None);
    };
    let playlist = pin.fetch()?;
    let root = pin.tree(&playlist, |path| {
        files == Files::All || (path.starts_with("scenes/") && path.ends_with(".usda"))
    })?;
    scenes_in(&root).map(Some)
}
