//! The render area: scenes from orr_assets rendered by orr and compared with their oracles.
//! `render_gpu` renders them and `render_cpu` checks what needs no GPU.

pub mod compare;
pub mod coverage;
pub mod flip;
pub mod gates;
pub mod image;
pub mod known;
pub mod masks;
pub mod reference;
pub mod report;
pub mod run;
pub mod scene;
pub mod shot;
pub mod single_frame;

use std::path::PathBuf;

use scene::Loaded;
use setup::Pins;
pub use setup::playlist::Files;
use setup::playlist::{PLAYLISTS_VAR, Playlist};

/// Whether the playlists are the local ones [`PLAYLISTS_VAR`] names, which may be work in
/// progress, rather than pinned releases.
pub fn local() -> bool {
    std::env::var_os(PLAYLISTS_VAR).is_some()
}

/// The scenes of the quick playlist, or the complete one if `complete`: the local one
/// [`PLAYLISTS_VAR`] names, or else the pinned one; with those whose header fails to load.
/// `None` when that playlist has no pin.
pub fn scenes(complete: bool, files: Files) -> Result<Option<Loaded>, String> {
    let name = if complete { "complete" } else { "quick" };
    if let Some(dir) = std::env::var_os(PLAYLISTS_VAR) {
        let file = PathBuf::from(dir).join(format!("{name}.toml"));
        let playlist = Playlist::read(&file)?;
        let root = file.parent().expect("a file in a directory");
        return Ok(Some(scene::load(&playlist, root)));
    }
    let pins = Pins::load()?;
    let Some(pin) = pins.playlists.get(name) else {
        return Ok(None);
    };
    let playlist = pin.playlist(name)?;
    let root = pin.tree(name, &playlist, files)?;
    Ok(Some(scene::load(&playlist, &root)))
}
