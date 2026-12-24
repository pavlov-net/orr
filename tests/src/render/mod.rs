//! The render area: scenes from orr_assets rendered by orr and compared with their oracles.
//! `//tests/render:quick_test` renders them and `:cpu_test` checks what needs no GPU.

pub mod compare;
pub mod coverage;
pub mod flip;
pub mod gates;
pub mod image;
pub mod known;
pub mod masks;
pub mod playlist;
pub mod reference;
pub mod report;
pub mod run;
pub mod scene;
pub mod shot;
pub mod single_frame;

use playlist::{PLAYLISTS_VAR, Playlist, RELEASED_VAR};
use scene::Loaded;
use test_util::dirs;

/// Whether the playlists are the local ones [`PLAYLISTS_VAR`] names, which may be work in
/// progress, rather than a pinned release's.
pub fn local() -> bool {
    dirs::given(PLAYLISTS_VAR).is_some()
}

/// The scenes of the quick playlist, or the complete one if `complete`: the local one
/// [`PLAYLISTS_VAR`] names, or else the pinned one; with those whose header fails to load.
pub fn scenes(complete: bool) -> Result<Loaded, String> {
    let root = dirs::given(PLAYLISTS_VAR)
        .or_else(|| std::env::var_os(RELEASED_VAR).map(Into::into))
        .ok_or_else(|| format!("{RELEASED_VAR} is unset; `bazel test` fetches what it names"))?;
    let name = if complete {
        "complete.toml"
    } else {
        "quick.toml"
    };
    let playlist = Playlist::read(&root.join(name))?;
    Ok(scene::load(&playlist, &root))
}
