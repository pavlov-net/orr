//! Terrain on orr: the ground, what grows on it and the sea beside it.
//!
//! [`ground`] shows an application's land under its own materials, [`grass`] draws and traces
//! fields of blades derived each frame, with nothing stored per blade, and [`ocean`] lays a wind sea
//! out to the horizon, whose waves calm toward the land's shores. Each works without the others.

mod chart;
pub mod grass;
pub mod ground;
pub mod ocean;
mod space;
pub mod tiles;

pub use chart::{Chart, Placement};

/// Generated kernel modules and the Rust types of the crate's Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

/// The records the kernels read, as this crate's Slang lays them out.
///
/// `Field` is a frame's grass: what [`Grass::write`](grass::Grass::write) returns
/// and the linked geometry takes as its consumer data.
pub mod gpu {
    pub use crate::shaders::types::*;
}

/// A failure of the terrain.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// orr failed: a scene call, a GPU allocation or a kernel that does not match.
    #[error(transparent)]
    Orr(#[from] orr::Error),
    /// A budget has too little room.
    #[error("{what}: more than {capacity}")]
    Capacity {
        /// What ran out.
        what: &'static str,
        /// How many of it there are.
        capacity: u32,
    },
    /// A value given to the terrain cannot be used.
    #[error("{0}")]
    Input(&'static str),
}

impl From<orr::scene::Error> for Error {
    fn from(e: orr::scene::Error) -> Self {
        Self::Orr(e.into())
    }
}

impl From<orr::gpu::Error> for Error {
    fn from(e: orr::gpu::Error) -> Self {
        Self::Orr(e.into())
    }
}

/// The result of a terrain call.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// PCG hash (Jarzynski and Olano 2020), as `orr_shaders.random`'s.
pub(crate) fn pcg(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}
