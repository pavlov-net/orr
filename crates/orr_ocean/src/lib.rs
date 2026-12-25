//! An FFT ocean: a wind sea's spectrum sampled into cascades of Fourier amplitudes, each
//! transformed every frame into the displacement, slopes and breaking of a periodic tile of
//! surface, after Tessendorf's [Simulating Ocean Water](https://people.computing.clemson.edu/~jtessen/reports/papers_files/coursenotes2004.pdf)
//! (2001). The waves are those of Elfouhaily et al.'s [unified
//! spectrum](https://doi.org/10.1029/97JC00467) (1997), from the swell's hundreds of meters down
//! to the ripples surface tension carries, with the finite-depth factor of the TMA spectrum, the
//! swell of Horvath's
//! [Empirical Directional Wave Spectra for Computer Graphics](https://doi.org/10.1145/2791261.2791267)
//! (2015) and whitecaps where the waves fold, after Dupuy and Bruneton's
//! [Real-time Animation and Rendering of Ocean Whitecaps](https://doi.org/10.1145/2407746.2407761)
//! (2012).
//!
//! A cascade holds the waves of one band of wavenumbers, so a few small transforms cover waves
//! from a kilometer to a centimeter. Each texture has a mip chain, and every read takes the level
//! its footprint resolves: distant water shows the long waves alone, and the slope variance of
//! the waves it drops, with that of the ripples no cascade holds, widens its highlight instead.
//! The sun's glitter so has the spectrum's own size from the beach to orbit. Every read mixes
//! three places of the tile, drawn anew for each corner of a triangle lattice, so no tile repeats.
//!
//! # The water's place
//!
//! The waves are functions of a [`Chart`], a flat map of the water's rest surface: a plane, or a
//! sphere of a planet's radius mapped stereographically about a point. [`OceanPatches::follow`]
//! keeps the water's own origin under the viewer and says where to put it each frame, so
//! coordinates near the viewer stay small wherever on the planet it is.
//!
//! The water is one sheet at the chart's height 0, which goes on under the land: a shore is where
//! the ground comes up through it, so the ground reaches down to its real depths beside the
//! shore. A [`Ground`] height map calms the waves over shallow water, down to still water where it
//! is dry.
//!
//! # Build-time linking
//!
//! `orr_ocean.ocean` provides the Slang types `OceanDisplacement` and `OceanSurface` (loadable
//! from custom kernels with `import orr_ocean;`). Link them into `orr`'s displacement and
//! surface link points from your `build.rs`:
//!
//! ```rust,ignore
//! use orr_shaders::build::{Build, LinkPoint};
//!
//! Build::new()?
//!     .dep("orr_ocean")
//!     .link(LinkPoint::Displacement, "ocean", "orr_ocean.ocean", "OceanDisplacement")
//!     .link(LinkPoint::Surface, "ocean", "orr_ocean.ocean", "OceanSurface")
//!     .compile()?;
//! ```
//!
//! # Runtime usage
//!
//! 1. Describe the sea with [`Ocean`], on the planet's [`Chart::sphere`], create an
//!    [`OceanState`] with [`OceanState::new`] and patches with [`OceanPatches::new`].
//! 2. Give the water's material [`OceanState::data`] as its consumer data and the linked
//!    surface's id, make a transform group of one placement for the water alone, and set a
//!    producer entry from [`OceanPatches::desc`] with the linked displacement's id.
//! 3. Each frame, before scene compute, call [`OceanPatches::follow`] with the eye, move the
//!    transform group to the [`Placement`]'s anchor and write its transform.
//! 4. During scene compute ([`orr::Frame::update_scenes`]), call [`OceanState::record`] to
//!    advance the waves and then [`OceanPatches::record`] to emit the patches.
//!
//! Water that a scene's own flat mesh shows, such as a lake's, needs no patches: link
//! `OceanSheet` as a surface instead of `OceanSurface`, give the mesh's material its id and
//! [`OceanState::data`], and call [`OceanState::follow`] each frame. Its waves turn the mesh's
//! normals and don't move it.
//!
//! [`OceanQueries`] reads the water's height, normal and velocity at points back to the CPU.

mod chart;
mod patches;
mod query;
mod spectrum;
mod state;

pub use chart::{Chart, Placement};
pub use patches::OceanPatches;
pub use query::{OceanQueries, OceanQuery};
pub use shaders::ocean::{OCEAN_MAX_CASCADES, OCEAN_MAX_LEVELS, OCEAN_MAX_SIZE};
pub use shaders::types::*;
pub use spectrum::Spectrum;
pub use state::{Cascade, Foam, Ground, Ocean, OceanState};

/// Generated kernel modules and the Rust types of the crate's Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}
