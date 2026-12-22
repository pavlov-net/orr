//! An FFT ocean: a wind sea's spectrum sampled into cascades of Fourier amplitudes, each
//! transformed every frame into the displacement, slopes and breaking of a periodic tile of
//! surface, after Tessendorf's [Simulating Ocean Water](https://people.computing.clemson.edu/~jtessen/reports/papers_files/coursenotes2004.pdf)
//! (2001), with the finite-depth JONSWAP and TMA spectra and swell of Horvath's
//! [Empirical Directional Wave Spectra for Computer Graphics](https://doi.org/10.1145/2791261.2791267)
//! (2015) and the whitecap coverage of Dupuy and Bruneton's
//! [Real-time Animation and Rendering of Ocean Whitecaps](https://doi.org/10.1145/2407746.2407761)
//! (2012).
//!
//! A cascade holds the waves of one band of wavenumbers, so a few small transforms cover waves
//! from kilometers to centimeters. Each texture has a mip chain, and every read takes the level
//! its footprint resolves: distant water shows the long waves alone, and the slope variance of
//! the waves it drops widens its highlight instead.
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
//! 1. Describe the sea with [`Ocean`] and create an [`OceanState`] with [`OceanState::new`].
//! 2. Give the water's material [`OceanState::data`] as its consumer data and the linked
//!    surface's id, and set a producer entry from [`OceanPatches::desc`] with the linked
//!    displacement's id.
//! 3. Each frame, during scene compute ([`orr::Frame::update_scenes`]), call
//!    [`OceanState::record`] to advance the waves and [`OceanPatches::record`] to emit the
//!    patches around the viewer.
//!
//! [`OceanQueries`] reads the water's height, normal and velocity at points back to the CPU.

mod patches;
mod query;
mod spectrum;
mod state;

pub use patches::OceanPatches;
pub use query::{OceanQueries, OceanQuery};
pub use shaders::ocean::{OCEAN_MAX_CASCADES, OCEAN_MAX_LEVELS, OCEAN_MAX_SIZE};
pub use shaders::types::*;
pub use spectrum::Spectrum;
pub use state::{Cascade, Foam, Ocean, OceanState};

/// Generated kernel modules and the Rust types of the crate's Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}
