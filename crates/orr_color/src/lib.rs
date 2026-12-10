//! Color for orr: RGB primaries and the matrices between them and CIE XYZ, chromaticities,
//! the CIE 1931 color matching functions and illuminant D65, luminance, and the sRGB, PQ and
//! HLG transfer functions.
//!
//! orr renders in linear Rec.2020. RGB primary conversion matrices are
//! [`DMat3`](orr_math::DMat3)s derived in f64 from the chromaticities and act on linear RGB
//! as `m * rgb`:
//!
//! ```
//! use orr_color::RgbPrimaries;
//! use orr_math::DVec3;
//!
//! let to_rec2020 = RgbPrimaries::REC709.matrix_to(RgbPrimaries::REC2020);
//! let rec2020 = to_rec2020 * DVec3::new(1.0, 0.5, 0.25);
//! ```
//!
//! Slang has what kernels use of these in f32 as the modules `orr_color.primaries` (the
//! matrices to and from Rec.2020), `orr_color.luminance`, `orr_color.transfer`
//! (sRGB and PQ) and `orr_color.chromaticity` (without CIE 1976 u'v'). The crate also provides
//! `orr_color.ictcp`, `orr_color.gamut` (SDR gamut compression), `orr_color.oklab` and
//! `orr_color.alpha`. Every shader build that `orr_shaders` runs can import them, and an app's
//! kernels load the ones meant for them with `import orr_color;`.

#![forbid(unsafe_code)]

mod chromaticity;
mod cmf;
mod d65;
mod luminance;
mod primaries;
mod srgb8;
mod transfer;

pub use chromaticity::{Chromaticity, cat16_rec2020, cie_xyz, delta_uv_1976, uv_1976};
pub use cmf::{CIE_1931_CMF, CIE_1931_CMF_FIRST_NM, CIE_1931_CMF_STEP_NM};
pub use d65::{CIE_D65, d65_rec2020_density};
pub use luminance::{LUMINOUS_EFFICACY, luminance};
pub use primaries::{Primaries, RgbPrimaries, rec709_to_rec2020};
pub use srgb8::{srgb8_decode, srgb8_decode_fixed, srgb8_encode, srgb8_encode_fixed};
pub use transfer::{
    EDR_REFERENCE_NITS, PQ_MAX_NITS, SCRGB_WHITE_NITS, hlg_decode, pq_decode, pq_encode,
    srgb_decode, srgb_encode,
};

/// The import root of the crate's Slang modules (`orr_color.*`), which `orr_shaders`' build
/// mounts in every shader build.
#[doc(hidden)]
pub const SHADER_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
