//! Color for orr: RGB primaries ([`RgbPrimaries`], [`Primaries`]) and matrices between them and
//! CIE XYZ, chromaticities ([`Chromaticity`], [`uv_1976`]), the CIE 1931 color matching functions
//! ([`CIE_1931_CMF`]) and illuminant D65 ([`CIE_D65`]), [`luminance`], and transfer functions
//! ([`srgb_decode`], [`srgb_encode`], [`pq_decode`], [`pq_encode`], [`hlg_decode`]).
//!
//! # Rust API
//!
//! orr renders in linear Rec.2020. RGB primary conversion matrices are
//! [`DMat3`](orr_math::DMat3)s derived in `f64` from the chromaticities and act on linear RGB
//! as `m * rgb` (or use [`rec709_to_rec2020`] directly):
//!
//! ```
//! use orr_color::RgbPrimaries;
//! use orr_math::DVec3;
//!
//! let to_rec2020 = RgbPrimaries::REC709.matrix_to(RgbPrimaries::REC2020);
//! let rec2020 = to_rec2020 * DVec3::new(1.0, 0.5, 0.25);
//! ```
//!
//! Enable the optional `serde` feature for `Deserialize` on [`Primaries`].
//!
//! # Slang modules
//!
//! `orr_shaders` makes `orr_color.*` available in every shader build; load the public modules
//! with `import orr_color;`:
//!
//! - `orr_color.primaries` — `f32` matrices to and from Rec.2020.
//! - `orr_color.luminance`, `orr_color.transfer` (sRGB and PQ), `orr_color.chromaticity`.
//! - `orr_color.ictcp`, `orr_color.gamut` (SDR gamut compression),
//!   [`orr_color.oklab`](https://bottosson.github.io/posts/oklab/) and `orr_color.alpha`.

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
