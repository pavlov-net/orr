//! Vector, matrix and quaternion types for orr's CPU-side code: the [`glam`] prelude,
//! re-exported alongside [`camera`] view/projection helpers and sub-pixel [`jitter`] sequences
//! ([`jitter::jitter`], [`jitter::jitter_phases`], [`jitter::pixel_jitter`]) for temporal
//! reconstruction and path sampling.
//!
//! Re-exported as `orr::math`. Import math from here so the `glam` version and features are
//! chosen in one place. GPU-facing and on-disk structs use plain arrays such as `[f32; 3]`, not
//! these types; convert with [`From`] or the `to_array` methods, such as [`Vec3::to_array`].

pub mod jitter;

pub use glam::prelude::*;

/// Projection and view matrices per handedness and graphics API.
pub use glam::camera;
