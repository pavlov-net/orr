//! Clouds over a whole planet, seen from the ground, the air or space.
//!
//! The clouds are droplets in a shell of [`orr_atmosphere`]'s planet. A weather map made from a seed
//! places them: storm tracks with cyclones, towers at the equator, sheets and fields of small
//! clouds between, and ice high above. Noise shapes them, and noise finer than a pixel counts by its
//! distribution, so a view from space has the mean of a view from close by.
//!
//! # Usage
//!
//! 1. Link `CloudySky` as the environment and `CloudyAir` as the medium of orr's kernels, both of
//!    `orr_clouds.clouds`, with `Build::link`.
//! 2. Create an [`orr_atmosphere::AtmosphereState`] and a [`CloudState`] over it.
//! 3. Give the scene [`CloudState::data`] with
//!    [`SceneWriter::set_environment`](orr::scene::SceneWriter::set_environment) and
//!    [`set_medium`](orr::scene::SceneWriter::set_medium).
//! 4. Each frame, during scene compute, record the atmosphere's passes and then
//!    [`CloudState::record`].
//!
//! A scene of the same kernels with no clouds takes [`ClearAir`]'s data instead, and its pipelines
//! hold none of the clouds' code.
//!
//! # What is exact and what is not
//!
//! Droplets scatter by Jendersie and d'Eon's fit of Mie scattering, but for its narrow forward lobe:
//! light turned less than a degree or so counts as let through ([`Droplets`]), so the sun's glow
//! through thin cloud is too tight. The accumulation reference ([`CloudState::set_exact`]) path traces
//! the rest with the air. Real time marches each view ray once and approximates:
//!
//! - Light scattered before comes from a solution for a uniform slab ([`Slab`]) as deep as the cloud
//!   is toward the sun. It holds inside wide sheets. A cloud that stands alone leans its slab toward
//!   the sun by an amount fitted to the reference, and light that leaves its other sides is missing.
//! - Sunlight on the clouds, the air and the ground passes the clouds in front by nested maps of
//!   their depth toward the sun, made around the scene's focus.
//! - The sky lights clouds evenly from above, and the ground below them by its albedo.
//! - Surfaces take light from the clouds by lighting's one bake at the scene's focus.

mod noise;
mod slab;
mod state;

pub use slab::{DEPTH_KNEE, Droplets, MAX_DEPTH, MODES, SUN_SIZE, Slab};
pub use state::{ClearAir, CloudState};

use orr::math::Vec3;
use orr::scene::{EnvironmentData, MediumData};
use orr_shaders::bytemuck::{Pod, Zeroable};

/// Generated kernel modules and the Rust types of the crate's Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

pub use shaders::types::*;

impl EnvironmentData for CloudsGpu {
    const TYPE: &'static str = "CloudySky";
    const DRAWN: bool = true;
}

impl MediumData for CloudsGpu {
    const TYPE: &'static str = "CloudyAir";
    const LAYERED: bool = true;
}

/// A [`CloudsGpu`] without clouds, whose scenes compile none of their code.
#[repr(transparent)]
#[derive(Clone, Copy, Pod, Zeroable)]
#[bytemuck(crate = "orr_shaders::bytemuck")]
pub struct ClearGpu(CloudsGpu);

impl EnvironmentData for ClearGpu {
    const TYPE: &'static str = "CloudySky";
    const DRAWN: bool = true;
}

impl MediumData for ClearGpu {
    const TYPE: &'static str = "CloudyAir";
}

/// A planet's clouds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clouds {
    /// Which weather: every seed has its own.
    pub seed: u32,
    /// More or less cloud everywhere: about 1 overcasts a clear region and -1 clears a cloudy one.
    pub cover: f32,
    /// Altitude of the lowest cloud bases, m.
    pub bottom: f32,
    /// Altitude the highest clouds stay under, m.
    pub top: f32,
    /// Extinction inside a dense cloud, 1/m.
    pub density: f32,
    /// Mean droplet diameter, um, in 5 to 50.
    pub droplet_diameter: f32,
    /// How fast the clouds' shapes drift, m/s, in the frame [`pole`](Self::pole) is given in. The
    /// weather itself stays where it is.
    pub wind: Vec3,
    /// The planet's north pole, a unit direction in world space.
    pub pole: Vec3,
    /// A direction in world space whose half plane from the pole is longitude 0; not along the pole.
    pub prime: Vec3,
    /// Most steps of a view ray.
    pub steps: u32,
}

impl Default for Clouds {
    fn default() -> Self {
        Self {
            seed: 1,
            cover: 0.0,
            bottom: 900.0,
            top: 13_000.0,
            density: 0.05,
            droplet_diameter: 20.0,
            wind: Vec3::ZERO,
            pole: Vec3::Y,
            prime: Vec3::X,
            steps: 128,
        }
    }
}

impl Clouds {
    fn check(&self) {
        assert!(
            0.0 <= self.bottom && self.bottom < self.top,
            "the clouds' shell needs a bottom below its top"
        );
        assert!(
            (5.0..=50.0).contains(&self.droplet_diameter),
            "the droplets' phase function is fitted from 5 to 50 um"
        );
        assert!(self.density > 0.0, "clouds need an extinction above 0");
        assert!(self.steps > 0, "a view ray needs steps");
        assert!(
            self.pole.cross(self.prime).length() > 1e-3 * self.pole.length() * self.prime.length(),
            "the prime direction must not lie along the pole"
        );
    }
}
