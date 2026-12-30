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
//! 4. Where there is relief, give its heights with [`CloudState::set_ground`].
//! 5. Each frame, during scene compute, record the atmosphere's passes and then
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
//! - The ground's shadow on the clouds and the air comes from its height map, by the same nested maps.
//!   Light the air scatters more than once is in no shadow.
//! - The sky lights clouds evenly from above, and the ground below them by its albedo.
//! - Surfaces take light from the clouds by lighting's one bake at the scene's focus.
//!
//! # Air over relief
//!
//! Over a [`Ground`] the air is simulated as the clouds' clock runs, by a model of a stratified
//! atmosphere in the cells of a grid, with buoyancy, the heat of condensation, the planet's turn and
//! drag. It says where the air at each point would be without the relief: clouds keep the shape they
//! have there, thicken where air rises past the altitude at which its water condenses, and thin out
//! where it sinks. The model leaves out:
//!
//! - relief narrower than its cells, a 384th of the map across;
//! - rain, so air dries on its way down a lee only by as much as it rose before;
//! - the sun's heating of slopes, and the surface's of the air.
//!
//! Air that starts to move takes hours of the clock to settle, which the GPU works through before the
//! first frame. [`CloudState::set_air_store`] names a directory that keeps it for the next run.
//!
//! Its eddies are as chaotic as real ones: a difference in rounding, as between two devices, grows
//! into other eddies in the most turbulent air.

mod flow;
mod noise;
mod slab;
mod state;
mod store;

pub use slab::{DEPTH_KNEE, Droplets, MAX_DEPTH, MODES, SUN_SIZE, Slab};
pub use state::{ClearAir, CloudState};
pub use store::trim_air_store;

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

/// The wind that carries a planet's clouds: at each altitude the whole planet's air turns about one
/// axis, so any stretch of time moves the clouds without tearing them.
///
/// A vector holds a turn: its cross product with a zenith is the velocity there, m/s. Water clouds
/// move with the low wind and lean toward the high one along the path of their updraft; ice moves
/// with the high wind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wind {
    /// The turn of the air at the cloud bases, m/s.
    pub low: Vec3,
    /// The turn of the air at the top of the clouds' shell, m/s.
    pub high: Vec3,
}

impl Wind {
    /// Still air.
    pub const CALM: Self = Self {
        low: Vec3::ZERO,
        high: Vec3::ZERO,
    };

    /// The turns that blow at `low` and `high`, m/s, over the unit zenith `up`. What of them points
    /// along `up` counts for nothing. A quarter of the planet away along them the air stands still.
    pub fn over(up: Vec3, low: Vec3, high: Vec3) -> Self {
        Self {
            low: up.cross(low),
            high: up.cross(high),
        }
    }
}

/// The ground's relief about a point, for its shadow on the clouds and the air, and the air's flow
/// over it
/// ([`CloudState::set_ground`]). Its map is the plane that touches the planet's sea there, seen from
/// the planet's center.
#[derive(Clone, Copy, Debug)]
pub struct Ground<'a> {
    /// The zenith of the map's middle in world space.
    pub up: Vec3,
    /// The direction in world space that the map's rows run along; its columns run along its cross
    /// product with `up`.
    pub across: Vec3,
    /// The map's width, m: at least a few times the mountains', whose waves the air brings along.
    pub width: f32,
    /// The land's roughness length, m, which slows the air next to it: about 0.0002 for water,
    /// 0.001 for snow, 0.03 for grass and 1 for forest.
    pub roughness: f32,
    /// Texels across the map.
    pub size: u32,
    /// Heights above the sea at the texels' middles, m, row by row. Those of a sea's floor count as
    /// the sea's.
    pub heights: &'a [f32],
}

/// A planet's clouds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clouds {
    /// Which weather: every seed has its own.
    pub seed: u32,
    /// More or less cloud everywhere: about 1 overcasts a clear region and -1 clears a cloudy one.
    pub cover: f32,
    /// More or less high ice cloud everywhere: 1 veils the whole sky and -1 leaves none.
    pub ice: f32,
    /// More or less heaped cloud everywhere: 1 heaps all of it up into cumulus and -1 spreads it out
    /// into sheets.
    pub convection: f32,
    /// Altitude of the lowest cloud bases, m.
    pub bottom: f32,
    /// Altitude the highest clouds stay under, m.
    pub top: f32,
    /// Extinction inside a dense cloud, 1/m.
    pub density: f32,
    /// Mean droplet diameter, um, in 5 to 50.
    pub droplet_diameter: f32,
    /// What carries the clouds as their clock runs ([`CloudState::set_clock`]).
    pub wind: Wind,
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
            ice: 0.0,
            convection: 0.0,
            bottom: 900.0,
            top: 13_000.0,
            density: 0.05,
            droplet_diameter: 20.0,
            wind: Wind::CALM,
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
