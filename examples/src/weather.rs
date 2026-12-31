//! The planet's clouds, in the frame of [`planet`].

use orr::math::Vec3;
use orr_atmosphere::{Clouds, Wind};

use crate::planet::{self, Geodetic};

/// [`clouds_over`] the frame's planet.
pub fn clouds() -> Clouds {
    clouds_over(&|latitude, longitude| {
        planet::up(Geodetic::new(latitude, longitude, 0.0).position()).as_vec3()
    })
}

/// Clouds whose weather map lies along the planet's own latitudes and longitudes, under westerlies.
/// `zenith` is that of a latitude and longitude, degrees.
pub fn clouds_over(zenith: &dyn Fn(f64, f64) -> Vec3) -> Clouds {
    Clouds {
        pole: zenith(90.0, 0.0),
        prime: zenith(0.0, 0.0),
        wind: Wind {
            low: zenith(90.0, 0.0) * 12.0,
            high: zenith(90.0, 0.0) * 45.0,
        },
        ..Clouds::default()
    }
}
