//! The planet's clouds, in the frame of [`planet`].

use orr_clouds::Clouds;

use crate::planet::{self, Geodetic};

/// Clouds whose weather map lies along the planet's own latitudes and longitudes.
pub fn clouds() -> Clouds {
    let zenith = |latitude| planet::up(Geodetic::new(latitude, 0.0, 0.0).position()).as_vec3();
    Clouds {
        pole: zenith(90.0),
        prime: zenith(0.0),
        ..Clouds::default()
    }
}
