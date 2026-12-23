//! The planet's clouds, in the frame of [`planet`].

use orr_clouds::{Clouds, Wind};

use crate::planet::{self, Geodetic};

/// Clouds whose weather map lies along the planet's own latitudes and longitudes, under westerlies.
pub fn clouds() -> Clouds {
    let zenith = |latitude| planet::up(Geodetic::new(latitude, 0.0, 0.0).position()).as_vec3();
    Clouds {
        pole: zenith(90.0),
        prime: zenith(0.0),
        wind: Wind {
            low: zenith(90.0) * 12.0,
            high: zenith(90.0) * 45.0,
        },
        ..Clouds::default()
    }
}
