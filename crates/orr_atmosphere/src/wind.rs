use orr::math::Vec3;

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

    /// Velocities at the cloud base and top above a unit zenith, in world space, m/s.
    pub fn at(self, up: Vec3) -> [Vec3; 2] {
        [self.low.cross(up), self.high.cross(up)]
    }

    /// The turns that blow at `low` and `high`, m/s, over the unit zenith `up`. What of them points
    /// along `up` counts for nothing. A quarter of the planet away along them the air stands still.
    pub fn over(up: Vec3, low: Vec3, high: Vec3) -> Self {
        Self {
            low: up.cross(low),
            high: up.cross(high),
        }
    }
}
