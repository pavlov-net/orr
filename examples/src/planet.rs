//! The frame the planet's examples share. Meters, right-handed, with y up, x east and -z north
//! at [`ANCHOR`], which is the origin, at sea level. The ground, the sea and the sky are one
//! sphere of the atmosphere's radius about [`center`], and heights are above sea level.

use orr::math::camera::rh::view;
use orr::math::{DQuat, DVec3, Quat, Vec3};
use orr_atmosphere::{Aerosol, Atmosphere};

use crate::fly::Camera;
use crate::window::Window;

/// The planet's radius, m: [`Atmosphere::earth`]'s.
pub const RADIUS: f64 = 6_360_000.0;

/// The shore the frame is laid out from: Kaikoura, New Zealand, where mountains of 2600 m stand
/// beside the Pacific.
pub const ANCHOR: Geodetic = Geodetic::new(-42.40, 173.69, 0.0);

/// A point by latitude and longitude, taken as angles on the sphere, and its height above the sea.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geodetic {
    /// Degrees north.
    pub latitude: f64,
    /// Degrees east.
    pub longitude: f64,
    /// m.
    pub height: f64,
}

impl Geodetic {
    pub const fn new(latitude: f64, longitude: f64, height: f64) -> Self {
        Self {
            latitude,
            longitude,
            height,
        }
    }

    /// The point in the frame.
    pub fn position(self) -> DVec3 {
        self.position_about(ANCHOR)
    }

    /// The point in the frame that lies about `anchor` as this one does about [`ANCHOR`].
    pub fn position_about(self, anchor: Self) -> DVec3 {
        // The chord from the anchor, whose terms stay as small as the point is near, so that
        // points beside the anchor keep their digits.
        let (lat, lat0) = (self.latitude.to_radians(), anchor.latitude.to_radians());
        let lon = (self.longitude - anchor.longitude).to_radians();
        let turn = 2.0 * (lon / 2.0).sin().powi(2);
        let east = lat.cos() * lon.sin();
        let north = (lat - lat0).sin() + lat0.sin() * lat.cos() * turn;
        let drop = 2.0 * ((lat - lat0) / 2.0).sin().powi(2) + lat0.cos() * lat.cos() * turn;
        let r = RADIUS + self.height;
        DVec3::new(r * east, self.height - r * drop, -r * north)
    }

    /// The point at `position` in the frame.
    pub fn from_position(position: DVec3) -> Self {
        let from_center = position - center();
        let up = from_center.normalize();
        let (sin0, cos0) = ANCHOR.latitude.to_radians().sin_cos();
        let [east, up, north] = [up.x, up.y, -up.z];
        let sin = up * sin0 + north * cos0;
        let toward = up * cos0 - north * sin0;
        Self {
            latitude: sin.atan2(east.hypot(toward)).to_degrees(),
            longitude: ANCHOR.longitude + east.atan2(toward).to_degrees(),
            height: height(position),
        }
    }
}

/// The planet's center.
pub const fn center() -> DVec3 {
    DVec3::new(0.0, -RADIUS, 0.0)
}

/// The zenith at `position`.
pub fn up(position: DVec3) -> DVec3 {
    (position - center()).normalize()
}

/// The height of `position` above the sea, m.
pub fn height(position: DVec3) -> f64 {
    let p = position;
    let r = (p - center()).length();
    // `r - RADIUS`, without subtracting two lengths of the planet's size.
    (p.length_squared() + 2.0 * RADIUS * p.y) / (r + RADIUS)
}

/// Earth's atmosphere over this planet, with the clean air of a coast far from cities and deserts.
pub fn atmosphere() -> Atmosphere {
    let earth = Atmosphere {
        aerosol: Aerosol::clean_continental(),
        ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
    };
    assert_eq!(f64::from(earth.planet_radius), RADIUS);
    earth
}

/// The sun's elevation above the anchor's horizon and its azimuth clockwise from north, degrees,
/// as [`direction`](crate::scene::direction) takes them: a morning sun over the sea, low enough
/// to shade the ranges.
pub const SUN: [f32; 2] = [32.0, 55.0];

/// A camera in the frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub position: DVec3,
    /// From view space into the frame.
    pub rotation: Quat,
    /// The vertical field of view, radians.
    pub fov_y: f32,
}

impl Pose {
    /// From `eye` toward `target`, with the eye's zenith up.
    pub fn looking(eye: DVec3, target: DVec3, fov_y: f32) -> Self {
        let toward = (target - eye).as_vec3();
        Self {
            position: eye,
            rotation: view::look_at_quat(Vec3::ZERO, toward, up(eye).as_vec3()).inverse(),
            fov_y,
        }
    }
}

/// A camera over the planet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetCamera {
    pub eye: Geodetic,
    /// What the view's middle looks at.
    pub target: Geodetic,
    /// The vertical field of view, radians.
    pub fov_y: f32,
}

impl PlanetCamera {
    pub fn position(&self) -> DVec3 {
        self.eye.position()
    }

    pub fn pose(&self) -> Pose {
        Pose::looking(self.position(), self.target.position(), self.fov_y)
    }

    /// The camera's rotation into the frame, with the eye's zenith up.
    pub fn rotation(&self) -> Quat {
        self.pose().rotation
    }

    /// Starts flying from this view with the horizon level.
    pub fn flight(&self, name: &'static str) -> Flight {
        let eye = self.position();
        let up = up(eye);
        let toward = self.target.position() - eye;
        let right = toward.cross(up).normalize();
        let back = right.cross(up);
        Flight {
            horizon: DQuat::from_rotation_axes(right, up, back),
            local: Camera {
                name,
                position: DVec3::Y * self.eye.height,
                yaw: 0.0,
                pitch: toward.dot(up).atan2(-toward.dot(back)) as f32,
                roll: 0.0,
                fov_y: self.fov_y,
            },
        }
    }
}

/// A fly camera in a tangent frame that follows it around the planet.
#[derive(Clone, Copy, PartialEq)]
pub struct Flight {
    horizon: DQuat,
    local: Camera,
}

impl Flight {
    pub fn pose(&self) -> Pose {
        Pose {
            position: center() + self.horizon * (DVec3::Y * (RADIUS + self.local.position.y)),
            rotation: self.horizon.as_quat() * self.local.rotation(),
            fov_y: self.local.fov_y,
        }
    }

    /// Speed scales with altitude up to the size of the planet, so a sustained climb
    /// stops accelerating. Returns whether the view changed.
    pub fn fly(&mut self, window: &mut Window, dt: f32) -> bool {
        let was = *self;
        let height = self.local.position.y;
        let speed = 20.0 + 0.1 * height.min(RADIUS) as f32;
        self.local.fly(window, speed, dt);

        // Travel the horizontal step along a great circle, carrying the heading with it.
        let p = self.local.position;
        if p.x != 0.0 || p.z != 0.0 {
            let turn = DQuat::from_scaled_axis(DVec3::Y.cross(p) / (RADIUS + height));
            self.horizon = (self.horizon * turn).normalize();
        }
        // The atmosphere needs an eye outside the planet.
        self.local.position = DVec3::Y * p.y.max(2.0);
        *self != was
    }
}

/// The view from space: 400 km over the Pacific, looking north along the ranges to the anchor's
/// coast and the planet's edge.
pub const SPACE: PlanetCamera = PlanetCamera {
    eye: Geodetic::new(-46.2, 176.6, 400_000.0),
    target: Geodetic::new(-41.6, 173.2, 0.0),
    fov_y: 0.63,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::KeyCode;

    #[test]
    fn strafing_along_the_equator_keeps_the_horizon_and_heading() {
        let view = |longitude| PlanetCamera {
            eye: Geodetic::new(0.0, longitude, 400_000.0),
            target: Geodetic::new(4.0, longitude, 0.0),
            fov_y: 0.6,
        };
        let start = view(120.0);
        let mut flight = start.flight("equator");
        let check = |actual: Pose, expected: Pose| {
            assert!(actual.position.distance(expected.position) < 1e-8);
            for axis in [Vec3::X, Vec3::NEG_Z] {
                assert!((actual.rotation * axis).distance(expected.rotation * axis) < 1e-6);
            }
        };
        check(flight.pose(), start.pose());
        let mut right = Window::with_input(&[KeyCode::KeyD, KeyCode::ShiftLeft], [0.0; 2]);
        assert!(flight.fly(&mut right, 30.0));
        let longitude = Geodetic::from_position(flight.pose().position).longitude;
        assert!(longitude > start.eye.longitude);
        check(flight.pose(), view(longitude).pose());
    }

    #[test]
    fn looking_and_climbing_follow_the_local_vertical() {
        let mut flight = SPACE.flight("orbit");
        let start = flight.pose();
        let mut look = Window::with_input(&[], [100.0, -100.0]);
        assert!(flight.fly(&mut look, 0.1));
        let turned = flight.pose();
        let forward = turned.rotation * Vec3::NEG_Z;
        assert!(forward.dot(start.rotation * Vec3::X) > 0.0);
        assert!(forward.dot(start.rotation * Vec3::Y) > 0.0);
        assert!(!flight.fly(&mut look, 0.1));

        let mut rise = Window::with_input(&[KeyCode::KeyE], [0.0; 2]);
        flight.fly(&mut rise, 1.0);
        let step = flight.pose().position - start.position;
        assert!(step.normalize().distance(up(start.position)) < 1e-12);
    }

    #[test]
    fn positions_agree_with_the_sphere_and_return() {
        // The rotation from Earth-centered axes to the frame, written out.
        let (sin0, cos0) = ANCHOR.latitude.to_radians().sin_cos();
        for (lat, lon, h) in [
            (-42.40, 173.69, 0.0),
            (-42.400_01, 173.690_01, 2.0),
            (-41.996, 173.663, 2885.0),
            (-45.2, 178.2, 400_000.0),
            (51.0, -100.0, 0.0),
        ] {
            let p = Geodetic::new(lat, lon, h).position();
            let (sin, cos) = f64::to_radians(lat).sin_cos();
            let (east, toward) = (lon - ANCHOR.longitude).to_radians().sin_cos();
            let (x, y, z) = (
                cos * east,
                sin * sin0 + cos * toward * cos0,
                sin * cos0 - cos * toward * sin0,
            );
            let want = center() + DVec3::new(x, y, -z) * (RADIUS + h);
            assert!(p.distance(want) < 1e-8, "{lat} {lon}: {p} is not {want}");

            let back = Geodetic::from_position(p);
            assert!((back.latitude - lat).abs() < 1e-12, "{back:?}");
            let turns = (back.longitude - lon) / 360.0;
            assert!((turns - turns.round()).abs() < 1e-14, "{back:?}");
            assert!((back.height - h).abs() < 1e-8, "{back:?}");
        }
        let north = Geodetic::new(-42.39, 173.69, 0.0).position();
        let east = Geodetic::new(-42.40, 173.70, 0.0).position();
        assert!(north.z < -1000.0 && east.x > 800.0);
    }
}
