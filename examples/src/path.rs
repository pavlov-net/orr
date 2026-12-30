//! The way a film's camera takes: `--path FILE` ([`CameraPath::from_options`]) or one of the
//! examples' own.

use std::path::Path;

use orr::math::{DQuat, DVec3, Vec3};

use crate::Options;
use crate::fly::Camera;

/// Degrees per second a camera on [`CameraPath::orbit`] turns at.
const ORBIT_RATE: f64 = 20.0;

/// How long [`CameraPath::orbit`] takes, in s.
const ORBIT_SECONDS: f64 = 360.0 / ORBIT_RATE;
/// How long [`CameraPath::ahead`] takes, in s.
const AHEAD_SECONDS: f64 = 10.0;
/// m/s [`CameraPath::ahead`] walks at.
const AHEAD_SPEED: f64 = 1.2;
/// Seconds between the keys of [`CameraPath::over`].
const OVER_STEP: f64 = 1.0 / 60.0;

/// Where a film's camera is at each time.
pub struct CameraPath(Way);

enum Way {
    Keys(Vec<Key>),
    /// Around the vertical through `center`, from `eye`.
    Orbit {
        center: DVec3,
        eye: DVec3,
        fov_y: f32,
    },
}

/// A time in s, and the camera then as the numbers of a `--view` value.
type Key = (f64, [f64; 6]);

impl CameraPath {
    /// The path in `--path`'s file ([`CameraPath::read`]), if there is one.
    pub fn from_options(options: &Options) -> Option<Self> {
        let path = Path::new(options.value("--path")?);
        Some(Self::read(path).unwrap_or_else(|e| panic!("{e}")))
    }

    /// The path in `file`. A line of it is `SECONDS X,Y,Z,YAW,PITCH,FOV`, a time and the camera then
    /// as a `--view` value. Lines are in the order of their times, the first at 0. `#` starts a
    /// comment.
    pub fn read(file: &Path) -> Result<Self, String> {
        let failed = |e: &dyn std::fmt::Display| format!("{}: {e}", file.display());
        let text = std::fs::read_to_string(file).map_err(|e| failed(&e))?;
        Self::parse(&text).map_err(|e| failed(&e))
    }

    /// The path of a film that starts from `camera`: `--path`'s, or [`CameraPath::ahead`]. `None`
    /// without `--record`.
    pub fn for_film(options: &Options, camera: &Camera) -> Option<Self> {
        options.record.as_ref()?;
        Some(Self::from_options(options).unwrap_or_else(|| Self::ahead(camera)))
    }

    fn parse(text: &str) -> Result<Self, String> {
        let mut keys: Vec<Key> = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or_default().trim();
            if line.is_empty() {
                continue;
            }
            let failed = |problem: &str| format!("line {}: {problem}", n + 1);
            let numbers: Result<Vec<f64>, _> = (line.split_whitespace())
                .flat_map(|w| w.split(','))
                .map(str::parse)
                .collect();
            let numbers = numbers.map_err(|e| failed(&e.to_string()))?;
            let [t, mut view @ ..] = <[f64; 7]>::try_from(numbers)
                .map_err(|_| failed("expected SECONDS X,Y,Z,YAW,PITCH,FOV"))?;
            let in_order = match keys.last() {
                Some(&(before, last)) => {
                    // The short way from each heading to the next.
                    let turn = (view[3] - last[3] + 180.0).rem_euclid(360.0) - 180.0;
                    view[3] = last[3] + turn;
                    t > before
                }
                None => t == 0.0,
            };
            if !in_order {
                return Err(failed("times start at 0 and rise"));
            }
            keys.push((t, view));
        }
        if keys.len() < 2 {
            return Err("a path has two lines or more".into());
        }
        Ok(Self(Way::Keys(keys)))
    }

    /// Once around the vertical through `center`, from `eye` and facing `center`.
    pub fn orbit(center: Vec3, eye: DVec3, fov_y: f32) -> Self {
        Self(Way::Orbit {
            center: center.as_dvec3(),
            eye,
            fov_y,
        })
    }

    /// A walk ahead from `camera`, level and looking as it does.
    pub fn ahead(camera: &Camera) -> Self {
        let yaw = f64::from(camera.yaw);
        let ahead = AHEAD_SPEED * AHEAD_SECONDS * DVec3::new(-yaw.sin(), 0.0, -yaw.cos());
        let angles = [camera.yaw, camera.pitch, camera.fov_y].map(|a| f64::from(a).to_degrees());
        let [yaw, pitch, fov] = angles;
        let keys = [(0.0, DVec3::ZERO), (AHEAD_SECONDS, ahead)].map(|(t, step)| {
            let at = camera.position + step;
            (t, [at.x, at.y, at.z, yaw, pitch, fov])
        });
        Self(Way::Keys(keys.into()))
    }

    /// This path with its cameras raised by `heights`, in m, one for each camera it is given.
    #[must_use]
    pub fn over(self, heights: impl FnOnce(&[Camera]) -> Vec<f64>) -> Self {
        let steps = (self.seconds() / OVER_STEP).ceil();
        let times = (0..=steps as u32).map(|i| self.seconds() * f64::from(i) / steps);
        let cameras: Vec<Camera> = times.clone().map(|t| self.at(t)).collect();
        let keys = times.zip(&cameras).zip(heights(&cameras));
        let keys = keys.map(|((t, camera), height)| {
            let at = camera.position + DVec3::Y * height;
            let [yaw, pitch, fov] =
                [camera.yaw, camera.pitch, camera.fov_y].map(|a| f64::from(a).to_degrees());
            (t, [at.x, at.y, at.z, yaw, pitch, fov])
        });
        Self(Way::Keys(keys.collect()))
    }

    /// How long it takes, in s.
    pub fn seconds(&self) -> f64 {
        match &self.0 {
            Way::Keys(keys) => keys[keys.len() - 1].0,
            Way::Orbit { .. } => ORBIT_SECONDS,
        }
    }

    /// The camera at `seconds`. Past its end a path of keys holds the last, and an orbit goes on.
    pub fn at(&self, seconds: f64) -> Camera {
        match &self.0 {
            Way::Orbit { center, eye, fov_y } => {
                let d =
                    DQuat::from_rotation_y((ORBIT_RATE * seconds).to_radians()) * (eye - center);
                let facing = -d.as_vec3();
                let mut camera = Camera::looking("path", Vec3::ZERO, facing, fov_y.to_degrees());
                camera.position = center + d;
                camera
            }
            Way::Keys(keys) => {
                let [x, y, z, angles @ ..] = between(keys, seconds);
                let [yaw, pitch, fov_y] = angles.map(|a| a.to_radians() as f32);
                Camera {
                    name: "path",
                    position: DVec3::new(x, y, z),
                    yaw,
                    pitch,
                    roll: 0.0,
                    fov_y,
                }
            }
        }
    }
}

/// `keys` at `seconds`: cubics through them, whose slope at a key is the parabola's through it and
/// its neighbors. A value that two keys in a row share holds from one to the other.
fn between(keys: &[Key], seconds: f64) -> [f64; 6] {
    let last = keys.len() - 1;
    let time = |i: usize| keys[i].0;
    let k = (1..last).find(|&i| seconds < time(i)).unwrap_or(last) - 1;
    let h = time(k + 1) - time(k);
    let u = ((seconds - time(k)) / h).clamp(0.0, 1.0);
    let (u2, u3) = (u * u, u * u * u);
    std::array::from_fn(|n| {
        let value = |i: usize| keys[i].1[n];
        let chord = |i: usize| (value(i + 1) - value(i)) / (time(i + 1) - time(i));
        let slope = |i: usize| {
            if i == 0 || i == last {
                return chord(k);
            }
            let (before, after) = (chord(i - 1), chord(i));
            if before == 0.0 || after == 0.0 {
                return 0.0;
            }
            let (a, b) = (time(i) - time(i - 1), time(i + 1) - time(i));
            (before * b + after * a) / (a + b)
        };
        value(k) * (2.0 * u3 - 3.0 * u2 + 1.0)
            + slope(k) * h * (u3 - 2.0 * u2 + u)
            + value(k + 1) * (3.0 * u2 - 2.0 * u3)
            + slope(k + 1) * h * (u3 - u2)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_passes_its_keys_and_turns_the_short_way() {
        let path = CameraPath::parse(
            "# x,y,z,yaw,pitch,fov\n0 0,1,0,170,0,60\n2 4,1,0,-170,-10,50\n\n3 4,2,1,-160,0,50\n",
        )
        .unwrap();
        assert_eq!(path.seconds(), 3.0);
        for (t, x, y, yaw) in [
            (0.0, 0.0, 1.0, 170.0),
            (2.0, 4.0, 1.0, 190.0),
            (9.0, 4.0, 2.0, 200.0),
        ] {
            let c = path.at(t);
            assert!(
                (c.position - DVec3::new(x, y, c.position.z)).length() < 1e-9,
                "{t}"
            );
            assert!((c.yaw.to_degrees() - yaw).abs() < 1e-3, "{t}");
        }
        // x holds between the last two keys, and y between the first two.
        assert!((path.at(2.5).position.x - 4.0).abs() < 1e-9);
        assert!((path.at(1.0).position.y - 1.0).abs() < 1e-9);
        // Its speed doesn't jump at a key.
        let z = |t: f64| f64::from(path.at(t).pitch);
        let (before, after) = (z(2.0) - z(1.999), z(2.001) - z(2.0));
        assert!((before - after).abs() < 1e-5, "{before} {after}");
    }

    #[test]
    fn a_path_over_the_ground_keeps_its_height_from_it() {
        let hill = |x: f64| 3.0 * (0.4 * x).sin();
        let heights = |cameras: &[Camera]| cameras.iter().map(|c| hill(c.position.x)).collect();
        let text = "0 0,1.7,0,-90,0,60\n4 8,1.7,2,-90,0,60\n";
        let [level, over] = [(); 2].map(|()| CameraPath::parse(text).unwrap());
        let over = over.over(heights);
        assert_eq!(over.seconds(), 4.0);
        for t in [0.0, 1.003, 2.5, 4.0] {
            let (a, b) = (level.at(t), over.at(t));
            assert!((a.position.x - b.position.x).abs() < 1e-3, "{t}");
            assert!(
                (b.position.y - hill(b.position.x) - 1.7).abs() < 1e-3,
                "{t}"
            );
            assert!((a.yaw - b.yaw).abs() < 1e-5, "{t}");
        }
    }

    #[test]
    fn an_orbit_comes_back_and_faces_its_center() {
        let (center, eye) = (Vec3::new(1.0, 2.0, 3.0), DVec3::new(4.0, 5.0, 7.0));
        let path = CameraPath::orbit(center, eye, 0.8);
        assert!((path.at(path.seconds()).position - eye).length() < 1e-9);
        let c = path.at(5.0);
        let to = (center.as_dvec3() - c.position).as_vec3();
        assert!((c.rotation() * Vec3::NEG_Z - to.normalize()).length() < 1e-5);
        assert!((to.length() - (center.as_dvec3() - eye).as_vec3().length()).abs() < 1e-5);
    }

    #[test]
    fn a_broken_path_says_where() {
        let error = |text| CameraPath::parse(text).err().unwrap();
        assert!(error("0 0,0,0,0,0,60\n0 1,0,0,0,0,60").starts_with("line 2: times"));
        assert!(error("0 0,0,0,0,0").starts_with("line 1: expected"));
    }
}
