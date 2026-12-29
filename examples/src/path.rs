//! The way a film's camera takes: `--path FILE` ([`CameraPath::from_options`]) or one of the
//! examples' own.

use std::path::Path;

use orr::math::{DVec3, Vec3};

use crate::Options;
use crate::fly::Camera;

/// Degrees per second a camera on [`CameraPath::orbit`] turns at.
const ORBIT_RATE: f64 = 20.0;

/// How long [`CameraPath::orbit`] takes, in s.
pub const ORBIT_SECONDS: f64 = 360.0 / ORBIT_RATE;
/// How long [`CameraPath::ahead`] takes, in s.
pub const AHEAD_SECONDS: f64 = 10.0;
/// m/s [`CameraPath::ahead`] walks at.
const AHEAD_SPEED: f64 = 1.2;

/// Where a film's camera is at each time.
pub struct CameraPath(Way);

enum Way {
    /// Cameras at times in s, and what stands between them.
    Keys { keys: Vec<Key>, aim: Aim },
    /// Around the vertical through `center`, from `eye`.
    Orbit {
        center: DVec3,
        eye: DVec3,
        fov_y: f32,
    },
}

/// A time in s, the camera's position, how it looks in the path's [`Aim`], and its vertical field of
/// view in degrees.
type Key = (f64, [f64; 7]);

/// What the three values of a key after its position are.
#[derive(Clone, Copy, PartialEq)]
enum Aim {
    /// The point it looks at.
    Target,
    /// Its yaw and pitch, in degrees, and a 0.
    Angles,
}

impl CameraPath {
    /// The path in `--path`'s file, if there is one. A line of it is `SECONDS X,Y,Z TX,TY,TZ FOV`, the
    /// camera at a point looking at another, with its vertical field of view in degrees, or
    /// `SECONDS X,Y,Z,YAW,PITCH,FOV`, the camera as a `--view` value. All lines are of one kind, in
    /// the order of their times, the first at 0. `#` starts a comment.
    pub fn from_options(options: &Options) -> Option<Self> {
        let path = Path::new(options.value("--path")?);
        assert!(options.record.is_some(), "--path is a film's, for --record");
        let text =
            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Some(Self::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
    }

    /// The path of a film that starts from `camera`: `--path`'s, or [`CameraPath::ahead`].
    pub fn for_film(options: &Options, camera: &Camera) -> Self {
        Self::from_options(options).unwrap_or_else(|| Self::ahead(camera))
    }

    fn parse(text: &str) -> Result<Self, String> {
        let mut keys: Vec<Key> = Vec::new();
        let mut aim = None;
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or_default();
            let words: Vec<&str> = line.split_whitespace().collect();
            if words.is_empty() {
                continue;
            }
            let failed = |problem: &str| format!("line {}: {problem}", n + 1);
            let numbers: Result<Vec<f64>, _> = (words.iter())
                .flat_map(|w| w.split(','))
                .map(str::parse)
                .collect();
            let numbers = numbers.map_err(|e| failed(&e.to_string()))?;
            let counts: Vec<usize> = words.iter().map(|w| w.split(',').count()).collect();
            let (kind, key) = match (&counts[..], &numbers[..]) {
                ([1, 3, 3, 1], &[t, x, y, z, tx, ty, tz, fov]) => {
                    (Aim::Target, (t, [x, y, z, tx, ty, tz, fov]))
                }
                ([1, 6], &[t, x, y, z, yaw, pitch, fov]) => {
                    (Aim::Angles, (t, [x, y, z, yaw, pitch, 0.0, fov]))
                }
                _ => {
                    return Err(failed(
                        "expected SECONDS X,Y,Z TX,TY,TZ FOV or SECONDS X,Y,Z,YAW,PITCH,FOV",
                    ));
                }
            };
            if *aim.get_or_insert(kind) != kind {
                return Err(failed("a path has one kind of line"));
            }
            let in_order = match keys.last() {
                Some(&(before, _)) => key.0 > before,
                None => key.0 == 0.0,
            };
            if !in_order {
                return Err(failed("times start at 0 and rise"));
            }
            keys.push(key);
        }
        let aim = aim.filter(|_| keys.len() > 1).ok_or("no path in it")?;
        if aim == Aim::Angles {
            // The short way from each heading to the next.
            for i in 1..keys.len() {
                let before = keys[i - 1].1[3];
                let turn = (keys[i].1[3] - before + 180.0).rem_euclid(360.0) - 180.0;
                keys[i].1[3] = before + turn;
            }
        }
        Ok(Self(Way::Keys { keys, aim }))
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
        let (yaw, p) = (f64::from(camera.yaw), camera.position);
        let step = AHEAD_SPEED * DVec3::new(-yaw.sin(), 0.0, -yaw.cos());
        let keys = (0..=AHEAD_SECONDS as u32).map(|t| {
            let at = p + f64::from(t) * step;
            let [yaw, pitch, fov] =
                [camera.yaw, camera.pitch, camera.fov_y].map(|angle| f64::from(angle).to_degrees());
            (f64::from(t), [at.x, at.y, at.z, yaw, pitch, 0.0, fov])
        });
        Self(Way::Keys {
            keys: keys.collect(),
            aim: Aim::Angles,
        })
    }

    /// Lifts the path's cameras, and the points they look at, by `lift` of their `x` and `z`.
    pub fn lifted(mut self, lift: impl Fn(f64, f64) -> f64) -> Self {
        if let Way::Keys { keys, aim } = &mut self.0 {
            for (_, k) in keys {
                k[1] += lift(k[0], k[2]);
                if *aim == Aim::Target {
                    k[4] += lift(k[3], k[5]);
                }
            }
        }
        self
    }

    /// How long it takes, in s.
    pub fn seconds(&self) -> f64 {
        match &self.0 {
            Way::Keys { keys, .. } => keys[keys.len() - 1].0,
            Way::Orbit { .. } => ORBIT_SECONDS,
        }
    }

    /// The camera at `seconds`. Past its end a path of keys holds the last, and an orbit goes on.
    pub fn at(&self, seconds: f64) -> Camera {
        let looking = |eye: DVec3, at: DVec3, fov_y: f32| {
            let mut camera =
                Camera::looking("path", Vec3::ZERO, (at - eye).as_vec3(), fov_y.to_degrees());
            camera.position = eye;
            camera
        };
        match &self.0 {
            Way::Orbit { center, eye, fov_y } => {
                let turn = (ORBIT_RATE * seconds).to_radians();
                let (sin, cos) = turn.sin_cos();
                let d = eye - center;
                let d = DVec3::new(cos * d.x + sin * d.z, d.y, cos * d.z - sin * d.x);
                looking(center + d, *center, *fov_y)
            }
            Way::Keys { keys, aim } => {
                let [x, y, z, a, b, c, fov] = between(keys, seconds);
                let (position, fov_y) = (DVec3::new(x, y, z), fov.to_radians() as f32);
                match aim {
                    Aim::Target => looking(position, DVec3::new(a, b, c), fov_y),
                    Aim::Angles => Camera {
                        name: "path",
                        position,
                        yaw: a.to_radians() as f32,
                        pitch: b.to_radians() as f32,
                        roll: 0.0,
                        fov_y,
                    },
                }
            }
        }
    }
}

/// `keys` at `seconds`: cubics through them, whose slope at a key is the parabola's through it and
/// its neighbors. A value that two keys in a row share holds from one to the other.
fn between(keys: &[Key], seconds: f64) -> [f64; 7] {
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
        assert!(error("0 0,0,0 1,0,0 60\n1 0,0,0,0,0,60").starts_with("line 2: a path has one"));
        assert!(error("0 0,0,0 1,0,0 60\n0 1,0,0 1,0,0 60").starts_with("line 2: times"));
        assert!(error("0 0,0,0 1,0,0").starts_with("line 1: expected"));
    }
}
