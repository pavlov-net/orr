//! Camera flights, such as one from orbit over the ranges and their clouds, out to sea and under the waves,
//! as the sun sinks.

use orr::output::{Grade, GradeCurve};
use orr_atmosphere::{Aerosol, Atmosphere};

use crate::planet::{self, Geodetic, PlanetCamera, Pose};

/// The film's frames per second.
pub const RATE: f64 = 30.0;
/// Seconds the clouds live through in each of a film's of the weather.
pub const CLOUD_RATE: f64 = 140.0;
/// Most steps of a view ray through the clouds, which it comes close to.
pub const CLOUD_STEPS: u32 = 512;
/// Steps of a ray through the air, which find the shadows in it.
pub const AIR_STEPS: u32 = 64;

/// A time, s, and values then.
pub type Key<const N: usize> = (f64, [f64; N]);
/// Keys in the order of their times.
type Keys<const N: usize> = [Key<N>];

/// The camera's latitude, longitude and height, km, then its target's. It ends under the waves,
/// looking up at the sun through them.
const PATH: &Keys<6> = &[
    (0.0, [-46.20, 176.60, 400.0, -41.60, 173.20, 0.0]),
    (6.0, [-44.90, 175.10, 180.0, -42.00, 173.20, 0.0]),
    (12.0, [-43.55, 173.65, 52.0, -42.20, 173.30, 0.5]),
    (18.0, [-42.85, 173.02, 15.0, -42.30, 173.36, 0.8]),
    (25.0, [-42.38, 173.26, 6.0, -42.20, 173.62, 1.0]),
    (31.0, [-42.20, 173.50, 1.4, -42.24, 173.72, 1.9]),
    (34.0, [-42.195, 173.59, 2.9, -42.21, 173.88, 1.2]),
    (37.5, [-42.175, 173.73, 2.6, -42.16, 174.05, 0.5]),
    (43.0, [-42.14, 173.90, 0.9, -42.02, 174.35, 0.1]),
    (49.0, [-42.115, 173.985, 0.10, -41.96, 174.47, 0.0]),
    (50.0, [-42.11266, 173.99207, 0.0598, -41.958, 174.47, 0.0]),
    (51.0, [-42.11113, 173.9967, 0.036, -41.955, 174.47, 0.0]),
    (52.0, [-42.11013, 173.99974, 0.0219, -41.9525, 174.47, 0.0]),
    (53.0, [-42.10947, 174.00173, 0.0135, -41.951, 174.47, 0.0]),
    (54.0, [-42.10904, 174.00304, 0.0086, -41.95, 174.47, 0.0]),
    (55.0, [-42.10875, 174.00391, 0.0055, -41.95, 174.47, 0.1]),
    (56.0, [-42.10856, 174.00448, 0.0036, -41.95, 174.47, 0.3]),
    (57.0, [-42.10843, 174.00487, 0.0021, -41.95, 174.47, 1.0]),
    (58.0, [-42.10835, 174.00513, 0.0007, -41.95, 174.47, 2.4]),
    (59.5, [-42.10826, 174.00538, -0.0012, -41.95, 174.47, 5.4]),
    (61.0, [-42.10821, 174.00553, -0.0029, -41.95, 174.47, 9.5]),
    (63.0, [-42.10817, 174.00566, -0.0043, -41.95, 174.47, 14.8]),
    (66.0, [-42.10813, 174.00578, -0.0055, -41.95, 174.47, 22.0]),
];

/// The sun's elevation and azimuth, degrees, and the exposure, EV100. The sun starts high at the
/// camera's back, sinks behind the ranges on its right and stays low ahead, over the sea.
const SUN: &Keys<3> = &[
    (0.0, [34.0, 112.0, 14.7]),
    (12.0, [24.0, 112.0, 14.6]),
    (20.0, [14.0, 111.0, 14.4]),
    (26.0, [7.5, 108.0, 14.4]),
    (31.0, [5.2, 104.0, 14.4]),
    (36.0, [4.8, 97.0, 14.7]),
    (42.0, [4.7, 83.0, 14.7]),
    (49.0, [4.4, 73.0, 14.6]),
    (57.5, [4.2, 68.0, 14.4]),
    (60.5, [4.2, 67.0, 12.2]),
    (66.0, [4.2, 66.0, 11.7]),
];

/// The clouds' clock, s. It slows while the camera sinks through the ice clouds, which would race
/// past it in the wind aloft, and while the sun comes out behind the ridge and then behind the clouds
/// over the sea. The sea keeps its own pace.
const CLOUDS: &Keys<1> = &[
    (0.0, [2300.0]),
    (13.0, [4130.0]),
    (24.0, [4440.0]),
    (29.0, [4800.0]),
    (38.0, [5340.0]),
    (46.0, [6300.0]),
    (66.0, [9200.0]),
];

/// The grade: output stops for each stop about mid-gray, saturation, and the stops by which
/// highlights warm and shadows cool.
const GRADE: &Keys<4> = &[
    (0.0, [1.04, 1.05, 0.0, 0.05]),
    (18.0, [1.08, 1.05, 0.03, 0.06]),
    (29.0, [1.10, 1.06, 0.06, 0.08]),
    (43.0, [1.06, 1.0, 0.08, 0.12]),
    (57.0, [1.06, 1.0, 0.08, 0.12]),
    (60.5, [1.06, 1.0, 0.0, 0.0]),
    (66.0, [1.06, 1.0, 0.0, 0.0]),
];

/// `keys` at `seconds`: cubics through them, whose slopes there are the parabola's through each
/// key and its neighbors.
fn curve<const N: usize>(keys: &Keys<N>, seconds: f64) -> [f64; N] {
    let time = |i: usize| keys[i].0;
    let last = keys.len() - 1;
    let k = (1..last).find(|&i| seconds < time(i)).unwrap_or(last) - 1;
    let h = time(k + 1) - time(k);
    let u = ((seconds - time(k)) / h).clamp(0.0, 1.0);
    let (u2, u3) = (u * u, u * u * u);
    std::array::from_fn(|n| {
        let value = |i: usize| keys[i].1[n];
        let chord = |i: usize| (value(i + 1) - value(i)) / (time(i + 1) - time(i));
        let slope = |i: usize| {
            if i == 0 {
                chord(0)
            } else if i == last {
                chord(last - 1)
            } else {
                let (a, b) = (time(i) - time(i - 1), time(i + 1) - time(i));
                (chord(i - 1) * b + chord(i) * a) / (a + b)
            }
        };
        // Between equal values this is that value exactly: a clock that holds still must not step
        // back by a rounding, which would run what depends on it from its start.
        value(k)
            + (value(k + 1) - value(k)) * (3.0 * u2 - 2.0 * u3)
            + slope(k) * h * (u3 - 2.0 * u2 + u)
            + slope(k + 1) * h * (u3 - u2)
    })
}

/// The height, km, under which the camera's follows its curve as it is, and over which in the
/// logarithm.
const LOW: f64 = 0.002;

/// The planet's atmosphere with haze for the clouds and the mountains to cast shafts of light in.
pub fn atmosphere() -> Atmosphere {
    Atmosphere {
        aerosol: Aerosol::continental_average(),
        ..planet::atmosphere()
    }
}

/// A camera's flight and what changes along it.
pub struct Flight {
    path: Vec<Key<6>>,
    sun: Vec<Key<3>>,
    clouds: Vec<Key<1>>,
    grade: Vec<Key<4>>,
    camera: Box<dyn Fn([f64; 6]) -> Pose>,
}

impl Flight {
    /// `camera` turns the values of `path`, which is smooth between its keys, into cameras. `sun`
    /// holds the sun's elevation and azimuth, degrees, and the exposure, EV100; `clouds` the
    /// clouds' clock, s; and `grade` output stops for each stop about mid-gray, saturation, and
    /// the stops by which highlights warm and shadows cool.
    pub fn new(
        path: Vec<Key<6>>,
        sun: Vec<Key<3>>,
        clouds: Vec<Key<1>>,
        grade: Vec<Key<4>>,
        camera: Box<dyn Fn([f64; 6]) -> Pose>,
    ) -> Self {
        let keys = [path.len(), sun.len(), clouds.len(), grade.len()];
        assert!(keys.iter().all(|&n| n > 1), "a flight has two keys of each");
        Self {
            path,
            sun,
            clouds,
            grade,
            camera,
        }
    }

    /// The flight from orbit into the sea.
    pub fn from_orbit() -> Self {
        let path = PATH
            .iter()
            .map(|&(time, mut key)| {
                key[2] = (key[2] / LOW).asinh();
                (time, key)
            })
            .collect();
        let camera = |[
            latitude,
            longitude,
            height,
            to_latitude,
            to_longitude,
            to_height,
        ]: [f64; 6]| {
            PlanetCamera {
                eye: Geodetic::new(latitude, longitude, height.sinh() * LOW * 1000.0),
                target: Geodetic::new(to_latitude, to_longitude, to_height * 1000.0),
                fov_y: 0.7,
            }
            .pose()
        };
        Self::new(
            path,
            SUN.to_vec(),
            CLOUDS.to_vec(),
            GRADE.to_vec(),
            Box::new(camera),
        )
    }

    /// The flight's length, s.
    pub fn seconds(&self) -> f64 {
        self.path[self.path.len() - 1].0
    }

    /// The camera at `seconds`.
    pub fn at(&self, seconds: f64) -> Pose {
        (self.camera)(curve(&self.path, seconds))
    }

    /// The sun's elevation and azimuth at `seconds`, degrees, as
    /// [`direction`](crate::scene::direction) takes them.
    pub fn sun(&self, seconds: f64) -> [f32; 2] {
        let [elevation, azimuth, _] = curve(&self.sun, seconds);
        [elevation as f32, azimuth as f32]
    }

    /// The clouds' clock at `seconds`, s.
    pub fn clouds(&self, seconds: f64) -> f64 {
        curve(&self.clouds, seconds)[0]
    }

    /// The exposure at `seconds`, which keeps the clouds and the sky about the sun from clipping.
    pub fn ev100(&self, seconds: f64) -> f32 {
        curve(&self.sun, seconds)[2] as f32
    }

    /// The grade at `seconds`.
    pub fn grade(&self, seconds: f64) -> Grade {
        /// Linear Rec.2020's luminance.
        const LUMINANCE: [f32; 3] = [0.2627, 0.6780, 0.0593];
        let [contrast, saturation, warm, cool] = curve(&self.grade, seconds).map(|v| v as f32);
        let tone = |side: f32| {
            GradeCurve::new([-8.0, -4.0, 0.0, 3.0, 6.0].map(|x: f32| {
                let tint = if x > 0.0 { warm } else { -cool };
                (x, contrast * x + side * tint * (x.abs() / 3.0).min(1.0))
            }))
        };
        Grade {
            exposure_ev: 0.0,
            matrix: std::array::from_fn(|row| {
                std::array::from_fn(|column| {
                    LUMINANCE[column] * (1.0 - saturation)
                        + if row == column { saturation } else { 0.0 }
                })
            }),
            curves: [tone(1.0), tone(0.0), tone(-1.0)],
        }
    }
}

/// Which frames of the flight's film to render, and the rendered frames that make each.
#[derive(Clone, Copy, Debug)]
pub struct Film {
    /// The first frame, the frame to stop before and the step between them, at [`RATE`].
    pub range: [u64; 3],
    /// Rendered frames for each of the film's, which is their mean.
    pub samples: u64,
    /// Rendered frames that settle what the renderer carries between frames: before the first
    /// frame's with a `shutter`, else before each frame's.
    pub settle: u64,
    /// The part of the time from a frame to the next, about the frame's own, that its rendered
    /// frames are moments of, for ray reconstruction to follow what moves. Without it everything
    /// holds still for them.
    pub shutter: Option<f64>,
}

impl Film {
    /// Frames the film holds.
    pub fn frames(&self) -> u64 {
        let [from, to, step] = self.range;
        to.saturating_sub(from).div_ceil(step)
    }

    /// The number in the flight of the film's `n`th frame.
    pub fn number(&self, n: u64) -> u64 {
        self.range[0] + n * self.range[2]
    }

    fn hold(&self) -> u64 {
        let settle = if self.shutter.is_some() {
            0
        } else {
            self.settle
        };
        self.samples + settle
    }

    /// Frames to render.
    pub fn rendered(&self) -> u64 {
        match self.frames() {
            0 => 0,
            n if self.shutter.is_some() => self.settle + n * self.samples,
            n => n * self.hold(),
        }
    }

    /// The flight's time at rendered frame `i`, s.
    pub fn seconds(&self, i: u64) -> f64 {
        let [from, _, step] = self.range.map(|v| v as f64);
        let at = if let Some(shutter) = self.shutter {
            let samples = self.samples as i64;
            let i = i as i64 - self.settle as i64;
            // The middle of the moment's share of the open shutter.
            let moment = (i.rem_euclid(samples) as f64 + 0.5) / samples as f64 - 0.5;
            from + i.div_euclid(samples) as f64 * step + shutter * moment
        } else {
            from + (i / self.hold()) as f64 * step
        };
        at.max(0.0) / RATE
    }

    /// Whether rendered frame `i` starts a frame of the film: how many frames settle before those
    /// of its mean.
    pub fn starts(&self, i: u64) -> Option<u64> {
        if self.shutter.is_some() {
            (i as i64 - self.settle as i64)
                .rem_euclid(self.samples as i64)
                .eq(&0)
                .then_some(0)
        } else {
            i.is_multiple_of(self.hold()).then_some(self.settle)
        }
    }

    /// Whether the mean up to rendered frame `i` is a frame of the film.
    pub fn takes(&self, i: u64) -> bool {
        if self.shutter.is_some() {
            i >= self.settle && (i - self.settle + 1).is_multiple_of(self.samples)
        } else {
            (i + 1).is_multiple_of(self.hold())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frames_moments_fill_its_open_shutter() {
        let film = Film {
            range: [10, 13, 2],
            samples: 4,
            settle: 6,
            shutter: Some(0.5),
        };
        assert_eq!(film.rendered(), 14);
        let taken: Vec<u64> = (0..20).filter(|&i| film.takes(i)).collect();
        assert_eq!(taken[..2], [9, 13]);
        for (first, frame) in [(6, 10.0), (10, 12.0)] {
            assert_eq!(film.starts(first), Some(0));
            let moments: Vec<f64> = (0..4).map(|k| film.seconds(first + k) * RATE).collect();
            for (k, at) in (0..).map(f64::from).zip(moments) {
                assert!(
                    (at - (frame - 0.25 + 0.125 * (k + 0.5))).abs() < 1e-9,
                    "{at}"
                );
            }
        }
    }

    #[test]
    fn a_held_value_is_exact() {
        let keys = [0.0, 7.0, 10.0].map(|t| (t, [9000.0]));
        for i in 0..1000 {
            assert_eq!(curve(&keys, f64::from(i) / 97.0), [9000.0]);
        }
    }
}
