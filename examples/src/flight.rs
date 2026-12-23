//! A flight from orbit over the ranges and their clouds and out to sea.

use orr::math::DVec3;

use crate::planet::{Geodetic, PlanetCamera};

/// The flight's length, s.
pub const SECONDS: f64 = 50.0;
/// The film's frames per second.
pub const RATE: f64 = 30.0;
/// The exposure that keeps the sunlit clouds it passes from clipping.
pub const EV100: f32 = 14.7;
/// Most steps of a view ray through the clouds, which it comes close to.
pub const CLOUD_STEPS: u32 = 512;

/// A time, s, and the camera then: its latitude, longitude and height, km, and its target's.
type Key = (f64, [f64; 3], [f64; 3]);

const KEYS: [Key; 9] = [
    (0.0, [-46.20, 176.60, 400.0], [-41.60, 173.20, 0.0]),
    (6.0, [-44.90, 175.10, 180.0], [-42.00, 173.20, 0.0]),
    (12.0, [-43.55, 173.65, 52.0], [-42.20, 173.30, 0.5]),
    (18.0, [-42.85, 173.00, 15.0], [-42.35, 173.30, 0.8]),
    (25.0, [-42.42, 173.30, 7.0], [-42.20, 173.54, 0.8]),
    (32.0, [-42.24, 173.60, 4.6], [-42.15, 173.83, 0.3]),
    (39.0, [-42.17, 173.86, 2.0], [-42.07, 174.12, 0.0]),
    (45.5, [-42.13, 173.975, 0.35], [-41.96, 174.45, 0.05]),
    (50.0, [-42.12, 173.995, 0.33], [-41.95, 174.47, 0.0]),
];

/// The camera at `seconds`: cubics through the keys, whose slopes there are the parabola's
/// through each key and its neighbors, over the logarithm of the height.
pub fn at(seconds: f64) -> PlanetCamera {
    let point = |i: usize, target: bool| {
        let (_, eye, to) = KEYS[i];
        if target {
            DVec3::from(to)
        } else {
            DVec3::new(eye[0], eye[1], eye[2].ln())
        }
    };
    let time = |i: usize| KEYS[i].0;
    let last = KEYS.len() - 1;
    let k = (1..last).find(|&i| seconds < time(i)).unwrap_or(last) - 1;
    let h = time(k + 1) - time(k);
    let u = ((seconds - time(k)) / h).clamp(0.0, 1.0);
    let curve = |target: bool| {
        let chord = |i: usize| (point(i + 1, target) - point(i, target)) / (time(i + 1) - time(i));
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
        let (p, q) = (point(k, target), point(k + 1, target));
        let (m, n) = (slope(k) * h, slope(k + 1) * h);
        let (u2, u3) = (u * u, u * u * u);
        p * (2.0 * u3 - 3.0 * u2 + 1.0)
            + m * (u3 - 2.0 * u2 + u)
            + q * (3.0 * u2 - 2.0 * u3)
            + n * (u3 - u2)
    };
    let (eye, to) = (curve(false), curve(true));
    PlanetCamera {
        eye: Geodetic::new(eye.x, eye.y, eye.z.exp() * 1000.0),
        target: Geodetic::new(to.x, to.y, to.z * 1000.0),
        fov_y: 0.7,
    }
}

/// Which frames of the flight's film to render, and the rendered frames that make each.
#[derive(Clone, Copy, Debug)]
pub struct Film {
    /// The first frame, the frame to stop before and the step between them, at [`RATE`].
    pub range: [u64; 3],
    /// Rendered frames for each of the film's.
    pub samples: u64,
    /// Rendered frames that settle what the renderer carries between frames: before the first
    /// frame's when `moving`, else before each frame's.
    pub settle: u64,
    /// The camera moves on with every rendered frame, for ray reconstruction to follow, and the last
    /// of a frame's is the film's. Otherwise it holds still for all of them, to average.
    pub moving: bool,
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
        self.samples + if self.moving { 0 } else { self.settle }
    }

    /// Frames to render.
    pub fn rendered(&self) -> u64 {
        match self.frames() {
            0 => 0,
            n if self.moving => self.settle + (n - 1) * self.samples + 1,
            n => n * self.hold(),
        }
    }

    /// The flight's time at rendered frame `i`, s.
    pub fn seconds(&self, i: u64) -> f64 {
        let n = if self.moving {
            (i as f64 - self.settle as f64) / self.samples as f64
        } else {
            (i / self.hold()) as f64
        };
        (self.range[0] as f64 + n * self.range[2] as f64).max(0.0) / RATE
    }

    /// Whether rendered frame `i` starts a frame of the film that is averaged.
    pub fn starts(&self, i: u64) -> bool {
        !self.moving && i.is_multiple_of(self.hold())
    }

    /// Whether rendered frame `i` is one of the film's, the average up to it when averaged.
    pub fn takes(&self, i: u64) -> bool {
        if self.moving {
            i >= self.settle && (i - self.settle).is_multiple_of(self.samples)
        } else {
            (i + 1).is_multiple_of(self.hold())
        }
    }
}
