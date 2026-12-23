//! A flight from orbit over the ranges and their clouds and out to sea, as the sun sinks.

use orr::output::{Grade, GradeCurve};

use crate::planet::{Geodetic, PlanetCamera};

/// The flight's length, s.
pub const SECONDS: f64 = 50.0;
/// The film's frames per second.
pub const RATE: f64 = 30.0;
/// Seconds the clouds live through in each of the flight's, which take the sun about as far down as
/// it goes. The sea keeps its own pace.
pub const CLOUD_RATE: f64 = 140.0;
/// Most steps of a view ray through the clouds, which it comes close to.
pub const CLOUD_STEPS: u32 = 512;

/// Values at times, s, in order.
type Keys<const N: usize> = [(f64, [f64; N])];

/// The camera's latitude, longitude and height, km, then its target's.
const PATH: &Keys<6> = &[
    (0.0, [-46.20, 176.60, 400.0, -41.60, 173.20, 0.0]),
    (6.0, [-44.90, 175.10, 180.0, -42.00, 173.20, 0.0]),
    (12.0, [-43.55, 173.65, 52.0, -42.20, 173.30, 0.5]),
    (18.0, [-42.85, 173.00, 15.0, -42.35, 173.30, 0.8]),
    (25.0, [-42.42, 173.30, 7.0, -42.20, 173.54, 0.8]),
    (32.0, [-42.24, 173.60, 4.6, -42.15, 173.83, 0.3]),
    (39.0, [-42.17, 173.86, 2.0, -42.07, 174.12, 0.0]),
    (45.5, [-42.13, 173.975, 0.35, -41.96, 174.45, 0.05]),
    (50.0, [-42.12, 173.995, 0.33, -41.95, 174.47, 0.0]),
];

/// The sun's elevation and azimuth, degrees, and the exposure, EV100. The sun starts high at the
/// camera's back, crosses the ranges from its right and ends low ahead, over the sea.
const SUN: &Keys<3> = &[
    (0.0, [34.0, 112.0, 14.7]),
    (12.0, [26.0, 112.0, 14.6]),
    (20.0, [18.0, 111.0, 14.4]),
    (29.0, [12.0, 106.0, 14.4]),
    (36.0, [8.5, 92.0, 14.6]),
    (43.0, [6.0, 79.0, 14.7]),
    (50.0, [4.5, 72.0, 14.7]),
];

/// The grade: output stops for each stop about mid-gray, saturation, and the stops by which
/// highlights warm and shadows cool.
const GRADE: &Keys<4> = &[
    (0.0, [1.04, 1.05, 0.0, 0.05]),
    (18.0, [1.08, 1.05, 0.03, 0.06]),
    (29.0, [1.10, 1.06, 0.06, 0.08]),
    (43.0, [1.06, 1.0, 0.08, 0.12]),
    (50.0, [1.06, 1.0, 0.08, 0.12]),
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
        value(k) * (2.0 * u3 - 3.0 * u2 + 1.0)
            + slope(k) * h * (u3 - 2.0 * u2 + u)
            + value(k + 1) * (3.0 * u2 - 2.0 * u3)
            + slope(k + 1) * h * (u3 - u2)
    })
}

/// The camera at `seconds`, whose height follows its curve in the logarithm.
pub fn at(seconds: f64) -> PlanetCamera {
    let mut path = [(0.0, [0.0; 6]); PATH.len()];
    for (to, (time, key)) in path.iter_mut().zip(PATH) {
        *to = (*time, *key);
        to.1[2] = key[2].ln();
    }
    let [
        latitude,
        longitude,
        height,
        to_latitude,
        to_longitude,
        to_height,
    ] = curve(&path, seconds);
    PlanetCamera {
        eye: Geodetic::new(latitude, longitude, height.exp() * 1000.0),
        target: Geodetic::new(to_latitude, to_longitude, to_height * 1000.0),
        fov_y: 0.7,
    }
}

/// The sun's elevation and azimuth at `seconds`, degrees, as
/// [`direction`](crate::scene::direction) takes them.
pub fn sun(seconds: f64) -> [f32; 2] {
    let [elevation, azimuth, _] = curve(SUN, seconds);
    [elevation as f32, azimuth as f32]
}

/// The exposure at `seconds`, which keeps the clouds and the sky about the sun from clipping.
pub fn ev100(seconds: f64) -> f32 {
    curve(SUN, seconds)[2] as f32
}

/// The grade at `seconds`.
pub fn grade(seconds: f64) -> Grade {
    /// Linear Rec.2020's luminance.
    const LUMINANCE: [f32; 3] = [0.2627, 0.6780, 0.0593];
    let [contrast, saturation, warm, cool] = curve(GRADE, seconds).map(|v| v as f32);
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
