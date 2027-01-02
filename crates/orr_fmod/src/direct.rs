//! The filter that walls and air put on the sound that comes straight to the listener.

use std::f32::consts::PI;

use orr::pack::sound;

use crate::echo::{BANDS, HIGHEST, LOWEST, settle};

/// Shelves, each halfway between two bands, that take sound from one band's gain to the next's.
const SHELVES: usize = BANDS - 1;
/// Nothing is quieter than this, in amplitude: 100 dB down.
const LEAST: f32 = 1e-5;
/// Samples between two steps of a filter on its way to another.
const STEP: usize = 32;

/// A filter with a gain for each band, made of shelves of second order as steep as they get
/// without ringing. It adds no delay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Filter {
    gain: f32,
    /// Each shelf's `b0`, `b1`, `b2`, `a1` and `a2`.
    shelves: [[f32; 5]; SHELVES],
}

impl Default for Filter {
    fn default() -> Self {
        Self {
            gain: 1.0,
            shelves: [[1.0, 0.0, 0.0, 0.0, 0.0]; SHELVES],
        }
    }
}

impl Filter {
    /// The filter that lets through the amplitude `gains` by band.
    pub(crate) fn new(gains: [f32; BANDS], design: &Design) -> Self {
        let wanted = gains.map(|g| g.max(LEAST).log2());
        // A shelf reaches into the bands beside its own, so aim off by what the last one missed.
        let mut aim = wanted;
        for _ in 0..8 {
            let got = design.response(&aim);
            for ((a, w), g) in aim.iter_mut().zip(wanted).zip(got).take(design.count + 1) {
                *a += w - g;
            }
        }
        let Self { mut shelves, .. } = Self::default();
        for (i, s) in shelves.iter_mut().enumerate().take(design.count) {
            // The analog shelf `a (a s^2 + d s + 1) / (s^2 + d s + a)` through the bilinear
            // transform.
            let (k, a) = (design.middles[i], ((aim[i + 1] - aim[i]) / 2.0).exp2());
            let d = (2.0 * a).sqrt() * k;
            let k = k * k;
            let a0 = 1.0 + d + a * k;
            *s = [
                a * (a + d + k) / a0,
                2.0 * a * (k - a) / a0,
                a * (a - d + k) / a0,
                2.0 * (a * k - 1.0) / a0,
                (1.0 - d + a * k) / a0,
            ];
        }
        Self {
            gain: aim[0].exp2(),
            shelves,
        }
    }

    fn toward(&self, to: &Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let mut out = *self;
        out.gain = mix(self.gain, to.gain);
        for (o, t) in out
            .shelves
            .iter_mut()
            .flatten()
            .zip(to.shelves.iter().flatten())
        {
            *o = mix(*o, *t);
        }
        out
    }
}

/// What the filters of one rate share.
pub(crate) struct Design {
    /// How many of the shelves are between bands that a sound of this rate holds.
    count: usize,
    /// The middle of each shelf, as the bilinear transform has it.
    middles: [f32; SHELVES],
    /// How far above the middle of each shelf a band is, to the fourth power.
    above: [[f64; SHELVES]; BANDS],
}

impl Design {
    /// For `rate` samples a second.
    pub(crate) fn new(rate: f32) -> Self {
        let tan = |octaves: f32| (PI * LOWEST * octaves.exp2() / rate).tan();
        let middles = std::array::from_fn(|i| tan(i as f32 + 0.5));
        Self {
            count: (sound::BANDS[1..].iter())
                .take_while(|hz| **hz < HIGHEST * rate)
                .count(),
            middles,
            above: std::array::from_fn(|b| middles.map(|m| f64::from(tan(b as f32) / m).powi(4))),
        }
    }

    /// What shelves between the gains `aim` let through at each band, all in powers of two.
    fn response(&self, aim: &[f32; BANDS]) -> [f32; BANDS] {
        let steps: [f64; SHELVES] = std::array::from_fn(|i| f64::from(aim[i + 1] - aim[i]).exp2());
        self.above.map(|above| {
            let shelves = steps.iter().zip(above).take(self.count);
            let power: f64 = shelves.map(|(a, x)| a * (1.0 + a * x) / (a + x)).product();
            aim[0] + (power.log2() / 2.0) as f32
        })
    }
}

/// A filter at work.
#[derive(Clone, Debug, Default)]
pub(crate) struct Filtering {
    now: Option<Filter>,
    state: [[f32; 2]; SHELVES],
}

impl Filtering {
    /// Whether nothing is left of the sound that went through.
    pub(crate) fn rests(&self) -> bool {
        self.state.iter().flatten().all(|s| *s == 0.0)
    }

    /// Filters `sound` in place, turning into `to` by its end.
    pub(crate) fn run(&mut self, to: &Filter, sound: &mut [f32]) {
        let from = self.now.replace(*to).unwrap_or(*to);
        let steps = sound.len().div_ceil(STEP);
        for (i, part) in sound.chunks_mut(STEP).enumerate() {
            let f = from.toward(to, (i + 1) as f32 / steps as f32);
            for v in part {
                let mut x = *v * f.gain;
                for ([s, t], [b0, b1, b2, a1, a2]) in self.state.iter_mut().zip(&f.shelves) {
                    let y = b0 * x + *s;
                    *s = b1 * x - a1 * y + *t;
                    *t = b2 * x - a2 * y;
                    x = y;
                }
                *v = x;
            }
        }
        settle(self.state.as_flattened_mut());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `filter` does to a sine of `hz`.
    fn measured(filter: &Filter, hz: f32, rate: f32) -> f32 {
        let mut sound: Vec<f32> = (0..rate as usize)
            .map(|i| (2.0 * PI * hz * i as f32 / rate).sin())
            .collect();
        Filtering::default().run(filter, &mut sound);
        let late = &sound[sound.len() / 2..];
        (2.0 * late.iter().map(|v| v * v).sum::<f32>() / late.len() as f32).sqrt()
    }

    #[test]
    fn a_filter_lets_each_band_through_by_its_gain() {
        // A wall, which halves the amplitude with each octave.
        let wall = std::array::from_fn(|b| 0.1 * (-(b as f32)).exp2());
        for (gains, rate) in [
            ([0.5; BANDS], 48_000.0),
            (wall, 48_000.0),
            (wall, 11_025.0),
            // Two of them, and air.
            (
                [0.2, 0.06, 0.018, 5e-3, 1.5e-3, 5e-4, 1.5e-4, 5e-5],
                48_000.0,
            ),
            // A pane whose resonance lets a band through.
            ([0.3, 0.1, 0.05, 0.03, 0.03, 0.06, 0.03, 0.02], 48_000.0),
        ] {
            let design = Design::new(rate);
            let filter = Filter::new(gains, &design);
            for (b, gain) in gains.into_iter().enumerate().take(design.count + 1) {
                let off =
                    20.0 * (measured(&filter, LOWEST * (b as f32).exp2(), rate) / gain).log10();
                assert!(
                    off.abs() < 1.5,
                    "{gains:?} at {rate} Hz: band {b} is {off} dB off"
                );
            }
        }
    }
}
