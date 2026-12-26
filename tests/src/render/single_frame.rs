//! Real time's single-frame error: how far one frame is from the oracle's image, which is what
//! a player sees at the frame budget, where the gates judge only what the frames converge to.
//!
//! Each real-time run reads back [`FRAMES`] single frames after its mean, [`GAP`] frames apart, so
//! the mean's timed frames carry none of the cost. Per tile of the gates' grid, the figure is the
//! mean square over those frames, the tile's pixels and the channels of the frame less the
//! reference mean `R`, over the gates' denominator squared. It holds the real-time mean's bias
//! along with the frames' noise. `R` is the mean of the oracle's halves `a` and `b`, so its own
//! variance, which `((a - b) / 2)²` estimates per pixel, comes off; noise can then leave the
//! figure under zero. A closed form has none.
//!
//! The figure's standard error has two parts. The frames' part is the larger of two estimates.
//! The runs' half difference counts what the frames of a run share, such as jitter and caches,
//! which costs precision but doesn't bias the figure; it is one draw per tile, so its share of
//! the runs' mean square is pooled over the tiles. The scatter of the tile's single frames
//! catches a tile whose frames are rarer and larger than the pool's, as a firefly makes them.
//! The reference's part is what the reference mean's own square error, which both runs share,
//! and the estimate of it taken off differ by. The figures aren't gated: a change is judged by
//! comparing them before and after it, with the frame time, as `efficiency`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::gates::{Region, sum_over, truths};
use super::image::Image;
use super::report::sha256_hex;

/// The most mean square, as a share of a value squared, that rounding it to a half float adds:
/// an error uniform over one unit in the last of its 11 significant bits, a unit being up to
/// 2⁻¹⁰ of the value, so `unit² / 12`. Subnormal halves round coarser, but their error is far
/// under any tile's denominator.
const HALF_ROUNDING: f64 = 1.0 / (1024.0 * 1024.0 * 12.0);

/// Single frames each real-time run reads back.
pub const FRAMES: u32 = 8;

/// Frames from one single frame read back to the next, after the run's mean, so that they share
/// less of the temporal history: [`FRAMES`] × `GAP` frames follow each real-time run's mean.
pub const GAP: u32 = 8;

/// One area's figures, as shares of its denominator or its square.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Figure {
    /// The single frames' mean square error against the reference mean, less the reference
    /// mean's own variance.
    pub mean_square: f64,
    /// The standard error of `mean_square`.
    pub noise: f64,
    /// The root of `mean_square`, or 0 where noise left it under zero.
    pub rms: f64,
    /// The reference mean's own noise, as RMS.
    pub reference_rms: f64,
    /// The most mean square real time's rounding to half floats adds, which a frame holds
    /// even where it is exact and a small change of exposure moves.
    pub rounding: f64,
    /// `rms²` times the milliseconds per frame: lower renders a better frame for its time.
    pub efficiency: f64,
}

/// One tile's figures.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tile {
    pub name: String,
    #[serde(flatten)]
    pub figure: Figure,
}

/// A scene's single-frame figures in real time.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SingleFrame {
    /// Frames read back from each run.
    pub frames: u32,
    /// Frames from one read back to the next, after the run's mean; 0 in records from before
    /// they followed it.
    #[serde(default)]
    pub gap: u32,
    /// The reference mean's sha256; empty in records from when it was reference mode's.
    #[serde(default)]
    pub reference: String,
    pub ms_per_frame: f64,
    /// The whole image: the mean of the tiles' mean squares, so each tile weighs by its own
    /// denominator, as in the gates. Its runs' half difference is the tiles' together, as if it
    /// correlated fully across them, as a frame's cache state can make it.
    pub whole: Figure,
    /// The grid's tiles, rows top first.
    pub tiles: Vec<Tile>,
}

/// The figures of each run's `singles`, read back `gap` frames apart, against the mean of the
/// `reference`'s halves, at `ms_per_frame`. Every image shares a size and each run has as many
/// singles.
pub fn measure(
    singles: [&[Image]; 2],
    gap: u32,
    reference: [&Image; 2],
    ms_per_frame: f64,
) -> SingleFrame {
    let [ra, rb] = reference;
    let r = Image::mean(&[ra, rb]);
    let tiles = Region::all(&BTreeMap::new(), r.size);
    let squares: Vec<Squares> = tiles
        .iter()
        .zip(truths(&r, &tiles))
        .map(|(t, (_, d))| {
            let d2 = d * d;
            let [x0, y0, x1, y1] = t.rect;
            let n = 3.0 * f64::from((x1 - x0) * (y1 - y0));
            // The reference variance's estimates, one a pixel: its channels' errors come from
            // the same paths, so they aren't independent samples.
            let (mut v, mut v2) = (0.0, 0.0);
            for y in y0..y1 {
                for x in x0..x1 {
                    let (a, b) = (ra.at(x, y), rb.at(x, y));
                    let e = (0..3)
                        .map(|c| ((f64::from(a[c]) - f64::from(b[c])) / 2.0).powi(2))
                        .sum::<f64>()
                        / 3.0;
                    v += e;
                    v2 += e * e;
                }
            }
            let pixels = n / 3.0;
            let reference = v / pixels;
            // Real time rounds each frame's values, noise and all.
            let all = singles.iter().flat_map(|run| run.iter());
            let values: f64 = all
                .clone()
                .map(|f| {
                    let (s, _) = sum_over(t.rect, |x, y| f.at(x, y).map(|v| f64::from(v).powi(2)));
                    s.iter().sum::<f64>()
                })
                .sum();
            let rounding = values / (n * all.count() as f64) * HALF_ROUNDING / d2;
            // Each frame's mean square, run by run.
            let frames = singles.map(|run| {
                run.iter()
                    .map(|f| {
                        let (s, _) = sum_over(t.rect, |x, y| {
                            let (f, m) = (f.at(x, y), r.at(x, y));
                            std::array::from_fn(|c| (f64::from(f[c]) - f64::from(m[c])).powi(2))
                        });
                        s.iter().sum::<f64>() / n / d2
                    })
                    .collect::<Vec<f64>>()
            });
            Squares {
                frames,
                rounding,
                reference: reference / d2,
                reference_se: ((v2 / pixels - reference * reference) / pixels)
                    .max(0.0)
                    .sqrt()
                    / d2,
            }
        })
        .collect();
    // The runs' half difference as a share of their mean square, pooled over the tiles that
    // have one; a tile black in both modes has none.
    let shares: Vec<f64> = squares
        .iter()
        .filter_map(|s| {
            let (m, [a, b]) = (s.raw(), s.runs());
            (m > 0.0).then(|| ((a - b) / 2.0 / m).powi(2))
        })
        .collect();
    let share = if shares.is_empty() {
        0.0
    } else {
        (shares.iter().sum::<f64>() / shares.len() as f64).sqrt()
    };
    let n = squares.len() as f64;
    // A frame's whole-image mean square is the mean of its tiles'.
    let whole = Squares {
        frames: [0, 1].map(|i| {
            (0..singles[i].len())
                .map(|k| squares.iter().map(|s| s.frames[i][k]).sum::<f64>() / n)
                .collect()
        }),
        rounding: squares.iter().map(|s| s.rounding).sum::<f64>() / n,
        reference: squares.iter().map(|s| s.reference).sum::<f64>() / n,
        reference_se: squares
            .iter()
            .map(|s| s.reference_se.powi(2))
            .sum::<f64>()
            .sqrt()
            / n,
    };
    let bytes: Vec<u8> = (r.rgb.iter().flatten())
        .flat_map(|v| v.to_le_bytes())
        .collect();
    SingleFrame {
        frames: singles[0].len() as u32,
        gap,
        reference: sha256_hex(&bytes),
        ms_per_frame,
        whole: whole.figure(share, ms_per_frame),
        tiles: tiles
            .into_iter()
            .zip(&squares)
            .map(|(t, s)| Tile {
                name: t.name,
                figure: s.figure(share, ms_per_frame),
            })
            .collect(),
    }
}

/// An area's mean squares over its denominator squared: each run's single frames' error against
/// the reference mean, and the reference mean's variance with its standard error.
struct Squares {
    frames: [Vec<f64>; 2],
    rounding: f64,
    reference: f64,
    reference_se: f64,
}

impl Squares {
    /// Each run's mean square.
    fn runs(&self) -> [f64; 2] {
        self.frames
            .each_ref()
            .map(|f| f.iter().sum::<f64>() / f.len() as f64)
    }

    /// The runs' mean square, the reference's variance in it.
    fn raw(&self) -> f64 {
        let [a, b] = self.runs();
        (a + b) / 2.0
    }

    /// The standard error of the mean of the single frames' mean squares, from their scatter as
    /// if they were independent. Frames of a run share their history, so this alone can
    /// understate the noise; the runs' half difference covers what they share.
    fn scatter(&self) -> f64 {
        let all: Vec<f64> = self.frames.iter().flatten().copied().collect();
        let k = all.len() as f64;
        if k < 2.0 {
            return 0.0;
        }
        let mean = all.iter().sum::<f64>() / k;
        let variance = all.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (k - 1.0);
        (variance / k).sqrt()
    }

    /// Its figures, with the frames' noise as `share` of the runs' mean square or the frames'
    /// scatter, whichever is larger. Where the two estimate the same noise, the larger states
    /// it a few percent high.
    fn figure(&self, share: f64, ms_per_frame: f64) -> Figure {
        let raw = self.raw();
        let mean_square = raw - self.reference;
        let rms = mean_square.max(0.0).sqrt();
        Figure {
            mean_square,
            // The reference mean's own square error, common to both runs, against the
            // estimate taken off: two draws alike, uncorrelated for symmetric noise.
            noise: (share * raw)
                .max(self.scatter())
                .hypot(std::f64::consts::SQRT_2 * self.reference_se),
            rms,
            reference_rms: self.reference.sqrt(),
            rounding: self.rounding,
            efficiency: rms * rms * ms_per_frame,
        }
    }
}
