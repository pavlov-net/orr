//! The gates: how far an image may stray from its reference, measured against the noise of the
//! two independent runs whose mean it is.
//!
//! A region's error is per channel, `|T - R| / d`, with `d = max(Y(R), 0.05 Ȳ)`: `Y` the
//! Rec.2020 luminance of the reference's region mean `R` (or its closed form), and `Ȳ` the
//! reference's whole-image mean luminance, so dark regions and near-zero channels don't blow
//! the error up while hue shifts still count. Its noise is the standard error of `T`, the mean
//! of the two runs, from the spread of their pixels, `sqrt(Σ (a - b)²) / 2N / d`, or the spread
//! of their region means, `|A - B| / 2 / d`, where that is larger, as where pixels correlate.
//! HDR-FLIP's error is the p99 of the mean against the reference, and its noise half the p99 of
//! one run against the other, as the mean sits halfway between them, both over the reference's
//! exposure range. Where the reference is itself a measured mean, its noise adds in quadrature,
//! channel by channel.
//!
//! A gate with error `e`, noise `n` and threshold `t` passes when `e <= t` and `n <= t / 2`,
//! fails when `e > t + 2n`, and is underpowered otherwise: too noisy to tell.

use std::collections::BTreeMap;

use orr_color::{RgbPrimaries, rec709_to_rec2020};
use serde::Serialize;

use super::flip::{Exposures, flip_hdr};
use super::image::Image;
use super::scene::{Region as AuthoredRegion, Scene};

/// Tiles of the grid every image is gated on, along each axis, besides its authored regions.
const GRID: u32 = 8;

/// A region's floor on its denominator, as a share of the reference's mean luminance.
const DARK_FLOOR: f64 = 0.05;

/// How far a mode may stray, unless a scene's header overrides it.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Thresholds {
    /// The HDR-FLIP error's 99th percentile may reach this.
    pub flip_p99: f64,
    /// A region's error may reach this share of its luminance.
    pub region_tolerance: f64,
}

/// orr's reference mode against the oracle: about three times the largest error of the scenes
/// that render correctly, which keeps a quick run's noise under half of each.
pub const REFERENCE: Thresholds = Thresholds {
    flip_p99: 0.05,
    region_tolerance: 0.01,
};

/// orr in real time against the same run's reference mode: about five times the largest error
/// of the scenes that render correctly, since real time approximates in ways those scenes
/// don't reach, such as its shorter paths ending in the world cache.
pub const REAL_TIME: Thresholds = Thresholds {
    flip_p99: 0.15,
    region_tolerance: 0.05,
};

/// A region the gates compare.
#[derive(Clone, Debug)]
pub struct Region {
    pub name: String,
    /// `[x0, y0, x1, y1]`, half-open.
    pub rect: [u32; 4],
    /// Its closed-form mean in Rec.2020, which takes the reference's place.
    pub expect: Option<[f64; 3]>,
}

impl Region {
    /// The header's regions, then the grid's tiles over `extent`.
    pub fn all(authored: &BTreeMap<String, AuthoredRegion>, extent: [u32; 2]) -> Vec<Region> {
        let [w, h] = extent;
        let tiles = (0..GRID).flat_map(|ty| {
            (0..GRID).map(move |tx| Region {
                name: format!("tile {tx},{ty}"),
                rect: [
                    tx * w / GRID,
                    ty * h / GRID,
                    (tx + 1) * w / GRID,
                    (ty + 1) * h / GRID,
                ],
                expect: None,
            })
        });
        authored
            .iter()
            .map(|(name, r)| Region {
                name: name.clone(),
                rect: r.rect,
                expect: Some(rec709_to_rec2020(Scene::expect(r)).to_array()),
            })
            .chain(tiles.filter(|t| t.rect[0] < t.rect[2] && t.rect[1] < t.rect[3]))
            .collect()
    }
}

/// Why `image` can't be measured: a pixel that isn't finite, or nothing HDR-FLIP can expose.
pub fn unusable(image: &Image) -> Option<&'static str> {
    if !image.finite() {
        return Some("has a pixel that isn't finite");
    }
    let brightest = image
        .rgb
        .iter()
        .map(|p| luminance(p.map(f64::from)))
        .fold(0.0, f64::max);
    (brightest <= f64::from(f32::EPSILON)).then_some("is black")
}

/// The mean of `image` over `rect`.
pub fn mean_over(image: &Image, rect: [u32; 4]) -> [f64; 3] {
    let [x0, y0, x1, y1] = rect;
    let mut s = [0.0f64; 3];
    for y in y0..y1 {
        for x in x0..x1 {
            let p = image.at(x, y);
            for c in 0..3 {
                s[c] += f64::from(p[c]);
            }
        }
    }
    let n = f64::from((x1 - x0) * (y1 - y0));
    s.map(|v| v / n)
}

pub fn luminance(rgb: [f64; 3]) -> f64 {
    RgbPrimaries::REC2020.luminance_weights().dot(rgb.into())
}

/// The standard error of the mean of `a` and `b` over `rect`, per channel, from their pixels'
/// differences.
fn standard_error(a: &Image, b: &Image, rect: [u32; 4]) -> [f64; 3] {
    let [x0, y0, x1, y1] = rect;
    let mut s = [0.0f64; 3];
    for y in y0..y1 {
        for x in x0..x1 {
            let (pa, pb) = (a.at(x, y), b.at(x, y));
            for c in 0..3 {
                s[c] += (f64::from(pa[c]) - f64::from(pb[c])).powi(2);
            }
        }
    }
    let n = f64::from((x1 - x0) * (y1 - y0));
    s.map(|v| v.sqrt() / (2.0 * n))
}

/// One gate's figures, both as shares: of the region's luminance, or HDR-FLIP's.
#[derive(Clone, Debug, Serialize)]
pub struct Gate {
    pub name: String,
    pub error: f64,
    /// A region's error with its sign: positive where the image is brighter than its
    /// reference. HDR-FLIP has no sign.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias: Option<f64>,
    pub noise: f64,
    /// Each channel's noise, which a measure against this one's reference adds to its own.
    #[serde(skip)]
    pub channels: [f64; 3],
}

/// What a comparison measured: HDR-FLIP first, then every region's worst channel.
#[derive(Clone, Debug, Serialize)]
pub struct Measured {
    pub flip_mean: f64,
    pub flip: Gate,
    pub regions: Vec<Gate>,
}

/// Runs `a` and `b` of a mode against `reference`, none [`unusable`]. `reference_noise` is the
/// reference's own where it is itself a measured mean: [`measure`] of its two halves against
/// it, over the same regions. It adds nowhere a closed form stands in.
pub fn measure(
    a: &Image,
    b: &Image,
    reference: &Image,
    regions: &[Region],
    reference_noise: Option<&Measured>,
) -> Measured {
    let size = reference.size;
    let mean = Image::mean(&[a, b]);
    let exposures = Exposures::of(size, &reference.rgb);
    let flip = flip_hdr(size, &reference.rgb, &mean.rgb, exposures);
    // The mean sits halfway between the runs.
    let flip_noise = f64::from(flip_hdr(size, &a.rgb, &b.rgb, exposures).p99) / 2.0;
    let flip_noise = flip_noise.hypot(reference_noise.map_or(0.0, |m| m.flip.noise));
    let whole = luminance(mean_over(reference, [0, 0, size[0], size[1]]));
    let regions = regions
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let truth = r.expect.unwrap_or_else(|| mean_over(reference, r.rect));
            let d = luminance(truth).max(DARK_FLOOR * whole);
            let (t, ma, mb) = (
                mean_over(&mean, r.rect),
                mean_over(a, r.rect),
                mean_over(b, r.rect),
            );
            let se = standard_error(a, b, r.rect);
            let extra = reference_noise
                .filter(|_| r.expect.is_none())
                .map_or([0.0; 3], |m| m.regions[i].channels);
            let channels = std::array::from_fn(|c| {
                let own = ((ma[c] - mb[c]).abs() / 2.0).max(se[c]) / d;
                own.hypot(extra[c])
            });
            let mut worst = Gate {
                name: r.name.clone(),
                error: 0.0,
                bias: None,
                noise: 0.0,
                channels,
            };
            for c in 0..3 {
                let bias = (t[c] - truth[c]) / d;
                let error = bias.abs();
                if c == 0 || error > worst.error {
                    worst.error = error;
                    worst.bias = Some(bias);
                    worst.noise = channels[c];
                }
            }
            worst
        })
        .collect();
    Measured {
        flip_mean: f64::from(flip.mean),
        flip: Gate {
            name: "HDR-FLIP p99".into(),
            error: f64::from(flip.p99),
            bias: None,
            noise: flip_noise,
            channels: [flip_noise; 3],
        },
        regions,
    }
}

/// The outcome of a scene's gates in one mode.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "verdict", content = "reason", rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    Fail(String),
    /// Not assessed, and why.
    NotAssessed(String),
}

/// `measured` against `thresholds`.
pub fn judge(measured: &Measured, thresholds: &Thresholds) -> Verdict {
    let flip = thresholds.flip_p99;
    let region = thresholds.region_tolerance;
    let gates =
        std::iter::once((&measured.flip, flip)).chain(measured.regions.iter().map(|g| (g, region)));
    let (mut fails, mut noisy) = (Vec::new(), Vec::new());
    for (g, t) in gates {
        if g.error > t + 2.0 * g.noise {
            fails.push(format!("{}: {:.4} over {t}", g.name, g.error));
        } else if g.error > t || g.noise > t / 2.0 {
            noisy.push(format!(
                "{}: {:.4} with noise {:.4} against {t}",
                g.name, g.error, g.noise
            ));
        }
    }
    if !fails.is_empty() {
        if !noisy.is_empty() {
            fails.push(format!("underpowered: {}", noisy.join("; ")));
        }
        Verdict::Fail(fails.join("; "))
    } else if !noisy.is_empty() {
        Verdict::NotAssessed(format!("underpowered: {}", noisy.join("; ")))
    } else {
        Verdict::Pass
    }
}
