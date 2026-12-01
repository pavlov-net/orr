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
//! A color region, one with a white, is judged by CIE76 instead, from its closed form to the
//! mean, both as CIELAB of that white in D65; its noise is half the difference of the two runs'
//! means. Relative errors would hold a dark patch to a fraction of a code of its texture and a
//! bright one to several units of lightness.
//!
//! A gate with error `e`, noise `n` and threshold `t` passes when `e <= t` and `n <= t / 2`,
//! fails when `e > t + 2n`, and is underpowered otherwise: too noisy to tell.

use std::collections::BTreeMap;

use orr_color::{Chromaticity, RgbPrimaries, luminance, rec709_to_rec2020};
use orr_math::DVec3;
use serde::Serialize;

use super::flip::{Exposures, flip_hdr, flip_hdr_heatmap};
use super::image::Image;
use super::scene::Region as AuthoredRegion;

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
    /// A color region's CIE76 difference may reach this.
    pub delta_e: f64,
}

/// orr's reference mode against the oracle: headroom over the error of the scenes that render
/// correctly, with a quick run's noise under half of each.
pub const REFERENCE: Thresholds = Thresholds {
    flip_p99: 0.05,
    region_tolerance: 0.01,
    delta_e: 1.5,
};

/// orr in real time against the same run's reference mode: more headroom than reference mode's,
/// since real time approximates in ways the scenes that render correctly don't reach, such as
/// its shorter paths ending in the world cache.
pub const REAL_TIME: Thresholds = Thresholds {
    flip_p99: 0.15,
    region_tolerance: 0.05,
    delta_e: 1.5,
};

/// A region the gates compare.
#[derive(Clone, Debug)]
pub struct Region {
    pub name: String,
    /// `[x0, y0, x1, y1]`, half-open.
    pub rect: [u32; 4],
    /// Its closed-form mean in Rec.2020, which takes the reference's place.
    pub expect: Option<[f64; 3]>,
    /// A color region's white in cd/m2: the region is judged by CIE76 against its closed form.
    pub white: Option<f64>,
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
                white: None,
            })
        });
        authored
            .iter()
            .map(|(name, r)| Region {
                name: name.clone(),
                rect: r.rect,
                expect: Some(rec709_to_rec2020(r.expect).to_array()),
                white: r.white,
            })
            .chain(tiles.filter(|t| t.rect[0] < t.rect[2] && t.rect[1] < t.rect[3]))
            .collect()
    }
}

/// Why `image` can't be measured: a pixel that isn't finite, or nothing HDR-FLIP can expose.
pub fn unusable(image: &Image) -> Option<String> {
    if !image.finite() {
        return Some("has a pixel that isn't finite".into());
    }
    Exposures::of(image).err()
}

/// The sum of `f` over `rect`'s pixels, and their count.
fn sum_over(rect: [u32; 4], f: impl Fn(u32, u32) -> [f64; 3]) -> ([f64; 3], f64) {
    let [x0, y0, x1, y1] = rect;
    let mut s = [0.0f64; 3];
    for y in y0..y1 {
        for x in x0..x1 {
            let v = f(x, y);
            for c in 0..3 {
                s[c] += v[c];
            }
        }
    }
    (s, f64::from((x1 - x0) * (y1 - y0)))
}

/// The mean of `image` over `rect`.
pub fn mean_over(image: &Image, rect: [u32; 4]) -> [f64; 3] {
    let (s, n) = sum_over(rect, |x, y| image.at(x, y).map(f64::from));
    s.map(|v| v / n)
}

/// The standard error of the mean of `a` and `b` over `rect`, per channel, from their pixels'
/// differences.
fn standard_error(a: &Image, b: &Image, rect: [u32; 4]) -> [f64; 3] {
    let (s, n) = sum_over(rect, |x, y| {
        let (pa, pb) = (a.at(x, y), b.at(x, y));
        std::array::from_fn(|c| (f64::from(pa[c]) - f64::from(pb[c])).powi(2))
    });
    s.map(|v| v.sqrt() / (2.0 * n))
}

/// One gate's figures: shares of the region's luminance, or HDR-FLIP's, except a color
/// region's, which are CIE76 differences.
#[derive(Clone, Debug, Serialize)]
pub struct Gate {
    pub name: String,
    pub error: f64,
    /// A region's error with its sign: positive where the image is brighter than its
    /// reference. HDR-FLIP has no sign.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias: Option<f64>,
    pub noise: f64,
}

/// What a comparison measured: HDR-FLIP first, then every region's worst channel, then every
/// color region's CIE76 difference.
#[derive(Clone, Debug, Serialize)]
pub struct Measured {
    pub flip_mean: f64,
    pub flip: Gate,
    pub regions: Vec<Gate>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub colors: Vec<Gate>,
}

/// Linear Rec.2020 `rgb` as CIELAB, against D65 at luminance `white`.
pub fn cielab(rgb: [f64; 3], white: f64) -> [f64; 3] {
    let f = |t: f64| {
        const D: f64 = 6.0 / 29.0;
        if t > D * D * D {
            t.cbrt()
        } else {
            t / (3.0 * D * D) + 4.0 / 29.0
        }
    };
    let xyz = RgbPrimaries::REC2020.rgb_to_xyz() * DVec3::from(rgb);
    let [x, y, z] = (xyz / Chromaticity::D65.to_xyz(white)).to_array().map(f);
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

/// The CIE76 difference of linear Rec.2020 `a` and `b`, against D65 at luminance `white`.
pub fn delta_e(a: [f64; 3], b: [f64; 3], white: f64) -> f64 {
    DVec3::from(cielab(a, white)).distance(DVec3::from(cielab(b, white)))
}

/// The noise of the mean of two runs, as shares: HDR-FLIP's, and each region's per channel.
#[derive(Clone, Debug)]
pub struct Noise {
    pub flip: f64,
    pub regions: Vec<[f64; 3]>,
}

/// Each region's mean in `reference`, or its closed form, and the denominator of its error.
fn truths(reference: &Image, regions: &[Region]) -> Vec<([f64; 3], f64)> {
    let [w, h] = reference.size;
    let whole = luminance(mean_over(reference, [0, 0, w, h]));
    regions
        .iter()
        .map(|r| {
            let truth = r.expect.unwrap_or_else(|| mean_over(reference, r.rect));
            (truth, luminance(truth).max(DARK_FLOOR * whole))
        })
        .collect()
}

/// The noise of the mean of `a` and `b`, measured against `reference`, none [`unusable`].
pub fn noise(a: &Image, b: &Image, reference: &Image, regions: &[Region]) -> Noise {
    let exposures = Exposures::of(reference).expect("a usable reference");
    noise_with(a, b, regions, &truths(reference, regions), exposures)
}

fn noise_with(
    a: &Image,
    b: &Image,
    regions: &[Region],
    truths: &[([f64; 3], f64)],
    exposures: Exposures,
) -> Noise {
    // The mean sits halfway between the runs.
    let flip = f64::from(flip_hdr(a, b, exposures).p99) / 2.0;
    let regions = regions
        .iter()
        .zip(truths)
        .map(|(r, (_, d))| {
            let (ma, mb) = (mean_over(a, r.rect), mean_over(b, r.rect));
            let se = standard_error(a, b, r.rect);
            std::array::from_fn(|c| ((ma[c] - mb[c]).abs() / 2.0).max(se[c]) / d)
        })
        .collect();
    Noise { flip, regions }
}

/// Runs `a` and `b` of a mode against `reference`, none [`unusable`]. `reference_noise` is the
/// reference's own where it is itself a measured mean, over the same regions; it adds nowhere a
/// closed form stands in.
pub fn measure(
    a: &Image,
    b: &Image,
    reference: &Image,
    regions: &[Region],
    reference_noise: Option<&Noise>,
) -> Measured {
    measure_with_heatmap(a, b, reference, regions, reference_noise).0
}

/// [`measure`], together with the Magma-mapped RGB8 HDR-FLIP heatmap of the runs' mean against
/// `reference`.
pub fn measure_with_heatmap(
    a: &Image,
    b: &Image,
    reference: &Image,
    regions: &[Region],
    reference_noise: Option<&Noise>,
) -> (Measured, Vec<u8>) {
    let mean = Image::mean(&[a, b]);
    let exposures = Exposures::of(reference).expect("a usable reference");
    let truths = truths(reference, regions);
    let ((flip, heatmap), own) = std::thread::scope(|s| {
        let own = s.spawn(|| noise_with(a, b, regions, &truths, exposures));
        let flip = flip_hdr_heatmap(reference, &mean, exposures);
        let own = own
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        (flip, own)
    });
    let colors = regions
        .iter()
        .filter_map(|r| {
            let (white, truth) = (r.white?, r.expect?);
            let (ma, mb) = (mean_over(a, r.rect), mean_over(b, r.rect));
            let m = mean_over(&mean, r.rect);
            // As a plain region's, at least the pixels' standard error, here moved by it.
            let se = standard_error(a, b, r.rect);
            let floor = delta_e(m, std::array::from_fn(|c| m[c] + se[c]), white);
            Some(Gate {
                name: r.name.clone(),
                error: delta_e(m, truth, white),
                bias: None,
                noise: (delta_e(ma, mb, white) / 2.0).max(floor),
            })
        })
        .collect();
    let regions = regions
        .iter()
        .zip(&truths)
        .enumerate()
        .filter(|(_, (r, _))| r.white.is_none())
        .map(|(i, (r, (truth, d)))| {
            let t = mean_over(&mean, r.rect);
            let extra = reference_noise
                .filter(|_| r.expect.is_none())
                .map_or([0.0; 3], |n| n.regions[i]);
            let mut worst = Gate {
                name: r.name.clone(),
                error: 0.0,
                bias: None,
                noise: 0.0,
            };
            for c in 0..3 {
                let bias = (t[c] - truth[c]) / d;
                if c == 0 || bias.abs() > worst.error {
                    worst.error = bias.abs();
                    worst.bias = Some(bias);
                    worst.noise = own.regions[i][c].hypot(extra[c]);
                }
            }
            worst
        })
        .collect();
    let measured = Measured {
        flip_mean: f64::from(flip.mean),
        flip: Gate {
            name: "HDR-FLIP p99".into(),
            error: f64::from(flip.p99),
            bias: None,
            noise: own.flip.hypot(reference_noise.map_or(0.0, |n| n.flip)),
        },
        regions,
        colors,
    };
    (measured, heatmap)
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
    let gates = std::iter::once((&measured.flip, flip))
        .chain(measured.regions.iter().map(|g| (g, region)))
        .chain(measured.colors.iter().map(|g| (g, thresholds.delta_e)));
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
