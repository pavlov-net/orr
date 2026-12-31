//! The gates: how far an image may stray from its reference, measured against the noise of the
//! two independent runs whose mean it is, and the reference's own where it is a measured mean.
//!
//! A region's error is per channel, `|T - R| / d`, with `d = max(Y(R), 0.05 Ȳ)`: `Y` the
//! Rec.2020 luminance of the reference's region mean `R` (or its closed form), and `Ȳ` the
//! reference's whole-image mean luminance, so dark regions and near-zero channels don't blow
//! the error up while hue shifts still count. Its noise is the standard error of `T`, the mean
//! of the two runs, from the spread of their pixels, `sqrt(Σ (a - b)²) / 2N / d`, or the spread
//! of their region means, `|A - B| / 2 / d`, where that is larger, as where pixels correlate.
//! Only independent runs measure it: within a run, reference mode's frames follow one
//! low-discrepancy sequence, and real time's share a pixel jitter sequence and its caches, so
//! the frames' own spread over- or understates it. Where the reference is itself a measured
//! mean, the noise of its two halves, by the same spreads, adds in quadrature, channel by
//! channel.
//!
//! A color region, one with a white, is judged by CIE76 instead, from its closed form to the
//! mean, both as CIELAB of that white in D65; its noise is half the difference of the two runs'
//! means, or the pixels' standard error where that moves the mean further. Relative errors would
//! hold a dark patch to a fraction of a code of its texture and a bright one to several units of
//! lightness.
//!
//! A region gate with error `e`, noise `n` and threshold `t` passes when `e <= t` and
//! `n <= t / 2`, fails when `e > t + SIGMAS n`, and is underpowered otherwise: too noisy to tell.
//! Against a known difference ([`super::known`]) `e` is the distance from its figure, and `t` is no
//! more than half that figure in reference mode, so a difference that vanishes fails however near the
//! threshold it was.
//!
//! A tile averages an error confined to an object's edge or a small object away, so the worst
//! patch is judged too: of the squares of `PATCH` pixels every `PATCH_STEP`, the one whose error,
//! measured as a region's, is furthest past its noise. There are thousands, so a patch fails only
//! `PATCH_SIGMAS` past its threshold, and its noise is at least the root mean square of its
//! neighbors', which one difference of two runs reads too low by chance somewhere. One too noisy
//! to tell passes: the tiles hold an image to its noise. Where a tile has a known difference, no patch
//! that overlaps it is judged: the difference's figure is the whole tile's.
//!
//! HDR-FLIP's error is the p99 of the mean against the reference, over the reference's exposure
//! range. Noise raises it far from linearly, so it is judged against a floor: the same p99 for a
//! null pair of the mean's noise and no error, the reference plus `(a - b) / 2` against the
//! reference plus, where it is a measured mean, `(r0 - r1) / 2` of its halves. Those differences
//! carry the noise as it is, correlations and tails included. A per-pixel error under the floor
//! doesn't move the p99 at all, so the gate passes only when `e <= t`, whatever the floor. It
//! fails when `e > hypot(t, f_hi)`, `f_hi` the null's own percentile `SIGMAS` standard errors of
//! the difference of two percentiles above the 99th: an error within the threshold reaches at
//! most that, whether it composes with the noise as a maximum, as a local one does, or under
//! quadrature, as a uniform one does. In between, the gate is underpowered: at its noise floor.
//! On an image under about 120 by 120 pixels the percentile band runs past the null's largest
//! sample, so `f_hi` is its worst pixel and the gate rarely fails.

use std::collections::BTreeMap;

use orr_color::{Chromaticity, RgbPrimaries, luminance, rec709_to_rec2020};
use orr_math::DVec3;
use serde::Serialize;

use super::flip::{Exposures, flip_hdr_heatmap, flip_hdr_percentiles};
use super::image::Image;
use super::scene::Region as AuthoredRegion;

/// Tiles of the grid every image is gated on, along each axis, besides its authored regions.
const GRID: u32 = 8;

/// A region's floor on its denominator, as a share of the reference's mean luminance.
const DARK_FLOOR: f64 = 0.05;

/// Standard errors past its threshold at which a gate fails: one-sided, a 5% chance of any
/// false fail among the 200 comparisons a mode makes, the grid's tiles and a few authored
/// regions with three channels each, and HDR-FLIP. The seeds are fixed, so a chance fail would
/// repeat every run.
pub const SIGMAS: f64 = 3.5;

/// The side of a patch in pixels: about the band along a glass sphere's rim where paths cut short
/// lose light.
const PATCH: u32 = 16;

/// Pixels between patches, so that one lies over most of any error of its size.
const PATCH_STEP: u32 = 8;

/// Standard errors past its threshold at which a patch fails: a 5% chance of any false fail among
/// the 4000 patches of a 512 by 512 image, with three channels each.
pub const PATCH_SIGMAS: f64 = 4.5;

/// The percentile of per-pixel error the HDR-FLIP gate reads.
const FLIP_PERCENTILE: f64 = 0.99;

/// Pixels per independent sample of HDR-FLIP's error, an area: the spread of the p99 of
/// independent pixel noise over 60 seeds matches a percentile over the image's pixels in groups
/// of 4.4 to 6.4, rising with the noise. Noise that correlates across pixels, as real time's
/// caches can make it, spreads the p99 more than this allows for.
const FLIP_SAMPLE_AREA: f64 = 6.0;

/// How far a mode may stray, unless a scene's header overrides it.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Thresholds {
    /// The HDR-FLIP error's 99th percentile may reach this.
    pub flip_p99: f64,
    /// A region's error may reach this share of its luminance.
    pub region_tolerance: f64,
    /// A patch's error may reach this share of its luminance.
    pub patch_tolerance: f64,
    /// A color region's CIE76 difference may reach this.
    pub delta_e: f64,
}

/// orr's reference mode against the oracle: headroom over the error of the scenes that render
/// correctly.
pub const REFERENCE: Thresholds = Thresholds {
    flip_p99: 0.05,
    region_tolerance: 0.01,
    patch_tolerance: 0.03,
    delta_e: 1.5,
};

/// orr in real time against the oracle, and in the complete test against the same run's reference
/// mode. Lower them as real time gets closer, and don't raise them for a scene that fails.
pub const REAL_TIME: Thresholds = Thresholds {
    flip_p99: 0.12,
    region_tolerance: 0.02,
    patch_tolerance: 0.03,
    delta_e: 1.5,
};

/// Real time where orr's depth of field blurs it, which spreads each frame's light by the distance of
/// the surface it left. Through a lens a reflection in a curved surface is as sharp as what it
/// reflects, so a highlight on a ball out of focus spreads too far, some of it into the next tile.
pub const BLURRED: Thresholds = Thresholds {
    region_tolerance: 0.03,
    ..REAL_TIME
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
pub(crate) fn sum_over(rect: [u32; 4], f: impl Fn(u32, u32) -> [f64; 3]) -> ([f64; 3], f64) {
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

/// What a mode is compared with: an image and, where it is itself a measured mean, the two
/// independent halves it is the mean of.
#[derive(Clone, Copy)]
pub struct Truth<'a> {
    pub image: &'a Image,
    pub halves: Option<[&'a Image; 2]>,
}

/// The standard error of the mean of independent runs `a` and `b` over `rect`, per channel,
/// from their pixels' differences.
fn standard_error([a, b]: [&Image; 2], rect: [u32; 4]) -> [f64; 3] {
    let (s, n) = sum_over(rect, |x, y| {
        let (pa, pb) = (a.at(x, y), b.at(x, y));
        std::array::from_fn(|c| (f64::from(pa[c]) - f64::from(pb[c])).powi(2))
    });
    s.map(|v| v.sqrt() / (2.0 * n))
}

/// One region gate's figures: shares of the region's luminance, except a color region's, which
/// are CIE76 differences.
#[derive(Clone, Debug, Serialize)]
pub struct Gate {
    pub name: String,
    pub error: f64,
    /// A region's error with its sign: positive where the image is brighter than its
    /// reference. HDR-FLIP has no sign.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias: Option<f64>,
    pub noise: f64,
    /// A region's signed error and noise in each color channel. The fields above are the
    /// worst channel's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channels: Option<[Channel; 3]>,
    /// The signed error a known difference expects in each channel, which the gate is judged
    /// against ([`super::known`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<Expected<[f64; 3]>>,
}

/// A known difference's figure for a gate.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(transparent)]
pub struct Expected<T> {
    pub figure: T,
    /// The most the gate may stray from it, whatever its threshold.
    #[serde(skip)]
    pub within: f64,
}

/// One color channel of a region gate.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Channel {
    pub bias: f64,
    pub noise: f64,
}

/// Where one gate stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateState {
    Pass,
    /// Within its threshold of a known difference's figure.
    Known,
    /// Too noisy to tell.
    Underpowered,
    Fail,
}

impl Gate {
    /// A region's gate from its channels, standing on the worst one.
    pub fn of_channels(name: String, channels: [Channel; 3]) -> Self {
        Self::of_worst(name, channels, |c| c.bias.abs())
    }

    /// A gate from its channels, standing on the first with the most `badness`.
    fn of_worst(name: String, channels: [Channel; 3], badness: impl Fn(&Channel) -> f64) -> Self {
        let worst = channels
            .into_iter()
            .reduce(|a, b| if badness(&b) > badness(&a) { b } else { a })
            .expect("three channels");
        Gate {
            name,
            error: worst.bias.abs(),
            bias: Some(worst.bias),
            noise: worst.noise,
            channels: Some(channels),
            expected: None,
        }
    }

    /// The error the gate is judged on: how far it strays from a known difference's figure,
    /// where it has one.
    pub fn judged(&self) -> f64 {
        self.judged_with_noise().0
    }

    /// The error the gate is judged on, and its noise. Against a known difference, that is
    /// the channel that strays furthest from its figure, so each channel is held to its own.
    pub fn judged_with_noise(&self) -> (f64, f64) {
        match (self.expected, self.channels) {
            (Some(x), Some(channels)) => channels
                .iter()
                .zip(x.figure)
                .map(|(c, x)| ((c.bias - x).abs(), c.noise))
                .fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a }),
            _ => (self.error, self.noise),
        }
    }

    /// `judged` with its sign: the furthest channel's distance from a known difference's
    /// figure, positive where the image is brighter than the figure says.
    pub fn judged_signed(&self) -> f64 {
        match (self.expected, self.channels) {
            (Some(x), Some(channels)) => channels
                .iter()
                .zip(x.figure)
                .map(|(c, x)| c.bias - x)
                .fold(0.0, |a: f64, b| if b.abs() > a.abs() { b } else { a }),
            _ => self.bias.unwrap_or(self.error),
        }
    }

    /// The most the gate may be judged off by against threshold `t`.
    pub fn limit(&self, t: f64) -> f64 {
        self.expected.map_or(t, |x| t.min(x.within))
    }

    /// The gate against threshold `t`.
    pub fn state(&self, t: f64) -> GateState {
        let t = self.limit(t);
        let (error, noise) = self.judged_with_noise();
        if error > t + SIGMAS * noise {
            GateState::Fail
        } else if error > t || noise > t / 2.0 {
            GateState::Underpowered
        } else if self.expected.is_some() {
            GateState::Known
        } else {
            GateState::Pass
        }
    }
}

/// The patch furthest past its noise.
#[derive(Clone, Debug, Serialize)]
pub struct Patch {
    /// `[x0, y0, x1, y1]`, half-open.
    pub rect: [u32; 4],
    #[serde(flatten)]
    pub gate: Gate,
}

impl Patch {
    /// The patch against threshold `t`: it fails, or passes for being too noisy to tell.
    pub fn state(gate: &Gate, t: f64) -> GateState {
        if gate.error > t + PATCH_SIGMAS * gate.noise {
            GateState::Fail
        } else {
            GateState::Pass
        }
    }
}

/// The HDR-FLIP gate's figures: the p99 of the mean against the reference, and that of a null
/// pair of the mean's noise and no error, with the null's percentile `SIGMAS` standard errors
/// above.
#[derive(Clone, Debug, Serialize)]
pub struct FlipGate {
    pub error: f64,
    pub floor: f64,
    pub floor_high: f64,
    /// The p99 a known difference expects, which the gate is judged against
    /// ([`super::known`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<Expected<f64>>,
}

impl FlipGate {
    /// The most the gate may be judged off by against threshold `t`, as [`Gate::limit`].
    pub fn limit(&self, t: f64) -> f64 {
        self.expected.map_or(t, |x| t.min(x.within))
    }

    /// The error past which the gate fails, against threshold `t`.
    pub fn bound(&self, t: f64) -> f64 {
        self.limit(t).hypot(self.floor_high)
    }

    /// The error the gate is judged on: how far it strays from a known difference's figure,
    /// where it has one.
    pub fn judged(&self) -> f64 {
        self.expected
            .map_or(self.error, |x| (self.error - x.figure).abs())
    }

    /// The gate against threshold `t`.
    pub fn state(&self, t: f64) -> GateState {
        let error = self.judged();
        if error > self.bound(t) {
            GateState::Fail
        } else if error > self.limit(t) {
            GateState::Underpowered
        } else if self.expected.is_some() {
            GateState::Known
        } else {
            GateState::Pass
        }
    }
}

/// What a comparison measured: HDR-FLIP first, then every region's worst channel, then every
/// color region's CIE76 difference, then the worst patch.
#[derive(Clone, Debug, Serialize)]
pub struct Measured {
    pub flip_mean: f64,
    pub flip: FlipGate,
    pub regions: Vec<Gate>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub colors: Vec<Gate>,
    /// Absent where patches aren't judged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patch: Option<Patch>,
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

/// `image`'s mean luminance.
pub fn mean_luminance(image: &Image) -> f64 {
    let [w, h] = image.size;
    luminance(mean_over(image, [0, 0, w, h]))
}

/// Each region's mean in `reference`, or its closed form, and the denominator of its error.
pub(crate) fn truths(reference: &Image, regions: &[Region]) -> Vec<([f64; 3], f64)> {
    let whole = mean_luminance(reference);
    regions
        .iter()
        .map(|r| {
            let truth = r.expect.unwrap_or_else(|| mean_over(reference, r.rect));
            (truth, luminance(truth).max(DARK_FLOOR * whole))
        })
        .collect()
}

/// The noise of the mean of independent runs in each region, per channel, as shares of the
/// region's denominator against `reference`.
pub fn noise(runs: [&Image; 2], reference: &Image, regions: &[Region]) -> Vec<[f64; 3]> {
    noise_with(runs, regions, &truths(reference, regions))
}

fn noise_with(runs: [&Image; 2], regions: &[Region], truths: &[([f64; 3], f64)]) -> Vec<[f64; 3]> {
    let [a, b] = runs;
    regions
        .iter()
        .zip(truths)
        .map(|(r, (_, d))| {
            let (ma, mb) = (mean_over(a, r.rect), mean_over(b, r.rect));
            let se = standard_error(runs, r.rect);
            std::array::from_fn(|c| ((ma[c] - mb[c]).abs() / 2.0).max(se[c]) / d)
        })
        .collect()
}

/// The patch of the mean of independent `runs` against `truth` furthest past its noise, of those that
/// overlap none of `apart`; none in an image smaller than a patch.
fn worst_patch(runs: [&Image; 2], truth: &Truth<'_>, apart: &[[u32; 4]]) -> Option<Patch> {
    // Patches this many steps away, in either axis, share their noise.
    const NEAR: usize = 2;
    let [columns, rows] = truth
        .image
        .size
        .map(|s| (s.checked_sub(PATCH).map_or(0, |s| s / PATCH_STEP + 1)) as usize);
    let patches: Vec<Region> = (0..rows * columns)
        .map(|i| {
            let [x, y] = [i % columns, i / columns].map(|i| i as u32 * PATCH_STEP);
            Region {
                name: String::new(),
                rect: [x, y, x + PATCH, y + PATCH],
                expect: None,
                white: None,
            }
        })
        .collect();
    let truths = truths(truth.image, &patches);
    let pooled = |runs| {
        let noise = noise_with(runs, &patches, &truths);
        let near = |i: usize, n: usize| i.saturating_sub(NEAR)..(i + NEAR + 1).min(n);
        (0..noise.len())
            .map(|i| {
                let (xs, ys) = (near(i % columns, columns), near(i / columns, rows));
                let count = (xs.len() * ys.len()) as f64;
                let mut squares = [0.0; 3];
                for n in ys.flat_map(|y| &noise[y * columns..][xs.clone()]) {
                    for c in 0..3 {
                        squares[c] += n[c] * n[c];
                    }
                }
                std::array::from_fn(|c| noise[i][c].max((squares[c] / count).sqrt()))
            })
            .collect::<Vec<[f64; 3]>>()
    };
    let own = pooled(runs);
    let theirs = truth.halves.map(pooled);
    let [a, b] = runs;
    let past = |c: &Channel| c.bias.abs() - PATCH_SIGMAS * c.noise;
    let overlap =
        |p: [u32; 4], q: &[u32; 4]| p[0] < q[2] && q[0] < p[2] && p[1] < q[3] && q[1] < p[3];
    let mut worst = patches
        .iter()
        .zip(&truths)
        .enumerate()
        .filter(|(_, (p, _))| !apart.iter().any(|q| overlap(p.rect, q)))
        .map(|(i, (p, (truth, d)))| {
            let (ma, mb) = (mean_over(a, p.rect), mean_over(b, p.rect));
            let channels = std::array::from_fn(|c| Channel {
                bias: ((ma[c] + mb[c]) / 2.0 - truth[c]) / d,
                noise: own[i][c].hypot(theirs.as_ref().map_or(0.0, |n| n[i][c])),
            });
            Patch {
                rect: p.rect,
                gate: Gate::of_worst(String::new(), channels, past),
            }
        })
        .max_by(|a, b| {
            let past = |p: &Patch| p.gate.error - PATCH_SIGMAS * p.gate.noise;
            past(a).total_cmp(&past(b))
        })?;
    let [x, y, ..] = worst.rect;
    worst.gate.name = format!("patch {x},{y}");
    Some(worst)
}

/// A pair of images whose difference is the noise of the runs' mean against `truth`, with no
/// error: `truth`'s image plus half its halves' difference, against it plus half the runs'.
/// Split between the sides, the differences leave each image less noise beyond its
/// counterpart's than on one side, which would carry the reference's noise twice over.
fn null_pair(runs: [&Image; 2], truth: &Truth<'_>) -> [Image; 2] {
    let r = truth.image;
    let plus_half = |[i, j]: [&Image; 2]| Image {
        size: r.size,
        rgb: (r.rgb.iter().zip(&i.rgb).zip(&j.rgb))
            .map(|((r, i), j)| std::array::from_fn(|c| r[c] + (i[c] - j[c]) / 2.0))
            .collect(),
    };
    let reference = truth.halves.map_or_else(|| r.clone(), plus_half);
    [reference, plus_half(runs)]
}

/// Two independent runs of a mode against `truth`, none [`unusable`], together with the
/// Magma-mapped RGB8 HDR-FLIP heatmap of the runs' mean against it. The truth's noise adds
/// nowhere a closed form stands in. No patch is judged that overlaps one of `apart`, `[x0, y0, x1, y1]`.
pub fn measure(
    runs: [&Image; 2],
    truth: &Truth<'_>,
    regions: &[Region],
    apart: &[[u32; 4]],
) -> (Measured, Vec<u8>) {
    let [a, b] = runs;
    let mean = Image::mean(&[a, b]);
    let reference = truth.image;
    let exposures = Exposures::of(reference).expect("a usable reference");
    let truths = truths(reference, regions);
    // `SIGMAS` standard errors of the difference of two percentiles, each over the image's
    // independent samples.
    let samples = f64::from(reference.size[0] * reference.size[1]) / FLIP_SAMPLE_AREA;
    let w = SIGMAS * (2.0 * FLIP_PERCENTILE * (1.0 - FLIP_PERCENTILE) / samples).sqrt();
    let band = [FLIP_PERCENTILE, FLIP_PERCENTILE + w].map(|p| p as f32);
    let ((flip, heatmap), [floor, floor_high], (own, theirs), patch) = std::thread::scope(|s| {
        let floor = s.spawn(|| {
            let [p, q] = null_pair(runs, truth);
            flip_hdr_percentiles(&p, &q, exposures, band)
        });
        let noise = s.spawn(|| {
            let theirs = truth
                .halves
                .map(|halves| noise_with(halves, regions, &truths));
            (noise_with(runs, regions, &truths), theirs)
        });
        let patch = s.spawn(|| worst_patch(runs, truth, apart));
        let flip = flip_hdr_heatmap(reference, &mean, exposures);
        (flip, joined(floor), joined(noise), joined(patch))
    });
    let colors = regions
        .iter()
        .filter_map(|r| {
            let (white, truth) = (r.white?, r.expect?);
            let (ma, mb) = (mean_over(a, r.rect), mean_over(b, r.rect));
            let m = mean_over(&mean, r.rect);
            // As a plain region's, at least the pixels' standard error, here moved by it.
            let se = standard_error(runs, r.rect);
            let floor = delta_e(m, std::array::from_fn(|c| m[c] + se[c]), white);
            Some(Gate {
                name: r.name.clone(),
                error: delta_e(m, truth, white),
                bias: None,
                noise: (delta_e(ma, mb, white) / 2.0).max(floor),
                channels: None,
                expected: None,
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
            let extra = theirs
                .as_ref()
                .filter(|_| r.expect.is_none())
                .map_or([0.0; 3], |n| n[i]);
            let channels: [Channel; 3] = std::array::from_fn(|c| Channel {
                bias: (t[c] - truth[c]) / d,
                noise: own[i][c].hypot(extra[c]),
            });
            Gate::of_channels(r.name.clone(), channels)
        })
        .collect();
    let measured = Measured {
        flip_mean: f64::from(flip.mean),
        flip: FlipGate {
            error: f64::from(flip.p99),
            floor: f64::from(floor),
            floor_high: f64::from(floor_high),
            expected: None,
        },
        regions,
        colors,
        patch,
    };
    (measured, heatmap)
}

/// What a scoped thread returned, or its panic, resumed.
fn joined<T>(thread: std::thread::ScopedJoinHandle<'_, T>) -> T {
    thread
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// The outcome of a scene's gates in one mode.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "status", content = "reason", rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    /// Passes, with gates at a known difference's figures, which it lists.
    Known(String),
    Fail(String),
    /// Not assessed, and why.
    NotAssessed(String),
}

/// A gate's error as `judge` words it: with the figure it strays from, where it has one.
fn worded(error: f64, expected: Option<Expected<f64>>) -> String {
    match expected {
        Some(x) => format!("{error:.4} from its known {:+.4}", x.figure),
        None => format!("{error:.4}"),
    }
}

/// A region gate's error as `judge` words it.
fn worded_gate(g: &Gate) -> String {
    match g.expected {
        Some(x) => format!(
            "{:.4} from its known {}",
            g.judged(),
            signed_channels(x.figure)
        ),
        None => format!("{:.4}", g.judged()),
    }
}

/// Three channels' signed figures, as `judge` words them.
pub fn signed_channels(x: [f64; 3]) -> String {
    format!("{:+.4}/{:+.4}/{:+.4}", x[0], x[1], x[2])
}

/// `measured` against `thresholds`.
pub fn judge(measured: &Measured, thresholds: &Thresholds) -> Verdict {
    let (mut fails, mut noisy, mut known) = (Vec::new(), Vec::new(), Vec::new());
    let f = &measured.flip;
    let bound = f.bound(thresholds.flip_p99);
    let t = f.limit(thresholds.flip_p99);
    let error = worded(f.judged(), f.expected);
    match f.state(thresholds.flip_p99) {
        GateState::Fail => fails.push(format!(
            "HDR-FLIP p99: {error} over {t}, past {:.4} at noise floor {:.4}",
            bound, f.floor
        )),
        GateState::Underpowered => noisy.push(format!(
            "HDR-FLIP p99: at the noise floor, {error} over {t} but within {:.4} at floor {:.4}",
            bound, f.floor
        )),
        GateState::Known => known.push(format!("HDR-FLIP p99 {:.4}", f.error)),
        GateState::Pass => {}
    }
    let gates = measured
        .regions
        .iter()
        .map(|g| (g, thresholds.region_tolerance))
        .chain(measured.colors.iter().map(|g| (g, thresholds.delta_e)));
    for (g, t) in gates {
        let t = g.limit(t);
        let error = worded_gate(g);
        match g.state(t) {
            GateState::Fail => fails.push(format!("{}: {error} over {t}", g.name)),
            GateState::Underpowered => noisy.push(format!(
                "{}: {error} with noise {:.4} against {t}",
                g.name, g.noise
            )),
            GateState::Known => known.push(match g.channels {
                Some(c) => format!("{} {}", g.name, signed_channels(c.map(|c| c.bias))),
                None => format!("{} {:.4}", g.name, g.error),
            }),
            GateState::Pass => {}
        }
    }
    if let Some(Patch { gate, .. }) = &measured.patch {
        let t = thresholds.patch_tolerance;
        if Patch::state(gate, t) == GateState::Fail {
            fails.push(format!("{}: {:.4} over {t}", gate.name, gate.error));
        }
    }
    if !fails.is_empty() {
        if !noisy.is_empty() {
            fails.push(format!("underpowered: {}", noisy.join("; ")));
        }
        Verdict::Fail(fails.join("; "))
    } else if !noisy.is_empty() {
        Verdict::NotAssessed(format!("underpowered: {}", noisy.join("; ")))
    } else if !known.is_empty() {
        Verdict::Known(format!("known difference: {}", known.join("; ")))
    } else {
        Verdict::Pass
    }
}
