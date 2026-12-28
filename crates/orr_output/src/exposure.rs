//! Exposure units and the exposure settings of a view. Scene luminance is in $\mathrm{cd/m^2}$;
//! EV100 is the reflected-light meter value at ISO 100 with $K = 12.5$. An exposure `s` scales
//! luminance to exposed values, where 1.0 is paper white.

use std::range::RangeInclusive;

use orr_gpu::TextureIndex;
use orr_scene::ExposureState;

/// The exposed value auto exposure aims the metered average at, before compensation.
pub const MID_GRAY: f32 = 0.18;

/// Bins of the meter's histogram over [`AutoExposure::range_ev100`].
pub(crate) const HISTOGRAM_BINS: u32 = 128;

/// Words per histogram bin (`exposure.slang`).
pub(crate) const HISTOGRAM_WORDS_PER_BIN: u64 = 7;

/// The EV100 that luminance in $\mathrm{cd/m^2}$ meters at: `log2(luminance) + 3`.
pub fn ev100_from_luminance(luminance: f32) -> f32 {
    luminance.log2() + 3.0
}

/// The luminance in $\mathrm{cd/m^2}$ that meters at `ev100`: $2^{\mathit{ev100} - 3}$, the inverse
/// of [`ev100_from_luminance`].
pub fn luminance_from_ev100(ev100: f32) -> f32 {
    (ev100 - 3.0).exp2()
}

/// Manual exposure at `ev100`: $1 / (1.2 \cdot 2^{\mathit{ev100}})$.
pub fn exposure_from_ev100(ev100: f32) -> f32 {
    1.0 / (1.2 * ev100.exp2())
}

/// The EV100 of exposure `s`, as telemetry reports it: `-log2(1.2 * s)`.
pub fn ev100_from_exposure(exposure: f32) -> f32 {
    -(1.2 * exposure).log2()
}

/// The exposure, as EV100, that shows a scene metered at `metered_ev100` at
/// [`MID_GRAY`] times $2^{\mathit{stops}}$.
pub fn keyed_ev100(metered_ev100: f32, stops: f32) -> f32 {
    ev100_from_exposure(MID_GRAY * stops.exp2() / luminance_from_ev100(metered_ev100))
}

/// How a view is exposed.
#[derive(Clone, Debug, PartialEq)]
pub enum Exposure {
    /// A fixed exposure, [`exposure_from_ev100`] of `ev100`, shown from the frame it is set.
    Manual {
        /// The exposure.
        ev100: f32,
    },
    /// Metered and adapted every frame.
    Auto(AutoExposure),
}

impl Default for Exposure {
    fn default() -> Self {
        Self::Auto(AutoExposure::default())
    }
}

/// 1 as a half float, for [`ExposureState::level`].
const LEVEL_ONE: u32 = 0x3C00;

impl Exposure {
    /// The exposure state a view starts with, on its first render and on a camera cut's
    /// frame: no exposure set, and the view lit and shown at the manual exposure or at
    /// [`AutoExposure::reference_ev100`], which is also its target and long-term exposure
    /// until a frame sets them. Its [`prev_pre_exposure`](ExposureState::prev_pre_exposure) is
    /// its [`pre_exposure`](ExposureState::pre_exposure): a history in pre-exposed units starts
    /// over on the frame the state does.
    pub fn start(&self) -> ExposureState {
        let ev100 = match self {
            Self::Manual { ev100 } => *ev100,
            Self::Auto(auto) => auto.reference_ev100,
        };
        let pre_exposure = exposure_from_ev100(ev100);
        ExposureState {
            pre_exposure,
            prev_pre_exposure: pre_exposure,
            adapted_ev100: ev100,
            target_ev100: ev100,
            long_term_ev100: ev100,
            level: LEVEL_ONE,
            ..ExposureState::default()
        }
    }
}

/// Auto exposure: a histogram of the view's luminance in EV100, optionally mixed with the
/// scene's sky statistics, keyed to [`MID_GRAY`] through the compensation curve and adapted
/// over real time.
///
/// Exposures are EV100 as [`ev100_from_exposure`] gives them. A scene metered at EV100 `m`
/// with no compensation is exposed at `keyed_ev100(m, 0.0)`, about `m - 0.79`.
///
/// A view's first render, and a camera cut's frame, are lit and shown at
/// [`reference_ev100`](Self::reference_ev100).
/// The first frame from there with light to meter takes the target as its exposure and is
/// shown at it, and every later frame adapts. A frame with nothing to meter (all black, or
/// masked out) holds the exposure, so a view waiting for its first frame with light stays lit
/// and shown at the reference. In a denoised view, light in a sky that lighting left black
/// counts only down to ten stops below the mean of the rest, so the faint light a denoiser leaves
/// there doesn't, unless the view holds nothing else.
///
/// What the view is lit with, its pre-exposure, keeps still while the exposure adapts, so that a
/// denoiser's history keeps its unit. It steps to the exposure the start frame sets, when that has
/// light to meter. Later it steps toward the target when both the exposure and its target have
/// moved more than four stops away from it, and stays within four stops of the exposure, or more
/// where metering a much darker scene takes it. On frames with nothing to meter it rises by eight
/// stops at a time to look for light. [`OutputView::pre_exposure_steps`] tells of every step.
///
/// [`OutputView::pre_exposure_steps`]: crate::OutputView::pre_exposure_steps
#[derive(Clone, Debug, PartialEq)]
pub struct AutoExposure {
    /// The exposure a view is lit with from its start until its pre-exposure steps. Lit at exposure
    /// `s`, RGBA16F holds luminance from $2^{-24} / s$ to the HDR ceiling's `16384 / s`: at the
    /// default, scene EV100 from about -18 to 20. Light above that meters as the top, and light
    /// below it is black.
    pub reference_ev100: f32,
    /// The histogram's range of scene EV100; luminance outside it counts in the end bins.
    pub range_ev100: RangeInclusive<f32>,
    /// The exposure window: the target and the adapted exposure stay inside it every frame.
    pub clamp_ev100: RangeInclusive<f32>,
    /// The histogram percentiles the mean is taken between.
    pub filter: RangeInclusive<f32>,
    /// Stops per second while the scene gets brighter.
    pub speed_brighten: f32,
    /// Stops per second while the scene gets darker.
    pub speed_darken: f32,
    /// Distance in stops from the target inside which adaptation slows exponentially.
    pub exponential_ev: f32,
    /// Stops above [`MID_GRAY`] the metered average is shown at, by metered EV100.
    pub compensation: CompensationCurve,
    /// Mixes the histogram with the scene's sky statistics.
    pub references: Option<MeterWeights>,
    /// A slow long-term stage that bounds the fast one.
    pub physiological: Option<Physiological>,
    /// Per-pixel metering weights in R, quantized to 16 levels; 0 leaves a pixel out. Any
    /// size; it is stretched over the view.
    pub metering_mask: Option<TextureIndex>,
}

impl Default for AutoExposure {
    fn default() -> Self {
        Self {
            reference_ev100: 3.0,
            range_ev100: (-12.0..=20.0).into(),
            clamp_ev100: (-12.0..=20.0).into(),
            filter: (0.10..=0.90).into(),
            speed_brighten: 3.0,
            speed_darken: 1.0,
            exponential_ev: 1.5,
            compensation: CompensationCurve::default(),
            references: None,
            physiological: None,
            metering_mask: None,
        }
    }
}

/// Fixed weights mixing EV100 references. Dome: the scene's dome luminance. Directional:
/// the illuminance of every directional light summed after the medium, as a mid-gray card,
/// $L = 0.18 \cdot E / \pi$. A reference that is black that frame drops out of the mix.
///
/// Without [`Physiological`] the mix is the target. With it, the mix is the long-term
/// stage's target and the fast stage meters the histogram alone within its bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeterWeights {
    /// The weight of the view's histogram mean.
    pub histogram: f32,
    /// The weight of the dome's luminance.
    pub dome: f32,
    /// The weight of the directional lights' card luminance.
    pub directional: f32,
}

/// The slow stage of two-stage adaptation. It follows the metered target (or the reference
/// mix) at its own speeds, and the fast stage's target stays within
/// [`bound_darken`](Self::bound_darken) stops below and
/// [`bound_brighten`](Self::bound_brighten) stops above it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Physiological {
    /// Stops per second while the scene gets brighter.
    pub speed_brighten: f32,
    /// Stops per second while the scene gets darker.
    pub speed_darken: f32,
    /// How many stops above the slow stage the fast stage's target may go.
    pub bound_brighten: f32,
    /// How many stops below the slow stage the fast stage's target may go.
    pub bound_darken: f32,
}

impl Default for Physiological {
    fn default() -> Self {
        Self {
            speed_brighten: 0.5,
            speed_darken: 0.25,
            bound_brighten: 2.0,
            bound_darken: 2.0,
        }
    }
}

/// Exposure compensation in stops by metered EV100: piecewise linear through its knots,
/// constant past the first and last. No knots is 0 everywhere.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationCurve {
    knots: Vec<[f32; 2]>,
}

/// Entries of the table the curve is baked into, spread over the histogram range.
pub(crate) const COMPENSATION_ENTRIES: usize = 256;

impl CompensationCurve {
    /// A curve through `(ev100, stops)` knots, in any order.
    pub fn new(knots: impl IntoIterator<Item = (f32, f32)>) -> Self {
        let mut knots: Vec<[f32; 2]> = knots.into_iter().map(|(e, s)| [e, s]).collect();
        knots.sort_by(|a, b| a[0].total_cmp(&b[0]));
        Self { knots }
    }

    /// The compensation at `ev100`.
    pub fn stops(&self, ev100: f32) -> f32 {
        let (Some(first), Some(last)) = (self.knots.first(), self.knots.last()) else {
            return 0.0;
        };
        if ev100 <= first[0] {
            return first[1];
        }
        if ev100 >= last[0] {
            return last[1];
        }
        let i = self.knots.partition_point(|k| k[0] <= ev100);
        let [a, b] = [self.knots[i - 1], self.knots[i]];
        a[1] + (b[1] - a[1]) * (ev100 - a[0]) / (b[0] - a[0])
    }

    /// The table the GPU interpolates: [`COMPENSATION_ENTRIES`] evenly spaced over `range`.
    pub(crate) fn bake(&self, range: RangeInclusive<f32>) -> [f32; COMPENSATION_ENTRIES] {
        let step = (range.last - range.start) / (COMPENSATION_ENTRIES - 1) as f32;
        std::array::from_fn(|i| self.stops(range.start + i as f32 * step))
    }
}

/// Local exposure: each pixel's exposure moves with its base, the view's luminance blurred over
/// about 64 pixels without crossing edges of more than a few stops (a bilateral grid of log
/// luminance). Bases away from the histogram's mean are pulled toward it by
/// [`strength`](Self::strength) stops per stop; detail around the base is kept. An image whose base
/// is uniform is unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalExposure {
    /// 0 is global exposure alone, 1 flattens the base.
    pub strength: f32,
}

/// A per-view grade of the exposed scene light, applied after metering and before GT7, so the
/// meter never cancels it and it looks the same on SDR and HDR displays: an exposure bias, a
/// color matrix on linear Rec.2020, then a tone curve on each channel.
#[derive(Clone, Debug, PartialEq)]
pub struct Grade {
    /// Stops added to the exposure; positive brightens.
    pub exposure_ev: f32,
    /// Rows; `out = matrix * rgb`.
    pub matrix: [[f32; 3]; 3],
    /// Red, green and blue of linear Rec.2020.
    pub curves: [GradeCurve; 3],
}

impl Default for Grade {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            curves: Default::default(),
        }
    }
}

/// A tone curve on one channel of graded light, from input stops to output stops, both counted
/// from [`MID_GRAY`]: a value `v` becomes `MID_GRAY * 2^curve(log2(|v| / MID_GRAY))` with the
/// sign of `v`. Between its knots it is a monotone cubic (Fritsch–Carlson): it passes through
/// every knot and stays between each pair's outputs, so rising knots give a rising curve. Past the
/// first and last knot it continues straight at its slope there, a power law in linear light; an
/// end whose segment falls holds flat instead, so zero light and the brightest light keep the end
/// knot's output rather than running off to infinity. One knot shifts every value by its offset,
/// and no knots leave the channel unchanged. NaN stays NaN.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GradeCurve {
    /// Sorted by input, at least two when there are any.
    knots: Vec<[f32; 2]>,
    /// The slope at each knot.
    slopes: Vec<f32>,
}

/// Entries of the table a grade curve is baked into, spread evenly between its end knots.
pub(crate) const GRADE_CURVE_ENTRIES: usize = 128;
/// Floats of one baked curve: first input, entries per stop, end slopes, then the table.
pub(crate) const GRADE_CURVE_FLOATS: usize = 4 + GRADE_CURVE_ENTRIES;

impl GradeCurve {
    /// A curve through `(input, output)` knots in stops, in any order. Panics on two knots at
    /// the same input or on a value that isn't finite.
    pub fn new(knots: impl IntoIterator<Item = (f32, f32)>) -> Self {
        let mut knots: Vec<[f32; 2]> = knots.into_iter().map(|(x, y)| [x, y]).collect();
        assert!(
            knots.iter().flatten().all(|v| v.is_finite()),
            "grade curve knots must be finite: {knots:?}"
        );
        knots.sort_by(|a, b| a[0].total_cmp(&b[0]));
        assert!(
            knots.windows(2).all(|w| w[0][0] < w[1][0]),
            "grade curve knots share an input: {knots:?}"
        );
        if let [[x, y]] = knots[..] {
            knots.push([x + 1.0, y + 1.0]);
        }
        let slopes = fritsch_carlson(&knots);
        Self { knots, slopes }
    }

    /// Whether it leaves its channel unchanged.
    pub fn is_identity(&self) -> bool {
        self.knots.is_empty()
    }

    /// The output stops at `x` input stops.
    pub fn stops(&self, x: f32) -> f32 {
        let (Some(first), Some(last)) = (self.knots.first(), self.knots.last()) else {
            return x;
        };
        if x.is_nan() {
            return x;
        }
        let n = self.knots.len();
        if x <= first[0] {
            return extend(first[1], self.slopes[0], x - first[0]);
        }
        if x >= last[0] {
            return extend(last[1], self.slopes[n - 1], x - last[0]);
        }
        let i = self.knots.partition_point(|k| k[0] <= x) - 1;
        let ([x0, y0], [x1, y1]) = (self.knots[i], self.knots[i + 1]);
        let h = x1 - x0;
        let t = (x - x0) / h;
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * y0
            + (t3 - 2.0 * t2 + t) * h * self.slopes[i]
            + (3.0 * t2 - 2.0 * t3) * y1
            + (t3 - t2) * h * self.slopes[i + 1]
    }

    /// `v` through the curve, in linear light.
    pub fn apply(&self, v: f32) -> f32 {
        if self.is_identity() {
            return v;
        }
        let out = MID_GRAY * self.stops((v.abs() / MID_GRAY).log2()).exp2();
        if v < 0.0 { -out } else { out }
    }

    /// What `tonemap.slang` reads: the first knot's input, entries per stop, the end slopes,
    /// then [`GRADE_CURVE_ENTRIES`] outputs evenly spaced from the first knot to the last. No
    /// knots bake the identity.
    pub(crate) fn bake(&self) -> [f32; GRADE_CURVE_FLOATS] {
        let identity;
        let c = if self.is_identity() {
            identity = Self::new([(0.0, 0.0)]);
            &identity
        } else {
            self
        };
        let (x0, x1) = (c.knots[0][0], c.knots[c.knots.len() - 1][0]);
        let step = (x1 - x0) / (GRADE_CURVE_ENTRIES - 1) as f32;
        let mut out = [0.0; GRADE_CURVE_FLOATS];
        out[..4].copy_from_slice(&[x0, 1.0 / step, c.slopes[0], c.slopes[c.slopes.len() - 1]]);
        for (i, e) in out[4..].iter_mut().enumerate() {
            *e = c.stops(x0 + i as f32 * step);
        }
        out
    }
}

/// The curve past an end knot at output `y` and slope `slope`, `dx` stops beyond it. A flat end
/// holds `y` even at an infinite `dx`, such as zero light's input.
fn extend(y: f32, slope: f32, dx: f32) -> f32 {
    if slope == 0.0 { y } else { y + slope * dx }
}

/// Fritsch–Carlson slopes at sorted `knots`, at least two: one-sided at the ends, or zero where
/// the end segment falls so the straight continuation past it holds flat, the mean of the
/// neighboring secants inside, zero where the secants change sign, then scaled down where a
/// segment would overshoot.
fn fritsch_carlson(knots: &[[f32; 2]]) -> Vec<f32> {
    let n = knots.len();
    let secant: Vec<f32> = knots
        .windows(2)
        .map(|w| (w[1][1] - w[0][1]) / (w[1][0] - w[0][0]))
        .collect();
    let mut m: Vec<f32> = (0..n)
        .map(|i| match i {
            0 => secant[0].max(0.0),
            _ if i == n - 1 => secant[n - 2].max(0.0),
            _ if secant[i - 1] * secant[i] <= 0.0 => 0.0,
            _ => 0.5 * (secant[i - 1] + secant[i]),
        })
        .collect();
    for (i, &d) in secant.iter().enumerate() {
        if d == 0.0 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
            continue;
        }
        let (a, b) = (m[i] / d, m[i + 1] / d);
        let h = a * a + b * b;
        if h > 9.0 {
            let t = 3.0 / h.sqrt();
            m[i] = t * a * d;
            m[i + 1] = t * b * d;
        }
    }
    m
}

/// A view's exposure as adapt left it, read back 1-3 frames late. A view that has set no
/// exposure reports the one it started with ([`Exposure::start`]) as its adapted, target and
/// long-term exposure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureTelemetry {
    /// The frame it belongs to.
    pub frame: u64,
    /// The exposure the frame was shown at.
    pub adapted_ev100: f32,
    /// The exposure the fast stage adapts toward.
    pub target_ev100: f32,
    /// Under [`Physiological`], the slow stage's exposure, which bounds [`Self::target_ev100`];
    /// without it, the target before the clamp to [`AutoExposure::clamp_ev100`].
    pub long_term_ev100: f32,
    /// The histogram's mean scene EV100; `None` when nothing was metered (manual exposure,
    /// or a black frame, which holds the exposure).
    pub metered_ev100: Option<f32>,
    /// The pre-exposure the view's next render is lit with, or the one after it where exposure is
    /// [delayed](crate::ExposurePass::delayed).
    pub pre_exposure: f32,
    /// The white point the view is balanced from, CIE 1931 xy; D65 without auto white
    /// balance.
    pub white_point_xy: [f32; 2],
    /// The white point auto white balance moves toward, held in range.
    pub white_target_xy: [f32; 2],
    /// The sky statistics the meter read.
    pub sky: SkyTelemetry,
}

/// The scene's sky statistics as the meter read them that frame; zero without a scene.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkyTelemetry {
    /// The domes' mean luminance over the sphere, $\mathrm{cd/m^2}$.
    pub dome_luminance: f32,
    /// The domes' mean chromaticity, CIE 1931 xy.
    pub dome_xy: [f32; 2],
    /// Linear Rec.2020, every directional light summed.
    pub directional_lux: [f32; 3],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compensation_curve_interpolates_and_holds_its_ends() {
        let c = CompensationCurve::new([(10.0, -1.0), (0.0, 1.0), (4.0, 0.0)]);
        assert_eq!(c.stops(-5.0), 1.0);
        assert_eq!(c.stops(2.0), 0.5);
        assert_eq!(c.stops(7.0), -0.5);
        assert_eq!(c.stops(30.0), -1.0);
        let lut = c.bake((-12.0..=20.0).into());
        assert_eq!((lut[0], lut[COMPENSATION_ENTRIES - 1]), (1.0, -1.0));
    }

    #[test]
    fn grade_curve_passes_its_knots_without_overshoot() {
        let knots = [
            (-6.0, -7.0),
            (-2.0, -2.5),
            (0.0, 0.0),
            (1.0, 0.2),
            (5.0, 2.0),
        ];
        let c = GradeCurve::new(knots);
        for (x, y) in knots {
            assert!(
                (c.stops(x) - y).abs() < 1e-5,
                "{x}: {} against {y}",
                c.stops(x)
            );
        }
        // Rising knots, so a rising curve, even across the sharp bend at 0.
        let mut last = f32::NEG_INFINITY;
        for i in 0..=2200 {
            let y = c.stops(-11.0 + i as f32 / 100.0);
            assert!(y >= last, "falls at {}", -11.0 + i as f32 / 100.0);
            last = y;
        }
        // Straight past the ends, at their slopes: zero light stays zero.
        let below = c.stops(-8.0) - c.stops(-7.0);
        assert!((below - (c.stops(-7.0) - c.stops(-6.0))).abs() < 1e-5);
        assert_eq!(c.apply(0.0), 0.0);
        assert_eq!(c.apply(-MID_GRAY), -c.apply(MID_GRAY));
        // The baked table agrees with the curve between its entries.
        let t = c.bake();
        let [x0, per_stop] = [t[0], t[1]];
        for i in 0..GRADE_CURVE_ENTRIES - 1 {
            let x = x0 + (i as f32 + 0.5) / per_stop;
            let lerp = 0.5 * (t[4 + i] + t[5 + i]);
            assert!(
                (lerp - c.stops(x)).abs() < 2e-3,
                "{x}: {lerp} against {}",
                c.stops(x)
            );
        }
    }

    #[test]
    fn grade_curve_with_one_knot_shifts_and_none_is_identity() {
        let c = GradeCurve::new([(0.0, 1.0)]);
        assert!((c.apply(0.36) - 0.72).abs() < 1e-6);
        let none = GradeCurve::default();
        assert_eq!(none.apply(0.7), 0.7);
        let t = none.bake();
        assert_eq!((t[4], t[3 + GRADE_CURVE_ENTRIES]), (t[0], t[0] + 1.0));
    }

    #[test]
    fn grade_curve_holds_past_falling_ends_and_keeps_nan() {
        let c = GradeCurve::new([
            (-8.0, -7.8),
            (-6.0, -8.0),
            (0.0, 0.0),
            (6.0, 2.0),
            (8.0, 1.5),
        ]);
        assert_eq!(c.stops(f32::NEG_INFINITY), -7.8);
        assert_eq!(c.stops(f32::INFINITY), 1.5);
        assert!((c.apply(0.0) - MID_GRAY * (-7.8f32).exp2()).abs() < 1e-9);
        assert!(c.apply(f32::NAN).is_nan());
        let t = c.bake();
        assert_eq!((t[2], t[3]), (0.0, 0.0));
    }
}
