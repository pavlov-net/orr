//! What colors a region: one color, or a function of position that gradients and what is
//! composited with them make.

use std::f64::consts::TAU;
use std::sync::Arc;

use kurbo::{Affine, Point, Vec2};

use crate::blend::{BlendMode, Rgba, luma};
use crate::document::GradientKind;

/// Alpha this close to 1 rounds to it in 8 bits.
const OPAQUE: f64 = 1.0 - 0.5 / 255.0;

#[derive(Clone, Debug)]
pub(crate) enum Paint {
    Flat(Rgba),
    Band(Arc<Band>),
    Over(Arc<Over>),
    Fade(Arc<(Self, Coverage)>),
}

#[derive(Debug)]
pub(crate) struct Over {
    front: Paint,
    back: Paint,
    mode: BlendMode,
}

/// A share of a paint's opacity.
#[derive(Clone, Debug)]
pub(crate) enum Coverage {
    Flat(f64),
    Of {
        paint: Paint,
        luma: bool,
        inverted: bool,
    },
}

impl Coverage {
    fn at(&self, p: Point) -> f64 {
        match self {
            Self::Flat(c) => *c,
            Self::Of {
                paint,
                luma,
                inverted,
            } => share(paint.at(p), *luma, *inverted),
        }
    }
}

fn share([r, g, b, a]: Rgba, by_luma: bool, inverted: bool) -> f64 {
    let c = if by_luma { a * luma([r, g, b]) } else { a };
    if inverted { 1.0 - c } else { c }
}

impl Paint {
    /// The color at a point of the frame.
    pub(crate) fn at(&self, p: Point) -> Rgba {
        match self {
            Self::Flat(c) => *c,
            Self::Band(band) => band.at(p),
            Self::Over(o) => o.mode.over(o.back.at(p), o.front.at(p)),
            Self::Fade(f) => {
                let [r, g, b, a] = f.0.at(p);
                [r, g, b, a * f.1.at(p)]
            }
        }
    }

    pub(crate) fn is_flat(&self) -> bool {
        matches!(self, Self::Flat(_))
    }

    /// Whether nothing shows through it anywhere.
    pub(crate) fn is_opaque(&self) -> bool {
        match self {
            Self::Flat([.., a]) => *a > OPAQUE,
            Self::Band(b) => b.ends.iter().all(|c| c[3] > OPAQUE),
            Self::Over(o) => o.front.is_opaque() || o.back.is_opaque(),
            Self::Fade(_) => false,
        }
    }

    pub(crate) fn is_clear(&self) -> bool {
        matches!(self, Self::Flat([.., a]) if *a == 0.0)
    }

    pub(crate) fn over(&self, back: &Self, mode: BlendMode) -> Self {
        match (self, back) {
            (Self::Flat(f), Self::Flat(b)) => Self::Flat(mode.over(*b, *f)),
            _ => Self::Over(Arc::new(Over {
                front: self.clone(),
                back: back.clone(),
                mode,
            })),
        }
    }

    pub(crate) fn fade(&self, coverage: &Coverage) -> Self {
        match (self, coverage) {
            (_, Coverage::Flat(1.0)) => self.clone(),
            (Self::Flat([r, g, b, a]), Coverage::Flat(c)) => Self::Flat([*r, *g, *b, a * c]),
            (_, Coverage::Flat(0.0)) => Self::Flat([0.0; 4]),
            _ => Self::Fade(Arc::new((self.clone(), coverage.clone()))),
        }
    }

    /// What it leaves of another paint as a matte.
    pub(crate) fn coverage(&self, luma: bool, inverted: bool) -> Coverage {
        match self {
            Self::Flat(c) => Coverage::Flat(share(*c, luma, inverted)),
            _ => Coverage::Of {
                paint: self.clone(),
                luma,
                inverted,
            },
        }
    }
}

/// How far along a gradient a point is: 0 at its start, 1 at its end.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ramp {
    pub(crate) kind: GradientKind,
    pub(crate) from: Point,
    pub(crate) to: Point,
    /// Where a radial gradient starts.
    pub(crate) focus: Point,
    /// Radians a conic gradient starts at.
    pub(crate) angle: f64,
}

impl Ramp {
    fn along(&self, p: Point) -> f64 {
        let axis = self.to - self.from;
        match self.kind {
            GradientKind::Linear => (p - self.from).dot(axis) / axis.hypot2(),
            GradientKind::Radial => {
                // The circle through `p` of those from the focus to the outer one.
                let (d, c) = (p - self.focus, self.from - self.focus);
                let a = c.hypot2() - axis.hypot2();
                let b = d.dot(c);
                (b - (b * b - a * d.hypot2()).sqrt()) / a
            }
            GradientKind::Conic => {
                let d = p - self.from;
                (d.y.atan2(d.x) - self.angle).rem_euclid(TAU) / TAU
            }
        }
    }

    /// The outline of the part of the plane at or before `t`, out to `far` from its start.
    pub(crate) fn before(&self, t: f64, far: f64, tolerance: f64) -> Vec<Point> {
        let axis = self.to - self.from;
        match self.kind {
            GradientKind::Linear => {
                let along = axis * (far / axis.hypot());
                let across = Vec2::new(-along.y, along.x);
                let end = self.from + axis * t;
                vec![
                    end + across,
                    end - across,
                    end - across - along * 2.0,
                    end + across - along * 2.0,
                ]
            }
            GradientKind::Radial => {
                let center = self.focus.lerp(self.from, t);
                let radius = axis.hypot() * t;
                let step = 2.0 * (1.0 - (tolerance / radius).min(1.0)).acos();
                let n = (TAU / step).ceil().max(8.0) as usize;
                (0..n)
                    .map(|i| center + Vec2::from_angle(TAU * i as f64 / n as f64) * radius)
                    .collect()
            }
            GradientKind::Conic => {
                /// Sides of a whole turn, whose middles are nearer than their ends by less
                /// than a tenth.
                const SIDES: f64 = 8.0;
                let n = (t * SIDES).ceil() as usize;
                let rim = (0..=n).map(|i| {
                    let turn = t * i as f64 / n.max(1) as f64;
                    self.from + Vec2::from_angle(self.angle + TAU * turn) * (1.1 * far)
                });
                std::iter::once(self.from).chain(rim).collect()
            }
        }
    }
}

/// The part of a gradient between two stops.
#[derive(Debug)]
pub(crate) struct Band {
    pub(crate) ramp: Ramp,
    /// From the frame to the gradient's space.
    pub(crate) local: Affine,
    pub(crate) span: [f64; 2],
    pub(crate) ends: [Rgba; 2],
}

impl Band {
    fn at(&self, p: Point) -> Rgba {
        let [from, to] = self.span;
        // Points on the band's edge may round to outside it.
        let t = self.ramp.along(self.local * p).clamp(from, to);
        let t = (t - from) / (to - from);
        let [a, b] = self.ends;
        std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
    }
}

/// A gradient's colors by offset, as a document lists them: `colors` times an offset and a
/// color, then an offset and an opacity each.
pub(crate) struct Stops {
    colors: Vec<(f64, [f64; 3])>,
    opacities: Vec<(f64, [f64; 1])>,
}

impl Stops {
    pub(crate) fn new(numbers: &[f64], colors: usize) -> Self {
        let (c, o) = numbers.split_at(4 * colors.max(1));
        // An offset before the last one is at it, as in SVG.
        fn rising<const N: usize>(mut stops: Vec<(f64, [f64; N])>) -> Vec<(f64, [f64; N])> {
            let mut last = 0.0f64;
            for s in &mut stops {
                last = last.max(s.0.clamp(0.0, 1.0));
                s.0 = last;
            }
            stops
        }
        let colors = c.as_chunks().0.iter();
        let colors = rising(colors.map(|&[t, r, g, b]| (t, [r, g, b])).collect());
        let opacities = o.as_chunks().0.iter();
        let mut opacities = rising(opacities.map(|&[t, a]| (t, [a])).collect());
        if opacities.is_empty() {
            opacities.push((0.0, [1.0]));
        }
        Self { colors, opacities }
    }

    /// The offsets where it changes how it changes.
    pub(crate) fn offsets(&self) -> Vec<f64> {
        let mut all: Vec<f64> = self
            .colors
            .iter()
            .map(|s| s.0)
            .chain(self.opacities.iter().map(|s| s.0))
            .collect();
        all.sort_by(f64::total_cmp);
        all.dedup();
        all
    }

    /// The color at `t` as the stops around `near` give it, so that a hard stop has a color on
    /// either side.
    pub(crate) fn color(&self, t: f64, near: f64) -> Rgba {
        fn at<const N: usize>(stops: &[(f64, [f64; N])], t: f64, near: f64) -> [f64; N] {
            let next = stops.partition_point(|s| s.0 <= near);
            match (next.checked_sub(1).map(|i| stops[i]), stops.get(next)) {
                (Some((from, a)), Some((to, b))) => {
                    let t = (t - from) / (to - from);
                    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
                }
                (Some((_, c)), None) => c,
                (None, Some((_, c))) => *c,
                (None, None) => [0.0; N],
            }
        }
        let [r, g, b] = at(&self.colors, t, near);
        let [a] = at(&self.opacities, t, near);
        [r, g, b, a]
    }
}
