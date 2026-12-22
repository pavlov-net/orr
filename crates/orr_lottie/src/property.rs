//! Animated values: keyframes, their easing, and what a value is between two of them.

use kurbo::{CubicBez, ParamCurve, ParamCurveArclen, Point, Vec2};

/// What a property holds: something that has a value between two others.
pub(crate) trait Value: Clone {
    /// The value from `a` to `b` at the fraction `at` gives for each of its components. A
    /// fraction outside 0..1 is an overshoot, which extrapolates.
    fn mix(a: &Self, b: &Self, at: &dyn Fn(usize) -> f64) -> Self;
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

impl Value for f64 {
    fn mix(a: &Self, b: &Self, at: &dyn Fn(usize) -> f64) -> Self {
        lerp(*a, *b, at(0))
    }
}

impl Value for Vec2 {
    fn mix(a: &Self, b: &Self, at: &dyn Fn(usize) -> f64) -> Self {
        Self::new(lerp(a.x, b.x, at(0)), lerp(a.y, b.y, at(1)))
    }
}

/// Colors and gradient stops; the reader checks that keyframes hold as many numbers each.
impl Value for Vec<f64> {
    fn mix(a: &Self, b: &Self, at: &dyn Fn(usize) -> f64) -> Self {
        a.iter()
            .zip(b)
            .enumerate()
            .map(|(i, (&a, &b))| lerp(a, b, at(i)))
            .collect()
    }
}

/// A vertex of a [`Path`] and its tangents, relative to it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Vertex {
    pub(crate) at: Vec2,
    pub(crate) enter: Vec2,
    pub(crate) leave: Vec2,
}

impl Vertex {
    pub(crate) fn corner(at: Vec2) -> Self {
        Self {
            at,
            ..Self::default()
        }
    }
}

/// One contour of cubic curves between vertices.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Path {
    pub(crate) vertices: Vec<Vertex>,
    pub(crate) closed: bool,
}

impl Value for Path {
    fn mix(a: &Self, b: &Self, at: &dyn Fn(usize) -> f64) -> Self {
        let t = at(0);
        Self {
            vertices: a
                .vertices
                .iter()
                .zip(&b.vertices)
                .map(|(a, b)| Vertex {
                    at: a.at.lerp(b.at, t),
                    enter: a.enter.lerp(b.enter, t),
                    leave: a.leave.lerp(b.leave, t),
                })
                .collect(),
            closed: a.closed,
        }
    }
}

/// The cubic from (0, 0) to (1, 1) that takes a keyframe's share of time to its share of change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Ease {
    pub(crate) out: [f64; 2],
    pub(crate) enter: [f64; 2],
}

impl Ease {
    /// The share of change at the share of time `t`, 0..1. The reader holds the handles' times
    /// to 0..1, so the curve's time rises along it and halving finds the one point at `t`.
    fn at(&self, t: f64) -> f64 {
        let curve = |a: f64, b: f64, s: f64| {
            let r = 1.0 - s;
            3.0 * r * r * s * a + 3.0 * r * s * s * b + s * s * s
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..f64::MANTISSA_DIGITS {
            let mid = 0.5 * (lo + hi);
            if curve(self.out[0], self.enter[0], mid) < t {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        curve(self.out[1], self.enter[1], 0.5 * (lo + hi))
    }
}

/// A value from one frame on, and how it goes to the next keyframe's.
#[derive(Clone, Debug)]
pub(crate) struct Key<T> {
    pub(crate) frame: f64,
    pub(crate) value: T,
    /// The value reached at the next keyframe where that isn't the next keyframe's own.
    pub(crate) end: Option<T>,
    /// One for every component, or one for all; none holds the value until the next keyframe.
    pub(crate) ease: Vec<Ease>,
    /// The tangents of the curve a position moves along: out of this keyframe and into the next.
    pub(crate) tangents: Option<[Vec2; 2]>,
}

/// A value that may change over a layer's frames.
#[derive(Clone, Debug)]
pub(crate) enum Property<T> {
    Fixed(T),
    /// At least one, by frame.
    Keys(Vec<Key<T>>),
}

impl<T: Value> Property<T> {
    pub(crate) fn at(&self, frame: f64) -> T {
        self.between(frame, |key, end, share| {
            T::mix(&key.value, end, &|i| {
                key.ease[i.min(key.ease.len() - 1)].at(share)
            })
        })
    }

    fn between(&self, frame: f64, mix: impl Fn(&Key<T>, &T, f64) -> T) -> T {
        let keys = match self {
            Self::Fixed(v) => return v.clone(),
            Self::Keys(keys) => keys,
        };
        // The last of the keyframes at or before `frame`, so of two at one frame the second.
        let Some(i) = keys.partition_point(|k| k.frame <= frame).checked_sub(1) else {
            return keys[0].value.clone();
        };
        let key = &keys[i];
        match keys.get(i + 1) {
            Some(next) if !key.ease.is_empty() => {
                let share = (frame - key.frame) / (next.frame - key.frame);
                mix(key, key.end.as_ref().unwrap_or(&next.value), share)
            }
            _ => key.value.clone(),
        }
    }
}

impl<T> Property<T> {
    /// The first and last keyframes' frames; none for a value that never changes.
    pub(crate) fn span(&self) -> Option<[f64; 2]> {
        match self {
            Self::Fixed(_) => None,
            Self::Keys(keys) => Some([keys[0].frame, keys[keys.len() - 1].frame]),
        }
    }
}

impl Property<Vec2> {
    /// The position at `frame`, along the curve of keyframes with tangents.
    pub(crate) fn position(&self, frame: f64) -> Vec2 {
        self.between(frame, |key, end, share| {
            let Some([leave, enter]) = key.tangents else {
                return Vec2::mix(&key.value, end, &|i| {
                    key.ease[i.min(key.ease.len() - 1)].at(share)
                });
            };
            let curve = CubicBez::new(
                key.value.to_point(),
                (key.value + leave).to_point(),
                (*end + enter).to_point(),
                end.to_point(),
            );
            // Eased by the length covered, which an overshoot can't take past the curve's ends.
            let length = curve.arclen(ARC_ACCURACY);
            let covered = key.ease[0].at(share).clamp(0.0, 1.0) * length;
            curve
                .eval(curve.inv_arclen(covered, ARC_ACCURACY))
                .to_vec2()
        })
    }
}

/// Of lengths along curves, in composition units.
pub(crate) const ARC_ACCURACY: f64 = 1e-4;

impl Path {
    /// The curves between its vertices, the closing one included.
    pub(crate) fn curves(&self) -> impl Iterator<Item = CubicBez> + '_ {
        let v = &self.vertices;
        let n = if self.closed {
            v.len()
        } else {
            v.len().saturating_sub(1)
        };
        (0..n).map(move |i| {
            let (a, b) = (v[i], v[(i + 1) % v.len()]);
            let p = |v: Vec2| -> Point { v.to_point() };
            CubicBez::new(p(a.at), p(a.at + a.leave), p(b.at + b.enter), p(b.at))
        })
    }

    /// The open contour that runs along `curves`, each starting where the one before ends.
    pub(crate) fn from_curves(curves: &[CubicBez]) -> Self {
        let Some(last) = curves.last() else {
            return Self::default();
        };
        let mut vertices: Vec<Vertex> = curves
            .iter()
            .enumerate()
            .map(|(i, c)| Vertex {
                at: c.p0.to_vec2(),
                enter: match i.checked_sub(1) {
                    Some(before) => curves[before].p2 - curves[before].p3,
                    None => Vec2::ZERO,
                },
                leave: c.p1 - c.p0,
            })
            .collect();
        vertices.push(Vertex {
            at: last.p3.to_vec2(),
            enter: last.p2 - last.p3,
            leave: Vec2::ZERO,
        });
        Self {
            vertices,
            closed: false,
        }
    }
}
