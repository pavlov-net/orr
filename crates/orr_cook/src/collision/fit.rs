//! The least ball and box around points.

use orr_math::{DMat3, DQuat, DVec3};
use robust::Coord;

use super::hull::{Hull, ring};
use crate::foliage::math::bounds;

/// The ball through `points`, up to four, with its center among them; `None` where they don't
/// span one.
fn ball_through(points: &[DVec3]) -> Option<(DVec3, f64)> {
    let (&a, rest) = points.split_first()?;
    // The center is a + Σ x_i e_i with 2 e_i · (center - a) = |e_i|².
    let e: Vec<DVec3> = rest.iter().map(|&p| p - a).collect();
    let mut m = [[0.0; 4]; 3];
    let n = e.len();
    for i in 0..n {
        for j in 0..n {
            m[i][j] = 2.0 * e[i].dot(e[j]);
        }
        m[i][3] = e[i].length_squared();
    }
    for k in 0..n {
        let pivot = (k..n).max_by(|&a, &b| m[a][k].abs().total_cmp(&m[b][k].abs()))?;
        m.swap(k, pivot);
        if m[k][k].abs() <= 1e-14 * m[k][3].abs().max(f64::MIN_POSITIVE) {
            return None;
        }
        for i in 0..n {
            if i != k {
                let by = m[i][k] / m[k][k];
                for j in 0..4 {
                    m[i][j] -= by * m[k][j];
                }
            }
        }
    }
    let to: DVec3 = (0..n).map(|i| e[i] * (m[i][3] / m[i][i])).sum();
    Some((a + to, to.length()))
}

/// The least ball around `points`: its center and radius.
pub(crate) fn ball(points: &[DVec3]) -> (DVec3, f64) {
    let farthest = |from: DVec3| {
        let by = |a: &&DVec3, b: &&DVec3| {
            let to = |p: &DVec3| p.distance_squared(from);
            to(a).total_cmp(&to(b))
        };
        *points.iter().max_by(by).expect("points")
    };
    // The points that hold the ball, to which the farthest one outside it joins: each ball is
    // larger than the last.
    let mut held = vec![points[0]];
    let (mut center, mut radius) = (points[0], 0.0);
    loop {
        let far = farthest(center);
        let reach = far.distance(center);
        if reach <= radius * (1.0 + 1e-12) {
            return (center, reach);
        }
        held.push(far);
        let mut least: Option<(DVec3, f64, Vec<DVec3>)> = None;
        for set in 1..1_u32 << held.len() {
            let some = held.iter().enumerate().filter(|(i, _)| set >> i & 1 == 1);
            let some: Vec<DVec3> = some.map(|(_, &p)| p).collect();
            if some.len() > 4 {
                continue;
            }
            let Some((c, r)) = ball_through(&some) else {
                continue;
            };
            let holds = |p: &DVec3| p.distance(c) <= r * (1.0 + 1e-12);
            if held.iter().all(holds) && least.as_ref().is_none_or(|l| r < l.1) {
                least = Some((c, r, some));
            }
        }
        match least {
            Some((c, r, some)) if r > radius => (center, radius, held) = (c, r, some),
            // What is left outside is rounding.
            _ => return (center, reach),
        }
    }
}

/// A box: its center, its turn and half its edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fitted {
    pub(crate) center: DVec3,
    pub(crate) rotation: DQuat,
    pub(crate) half: DVec3,
}

impl Fitted {
    /// From `lo` to `hi` along the columns of `axes`.
    fn new(axes: DMat3, (lo, hi): (DVec3, DVec3)) -> Self {
        Self {
            center: axes * ((lo + hi) / 2.0),
            rotation: DQuat::from_mat3(&axes),
            half: (hi - lo) / 2.0,
        }
    }
}

/// The least and the most of `points` along the columns of `axes`.
fn reach(points: &[DVec3], axes: DMat3) -> (DVec3, DVec3) {
    let to = axes.transpose();
    bounds(points.iter().map(|&p| to * p))
}

/// The least of the boxes around `points`, whose hull is `hull`, that stand along their axes or
/// on a side of the hull with an edge along one of theirs.
pub(crate) fn fitting_box(points: &[DVec3], hull: &Hull) -> Fitted {
    let mut best = Fitted::new(DMat3::IDENTITY, reach(points, DMat3::IDENTITY));
    let size = best.half.max_element();
    let volume = |b: &Fitted| b.half.x * b.half.y * b.half.z;
    let area = |b: &Fitted| b.half.x * b.half.y + b.half.y * b.half.z + b.half.z * b.half.x;
    // Boxes that differ by rounding alone are one, and the first of them stands.
    let less = |a: &Fitted, b: &Fitted| {
        let (va, vb) = (volume(a), volume(b));
        let flat = 1e-9 * size * size * size;
        va < vb - (1e-9 * vb).max(flat) || (va <= vb + flat && area(a) < area(b) * (1.0 - 1e-9))
    };
    let sides: Vec<[DVec3; 3]> = match hull.triangles.is_empty() {
        true => vec![[hull.points[0], hull.points[1], hull.points[2]]],
        false => hull.triangles.clone(),
    };
    for [a, b, c] in sides {
        let Some(normal) = (b - a).cross(c - a).try_normalize() else {
            continue;
        };
        let u = normal.any_orthonormal_vector();
        let v = normal.cross(u);
        let at = |p: &DVec3| Coord {
            x: u.dot(*p),
            y: v.dot(*p),
        };
        let outline = ring(&hull.points, at);
        let outline: Vec<DVec3> = outline.into_iter().map(|i| hull.points[i]).collect();
        let (low, high) = reach(&hull.points, DMat3::from_cols(u, v, normal));
        for (k, p) in outline.iter().enumerate() {
            let (p, q) = (at(p), at(&outline[(k + 1) % outline.len()]));
            let edge = u * (q.x - p.x) + v * (q.y - p.y);
            let Some(x) = edge.try_normalize() else {
                continue;
            };
            let axes = DMat3::from_cols(x, normal.cross(x), normal);
            // The outline holds the most of the points any way but along the normal.
            let (mut lo, mut hi) = reach(&outline, axes);
            (lo.z, hi.z) = (low.z, high.z);
            let fitted = Fitted::new(axes, (lo, hi));
            if less(&fitted, &best) {
                best = fitted;
            }
        }
    }
    match best.rotation == DQuat::IDENTITY {
        true => best,
        false => {
            let axes = DMat3::from_quat(best.rotation);
            Fitted::new(axes, reach(points, axes))
        }
    }
}
