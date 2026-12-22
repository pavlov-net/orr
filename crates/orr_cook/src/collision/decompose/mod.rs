//! Approximate convex decomposition: parts of a surface so near to convex that their hulls can
//! stand in for it. It is CoACD, of Wei et al., "Approximate Convex Decomposition for 3D Meshes
//! with Collision-Aware Concavity and Tree Search" (SIGGRAPH 2022).
//!
//! - A part is as concave as the larger of two lengths: the Hausdorff distance between its
//!   surface and that of its hull, and a share of the radius of a ball that holds what the hull
//!   adds to it.
//! - The surface is cut in two across an axis, by the plane [`search`] finds, and so is each half
//!   until none is more concave than the limit. Then the two parts that touch and are the least
//!   concave together become one, until no two stay within the limit.
//! - A surface that isn't closed, crosses itself or has no thickness is first wrapped in one that
//!   is closed, a little off it ([`wrap`]).
//!
//! The parts are those of a copy with fewer triangles, and each hull is that of the points of the
//! surface itself in the part.

mod part;
mod search;
mod wrap;

use std::sync::Arc;

use meshopt::{SimplifyOptions, VertexDataAdapter};
use orr_math::DVec3;

use super::Surface;
use super::hull::Hull;
use crate::bvh::Bvh;
use crate::foliage::math::bounds;
use crate::par::prelude::*;
use part::Part;
use search::Weighed;

/// The share of the radius of the volume a hull adds that counts, k of the paper.
const SHARE: f64 = 0.3;
/// Samples on an area of the square of half the longest side of the whole surface, and the least
/// on any.
const SAMPLES: f64 = 2000.0;
const LEAST_SAMPLES: f64 = 1000.0;
/// The triangles a copy keeps, or more where it would move farther than this share of the limit.
const TRIANGLES: usize = 2048;
const MOVED: f64 = 0.5;

/// How concave a part is by the volume its hull adds alone: k Rv of the paper.
fn radius(volume: f64) -> f64 {
    SHARE * libm::cbrt(3.0 * volume.max(0.0) / (4.0 * std::f64::consts::PI))
}

/// A part to measure distances to.
struct Measured {
    part: Arc<Weighed>,
    surface: Bvh,
    samples: Vec<DVec3>,
}

impl Measured {
    fn new(part: Arc<Weighed>, unit: f64) -> Self {
        let triangles = || part.part.triangles();
        let mut samples = sampled(triangles(), unit);
        samples.extend_from_slice(part.part.surface_points());
        Self {
            surface: Bvh::new(triangles().collect()),
            samples,
            part,
        }
    }

    /// The distance to it from `p`, a point outside it or on its surface, or `within` where that
    /// is nearer.
    fn distance(&self, p: DVec3, within: f64) -> f64 {
        let mut nearest = self.surface.nearest(p, within);
        let Part { lo, hi, .. } = self.part.part;
        for axis in 0..3 {
            for (upper, at) in [(false, lo[axis]), (true, hi[axis])] {
                let away = (p[axis] - at).abs();
                let mut q = p;
                q[axis] = at;
                if away < nearest
                    && q.cmpge(lo).all()
                    && q.cmple(hi).all()
                    && self.part.part.covers(axis, upper, q)
                {
                    nearest = away;
                }
            }
        }
        nearest
    }

    fn touches(&self, o: &Self) -> bool {
        let (a, b) = (&self.part.part, &o.part.part);
        a.lo.cmple(b.hi).all() && b.lo.cmple(a.hi).all()
    }
}

/// Parts that share a hull.
struct Group {
    parts: Vec<Arc<Measured>>,
    hull: Hull,
}

impl Group {
    fn joined(&self, o: &Self) -> Option<Self> {
        let touch = |a: &Arc<Measured>| o.parts.iter().any(|b| a.touches(b));
        if !self.parts.iter().any(touch) {
            return None;
        }
        Some(Self {
            parts: self.parts.iter().chain(&o.parts).cloned().collect(),
            hull: Hull::new(
                &[&self.hull.points[..], &o.hull.points].concat(),
                usize::MAX,
            )?,
        })
    }

    /// How concave its parts are as one, `None` where that is more than `limit`.
    fn concavity(&self, unit: f64, limit: f64) -> Option<f64> {
        let volume: f64 = self.parts.iter().map(|s| s.part.volume).sum();
        let mut most = radius(self.hull.solid().mass - volume);
        let sides = sides(&self.hull);
        for &p in self.parts.iter().flat_map(|s| &s.samples) {
            let depths = sides.iter().map(|&(n, w)| w - n.dot(p));
            most = most.max(depths.reduce(f64::min).unwrap_or(0.0));
            if most > limit {
                return None;
            }
        }
        let samples = sampled(self.hull.triangles.iter().copied(), unit);
        let apart = samples.par_iter().map(|&p| {
            let nearer = |within, s: &Arc<Measured>| s.distance(p, within);
            self.parts.iter().fold(f64::INFINITY, nearer)
        });
        most = most.max(apart.reduce(|| 0.0, f64::max));
        (most <= limit).then_some(most)
    }
}

/// The planes of the sides of `hull`: their normals, and how far along those they are. One of a
/// plane has none. Rounding decides the normal of a sliver, which is left to the sides next to
/// it.
fn sides(hull: &Hull) -> Vec<(DVec3, f64)> {
    let plane = |[a, b, c]: &[DVec3; 3]| {
        let (u, v) = (b - a, c - a);
        let n = u.cross(v);
        let wide = n.length() > 1e-9 * u.length_squared().max(v.length_squared());
        wide.then(|| (n.normalize(), n.normalize().dot(*a)))
    };
    hull.triangles.iter().filter_map(plane).collect()
}

/// Points spread evenly over `triangles`.
fn sampled(triangles: impl Iterator<Item = [DVec3; 3]> + Clone, unit: f64) -> Vec<DVec3> {
    let size = |[a, b, c]: [DVec3; 3]| (b - a).cross(c - a).length() / 2.0;
    let area: f64 = triangles.clone().map(size).sum();
    let count = (area / (unit * unit) * SAMPLES).max(LEAST_SAMPLES);
    let each = area / count;
    let mut out = Vec::new();
    let mut sum = 0.0;
    for t in triangles {
        sum += size(t);
        while (out.len() as f64 + 0.5) * each < sum {
            // Roberts' R2 sequence, folded into the triangle.
            let along = |step: f64| (0.5 + (out.len() + 1) as f64 * step).fract();
            let (mut u, mut v) = (
                along(0.754_877_666_246_692_7),
                along(0.569_840_290_998_053_2),
            );
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            out.push(t[0] + (t[1] - t[0]) * u + (t[2] - t[0]) * v);
        }
    }
    out
}

/// Hulls that stand in for `surface` together, each of at most `most` points. The parts they are
/// of are concave by at most `concavity`, a share of the longest side of all of it, except where
/// they are too thin to cut.
pub(super) fn decompose(surface: &Surface, concavity: f64, most: usize) -> Vec<Hull> {
    let (lo, hi) = bounds(surface.points());
    let unit = (hi - lo).max_element() / 2.0;
    let limit = concavity * 2.0 * unit;
    let closed = surface.closed().map(|(points, mut triangles)| {
        if part::volume(&points, triangles.iter().copied()) < 0.0 {
            triangles.iter_mut().for_each(|t| t.reverse());
        }
        fewer(&points, &triangles, concavity * MOVED)
    });
    let closed = closed.filter(|copy| !wrap::crosses(&copy.points, &copy.triangles));
    let source: Vec<[DVec3; 3]> = surface.placed().collect();
    // Of a wrap, only what is farther in than it stands off the surface is sure to be inside.
    let near = closed.is_none().then(|| Bvh::new(source.clone()));
    let off = wrap::OFF * unit;
    let far = |near: &Bvh, p: DVec3| near.nearest(p, off) == off;
    let inside = |p: &DVec3| near.as_ref().is_none_or(|near| far(near, *p));
    let copy = closed.unwrap_or_else(|| {
        let (points, triangles) = wrap::wrapped(&source, lo, hi);
        fewer(&points, &triangles, concavity * MOVED)
    });
    let whole = Part::new(copy.points, &copy.triangles);
    let groups = merged(parts(whole, unit, limit), unit, limit);
    // More than rounding takes a point out of its hull.
    let moved = copy.moved.max(1e-6) * 2.0 * unit;
    let shares = shares(&groups, &source, moved, inside);
    let hulls = shares.par_iter().map(|points| Hull::new(points, most));
    hulls.collect::<Vec<_>>().into_iter().flatten().collect()
}

/// A surface with fewer triangles than another.
struct Copy {
    points: Vec<DVec3>,
    triangles: Vec<[u32; 3]>,
    /// How far it is from the other, as a share of the longest side.
    moved: f64,
}

/// `triangles` with fewer of them, moved by at most `error` of their longest side as meshopt
/// measures it.
fn fewer(points: &[DVec3], triangles: &[[u32; 3]], error: f64) -> Copy {
    let narrow: Vec<[f32; 3]> = points.iter().map(|p| p.as_vec3().to_array()).collect();
    let adapter =
        VertexDataAdapter::new(bytemuck::cast_slice(&narrow), 12, 0).expect("points are 12 bytes");
    let mut moved = 0.0;
    let kept = meshopt::simplify(
        triangles.as_flattened(),
        &adapter,
        3 * TRIANGLES.min(triangles.len()),
        error as f32,
        SimplifyOptions::empty(),
        Some(&mut moved),
    );
    let mut index = vec![None; points.len()];
    let mut named = Vec::new();
    let mut at = |i: u32| {
        *index[i as usize].get_or_insert_with(|| {
            named.push(points[i as usize]);
            named.len() as u32 - 1
        })
    };
    let (kept, _) = kept.as_chunks::<3>();
    let triangles = kept.iter().map(|t| t.map(&mut at)).collect();
    Copy {
        points: named,
        triangles,
        moved: f64::from(moved),
    }
}

/// The points of the triangles `source`, and corners of boxes that are `inside` them, whose hull
/// each of `groups` has in the end. What the groups are of is within `moved` of them.
fn shares(
    groups: &[Group],
    source: &[[DVec3; 3]],
    moved: f64,
    inside: impl Fn(&DVec3) -> bool + Sync,
) -> Vec<Vec<DVec3>> {
    let sides: Vec<_> = groups.iter().map(|group| sides(&group.hull)).collect();
    // How far `p` is out of the hull of group `g`.
    let out = |g: usize, p: DVec3| {
        let out = sides[g].iter().map(|&(n, w)| n.dot(p) - w);
        out.fold(f64::NEG_INFINITY, f64::max)
    };
    let shares = groups.par_iter().enumerate().map(|(g, group)| {
        let mut points = Vec::new();
        for part in group.parts.iter().map(|s| &s.part.part) {
            let near = |[a, b, c]: &&[DVec3; 3]| {
                a.min(*b).min(*c).cmple(part.hi).all() && a.max(*b).max(*c).cmpge(part.lo).all()
            };
            let held = source.iter().filter(near);
            points.extend(held.flat_map(|&t| clipped(t, part.lo, part.hi)));
            points.extend(part.corners.iter().copied().filter(&inside));
        }
        points.into_iter().partition(|&p| out(g, p) <= moved)
    });
    // Where the copy moved off them, a box holds a sliver of what is part of the next.
    let (mut shares, slivers): (Vec<Vec<DVec3>>, Vec<Vec<DVec3>>) = shares.unzip();
    let nearest = slivers.into_par_iter().flatten().map(|p| {
        let solids = (0..groups.len()).filter(|&g| !sides[g].is_empty());
        let g = solids.min_by(|&a, &b| out(a, p).total_cmp(&out(b, p)));
        (g.expect("the one it is out of"), p)
    });
    for (g, p) in nearest.collect::<Vec<_>>() {
        shares[g].push(p);
    }
    shares
}

/// The corners of the part of triangle `t` in the box from `lo` to `hi`.
fn clipped(t: [DVec3; 3], lo: DVec3, hi: DVec3) -> Vec<DVec3> {
    let mut polygon = t.to_vec();
    for axis in 0..3 {
        for (at, sign) in [(lo[axis], 1.0), (hi[axis], -1.0)] {
            let depth = |p: DVec3| (p[axis] - at) * sign;
            if polygon.iter().all(|&p| depth(p) >= 0.0) {
                continue;
            }
            let mut kept = Vec::with_capacity(polygon.len() + 1);
            for (k, &a) in polygon.iter().enumerate() {
                let b = polygon[(k + 1) % polygon.len()];
                if depth(a) >= 0.0 {
                    kept.push(a);
                }
                if depth(a) * depth(b) < 0.0 {
                    let mut c = a.lerp(b, depth(a) / (depth(a) - depth(b)));
                    c[axis] = at;
                    kept.push(c);
                }
            }
            polygon = kept;
        }
    }
    polygon
}

/// `whole` in parts within `limit`, but for those too thin to cut.
fn parts(whole: Part, unit: f64, limit: f64) -> Vec<Group> {
    let mut left = vec![Arc::new(Weighed::new(whole))];
    let mut done = Vec::new();
    while !left.is_empty() {
        let next = left.par_iter().map(|part| {
            let points: Vec<DVec3> = part.part.outer().collect();
            let group = Group {
                parts: vec![Arc::new(Measured::new(Arc::clone(part), unit))],
                // One of a line has none, and nothing to collide with.
                hull: Hull::new(&points, usize::MAX)?,
            };
            if part.added <= limit && group.concavity(unit, limit).is_some() {
                return Some(Ok(group));
            }
            let halves = search::plane(part, unit).and_then(|plane| part.cut(plane));
            Some(halves.map_or(Ok(group), Err))
        });
        let next: Vec<Option<Result<Group, [Weighed; 2]>>> = next.collect();
        left.clear();
        for part in next.into_iter().flatten() {
            match part {
                Ok(group) => done.push(group),
                Err(halves) => left.extend(halves.map(Arc::new)),
            }
        }
    }
    done
}

/// `groups`, joined two by two, the least concave together first, while that is within `limit`.
fn merged(groups: Vec<Group>, unit: f64, limit: f64) -> Vec<Group> {
    /// Two groups by index, and what they make.
    struct Pair {
        of: [usize; 2],
        concavity: f64,
        joined: Group,
    }
    let pair = |groups: &[Option<Group>], a: usize, b: usize| {
        let joined = groups[a].as_ref()?.joined(groups[b].as_ref()?)?;
        Some(Pair {
            of: [a, b],
            concavity: joined.concavity(unit, limit)?,
            joined,
        })
    };
    let mut groups: Vec<Option<Group>> = groups.into_iter().map(Some).collect();
    let all: Vec<_> = (0..groups.len())
        .flat_map(|b| (0..b).map(move |a| (a, b)))
        .collect();
    let made = all.par_iter().map(|&(a, b)| pair(&groups, a, b));
    let mut pairs: Vec<Pair> = made.collect::<Vec<_>>().into_iter().flatten().collect();
    let by = |a: &Pair, b: &Pair| a.concavity.total_cmp(&b.concavity).then(a.of.cmp(&b.of));
    while let Some(k) = (0..pairs.len()).min_by(|&a, &b| by(&pairs[a], &pairs[b])) {
        let Pair { of, joined, .. } = pairs.swap_remove(k);
        pairs.retain(|p| !p.of.iter().any(|i| of.contains(i)));
        of.iter().for_each(|&i| groups[i] = None);
        let b = groups.len();
        groups.push(Some(joined));
        let made = (0..b).into_par_iter().map(|a| pair(&groups, a, b));
        pairs.extend(made.collect::<Vec<_>>().into_iter().flatten());
    }
    groups.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `outline`, counter-clockwise seen down z and seen whole from `middle`, from z 0 to 1.
    fn prism(outline: &[[f64; 2]], middle: [f64; 2]) -> Surface {
        let n = outline.len() as u32;
        let mut points = Vec::new();
        for z in [0.0, 1.0] {
            let all = outline.iter().chain([&middle]);
            points.extend(all.map(|&[x, y]| DVec3::new(x, y, z)));
        }
        let (low, high) = (n, 2 * n + 1);
        let sides = (0..n).map(|i| (i, (i + 1) % n)).flat_map(|(a, b)| {
            let [c, d] = [a, b].map(|i| i + n + 1);
            [[a, b, d], [a, d, c], [b, a, low], [c, d, high]]
        });
        Surface::new(&points, sides.map(|t| (t, 0)), false)
    }

    fn boxes(all: &[[DVec3; 2]]) -> Surface {
        let (mut points, mut triangles) = (Vec::new(), Vec::new());
        for &[lo, hi] in all {
            let first = points.len() as u32;
            let unit = prism(
                &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                [0.5, 0.5],
            );
            points.extend(unit.points().iter().map(|&p| lo + (hi - lo) * p));
            triangles.extend(unit.triangles.iter().map(|t| (t.map(|i| i + first), 0)));
        }
        Surface::new(&points, triangles.into_iter(), false)
    }

    fn star() -> Surface {
        let corner = |k: i32| {
            let r = if k % 2 == 0 { 2.0 } else { 0.8 };
            let (y, x) = (f64::from(k) * std::f64::consts::PI / 5.0).sin_cos();
            [r * x, r * y]
        };
        prism(&(0..10).map(corner).collect::<Vec<_>>(), [0.0, 0.0])
    }

    fn holds(hulls: &[Hull], p: DVec3) -> bool {
        let deep = |h: &Hull| sides(h).iter().all(|(n, w)| n.dot(p) <= w + 1e-6);
        hulls.iter().any(deep)
    }

    fn volume(hulls: &[Hull]) -> f64 {
        hulls.iter().map(|h| h.solid().mass).sum()
    }

    /// Whichever way its corner points, and inside out too.
    #[test]
    fn an_l_is_two_boxes() {
        let outline = [
            [0.0, 0.0],
            [3.0, 0.0],
            [3.0, 1.0],
            [0.75, 1.0],
            [0.75, 2.0],
            [0.0, 2.0],
        ];
        let l = prism(&outline, outline[3]);
        for side in 0..16 {
            let sign = |k: i32| if side >> k & 1 == 1 { -1.0 } else { 1.0 };
            let mirror = DVec3::new(sign(0), sign(1), sign(2));
            let points: Vec<DVec3> = l.points().iter().map(|&p| p * mirror).collect();
            let triangles = l.triangles.iter().map(|&t| (t, 0));
            let hulls = decompose(&Surface::new(&points, triangles, side >= 8), 0.025, 255);
            assert_eq!(hulls.len(), 2, "{mirror}");
            assert!(hulls.iter().all(|h| h.points.len() == 8), "{hulls:?}");
            assert!((volume(&hulls) - 3.75).abs() < 1e-9);
        }
    }

    #[test]
    fn a_star_has_its_corners_and_not_what_is_between() {
        let star = star();
        let hulls = decompose(&star, 0.025, 255);
        assert!((3..=8).contains(&hulls.len()), "{} hulls", hulls.len());
        assert!(star.points().iter().all(|&p| holds(&hulls, p)));
        for k in 0..5 {
            let turn = (f64::from(k) + 0.5) * std::f64::consts::TAU / 5.0;
            assert!(!holds(&hulls, DVec3::new(turn.cos(), turn.sin(), 0.5)));
        }
        assert_eq!(decompose(&star, 0.5, 255).len(), 1);
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build();
        let again = one
            .expect("a pool")
            .install(|| decompose(&star, 0.025, 255));
        assert_eq!(hulls, again);
    }

    #[test]
    fn what_does_not_close_or_crosses_itself_is_wrapped() {
        let at = |lo: [f64; 3], hi: [f64; 3]| [DVec3::from(lo), DVec3::from(hi)];
        let cross = [
            at([0.0, 1.0, 0.0], [3.0, 1.5, 1.0]),
            at([1.0, 0.0, 0.1], [1.5, 3.0, 0.9]),
        ];
        let hulls = decompose(&boxes(&cross), 0.025, 255);
        assert!((3..=4).contains(&hulls.len()), "{} hulls", hulls.len());
        let all = cross.as_flattened().iter();
        assert!(all.clone().all(|&p| holds(&hulls, p)));
        assert!(!holds(&hulls, DVec3::new(0.9, 0.9, 0.5)));
        // The sum of both is 2.7.
        assert!((volume(&hulls) - 2.5).abs() < 0.1);

        // A floor and a wall without thickness.
        let quads = [[0, 1, 2], [0, 2, 3], [0, 4, 1], [1, 4, 5]];
        let points = [[0.0; 3], [0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 0.0, 0.0]];
        let points = points.iter().chain(&[[0.0, 1.0, 0.0], [0.0, 1.0, 2.0]]);
        let points: Vec<DVec3> = points.map(|&p| p.into()).collect();
        let open = Surface::new(&points, quads.iter().map(|&t| (t, 0)), false);
        let hulls = decompose(&open, 0.025, 255);
        assert_eq!(hulls.len(), 2);
        assert!(points.iter().all(|&p| holds(&hulls, p)));
        assert!(volume(&hulls) < 0.05);
    }

    #[test]
    fn lines_find_where_a_surface_crosses_itself() {
        let cube = |lo: f64, hi: f64| [DVec3::splat(lo), DVec3::splat(hi)];
        let crosses = |s: &Surface| {
            let (points, triangles) = s.closed().unwrap();
            wrap::crosses(&points, &triangles)
        };
        assert!(!crosses(&star()));
        assert!(!crosses(&boxes(&[cube(0.0, 1.0), cube(1.5, 2.0)])));
        assert!(crosses(&boxes(&[cube(0.0, 1.0), cube(0.9, 2.0)])));
        let above = [DVec3::Y, DVec3::new(1.0, 2.0, 1.0)];
        assert!(crosses(&boxes(&[cube(0.0, 1.0), above])));
        assert!(crosses(&boxes(&[cube(0.0, 1.0), cube(0.4, 0.6)])));
        // A hollow one.
        assert!(!crosses(&boxes(&[cube(0.0, 1.0), cube(0.6, 0.4)])));
    }

    #[test]
    fn a_cut_leaves_what_there_was() {
        let (points, triangles) = star().closed().unwrap();
        let mut parts = vec![Part::new(points, &triangles)];
        let all = parts[0].volume();
        // Through corners and between them.
        for (axis, at) in [(0, 0.8), (1, 0.0), (2, 0.5), (0, 0.1), (1, 0.3), (0, -0.7)] {
            let cut = |part: Part| match part.cut(axis, at) {
                Some(halves) => halves.into(),
                None => vec![part],
            };
            parts = parts.into_iter().flat_map(cut).collect();
            let sum: f64 = parts.iter().map(Part::volume).sum();
            assert!((sum - all).abs() < 1e-12, "{sum} of {all}");
            assert!(parts.iter().all(|p| p.volume() > 0.0));
        }
        let middle = |p: &&Part| p.lo == DVec3::new(0.1, 0.3, 0.5) && p.hi.x < 1.0;
        let part = parts.iter().find(middle).unwrap();
        assert!(part.covers(0, true, DVec3::new(0.8, 0.4, 0.7)));
        assert!(!part.covers(0, true, DVec3::new(0.8, 0.43, 0.7)));
        assert!(part.corners.contains(&DVec3::new(0.1, 0.3, 0.5)));
    }
}
