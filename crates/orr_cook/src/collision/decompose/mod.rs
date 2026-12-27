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
use rayon::iter::Either;

use super::Surface;
use super::hull::{Hull, Sides};
use crate::bvh::Bvh;
use crate::foliage::math::bounds;
use crate::mesh::copies::compact;
use crate::par::prelude::*;
use part::{Part, by_volume};

/// Samples on an area of the square of half the longest side of the whole surface, and the
/// fewest on any surface.
const SAMPLES: f64 = 2000.0;
const LEAST_SAMPLES: f64 = 1000.0;
/// The triangles a copy keeps, or more where it would move farther than this share of the limit.
/// The two walls of a wrapped sheet may cross in it, by no more than they move.
const TRIANGLES: usize = 2048;
const MOVED: f64 = 0.5;

/// A part to measure distances to.
struct Measured {
    part: Arc<Part>,
    surface: Bvh,
    samples: Vec<DVec3>,
}

impl Measured {
    fn new(part: &Arc<Part>, unit: f64) -> Self {
        let triangles: Vec<[DVec3; 3]> = part.triangles().collect();
        let mut samples = sampled(&triangles, unit);
        samples.extend_from_slice(part.surface_points());
        Self {
            part: Arc::clone(part),
            surface: Bvh::new(triangles),
            samples,
        }
    }

    /// The distance to it from `p`, a point outside it or on its surface, or `within` where that
    /// is nearer.
    fn distance(&self, p: DVec3, within: f64) -> f64 {
        let mut nearest = self.surface.nearest(p, within);
        let Part { lo, hi, .. } = *self.part;
        for axis in 0..3 {
            for (upper, at) in [(false, lo[axis]), (true, hi[axis])] {
                let mut q = p.clamp(lo, hi);
                q[axis] = at;
                // Where that isn't inside the surface, the nearest of the side that is lies on it.
                let away = p.distance(q);
                if away < nearest && self.part.covers(axis, upper, q) {
                    nearest = away;
                }
            }
        }
        nearest
    }

    fn touches(&self, o: &Self) -> bool {
        let (a, b) = (&self.part, &o.part);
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
        let volume: f64 = self.parts.iter().map(|m| m.part.volume).sum();
        let mut most = by_volume(self.hull.volume() - volume);
        let sides = self.hull.sides();
        for &p in self.parts.iter().flat_map(|m| &m.samples) {
            if sides.hold(p, most) {
                most = -sides.out(p);
            }
            if most > limit {
                return None;
            }
        }
        let samples = sampled(&self.hull.closed(), unit);
        let apart = samples.par_iter().map(|&p| {
            let nearer = |within, m: &Arc<Measured>| m.distance(p, within);
            let apart = self.parts.iter().fold(f64::INFINITY, nearer);
            (apart <= limit).then_some(apart)
        });
        apart.try_reduce(|| most, |a, b| Some(a.max(b)))
    }
}

/// A hull to tell what is by it.
struct Reach {
    sides: Sides,
    surface: Bvh,
}

impl Reach {
    fn new(hull: &Hull) -> Self {
        Self {
            sides: hull.sides(),
            surface: Bvh::new(hull.closed()),
        }
    }

    /// The point of the hull the closest to `p`, where `p` is outside and farther than `off`.
    fn beyond(&self, p: DVec3, off: f64) -> Option<DVec3> {
        if self.sides.out(p) <= -off {
            return None;
        }
        let q = self.surface.closest(p, f64::INFINITY)?.point;
        (p.distance(q) > off).then_some(q)
    }

    /// What of the convex `polygon` is in the hull or by it, up to `off` away and never more than
    /// twice that, and the rest in pieces.
    fn split(&self, polygon: Vec<DVec3>, off: f64) -> (Vec<DVec3>, Vec<Vec<DVec3>>) {
        let (mut held, mut rest) = self.sides.split(polygon.clone(), off);
        // The sides of a sharp edge meet far off it once they are moved out.
        let beyond = |&p: &DVec3| Some((p, self.beyond(p, 2.0 * off)?));
        while let Some((p, q)) = held.iter().find_map(beyond) {
            let (by, front) = Sides::of_plane(p - q, q).split(held, off);
            held = by;
            rest.extend(front);
        }
        match held.is_empty() {
            true => (held, vec![polygon]),
            false => (held, rest),
        }
    }
}

/// Points spread evenly over `triangles`.
fn sampled(triangles: &[[DVec3; 3]], unit: f64) -> Vec<DVec3> {
    let size = |[a, b, c]: &[DVec3; 3]| (b - a).cross(c - a).length() / 2.0;
    let area: f64 = triangles.iter().map(size).sum();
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
    let size = (hi - lo).max_element();
    let (unit, limit) = (size / 2.0, concavity * size);
    let closed = surface.closed().map(|(points, mut triangles)| {
        if part::volume(&points, triangles.iter().copied()) < 0.0 {
            triangles.iter_mut().for_each(|t| t.reverse());
        }
        Fewer::new(&points, &triangles, MOVED * limit)
    });
    let closed = closed.filter(|copy| !wrap::crosses(&copy.points, &copy.triangles));
    let (copy, near) = match closed {
        Some(copy) => (copy, None),
        None => {
            let near = Bvh::new(surface.placed().collect());
            let (points, triangles) = wrap::wrapped(&near, lo, hi);
            (Fewer::new(&points, &triangles, MOVED * limit), Some(near))
        }
    };
    let whole = Part::new(copy.points, &copy.triangles);
    let groups = merged(parts(whole, unit, limit), unit, limit);
    // A wrap stands off the surface, so a corner no farther from that may be outside it.
    let off = wrap::OFF * size;
    let inside = |p: DVec3| near.as_ref().is_none_or(|near| near.nearest(p, off) == off);
    let shares = shares(&groups, surface, copy.moved, 1e-6 * size, inside);
    // Cuts leave the same corner twice where they round differently.
    let single = |p: &DVec3| p.as_vec3().as_dvec3();
    let shares = shares.par_iter().map(|p| p.iter().map(single).collect());
    let hulls = shares.filter_map(|p: Vec<DVec3>| Hull::new(&p, most));
    hulls.collect()
}

/// A copy of a surface with fewer triangles.
struct Fewer {
    points: Vec<DVec3>,
    triangles: Vec<[u32; 3]>,
    /// How far it is from the surface, as meshopt measures it.
    moved: f64,
}

impl Fewer {
    /// `triangles` with fewer of them, moved by at most `error`.
    fn new(points: &[DVec3], triangles: &[[u32; 3]], error: f64) -> Self {
        let narrow: Vec<[f32; 3]> = points.iter().map(|p| p.as_vec3().to_array()).collect();
        let adapter = VertexDataAdapter::new(bytemuck::cast_slice(&narrow), 12, 0)
            .expect("points are 12 bytes");
        let mut moved = 0.0;
        let kept = meshopt::simplify(
            triangles.as_flattened(),
            &adapter,
            3 * TRIANGLES.min(triangles.len()),
            error as f32,
            SimplifyOptions::ErrorAbsolute,
            Some(&mut moved),
        );
        let (kept, named) = compact(kept.into_iter());
        Self {
            points: named.into_iter().map(|i| points[i as usize]).collect(),
            triangles: kept.as_chunks::<3>().0.to_vec(),
            moved: f64::from(moved),
        }
    }
}

/// For each of `groups`, the points its hull is that of in the end: those of `surface` in the
/// boxes of its parts, and corners of the boxes that are `inside`. The parts are of a copy within
/// `moved` of the surface. Rounding takes a point out of its hull by less than `rounding`.
fn shares(
    groups: &[Group],
    surface: &Surface,
    moved: f64,
    rounding: f64,
    inside: impl Fn(DVec3) -> bool + Sync,
) -> Vec<Vec<DVec3>> {
    let hulls: Vec<Reach> = groups.par_iter().map(|g| Reach::new(&g.hull)).collect();
    let points = surface.points();
    let held = groups.par_iter().zip(&hulls).map(|(group, hull)| {
        let fits = |p: DVec3| hull.beyond(p, moved.max(rounding)).is_none();
        let (mut share, mut slivers) = (Vec::new(), Vec::new());
        for part in group.parts.iter().map(|m| &m.part) {
            let holds = |p: DVec3| p.cmpge(part.lo).all() && p.cmple(part.hi).all();
            let fit = points.par_iter().map(|&p| holds(p) && fits(p));
            let fit: Vec<bool> = fit.collect();
            let kept = points.iter().zip(&fit).filter(|&(_, &fit)| fit);
            share.extend(kept.map(|(&p, _)| p));
            let within = Sides::of_box(part.lo, part.hi);
            let cut = surface.triangles.par_iter().filter_map(|t| {
                if t.iter().all(|&i| fit[i as usize]) {
                    return None;
                }
                let [a, b, c] = t.map(|i| points[i as usize]);
                let (low, high) = (a.min(b).min(c), a.max(b).max(c));
                let near = low.cmple(part.hi).all() && high.cmpge(part.lo).all();
                near.then(|| within.split(vec![a, b, c], 0.0).0)
            });
            let (held, off): (Vec<_>, Vec<_>) =
                cut.partition(|piece| piece.iter().all(|&p| fits(p)));
            share.extend(held.concat());
            share.extend(part.corners.iter().copied().filter(|&p| inside(p)));
            slivers.extend(off);
        }
        (share, slivers)
    });
    let (mut shares, slivers): (Vec<Vec<DVec3>>, Vec<Vec<_>>) = held.unzip();
    let made = shares.par_iter().filter_map(|p| Hull::new(p, usize::MAX));
    let made: Vec<Reach> = made.map(|hull| Reach::new(&hull)).collect();
    // Where the copy moved off it, a box holds slivers of what goes with the parts next to it.
    // They can be long, so each hull takes what is the least off it.
    let spread = slivers.into_par_iter().flatten().flat_map_iter(|piece| {
        // What only rounding has outside of a hull is no corner of it.
        let mut left = made.iter().fold(vec![piece], |left, hull| {
            let split = left
                .into_iter()
                .flat_map(|piece| hull.split(piece, rounding).1);
            split.collect()
        });
        let (mut spread, mut off) = (Vec::new(), rounding);
        while !left.is_empty() {
            for (g, hull) in hulls.iter().enumerate() {
                let split = left.into_iter().flat_map(|piece| {
                    let (held, rest) = hull.split(piece, off);
                    spread.push((g, held));
                    rest
                });
                left = split.collect();
            }
            off = moved.max(2.0 * off);
        }
        spread
    });
    for (g, piece) in spread.collect::<Vec<_>>() {
        shares[g].extend(piece);
    }
    shares
}

/// `whole` in parts within `limit`, but for those too thin to cut.
fn parts(whole: Part, unit: f64, limit: f64) -> Vec<Group> {
    let mut left = vec![Arc::new(whole)];
    let mut done = Vec::new();
    while !left.is_empty() {
        let next = left.par_iter().filter_map(|part| {
            let points: Vec<DVec3> = part.outer().collect();
            let group = Group {
                parts: vec![Arc::new(Measured::new(part, unit))],
                // One of a line has none, and nothing to collide with.
                hull: Hull::new(&points, usize::MAX)?,
            };
            if part.added <= limit && group.concavity(unit, limit).is_some() {
                return Some(Either::Left(group));
            }
            let plane = search::plane(part, unit);
            let halves = plane.and_then(|plane| part.cut(plane.axis, plane.at));
            Some(halves.map_or(Either::Left(group), Either::Right))
        });
        let (within, halves): (Vec<_>, Vec<_>) = next.partition_map(|part| part);
        done.extend(within);
        left = halves.into_iter().flatten().map(Arc::new).collect();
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
    let made = all.par_iter().filter_map(|&(a, b)| pair(&groups, a, b));
    let mut pairs: Vec<Pair> = made.collect();
    let by = |a: &Pair, b: &Pair| a.concavity.total_cmp(&b.concavity).then(a.of.cmp(&b.of));
    while let Some(k) = (0..pairs.len()).min_by(|&a, &b| by(&pairs[a], &pairs[b])) {
        let Pair { of, joined, .. } = pairs.swap_remove(k);
        pairs.retain(|p| !p.of.iter().any(|i| of.contains(i)));
        of.iter().for_each(|&i| groups[i] = None);
        let b = groups.len();
        groups.push(Some(joined));
        let made = (0..b).into_par_iter().filter_map(|a| pair(&groups, a, b));
        pairs.extend(made.collect::<Vec<_>>());
    }
    groups.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use orr_math::{DQuat, EulerRot};

    use super::*;
    use crate::collision::wide;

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

    fn joined(all: impl IntoIterator<Item = Surface>) -> Surface {
        let (mut points, mut triangles) = (Vec::new(), Vec::new());
        for one in all {
            let first = points.len() as u32;
            points.extend(one.points());
            triangles.extend(one.triangles.iter().map(|t| (t.map(|i| i + first), 0)));
        }
        Surface::new(&points, triangles.into_iter(), false)
    }

    fn square(lo: [f64; 2], hi: [f64; 2]) -> Surface {
        let middle = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
        prism(&[lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]], middle)
    }

    fn boxes(all: &[[DVec3; 2]]) -> Surface {
        joined(all.iter().map(|&[lo, hi]| {
            let mut one = square([lo.x, lo.y], [hi.x, hi.y]);
            let z = |p: &mut [f32; 3]| p[2] = if p[2] == 0.0 { lo.z } else { hi.z } as f32;
            one.points.iter_mut().for_each(z);
            one
        }))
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
        hulls.iter().any(|h| h.sides().out(p) <= 1e-6)
    }

    fn volume(hulls: &[Hull]) -> f64 {
        hulls.iter().map(|h| h.solid().mass).sum()
    }

    /// Whichever way its corner points, and inside out too, as an odd number of mirrors turns it.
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
        for side in 0..8 {
            let sign = |k: i32| if side >> k & 1 == 1 { -1.0 } else { 1.0 };
            let mirror = DVec3::new(sign(0), sign(1), sign(2));
            let points: Vec<DVec3> = l.points().iter().map(|&p| p * mirror).collect();
            let triangles = l.triangles.iter().map(|&t| (t, 0));
            let hulls = decompose(&Surface::new(&points, triangles, false), 0.025, 255);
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

    /// One of the part `solid`, whose box reaches `past` it along x.
    fn group(solid: &Surface, past: f64) -> Group {
        let mut part = Part::new(solid.points(), &solid.triangles);
        (part.lo, part.hi) = bounds(solid.points());
        part.hi.x += past;
        Group {
            hull: Hull::new(&solid.points(), usize::MAX).unwrap(),
            parts: vec![Arc::new(Measured::new(&Arc::new(part), 1.0))],
        }
    }

    #[test]
    fn all_of_a_surface_is_in_a_hull_next_to_it() {
        // Two boxes on the tip of a wedge. The surface has their underside a little lower, in the
        // box around the wedge.
        let (wedge, low) = ([[0.0, -1.0], [2.0, -1.0], [1.0, 0.0]], -0.05);
        let groups = [
            group(&prism(&wedge, [1.0, -0.5]), 0.0),
            group(&square([0.0, 0.0], [1.0, 1.0]), 0.0),
            group(&square([1.0, 0.0], [2.0, 1.0]), 0.0),
        ];
        let surface = square([0.0, low], [2.0, 1.0]);
        let shares = shares(&groups, &surface, 0.02, 1e-6, |_| false);
        for (group, share) in groups.iter().zip(&shares) {
            let sides = group.hull.sides();
            assert!(share.iter().all(|&p| sides.out(p) <= -2.0 * low));
        }
        let hulls: Vec<Hull> = shares.iter().filter_map(|p| Hull::new(p, 255)).collect();
        for x in 0..=20 {
            let p = DVec3::new(f64::from(x) / 10.0, low, 0.5);
            assert!(holds(&hulls, p), "{p} is in no hull");
        }
    }

    #[test]
    fn a_blade_does_not_reach_for_a_wall() {
        // The surface of the wall is in the box around the blade, and in line with that.
        let blade = prism(&[[0.0, -0.08], [0.8, 0.0], [0.0, 0.08]], [0.2, 0.0]);
        let wall = square([1.0, -1.0], [1.5, 1.0]);
        let groups = [group(&blade, 0.2), group(&wall, 0.0)];
        let surface = joined([blade, square([0.99, -1.0], [1.5, 1.0])]);
        let shares = shares(&groups, &surface, 0.02, 1e-6, |_| false);
        assert!(shares[0].iter().all(|p| p.x < 0.9), "{:?}", shares[0]);
    }

    #[test]
    fn rounding_adds_no_corners() {
        let mut l = prism(
            &[
                [0.0, 0.0],
                [2.0, 0.0],
                [2.0, 1.0],
                [1.0, 1.0],
                [1.0, 3.0],
                [0.0, 3.0],
            ],
            [0.5, 0.5],
        );
        let turn = DQuat::from_euler(EulerRot::XYZ, 0.3, 0.5, 0.7);
        for p in &mut l.points {
            *p = (turn * wide(*p)).as_vec3().to_array();
        }
        for hull in decompose(&l, 0.025, usize::MAX) {
            for (k, a) in hull.points.iter().enumerate() {
                let near = hull.points[..k].iter().find(|b| a.distance(**b) < 1e-5);
                assert_eq!(near, None, "next to {a}");
            }
        }
    }

    #[test]
    fn what_crosses_itself_is_wrapped() {
        let at = |lo: [f64; 3], hi: [f64; 3]| [DVec3::from(lo), DVec3::from(hi)];
        let both = [
            at([0.0, 0.0, 0.0], [3.0, 0.5, 1.0]),
            at([1.0, 0.02, 0.1], [1.5, 2.0, 0.9]),
        ];
        let hulls = decompose(&boxes(&both), 0.025, 255);
        assert_eq!(hulls.len(), 2);
        assert!(both.as_flattened().iter().all(|&p| holds(&hulls, p)));
        assert!(!holds(&hulls, DVec3::new(0.9, 0.6, 0.5)));
        // The sum of both is 2.292.
        assert!((volume(&hulls) - 2.1).abs() < 0.1);
    }

    /// A floor and a wall without thickness.
    #[test]
    fn what_does_not_close_is_wrapped() {
        let quads = [[0, 1, 2], [0, 2, 3], [0, 4, 1], [1, 4, 5]];
        let points = [[0.0; 3], [0.0, 0.0, 0.4], [2.0, 0.0, 0.4], [2.0, 0.0, 0.0]];
        let points = points.iter().chain(&[[0.0, 1.0, 0.0], [0.0, 1.0, 0.4]]);
        let points: Vec<DVec3> = points.map(|&p| p.into()).collect();
        let open = Surface::new(&points, quads.iter().map(|&t| (t, 0)), false);
        let hulls = decompose(&open, 0.025, 255);
        assert_eq!(hulls.len(), 2);
        assert!(points.iter().all(|&p| holds(&hulls, p)));
        // The corner a part may round off, by the concavity and both sides of the wrap.
        let corner = 2.0 * (0.025 + 2.0 * wrap::OFF);
        assert!(volume(&hulls) < corner * 1.0 * 0.4 / 2.0);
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
        // Triangles without extent along each axis close it.
        let whole = boxes(&[cube(0.0, 1.0)]);
        let (mut points, mut triangles) = (whole.points(), Vec::new());
        for &[a, b, c] in &whole.triangles {
            let m = points.len() as u32;
            points.push((points[b as usize] + points[c as usize]) / 2.0);
            triangles.extend([[a, b, m], [a, m, c], [b, c, m]]);
        }
        let split = Surface::new(&points, triangles.into_iter().map(|t| (t, 0)), false);
        assert!(!split.slivers.is_empty() && !crosses(&split));
    }

    #[test]
    fn a_cut_leaves_what_there_was() {
        let (points, triangles) = star().closed().unwrap();
        let mut parts = vec![Part::new(points, &triangles)];
        let all = parts[0].volume;
        // Through corners and between them.
        for (axis, at) in [(0, 0.8), (1, 0.0), (2, 0.5), (0, 0.1), (1, 0.3), (0, -0.7)] {
            let cut = |part: Part| match part.cut(axis, at) {
                Some(halves) => halves.into(),
                None => vec![part],
            };
            parts = parts.into_iter().flat_map(cut).collect();
            let sum: f64 = parts.iter().map(|p| p.volume).sum();
            assert!((sum - all).abs() < 1e-12, "{sum} of {all}");
            assert!(parts.iter().all(|p| p.volume > 0.0));
        }
        let middle = |p: &&Part| p.lo == DVec3::new(0.1, 0.3, 0.5) && p.hi.x < 1.0;
        let part = parts.iter().find(middle).unwrap();
        assert!(part.covers(0, true, DVec3::new(0.8, 0.4, 0.7)));
        assert!(!part.covers(0, true, DVec3::new(0.8, 0.43, 0.7)));
        assert!(part.corners.contains(&DVec3::new(0.1, 0.3, 0.5)));
    }
}
