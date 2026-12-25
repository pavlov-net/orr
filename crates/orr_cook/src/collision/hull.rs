//! Convex hulls by Quickhull: points join the farthest first, and `robust`'s exact predicates
//! decide what sees what, so a hull depends on its set of points alone.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use orr_math::DVec3;
use robust::{Coord, Coord3D, orient2d, orient3d};

use super::Solid;
use crate::assembly::dvec_cmp;
use crate::foliage::math::bounds;

/// The hull of a set of points.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Hull {
    /// Its corners, ascending by x, then y, then z.
    pub(crate) points: Vec<DVec3>,
    /// Its surface, counter-clockwise from outside; none for points of one plane.
    pub(crate) triangles: Vec<[DVec3; 3]>,
}

/// No point.
const NONE: u32 = u32::MAX;

/// A triangle of the hull so far.
struct Facet {
    corners: [u32; 3],
    /// The facet across each edge, from `corners[i]` to the next.
    across: [usize; 3],
    /// Its size is twice its area.
    normal: DVec3,
    /// The first of the points outside it that no earlier facet took.
    outside: u32,
    gone: bool,
}

/// The farthest point outside a facet, ordered by its distance.
#[derive(PartialEq)]
struct Farthest {
    distance: f64,
    point: u32,
    facet: usize,
}

impl Eq for Farthest {}

impl Ord for Farthest {
    fn cmp(&self, o: &Self) -> Ordering {
        let by = self.distance.total_cmp(&o.distance);
        by.then((self.point, self.facet).cmp(&(o.point, o.facet)))
    }
}

impl PartialOrd for Farthest {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// `p` without axis `k`.
pub(super) fn flat(p: DVec3, k: usize) -> Coord<f64> {
    Coord {
        x: p[(k + 1) % 3],
        y: p[(k + 2) % 3],
    }
}

/// Above 0 where `p` lies in front of the triangle `a`, `b`, `c`, the side it winds
/// counter-clockwise on, and 0 on its plane.
fn side(a: DVec3, b: DVec3, c: DVec3, p: DVec3) -> f64 {
    // A plane across an axis takes no exact sum.
    if (0..3).any(|k| a[k] == p[k] && b[k] == p[k] && c[k] == p[k]) {
        return 0.0;
    }
    let at = |p: DVec3| Coord3D {
        x: p.x,
        y: p.y,
        z: p.z,
    };
    -orient3d(at(a), at(b), at(c), at(p))
}

fn collinear(a: DVec3, b: DVec3, c: DVec3) -> bool {
    (0..3).all(|k| orient2d(flat(a, k), flat(b, k), flat(c, k)) == 0.0)
}

/// What the hull of points grows from.
enum Start {
    /// Four that no plane holds, by index, the last behind the triangle of the others.
    Corners([u32; 4]),
    /// All of them lie on the plane across this.
    Plane(DVec3),
}

/// `points` ascending by x, then y, then z, each once.
fn ordered(points: impl Iterator<Item = DVec3>) -> Vec<DVec3> {
    // Adding zero turns -0.0 into 0.0.
    let mut all: Vec<DVec3> = points.map(|p| p + DVec3::ZERO).collect();
    all.sort_unstable_by(|&a, &b| dvec_cmp(a, b));
    all.dedup();
    all
}

/// Where the hull of `all`, as [`ordered`] gives them, starts. `None` for points on one line.
fn start(all: &[DVec3]) -> Option<Start> {
    let far = |measure: &dyn Fn(DVec3) -> f64, held: &dyn Fn(DVec3) -> bool| {
        let most = |of: &mut dyn Iterator<Item = usize>| {
            let measured = of.map(|i| (measure(all[i]), i));
            Some(measured.max_by(|a, b| a.0.total_cmp(&b.0))?.1)
        };
        let first = most(&mut (0..all.len()))?;
        if held(all[first]) {
            return Some(first);
        }
        most(&mut (0..all.len()).filter(|&i| held(all[i])))
    };
    let a = *all.first()?;
    let b = far(&|p| p.distance_squared(a), &|p| p != a)?;
    let line = |p: DVec3| (all[b] - a).cross(p - a);
    let c = far(&|p| line(p).length_squared(), &|p| !collinear(a, all[b], p))?;
    let normal = line(all[c]);
    let from = |p| side(a, all[b], all[c], p);
    let Some(d) = far(&|p| normal.dot(p - a).abs(), &|p| from(p) != 0.0) else {
        return Some(Start::Plane(normal));
    };
    let corners = match from(all[d]) > 0.0 {
        true => [0, c, b, d],
        false => [0, b, c, d],
    };
    Some(Start::Corners(corners.map(|i| i as u32)))
}

impl Hull {
    /// The hull of `points`, or with more corners than `most` that of the `most` that reach
    /// farthest out. `None` for points on one line.
    pub(crate) fn new(points: &[DVec3], most: usize) -> Option<Self> {
        let all = ordered(points.iter().copied());
        Some(match start(&all)? {
            Start::Plane(normal) => Self::of_plane(&all, normal, most),
            Start::Corners(first) => {
                let mut hull = Growing::new(&all, first);
                hull.grow(most);
                hull.finish()
            }
        })
    }

    /// The volume of the hull of `points`.
    pub(crate) fn volume_of(points: impl Iterator<Item = DVec3>) -> f64 {
        let all = ordered(points);
        let Some(Start::Corners(first)) = start(&all) else {
            return 0.0;
        };
        let mut hull = Growing::new(&all, first);
        hull.grow(usize::MAX);
        hull.volume()
    }

    /// The hull of `points` on the plane across `normal`.
    fn of_plane(points: &[DVec3], normal: DVec3, most: usize) -> Self {
        let mut ring = outline(points, normal);
        // The corner whose loss takes the least of it goes first.
        while ring.len() > most.max(3) {
            let area = |i: usize| {
                let [a, b, c] = [i, i + 1, i + 2].map(|k| points[ring[k % ring.len()]]);
                (b - a).cross(c - a).length_squared()
            };
            let least = (0..ring.len()).min_by(|&a, &b| area(a).total_cmp(&area(b)));
            let at = (least.expect("corners") + 1) % ring.len();
            ring.remove(at);
        }
        ring.sort_unstable();
        Self {
            points: ring.into_iter().map(|i| points[i]).collect(),
            triangles: Vec::new(),
        }
    }

    /// What it holds.
    pub(crate) fn solid(&self) -> Solid {
        match self.triangles.is_empty() {
            true => Solid::of_surface(fan(&self.ring())),
            false => Solid::of_surface(self.triangles.iter().copied()),
        }
    }

    pub(crate) fn volume(&self) -> f64 {
        let o = self.points[0];
        let six = |[a, b, c]: &[DVec3; 3]| (a - o).dot((b - o).cross(c - o));
        self.triangles.iter().map(six).sum::<f64>() / 6.0
    }

    /// Its surface closed: that of points of one plane is both sides of them.
    pub(crate) fn closed(&self) -> Vec<[DVec3; 3]> {
        match self.triangles.is_empty() {
            true => {
                let ring = self.ring();
                fan(&ring)
                    .flat_map(|[a, b, c]| [[a, b, c], [a, c, b]])
                    .collect()
            }
            false => self.triangles.clone(),
        }
    }

    /// Points of one plane, around it.
    fn ring(&self) -> Vec<DVec3> {
        let p = &self.points;
        let ring = outline(p, (p[1] - p[0]).cross(p[2] - p[0]));
        ring.into_iter().map(|i| p[i]).collect()
    }

    pub(crate) fn sides(&self) -> Sides {
        if self.triangles.is_empty() {
            let ring = self.ring();
            let n: DVec3 = fan(&ring).map(|[a, b, c]| (b - a).cross(c - a)).sum();
            let n = n.normalize();
            let next = ring.iter().cycle().skip(1);
            let edges = ring.iter().zip(next).map(|(&a, &b)| ((b - a).cross(n), a));
            let all = edges.chain([(n, ring[0]), (-n, ring[0])]);
            return Sides(all.map(|(n, a)| plane(n, a)).collect());
        }
        // Rounding decides the normal of a sliver, which is left to the sides next to it.
        let side = |&[a, b, c]: &[DVec3; 3]| {
            let (u, v) = (b - a, c - a);
            let n = u.cross(v);
            let wide = n.length() > 1e-9 * u.length_squared().max(v.length_squared());
            wide.then(|| plane(n, a))
        };
        Sides(self.triangles.iter().filter_map(side).collect())
    }
}

/// The plane across `n` through `p`: its normal, and how far along that it is.
fn plane(n: DVec3, p: DVec3) -> (DVec3, f64) {
    let n = n.normalize();
    (n, n.dot(p))
}

/// The planes of the sides of a hull, which face out.
pub(crate) struct Sides(Vec<(DVec3, f64)>);

impl Sides {
    pub(crate) fn of_box(lo: DVec3, hi: DVec3) -> Self {
        let sides = |k: usize| [(DVec3::AXES[k], hi[k]), (-DVec3::AXES[k], -lo[k])];
        Self((0..3).flat_map(sides).collect())
    }

    /// The one side across `n` through `p`.
    pub(crate) fn of_plane(n: DVec3, p: DVec3) -> Self {
        Self(vec![plane(n, p)])
    }

    /// How far `p` is in front of the side it is the farthest in front of, below 0 inside the
    /// hull.
    pub(crate) fn out(&self, p: DVec3) -> f64 {
        let out = self.0.iter().map(|&(n, at)| n.dot(p) - at);
        // Of 0.0 and -0.0 `max` may give either, and adding zero gives 0.0.
        out.fold(f64::NEG_INFINITY, f64::max) + 0.0
    }

    /// Whether `p` is farther than `depth` behind every side.
    pub(crate) fn hold(&self, p: DVec3, depth: f64) -> bool {
        self.0.iter().all(|&(n, at)| at - n.dot(p) > depth)
    }

    /// What of the convex `polygon` is in front of no side by more than `off`, and the rest in
    /// pieces.
    pub(crate) fn split(&self, polygon: Vec<DVec3>, off: f64) -> (Vec<DVec3>, Vec<Vec<DVec3>>) {
        let (mut held, mut rest) = (polygon.clone(), Vec::new());
        for &(n, at) in &self.0 {
            let depth = |p: DVec3| at + off - n.dot(p);
            if held.iter().all(|&p| depth(p) >= 0.0) {
                continue;
            }
            let (mut behind, mut front) = (Vec::new(), Vec::new());
            for (k, &a) in held.iter().enumerate() {
                let b = held[(k + 1) % held.len()];
                if depth(a) >= 0.0 {
                    behind.push(a);
                }
                if depth(a) <= 0.0 {
                    front.push(a);
                }
                if depth(a) * depth(b) < 0.0 {
                    let c = a.lerp(b, depth(a) / (depth(a) - depth(b)));
                    // On the side itself, where rounding had it next to that.
                    let c = c + n * depth(c);
                    behind.push(c);
                    front.push(c);
                }
            }
            if behind.is_empty() {
                return (behind, vec![polygon]);
            }
            held = behind;
            rest.push(front);
        }
        (held, rest)
    }
}

/// The triangles of the convex polygon `ring`.
fn fan(ring: &[DVec3]) -> impl Iterator<Item = [DVec3; 3]> + Clone {
    ring[1..].windows(2).map(|w| [ring[0], w[0], w[1]])
}

/// The corners of the hull of `points` on the plane across `normal`, around it, by index.
fn outline(points: &[DVec3], normal: DVec3) -> Vec<usize> {
    let n = normal.abs();
    let axis = (0..3)
        .max_by(|&a, &b| n[a].total_cmp(&n[b]))
        .expect("three axes");
    ring(points, |&p| flat(p, axis))
}

/// The corners of the hull of `points` as `at` puts them on a plane, counter-clockwise, by index.
pub(super) fn ring<T>(points: &[T], at: impl Fn(&T) -> Coord<f64>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..points.len()).collect();
    let key = |i: usize| {
        let c = at(&points[i]);
        (c.x, c.y)
    };
    order.sort_by(|&a, &b| {
        let ((ax, ay), (bx, by)) = (key(a), key(b));
        ax.total_cmp(&bx).then(ay.total_cmp(&by))
    });
    order.dedup_by(|a, b| key(*a) == key(*b));
    if order.len() < 3 {
        return order;
    }
    let mut out: Vec<usize> = Vec::new();
    let half = |out: &mut Vec<usize>, i: usize, from: usize| {
        while let [.., a, b] = out[from..]
            && orient2d(at(&points[a]), at(&points[b]), at(&points[i])) <= 0.0
        {
            out.pop();
        }
        out.push(i);
    };
    order.iter().for_each(|&i| half(&mut out, i, 0));
    let from = out.len() - 1;
    let back = order.iter().rev().skip(1);
    back.for_each(|&i| half(&mut out, i, from));
    out.pop();
    out
}

/// A hull that takes the points outside it.
struct Growing<'a> {
    points: &'a [DVec3],
    facets: Vec<Facet>,
    farthest: BinaryHeap<Farthest>,
    /// Per point, how many facets it is a corner of.
    uses: Vec<u32>,
    corners: usize,
    /// How far rounding takes [`Growing::sees`]'s product at most.
    rounding: f64,
    /// The next point outside the same facet, of each point.
    after: Vec<u32>,
    /// The facet of the horizon that starts, and that ends, at each point.
    at_horizon: Vec<[usize; 2]>,
}

impl<'a> Growing<'a> {
    /// The tetrahedron `corners`, the last behind the triangle of the others.
    fn new(points: &'a [DVec3], [a, b, c, d]: [u32; 4]) -> Self {
        let (lo, hi) = bounds(points.iter().copied());
        let mut hull = Self {
            points,
            facets: Vec::with_capacity(4 * points.len()),
            farthest: BinaryHeap::new(),
            uses: vec![0; points.len()],
            corners: 0,
            // Each of the six products of the determinant is within the box around the points,
            // and rounds fewer than ten times.
            rounding: 64.0 * f64::EPSILON * (hi - lo).element_product(),
            after: vec![NONE; points.len()],
            at_horizon: vec![[0; 2]; points.len()],
        };
        hull.add([a, b, c], [2, 3, 1]);
        hull.add([a, c, d], [0, 3, 2]);
        hull.add([a, d, b], [1, 3, 0]);
        hull.add([b, d, c], [2, 1, 0]);
        hull.share(0..points.len() as u32, 0);
        hull
    }

    fn add(&mut self, corners: [u32; 3], across: [usize; 3]) {
        let [a, b, c] = corners.map(|i| self.points[i as usize]);
        for i in corners {
            self.corners += usize::from(self.uses[i as usize] == 0);
            self.uses[i as usize] += 1;
        }
        self.facets.push(Facet {
            corners,
            across,
            normal: (b - a).cross(c - a),
            outside: NONE,
            gone: false,
        });
    }

    /// Whether point `p` lies outside facet `f`.
    fn sees(&self, p: u32, f: usize) -> bool {
        let f = &self.facets[f];
        let p = self.points[p as usize];
        let by = f.normal.dot(p - self.points[f.corners[0] as usize]);
        if by.abs() > self.rounding {
            return by > 0.0;
        }
        let [a, b, c] = f.corners.map(|i| self.points[i as usize]);
        side(a, b, c, p) > 0.0
    }

    /// Gives each of `points` to the first facet from `from` on that it lies outside of.
    fn share(&mut self, points: impl IntoIterator<Item = u32>, from: usize) {
        for p in points {
            if let Some(f) = (from..self.facets.len()).find(|&f| self.sees(p, f)) {
                self.after[p as usize] = self.facets[f].outside;
                self.facets[f].outside = p;
            }
        }
        for facet in from..self.facets.len() {
            let f = &self.facets[facet];
            if f.outside == NONE {
                continue;
            }
            let a = self.points[f.corners[0] as usize];
            let normal = f.normal.normalize_or_zero();
            let held = self.outside(facet).map(|point| Farthest {
                distance: normal.dot(self.points[point as usize] - a),
                point,
                facet,
            });
            self.farthest.extend(held.max());
        }
    }

    /// The points outside facet `f`.
    fn outside(&self, f: usize) -> impl Iterator<Item = u32> {
        let some = |p: u32| (p != NONE).then_some(p);
        std::iter::successors(some(self.facets[f].outside), move |&p| {
            some(self.after[p as usize])
        })
    }

    /// Takes in point `p`, outside facet `f`.
    fn take(&mut self, p: u32, f: usize) {
        self.facets[f].gone = true;
        let mut seen = vec![f];
        // The edges between what `p` sees and what it doesn't, by where they start.
        let mut horizon: Vec<([u32; 2], usize)> = Vec::new();
        let mut at = 0;
        while let Some(&f) = seen.get(at) {
            at += 1;
            for k in 0..3 {
                let next = self.facets[f].across[k];
                if self.facets[next].gone {
                    continue;
                }
                if self.sees(p, next) {
                    self.facets[next].gone = true;
                    seen.push(next);
                } else {
                    let c = self.facets[f].corners;
                    horizon.push(([c[k], c[(k + 1) % 3]], next));
                }
            }
        }
        let mut left = Vec::new();
        for &f in &seen {
            // `p` is a corner of all that is new, and so outside none of it.
            left.extend(self.outside(f).filter(|&q| q != p));
            for i in self.facets[f].corners {
                self.uses[i as usize] -= 1;
                self.corners -= usize::from(self.uses[i as usize] == 0);
            }
        }
        left.sort_unstable();
        let first = self.facets.len();
        for (k, &([a, b], _)) in horizon.iter().enumerate() {
            self.at_horizon[a as usize][0] = first + k;
            self.at_horizon[b as usize][1] = first + k;
        }
        for (k, &([a, b], next)) in horizon.iter().enumerate() {
            self.add(
                [a, b, p],
                [
                    next,
                    self.at_horizon[b as usize][0],
                    self.at_horizon[a as usize][1],
                ],
            );
            let n = &mut self.facets[next];
            let edge = (0..3).find(|&e| n.corners[e] == b && n.corners[(e + 1) % 3] == a);
            n.across[edge.expect("neighbors share the edge")] = first + k;
        }
        self.share(left, first);
    }

    /// Takes in points until it has `most` corners, or none is outside.
    fn grow(&mut self, most: usize) {
        while let Some(Farthest { point, facet, .. }) = self.farthest.pop() {
            if self.corners >= most {
                break;
            }
            if !self.facets[facet].gone {
                self.take(point, facet);
            }
        }
    }

    /// What it holds.
    fn volume(&self) -> f64 {
        let o = self.points[0];
        let kept = self.facets.iter().filter(|f| !f.gone);
        kept.map(|f| f.normal.dot(self.points[f.corners[0] as usize] - o))
            .sum::<f64>()
            / 6.0
    }

    fn finish(self) -> Hull {
        // A point inside a flat side, or along an edge, is no corner: fewer than three planes
        // meet there.
        let mut planes: Vec<Vec<usize>> = vec![Vec::new(); self.points.len()];
        let kept: Vec<usize> = (0..self.facets.len())
            .filter(|&f| !self.facets[f].gone)
            .collect();
        for &f in &kept {
            for i in self.facets[f].corners {
                let held = &mut planes[i as usize];
                let on = |&g: &usize| {
                    let [a, b, c] = self.facets[g].corners.map(|i| self.points[i as usize]);
                    let here = self.facets[f].corners.map(|i| self.points[i as usize]);
                    here.iter().all(|&p| side(a, b, c, p) == 0.0)
                };
                if held.len() < 3 && !held.iter().any(on) {
                    held.push(f);
                }
            }
        }
        let corner = planes
            .iter()
            .zip(self.points)
            .filter(|(held, _)| held.len() == 3);
        let at = |i: u32| self.points[i as usize];
        Hull {
            points: corner.map(|(_, &p)| p).collect(),
            triangles: kept
                .iter()
                .map(|&f| self.facets[f].corners.map(at))
                .collect(),
        }
    }
}
