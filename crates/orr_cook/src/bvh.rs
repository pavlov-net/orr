//! A tree of boxes over a triangle soup: every hit along a segment, with its barycentrics, and
//! the distance to the nearest triangle.

use fearless_simd::prelude::*;
use fearless_simd::{f64x2, f64x4, mask64x4};
use orr_math::DVec3;

use crate::foliage::math::bounds;
use crate::simd::vec3::{Vec3x4, add, cross, dot, scaled, splat, sub};
use crate::simd::{self, Simd, dispatch, simd};

/// Triangles per leaf.
pub(crate) const LEAF: usize = 4;

/// Two boxes.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Boxes {
    /// Per axis, the least coordinate of each.
    lo: [[f64; 2]; 3],
    hi: [[f64; 2]; 3],
}

impl Boxes {
    pub(crate) fn new(boxes: [(DVec3, DVec3); 2]) -> Self {
        Self {
            lo: [0, 1, 2].map(|a| boxes.map(|b| b.0[a])),
            hi: [0, 1, 2].map(|a| boxes.map(|b| b.1[a])),
        }
    }

    /// Where the ray enters each box, or infinity for one it does not enter before `t_max`.
    #[inline(always)]
    pub(crate) fn entered<S: Simd>(&self, s: S, ray: &Ray, t_max: f64) -> [f64; 2] {
        let mut enter = f64x2::splat(s, 0.0);
        let mut exit = f64x2::splat(s, t_max);
        for a in 0..3 {
            let at = |plane: &[f64; 2]| (f64x2::from_slice(s, plane) - ray.o[a]) * ray.inv[a];
            let (near, far) = if ray.inv[a] < 0.0 {
                (at(&self.hi[a]), at(&self.lo[a]))
            } else {
                (at(&self.lo[a]), at(&self.hi[a]))
            };
            // NaN from 0 × infinity (an origin on a slab plane) counts as inside that slab.
            enter = near.simd_gt(enter).select(near, enter);
            exit = far.simd_lt(exit).select(far, exit);
        }
        let missed = f64x2::splat(s, f64::INFINITY);
        enter.simd_le(exit).select(enter, missed).into()
    }

    /// The squared distance from `p` to each box.
    #[inline(always)]
    fn apart<S: Simd>(&self, s: S, p: DVec3) -> [f64; 2] {
        let mut sum = f64x2::splat(s, 0.0);
        for a in 0..3 {
            let (lo, hi) = (
                f64x2::from_slice(s, &self.lo[a]),
                f64x2::from_slice(s, &self.hi[a]),
            );
            let v = f64x2::splat(s, p[a]);
            let held = v.simd_lt(lo).select(lo, v.simd_gt(hi).select(hi, v));
            let d = v - held;
            sum += d * d;
        }
        sum.into()
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct Ray {
    o: DVec3,
    dir: DVec3,
    inv: DVec3,
}

impl Ray {
    pub(crate) fn new(o: DVec3, dir: DVec3) -> Self {
        Self {
            o,
            dir,
            inv: dir.recip(),
        }
    }
}

/// Up to four triangles, whose corners are NaN where there are fewer: a ray crosses none of those,
/// and no point is near one.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Quad([[[f64; 4]; 3]; 3]);

/// Where a ray's line crosses the planes of four triangles.
pub(crate) struct Crossings<S: Simd> {
    pub(crate) t: f64x4<S>,
    /// The barycentrics of corners 1 and 2.
    pub(crate) b1: f64x4<S>,
    pub(crate) b2: f64x4<S>,
    /// The triple product of the ray's direction and the edges from corner 0, and the squared
    /// lengths of the edges.
    pub(crate) det: f64x4<S>,
    pub(crate) edges: [f64x4<S>; 2],
}

impl Quad {
    /// The triangles of `tris` that `order` names, up to [`LEAF`] or a number `tris` lacks.
    #[inline(always)]
    pub(crate) fn of(tris: &[[DVec3; 3]], order: &[u32]) -> Self {
        let mut quad = [[[f64::NAN; LEAF]; 3]; 3];
        for (i, &t) in order.iter().enumerate() {
            let Some(tri) = tris.get(t as usize) else {
                break;
            };
            for (k, p) in tri.iter().enumerate() {
                (quad[k][0][i], quad[k][1][i], quad[k][2][i]) = (p.x, p.y, p.z);
            }
        }
        Self(quad)
    }

    #[inline(always)]
    fn corners<S: Simd>(&self, s: S) -> [Vec3x4<S>; 3] {
        let corner = |[x, y, z]: &[[f64; 4]; 3]| {
            [
                f64x4::from_slice(s, x),
                f64x4::from_slice(s, y),
                f64x4::from_slice(s, z),
            ]
        };
        let [a, b, c] = &self.0;
        [corner(a), corner(b), corner(c)]
    }

    #[inline(always)]
    pub(crate) fn crossings<S: Simd>(&self, s: S, ray: &Ray) -> Crossings<S> {
        let [a, b, c] = self.corners(s);
        let (e1, e2) = (sub(b, a), sub(c, a));
        let dir = splat(s, ray.dir);
        let p = cross(dir, e2);
        let det = dot(e1, p);
        let from = sub(splat(s, ray.o), a);
        let q = cross(from, e1);
        Crossings {
            t: dot(e2, q) / det,
            b1: dot(from, p) / det,
            b2: dot(dir, q) / det,
            det,
            edges: [dot(e1, e1), dot(e2, e2)],
        }
    }

    /// Per triangle, the barycentrics of its point nearest `q` ([`closest_on_triangle`]), that
    /// point and its squared distance.
    #[inline(always)]
    pub(crate) fn closest<S: Simd>(&self, s: S, q: DVec3) -> Closest {
        let q = splat(s, q);
        let [a, b, c] = self.corners(s);
        let zero = f64x4::splat(s, 0.0);
        let one = f64x4::splat(s, 1.0);
        let (ab, ac, aq) = (sub(b, a), sub(c, a), sub(q, a));
        let (d1, d2) = (dot(ab, aq), dot(ac, aq));
        let bq = sub(q, b);
        let (d3, d4) = (dot(ab, bq), dot(ac, bq));
        let cq = sub(q, c);
        let (d5, d6) = (dot(ab, cq), dot(ac, cq));
        let (va, vb, vc) = (d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2);
        // The regions in the reverse of the order in which the scalar tests them, so that the
        // first that holds is the last to write.
        let sum = va + vb + vc;
        let (v, w) = (vb / sum, vc / sum);
        let mut out = [one - v - w, v, w];
        let mut region = |inside: mask64x4<S>, weights: Vec3x4<S>| {
            for (o, w) in out.iter_mut().zip(weights) {
                *o = inside.select(w, *o);
            }
        };
        let (e, f) = (d4 - d3, d5 - d6);
        let w = e / (e + f);
        region(
            va.simd_le(0.0) & e.simd_ge(0.0) & f.simd_ge(0.0),
            [zero, one - w, w],
        );
        let w = d2 / (d2 - d6);
        region(
            vb.simd_le(0.0) & d2.simd_ge(0.0) & d6.simd_le(0.0),
            [one - w, zero, w],
        );
        region(d6.simd_ge(0.0) & d5.simd_le(d6), [zero, zero, one]);
        let v = d1 / (d1 - d3);
        region(
            vc.simd_le(0.0) & d1.simd_ge(0.0) & d3.simd_le(0.0),
            [one - v, v, zero],
        );
        region(d3.simd_ge(0.0) & d4.simd_le(d3), [zero, one, zero]);
        region(d1.simd_le(0.0) & d2.simd_le(0.0), [one, zero, zero]);
        let point = add(add(scaled(a, out[0]), scaled(b, out[1])), scaled(c, out[2]));
        let off = sub(point, q);
        Closest {
            weights: out.map(Into::into),
            points: point.map(Into::into),
            apart: dot(off, off).into(),
        }
    }
}

/// [`Quad::closest`]'s, per triangle.
pub(crate) struct Closest {
    weights: [[f64; 4]; 3],
    points: [[f64; 4]; 3],
    pub(crate) apart: [f64; 4],
}

impl Closest {
    pub(crate) fn weights(&self, i: usize) -> [f64; 3] {
        self.weights.map(|w| w[i])
    }

    pub(crate) fn point(&self, i: usize) -> DVec3 {
        DVec3::from(self.points.map(|p| p[i]))
    }
}

/// What a node holds: another node, or a leaf.
#[derive(Copy, Clone, Debug)]
pub(crate) enum Child {
    Node(u32),
    Leaf(u32),
}

struct Node {
    boxes: Boxes,
    children: [Child; 2],
}

struct Leaf {
    tris: Quad,
    /// The triangles' numbers.
    ids: [u32; LEAF],
}

pub(crate) struct Bvh {
    root: Option<Child>,
    nodes: Vec<Node>,
    leaves: Vec<Leaf>,
}

/// A ray's hit: the triangle, the distance and the barycentrics of corners 1 and 2.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Hit {
    pub(crate) triangle: u32,
    pub(crate) t: f64,
    pub(crate) b1: f64,
    pub(crate) b2: f64,
}

/// The point of a triangle nearest to another.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Near {
    pub(crate) triangle: u32,
    pub(crate) point: DVec3,
    /// The point's barycentrics in the triangle.
    pub(crate) weights: [f64; 3],
}

impl Bvh {
    pub(crate) fn new(tris: Vec<[DVec3; 3]>) -> Self {
        let mut order: Vec<u32> = (0..tris.len() as u32).collect();
        let mut bvh = Self {
            root: None,
            nodes: Vec::new(),
            leaves: Vec::new(),
        };
        if !order.is_empty() {
            bvh.root = Some(bvh.build(&tris, &mut order).0);
        }
        bvh
    }

    /// The tree over `order`, and its box.
    fn build(&mut self, tris: &[[DVec3; 3]], order: &mut [u32]) -> (Child, (DVec3, DVec3)) {
        let bounds = bounds(order.iter().flat_map(|&t| tris[t as usize]));
        if order.len() <= LEAF {
            let mut ids = [0; LEAF];
            ids[..order.len()].copy_from_slice(order);
            self.leaves.push(Leaf {
                tris: Quad::of(tris, order),
                ids,
            });
            return (Child::Leaf(self.leaves.len() as u32 - 1), bounds);
        }
        let (left, right) = halves(tris, order, bounds);
        let (left, right) = (self.build(tris, left), self.build(tris, right));
        self.nodes.push(Node {
            boxes: Boxes::new([left.1, right.1]),
            children: [left.0, right.0],
        });
        (Child::Node(self.nodes.len() as u32 - 1), bounds)
    }

    /// The distance from `p` to the nearest triangle, or `within` where none is nearer.
    pub(crate) fn nearest(&self, p: DVec3, within: f64) -> f64 {
        self.closest(p, within)
            .map_or(within, |near| p.distance(near.point))
    }

    /// The point of a triangle that is the closest to `p`, where one is nearer than `within`.
    pub(crate) fn closest(&self, p: DVec3, within: f64) -> Option<Near> {
        dispatch!(simd::level(), s => closest(s, self, p, within))
    }

    /// Calls `f` with every hit in `[0, t_max]` along the ray, in no order.
    pub(crate) fn hits(&self, o: DVec3, dir: DVec3, t_max: f64, mut f: impl FnMut(Hit)) {
        let ray = Ray::new(o, dir);
        dispatch!(simd::level(), s => hits(s, self, &ray, t_max, &mut f));
    }
}

/// The triangles of `order`, within a box, on either side of the median centroid of its longest
/// axis.
pub(crate) fn halves<'a>(
    tris: &[[DVec3; 3]],
    order: &'a mut [u32],
    (lo, hi): (DVec3, DVec3),
) -> (&'a mut [u32], &'a mut [u32]) {
    let axis = (hi - lo).max_position();
    let centroid = |t: u32| tris[t as usize].iter().map(|p| p[axis]).sum::<f64>();
    let mid = order.len() / 2;
    order.select_nth_unstable_by(mid, |&a, &b| {
        centroid(a).total_cmp(&centroid(b)).then(a.cmp(&b))
    });
    order.split_at_mut(mid)
}

#[simd]
fn closest<S: Simd>(s: S, bvh: &Bvh, p: DVec3, within: f64) -> Option<Near> {
    let (mut best, mut closest) = (within * within, None);
    let mut stack = Vec::with_capacity(32);
    stack.extend(bvh.root.map(|c| (0.0, c)));
    while let Some((d, child)) = stack.pop() {
        if d >= best {
            continue;
        }
        match child {
            Child::Node(n) => {
                let node = &bvh.nodes[n as usize];
                let [a, b] = node.boxes.apart(s, p);
                let (a, b) = ((a, node.children[0]), (b, node.children[1]));
                // The nearer of them comes off first.
                stack.extend(if a.0 < b.0 { [b, a] } else { [a, b] });
            }
            Child::Leaf(l) => {
                let leaf = &bvh.leaves[l as usize];
                let near = leaf.tris.closest(s, p);
                for i in 0..LEAF {
                    if near.apart[i] < best {
                        best = near.apart[i];
                        closest = Some(Near {
                            triangle: leaf.ids[i],
                            point: near.point(i),
                            weights: near.weights(i),
                        });
                    }
                }
            }
        }
    }
    closest
}

#[simd]
fn hits<S: Simd>(s: S, bvh: &Bvh, ray: &Ray, t_max: f64, f: &mut impl FnMut(Hit)) {
    let mut stack = Vec::with_capacity(32);
    stack.extend(bvh.root);
    while let Some(child) = stack.pop() {
        match child {
            Child::Node(n) => {
                let node = &bvh.nodes[n as usize];
                let entered = node.boxes.entered(s, ray, t_max);
                for (t, child) in entered.into_iter().zip(node.children) {
                    if t < f64::INFINITY {
                        stack.push(child);
                    }
                }
            }
            Child::Leaf(l) => {
                let leaf = &bvh.leaves[l as usize];
                let c = leaf.tris.crossings(s, ray);
                let inside = c.b1.simd_ge(0.0) & c.b2.simd_ge(0.0) & (c.b1 + c.b2).simd_le(1.0);
                // A triangle edge on has no barycentrics, and is not inside.
                let hit = inside & c.t.simd_ge(0.0) & c.t.simd_le(t_max);
                if !hit.any_true() {
                    continue;
                }
                let hit = hit.to_bitmask();
                let [t, b1, b2]: [[f64; 4]; 3] = [c.t.into(), c.b1.into(), c.b2.into()];
                for i in (0..LEAF).filter(|i| hit >> i & 1 != 0) {
                    f(Hit {
                        triangle: leaf.ids[i],
                        t: t[i],
                        b1: b1[i],
                        b2: b2[i],
                    });
                }
            }
        }
    }
}

/// Barycentrics of the point of triangle `p` nearest `q` (Ericson, Real-Time Collision
/// Detection, 5.1.5).
pub(crate) fn closest_on_triangle(q: DVec3, p: [DVec3; 3]) -> [f64; 3] {
    let [a, b, c] = p;
    let (ab, ac, aq) = (b - a, c - a, q - a);
    let (d1, d2) = (ab.dot(aq), ac.dot(aq));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bq = q - b;
    let (d3, d4) = (ab.dot(bq), ac.dot(bq));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let cq = q - c;
    let (d5, d6) = (ab.dot(cq), ac.dot(cq));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let (v, w) = (vb / (va + vb + vc), vc / (va + vb + vc));
    [1.0 - v - w, v, w]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Triangles on a coarse grid, where corners, edges and box planes coincide.
    fn soup(n: usize) -> Vec<[DVec3; 3]> {
        let mut state = 1u64;
        let mut coordinate = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 60) as f64 - 8.0) / 4.0
        };
        let mut point = || DVec3::new(coordinate(), coordinate(), coordinate());
        (0..n)
            .map(|_| {
                let at = point();
                [at, at + point(), at + point()]
            })
            .collect()
    }

    #[test]
    fn the_closest_point_is_the_closest_of_every_triangle() {
        for n in [1, 3, 4, 5, 200] {
            let tris = soup(n);
            let bvh = Bvh::new(tris.clone());
            for [q, _, _] in soup(100) {
                let q = q * 1.3;
                let points = tris.iter().map(|t| {
                    let w = closest_on_triangle(q, *t);
                    q.distance_squared(t[0] * w[0] + t[1] * w[1] + t[2] * w[2])
                });
                let want = points.fold(f64::INFINITY, f64::min);
                for level in simd::levels() {
                    let near = dispatch!(level, s => closest(s, &bvh, q, 100.0));
                    let near = near.expect("a triangle is near");
                    assert_eq!(q.distance_squared(near.point), want, "{level:?}");
                    let corners = tris[near.triangle as usize];
                    assert_eq!(near.weights, closest_on_triangle(q, corners), "{level:?}");
                }
                assert!(bvh.closest(q, 0.0).is_none());
            }
        }
        assert!(Bvh::new(Vec::new()).closest(DVec3::ZERO, 1.0).is_none());
    }

    /// Rays along the axes lie in the planes of the grid's boxes, which count as inside them.
    #[test]
    fn a_ray_hits_every_triangle_it_crosses() {
        let tris = soup(200);
        let bvh = Bvh::new(tris.clone());
        let mut found = 0;
        for (i, [o, a, b]) in soup(400).into_iter().enumerate() {
            let dir = match i % 4 {
                3 => (a + b).normalize_or(DVec3::X),
                axis => DVec3::AXES[axis],
            };
            // The crossing where the signed volumes of the ray with every edge agree.
            let crossed = |t: &[DVec3; 3]| {
                let side = |a: DVec3, b: DVec3| (a - o).cross(b - o).dot(dir);
                let sides = [side(t[0], t[1]), side(t[1], t[2]), side(t[2], t[0])];
                let n = (t[1] - t[0]).cross(t[2] - t[0]);
                let at = (t[0] - o).dot(n) / n.dot(dir);
                let inside = sides.iter().all(|&s| s > 1e-9) || sides.iter().all(|&s| s < -1e-9);
                (inside && (1e-9..2.0).contains(&at)).then_some(at)
            };
            let mut found_at = simd::levels().into_iter().map(|level| {
                let mut found = Vec::new();
                let ray = Ray::new(o, dir);
                let mut hit = |h: Hit| found.push((h.triangle as usize, h.t));
                dispatch!(level, s => hits(s, &bvh, &ray, 2.0, &mut hit));
                found
            });
            let hits = found_at.next().expect("a level");
            assert!(found_at.all(|h| h == hits), "{o} {dir}");
            for (t, at) in tris
                .iter()
                .enumerate()
                .filter_map(|(i, t)| Some((i, crossed(t)?)))
            {
                let hit = hits.iter().find(|h| h.0 == t);
                assert!(
                    hit.is_some_and(|h| (h.1 - at).abs() < 1e-9),
                    "{o} {dir}: {t}"
                );
                found += 1;
            }
        }
        assert!(found > 100, "{found}");
    }
}
