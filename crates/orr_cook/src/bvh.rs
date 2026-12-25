//! A tree of boxes over a triangle soup: every hit along a segment, with its barycentrics, and
//! the distance to the nearest triangle.

use orr_math::DVec3;

/// Triangles per leaf.
const LEAF: usize = 4;

struct Node {
    lo: DVec3,
    hi: DVec3,
    /// Leaf: first triangle in `order` and the count; internal: the first child (the second
    /// follows) and 0.
    first: u32,
    count: u32,
}

pub(crate) struct Bvh {
    tris: Vec<[DVec3; 3]>,
    order: Vec<u32>,
    nodes: Vec<Node>,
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
            tris,
            order: Vec::new(),
            nodes: Vec::new(),
        };
        let root = bvh.node(&order, 0);
        bvh.nodes.push(root);
        bvh.split(0, &mut order, 0);
        bvh.order = order;
        bvh
    }

    fn node(&self, order: &[u32], first: usize) -> Node {
        let mut n = Node {
            lo: DVec3::INFINITY,
            hi: DVec3::NEG_INFINITY,
            first: first as u32,
            count: order.len() as u32,
        };
        for p in order.iter().flat_map(|&t| self.tris[t as usize]) {
            n.lo = n.lo.min(p);
            n.hi = n.hi.max(p);
        }
        n
    }

    /// Splits leaf `n` at the median centroid of its longest axis.
    fn split(&mut self, n: usize, order: &mut [u32], first: usize) {
        if order.len() <= LEAF {
            return;
        }
        let axis = (self.nodes[n].hi - self.nodes[n].lo).max_position();
        let centroid = |t: u32| self.tris[t as usize].iter().map(|p| p[axis]).sum::<f64>();
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            centroid(a).total_cmp(&centroid(b)).then(a.cmp(&b))
        });
        let (left, right) = order.split_at_mut(mid);
        let child = self.nodes.len();
        let l = self.node(left, first);
        let r = self.node(right, first + mid);
        self.nodes.extend([l, r]);
        self.nodes[n].first = child as u32;
        self.nodes[n].count = 0;
        self.split(child, left, first);
        self.split(child + 1, right, first + mid);
    }

    /// The distance from `p` to the nearest triangle, or `within` where none is nearer.
    pub(crate) fn nearest(&self, p: DVec3, within: f64) -> f64 {
        self.closest(p, within)
            .map_or(within, |near| p.distance(near.point))
    }

    /// The point of a triangle that is the closest to `p`, where one is nearer than `within`.
    pub(crate) fn closest(&self, p: DVec3, within: f64) -> Option<Near> {
        let (mut best, mut closest) = (within * within, None);
        let far = |n: usize| {
            let node = &self.nodes[n];
            p.distance_squared(p.clamp(node.lo, node.hi))
        };
        let mut stack = Vec::with_capacity(32);
        stack.push((far(0), 0));
        while let Some((d, n)) = stack.pop() {
            if d >= best {
                continue;
            }
            let node = &self.nodes[n];
            if node.count == 0 {
                let [a, b] = [0, 1].map(|k| node.first as usize + k);
                let (a, b) = ((far(a), a), (far(b), b));
                // The nearer of them comes off first.
                let (near, far) = if a.0 < b.0 { (a, b) } else { (b, a) };
                stack.push(far);
                stack.push(near);
                continue;
            }
            for &t in &self.order[node.first as usize..(node.first + node.count) as usize] {
                let [a, b, c] = self.tris[t as usize];
                let weights = closest_on_triangle(p, [a, b, c]);
                let point = a * weights[0] + b * weights[1] + c * weights[2];
                if p.distance_squared(point) < best {
                    best = p.distance_squared(point);
                    closest = Some(Near {
                        triangle: t,
                        point,
                        weights,
                    });
                }
            }
        }
        closest
    }

    /// Calls `f` with every hit in `[0, t_max]` along the ray, in no order, until it returns
    /// true; returns whether it did.
    pub(crate) fn hits(
        &self,
        o: DVec3,
        dir: DVec3,
        t_max: f64,
        mut f: impl FnMut(Hit) -> bool,
    ) -> bool {
        if self.tris.is_empty() {
            return false;
        }
        let inv = dir.recip();
        let mut stack = Vec::with_capacity(32);
        stack.push(0);
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            if !box_hit(o, inv, node.lo, node.hi, t_max) {
                continue;
            }
            if node.count == 0 {
                stack.push(node.first as usize);
                stack.push(node.first as usize + 1);
                continue;
            }
            for &t in &self.order[node.first as usize..(node.first + node.count) as usize] {
                if let Some((d, b1, b2)) = hit(o, dir, &self.tris[t as usize])
                    && (0.0..=t_max).contains(&d)
                    && f(Hit {
                        triangle: t,
                        t: d,
                        b1,
                        b2,
                    })
                {
                    return true;
                }
            }
        }
        false
    }
}

/// Whether the ray enters the box before `t_max`.
pub(crate) fn box_hit(o: DVec3, inv: DVec3, lo: DVec3, hi: DVec3, t_max: f64) -> bool {
    let a = (lo - o) * inv;
    let b = (hi - o) * inv;
    let (near, far) = (a.min(b), a.max(b));
    // NaN from 0 × infinity (an origin on a slab plane) counts as inside that slab: `f64::max`
    // and `f64::min` leave it out.
    0.0_f64.max(near.x).max(near.y).max(near.z) <= t_max.min(far.x).min(far.y).min(far.z)
}

/// Distance and barycentrics of the ray's crossing of triangle `t`, from either side.
fn hit(o: DVec3, dir: DVec3, t: &[DVec3; 3]) -> Option<(f64, f64, f64)> {
    let e1 = t[1] - t[0];
    let e2 = t[2] - t[0];
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det == 0.0 {
        return None;
    }
    let s = o - t[0];
    let u = s.dot(p) / det;
    let q = s.cross(e1);
    let v = dir.dot(q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0).then(|| (e2.dot(q) / det, u, v))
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
