//! A CPU ray tracer over a triangle soup for the card bake: every hit along a segment, with its
//! barycentrics, so the caller filters by group and opacity.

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
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            if !box_hit(o, inv, node.lo, node.hi, t_max) {
                continue;
            }
            if node.count == 0 {
                stack.extend([node.first as usize, node.first as usize + 1]);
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
fn box_hit(o: DVec3, inv: DVec3, lo: DVec3, hi: DVec3, t_max: f64) -> bool {
    let a = (lo - o) * inv;
    let b = (hi - o) * inv;
    // NaN from 0 × infinity (an origin on a slab plane) counts as inside that slab.
    let near = a.min(b).to_array().into_iter().filter(|v| !v.is_nan());
    let far = a.max(b).to_array().into_iter().filter(|v| !v.is_nan());
    near.fold(0.0, f64::max) <= far.fold(t_max, f64::min)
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
