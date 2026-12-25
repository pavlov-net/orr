//! Minimum thickness of subsurface clusters.
//!
//! Each triangle of a subsurface cluster casts rays along its reversed face normal, from its
//! centroid and from the points halfway between the centroid and each corner, against the
//! opaque geometry drawn with the cluster: the cluster itself and every opaque cluster of the
//! same stage (part or merged) whose `self_error <= e < parent_error` at the cluster's own
//! `self_error` e. Dielectric and presence layers stop no subsurface walk. The smallest hit
//! distance, rounded down to f16, is the cluster's `min_thickness`; f16 infinity when no ray
//! hits.

use crate::bvh::{self, Boxes, LEAF, Quad, Ray, halves};
use crate::foliage::math::bounds;
use crate::par::prelude::*;
use crate::simd::{self, Simd, dispatch, simd};
use fearless_simd::f64x4;
use fearless_simd::prelude::*;
use orr_math::DVec3;

use super::{ClusterData, Grid, SectionData, f16_down};
use orr_pack::mesh::{Cluster, SurfaceClass};

/// Sets `min_thickness` on the clusters of subsurface sections.
pub(super) fn assign(clusters: Vec<&mut ClusterData>, grid: &Grid, sections: &[SectionData]) {
    let _z = crate::profile::zone!("dag.thickness");
    let subsurface = |c: &ClusterData| sections[usize::from(c.record.section)].subsurface;
    if !clusters.iter().any(|c| subsurface(c)) {
        return;
    }
    let scene = Scene::new(&clusters, grid);
    let values: Vec<Option<u16>> = clusters
        .par_iter()
        .enumerate()
        .map(|(i, c)| subsurface(c).then(|| scene.cluster_thickness(i)))
        .collect();
    for (c, v) in clusters.into_iter().zip(values) {
        if let Some(v) = v {
            c.record.min_thickness = v;
        }
    }
}

/// Which clusters a query sees.
#[derive(Copy, Clone)]
struct Cut {
    error: f32,
    merged: bool,
}

#[derive(Copy, Clone)]
struct Errors {
    self_error: f32,
    parent_error: f32,
    merged: bool,
    layer: bool,
}

impl Errors {
    fn of(r: &Cluster) -> Self {
        Self {
            self_error: r.self_error,
            parent_error: r.parent_error,
            merged: r.flags & Cluster::MERGED != 0,
            layer: r.class() != Some(SurfaceClass::Opaque),
        }
    }

    fn drawn_at(self, cut: Cut) -> bool {
        self.merged == cut.merged && self.self_error <= cut.error && cut.error < self.parent_error
    }
}

#[derive(Copy, Clone)]
struct Child {
    at: bvh::Child,
    /// Smallest `self_error` and largest `parent_error` in it.
    self_min: f32,
    parent_max: f32,
    /// Bit 0: holds part-stage triangles; bit 1: merged-stage triangles.
    stages: u8,
}

impl Child {
    /// Whether it may hold a triangle drawn at `cut`.
    fn seen_at(&self, cut: Cut) -> bool {
        self.stages & (1 << u8::from(cut.merged)) != 0
            && self.self_min <= cut.error
            && self.parent_max > cut.error
    }
}

struct Node {
    boxes: Boxes,
    children: [Child; 2],
}

struct Scene {
    /// Corners per triangle, cluster by cluster.
    tris: Vec<[DVec3; 3]>,
    /// Cluster per triangle.
    cluster_of: Vec<u32>,
    /// Each cluster's first triangle, then the triangle count.
    first: Vec<usize>,
    errors: Vec<Errors>,
    root: Option<Child>,
    nodes: Vec<Node>,
    /// The triangles of each leaf, `u32::MAX` past the last. Their corners stay in `tris`, as every
    /// triangle of the mesh is here at once.
    leaves: Vec<[u32; LEAF]>,
    /// Hits closer than this are the surface itself.
    t_min: f64,
}

impl Scene {
    fn new(clusters: &[&mut ClusterData], grid: &Grid) -> Self {
        let step = grid.step();
        let mut first = vec![0];
        let mut cluster_of = Vec::new();
        for (ci, c) in clusters.iter().enumerate() {
            cluster_of.extend(std::iter::repeat_n(ci as u32, c.tris.len() / 3));
            first.push(cluster_of.len());
        }
        let mut tris = vec![[DVec3::ZERO; 3]; cluster_of.len()];
        let mut rest = tris.as_mut_slice();
        let mut slots = Vec::with_capacity(clusters.len());
        for c in clusters {
            let (head, tail) = rest.split_at_mut(c.tris.len() / 3);
            slots.push(head);
            rest = tail;
        }
        clusters.par_iter().zip(slots).for_each(|(c, out)| {
            let corner = |i: u8| {
                let l = c.local[usize::from(i)];
                DVec3::from_array(
                    [0, 1, 2].map(|a| (f64::from(c.record.anchor[a]) + f64::from(l[a])) * step),
                )
            };
            for (o, t) in out.iter_mut().zip(c.tris.as_chunks::<3>().0) {
                *o = t.map(corner);
            }
        });
        let mut s = Self {
            tris,
            cluster_of,
            first,
            errors: clusters.iter().map(|c| Errors::of(&c.record)).collect(),
            root: None,
            nodes: Vec::new(),
            leaves: Vec::new(),
            t_min: step / 8.0,
        };
        let mut order: Vec<u32> = (0..s.tris.len() as u32)
            .filter(|&t| !s.errors[s.cluster_of[t as usize] as usize].layer)
            .collect();
        if !order.is_empty() {
            s.root = Some(s.build(&mut order).0);
        }
        s
    }

    /// The tree over `order`, and its box.
    fn build(&mut self, order: &mut [u32]) -> (Child, (DVec3, DVec3)) {
        let bounds = bounds(order.iter().flat_map(|&t| self.tris[t as usize]));
        if order.len() > LEAF {
            let (left, right) = halves(&self.tris, order, bounds);
            let ((a, a_box), (b, b_box)) = (self.build(left), self.build(right));
            self.nodes.push(Node {
                boxes: Boxes::new([a_box, b_box]),
                children: [a, b],
            });
            let node = Child {
                at: bvh::Child::Node(self.nodes.len() as u32 - 1),
                self_min: a.self_min.min(b.self_min),
                parent_max: a.parent_max.max(b.parent_max),
                stages: a.stages | b.stages,
            };
            return (node, bounds);
        }
        let mut leaf = Child {
            at: bvh::Child::Leaf(self.leaves.len() as u32),
            self_min: f32::INFINITY,
            parent_max: f32::NEG_INFINITY,
            stages: 0,
        };
        let mut tris = [u32::MAX; LEAF];
        tris[..order.len()].copy_from_slice(order);
        self.leaves.push(tris);
        for &t in &*order {
            let e = self.errors[self.cluster_of[t as usize] as usize];
            leaf.self_min = leaf.self_min.min(e.self_error);
            leaf.parent_max = leaf.parent_max.max(e.parent_error);
            leaf.stages |= 1 << u8::from(e.merged);
        }
        (leaf, bounds)
    }

    fn cluster_thickness(&self, cluster: usize) -> u16 {
        let span = self.errors[cluster];
        let cut = Cut {
            error: span.self_error,
            merged: span.merged,
        };
        // A cluster outside its own cut (equal errors) or the tree still sees itself.
        let tris = &self.tris[self.first[cluster]..self.first[cluster + 1]];
        let own: Vec<Quad> = if !span.drawn_at(cut) || span.layer {
            let order: Vec<u32> = (0..tris.len() as u32).collect();
            order.chunks(LEAF).map(|o| Quad::of(tris, o)).collect()
        } else {
            Vec::new()
        };
        let mut best = f64::INFINITY;
        let mut stack = Vec::new();
        for t in tris {
            let n = (t[1] - t[0]).cross(t[2] - t[0]);
            if n.length_squared() == 0.0 {
                continue;
            }
            let dir = -n.normalize();
            let c = (t[0] + t[1] + t[2]) / 3.0;
            for o in [c, (c + t[0]) / 2.0, (c + t[1]) / 2.0, (c + t[2]) / 2.0] {
                let ray = Ray::new(o, dir);
                best = dispatch!(simd::level(), s => {
                    cast(s, self, &own, &ray, cut, best, &mut stack)
                });
            }
        }
        if best.is_finite() {
            f16_down(best as f32)
        } else {
            half::f16::INFINITY.to_bits()
        }
    }
}

/// The nearest hit closer than `best` among the triangles `scene` draws at `cut` and those of
/// `own`.
#[simd]
fn cast<S: Simd>(
    s: S,
    scene: &Scene,
    own: &[Quad],
    ray: &Ray,
    cut: Cut,
    mut best: f64,
    stack: &mut Vec<(f64, Child)>,
) -> f64 {
    for quad in own {
        for d in distances(s, quad, ray, scene.t_min) {
            best = best.min(d);
        }
    }
    stack.extend(scene.root.filter(|r| r.seen_at(cut)).map(|r| (0.0, r)));
    while let Some((entered, child)) = stack.pop() {
        if entered > best {
            continue;
        }
        let node = match child.at {
            bvh::Child::Node(n) => &scene.nodes[n as usize],
            bvh::Child::Leaf(l) => {
                let leaf = &scene.leaves[l as usize];
                let quad = Quad::of(&scene.tris, leaf);
                let hits = distances(s, &quad, ray, scene.t_min);
                for (d, &t) in hits.into_iter().zip(leaf) {
                    if d < best && scene.errors[scene.cluster_of[t as usize] as usize].drawn_at(cut)
                    {
                        best = d;
                    }
                }
                continue;
            }
        };
        let [a, b] = node.boxes.entered(s, ray, best);
        let (a, b) = ((a, node.children[0]), (b, node.children[1]));
        // The nearer of them comes off first.
        for (entered, child) in if a.0 < b.0 { [b, a] } else { [a, b] } {
            if entered < f64::INFINITY && child.seen_at(cut) {
                stack.push((entered, child));
            }
        }
    }
    best
}

/// Distances past `t_min` along the ray to the triangles of `quad` from either side, edges
/// included; infinity where it hits none.
#[inline(always)]
fn distances<S: Simd>(s: S, quad: &Quad, ray: &Ray, t_min: f64) -> [f64; 4] {
    const EDGE: f64 = 1e-9;
    let c = quad.crossings(s, ray);
    let [e1, e2] = c.edges.map(SimdFloat::sqrt);
    let hit = c.det.abs().simd_ge(e1 * 1e-12 * e2)
        & c.b1.simd_ge(-EDGE)
        & c.b2.simd_ge(-EDGE)
        & (c.b1 + c.b2).simd_le(1.0 + EDGE)
        & c.t.simd_gt(t_min);
    hit.select(c.t, f64x4::splat(s, f64::INFINITY)).into()
}
