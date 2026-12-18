//! Simplification that keeps foliage's small features: the conservative edge contraction of
//! van Antwerpen et al., "Real-time Path Tracing of Massive Dynamic Foliage" (HPG 2026) §6.1,
//! as NVIDIA's `ommlod` simplifier builds it (vk_forest_ray_tracing,
//! `libs/ommlod/src/ommlod_simplifier.cpp`, Apache 2.0).
//!
//! One unconstrained quadric run records every collapse: per vertex, the vertex it moves to and
//! the error in meters. Following each vertex's chain to its root gives, per root, the error at
//! which the triangles that reach it collapse: the scale of the feature (a leaf, a needle) it
//! ends. Collapses above a margin of their root's feature scale are undone, so
//! simplification at any error washes out bumps but leaves separate leaves and twigs whole.
//!
//! The record comes from our own collapse run, not from NVIDIA's meshoptimizer fork: quadrics
//! on welded positions, collapses to an endpoint, border vertices moving only along the border,
//! and no collapse that flips a triangle. Each vertex of a seam (copies of one position) gets
//! its own record, moving to the copy across the collapsed edge, so seams stay closed.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rustc_hash::FxHashMap;

use orr_math::DVec3;

/// A vertex's collapse: the vertex it moves to (itself when it stays) and the error in meters.
#[derive(Copy, Clone, Debug)]
struct Collapse {
    target: u32,
    error: f32,
}

/// A mesh's collapse chains, pruned to the foliage margin, ready to simplify at any error.
pub(crate) struct Simplifier {
    remap: Vec<Collapse>,
    /// Per vertex, the first vertex at its position.
    weld: Vec<u32>,
}

impl Simplifier {
    /// The chains of `indices`, keeping collapses up to `margin` of their root's feature scale
    /// ([`FoliageSettings::margin`](super::FoliageSettings::margin)).
    pub(crate) fn new(positions: &[[f32; 3]], indices: &[u32], margin: f32) -> Self {
        let weld = weld(positions);
        let mut remap = record(positions, indices, &weld);
        let chains = Chains::resolve(&remap);
        let n = positions.len();
        // Per welded root: the error at which the triangles that reach it collapse.
        let mut scale = vec![0f32; n];
        for (v, c) in chains.depth.iter().zip(&remap).enumerate() {
            if *c.0 == 0 {
                let r = weld[v] as usize;
                scale[r] = scale[r].max(c.1.error);
            }
        }
        for t in indices.as_chunks::<3>().0 {
            let error = meet(*t, &chains, &remap, &weld).unwrap_or_else(|r| remap[r].error);
            for &c in t {
                let r = weld[chains.root[c as usize] as usize] as usize;
                scale[r] = scale[r].max(error);
            }
        }
        for v in 0..n {
            let r = weld[chains.root[v] as usize] as usize;
            if remap[v].error > scale[r] * margin {
                remap[v].target = v as u32;
            }
        }
        Self { remap, weld }
    }

    /// Per vertex, whether simplification keeps it at every error: its collapse is past the
    /// margin, or it ends its chain.
    pub(crate) fn kept(&self) -> impl Iterator<Item = bool> + '_ {
        self.remap
            .iter()
            .enumerate()
            .map(|(v, c)| c.target == v as u32)
    }

    /// Per triangle of `indices`, the mesh this was built from, the error in meters from which
    /// [`Self::simplify`] drops it; `f32::MAX` for one it keeps at every error.
    pub(crate) fn vanish(&self, indices: &[u32]) -> Vec<f32> {
        let chains = Chains::resolve(&self.remap);
        indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| meet(*t, &chains, &self.remap, &self.weld).unwrap_or(f32::MAX))
            .collect()
    }

    /// The triangles of `indices`, the mesh this was built from, left at `error` meters, each
    /// with the index of the source triangle it stands for.
    pub(crate) fn simplify(&self, indices: &[u32], error: f32) -> (Vec<u32>, Vec<u32>) {
        let n = self.remap.len();
        let mut to = vec![u32::MAX; n];
        let mut stack = Vec::new();
        for v in 0..n as u32 {
            if to[v as usize] != u32::MAX {
                continue;
            }
            let mut t = v;
            loop {
                let c = self.remap[t as usize];
                if c.target == t || c.error > error {
                    break;
                }
                stack.push(t);
                t = c.target;
                if to[t as usize] != u32::MAX {
                    t = to[t as usize];
                    break;
                }
            }
            to[v as usize] = t;
            for s in stack.drain(..) {
                to[s as usize] = t;
            }
        }
        let mut out = Vec::new();
        let mut source = Vec::new();
        for (i, t) in indices.as_chunks::<3>().0.iter().enumerate() {
            let c = [to[t[0] as usize], to[t[1] as usize], to[t[2] as usize]];
            let w = c.map(|v| self.weld[v as usize]);
            if w[0] != w[1] && w[0] != w[2] && w[1] != w[2] {
                out.extend_from_slice(&c);
                source.push(i as u32);
            }
        }
        (out, source)
    }
}

/// Per vertex, the first vertex at its exact position.
fn weld(positions: &[[f32; 3]]) -> Vec<u32> {
    let mut first = FxHashMap::default();
    positions
        .iter()
        .enumerate()
        .map(|(i, p)| *first.entry(p.map(f32::to_bits)).or_insert(i as u32))
        .collect()
}

/// Per vertex, its depth along its collapse chain and the root the chain ends at.
struct Chains {
    depth: Vec<u32>,
    root: Vec<u32>,
}

impl Chains {
    fn resolve(remap: &[Collapse]) -> Self {
        let n = remap.len();
        let mut depth = vec![u32::MAX; n];
        let mut root = vec![u32::MAX; n];
        let mut stack = Vec::new();
        for v in 0..n {
            let mut cur = v;
            while depth[cur] == u32::MAX {
                let next = remap[cur].target as usize;
                if next == cur {
                    depth[cur] = 0;
                    root[cur] = cur as u32;
                    break;
                }
                stack.push(cur);
                cur = next;
            }
            while let Some(s) = stack.pop() {
                let t = remap[s].target as usize;
                depth[s] = depth[t] + 1;
                root[s] = root[t];
            }
        }
        Self { depth, root }
    }
}

/// Walks a triangle's corners down their chains together until two share a position, giving
/// the error at which they do, or where they never do, the root the first corner ends at.
fn meet(mut c: [u32; 3], chains: &Chains, remap: &[Collapse], weld: &[u32]) -> Result<f32, usize> {
    let degenerate = |c: [u32; 3]| {
        let w = c.map(|v| weld[v as usize]);
        w[0] == w[1] || w[0] == w[2] || w[1] == w[2]
    };
    let mut depth = c.iter().map(|&v| chains.depth[v as usize]).max().unwrap();
    let mut e = [0f32; 3];
    while depth > 0 && !degenerate(c) {
        for k in 0..3 {
            let v = c[k] as usize;
            if chains.depth[v] == depth {
                e[k] = e[k].max(remap[v].error);
                c[k] = remap[v].target;
            }
        }
        depth -= 1;
    }
    if degenerate(c) {
        let w = c.map(|v| weld[v as usize]);
        let mut error = f32::MAX;
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            if w[a] == w[b] {
                error = error.min(e[a].max(e[b]));
            }
        }
        Ok(error)
    } else {
        Err(c[0] as usize)
    }
}

/// A symmetric quadric in plane form, area-weighted: `xᵀAx + 2bᵀx + c` over `w`.
#[derive(Copy, Clone, Default)]
struct Quadric {
    a: [f64; 6],
    b: DVec3,
    c: f64,
    w: f64,
}

impl Quadric {
    fn plane(n: DVec3, d: f64, w: f64) -> Self {
        let [x, y, z] = n.to_array();
        Self {
            a: [
                x * x * w,
                x * y * w,
                x * z * w,
                y * y * w,
                y * z * w,
                z * z * w,
            ],
            b: n * (d * w),
            c: d * d * w,
            w,
        }
    }

    fn add(&mut self, o: &Self) {
        for i in 0..6 {
            self.a[i] += o.a[i];
        }
        self.b += o.b;
        self.c += o.c;
        self.w += o.w;
    }

    /// Squared distance, meters².
    fn error(&self, p: DVec3) -> f64 {
        let [x, y, z] = p.to_array();
        let a = &self.a;
        let r = a[0] * x * x
            + 2.0 * a[1] * x * y
            + 2.0 * a[2] * x * z
            + a[3] * y * y
            + 2.0 * a[4] * y * z
            + a[5] * z * z
            + 2.0 * self.b.dot(p)
            + self.c;
        if self.w > 0.0 {
            (r / self.w).max(0.0)
        } else {
            0.0
        }
    }
}

/// Weight of a border edge's quadric against the area-weighted planes, as meshoptimizer's
/// `kBoundaryWeight`.
const BORDER_WEIGHT: f64 = 2.0;

#[derive(Copy, Clone, PartialEq)]
struct Candidate {
    cost: f64,
    from: u32,
    to: u32,
    stamp: u32,
}

impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost
            .total_cmp(&self.cost)
            .then(o.from.cmp(&self.from))
            .then(o.to.cmp(&self.to))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Runs collapses until no triangle is left, recording each vertex's.
fn record(positions: &[[f32; 3]], indices: &[u32], weld: &[u32]) -> Vec<Collapse> {
    let n = positions.len();
    let p = |v: u32| DVec3::from_array(positions[v as usize].map(f64::from));
    let mut corners: Vec<[u32; 3]> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    // `at[v]`: the welded vertex wedge `v` now stands at.
    let mut at: Vec<u32> = weld.to_vec();
    let mut wedges: Vec<Vec<u32>> = vec![Vec::new(); n];
    for v in 0..n as u32 {
        wedges[weld[v as usize] as usize].push(v);
    }
    let mut alive = vec![true; corners.len()];
    let mut tris: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut q = vec![Quadric::default(); n];
    for (t, c) in corners.iter().enumerate() {
        let w = c.map(|v| at[v as usize]);
        if w[0] == w[1] || w[0] == w[2] || w[1] == w[2] {
            alive[t] = false;
            continue;
        }
        for &v in &w {
            tris[v as usize].push(t as u32);
        }
        let (a, b, cc) = (p(w[0]), p(w[1]), p(w[2]));
        let nrm = (b - a).cross(cc - a);
        let len = nrm.length();
        if len > 0.0 {
            let un = nrm / len;
            let plane = Quadric::plane(un, -un.dot(a), len * 0.5);
            for &v in &w {
                q[v as usize].add(&plane);
            }
        }
    }
    // Border edges: a plane through the edge, perpendicular to its triangle.
    let mut edges: FxHashMap<(u32, u32), (u32, u32)> = FxHashMap::default();
    for (t, c) in corners.iter().enumerate() {
        if !alive[t] {
            continue;
        }
        let w = c.map(|v| at[v as usize]);
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            let e = edges.entry((a.min(b), a.max(b))).or_insert((0, t as u32));
            e.0 += 1;
        }
    }
    for (&(a, b), &(count, t)) in &edges {
        if count != 1 {
            continue;
        }
        let w = corners[t as usize].map(|v| at[v as usize]);
        let (pa, pb) = (p(a), p(b));
        let nrm = (p(w[1]) - p(w[0])).cross(p(w[2]) - p(w[0]));
        let edge = pb - pa;
        let len = edge.length();
        let side = edge.cross(nrm);
        let sl = side.length();
        if len > 0.0 && sl > 0.0 {
            let un = side / sl;
            let plane = Quadric::plane(un, -un.dot(pa), len * len * BORDER_WEIGHT);
            q[a as usize].add(&plane);
            q[b as usize].add(&plane);
        }
    }

    let mut remap: Vec<Collapse> = (0..n as u32)
        .map(|v| Collapse {
            target: v,
            error: 0.0,
        })
        .collect();
    let mut dead = vec![false; n];
    let mut stamp = vec![0u32; n];
    let mut heap = BinaryHeap::new();

    let tri_at =
        |t: u32, at: &[u32], corners: &[[u32; 3]]| corners[t as usize].map(|v| at[v as usize]);

    // Edge counts around `u`: for each neighbor, how many live triangles share the edge.
    let neighbors = |u: u32, tris: &[Vec<u32>], at: &[u32], corners: &[[u32; 3]]| {
        let mut m: FxHashMap<u32, u32> = FxHashMap::default();
        for &t in &tris[u as usize] {
            for v in tri_at(t, at, corners) {
                if v != u {
                    *m.entry(v).or_insert(0) += 1;
                }
            }
        }
        m
    };

    let push = |u: u32,
                heap: &mut BinaryHeap<Candidate>,
                tris: &[Vec<u32>],
                at: &[u32],
                corners: &[[u32; 3]],
                q: &[Quadric],
                stamp: &[u32]| {
        if tris[u as usize].is_empty() {
            return;
        }
        let m = neighbors(u, tris, at, corners);
        let border: Vec<u32> = m.iter().filter(|e| *e.1 == 1).map(|e| *e.0).collect();
        let complex = m.values().any(|&c| c > 2) || !(border.is_empty() || border.len() == 2);
        if complex {
            return;
        }
        for (&v, &shared) in &m {
            if !border.is_empty() && shared != 1 {
                continue;
            }
            let cost = q[u as usize].error(p(v)).sqrt();
            heap.push(Candidate {
                cost,
                from: u,
                to: v,
                stamp: stamp[u as usize],
            });
        }
    };

    for u in 0..n as u32 {
        if weld[u as usize] == u {
            push(u, &mut heap, &tris, &at, &corners, &q, &stamp);
        }
    }

    while let Some(c) = heap.pop() {
        let (u, v) = (c.from, c.to);
        if dead[u as usize] || dead[v as usize] || c.stamp != stamp[u as usize] {
            continue;
        }
        // The edge must still exist and no remaining triangle may flip.
        let mut shares = false;
        let mut flips = false;
        for &t in &tris[u as usize] {
            let w = tri_at(t, &at, &corners);
            if w.contains(&v) {
                shares = true;
                continue;
            }
            let k = w.iter().position(|&x| x == u).unwrap();
            let (a, b) = (p(w[(k + 1) % 3]), p(w[(k + 2) % 3]));
            let before = (a - p(u)).cross(b - p(u));
            let after = (a - p(v)).cross(b - p(v));
            if before.dot(after) <= 0.0 {
                flips = true;
                break;
            }
        }
        if !shares {
            continue;
        }
        if flips {
            stamp[u as usize] += 1;
            continue;
        }
        let error = c.cost as f32;
        // Each copy of `u` moves to the copy of `v` it shares a triangle with.
        for &a in &wedges[u as usize] {
            let mut target = v;
            for &t in &tris[u as usize] {
                let cs = corners[t as usize];
                if cs.contains(&a)
                    && let Some(&b) = cs.iter().find(|&&x| at[x as usize] == v)
                {
                    target = b;
                    break;
                }
            }
            remap[a as usize] = Collapse { target, error };
        }
        let moved = std::mem::take(&mut wedges[u as usize]);
        for &a in &moved {
            let target = remap[a as usize].target;
            for &t in &tris[u as usize] {
                for x in corners[t as usize].iter_mut() {
                    if *x == a {
                        *x = target;
                    }
                }
            }
            at[a as usize] = v;
        }
        for &t in &std::mem::take(&mut tris[u as usize]) {
            let w = tri_at(t, &at, &corners);
            if w[0] == w[1] || w[0] == w[2] || w[1] == w[2] {
                alive[t as usize] = false;
                for x in w {
                    tris[x as usize].retain(|&y| y != t);
                }
            } else {
                tris[v as usize].push(t);
            }
        }
        let qu = q[u as usize];
        q[v as usize].add(&qu);
        dead[u as usize] = true;
        let ring: Vec<u32> = neighbors(v, &tris, &at, &corners)
            .into_keys()
            .chain([v])
            .collect();
        for x in ring {
            stamp[x as usize] += 1;
            push(x, &mut heap, &tris, &at, &corners, &q, &stamp);
        }
    }
    remap
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat ground grid with small separate leaf quads above it.
    fn ground_and_leaves() -> (Vec<[f32; 3]>, Vec<u32>, usize) {
        let mut p = Vec::new();
        let mut i = Vec::new();
        let g = 20;
        for y in 0..=g {
            for x in 0..=g {
                p.push([x as f32, y as f32, 0.0]);
            }
        }
        for y in 0..g {
            for x in 0..g {
                let a = (y * (g + 1) + x) as u32;
                let b = a + 1;
                let c = a + (g + 1) as u32;
                let d = c + 1;
                i.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        let ground = i.len() / 3;
        for k in 0..10 {
            let o = p.len() as u32;
            let x = 1.0 + 1.7 * k as f32;
            p.extend_from_slice(&[
                [x, 5.0, 1.0],
                [x + 0.05, 5.0, 1.0],
                [x + 0.05, 5.1, 1.0],
                [x, 5.1, 1.0],
            ]);
            i.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
        }
        (p, i, ground)
    }

    #[test]
    fn flat_ground_simplifies_and_leaves_stay() {
        let (p, i, ground) = ground_and_leaves();
        let s = Simplifier::new(&p, &i, 0.03);
        // An error far above a leaf's size: the ground goes, every leaf stays whole.
        let (out, source) = s.simplify(&i, 0.5);
        let leaves = source.iter().filter(|&&t| t as usize >= ground).count();
        assert_eq!(leaves, 20);
        assert!(
            out.len() / 3 - leaves < ground / 10,
            "{} ground triangles left",
            out.len() / 3 - leaves
        );
    }

    #[test]
    fn vanishing_errors_count_the_triangles_left() {
        let (p, i, _) = ground_and_leaves();
        let s = Simplifier::new(&p, &i, 0.03);
        let vanish = s.vanish(&i);
        for error in [0.0, 0.01, 0.1, 0.3, 1.0, 5.0] {
            let left = vanish.iter().filter(|&&v| v > error).count();
            assert_eq!(left, s.simplify(&i, error).1.len(), "at {error} m");
        }
    }
}
