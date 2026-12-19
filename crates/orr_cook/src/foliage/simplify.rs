//! Simplification that keeps foliage's small features: the conservative edge contraction of
//! van Antwerpen et al., "Real-time Path Tracing of Massive Dynamic Foliage" (HPG 2026) §6.1,
//! as NVIDIA's `ommlod` simplifier builds it (vk_forest_ray_tracing,
//! `libs/ommlod/src/ommlod_simplifier.cpp`, Apache 2.0).
//!
//! One unconstrained run of the fork's simplifier (`meshopt_simplifyWithRecord`, through
//! `meshoptimizer-nv-sys`) records every collapse: per vertex, the vertex it moves to and the
//! error in meters, and per vertex of a pruned component, the error it goes at. Following each
//! vertex's chain to its root gives, per root, the error at which the triangles that reach it
//! collapse: the scale of the feature (a leaf, a needle) it ends. Collapses above a margin of
//! their root's feature scale are undone, so simplification at any error washes out bumps but
//! leaves separate leaves and twigs whole.

use rustc_hash::FxHashMap;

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
        let mut remap = record(positions, indices);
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
    /// its corners meet walking their chains in step, as NVIDIA's schedule finds it; `f32::MAX`
    /// for one they never meet. [`Self::simplify`] keeps no more triangles at any error than this
    /// counts: chains walked by error can meet sooner.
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

/// The fork's whole collapse run, to nothing as far as it goes, with small components pruned:
/// per vertex, the vertex it moves to and the error in meters. A pruned vertex stays, at the
/// error its component goes at, which is its feature's scale.
fn record(positions: &[[f32; 3]], indices: &[u32]) -> Vec<Collapse> {
    use meshoptimizer_nv_sys as m;
    let n = positions.len();
    let mut unused = vec![0u32; indices.len()];
    let mut records = vec![
        m::meshopt_EdgeCollapseRecord {
            v0: 0,
            v1: 0,
            error: 0.0,
        };
        n
    ];
    let mut count = 0;
    // SAFETY: the buffers hold `indices.len()` indices and `n` records; positions are `n` rows
    // of three floats.
    unsafe {
        m::meshopt_nv_simplifyWithRecord(
            unused.as_mut_ptr(),
            indices.as_ptr(),
            indices.len(),
            positions.as_ptr().cast(),
            n,
            size_of::<[f32; 3]>(),
            0,
            f32::MAX,
            m::meshopt_SimplifyErrorAbsolute | m::meshopt_SimplifyPrune,
            std::ptr::null_mut(),
            records.as_mut_ptr(),
            records.len(),
            &raw mut count,
        );
    }
    let mut remap: Vec<Collapse> = (0..n as u32)
        .map(|v| Collapse {
            target: v,
            error: 0.0,
        })
        .collect();
    for r in &records[..count] {
        remap[r.v0 as usize] = Collapse {
            target: if r.v1 == u32::MAX { r.v0 } else { r.v1 },
            error: r.error,
        };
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
    fn vanishing_errors_bound_the_triangles_left() {
        let (p, i, _) = ground_and_leaves();
        let s = Simplifier::new(&p, &i, 0.03);
        let vanish = s.vanish(&i);
        for error in [0.0, 0.01, 0.1, 0.3, 1.0, 5.0] {
            let left = vanish.iter().filter(|&&v| v > error).count();
            let kept = s.simplify(&i, error).1.len();
            assert!(kept <= left, "{kept} kept at {error} m, {left} counted");
        }
    }
}
