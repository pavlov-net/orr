//! Simplification that keeps foliage's small features: the conservative edge contraction of
//! van Antwerpen et al., "Real-time Path Tracing of Massive Dynamic Foliage" (HPG 2026) §6.1.
//!
//! One unconstrained run of the simplifier (`meshopt_simplifyWithRecord`, through NVIDIA's fork
//! in `meshoptimizer-nv-sys`) records the ordered contraction sequence: per vertex, the vertex it
//! moves to and the error in meters, and per vertex of a pruned component, the error it goes at.
//! Replaying that sequence finds each local feature collapse, a triangle collapsing to a line no
//! other live triangle shares, and records its error at the line's two vertices; a pruned
//! component is a feature that goes whole. Each vertex keeps the least such error, and the minima
//! propagate back along the contraction graph, so a vertex holds the scale of the smallest
//! feature it ends up in. At a target error the sequence is applied again, skipping any
//! contraction that does not stay the margin below either vertex's threshold (95% below by
//! default: within 5% of its squared error), and the skipped vertices stay: shallow bumps wash
//! out while leaves, needles and twigs stay whole at every target.
//!
//! The paper's text also floors the thresholds at the target. That frees every feature much
//! smaller than the target, and a tree of small leaves loses its crown, where the paper's result
//! (Fig. 6h) keeps isolated leaves and needles as distinct geometry. So nothing is floored here,
//! as nothing is in NVIDIA's sample (vk_forest_ray_tracing,
//! `libs/ommlod/src/ommlod_simplifier.cpp`, Apache 2.0).
//!
//! A position's copies (seam wedges) share one threshold, the least of theirs, so every wedge of
//! a seam takes the same decision, as the sample decides per welded position.

use orr_math::DVec3;
use rustc_hash::FxHashMap;

/// A vertex's collapse: the vertex it moves to (itself when it stays, [`GONE`] when its
/// component is pruned) and the error in meters.
#[derive(Copy, Clone, Debug)]
struct Collapse {
    target: u32,
    error: f32,
}

/// The target of a vertex whose component the run prunes.
const GONE: u32 = u32::MAX;

/// One record of the unconstrained run, in the order the run made them.
#[derive(Copy, Clone, Debug)]
struct Step {
    vertex: u32,
    /// The vertex it moves to; `None` where its component is pruned.
    target: Option<u32>,
    error: f32,
}

/// A mesh's contraction sequence without the contractions its feature thresholds skip, ready to
/// simplify at any error.
pub(crate) struct Simplifier {
    remap: Vec<Collapse>,
    /// Per vertex, the first vertex at its position.
    weld: Vec<u32>,
}

impl Simplifier {
    /// The sequence of `indices` over `positions`, whose contractions stay `margin` below the
    /// squared error at which a feature collapses
    /// ([`FoliageSettings::margin`](super::FoliageSettings::margin)).
    pub(crate) fn new(positions: &[[f32; 3]], indices: &[u32], margin: f32) -> Self {
        let weld = weld(positions);
        let steps = record(positions, indices);
        let n = positions.len();
        let mut remap: Vec<Collapse> = (0..n as u32)
            .map(|v| Collapse {
                target: v,
                error: 0.0,
            })
            .collect();
        let feature = features(positions, indices, &weld, &steps);
        // The share of a threshold a contraction's error may reach: what the margin leaves of it,
        // which counts quadric (squared) errors, on the linear errors the run records.
        let reach = (1.0 - margin).sqrt();
        for s in &steps {
            let at = |v: u32| feature[weld[v as usize] as usize];
            let least = s.target.map_or(f32::INFINITY, at).min(at(s.vertex));
            if least == f32::INFINITY || s.error <= reach * least {
                remap[s.vertex as usize] = Collapse {
                    target: s.target.unwrap_or(GONE),
                    error: s.error,
                };
            }
        }
        Self { remap, weld }
    }

    /// Per vertex, whether simplification keeps it at every error: its contraction is skipped, or
    /// it has none.
    pub(crate) fn kept(&self) -> impl Iterator<Item = bool> + '_ {
        (0..).zip(&self.remap).map(|(v, c)| c.target == v)
    }

    /// The sequence up to target `error`: per vertex, the vertex it moves to, itself where it
    /// stays.
    fn upto(&self, error: f32) -> Vec<u32> {
        (0..)
            .zip(&self.remap)
            .map(|(v, c)| if c.error <= error { c.target } else { v })
            .collect()
    }

    /// The triangles of `indices`, the mesh this was built from, left at `error` meters, each
    /// with the index of the source triangle it stands for.
    pub(crate) fn simplify(&self, indices: &[u32], error: f32) -> (Vec<u32>, Vec<u32>) {
        let to = ends(&self.upto(error));
        let mut out = Vec::new();
        let mut source = Vec::new();
        for (i, t) in indices.as_chunks::<3>().0.iter().enumerate() {
            let c = t.map(|v| to[v as usize]);
            if c.contains(&GONE) {
                continue;
            }
            if distinct(c, &self.weld) {
                out.extend_from_slice(&c);
                source.push(i as u32);
            }
        }
        (out, source)
    }

    /// The triangles of `indices` the sequence counts at `error`: those whose corners, walked down
    /// it in step, neither meet nor leave with a pruned component, as NVIDIA's schedule counts
    /// them (`ommlod_getSimplificationAtError`). [`Self::simplify`] keeps no more: chains walked to
    /// their ends can meet sooner.
    pub(crate) fn left(&self, indices: &[u32], error: f32) -> u32 {
        let to = self.upto(error);
        let depth = depths(&to);
        indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|t| !meets(**t, &depth, &to, &self.weld))
            .count() as u32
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

/// Per vertex of the sequence `to` (each vertex's target), the end of its chain: the vertex it
/// stays at, or [`GONE`].
fn ends(to: &[u32]) -> Vec<u32> {
    let mut end = vec![None; to.len()];
    let mut stack = Vec::new();
    for v in 0..to.len() as u32 {
        let mut cur = v;
        let last = loop {
            if let Some(e) = end[cur as usize] {
                break e;
            }
            let next = to[cur as usize];
            if next == cur || next == GONE {
                end[cur as usize] = Some(next);
                break next;
            }
            stack.push(cur);
            cur = next;
        };
        for s in stack.drain(..) {
            end[s as usize] = Some(last);
        }
    }
    end.into_iter()
        .map(|e| e.expect("every chain ends"))
        .collect()
}

/// Per vertex of the sequence `to`, its steps to the end of its chain, a pruned vertex's step
/// out of the mesh counting as one.
fn depths(to: &[u32]) -> Vec<u32> {
    let mut depth = vec![u32::MAX; to.len()];
    let mut stack = Vec::new();
    for v in 0..to.len() {
        let mut cur = v;
        while depth[cur] == u32::MAX {
            let next = to[cur];
            if next == cur as u32 {
                depth[cur] = 0;
                break;
            }
            if next == GONE {
                depth[cur] = 1;
                break;
            }
            stack.push(cur);
            cur = next as usize;
        }
        while let Some(s) = stack.pop() {
            depth[s] = depth[to[s] as usize] + 1;
        }
    }
    depth
}

/// Whether no two corners of triangle `t` share a position.
fn distinct(t: [u32; 3], weld: &[u32]) -> bool {
    let w = t.map(|v| weld[v as usize]);
    w[0] != w[1] && w[0] != w[2] && w[1] != w[2]
}

/// Whether a triangle's corners, walked down the sequence `to` together, come to share a
/// position or leave with a pruned component.
fn meets(mut c: [u32; 3], depth: &[u32], to: &[u32], weld: &[u32]) -> bool {
    let mut d = c.iter().map(|&v| depth[v as usize]).max().unwrap();
    while d > 0 && distinct(c, weld) {
        for v in &mut c {
            if depth[*v as usize] == d {
                *v = to[*v as usize];
                if *v == GONE {
                    return true;
                }
            }
        }
        d -= 1;
    }
    !distinct(c, weld)
}

/// Per welded position, by its first vertex, the least error at which a local feature it bounds
/// collapses as `steps` contract the triangles `indices` over `n` vertices, propagated back along
/// the contraction graph of positions; infinite where none does. A feature collapses where a
/// triangle degenerates to a line no other live triangle shares (or to a point). A component the
/// run prunes never gets there, so it takes the height of its last triangle, the distance that
/// would collapse it, and not the error it is pruned at: the component's radius, many times a
/// narrow leaf's width. Steps of one error apply together, as the run moves a position's wedges in
/// one collapse; such a batch can also prune a triangle one of its contractions moved, as the
/// run's prune and contraction errors are measured apart and can tie.
fn features(positions: &[[f32; 3]], indices: &[u32], weld: &[u32], steps: &[Step]) -> Vec<f32> {
    let n = positions.len();
    let mut tris: Vec<[u32; 3]> = indices.as_chunks::<3>().0.to_vec();
    let edge = |a: u32, b: u32| {
        let (a, b) = (weld[a as usize], weld[b as usize]);
        (a.min(b), a.max(b))
    };
    let mut edges: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    let mut alive: Vec<bool> = tris.iter().map(|&t| distinct(t, weld)).collect();
    let mut incident: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, t) in tris.iter().enumerate() {
        if alive[i] {
            for k in 0..3 {
                incident[t[k] as usize].push(i as u32);
                *edges.entry(edge(t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
    }
    let unlink = |edges: &mut FxHashMap<(u32, u32), u32>, t: [u32; 3]| {
        for k in 0..3 {
            if let Some(c) = edges.get_mut(&edge(t[k], t[(k + 1) % 3])) {
                *c -= 1;
            }
        }
    };
    let mut scale = vec![f32::INFINITY; n];
    let mut stamp = vec![u32::MAX; tris.len()];
    let mut touched = Vec::new();
    let mut start = 0;
    while start < steps.len() {
        let error = steps[start].error;
        let end = start
            + steps[start..]
                .iter()
                .take_while(|s| s.error == error)
                .count();
        let batch = start as u32;
        touched.clear();
        let mut pruned: Vec<u32> = steps[start..end]
            .iter()
            .filter(|s| s.target.is_none())
            .flat_map(|s| incident[s.vertex as usize].iter().copied())
            .filter(|&t| alive[t as usize])
            .collect();
        pruned.sort_unstable();
        pruned.dedup();
        let pruned: Vec<[u32; 3]> = pruned.iter().map(|&t| tris[t as usize]).collect();
        for (w, height) in last_heights(positions, weld, &pruned) {
            scale[w as usize] = scale[w as usize].min(height);
        }
        for s in &steps[start..end] {
            let v = s.vertex as usize;
            match s.target {
                None => {
                    for &t in &incident[v] {
                        let t = t as usize;
                        if alive[t] {
                            // A contraction of this batch unlinked it already, as it stood.
                            if stamp[t] != batch {
                                unlink(&mut edges, tris[t]);
                            }
                            alive[t] = false;
                        }
                    }
                }
                Some(to) => {
                    for t in std::mem::take(&mut incident[v]) {
                        let i = t as usize;
                        if !alive[i] {
                            continue;
                        }
                        if stamp[i] != batch {
                            stamp[i] = batch;
                            unlink(&mut edges, tris[i]);
                            touched.push(i);
                        }
                        for c in &mut tris[i] {
                            if *c == s.vertex {
                                *c = to;
                            }
                        }
                        incident[to as usize].push(t);
                    }
                }
            }
        }
        // Relink what stays a triangle first, so a line counts every live triangle along it.
        let mut collapsed = Vec::new();
        for &i in &touched {
            if !alive[i] {
                continue;
            }
            let t = tris[i];
            if distinct(t, weld) {
                for k in 0..3 {
                    *edges.entry(edge(t[k], t[(k + 1) % 3])).or_default() += 1;
                }
            } else {
                alive[i] = false;
                collapsed.push(t);
            }
        }
        for t in collapsed {
            let w = t.map(|v| weld[v as usize]);
            // The corners at the line's ends, or the point's.
            let ends: &[usize] = if w[0] != w[1] {
                &[0, 1]
            } else if w[0] != w[2] {
                &[0, 2]
            } else {
                &[0]
            };
            let shared = ends.len() == 2
                && edges
                    .get(&edge(t[ends[0]], t[ends[1]]))
                    .is_some_and(|&c| c > 0);
            if !shared {
                for &k in ends {
                    let w = w[k] as usize;
                    scale[w] = scale[w].min(error);
                }
            }
        }
        start = end;
    }
    for s in steps.iter().rev() {
        if let Some(t) = s.target {
            let v = weld[s.vertex as usize] as usize;
            scale[v] = scale[v].min(scale[weld[t as usize] as usize]);
        }
    }
    scale
}

/// Per welded position of the triangles `tris`, the greatest height of a triangle in its connected
/// component: the distance the last of them to collapse to a line would move.
fn last_heights(
    positions: &[[f32; 3]],
    weld: &[u32],
    tris: &[[u32; 3]],
) -> impl Iterator<Item = (u32, f32)> {
    let mut parent: FxHashMap<u32, u32> = FxHashMap::default();
    let root = |parent: &FxHashMap<u32, u32>, mut w: u32| {
        while let Some(&up) = parent.get(&w)
            && up != w
        {
            w = up;
        }
        w
    };
    for t in tris {
        let [a, b, c] = t.map(|v| weld[v as usize]);
        for w in [b, c] {
            let (from, to) = (root(&parent, w), root(&parent, a));
            parent.insert(from, to);
        }
    }
    let mut greatest: FxHashMap<u32, f32> = FxHashMap::default();
    for t in tris {
        let [a, b, c] = t.map(|v| DVec3::from(positions[v as usize].map(f64::from)));
        let base = a.distance(b).max(b.distance(c)).max(c.distance(a));
        let height = ((b - a).cross(c - a).length() / base) as f32;
        let g = greatest
            .entry(root(&parent, weld[t[0] as usize]))
            .or_default();
        *g = g.max(height);
    }
    let mut corners: Vec<u32> = tris.iter().flatten().map(|&v| weld[v as usize]).collect();
    corners.sort_unstable();
    corners.dedup();
    corners
        .into_iter()
        .map(move |w| (w, greatest[&root(&parent, w)]))
}

/// The fork's whole collapse run, to nothing as far as it goes, with small components pruned, in
/// the order it ran: per record, the vertex, the vertex it moves to and the error in meters.
fn record(positions: &[[f32; 3]], indices: &[u32]) -> Vec<Step> {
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
    records[..count]
        .iter()
        .map(|r| Step {
            vertex: r.v0,
            target: (r.v1 != u32::MAX).then_some(r.v1),
            error: r.error,
        })
        .collect()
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

    /// A leaf the run prunes has its width as its scale, not the radius it is pruned at: three of
    /// its positions have a vertex per triangle, which the run cannot move, so the triangle they
    /// span never collapses.
    #[test]
    fn a_pruned_leaf_has_its_width_as_its_scale() {
        let rim = 20;
        let (length, width) = (0.15, 0.025);
        let mut p: Vec<[f32; 3]> = (0..rim)
            .map(|k| {
                let a = std::f32::consts::TAU * k as f32 / rim as f32;
                [length / 2.0 * a.cos(), width / 2.0 * a.sin(), 0.0]
            })
            .collect();
        // Strips between the two sides, from tip to tip.
        let mut i = Vec::new();
        for k in 0..rim / 2 {
            let (a, b, c, d) = (k, k + 1, (rim - k) % rim, rim - k - 1);
            for t in [[a, b, d], [a, d, c]] {
                if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
                    i.extend(t);
                }
            }
        }
        for v in &mut i {
            if [0, 5, 15].contains(v) {
                p.push(p[*v as usize]);
                *v = p.len() as u32 - 1;
            }
        }
        let weld = weld(&p);
        let steps = record(&p, &i);
        assert!(steps.iter().any(|s| s.target.is_none()));
        let scale = features(&p, &i, &weld, &steps);
        let most = i
            .iter()
            .map(|&v| scale[weld[v as usize] as usize])
            .fold(0.0, f32::max);
        assert!(most <= width, "a scale of {most} m");
    }

    /// Flat ground simplifies at an error below a leaf's size, and leaves stay whole there and at
    /// targets far past the error they collapse at, as the paper's conservative contraction keeps
    /// isolated leaves distinct (Fig. 6h).
    #[test]
    fn leaves_stay_whole_where_flat_ground_simplifies() {
        let (p, i, ground) = ground_and_leaves();
        let collapse = record(&p, &i)
            .iter()
            .filter(|s| s.vertex >= 21 * 21)
            .map(|s| s.error)
            .fold(0f32, f32::max);
        assert!(collapse.is_finite() && collapse > 0.0, "{collapse}");
        let s = Simplifier::new(&p, &i, 0.95);
        for error in [0.01, collapse / 0.9, collapse * 10.0, collapse * 1000.0] {
            let (_, source) = s.simplify(&i, error);
            let leaves = source.iter().filter(|&&t| t as usize >= ground).count();
            assert_eq!(leaves, 20, "leaf triangles left at {error} m");
            let left = source.len() - leaves;
            assert!(
                left < ground / 10,
                "{left} ground triangles left at {error} m"
            );
        }
    }

    #[test]
    fn the_schedule_bounds_the_triangles_left() {
        let (p, i, _) = ground_and_leaves();
        let s = Simplifier::new(&p, &i, 0.95);
        for error in [0.0, 0.01, 0.1, 0.3, 1.0, 5.0] {
            let left = s.left(&i, error) as usize;
            let kept = s.simplify(&i, error).1.len();
            assert!(kept <= left, "{kept} kept at {error} m, {left} counted");
        }
    }
}
