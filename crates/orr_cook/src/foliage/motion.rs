//! How a foliage model's parts move in the wind and when they stop: per-joint amplitudes as
//! NVIDIA's sample makes them (`plant_lod_bone_fit.cpp`, `computeBoneAnimationParams`), the greedy
//! schedule that merges joints into their parents by the motion each merge loses (ommlod's
//! `ommlod_skeleton.cpp`), and the refit of a merged skeleton's amplitudes so that each part keeps
//! its motion as nearly as the survivors can carry it (`fitLodBoneAnimationFromElements`).
//! vk_forest_ray_tracing, Apache 2.0.

use orr_math::{DAffine3, DVec3};
use orr_pack::skeleton::NO_PARENT;

/// A joint's wind amplitudes, radians: the lean and the sway at full wind influence, and the sway
/// that stays as the wind dies.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct Amplitudes {
    pub(crate) lean: f64,
    pub(crate) sway: f64,
    pub(crate) sway_still: f64,
}

impl Amplitudes {
    /// The angle the merge schedule takes a joint to swing at wind influence `wind`.
    fn angle(&self, wind: f64) -> f64 {
        (self.lean + self.sway) * wind + self.sway_still
    }
}

/// The wind influence the schedule is made for: the sample's, at its loose bound of normal wind
/// (`getDefaultWindInfluence`, 0.4 over 0.4 + 2).
pub(crate) const WIND_INFLUENCE: f64 = 0.4 / 2.4;

/// How stiff a model's twigs and leaves are, 0 to 1: a stiffness halves the amplitude at most.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Rigidity {
    pub(crate) branch: f64,
    pub(crate) leaf: f64,
}

/// Per joint of a skeleton with `parents` (parents first), its depth and whether it ends a chain.
pub(crate) fn shape(parents: &[u16]) -> (Vec<u32>, Vec<bool>) {
    let mut depth = vec![0u32; parents.len()];
    let mut leaf = vec![true; parents.len()];
    for (j, &p) in parents.iter().enumerate() {
        if p != NO_PARENT {
            depth[j] = depth[usize::from(p)] + 1;
            leaf[usize::from(p)] = false;
        }
    }
    (depth, leaf)
}

/// Per joint of a skeleton with `parents` (parents first), its amplitudes by its depth and
/// whether it ends a chain, as the sample sets them.
pub(crate) fn amplitudes(parents: &[u16], rigidity: Rigidity) -> Vec<Amplitudes> {
    let (depth, leaf) = shape(parents);
    let deepest = depth.iter().copied().max().unwrap_or(0);
    (0..parents.len())
        .map(|j| {
            let relative = if deepest == 0 {
                1.0
            } else {
                f64::from(depth[j]) / f64::from(deepest)
            };
            let (most, lean) = if depth[j] == 0 {
                (0.04, 0.04)
            } else if leaf[j] {
                (0.15, 0.12)
            } else {
                (0.06 + relative * 0.04, 0.05 + relative * 0.04)
            };
            let stiff = if leaf[j] {
                rigidity.leaf
            } else {
                rigidity.branch
            };
            let most = most * (1.0 - stiff * 0.5);
            let still = if leaf[j] {
                most * 0.15
            } else if depth[j] > 0 {
                most * 0.05
            } else {
                0.0
            };
            Amplitudes {
                lean,
                sway: most - still,
                sway_still: still,
            }
        })
        .collect()
}

/// Something a joint moves rigidly: a part, or a copy of source geometry, by its rest bounds
/// in its own space, which `placement` takes to skeleton space (identity for a part).
#[derive(Copy, Clone, Debug)]
pub(crate) struct Element {
    pub(crate) joint: u16,
    pub(crate) lo: DVec3,
    pub(crate) hi: DVec3,
    placement: DAffine3,
    /// Its own space from skeleton space.
    inverse: DAffine3,
}

impl Element {
    /// A part with these bounds in skeleton space.
    pub(crate) fn part(joint: u16, lo: DVec3, hi: DVec3) -> Self {
        Self::placed(joint, lo, hi, DAffine3::IDENTITY)
    }

    /// Bounds `lo`, `hi` in a space `placement` takes to skeleton space.
    pub(crate) fn placed(joint: u16, lo: DVec3, hi: DVec3, placement: DAffine3) -> Self {
        Self {
            joint,
            lo,
            hi,
            placement,
            inverse: placement.inverse(),
        }
    }

    /// The distance from `pivot` to the corner of its box farthest from it, axis by axis in
    /// its own space, as `computeLinearizedBoneArc`.
    fn reach(&self, pivot: DVec3) -> f64 {
        let local = self.inverse.transform_point3(pivot);
        let corner = DVec3::select(
            (local - self.lo).abs().cmpgt((local - self.hi).abs()),
            self.lo,
            self.hi,
        );
        self.placement.transform_point3(corner).distance(pivot)
    }
}

/// One merge: `joint` freezes to the joint it merges into, losing up to `arc` meters of its
/// elements' motion; `element_joints` joints still move elements after it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Step {
    pub(crate) arc: f64,
    pub(crate) joint: u16,
    pub(crate) element_joints: u32,
}

/// The merges in order, and the arc the whole skeleton traces once every joint is frozen to its
/// root: `f64::MAX` where no root moves an element.
#[derive(Clone, Debug)]
pub(crate) struct Schedule {
    pub(crate) steps: Vec<Step>,
    pub(crate) element_joints: u32,
    pub(crate) frozen_arc: f64,
}

/// The joint per joint that it moves with after the first `merges` steps of `s`: itself, or the
/// nearest ancestor not merged yet.
pub(crate) fn survivors(parents: &[u16], s: &Schedule, merges: usize) -> Vec<u16> {
    let mut merged = vec![false; parents.len()];
    for step in &s.steps[..merges] {
        merged[usize::from(step.joint)] = true;
    }
    let mut out: Vec<u16> = (0..parents.len() as u16).collect();
    for j in 0..parents.len() {
        if merged[j] {
            // Parents come first, so the parent's survivor is final.
            out[j] = out[usize::from(parents[j])];
        }
    }
    out
}

/// The greedy merge schedule of a skeleton with `parents` and joint `pivots` (skeleton space, at
/// rest) moving `elements`, at wind influence `wind`. Each step merges the joint whose elements
/// lose the least motion by freezing to the joint it would merge into: the arc of a chain of
/// joints is the sum over its joints of the farthest element corner from the joint's pivot times
/// the joint's angle.
pub(crate) fn schedule(
    parents: &[u16],
    pivots: &[DVec3],
    elements: &[Element],
    amplitudes: &[Amplitudes],
    wind: f64,
) -> Schedule {
    let n = parents.len();
    let mut own: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (e, el) in elements.iter().enumerate() {
        own[usize::from(el.joint)].push(e);
    }
    let angle: Vec<f64> = amplitudes.iter().map(|a| a.angle(wind)).collect();
    // The arc `child`'s elements lose when every joint from `child` up to `ancestor` (not
    // included; NO_PARENT for the whole chain) stops.
    let arc = |child: usize, ancestor: u16| {
        let mut total = 0.0;
        let mut b = child as u16;
        while b != ancestor {
            let pivot = pivots[usize::from(b)];
            let far = own[child]
                .iter()
                .map(|&e| elements[e].reach(pivot))
                .fold(0.0, f64::max);
            total += far * angle[usize::from(b)];
            b = parents[usize::from(b)];
        }
        total
    };
    let mut target: Vec<u16> = parents.to_vec();
    let mut moves: Vec<bool> = own.iter().map(|e| !e.is_empty()).collect();
    let mut merged: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
    let pending = |j: usize, target: &[u16], moves: &[bool], merged: &[Vec<usize>]| {
        if !moves[j] {
            return f64::MAX;
        }
        merged[j]
            .iter()
            .filter(|&&o| !own[o].is_empty())
            .map(|&o| arc(o, target[j]))
            .fold(0.0, f64::max)
    };
    let mut cost: Vec<f64> = (0..n)
        .map(|j| pending(j, &target, &moves, &merged))
        .collect();
    let mut element_joints = moves.iter().filter(|&&m| m).count() as u32;
    let initial = element_joints;
    let mut steps = Vec::new();
    // Joints that move nothing never merge, as in ommlod's `candidate < smallestArc`.
    while let Some(j) = (0..n)
        .filter(|&j| target[j] != NO_PARENT && cost[j] < f64::MAX)
        .min_by(|&a, &b| cost[a].total_cmp(&cost[b]).then(a.cmp(&b)))
    {
        let lost = cost[j];
        let into = usize::from(target[j]);
        if moves[j] && moves[into] {
            element_joints -= 1;
        }
        target[j] = NO_PARENT;
        moves[into] |= moves[j];
        let taken = std::mem::take(&mut merged[j]);
        merged[into].extend(taken);
        cost[into] = pending(into, &target, &moves, &merged);
        for c in 0..n {
            if usize::from(target[c]) == j && target[c] != NO_PARENT {
                target[c] = into as u16;
                cost[c] = pending(c, &target, &moves, &merged);
            }
        }
        steps.push(Step {
            arc: lost,
            joint: j as u16,
            element_joints,
        });
    }
    // A root's pending arc is that of its whole chain.
    let frozen_arc = (0..n)
        .filter(|&j| parents[j] == NO_PARENT && moves[j])
        .map(|j| cost[j])
        .fold(None, |m: Option<f64>, c| Some(m.map_or(c, |m| m.max(c))))
        .unwrap_or(f64::MAX);
    Schedule {
        steps,
        element_joints: initial,
        frozen_arc,
    }
}

/// A part the refit weighs: its joint, its area and its rest vertices in skeleton space.
pub(crate) struct Weighed<'a> {
    pub(crate) joint: u16,
    pub(crate) area: f64,
    pub(crate) points: &'a [DVec3],
}

/// The amplitudes of the joints that survive as `survivors` gives them (`survivors`), fitted so
/// each part's motion arc matches its arc under `base` in the least-squares sense, parts weighed
/// by area: lean, which every joint takes from the same wind, adds as arcs; the sways, out of
/// phase from joint to joint, add as variances. Merged joints get none.
pub(crate) fn refit(
    parents: &[u16],
    pivots: &[DVec3],
    base: &[Amplitudes],
    survivors: &[u16],
    parts: &[Weighed<'_>],
) -> Vec<Amplitudes> {
    let n = parents.len();
    let mut column = vec![usize::MAX; n];
    let mut kept = Vec::new();
    for j in 0..n {
        if usize::from(survivors[j]) == j {
            column[j] = kept.len();
            kept.push(j);
        }
    }
    // Per part, the farthest vertex from each joint up its chain, and its weight.
    // Per row: the part's joint, its area and its chain.
    type Row = (u16, f64, Vec<(usize, f64)>);
    let mut rows: Vec<Row> = Vec::new();
    let mut total = 0.0;
    for p in parts {
        let mut chain = Vec::new();
        let mut b = p.joint;
        while b != NO_PARENT {
            let pivot = pivots[usize::from(b)];
            let far = p
                .points
                .iter()
                .map(|q| q.distance(pivot))
                .fold(0.0, f64::max);
            chain.push((usize::from(b), far));
            b = parents[usize::from(b)];
        }
        if p.area < 1e-10 || chain[0].1 < 1e-6 {
            continue;
        }
        total += p.area;
        rows.push((p.joint, p.area, chain));
    }
    let mut out = vec![Amplitudes::default(); n];
    if rows.is_empty() {
        return out;
    }
    let fit = |angle: &dyn Fn(&Amplitudes) -> f64, exponent: i32| -> Vec<f64> {
        let mut a = vec![vec![0.0; kept.len()]; rows.len()];
        let mut b = vec![0.0; rows.len()];
        for (r, (joint, area, chain)) in rows.iter().enumerate() {
            let w = (area / total).sqrt();
            b[r] = w * chain
                .iter()
                .map(|&(j, d)| (d * angle(&base[j])).powi(exponent))
                .sum::<f64>();
            let far = |j: usize| {
                chain
                    .iter()
                    .find(|c| c.0 == j)
                    .expect("survivors are ancestors")
                    .1
            };
            let mut s = survivors[usize::from(*joint)];
            while s != NO_PARENT {
                let j = usize::from(s);
                a[r][column[j]] = w * far(j).powi(exponent);
                s = match parents[j] {
                    NO_PARENT => NO_PARENT,
                    p => survivors[usize::from(p)],
                };
            }
        }
        nnls(&a, &b)
            .into_iter()
            .map(|x| {
                if x.is_finite() && x > 0.0 {
                    x.powf(1.0 / f64::from(exponent))
                } else {
                    0.0
                }
            })
            .collect()
    };
    let lean = fit(&|m| m.lean, 1);
    let sway = fit(&|m| m.sway, 2);
    let still = fit(&|m| m.sway_still, 2);
    for (c, &j) in kept.iter().enumerate() {
        out[j] = Amplitudes {
            lean: lean[c],
            sway: sway[c],
            sway_still: still[c],
        };
    }
    out
}

/// min |A x - b| over x >= 0 by Lawson and Hanson's active set method, `a` in rows.
fn nnls(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let (m, n) = (a.len(), a.first().map_or(0, Vec::len));
    let mut x = vec![0.0; n];
    if n == 0 || m == 0 {
        return x;
    }
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let tolerance: Vec<f64> = (0..n)
        .map(|i| {
            let col = a.iter().map(|r| r[i] * r[i]).sum::<f64>().sqrt();
            10.0 * f64::EPSILON * m.max(n) as f64 * b_norm * col
        })
        .collect();
    let mut passive: Vec<usize> = Vec::new();
    for _ in 0..3 * n + 64 {
        let residual: Vec<f64> = (0..m)
            .map(|r| b[r] - a[r].iter().zip(&x).map(|(p, q)| p * q).sum::<f64>())
            .collect();
        let dual = |i: usize| (0..m).map(|r| a[r][i] * residual[r]).sum::<f64>();
        let Some((enter, _)) = (0..n)
            .filter(|i| !passive.contains(i))
            .map(|i| (i, dual(i)))
            .filter(|&(i, w)| w > tolerance[i])
            .max_by(|p, q| p.1.total_cmp(&q.1))
        else {
            break;
        };
        passive.push(enter);
        for _ in 0..3 * n + 64 {
            if passive.is_empty() {
                break;
            }
            let sub: Vec<Vec<f64>> = a
                .iter()
                .map(|r| passive.iter().map(|&j| r[j]).collect())
                .collect();
            let z = least_squares(&sub, b);
            if z.iter().all(|&v| v >= 0.0) {
                for (&j, &v) in passive.iter().zip(&z) {
                    x[j] = v;
                }
                passive.retain(|&j| {
                    if x[j] > 0.0 {
                        true
                    } else {
                        x[j] = 0.0;
                        false
                    }
                });
                break;
            }
            // Step toward z until the first coordinate reaches zero.
            let mut alpha = 1.0;
            let mut limit = None;
            for (&j, &v) in passive.iter().zip(&z) {
                if v < 0.0 {
                    let t = x[j] / (x[j] - v);
                    if t < alpha {
                        alpha = t;
                        limit = Some(j);
                    }
                }
            }
            for (&j, &v) in passive.iter().zip(&z) {
                x[j] += alpha * (v - x[j]);
            }
            if let Some(j) = limit {
                x[j] = 0.0;
            }
            passive.retain(|&j| {
                if x[j] > 0.0 {
                    true
                } else {
                    x[j] = 0.0;
                    false
                }
            });
        }
    }
    x
}

/// The least-squares solution of `a x = b` (`a` in rows) by Householder QR with column pivoting;
/// columns past the numerical rank get 0, as Eigen's `colPivHouseholderQr` leaves them.
fn least_squares(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let (m, n) = (a.len(), a[0].len());
    let mut r: Vec<Vec<f64>> = a.to_vec();
    let mut y = b.to_vec();
    let mut order: Vec<usize> = (0..n).collect();
    let mut norms: Vec<f64> = (0..n)
        .map(|j| (0..m).map(|i| r[i][j] * r[i][j]).sum())
        .collect();
    let largest = norms.iter().copied().fold(0.0, f64::max).sqrt();
    let mut rank = 0;
    for k in 0..n.min(m) {
        let p = (k..n)
            .max_by(|&i, &j| norms[i].total_cmp(&norms[j]))
            .expect("k < n");
        if norms[p].sqrt() <= f64::EPSILON * m.max(n) as f64 * largest {
            break;
        }
        for row in r.iter_mut() {
            row.swap(k, p);
        }
        norms.swap(k, p);
        order.swap(k, p);
        let alpha = {
            let s = (k..m).map(|i| r[i][k] * r[i][k]).sum::<f64>().sqrt();
            if r[k][k] > 0.0 { -s } else { s }
        };
        let mut v: Vec<f64> = (k..m).map(|i| r[i][k]).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|x| x * x).sum();
        if vv > 0.0 {
            for j in k..n {
                let d: f64 = (k..m).map(|i| v[i - k] * r[i][j]).sum::<f64>() * 2.0 / vv;
                for i in k..m {
                    r[i][j] -= d * v[i - k];
                }
            }
            let d: f64 = (k..m).map(|i| v[i - k] * y[i]).sum::<f64>() * 2.0 / vv;
            for i in k..m {
                y[i] -= d * v[i - k];
            }
        }
        for j in k + 1..n {
            norms[j] = (k + 1..m).map(|i| r[i][j] * r[i][j]).sum();
        }
        rank = k + 1;
    }
    let mut z = vec![0.0; n];
    for k in (0..rank).rev() {
        let s: f64 = (k + 1..rank).map(|j| r[k][j] * z[j]).sum();
        z[k] = (y[k] - s) / r[k][k];
    }
    let mut x = vec![0.0; n];
    for (k, &j) in order.iter().enumerate() {
        x[j] = z[k];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn least_squares_solves_overdetermined_and_nnls_clamps() {
        let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        let x = least_squares(&a, &[1.0, 2.0, 3.0]);
        assert!(
            (x[0] - 1.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12,
            "{x:?}"
        );
        // The unconstrained optimum has x1 < 0; the bound holds it at 0 and x0 takes b's mean.
        let x = nnls(&a, &[1.0, -2.0, 0.0]);
        assert!(x[1] == 0.0 && (x[0] - 0.5).abs() < 1e-12, "{x:?}");
    }

    #[test]
    fn schedule_merges_the_cheapest_joint_and_refit_keeps_unmerged_motion() {
        // A trunk, a branch along x and a twig further out, each moving a unit box at its end.
        let parents = [NO_PARENT, 0, 1];
        let pivots = [
            DVec3::ZERO,
            DVec3::new(0.0, 2.0, 0.0),
            DVec3::new(1.0, 2.0, 0.0),
        ];
        let element = |joint: u16, at: DVec3| Element::part(joint, at - 0.5, at + 0.5);
        let elements = [
            element(0, DVec3::new(0.0, 1.0, 0.0)),
            element(1, DVec3::new(0.5, 2.0, 0.0)),
            element(2, DVec3::new(1.5, 2.0, 0.0)),
        ];
        let amp = amplitudes(&parents, Rigidity::default());
        let s = schedule(&parents, &pivots, &elements, &amp, WIND_INFLUENCE);
        // The stiffer branch loses less by freezing than the twig.
        assert_eq!(s.steps.iter().map(|t| t.joint).collect::<Vec<_>>(), [1, 2]);
        let far = DVec3::new(1.0, 2.5, 0.5).distance(pivots[1]);
        assert!((s.steps[0].arc - far * amp[1].angle(WIND_INFLUENCE)).abs() < 1e-12);
        assert!(s.steps.windows(2).all(|w| w[0].arc <= w[1].arc));
        assert_eq!(survivors(&parents, &s, 1), [0, 0, 2]);

        let points: Vec<Vec<DVec3>> = elements
            .iter()
            .map(|e| vec![e.lo, e.hi, DVec3::new(e.lo.x, e.hi.y, e.lo.z)])
            .collect();
        let parts: Vec<Weighed<'_>> = elements
            .iter()
            .zip(&points)
            .map(|(e, p)| Weighed {
                joint: e.joint,
                area: 1.0,
                points: p,
            })
            .collect();
        let same = refit(&parents, &pivots, &amp, &[0, 1, 2], &parts);
        for (a, b) in same.iter().zip(&amp) {
            assert!(
                (a.lean - b.lean).abs() < 1e-9 && (a.sway - b.sway).abs() < 1e-9,
                "{a:?} {b:?}"
            );
        }
        let merged = refit(&parents, &pivots, &amp, &survivors(&parents, &s, 1), &parts);
        assert_eq!(merged[1], Amplitudes::default());
        // The trunk now carries the branch's part too, so it swings further than before.
        assert!(merged[0].sway > amp[0].sway);
    }
}
