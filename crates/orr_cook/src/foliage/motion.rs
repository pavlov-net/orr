//! How a foliage model's parts move in the wind and when they stop: per-joint amplitudes as
//! NVIDIA's sample makes them (`plant_lod_bone_fit.cpp`, `computeBoneAnimationParams`;
//! vk_forest_ray_tracing, Apache 2.0), the greedy schedule that merges joints into their parents
//! by the motion each merge loses (van Antwerpen et al., "Real-time Path Tracing of Massive
//! Dynamic Foliage", HPG 2026, §5.1, Eq. 1), and the refit of a merged skeleton's amplitudes to
//! the mean and variance of the source's motion (§5.2, Eq. 2).

use orr_math::{DAffine3, DVec3};
use orr_pack::skeleton::NO_PARENT;

use crate::par::prelude::*;

/// A joint's wind amplitudes, radians: the lean and the sway at full wind influence, and the sway
/// that stays as the wind dies.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct Amplitudes {
    pub(crate) lean: f64,
    pub(crate) sway: f64,
    pub(crate) sway_still: f64,
}

impl Amplitudes {
    /// The angle the merge schedule takes a joint to swing at wind influence `wind`, its turn
    /// times the skeleton's `compensation` ([`chain_compensation`]), as the runtime applies it.
    fn angle(&self, wind: f64, compensation: f64) -> f64 {
        ((self.lean + self.sway) * wind + self.sway_still) * compensation
    }
}

/// `joint` and its ancestors in the skeleton `parents`, to the root.
fn chain(parents: &[u16], joint: u16) -> impl Iterator<Item = usize> + '_ {
    let some = |b: u16| (b != NO_PARENT).then_some(b);
    std::iter::successors(some(joint), move |&b| some(parents[usize::from(b)])).map(usize::from)
}

/// The factor by which the runtime multiplies every joint's turn in a skeleton whose deepest joint
/// is `deepest` deep (the root 0), so that short chains bend about as far as long ones: none
/// below depth 2, else 12 over the joints of the deepest chain, from 1 to 4 (the sample's
/// `getBoneChainCompensation`; `wind.slang` `chain_compensation`).
pub(crate) fn chain_compensation(deepest: u32) -> f64 {
    if deepest < 2 {
        1.0
    } else {
        (12.0 / (f64::from(deepest) + 1.0)).clamp(1.0, 4.0)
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

/// Something a joint moves rigidly: a part, or a copy of source geometry, by its rest vertices
/// in skeleton space, each with its share of the element's area (a third of each triangle it is a
/// corner of), and its box in its own space, which `placement` takes to skeleton space
/// (identity for a part).
#[derive(Clone, Debug)]
pub(crate) struct Element {
    pub(crate) joint: u16,
    pub(crate) points: Vec<DVec3>,
    pub(crate) weights: Vec<f64>,
    pub(crate) lo: DVec3,
    pub(crate) hi: DVec3,
    pub(crate) placement: DAffine3,
}

impl Element {
    /// The eight corners of its box in skeleton space.
    pub(crate) fn corners(&self) -> impl Iterator<Item = DVec3> + '_ {
        (0..8).map(|k| {
            let pick = |bit: usize, lo: f64, hi: f64| if k >> bit & 1 == 0 { lo } else { hi };
            self.placement.transform_point3(DVec3::new(
                pick(0, self.lo.x, self.hi.x),
                pick(1, self.lo.y, self.hi.y),
                pick(2, self.lo.z, self.hi.z),
            ))
        })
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
/// joints is the largest over the elements' vertices of the sum over the joints of the vertex's
/// distance from the joint's pivot times the joint's angle as the runtime turns it (Eq. 1;
/// [`Amplitudes::angle`]).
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
    let (depth, _) = shape(parents);
    let compensation = chain_compensation(depth.iter().copied().max().unwrap_or(0));
    let angle: Vec<f64> = amplitudes
        .iter()
        .map(|a| a.angle(wind, compensation))
        .collect();
    // Per element, per count of joints up its chain from its own, the arc those joints sweep
    // its vertices through, at the vertex it is largest.
    let reach: Vec<Vec<f64>> = elements
        .par_iter()
        .map(|e| {
            let chain: Vec<usize> = chain(parents, e.joint).collect();
            let mut most = vec![0.0f64; chain.len() + 1];
            for v in &e.points {
                let mut sum = 0.0;
                for (k, &j) in chain.iter().enumerate() {
                    sum += v.distance(pivots[j]) * angle[j];
                    most[k + 1] = most[k + 1].max(sum);
                }
            }
            most
        })
        .collect();
    // The arc `child`'s elements lose when every joint from `child` up to `ancestor` (not
    // included; NO_PARENT for the whole chain) stops.
    let arc = |child: usize, ancestor: u16| {
        let joints = match ancestor {
            NO_PARENT => depth[child] + 1,
            a => depth[child] - depth[usize::from(a)],
        } as usize;
        own[child]
            .iter()
            .map(|&e| reach[e][joints])
            .fold(0.0, f64::max)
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

/// The amplitudes of the joints that survive as `survivors` gives them (`survivors`), fitted so
/// that the merged skeleton moves `elements` with the mean and variance of their motion under
/// `base` (Eq. 2); merged joints get none.
///
/// The fit is the paper's for orr's wind (`wind.slang`): a joint turns by
/// `s·(lean + (sway + sway_still)·sin(ωt + φ))` about the copy's wind axis, with `s` the wind
/// influence and `ω` and `φ` its own, so at nominal wind `s₀` its angle has mean `μ = s₀·lean` and
/// variance `s₀²·(sway + sway_still)²/2`, and two joints' angles, with unrelated phases and
/// periods, are uncorrelated: the correlated share of the variance the paper fits apart is zero.
/// A vertex at distance `dₖ` from each pivot `k` up its chain then moves on average by
/// `Σ dₖ·μₖ` with variance `Σ dₖ²·Varₖ`. Averaged over an element's vertices by area, the
/// equations of the source and the merged skeleton make one row each for lean and for the squared
/// sway, `s₀` dropping out of both; rows weigh by the square root of the element's share of the
/// area, so the least-squares fit, non-negative by Lawson and Hanson's method, is
/// area-proportional. A row holds only the joints up its element's chain, so an orthogonal
/// elimination up the tree of joints leaves one row a joint with the same solutions
/// ([`eliminate`]). Each survivor's sway splits back into its sway and still sway as its own
/// do; the runtime sums them.
pub(crate) fn refit(
    parents: &[u16],
    pivots: &[DVec3],
    base: &[Amplitudes],
    survivors: &[u16],
    elements: &[Element],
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
    // Per element with area: its share of the area, and per joint up its chain the
    // area-weighted mean distance and squared distance of its vertices from the joint's pivot.
    struct Row {
        joint: u16,
        area: f64,
        chain: Vec<(usize, f64, f64)>,
    }
    let rows: Vec<Row> = elements
        .par_iter()
        .filter_map(|e| {
            let area: f64 = e.weights.iter().sum();
            if area == 0.0 {
                return None;
            }
            let arms = |b: usize| {
                let (mut d, mut d2) = (0.0, 0.0);
                for (v, w) in e.points.iter().zip(&e.weights) {
                    let r = v.distance(pivots[b]);
                    d += w * r;
                    d2 += w * r * r;
                }
                (b, d / area, d2 / area)
            };
            Some(Row {
                joint: e.joint,
                area,
                chain: chain(parents, e.joint).map(arms).collect(),
            })
        })
        .collect();
    let total: f64 = rows.iter().map(|r| r.area).sum();
    // Per kept joint, the column of the nearest kept joint above it.
    let above: Vec<Option<usize>> = (kept.iter())
        .map(|&j| {
            let up = parents[j];
            (up != NO_PARENT).then(|| column[usize::from(survivors[usize::from(up)])])
        })
        .collect();
    // Rows of mean squared distances where `squared`, else of mean distances, against each
    // joint's `target` term.
    let fit = |squared: bool, target: &dyn Fn(&Amplitudes) -> f64| -> Vec<f64> {
        let mut own: Vec<Vec<Vec<f64>>> = vec![Vec::new(); kept.len()];
        for row in &rows {
            let w = (row.area / total).sqrt();
            let at = |&(_, d, d2): &(usize, f64, f64)| if squared { d2 } else { d };
            let survivor = column[usize::from(survivors[usize::from(row.joint)])];
            let mut chain = row.chain.iter();
            let mut out: Vec<f64> = std::iter::successors(Some(survivor), |&c| above[c])
                .map(|c| {
                    let arm = chain.find(|a| a.0 == kept[c]);
                    w * at(arm.expect("survivors are ancestors, nearest first"))
                })
                .collect();
            let motion = |c: &(usize, f64, f64)| at(c) * target(&base[c.0]);
            out.push(w * row.chain.iter().map(motion).sum::<f64>());
            own[survivor].push(out);
        }
        let (a, b) = eliminate(&above, own);
        nnls(a, b)
    };
    let lean = fit(false, &|m| m.lean);
    let sway = fit(true, &|m| (m.sway + m.sway_still).powi(2));
    let mut out = vec![Amplitudes::default(); n];
    for (c, &j) in kept.iter().enumerate() {
        let own = base[j];
        let swings = own.sway + own.sway_still;
        // A joint that does not sway, the still joint of a model without a skeleton, gets none.
        let share = |part: f64| {
            if swings > 0.0 {
                sway[c].sqrt() * part / swings
            } else {
                0.0
            }
        };
        out[j] = Amplitudes {
            lean: lean[c],
            sway: share(own.sway),
            sway_still: share(own.sway_still),
        };
    }
    out
}

/// The columns `a` and `b`, of a row per joint, whose `|a x - b|²` differs from that of the rows
/// `own` by a constant, by Householder reflections of the rows up the tree of joints that `above` gives,
/// parents first. `own` holds, per joint, rows of coefficients of the joint and of each above it
/// in turn, then of `b`. The rows of a joint and what its children's leave eliminate its
/// coefficient from all but one of them, and the others go to the joint above.
fn eliminate(above: &[Option<usize>], mut own: Vec<Vec<Vec<f64>>>) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = above.len();
    let mut a = vec![vec![0.0; n]; n];
    let mut b = vec![0.0; n];
    for j in (0..n).rev() {
        let rows = std::mem::take(&mut own[j]);
        let Some(width) = rows.first().map(Vec::len) else {
            continue;
        };
        let mut columns: Vec<Vec<f64>> = (0..width)
            .map(|c| rows.iter().map(|r| r[c]).collect())
            .collect();
        let left = width.min(rows.len());
        for k in 0..left {
            let mut v = columns[k][k..].to_vec();
            v[0] += dot(&v, &v).sqrt().copysign(v[0]);
            let vv = dot(&v, &v);
            if vv > 0.0 {
                for c in &mut columns[k..] {
                    reflect(&mut c[k..], &v, vv);
                }
            }
        }
        let chain = std::iter::successors(Some(j), |&c| above[c]);
        for (c, column) in chain.zip(&columns) {
            a[c][j] = column[0];
        }
        b[j] = columns[width - 1][0];
        if let Some(up) = above[j] {
            let row = |r: usize| columns[1..].iter().map(|c| c[r]).collect();
            own[up].extend((1..left).map(row));
        }
    }
    (a, b)
}

/// min |a x - b| over x >= 0, `a` in columns, by Lawson and Hanson's active set method (Solving
/// Least Squares Problems, 1974, §23.3): the columns whose coefficients are positive are kept
/// triangular, a reflection adding each and rotations removing one, so that a step costs one pass
/// over `a`.
fn nnls(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = a.len();
    let norm = |v: &[f64]| dot(v, v).sqrt();
    let scale = 10.0 * f64::EPSILON * b.len().max(n) as f64 * norm(&b);
    let tolerance: Vec<f64> = a.iter().map(|c| scale * norm(c)).collect();
    let mut x = vec![0.0; n];
    // The columns with positive coefficients, the k-th zero below row k.
    let mut passive: Vec<usize> = Vec::new();
    for _ in 0..3 * n {
        // The first largest dual above its tolerance enters.
        let k = passive.len();
        let duals = (0..n)
            .filter(|j| !passive.contains(j))
            .map(|j| (j, dot(&a[j][k..], &b[k..])))
            .filter(|&(j, w)| w > tolerance[j]);
        let Some((enter, _)) = duals.reduce(|m, d| if d.1 > m.1 { d } else { m }) else {
            break;
        };
        let mut v = a[enter][k..].to_vec();
        v[0] += norm(&v).copysign(v[0]);
        let vv = dot(&v, &v);
        for j in (0..n).filter(|j| !passive.contains(j)) {
            reflect(&mut a[j][k..], &v, vv);
        }
        reflect(&mut b[k..], &v, vv);
        passive.push(enter);
        loop {
            let mut z = b[..passive.len()].to_vec();
            for (k, &j) in passive.iter().enumerate().rev() {
                z[k] /= a[j][k];
                let (above, at) = z.split_at_mut(k);
                for (y, r) in above.iter_mut().zip(&a[j]) {
                    *y -= r * at[0];
                }
            }
            // Toward z as far as every coefficient stays positive.
            let limit = (passive.iter().zip(&z).enumerate())
                .filter(|(_, (_, z))| **z <= 0.0)
                .map(|(k, (&j, z))| (k, x[j] / (x[j] - z)))
                .min_by(|p, q| p.1.total_cmp(&q.1));
            let step = limit.map_or(1.0, |l| l.1);
            for (&j, z) in passive.iter().zip(&z) {
                x[j] += step * (z - x[j]);
            }
            let Some((at, _)) = limit else {
                break;
            };
            x[passive.remove(at)] = 0.0;
            for k in at..passive.len() {
                let (p, q) = (a[passive[k]][k], a[passive[k]][k + 1]);
                let r = p.hypot(q);
                let (cos, sin) = (p / r, q / r);
                for c in a.iter_mut().chain(std::iter::once(&mut b)) {
                    let (p, q) = (c[k], c[k + 1]);
                    (c[k], c[k + 1]) = (cos * p + sin * q, cos * q - sin * p);
                }
            }
        }
    }
    x
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `c` turned by the reflection along `v`, of squared length `vv`.
fn reflect(c: &mut [f64], v: &[f64], vv: f64) {
    let d = 2.0 * dot(c, v) / vv;
    for (c, v) in c.iter_mut().zip(v) {
        *c -= d * v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The solution meets the conditions that make it the least: no coefficient is negative, and
    /// the residual's dual is zero where one is positive and not positive where it is zero.
    #[test]
    fn nnls_meets_its_optimality_conditions() {
        let (rows, columns) = (40, 24);
        let mut seed = 7u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(seed >> 8) / f64::from(1u32 << 24)
        };
        let mut column = || -> Vec<f64> { (0..rows).map(|_| rand()).collect() };
        let a: Vec<Vec<f64>> = (0..columns).map(|_| column()).collect();
        let b = column();
        let x = nnls(a.clone(), b.clone());
        let residual: Vec<f64> = (0..rows)
            .map(|r| b[r] - a.iter().zip(&x).map(|(c, x)| c[r] * x).sum::<f64>())
            .collect();
        let zeros = x.iter().filter(|x| **x == 0.0).count();
        assert!(zeros > 0 && zeros < columns, "{zeros} of {columns}");
        for (c, &x) in a.iter().zip(&x) {
            let dual = dot(c, &residual);
            assert!(x >= 0.0 && dual < 1e-9, "{x} {dual}");
            assert!(x == 0.0 || dual > -1e-9, "{x} {dual}");
        }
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
        let element = |joint: u16, at: DVec3| Element {
            joint,
            points: vec![
                at - 0.5,
                at + 0.5,
                DVec3::new(at.x - 0.5, at.y + 0.5, at.z - 0.5),
            ],
            weights: vec![1.0; 3],
            lo: at - 0.5,
            hi: at + 0.5,
            placement: DAffine3::IDENTITY,
        };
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
        let compensation = chain_compensation(2);
        assert!((s.steps[0].arc - far * amp[1].angle(WIND_INFLUENCE, compensation)).abs() < 1e-12);
        assert!(s.steps.windows(2).all(|w| w[0].arc <= w[1].arc));
        assert_eq!(survivors(&parents, &s, 1), [0, 0, 2]);

        let same = refit(&parents, &pivots, &amp, &[0, 1, 2], &elements);
        for (a, b) in same.iter().zip(&amp) {
            assert!(
                (a.lean - b.lean).abs() < 1e-9 && (a.sway - b.sway).abs() < 1e-9,
                "{a:?} {b:?}"
            );
        }
        let merged = refit(
            &parents,
            &pivots,
            &amp,
            &survivors(&parents, &s, 1),
            &elements,
        );
        assert_eq!(merged[1], Amplitudes::default());
        // The trunk now carries the branch's part too, so it swings further than before.
        assert!(merged[0].sway > amp[0].sway);
    }
}
