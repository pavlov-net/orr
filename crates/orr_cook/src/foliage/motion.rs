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
    let (depth, _) = shape(parents);
    let compensation = chain_compensation(depth.iter().copied().max().unwrap_or(0));
    let angle: Vec<f64> = amplitudes
        .iter()
        .map(|a| a.angle(wind, compensation))
        .collect();
    // Per joint, per count of joints up its chain from it on, the largest arc those joints sweep a
    // vertex of its elements through; empty for a joint without any.
    let mut reach: Vec<Vec<f64>> = vec![Vec::new(); n];
    let sweeps: Vec<Vec<f64>> = elements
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
    for (e, sweep) in elements.iter().zip(sweeps) {
        let most = &mut reach[usize::from(e.joint)];
        if most.is_empty() {
            *most = sweep;
        } else {
            for (m, s) in most.iter_mut().zip(sweep) {
                *m = m.max(s);
            }
        }
    }
    // The arc the elements of `child`, which has some, lose when every joint from `child` up to
    // `ancestor` (not included; NO_PARENT for the whole chain) stops.
    let arc = |child: usize, ancestor: u16| {
        let joints = match ancestor {
            NO_PARENT => depth[child] + 1,
            a => depth[child] - depth[usize::from(a)],
        } as usize;
        reach[child][joints]
    };
    let mut target: Vec<u16> = parents.to_vec();
    let mut moves: Vec<bool> = reach.iter().map(|r| !r.is_empty()).collect();
    let mut merged: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
    let pending = |j: usize, target: &[u16], moves: &[bool], merged: &[Vec<usize>]| {
        if !moves[j] {
            return f64::MAX;
        }
        merged[j]
            .iter()
            .filter(|&&o| !reach[o].is_empty())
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
/// ([`eliminate`]). Joints that no element tells apart keep their own motion as far as the fit
/// allows. Each survivor's sway splits back into its sway and still sway as its own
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
        let start = kept.iter().map(|&j| target(&base[j])).collect();
        let left = eliminate(&above, own, &vec![0.0; kept.len()]);
        nnls(&above, &left, rows.len(), start)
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

/// A row per joint, whose `|a x - b|²` differ in all from that of the rows `own` by a constant, by
/// Householder reflections of the rows up the tree of joints that `above` gives, parents first.
/// `own` holds, per joint, rows of coefficients of the joint and of each above it in turn, then of
/// `b`, as the result does. The rows of a joint and what its children's leave eliminate its
/// coefficient from all but one of them, and the others go to the joint above. A joint whose
/// coefficients there are of length `floor` at most gets an empty row, and all of them go on
/// without it.
fn eliminate(above: &[Option<usize>], mut own: Vec<Vec<Vec<f64>>>, floor: &[f64]) -> Vec<Vec<f64>> {
    let mut out = vec![Vec::new(); above.len()];
    for j in (0..above.len()).rev() {
        let rows = std::mem::take(&mut own[j]);
        let Some(width) = rows.first().map(Vec::len) else {
            continue;
        };
        let mut columns: Vec<Vec<f64>> = (0..width)
            .map(|c| rows.iter().map(|r| r[c]).collect())
            .collect();
        let open = dot(&columns[0], &columns[0]).sqrt() <= floor[j];
        if open {
            columns.remove(0);
        }
        let left = columns.len().min(rows.len());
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
        if !open {
            out[j] = columns.iter().map(|c| c[0]).collect();
            columns.remove(0);
        }
        if let Some(up) = above[j] {
            let row = |r: usize| columns.iter().map(|c| c[r]).collect();
            own[up].extend((usize::from(!open)..left).map(row));
        }
    }
    out
}

/// Joint `j` and each above it in turn.
fn upward(above: &[Option<usize>], j: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(Some(j), |&c| above[c])
}

/// min |a x - b| over x >= 0, for the rows of `a` and `b` that [`eliminate`] leaves of `count` rows
/// on the tree `above`, by Lawson and Hanson's active set method (Solving Least Squares Problems,
/// 1974, §23.3) from `x` on: of the solutions there are when the rows leave some open, one near it.
/// The method starts from every coefficient that is positive in `x`, where theirs starts from none,
/// and solves for the positive ones by an elimination up the tree of their joints, which costs the
/// same however many they are.
fn nnls(above: &[Option<usize>], rows: &[Vec<f64>], count: usize, mut x: Vec<f64>) -> Vec<f64> {
    let n = x.len();
    let (mut squares, mut b_square) = (vec![0.0; n], 0.0);
    for (j, row) in rows.iter().enumerate() {
        if let Some((b, a)) = row.split_last() {
            b_square += b * b;
            for (c, a) in upward(above, j).zip(a) {
                squares[c] += a * a;
            }
        }
    }
    // What rounding leaves of a column that others make up, and of a dual that is zero: the
    // eliminations sum over all the rows, and the steps over the joints.
    let rounding = 10.0 * f64::EPSILON * count.max(n) as f64;
    let floor: Vec<f64> = squares.iter().map(|s| rounding * s.sqrt()).collect();
    let residual = |x: &[f64]| -> Vec<f64> {
        let of = |(j, row): (usize, &Vec<f64>)| {
            let Some((b, a)) = row.split_last() else {
                return 0.0;
            };
            b - upward(above, j).zip(a).map(|(c, a)| a * x[c]).sum::<f64>()
        };
        rows.iter().enumerate().map(of).collect()
    };
    // Where `x` solves the rows already, as it does where no joint merged, a step would only move
    // motion between joints that differ by little more than rounding.
    let left = residual(&x);
    if dot(&left, &left).sqrt() <= rounding * b_square.sqrt() {
        return x;
    }
    let mut passive: Vec<bool> = x.iter().map(|&x| x > 0.0).collect();
    for _ in 0..3 * n {
        loop {
            let change = solve(above, rows, &passive, &residual(&x), &floor);
            // Toward the solution as far as every coefficient stays positive.
            let limit = (0..n)
                .filter(|&j| passive[j] && change[j] < 0.0 && x[j] + change[j] <= 0.0)
                .map(|j| (j, x[j] / -change[j]))
                .min_by(|p, q| p.1.total_cmp(&q.1));
            let step = limit.map_or(1.0, |l| l.1);
            // Of two that reach zero at once, rounding can put one below it.
            for (x, change) in x.iter_mut().zip(&change) {
                *x = (*x + step * change).max(0.0);
            }
            let Some((at, _)) = limit else {
                break;
            };
            x[at] = 0.0;
            passive[at] = false;
        }
        // The first largest dual above its tolerance enters.
        let mut duals = vec![0.0; n];
        for (j, (row, r)) in rows.iter().zip(residual(&x)).enumerate() {
            if let Some((_, a)) = row.split_last() {
                for (c, a) in upward(above, j).zip(a) {
                    duals[c] += a * r;
                }
            }
        }
        let enter = (0..n)
            .filter(|&j| !passive[j] && duals[j] > floor[j] * b_square.sqrt())
            .reduce(|m, j| if duals[j] > duals[m] { j } else { m });
        let Some(enter) = enter else {
            break;
        };
        passive[enter] = true;
    }
    x
}

/// The change of the coefficients in `passive` that brings `rows` the closest to `residual`, 0 for
/// one that the rows leave open.
fn solve(
    above: &[Option<usize>],
    rows: &[Vec<f64>],
    passive: &[bool],
    residual: &[f64],
    floor: &[f64],
) -> Vec<f64> {
    let n = above.len();
    // Per joint, the first passive one from it up, and above it.
    let (mut from, mut over) = (vec![None; n], vec![None; n]);
    for j in 0..n {
        over[j] = above[j].and_then(|a: usize| from[a]);
        from[j] = if passive[j] { Some(j) } else { over[j] };
    }
    let mut own = vec![Vec::new(); n];
    for (j, row) in rows.iter().enumerate() {
        if let (Some((_, a)), Some(joint)) = (row.split_last(), from[j]) {
            let kept = upward(above, j).zip(a).filter(|&(c, _)| passive[c]);
            let mut row: Vec<f64> = kept.map(|(_, a)| *a).collect();
            row.push(residual[j]);
            own[joint].push(row);
        }
    }
    let mut change = vec![0.0; n];
    for (j, row) in eliminate(&over, own, floor).iter().enumerate() {
        if let [first, a @ .., b] = &row[..] {
            let others = upward(&over, j).skip(1).zip(a);
            change[j] = (b - others.map(|(c, a)| a * change[c]).sum::<f64>()) / first;
        }
    }
    change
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
    /// the residual's dual is zero where one is positive and not positive where it is zero. The
    /// joints hang in one chain, so every row may hold every coefficient.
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
        let above: Vec<Option<usize>> = (0..columns).map(|j: usize| j.checked_sub(1)).collect();
        let mut own = vec![Vec::new(); columns];
        own[columns - 1] = (0..rows)
            .map(|r| a.iter().rev().chain([&b]).map(|c| c[r]).collect())
            .collect();
        let left = eliminate(&above, own, &[0.0; 24]);
        let x = nnls(&above, &left, rows, vec![0.1; columns]);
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

    /// A trunk that stands where the still joint does turns its leaves as that does, so however many
    /// leaves the fit sums, they don't tell the two apart: the still joint keeps its motion, and the
    /// trunk alone takes up that of the branches merged into it. Rounding adds up most over leaves
    /// that are all as far from the trunk.
    #[test]
    fn a_trunk_at_the_still_joint_leaves_it_its_motion() {
        let parents = [NO_PARENT, 0, 1, 1];
        let pivots = [DVec3::ZERO, DVec3::ZERO, DVec3::Y * 2.0, DVec3::Y * 3.0];
        let elements: Vec<Element> = (0..4000)
            .map(|k| {
                let (sin, cos) = f64::from(k).sin_cos();
                let at = DVec3::new(cos, 2.5, sin);
                Element {
                    joint: 2 + (k % 2) as u16,
                    points: vec![at],
                    weights: vec![1.0],
                    lo: at,
                    hi: at,
                    placement: DAffine3::IDENTITY,
                }
            })
            .collect();
        let own = amplitudes(&parents, Rigidity::default());
        let fitted = refit(&parents, &pivots, &own, &[0, 1, 1, 1], &elements);
        let swings = |a: &Amplitudes| [a.lean, a.sway + a.sway_still];
        for k in 0..2 {
            let [still, trunk] = [0, 1].map(|j| [&own, &fitted].map(|a| swings(&a[j])[k]));
            assert!((still[1] - still[0]).abs() < 1e-9, "{still:?}");
            assert!(trunk[1] > trunk[0], "{trunk:?}");
        }
    }

    /// Far out on a long chain the leaves all but fail to tell the joints near its root apart, and
    /// with no joint merged each still keeps its own motion.
    #[test]
    fn a_long_chain_with_no_joint_merged_keeps_its_motion() {
        let joints = 40u16;
        let parents: Vec<u16> = (0..joints)
            .map(|j| j.checked_sub(1).unwrap_or(NO_PARENT))
            .collect();
        let pivots: Vec<DVec3> = (0..joints)
            .map(|j| DVec3::Y * 10.0 * f64::from(j))
            .collect();
        let elements: Vec<Element> = (0..joints)
            .map(|joint| {
                let at = pivots[usize::from(joint)] + DVec3::X;
                Element {
                    joint,
                    points: vec![at],
                    weights: vec![1.0],
                    lo: at,
                    hi: at,
                    placement: DAffine3::IDENTITY,
                }
            })
            .collect();
        let own = amplitudes(&parents, Rigidity::default());
        let every: Vec<u16> = (0..joints).collect();
        let fitted = refit(&parents, &pivots, &own, &every, &elements);
        for (a, b) in fitted.iter().zip(&own) {
            assert!(
                (a.lean - b.lean).abs() < 1e-9 && (a.sway - b.sway).abs() < 1e-9,
                "{a:?} {b:?}"
            );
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

        // Also where the twig's element alone can't tell its joints apart.
        for elements in [&elements[..], &elements[2..]] {
            let same = refit(&parents, &pivots, &amp, &[0, 1, 2], elements);
            for (a, b) in same.iter().zip(&amp) {
                assert!(
                    (a.lean - b.lean).abs() < 1e-9 && (a.sway - b.sway).abs() < 1e-9,
                    "{a:?} {b:?}"
                );
            }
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
