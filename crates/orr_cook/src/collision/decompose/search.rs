//! The plane to cut a part by, by Monte Carlo tree search (section 6 of the paper).
//!
//! A node of the tree is the parts some cuts leave, and its children are what each candidate
//! plane makes of the one that is concave the most. A path through the tree goes on with cuts
//! through the middle, each the best of the three axes, to [`DEPTH`] cuts in all, and is worth the
//! mean, over its cuts, of how concave the worst part is after each. The first plane of the best
//! path then moves to where the path is best near it.
//!
//! The paper refines that plane by the same measure. It doesn't see the better half of a cut, so
//! the plane stops short of leaving that half convex, and here the sum over the parts takes its
//! place. The numbers are those of the authors' implementation, not the slower ones the paper
//! lists.

use std::sync::Arc;

use super::part::Part;
use crate::foliage::math::bounds;
use crate::par::prelude::*;

/// Candidate planes across each axis.
const PLANES: usize = 20;
/// Cuts a path looks ahead.
const DEPTH: usize = 3;
/// Paths a search tries.
const PATHS: usize = 150;
/// Steps that refine a plane, each to two thirds of the range before.
const STEPS: usize = 10;
/// The least distance between candidate planes, and from them to the ends of a part, as shares of
/// half the longest side of the whole surface.
const LEAST_STEP: f64 = 0.01;
const LEAST_END: f64 = 0.015;

#[derive(Clone, Copy)]
pub(super) struct Plane {
    pub(super) axis: usize,
    pub(super) at: f64,
}

/// The parts some cuts leave.
#[derive(Clone)]
struct Parts(Vec<Arc<Part>>);

impl Parts {
    /// The one its hull adds the most to.
    fn worst(&self) -> usize {
        let by = |a: &usize, b: &usize| self.0[*a].added.total_cmp(&self.0[*b].added);
        (0..self.0.len()).max_by(by).expect("a part")
    }

    fn most(&self) -> f64 {
        self.0[self.worst()].added
    }

    fn sum(&self) -> f64 {
        self.0.iter().map(|p| p.added).sum()
    }

    /// How many cuts leave them.
    fn cuts(&self) -> usize {
        self.0.len() - 1
    }

    /// Them with `halves` in place of the worst.
    fn with(&self, halves: [Part; 2]) -> Self {
        let mut out = self.clone();
        let [a, b] = halves.map(Arc::new);
        out.0[self.worst()] = a;
        out.0.push(b);
        out
    }

    /// Them with the worst cut by `plane`.
    fn cut(&self, plane: Plane) -> Option<Self> {
        Some(self.with(self.0[self.worst()].cut(plane.axis, plane.at)?))
    }
}

struct Node {
    parts: Parts,
    /// The cut that makes them of those of another node, and that node.
    cut: Option<(Plane, usize)>,
    /// The sum over the cuts up to it of [`Parts::most`].
    sum: f64,
    /// The planes no child has yet, in the order they are not tried in.
    untried: Vec<Plane>,
    children: Vec<usize>,
    paths: usize,
    /// Of the best path through it.
    best: f64,
}

/// Splitmix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, of: &mut [T]) {
        for i in (1..of.len()).rev() {
            of.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

/// How far apart `count` planes stand on the way from `lo` to `hi`.
fn step(lo: f64, hi: f64, count: usize, unit: f64) -> f64 {
    ((hi - lo) / (count + 1) as f64).max(LEAST_STEP * unit)
}

/// `count` planes across each axis, evenly spaced over `part`, fewer where it is thin. Each moves
/// to the nearest point of the surface within half a step, as what makes a part concave ends at
/// points.
fn planes(part: &Part, count: usize, unit: f64) -> Vec<Plane> {
    let (lo, hi) = bounds(part.outer());
    let across = |axis: usize| {
        let step = step(lo[axis], hi[axis], count, unit);
        let end = step.max(LEAST_END * unit);
        let room = (hi[axis] - lo[axis] - 2.0 * end) / step;
        // An even spacing comes out short of its last plane by rounding.
        let count = (room + 1e-6).floor() + 1.0;
        let first = lo[axis] + end;
        let even = (0..count.max(0.0) as usize).map(|k| first + step * k as f64);
        let mut planes: Vec<(f64, f64)> = even.map(|at| (step / 2.0, at)).collect();
        for p in part.surface_points() {
            let k = ((p[axis] - first) / step).round();
            let off = (p[axis] - (first + step * k)).abs();
            if k >= 0.0
                && let Some(plane) = planes.get_mut(k as usize)
                && off < plane.0
            {
                *plane = (off, p[axis]);
            }
        }
        planes.into_iter().map(move |(_, at)| Plane { axis, at })
    };
    (0..3).flat_map(across).collect()
}

struct Search {
    unit: f64,
    random: Random,
    nodes: Vec<Node>,
    /// The planes of the best path.
    path: Vec<Plane>,
}

/// The plane to cut `whole` by, `None` where it is too thin for any. `unit` is half the longest
/// side of the surface it is a part of.
pub(super) fn plane(whole: &Arc<Part>, unit: f64) -> Option<Plane> {
    let mut search = Search {
        unit,
        random: Random(0),
        nodes: vec![Node {
            parts: Parts(vec![Arc::clone(whole)]),
            cut: None,
            sum: 0.0,
            untried: Vec::new(),
            children: Vec::new(),
            paths: 0,
            best: f64::INFINITY,
        }],
        path: Vec::new(),
    };
    // A path through each child of the root comes before a second one through any.
    let first = planes(whole, PLANES, unit);
    let made = first.par_iter().map(|&plane| {
        let child = search.child(0, plane)?;
        let (worth, rest) = search.onward(&child);
        Some((child, worth, rest))
    });
    for (child, worth, rest) in made.collect::<Vec<_>>().into_iter().flatten() {
        let n = search.add(child);
        search.record(n, worth, rest);
    }
    for _ in first.len()..PATHS {
        let n = search.next();
        let (worth, rest) = search.onward(&search.nodes[n]);
        search.record(n, worth, rest);
    }
    search.refined()
}

impl Search {
    fn child(&self, parent: usize, plane: Plane) -> Option<Node> {
        let of = &self.nodes[parent];
        let parts = of.parts.cut(plane)?;
        let untried = match parts.cuts() < DEPTH {
            true => planes(&parts.0[parts.worst()], PLANES, self.unit),
            false => Vec::new(),
        };
        Some(Node {
            sum: of.sum + parts.most(),
            parts,
            cut: Some((plane, parent)),
            untried,
            children: Vec::new(),
            paths: 0,
            best: f64::INFINITY,
        })
    }

    fn add(&mut self, mut child: Node) -> usize {
        self.random.shuffle(&mut child.untried);
        let n = self.nodes.len();
        let (_, parent) = child.cut.expect("a child's cut");
        self.nodes[parent].children.push(n);
        self.nodes.push(child);
        n
    }

    /// The node the next path goes through: down the tree by the upper confidence bound, to the
    /// first that has planes left to try, and one of them.
    fn next(&mut self) -> usize {
        let root = &self.nodes[0].parts;
        let explore = root.most() / DEPTH as f64;
        let mut n = 0;
        loop {
            while let Some(plane) = self.nodes[n].untried.pop() {
                if let Some(child) = self.child(n, plane) {
                    return self.add(child);
                }
            }
            let all = libm::log(self.nodes[n].paths as f64);
            let bound = |c: usize| {
                let c = &self.nodes[c];
                c.best - explore * (all / c.paths as f64).sqrt()
            };
            let children = self.nodes[n].children.iter().copied();
            match children.min_by(|&a, &b| bound(a).total_cmp(&bound(b))) {
                Some(c) => n = c,
                None => return n,
            }
        }
    }

    /// What the path through `node` is worth, and its planes past it.
    fn onward(&self, node: &Node) -> (f64, Vec<Plane>) {
        let (mut parts, mut sum) = (node.parts.clone(), node.sum);
        let mut rest = Vec::new();
        while parts.cuts() < DEPTH {
            let worst = &parts.0[parts.worst()];
            let middle = planes(worst, 1, self.unit);
            let made = middle.par_iter();
            let made = made.filter_map(|&p| Some((p, worst.cut(p.axis, p.at)?)));
            let made: Vec<(Plane, [Part; 2])> = made.collect();
            let most = |(_, [a, b]): &(Plane, [Part; 2])| a.added.max(b.added);
            let least = made.into_iter().min_by(|a, b| most(a).total_cmp(&most(b)));
            let Some((plane, halves)) = least else {
                // It is too thin to cut, and stays as it is.
                sum += parts.most() * (DEPTH - parts.cuts()) as f64;
                break;
            };
            parts = parts.with(halves);
            sum += parts.most();
            rest.push(plane);
        }
        (sum / DEPTH as f64, rest)
    }

    /// Takes in a path through node `n` that goes on by `rest`.
    fn record(&mut self, n: usize, worth: f64, rest: Vec<Plane>) {
        let better = worth < self.nodes[0].best;
        // Up to the root.
        let mut planes = Vec::new();
        let mut at = Some(n);
        while let Some(n) = at {
            let node = &mut self.nodes[n];
            node.paths += 1;
            node.best = node.best.min(worth);
            planes.extend(node.cut.map(|(plane, _)| plane));
            at = node.cut.map(|(_, parent)| parent);
        }
        if better {
            self.path = planes.into_iter().rev().chain(rest).collect();
        }
    }

    /// The first plane of the best path, moved to where near it that path is best.
    fn refined(&self) -> Option<Plane> {
        let (&Plane { axis, at: first }, rest) = self.path.split_first()?;
        let whole = &self.nodes[0].parts;
        let worth = |at: f64| {
            let (mut parts, mut sum) = (whole.clone(), 0.0);
            for &plane in std::iter::once(&Plane { axis, at }).chain(rest) {
                match parts.cut(plane) {
                    Some(cut) => parts = cut,
                    None => return f64::INFINITY,
                }
                sum += parts.sum();
            }
            sum
        };
        let tried =
            |at: &[f64]| -> Vec<(f64, f64)> { at.par_iter().map(|&at| (worth(at), at)).collect() };
        let better = |a: (f64, f64), b: (f64, f64)| if b.0 < a.0 { b } else { a };
        let whole = &whole.0[0];
        let (lo, hi) = bounds(whole.outer());
        let (lo, hi) = (lo[axis], hi[axis]);
        let step = step(lo, hi, PLANES, self.unit);
        let end = LEAST_STEP * self.unit;
        let mut from = (first - step).max(lo + end);
        let mut to = (first + step).min(hi - end);
        let mut best = (worth(first), first);
        for _ in 0..STEPS {
            let third = (to - from) / 3.0;
            let (low, high) = (from + third, to - third);
            let made = tried(&[low, high]);
            match made[0].0 < made[1].0 {
                true => to = high,
                false => from = low,
            }
            best = made.into_iter().fold(best, better);
        }
        // A plane through points of the surface leaves no sliver of what ends there.
        let near = best.1;
        let points = whole.surface_points().iter().map(|p| p[axis]);
        let below = points.clone().filter(|&at| at <= near).fold(lo, f64::max);
        let above = points.filter(|&at| at > near).fold(hi, f64::min);
        let ends = [below, above].into_iter();
        let ends = ends.filter(|&at| at > lo && at < hi && (at - near).abs() < step);
        let ends = tried(&ends.collect::<Vec<_>>());
        let (_, at) = ends.into_iter().fold(best, better);
        Some(Plane { axis, at })
    }
}
