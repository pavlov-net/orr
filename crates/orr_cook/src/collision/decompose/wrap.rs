//! One closed surface that no piece of itself crosses, around triangles that aren't one: that at
//! a distance from them, around all that no way from outside leads to.

use orr_math::DVec3;

use super::part::around;
use crate::bvh::Bvh;
use crate::foliage::math::bounds;
use crate::par::prelude::*;

/// Cells along the longest side of the triangles.
const CELLS: f64 = 100.0;
/// How far the surface stands off them, as a share of that side: 0.55 of a cell.
pub(super) const OFF: f64 = 0.55 / CELLS;

/// Where a line of [`hits`] stands in its cell: off the middle, where symmetric shapes have
/// edges.
const LINE: f64 = 0.537_7;

/// Whether the closed surface `triangles`, counter-clockwise from outside, needs wrapping: pieces
/// of it cross, touch or hold each other, or are sheets without thickness, along a grid of lines
/// across each axis.
pub(super) fn crosses(points: &[DVec3], triangles: &[[u32; 3]]) -> bool {
    (0..3).into_par_iter().any(|axis| {
        let lines = lines(points, triangles, axis);
        let mut thin = 0;
        for &(inside, far) in lines.iter().flatten() {
            match inside {
                0 | 1 if far => {}
                // The two sides of a sheet come in either order.
                1 | -1 if !far => thin += 1,
                _ => return true,
            }
        }
        // A line may pass as near to an edge as the sides of a sheet are, but few do.
        thin * 100 > lines.len()
    })
}

/// Whether the closed surface `triangles` holds something along those lines, whichever way its
/// pieces wind.
pub(super) fn holds(points: &[DVec3], triangles: &[[u32; 3]]) -> bool {
    (0..3).into_par_iter().any(|axis| {
        let lines = lines(points, triangles, axis);
        let through =
            |line: &&Vec<(i32, bool)>| line.iter().any(|&(inside, far)| inside != 0 && far);
        // Few do between the sides of a sheet, by rounding.
        lines.iter().filter(through).count() * 100 > lines.len()
    })
}

/// For each line of a grid across `axis` that meets the closed surface `triangles`: after each of
/// them, how many times it is inside, by the way they wind, and whether the next is farther than
/// rounding can take one.
fn lines(points: &[DVec3], triangles: &[[u32; 3]], axis: usize) -> Vec<Vec<(i32, bool)>> {
    let (lo, hi) = bounds(points.iter().copied());
    // Rounding to `f32` moves a point by less.
    let rounding = lo.abs().max(hi.abs()).max_element() * f64::from(f32::EPSILON);
    let mut hits = hits(points, triangles, axis, lo, hi - lo);
    hits.sort_unstable_by(|a, b| {
        let by = a.line.cmp(&b.line).then(a.along.total_cmp(&b.along));
        by.then(a.way.cmp(&b.way))
    });
    let lines = hits.chunk_by(|a, b| a.line == b.line).map(|line| {
        let mut inside = 0;
        let steps = line.iter().enumerate().map(|(k, hit)| {
            inside += hit.way;
            let next = line.get(k + 1).map_or(f64::INFINITY, |n| n.along);
            (inside, next - hit.along > rounding)
        });
        steps.collect()
    });
    lines.collect()
}

/// Where a line meets a triangle.
struct Hit {
    line: [u32; 2],
    along: f64,
    /// 1 where the line goes in there, and -1 where it comes out.
    way: i32,
}

/// Where the lines along `axis`, in a grid over the box at `lo` of `size`, meet `triangles`.
fn hits(points: &[DVec3], triangles: &[[u32; 3]], axis: usize, lo: DVec3, size: DVec3) -> Vec<Hit> {
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let count = (size / size.max_element() * CELLS).ceil();
    let step = size / count;
    let mut out = Vec::new();
    for t in triangles {
        let t @ [a, b, c] = t.map(|i| points[i as usize]);
        let (low, high) = (a.min(b).min(c), a.max(b).max(c));
        let first = ((low - lo) / step - LINE).floor().max(DVec3::ZERO);
        let last = ((high - lo) / step - LINE).ceil().min(count - 1.0);
        let n = (b - a).cross(c - a);
        for i in first[u] as u32..(last[u] + 1.0) as u32 {
            for j in first[v] as u32..(last[v] + 1.0) as u32 {
                let mut p = a;
                p[u] = lo[u] + (f64::from(i) + LINE) * step[u];
                p[v] = lo[v] + (f64::from(j) + LINE) * step[v];
                let way = -around(axis, t, p, DVec3::ONE);
                if way != 0 {
                    let along = a[axis] - n.dot(p - a) / n[axis];
                    out.push(Hit {
                        line: [i, j],
                        along: along.clamp(low[axis], high[axis]),
                        way,
                    });
                }
            }
        }
    }
    out
}

/// The surface [`OFF`] off the triangles of `near`, which the box from `lo` to `hi` holds, by
/// surface nets.
pub(super) fn wrapped(near: &Bvh, lo: DVec3, hi: DVec3) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let size = (hi - lo).max_element();
    let step = size / CELLS;
    let off = OFF * size;
    // Two nodes beyond them on each side.
    let from = lo - 2.0 * step;
    let count: [usize; 3] = ((hi - lo) / step).ceil().to_array().map(|n| n as usize + 5);
    let strides = [1, count[0], count[0] * count[1]];
    let node = |at: [usize; 3]| (0..3).map(|k| at[k] * strides[k]).sum::<usize>();
    let at = |n: usize| [n % count[0], n / strides[1] % count[1], n / strides[2]];
    let place = |at: [usize; 3]| from + DVec3::from(at.map(|n| n as f64)) * step;
    // Known as far as a step from inside the surface leads.
    let nodes = (0..strides[2] * count[2]).into_par_iter();
    let distance = nodes.map(|n| near.nearest(place(at(n)), off + step));
    let distance: Vec<f64> = distance.collect();
    let mut outside = vec![false; distance.len()];
    outside[0] = true;
    let mut left = vec![0];
    while let Some(n) = left.pop() {
        for ((at, count), stride) in at(n).into_iter().zip(count).zip(strides) {
            let down = (at > 0).then(|| n - stride);
            let up = (at + 1 < count).then(|| n + stride);
            for n in down.into_iter().chain(up) {
                if !outside[n] && distance[n] > off {
                    outside[n] = true;
                    left.push(n);
                }
            }
        }
    }
    // A point for each cell the surface passes, in the middle of where it crosses the cell's
    // edges, and a square of four of them for each step of the grid that it crosses.
    let mut points = Vec::new();
    let mut held = vec![None; distance.len()];
    let mut point = |cell: [usize; 3]| {
        *held[node(cell)].get_or_insert_with(|| {
            let (mut sum, mut crossed) = (DVec3::ZERO, 0.0);
            for axis in 0..3 {
                for side in 0..4 {
                    let mut a = cell;
                    a[(axis + 1) % 3] += side & 1;
                    a[(axis + 2) % 3] += side >> 1;
                    let mut b = a;
                    b[axis] += 1;
                    let (i, j) = (node(a), node(b));
                    if outside[i] != outside[j] {
                        let along = (distance[i] - off) / (distance[i] - distance[j]);
                        sum += place(a).lerp(place(b), along);
                        crossed += 1.0;
                    }
                }
            }
            points.push(sum / crossed);
            points.len() as u32 - 1
        })
    };
    let mut out = Vec::new();
    for n in 0..distance.len() {
        let at = at(n);
        for axis in 0..3 {
            // The nodes on the sides of the grid are outside.
            if at[axis] + 1 == count[axis] || outside[n] == outside[n + strides[axis]] {
                continue;
            }
            let [a, b, c, d] = [[1, 1], [0, 1], [0, 0], [1, 0]].map(|[u, v]| {
                let mut cell = at;
                cell[(axis + 1) % 3] -= u;
                cell[(axis + 2) % 3] -= v;
                point(cell)
            });
            match outside[n] {
                false => out.extend([[a, b, c], [a, c, d]]),
                true => out.extend([[a, c, b], [a, d, c]]),
            }
        }
    }
    (points, out)
}
