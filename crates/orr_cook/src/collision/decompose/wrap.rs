//! One closed surface that no piece of itself crosses, around triangles that aren't one: that at
//! a distance from them, around all that no way from outside leads to.

use orr_math::DVec3;

use super::part::turn;
use crate::bvh::closest_on_triangle;
use crate::foliage::math::bounds;
use crate::par::prelude::*;

/// Cells along the longest side of the triangles.
const CELLS: f64 = 100.0;
/// How far the surface stands off them, as a share of half their longest side: 0.55 of a cell.
pub(super) const OFF: f64 = 0.55 * 2.0 / CELLS;

/// Where a line of [`hits`] stands in its cell: off the middle, where symmetric shapes have
/// edges.
const LINE: f64 = 0.537_7;

/// Whether the closed surface `triangles`, counter-clockwise from outside, needs wrapping: pieces
/// of it cross, touch or hold each other, or are sheets without thickness, along a grid of lines
/// across each axis.
pub(super) fn crosses(points: &[DVec3], triangles: &[[u32; 3]]) -> bool {
    let (lo, hi) = bounds(points.iter().copied());
    // More than rounding to `f32` moves a point by.
    let rounding = lo.abs().max(hi.abs()).max_element() * f64::from(f32::EPSILON);
    (0..3).into_par_iter().any(|axis| {
        let mut hits = hits(points, triangles, axis, lo, hi - lo);
        hits.sort_unstable_by(|a, b| {
            let by = a.line.cmp(&b.line).then(a.along.total_cmp(&b.along));
            by.then(a.way.cmp(&b.way))
        });
        let (mut lines, mut thin) = (0, 0);
        for line in hits.chunk_by(|a, b| a.line == b.line) {
            lines += 1;
            let mut around = 0;
            for (k, hit) in line.iter().enumerate() {
                around += hit.way;
                let next = line.get(k + 1).map_or(f64::INFINITY, |n| n.along);
                let far = next - hit.along > rounding;
                match around {
                    0 | 1 if far => {}
                    // The two sides of a sheet come in either order.
                    1 | -1 if !far => thin += 1,
                    _ => return true,
                }
            }
        }
        // A line may pass as near to an edge as the sides of a sheet are, but few do.
        thin * 100 > lines
    })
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
        let [a, b, c] = t.map(|i| points[i as usize]);
        let (low, high) = (a.min(b).min(c), a.max(b).max(c));
        let first = ((low - lo) / step - LINE).floor().max(DVec3::ZERO);
        let last = ((high - lo) / step - LINE).ceil().min(count - 1.0);
        let n = (b - a).cross(c - a);
        for i in first[u] as u32..(last[u] + 1.0) as u32 {
            for j in first[v] as u32..(last[v] + 1.0) as u32 {
                let mut p = a;
                p[u] = lo[u] + (f64::from(i) + LINE) * step[u];
                p[v] = lo[v] + (f64::from(j) + LINE) * step[v];
                let turns = [[a, b], [b, c], [c, a]];
                let turns = turns.map(|[a, b]| turn(axis, [a, b, p], DVec3::ONE) > 0.0);
                if turns[0] == turns[1] && turns[1] == turns[2] {
                    let along = a[axis] - n.dot(p - a) / n[axis];
                    out.push(Hit {
                        line: [i, j],
                        along: along.clamp(low[axis], high[axis]),
                        way: if turns[0] { -1 } else { 1 },
                    });
                }
            }
        }
    }
    out
}

/// The surface [`OFF`] off `triangles`, which the box from `lo` to `hi` holds, by surface nets.
pub(super) fn wrapped(
    triangles: &[[DVec3; 3]],
    lo: DVec3,
    hi: DVec3,
) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let unit = (hi - lo).max_element() / 2.0;
    let step = 2.0 * unit / CELLS;
    let off = OFF * unit;
    // Two nodes beyond them on each side.
    let from = lo - 2.0 * step;
    let count: [usize; 3] = ((hi - lo) / step).ceil().to_array().map(|n| n as usize + 5);
    let strides = [1, count[0], count[0] * count[1]];
    let node = |at: [usize; 3]| (0..3).map(|k| at[k] * strides[k]).sum::<usize>();
    let place = |at: [usize; 3]| from + DVec3::from(at.map(|n| n as f64)) * step;
    // Known as far as a step from inside the surface leads.
    let reach = off + step;
    let mut distance = vec![reach; strides[2] * count[2]];
    let layers = distance.par_chunks_mut(strides[2]).enumerate();
    layers.for_each(|(z, layer)| {
        for &[a, b, c] in triangles {
            let first = ((a.min(b).min(c) - reach - from) / step).ceil();
            let last = ((a.max(b).max(c) + reach - from) / step).floor();
            if (z as f64) < first.z || z as f64 > last.z {
                continue;
            }
            let n = (b - a).cross(c - a).normalize_or_zero();
            for y in first.y.max(0.0) as usize..(last.y as usize + 1).min(count[1]) {
                for x in first.x.max(0.0) as usize..(last.x as usize + 1).min(count[0]) {
                    let p = place([x, y, z]);
                    if n.dot(p - a).abs() < reach {
                        let [u, v, w] = closest_on_triangle(p, [a, b, c]);
                        let nearest = &mut layer[x + y * count[0]];
                        *nearest = nearest.min(p.distance(a * u + b * v + c * w));
                    }
                }
            }
        }
    });
    let mut outside = vec![false; distance.len()];
    outside[0] = true;
    let mut left = vec![0];
    while let Some(n) = left.pop() {
        for (k, &stride) in strides.iter().enumerate() {
            let at = n / stride % count[k];
            let down = (at > 0).then(|| n - stride);
            let up = (at + 1 < count[k]).then(|| n + stride);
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
        let at = [n % count[0], n / strides[1] % count[1], n / strides[2]];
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
