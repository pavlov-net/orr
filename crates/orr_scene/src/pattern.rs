//! The tessellation pattern table, which the build script writes out for the GPU.
//!
//! A pattern dices a triangle with odd segment counts on its edges v0-v1, v1-v2 and v2-v0, each
//! from 1 to `MAX_DICE`, around an even triangle grid of an odd count of its own. Each count comes
//! from a fractional factor `t` (fixed point, `FACTOR_ONE` per segment) as the smallest odd number
//! `n` at or above it: an edge has `n - 2` segments of length `1 / t` and two shorter ones beside
//! the middle segment, which shrink to nothing as `t` falls to `n - 2`, where the pattern turns
//! into the one with `n - 2` segments. Points move continuously as factors change, and an edge's
//! points depend only on its own factor.
//!
//! The grid inside is a triangle of `m` segments per side as rings: ring `r` lies `r` full segments
//! in from every edge and has `m - 3 r` segments per side, two of them short, beside their middle.
//! With the edges' counts at `m` too, all triangles but the short ones are alike. The innermost ring
//! has two segments per side, one, or none, a point. As the short ones shrink, one of two falls into
//! a point as its sides do, one of one opens into the middles of the ring around it, which has two
//! then, and a point goes into a corner of the ring around it, which has one.
//!
//! Between two rings each corner of the inner one takes the outer ring's corner, and the segments
//! between them alternate from both corners on for as long as both sides have some, so whatever the
//! two counts are, two segments that shrink to nothing at the middle leave the pattern without them.
//!
//! A thin triangle has nothing inside, a count of 1: triangles alternate between its two longest edges
//! from the corner they share. Points inside it would lie almost on its edges. Which edge is the short
//! one is part of the pattern, as the counts do not tell: the short edge may ask for the most segments,
//! and triangles that run between it and a long one would be as long as that. These patterns do not
//! turn into each other: what their triangles move by from one to the next is as small as they are thin.
//!
//! The table holds topology only: per vertex a key (`KEY_*`) naming its ring, side and
//! index, from which `weights` places it at given factors. Weights are barycentrics in units
//! of `1 / BARY_ONE`, computed in integers, so the GPU and the CPU agree bit for bit, and
//! edge points are quantized from whichever end is nearer, so the patch on the other side
//! of an edge, walking it the other way, gives its two corners the same weights. Subpatches
//! of splits nest, and near a change of count they are thin, so weights have 30 bits.

use std::collections::HashMap;

/// The largest count: the pattern of 11 segments everywhere has 121 triangles.
const MAX_DICE: u32 = 11;
/// The most vertices of a pattern: room for this many for each of a tessellated entry's
/// [`max_clusters`](crate::ProducerDesc::max_clusters) holds any that aren't batches.
pub const MAX_VERTICES: u32 = (MAX_DICE + 1) * (MAX_DICE + 2) / 2;
/// Barycentric 1.
pub const BARY_ONE: u32 = 1 << 30;
/// A pattern's own weights are multiples of this.
const PATTERN_STEP: u32 = 1 << 6;
/// Edge factor 1 in fixed point.
const FACTOR_ONE: u32 = 4096;
/// Odd counts per edge.
const COUNTS: u32 = MAX_DICE.div_ceil(2);
/// What a triangle may have inside: nothing, by which of its edges is the short one, or a grid of an
/// odd count from three.
const INSIDES: u32 = COUNTS + 2;
/// Patterns in the table, one per triple of odd counts and what is inside.
pub(crate) const PATTERNS: usize = (COUNTS * COUNTS * COUNTS * INSIDES) as usize;

/// Vertex keys: kind in bits 0-1, corner, edge or side in bits 2-3, ring in bits 4-7 and
/// the index along the edge or side from bit 8.
const KEY_CORNER: u32 = 0;
const KEY_EDGE: u32 = 1;
const KEY_RING: u32 = 2;

/// One pattern of the table: its counts, a key per vertex and triangles of cluster-local
/// corners. A generated cluster's vertex `i` lies at pattern vertex `i` of its subpatch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pattern {
    /// Odd segment counts on its edges v0-v1, v1-v2 and v2-v0, and of the grid inside, 1 for nothing.
    pub counts: [u32; 4],
    /// With nothing inside, the short edge.
    pub short: usize,
    /// Per vertex, its key, naming its ring, side and index.
    pub keys: Vec<u32>,
    /// Triangles of cluster-local corners.
    pub triangles: Vec<[u8; 3]>,
}

impl Pattern {
    /// Each vertex's barycentrics at fixed-point `factors`, of the edges and inside, whose counts
    /// are this pattern's.
    pub fn weights(&self, factors: [u32; 4]) -> Vec<[u32; 3]> {
        assert_eq!(
            factors.map(factor_count),
            self.counts,
            "factors {factors:?}"
        );
        self.keys.iter().map(|&k| weights(k, factors)).collect()
    }

    /// Each vertex's barycentrics in the patch triangle when the pattern dices a subpatch
    /// with `corners` (`w1, w2` each) and corner `zeros` (the tessellator's `zeros`
    /// words), as the tessellator places them.
    pub fn place(&self, factors: [u32; 4], corners: [u32; 6], zeros: u32) -> Vec<[u32; 3]> {
        let w = self.weights(factors);
        let corners = [0, 1, 2].map(|i| {
            let (w1, w2) = (corners[2 * i], corners[2 * i + 1]);
            [BARY_ONE - w1 - w2, w1, w2]
        });
        self.keys
            .iter()
            .zip(w)
            .map(|(&k, w)| place(w, corners, vertex_zeros(k, zeros)))
            .collect()
    }
}

/// The zero weights of the pattern vertex with `key` from its subpatch's corner `zeros`:
/// a corner's own, those shared by both ends of the subpatch edge it lies on, else none.
fn vertex_zeros(key: u32, zeros: u32) -> u32 {
    let e = (key >> 2) & 3;
    let corner = |c: u32| (zeros >> (3 * c)) & 7;
    match key & 3 {
        KEY_CORNER => corner(e),
        KEY_EDGE => corner(e) & corner((e + 1) % 3),
        _ => 0,
    }
}

/// `s / BARY_ONE` rounded so that $r(s) + r(\mathit{BARY\_ONE}^2 - s) = \mathit{BARY\_ONE}$.
fn round_symmetric(s: u64) -> u32 {
    const ONE: u64 = BARY_ONE as u64;
    if s <= ONE / 2 * ONE {
        ((s + ONE / 2) / ONE) as u32
    } else {
        (ONE - (ONE * ONE - s + ONE / 2) / ONE) as u32
    }
}

/// The point at subpatch weights `w` in the patch triangle's weights: composed with the
/// subpatch's `corners`, then each weight that is not zero by construction (`zeros`) but
/// rounds to zero takes a unit from the largest, so only points on a patch edge lie on it.
fn place(w: [u32; 3], corners: [[u32; 3]; 3], zeros: u32) -> [u32; 3] {
    let s = |k: usize| {
        (0..3)
            .map(|i| u64::from(w[i]) * u64::from(corners[i][k]))
            .sum()
    };
    let (w1, w2) = (round_symmetric(s(1)), round_symmetric(s(2)));
    let mut out = [BARY_ONE - w1 - w2, w1, w2];
    for j in 0..3 {
        if out[j] == 0 && zeros & 1 << j == 0 {
            let most = (0..3).fold(0, |m, k| if out[k] > out[m] { k } else { m });
            out[most] -= 1;
            out[j] = 1;
        }
    }
    out
}

/// The odd segment count of fixed-point factor `q`, at least [`FACTOR_ONE`].
fn factor_count(q: u32) -> u32 {
    2 * ((q + FACTOR_ONE - 1) / (2 * FACTOR_ONE)) + 1
}

/// The pattern that dices fixed-point `factors`, of the edges, each from one segment to the most a
/// pattern takes, and inside, above one segment or, with nothing there, the short edge.
pub fn factor_pattern(factors: [u32; 4]) -> Pattern {
    let short = if factors[3] < 3 { factors[3] } else { 0 };
    generate(factors.map(factor_count), short as usize)
}

/// Table entry `i`.
pub(crate) fn entry(i: usize) -> Pattern {
    let (edges, inside) = (i as u32 / INSIDES, i as u32 % INSIDES);
    let [a, b, c] = [2, 1, 0].map(|k| 2 * (edges / COUNTS.pow(k) % COUNTS) + 1);
    match inside {
        0..3 => generate([a, b, c, 1], inside as usize),
        _ => generate([a, b, c, 2 * inside - 3], 0),
    }
}

/// Segment lengths at factor `q` of count `n`: full, then short.
fn lengths(n: u32, q: u32) -> (u32, u32) {
    let short = if n >= 3 { q - (n - 2) * FACTOR_ONE } else { 0 };
    (2 * FACTOR_ONE, short)
}

/// How far point `k` of a side of `c` segments lies along it.
fn along(c: u32, k: u32, (full, short): (u32, u32)) -> u32 {
    if c < 2 {
        return k * full;
    }
    let shorts = u32::from(k > (c - 2) / 2) + u32::from(k > c.div_ceil(2));
    (k - shorts) * full + shorts * short
}

/// `num / den` in multiples of `PATTERN_STEP`, rounded half up.
fn scaled(num: u32, den: u32) -> u32 {
    let (num, den) = (u64::from(num), u64::from(den));
    let one = u64::from(BARY_ONE / PATTERN_STEP);
    ((2 * one * num + den) / (2 * den)) as u32 * PATTERN_STEP
}

/// The weight point `s` of an edge with factor `q` gives the edge's far corner, quantized
/// from whichever end is nearer.
fn edge_weight(s: u32, q: u32) -> u32 {
    let n = factor_count(q);
    let l = lengths(n, q);
    let total = along(n, n, l);
    if 2 * s < n {
        scaled(along(n, s, l), total)
    } else {
        BARY_ONE - scaled(along(n, n - s, l), total)
    }
}

/// The barycentrics of the vertex with `key` at fixed-point `factors`.
fn weights(key: u32, factors: [u32; 4]) -> [u32; 3] {
    let e = ((key >> 2) & 3) as usize;
    let r = (key >> 4) & 15;
    let k = key >> 8;
    let mut w = [0u32; 3];
    match key & 3 {
        KEY_CORNER => w[e] = BARY_ONE,
        KEY_EDGE => {
            let x = edge_weight(k, factors[e]);
            w[e] = BARY_ONE - x;
            w[(e + 1) % 3] = x;
        }
        _ => {
            let n = factor_count(factors[3]);
            let l = lengths(n, factors[3]);
            let (full, short) = l;
            let total = along(n, n, l);
            // How far the point lies from corner `e` of a ring toward the two others.
            let (ring, next, last) = match n - 3 * r {
                0 => (r - 1, short, short),
                1 => (r - 1, full, short),
                side => (r, along(side, k, l), 0),
            };
            let mut x = [0; 3];
            x[(e + 1) % 3] = ring * full + next;
            x[(e + 2) % 3] = ring * full + last;
            let step = PATTERN_STEP;
            x[e] = total - x[(e + 1) % 3] - x[(e + 2) % 3];
            let w1 = scaled(x[1], total).clamp(step, BARY_ONE - 2 * step);
            let w2 = scaled(x[2], total).clamp(step, BARY_ONE - step - w1);
            w = [BARY_ONE - w1 - w2, w1, w2];
        }
    }
    w
}

fn corner_key(c: usize) -> u32 {
    KEY_CORNER | (c as u32) << 2
}

/// The pattern of odd counts `n`, of the edges and inside, where nothing is inside for a triangle whose
/// short edge is `short`.
fn generate(n: [u32; 4], short: usize) -> Pattern {
    assert!(
        n.iter().all(|&c| c % 2 == 1 && c <= MAX_DICE),
        "counts {n:?}"
    );
    let [_, _, _, inside] = n;
    // Point `k` of edge `e`, from corner `e`.
    let edge = |e: usize, k: u32| {
        if k == 0 {
            corner_key(e)
        } else if k == n[e] {
            corner_key((e + 1) % 3)
        } else {
            KEY_EDGE | (e as u32) << 2 | k << 8
        }
    };
    // Point `k` of side `e` of ring `r`, from the ring's corner `e`.
    let ring = |r: u32, e: usize, k: u32| {
        let side = inside - 3 * r;
        let (e, k) = match (side, k == side) {
            (0, _) => (0, 0),
            (_, true) => ((e + 1) % 3, 0),
            _ => (e, k),
        };
        KEY_RING | (e as u32) << 2 | r << 4 | k << 8
    };

    let mut keys: Vec<u32> = Vec::from_fn(3, corner_key);
    let mut at: HashMap<u32, u8> = keys
        .iter()
        .enumerate()
        .map(|(i, &k)| (k, i as u8))
        .collect();
    let mut triangles = Vec::new();
    let mut push = |t: [u32; 3]| {
        let t = t.map(|key| {
            *at.entry(key).or_insert_with(|| {
                keys.push(key);
                (keys.len() - 1) as u8
            })
        });
        if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
            triangles.push(t);
        }
    };
    if n[..3] == [1; 3] {
        push([0, 1, 2].map(corner_key));
        return Pattern {
            counts: n,
            short,
            keys,
            triangles,
        };
    }
    if inside == 1 {
        // The corner across from the short edge.
        let c = (short + 2) % 3;
        let (a, b, k) = (n[c], n[(c + 2) % 3], n[short]);
        let along = |i: u32| edge(c, i);
        let across = |j: u32| edge((c + 2) % 3, b - j);
        let end = |t: u32| edge(short, t);
        if k > 1 && a == 1 && b == 1 {
            for t in 0..k {
                push([along(0), end(t), end(t + 1)]);
            }
            return Pattern {
                counts: n,
                short,
                keys,
                triangles,
            };
        }
        // All the way where the short edge or the long one is one segment, else to the point before its
        // end.
        let last = |long: u32| if k == 1 || long == 1 { long } else { long - 1 };
        let (last_a, last_b) = (last(a), last(b));
        push([along(0), along(1), across(1)]);
        let (mut i, mut j) = (1, 1);
        while i < last_a || j < last_b {
            // Whichever has come less far, of its length.
            if j == last_b || (i < last_a && i * b <= j * a) {
                push([along(i), along(i + 1), across(j)]);
                i += 1;
            } else {
                push([along(i), across(j + 1), across(j)]);
                j += 1;
            }
        }
        if k > 1 {
            // Half from either, or all from the one that is not at the short edge's end.
            let half = match (a, b) {
                (1, _) => 0,
                (_, 1) => k,
                _ => k.div_ceil(2),
            };
            for t in 0..k {
                let from = if t < half { along(i) } else { across(j) };
                push([from, end(t), end(t + 1)]);
            }
            push([along(i), end(half), across(j)]);
        }
        return Pattern {
            counts: n,
            short,
            keys,
            triangles,
        };
    }
    // What lies between a ring of `outer` points, `counts` segments per side, and the ring of
    // `inner` ones inside it, of `side` segments.
    let mut between = |counts: [u32; 3],
                       outer: &dyn Fn(usize, u32) -> u32,
                       side: u32,
                       inner: &dyn Fn(usize, u32) -> u32| {
        // The outer points that the inner side's corners see. Those of a single segment are what
        // the two inner ones of three become as its short ones shrink: its ends.
        let first = |e: usize| u32::from(counts[e] > 1);
        let last = |e: usize| counts[e] - u32::from(counts[e] > 1);
        for e in 0..3 {
            let before = (e + 2) % 3;
            let near = [outer(e, first(e)), outer(before, last(before))];
            push([outer(e, 0), near[0], near[1]]);
            push([near[0], inner(e, 0), near[1]]);
            let (from, to) = (first(e), last(e));
            let (mut o, mut i) = (from, 0);
            // Outer and inner segments in turn from both ends, and an outer one in the middle
            // where their count is odd, else an inner one.
            let halves = [(to - from) / 2, side / 2];
            let steps: Vec<bool> = (0..halves[0].max(halves[1]))
                .flat_map(|k| {
                    [
                        (k < halves[0]).then_some(true),
                        (k < halves[1]).then_some(false),
                    ]
                })
                .flatten()
                .collect();
            let middle = (to - from) % 2 == 1;
            for out in steps
                .iter()
                .copied()
                .chain([middle])
                .chain(steps.iter().rev().copied())
            {
                if out {
                    push([outer(e, o), outer(e, o + 1), inner(e, i)]);
                    o += 1;
                } else {
                    push([outer(e, o), inner(e, i + 1), inner(e, i)]);
                    i += 1;
                }
            }
            assert_eq!([o, i], [to, side], "counts {n:?}");
        }
    };
    let rings = inside / 3;
    between([n[0], n[1], n[2]], &edge, inside - 3, &|e, k| ring(1, e, k));
    for r in 1..rings {
        let side = inside - 3 * r;
        between([side; 3], &|e, k| ring(r, e, k), side - 3, &|e, k| {
            ring(r + 1, e, k)
        });
    }
    match inside - 3 * rings {
        0 => {}
        1 => push([0, 1, 2].map(|e| ring(rings, e, 0))),
        _ => {
            for e in 0..3 {
                push([
                    ring(rings, e, 0),
                    ring(rings, e, 1),
                    ring(rings, (e + 2) % 3, 1),
                ]);
            }
            push([0, 1, 2].map(|e| ring(rings, e, 1)));
        }
    }
    Pattern {
        counts: n,
        short,
        keys,
        triangles,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    /// The patterns of the table.
    fn table() -> impl Iterator<Item = Pattern> {
        (0..PATTERNS).map(entry)
    }

    /// Twice the signed area of triangle `t` in barycentric units.
    fn area(w: &[[u32; 3]], t: [u8; 3]) -> i64 {
        let v = t.map(|c| w[c as usize].map(i64::from));
        (v[1][1] - v[0][1]) * (v[2][2] - v[0][2]) - (v[2][1] - v[0][1]) * (v[1][2] - v[0][2])
    }

    fn uniform(n: [u32; 4]) -> [u32; 4] {
        n.map(|c| c * FACTOR_ONE)
    }

    /// Factors of counts `n`, each with some fraction, and the least that fit within them where
    /// only the short segments are left to grow.
    fn fractional(n: [u32; 4], seed: u32) -> [u32; 4] {
        let mut s = seed.wrapping_mul(0x9e37_79b9) | 1;
        let mut q = n.map(|c| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            if c == 1 {
                FACTOR_ONE
            } else {
                (c - 2) * FACTOR_ONE + 1 + s % (2 * FACTOR_ONE)
            }
        });
        let most = q[0].max(q[1]).max(q[2]);
        if n[3] == 3 {
            q[3] = q[3].max(most.min(3 * FACTOR_ONE));
        }
        q
    }

    /// Whether the grid inside at factors `q` leaves the points nearest the corners room, as the
    /// tessellator chooses it (`fit_inside`): its corners lie past the line between them.
    fn fits(q: [u32; 4]) -> bool {
        let first = [0, 1, 2].map(|e| {
            let n = factor_count(q[e]);
            let l = lengths(n, q[e]);
            f64::from(along(n, u32::from(n > 1), l)) / f64::from(along(n, n, l))
        });
        let depth = f64::from(FACTOR_ONE) / f64::from(q[3]);
        (0..3).all(|e| {
            let (a, b) = (first[e], first[(e + 2) % 3]);
            factor_count(q[e]) == 1
                || factor_count(q[(e + 2) % 3]) == 1
                || factor_count(q[3]) <= 3
                || 0.9 * (depth / a + depth / b) >= 1.0
        })
    }

    #[test]
    fn every_pattern_triangulates_its_triangle_at_any_factors_that_fit() {
        let whole = i64::from(BARY_ONE) * i64::from(BARY_ONE);
        let most = table().map(|p| p.keys.len()).max();
        assert_eq!(most, Some(MAX_VERTICES as usize));
        for p in table() {
            let n = p.counts;
            assert!(p.triangles.len() <= 128, "{n:?}");
            for seed in 0..8 {
                let f = if seed == 0 {
                    uniform(n)
                } else {
                    fractional(n, seed)
                };
                if !fits(f) {
                    continue;
                }
                let w = p.weights(f);
                let mut sum = 0;
                let mut edges: HashMap<(u8, u8), i32> = HashMap::new();
                for &t in &p.triangles {
                    let a = area(&w, t);
                    // Triangles beside a short segment may round to nothing, never fold.
                    assert!(
                        if seed == 0 { a > 0 } else { a >= 0 },
                        "{n:?} at {f:?}: triangle {t:?} has area {a}"
                    );
                    sum += a;
                    for e in 0..3 {
                        let (x, y) = (t[e], t[(e + 1) % 3]);
                        *edges.entry((x.min(y), x.max(y))).or_default() +=
                            if x < y { 1 } else { -1 };
                    }
                }
                assert_eq!(sum, whole, "{n:?}");
                // Inner edges are walked once each way; only the boundary is walked once.
                let boundary = edges.values().filter(|&&k| k != 0).count() as u32;
                assert_eq!(boundary, n[..3].iter().sum::<u32>(), "{n:?}");
                assert!(edges.values().all(|k| k.abs() <= 1), "{n:?}");
            }
        }
    }

    /// With as many segments on its edges as inside, a pattern is an even grid.
    #[test]
    fn a_pattern_of_one_count_is_an_even_grid() {
        for n in (3..=MAX_DICE).step_by(2) {
            let p = generate([n; 4], 0);
            assert_eq!(p.triangles.len() as u32, n * n);
            let w = p.weights(uniform([n; 4]));
            let even = f64::from(BARY_ONE).powi(2) / f64::from(n * n);
            for &t in &p.triangles {
                let a = area(&w, t) as f64;
                assert!(
                    (a / even - 1.0).abs() < 1e-4,
                    "{n}: {t:?} has {a} of {even}"
                );
            }
        }
    }

    /// In a triangle all but closed at its short edge, whatever that asks for, no triangle reaches
    /// farther along than to the next points of the two long edges.
    #[test]
    fn triangles_with_nothing_inside_are_as_short_as_the_long_edges_segments() {
        for p in table().filter(|p| p.counts[3] == 1) {
            let n = p.counts;
            let long = [1, 2].map(|k| n[(p.short + k) % 3]);
            let apex = (p.short + 2) % 3;
            let w = p.weights(uniform(n));
            let most = 1.0 / f64::from(long[0]) + 1.0 / f64::from(long[1]);
            for t in &p.triangles {
                let far = t.map(|c| 1.0 - f64::from(w[c as usize][apex]) / f64::from(BARY_ONE));
                let along =
                    far.into_iter().fold(0.0, f64::max) - far.into_iter().fold(1.0, f64::min);
                assert!(along < most + 1e-6, "{n:?}, short {}: {along}", p.short);
            }
        }
    }

    #[test]
    fn edge_points_depend_only_on_their_edge_and_agree_from_either_end() {
        for p in table() {
            let n = p.counts;
            for seed in 0..4 {
                let f = fractional(n, seed);
                let mut on = [Vec::new(), Vec::new(), Vec::new()];
                for w in p.weights(f) {
                    for e in 0..3 {
                        if w[(e + 2) % 3] == 0 {
                            on[e].push(w[(e + 1) % 3]);
                        }
                    }
                }
                for (e, mut got) in on.into_iter().enumerate() {
                    got.sort_unstable();
                    let want: Vec<u32> = (0..=n[e]).map(|s| edge_weight(s, f[e])).collect();
                    assert_eq!(got, want, "{n:?} edge {e}");
                    for s in 0..=n[e] {
                        assert_eq!(edge_weight(s, f[e]) + edge_weight(n[e] - s, f[e]), BARY_ONE);
                    }
                }
            }
        }
    }

    /// The triangles of `p` at `f` with more than a sliver of area, as their corners'
    /// weights.
    fn solid(p: &Pattern, f: [u32; 4]) -> Vec<[[u32; 3]; 3]> {
        let w = p.weights(f);
        p.triangles
            .iter()
            .filter(|&&t| area(&w, t) > 1 << 48)
            .map(|t| t.map(|c| w[c as usize]))
            .collect()
    }

    fn near(a: [u32; 3], b: [u32; 3]) -> bool {
        (0..3).all(|k| a[k].abs_diff(b[k]) <= 1 << 18)
    }

    /// Whether `set` holds a triangle with the corners of `t` in the same cyclic order.
    fn holds(set: &[[[u32; 3]; 3]], t: [[u32; 3]; 3]) -> bool {
        set.iter()
            .any(|s| (0..3).any(|r| (0..3).all(|k| near(s[(k + r) % 3], t[k]))))
    }

    #[test]
    fn factors_falling_to_the_next_count_down_turn_into_its_pattern() {
        let table: Vec<_> = table().collect();
        let index = |n: [u32; 4]| {
            let edges = n[..3].iter().fold(0, |i, c| i * COUNTS + (c - 1) / 2);
            let inside = if n[3] == 1 { 0 } else { n[3].div_ceil(2) + 1 };
            (edges * INSIDES + inside) as usize
        };
        for p in table.iter().filter(|p| p.counts[3] > 1) {
            let n = p.counts;
            // Every set of factors of more than one segment falls together.
            for set in 1..16u32 {
                if (0..4).any(|e| set & 1 << e != 0 && n[e] < 3) {
                    continue;
                }
                let mut coarse = n;
                let mut f = uniform(n);
                for e in (0..4).filter(|e| set & 1 << e != 0) {
                    coarse[e] -= 2;
                    f[e] = coarse[e] * FACTOR_ONE + 1;
                }
                // The grid inside goes when every edge is one segment, and not before.
                if (coarse[3] == 1) != (coarse[..3] == [1; 3]) || !fits(uniform(coarse)) {
                    continue;
                }
                let fine = solid(p, f);
                let want = solid(&table[index(coarse)], uniform(coarse));
                assert_eq!(fine.len(), want.len(), "{n:?} to {coarse:?}");
                for (k, &t) in fine.iter().enumerate() {
                    // Most lie at the same place in both.
                    let found = holds(&want[k..=k], t) || holds(&want, t);
                    assert!(found, "{n:?} to {coarse:?}: {t:?}");
                }
            }
        }
    }
}
