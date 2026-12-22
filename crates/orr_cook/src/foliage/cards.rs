//! Opacity-micromap cards: van Antwerpen et al., "Real-time Path Tracing of Massive Dynamic
//! Foliage" (HPG 2026) §6.2.
//!
//! A simplified mesh splits top-down into chunks, each bounded by the oriented box of its
//! corners' principal axes, until a chunk's proxy error, the farthest any of its triangles lies
//! from the cards that would replace it, is below the bound. A node splits where a sweep along
//! each of its principal axes finds the least `N_L·V_L + N_R·V_R`: the halves' triangle counts
//! times the volumes of their boxes in the node's frame, each extent at least the bound. Each
//! chunk within the bound then either keeps its triangles or turns into a cross of three
//! perpendicular cards through its box's center in its box's frame, whichever costs fewer bytes:
//! each card the equilateral triangle that encloses the box's footprint on it. Each card triangle
//! projects onto all three cards, so the proxy error is the box's largest half extent. A card's
//! micromap level gives it 16 shading fragments per pixel where the cards stand in.
//!
//! [`proxy`] is the coarsest level: the same cross over a whole plant's box, along its axes.

use orr_math::DVec3;
use orr_pack::cards::CARD_SUPER_SAMPLE;

use super::levels::{
    CBLAS_CLUSTER_BYTES, CLAS_CARD_BYTES, CLAS_TRIANGLE_BYTES, MICROMAP_HEADER_BYTES,
    TRIANGLES_PER_CLAS,
};
use super::math::{bounds, covariance, eigen};

/// Deepest micromap level: Vulkan's limit for 2-state micromaps, and the sample's.
pub(crate) const MAX_LEVEL: u32 = 12;

/// Shading fragments per pixel a card has where it stands in, the paper's.
const FRAGMENTS_PER_PIXEL: f64 = 16.0;

/// Opacity levels below a shading fragment: `4^SUPER_SAMPLE` opacity states per fragment.
pub(crate) const SUPER_SAMPLE: u32 = CARD_SUPER_SAMPLE as u32;

/// Bits of card per fragment as orr stores them: outside its chunk's footprint its opacity states
/// in the page and in the built micromap and its share of an 8-byte record block per 32 fragments,
/// and inside it its two 8-byte records too.
const BITS_OUTER: f32 = 8.0 * 8.0 / 32.0 + 2.0 * (1u32 << (2 * SUPER_SAMPLE)) as f32;
const BITS_INNER: f32 = 2.0 * 8.0 * 8.0 + BITS_OUTER;

/// How cards are sized and priced.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CardSettings {
    /// The farthest a card may stand from a triangle it replaces, meters: chunks split until
    /// their proxy error is below it.
    pub(crate) bound: f64,
    /// Shading fragments per square meter of card.
    pub(crate) density: f64,
    /// Copies of the geometry placed: their triangles each cost, their micromaps are shared
    /// (the sample's `referenceCount`).
    pub(crate) copies: f64,
    /// Keep a chunk's triangles where that costs fewer bytes than cards.
    pub(crate) flatten: bool,
}

impl CardSettings {
    /// Cards within `bound` meters of the triangles they replace, standing in where the bound
    /// spans `pixels` pixels.
    pub(crate) fn new(bound: f64, pixels: f64) -> Self {
        let pixel = bound / pixels;
        Self {
            bound,
            density: FRAGMENTS_PER_PIXEL / (pixel * pixel),
            copies: 1.0,
            flatten: true,
        }
    }

    /// The settings for geometry placed `copies` times.
    pub(crate) fn placed(self, copies: u32) -> Self {
        Self {
            copies: f64::from(copies.max(1)),
            ..self
        }
    }

    /// Bytes of one card triangle: its cluster triangle in every copy and its micromap's
    /// metadata once.
    fn bytes_card(&self) -> f64 {
        CLAS_CARD_BYTES * self.copies + MICROMAP_HEADER_BYTES
    }

    /// Whole bytes of one kept source triangle of a geometry of `triangles`: its cluster
    /// triangle and its share of the clusters' entries in the cluster BLAS, in every copy, as
    /// `ommlod` prices it (`chooseOmmVsTriangles`, `bytesFromEstimate`).
    fn bytes_source(&self, triangles: u32) -> f64 {
        let t = f64::from(triangles);
        let clusters = (t + TRIANGLES_PER_CLAS - 1.0) / TRIANGLES_PER_CLAS;
        ((CLAS_TRIANGLE_BYTES + clusters * CBLAS_CLUSTER_BYTES / t) * self.copies).floor()
    }

    /// Shading level of a card of `fragments` ideal fragments, so its micromap level
    /// `level + SUPER_SAMPLE` stays within [`MAX_LEVEL`].
    fn level_of(fragments: f64) -> u32 {
        let f = fragments.clamp(1.0, 4f64.powi(MAX_LEVEL as i32));
        let level = (f.log2() / 2.0 + 0.5) as u32;
        level.min(MAX_LEVEL - SUPER_SAMPLE)
    }
}

/// One card triangle.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Card {
    pub(crate) corners: [[f32; 3]; 3],
    /// The chunk whose triangles the card's bake samples.
    pub(crate) group: u32,
    /// Shading level: `4^level` fragments. The micromap level adds
    /// [`SUPER_SAMPLE`].
    pub(crate) level: u32,
    /// Signed distances along the card's normal, from its plane, between which the chunk's
    /// triangles lie: the bake's ray span.
    pub(crate) distance: [f32; 2],
}

impl Card {
    fn new(corners: [DVec3; 3], group: u32, level: u32, distance: [f64; 2]) -> Self {
        Self {
            corners: corners.map(|c| c.as_vec3().to_array()),
            group,
            level,
            distance: distance.map(|d| d as f32),
        }
    }
}

/// A mesh as cards plus the triangles kept where cards cost more.
#[derive(Clone, Debug, Default)]
pub(crate) struct Carded {
    pub(crate) cards: Vec<Card>,
    /// Source triangles kept as geometry, ascending.
    pub(crate) kept: Vec<u32>,
    /// Per source triangle, its card group, or [`Carded::KEPT`].
    pub(crate) group: Vec<u32>,
}

impl Carded {
    pub(crate) const KEPT: u32 = u32::MAX;
}

/// Cards for the triangles `indices` makes of `positions`, a geometry the contraction schedule
/// counts `triangles` of, the triangles of chunks cards don't pay for kept.
pub(crate) fn cards(
    positions: &[[f32; 3]],
    indices: &[u32],
    triangles: u32,
    settings: &CardSettings,
) -> Carded {
    let mesh = Mesh::new(positions, indices);
    let bytes_source = settings.bytes_source(triangles);
    let mut order: Vec<u32> = (0..mesh.tris.len() as u32).collect();
    let chunks = mesh.chunks(&mut order, settings.bound);
    let mut out = Carded {
        group: vec![Carded::KEPT; mesh.tris.len()],
        ..Default::default()
    };
    let mut group = 0;
    for chunk in &chunks {
        let tris = &order[chunk.tris.clone()];
        if chunk.half.max_element() >= settings.bound
            || settings.flatten
                && leaf_card_bytes(chunk.half, settings) >= tris.len() as f64 * bytes_source
        {
            continue;
        }
        for &t in tris {
            out.group[t as usize] = group;
        }
        let cards = cross(chunk.center, chunk.half, &chunk.axes, group, settings);
        out.cards.extend(cards);
        group += 1;
    }
    out.kept = (0..mesh.tris.len() as u32)
        .filter(|&t| out.group[t as usize] == Carded::KEPT)
        .collect();
    out
}

/// The three perpendicular cards through the center of a box along `axes`, one per pair of them.
fn cross(
    center: DVec3,
    half: DVec3,
    axes: &[DVec3; 3],
    group: u32,
    settings: &CardSettings,
) -> [Card; 3] {
    let [a, b, c] = *axes;
    let [ha, hb, hc] = half.to_array();
    [(a, b, ha, hb, hc), (a, c, ha, hc, hb), (b, c, hb, hc, ha)].map(|(u, v, hu, hv, hn)| {
        let corners = enclosing(center, u, v, hu, hv);
        let area2 = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        let level = CardSettings::level_of(area2.length() / 2.0 * settings.density);
        Card::new(corners, group, level, [-hn, hn])
    })
}

/// The three cards over a whole plant's box.
pub(crate) fn proxy(min: DVec3, max: DVec3, settings: &CardSettings) -> [Card; 3] {
    let axes = [DVec3::X, DVec3::Y, DVec3::Z];
    cross((min + max) / 2.0, (max - min) / 2.0, &axes, 0, settings)
}

/// The proxy error of [`proxy`]'s cards: the farthest a point of the box lies from any of them.
pub(crate) fn proxy_error(min: DVec3, max: DVec3) -> f64 {
    ((max - min) / 2.0).max_element()
}

/// The equilateral-shaped triangle enclosing the rectangle of half sizes `hu` along `u` and
/// `hv` along `v` about `c`: its base on the rectangle's long side, its apex above the short one.
fn enclosing(c: DVec3, mut u: DVec3, mut v: DVec3, mut hu: f64, mut hv: f64) -> [DVec3; 3] {
    if hv > hu {
        (u, v, hu, hv) = (v, u, hv, hu);
    }
    let (w, h) = enclosing_extents(hu, hv);
    [c - u * w - v * hv, c + u * w - v * hv, c + v * h]
}

/// Half base and apex height of [`enclosing`], `hu >= hv`.
fn enclosing_extents(hu: f64, hv: f64) -> (f64, f64) {
    let s3 = 3f64.sqrt();
    (2.0 * hv / s3 + hu, hv + s3 * hu)
}

/// Bytes of a chunk as cards: three triangles, and per card its fragments, priced inside and
/// outside the chunk's footprint. Infinite for a box flat in two axes, which no card covers.
fn leaf_card_bytes(half: DVec3, settings: &CardSettings) -> f64 {
    let mut bytes = 3.0 * settings.bytes_card();
    for (a, b) in [(half.x, half.y), (half.x, half.z), (half.y, half.z)] {
        let (w, h) = enclosing_extents(a.max(b), a.min(b));
        let outer_area = w * (h + a.min(b));
        if outer_area.is_nan() || outer_area <= 0.0 {
            return f64::INFINITY;
        }
        let fragments = 4f64.powi(CardSettings::level_of(outer_area * settings.density) as i32);
        let inner = fragments * 4.0 * a * b / outer_area;
        let outer = fragments - inner;
        let bits = inner * f64::from(BITS_INNER) + outer * f64::from(BITS_OUTER);
        bytes += (bits / 8.0).ceil();
    }
    bytes
}

/// `p` in the frame of `axes`.
fn along(axes: &[DVec3; 3], p: DVec3) -> DVec3 {
    DVec3::new(axes[0].dot(p), axes[1].dot(p), axes[2].dot(p))
}

/// A chunk: triangles `order[tris]` in an oriented box.
struct Chunk {
    tris: std::ops::Range<usize>,
    center: DVec3,
    half: DVec3,
    /// Principal axes, widest first.
    axes: [DVec3; 3],
}

struct Mesh<'a> {
    positions: &'a [[f32; 3]],
    tris: Vec<[u32; 3]>,
}

impl<'a> Mesh<'a> {
    fn new(positions: &'a [[f32; 3]], indices: &[u32]) -> Self {
        Self {
            positions,
            tris: indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| [t[0], t[1], t[2]])
                .collect(),
        }
    }

    fn corners(&self, t: u32) -> [DVec3; 3] {
        self.tris[t as usize].map(|i| DVec3::from(self.positions[i as usize].map(f64::from)))
    }

    fn centroid(&self, t: u32) -> DVec3 {
        let [a, b, c] = self.corners(t);
        (a + b + c) / 3.0
    }

    /// Splits `order` into chunks whose proxy error is below `bound`, or of one triangle.
    fn chunks(&self, order: &mut [u32], bound: f64) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        let mut stack: Vec<std::ops::Range<usize>> = Vec::new();
        stack.push(0..order.len());
        while let Some(range) = stack.pop() {
            if range.is_empty() {
                continue;
            }
            let chunk = self.box_of(&order[range.clone()], range.clone());
            if range.len() > 1 && chunk.half.max_element() >= bound {
                let mid = range.start + self.split(&mut order[range.clone()], &chunk.axes, bound);
                stack.push(mid..range.end);
                stack.push(range.start..mid);
            } else {
                chunks.push(chunk);
            }
        }
        chunks
    }

    /// The oriented box of `order[tris]`: principal axes of their corners.
    fn box_of(&self, order: &[u32], tris: std::ops::Range<usize>) -> Chunk {
        let points = || order.iter().flat_map(|&t| self.corners(t));
        let mean = points().sum::<DVec3>() / (3 * order.len()) as f64;
        let axes = eigen(covariance(points().map(|p| (p, 1.0)), mean));
        let (lo, hi) = bounds(points().map(|p| along(&axes, p)));
        let mid = (lo + hi) / 2.0;
        Chunk {
            tris,
            center: axes[0] * mid.x + axes[1] * mid.y + axes[2] * mid.z,
            half: (hi - lo) / 2.0,
            axes,
        }
    }

    /// Sorts `tris` by centroid along the principal axis, of `axes`, and at the position that
    /// make `N_L·V_L + N_R·V_R` least, and returns that split: the halves' triangle counts times
    /// the volumes of their boxes in the frame of `axes`, each extent at least `bound`. The first
    /// least wins.
    fn split(&self, tris: &mut [u32], axes: &[DVec3; 3], bound: f64) -> usize {
        let n = tris.len();
        let volume = |b: &(DVec3, DVec3)| (b.1 - b.0).max(DVec3::splat(bound)).element_product();
        let grow = |acc: &mut (DVec3, DVec3), &t: &u32| {
            for p in self.corners(t) {
                let p = along(axes, p);
                acc.0 = acc.0.min(p);
                acc.1 = acc.1.max(p);
            }
            Some(*acc)
        };
        let empty = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        let mut best = (f64::INFINITY, 0, 1);
        let sort = |tris: &mut [u32], axis: DVec3| {
            tris.sort_by(|&x, &y| {
                let (dx, dy) = (self.centroid(x).dot(axis), self.centroid(y).dot(axis));
                dx.total_cmp(&dy).then(x.cmp(&y))
            });
        };
        for (a, axis) in axes.iter().enumerate() {
            sort(tris, *axis);
            let left: Vec<_> = tris.iter().scan(empty, grow).collect();
            let right: Vec<_> = tris.iter().rev().scan(empty, grow).collect();
            for i in 1..n {
                let cost =
                    i as f64 * volume(&left[i - 1]) + (n - i) as f64 * volume(&right[n - 1 - i]);
                if cost < best.0 {
                    best = (cost, a, i);
                }
            }
        }
        sort(tris, axes[best.1]);
        best.2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Leaves scattered as small quads: every leaf's corners, projected onto each of its chunk's
    /// cards, fall inside the card, between the card's distances, which are within the bound.
    #[test]
    fn cards_enclose_their_leaves() {
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        let mut seed = 1u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(seed >> 8) / f64::from(1u32 << 24)
        };
        for _ in 0..400 {
            let c = DVec3::new(rand(), rand(), rand()) * 0.5;
            let u = DVec3::new(rand() - 0.5, rand() - 0.5, rand() - 0.5).normalize();
            let v = u.cross(DVec3::new(0.3, 1.0, 0.2)).normalize();
            let base = positions.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                positions.push((c + u * (0.01 * a) + v * (0.02 * b)).as_vec3().to_array());
            }
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let settings = CardSettings {
            flatten: false,
            ..CardSettings::new(0.05, 4.5)
        };
        let carded = cards(&positions, &indices, (indices.len() / 3) as u32, &settings);
        assert!(carded.kept.is_empty());
        assert!(
            carded.cards.len() < indices.len() / 3,
            "{} cards",
            carded.cards.len()
        );
        for (t, &g) in carded.group.iter().enumerate() {
            for card in carded.cards.iter().filter(|c| c.group == g) {
                assert!(
                    -card.distance[0] < 0.05 && card.distance[1] < 0.05,
                    "{card:?}"
                );
                let k = card.corners.map(|c| DVec3::from(c.map(f64::from)));
                let n = (k[1] - k[0]).cross(k[2] - k[0]).normalize();
                let center = (k[0] + k[1] + k[2]) / 3.0;
                for &i in &indices[3 * t..3 * t + 3] {
                    let p = DVec3::from(positions[i as usize].map(f64::from));
                    let d = (p - center).dot(n);
                    assert!(
                        d >= f64::from(card.distance[0]) - 1e-5
                            && d <= f64::from(card.distance[1]) + 1e-5
                    );
                    // The box's faces carry a card's edge, so a corner on one may fall outside
                    // the card's f32 corners by their rounding.
                    let q = p - n * d;
                    for e in 0..3 {
                        let side = k[(e + 1) % 3] - k[e];
                        let inside = side.cross(q - k[e]).dot(n) / side.length();
                        assert!(inside >= -1e-6, "corner outside card {card:?}");
                    }
                }
            }
        }
    }
}
