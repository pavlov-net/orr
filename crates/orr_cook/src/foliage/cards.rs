//! Opacity-micromap cards: van Antwerpen et al., "Real-time Path Tracing of Massive Dynamic
//! Foliage" (HPG 2026) §6.2, as NVIDIA's `ommlod` builds them (vk_forest_ray_tracing,
//! `libs/ommlod/src/ommlod_omm.cpp`, Apache 2.0).
//!
//! A mesh splits top-down into oriented boxes (principal axes of the corners, split along the
//! widest at the centroid order that minimizes volume × area of the halves) until a box holds at
//! most four triangles or is no larger than the card size, `error × scale`. Each leaf box then
//! either keeps its triangles or turns into three cards, whichever costs fewer bytes: three
//! planes fitted to its triangles (assign each triangle to the plane it fits, refit, repeat), each
//! covered by the equilateral triangle that encloses the leaf's footprint on it. A card's
//! micromap level follows its area, so every card has about the same fragment density.
//!
//! [`proxy`] is the coarsest level: three cards over a whole plant's box, one per pair of axes.

use orr_math::DVec3;

use super::math::{covariance, eigen};
use crate::par::prelude::*;

/// Deepest micromap level: Vulkan's limit for 2-state micromaps, and the sample's.
pub(crate) const MAX_LEVEL: u32 = 12;

/// How cards are sized and priced.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CardSettings {
    /// Object-space error the cards stand in for, meters.
    pub(crate) error: f32,
    /// Card size over `error`: boxes split while larger. The sample's `lodOmmScaleFactor`, 5.
    pub(crate) scale: f32,
    /// Shading-fragment level of a card of the target size, `4^level` fragments. The sample's
    /// `lodOmmSubdivisionLevel`, 4.
    pub(crate) level: f32,
    /// Opacity levels below a shading fragment: `4^super_sample` opacity bits per fragment.
    pub(crate) super_sample: u32,
    /// Bits per fragment inside the leaf's footprint (a shading record) and outside it (opacity
    /// and its share of a sparse block).
    pub(crate) bits_inner: f32,
    pub(crate) bits_outer: f32,
    /// Copies of the geometry placed: their triangles each cost, their micromaps are shared
    /// (the sample's `referenceCount`).
    pub(crate) copies: f64,
    /// Keep a leaf's triangles where that costs fewer bytes than cards.
    pub(crate) flatten: bool,
}

impl CardSettings {
    /// The sample's settings at `error` meters (`forest_generator.hpp`, `forest_lod_config.h`,
    /// `plant_lod_bake.cpp`): shading records of 4 bytes, sparse blocks of 8 bytes per 32
    /// fragments, and `ommlod`'s default triangle prices.
    pub(crate) fn new(error: f32) -> Self {
        let super_sample = 2;
        Self {
            error,
            scale: 5.0,
            level: 4.0,
            super_sample,
            bits_inner: 4.0 * 8.0,
            bits_outer: 8.0 * 8.0 / 32.0 + (1u32 << (2 * super_sample)) as f32,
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
        62.0 * self.copies + 16.0
    }

    /// Bytes of one of `triangles` kept source triangles: its cluster triangle and its share
    /// of the clusters' entries in the cluster BLAS, in every copy (`chooseOmmVsTriangles`).
    fn bytes_source(&self, triangles: usize) -> f64 {
        let t = triangles as f64;
        (42.0 + (t + 61.0) / 62.0 * 166.0 / t) * self.copies
    }

    fn size(&self) -> f64 {
        f64::from(self.error) * f64::from(self.scale)
    }

    /// Ideal fragments per square meter: `4^level` over a card of the target size.
    fn density(&self, size: f64) -> f64 {
        (2.0 * f64::from(self.level)).exp2() / (size * size / 2.0)
    }

    /// Shading level of a card of `fragments` ideal fragments, so its micromap level
    /// `level + super_sample` stays within [`MAX_LEVEL`].
    fn level_of(&self, fragments: f64) -> u32 {
        if fragments.is_nan() || fragments <= 0.0 {
            return 0;
        }
        let f = fragments.clamp(1.0, 4f64.powi(MAX_LEVEL as i32));
        let level = (f.log2() / 2.0 + 0.5) as u32;
        level.min(MAX_LEVEL - self.super_sample)
    }
}

/// One card triangle.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Card {
    pub(crate) corners: [[f32; 3]; 3],
    /// The leaf whose triangles the card's bake samples.
    pub(crate) group: u32,
    /// Shading level: `4^level` fragments. The micromap level adds
    /// [`CardSettings::super_sample`].
    pub(crate) level: u32,
    /// Signed distances along the card's normal, from its plane, between which the leaf's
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

    /// No cards: all `triangles` kept.
    pub(crate) fn whole(triangles: usize) -> Self {
        Self {
            cards: Vec::new(),
            kept: (0..triangles as u32).collect(),
            group: vec![Self::KEPT; triangles],
        }
    }
}

/// Cards for the triangles `indices` makes of `positions`, or every triangle kept where cards
/// and the triangles kept beside them are no fewer triangles, as the sample decides per source
/// geometry.
pub(crate) fn cards(positions: &[[f32; 3]], indices: &[u32], settings: &CardSettings) -> Carded {
    let mesh = Mesh::new(positions, indices);
    let density = settings.density(settings.size());
    let bytes_source = settings.bytes_source(mesh.tris.len());
    let mut order: Vec<u32> = (0..mesh.tris.len() as u32).collect();
    let leaves = mesh.leaves(&mut order, settings.size());
    let baked: Vec<&Leaf> = leaves
        .iter()
        .filter(|leaf| {
            !settings.flatten
                || leaf_card_bytes(leaf.half, density, settings)
                    < leaf.tris.len() as f64 * bytes_source
        })
        .collect();
    let planes: Vec<[Plane; 3]> = baked
        .par_iter()
        .map(|leaf| mesh.fit_planes(leaf, &order[leaf.tris.clone()]))
        .collect();

    let mut out = Carded {
        group: vec![Carded::KEPT; mesh.tris.len()],
        ..Default::default()
    };
    for (group, (leaf, planes)) in baked.iter().zip(&planes).enumerate() {
        let tris = &order[leaf.tris.clone()];
        for &t in tris {
            out.group[t as usize] = group as u32;
        }
        for plane in planes {
            let corners = plane.enclosing();
            let area2 = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
            let normal = area2.normalize_or(DVec3::Y);
            let center = (corners[0] + corners[1] + corners[2]) / 3.0;
            let mut span = [f64::INFINITY, f64::NEG_INFINITY];
            for p in tris.iter().flat_map(|&t| mesh.corners(t)) {
                let d = (p - center).dot(normal);
                span = [span[0].min(d), span[1].max(d)];
            }
            let level = settings.level_of(area2.length() / 2.0 * density);
            out.cards
                .push(Card::new(corners, group as u32, level, span));
        }
    }
    out.kept = (0..mesh.tris.len() as u32)
        .filter(|&t| out.group[t as usize] == Carded::KEPT)
        .collect();
    if out.cards.len() + out.kept.len() >= mesh.tris.len() {
        return Carded::whole(mesh.tris.len());
    }
    out
}

/// The three cards over a box: one per pair of axes, the level card halfway between the center
/// and the top face, as `ommlod_createOmmFromAABB` places its XY card in the sample's Z-up asset
/// space (the loaders turn plants Y-up only after baking). The micromap level takes the box's
/// largest side as the target size.
pub(crate) fn proxy(min: [f32; 3], max: [f32; 3], settings: &CardSettings) -> [Card; 3] {
    let (min, max) = (
        DVec3::from(min.map(f64::from)),
        DVec3::from(max.map(f64::from)),
    );
    let center = (min + max) / 2.0;
    let half = (max - min) / 2.0;
    let density = settings.density(2.0 * half.max_element());
    let planes = [
        (DVec3::X, DVec3::Y, half.x, half.y, DVec3::ZERO),
        (
            DVec3::X,
            DVec3::Z,
            half.x,
            half.z,
            DVec3::Y * (half.y / 2.0),
        ),
        (DVec3::Y, DVec3::Z, half.y, half.z, DVec3::ZERO),
    ];
    planes.map(|(u, v, hu, hv, offset)| {
        let corners = enclosing(center + offset, u, v, hu, hv);
        let area2 = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        let normal = area2.normalize_or(DVec3::Y);
        // The box's span along the normal, from the card's plane.
        let hi = (max - corners[0]) * normal;
        let lo = (min - corners[0]) * normal;
        let span = [hi.min(lo).element_sum(), hi.max(lo).element_sum()];
        Card::new(
            corners,
            0,
            settings.level_of(area2.length() / 2.0 * density),
            span,
        )
    })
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

/// Bytes of a leaf as cards: three triangles, and per card its fragments, priced inside and
/// outside the leaf's footprint. Infinite for a box flat in two axes, which no card covers.
fn leaf_card_bytes(half: DVec3, density: f64, settings: &CardSettings) -> f64 {
    let mut bytes = 3.0 * settings.bytes_card();
    for (a, b) in [(half.x, half.y), (half.x, half.z), (half.y, half.z)] {
        let (w, h) = enclosing_extents(a.max(b), a.min(b));
        let outer_area = w * (h + a.min(b));
        if outer_area.is_nan() || outer_area <= 0.0 {
            return f64::INFINITY;
        }
        let fragments = 4f64.powi(settings.level_of(outer_area * density) as i32);
        let inner = fragments * 4.0 * a * b / outer_area;
        let outer = fragments - inner;
        let bits = inner * f64::from(settings.bits_inner) + outer * f64::from(settings.bits_outer);
        bytes += (bits / 8.0).ceil();
    }
    bytes
}

/// A box leaf: triangles `order[tris]` in an oriented box.
struct Leaf {
    tris: std::ops::Range<usize>,
    center: DVec3,
    half: DVec3,
    /// Principal axes, widest first.
    axes: [DVec3; 3],
}

struct Mesh<'a> {
    positions: &'a [[f32; 3]],
    tris: Vec<[u32; 3]>,
    area: Vec<f64>,
}

impl<'a> Mesh<'a> {
    fn new(positions: &'a [[f32; 3]], indices: &[u32]) -> Self {
        let mut mesh = Self {
            positions,
            tris: indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| [t[0], t[1], t[2]])
                .collect(),
            area: Vec::new(),
        };
        mesh.area = (0..mesh.tris.len() as u32)
            .map(|t| mesh.area2(t).length() / 2.0)
            .collect();
        mesh
    }

    fn corners(&self, t: u32) -> [DVec3; 3] {
        self.tris[t as usize].map(|i| DVec3::from(self.positions[i as usize].map(f64::from)))
    }

    fn area2(&self, t: u32) -> DVec3 {
        let [a, b, c] = self.corners(t);
        (b - a).cross(c - a)
    }

    fn centroid(&self, t: u32) -> DVec3 {
        let [a, b, c] = self.corners(t);
        (a + b + c) / 3.0
    }

    fn normal(&self, t: u32) -> Option<DVec3> {
        self.area2(t).try_normalize()
    }

    /// Splits `order` into leaves no larger than `size` or holding at most four triangles, one
    /// more than the cards that would replace them.
    fn leaves(&self, order: &mut [u32], size: f64) -> Vec<Leaf> {
        let mut leaves = Vec::new();
        let mut stack: Vec<std::ops::Range<usize>> = Vec::new();
        stack.push(0..order.len());
        while let Some(range) = stack.pop() {
            if range.is_empty() {
                continue;
            }
            let leaf = self.box_of(&order[range.clone()], range.clone());
            if range.len() > 4 && 2.0 * leaf.half.max_element() > size {
                let mid = range.start + self.split(&mut order[range.clone()], leaf.axes[0]);
                stack.push(mid..range.end);
                stack.push(range.start..mid);
            } else {
                leaves.push(leaf);
            }
        }
        leaves
    }

    /// The oriented box of `order[tris]`: principal axes of their corners.
    fn box_of(&self, order: &[u32], tris: std::ops::Range<usize>) -> Leaf {
        let points = || order.iter().flat_map(|&t| self.corners(t));
        let mean = points().sum::<DVec3>() / (3 * order.len()) as f64;
        let axes = eigen(covariance(points().map(|p| (p, 1.0)), mean));
        let mut lo = DVec3::INFINITY;
        let mut hi = DVec3::NEG_INFINITY;
        for p in points() {
            let local = DVec3::new(axes[0].dot(p), axes[1].dot(p), axes[2].dot(p));
            lo = lo.min(local);
            hi = hi.max(local);
        }
        let mid = (lo + hi) / 2.0;
        Leaf {
            tris,
            center: axes[0] * mid.x + axes[1] * mid.y + axes[2] * mid.z,
            half: (hi - lo) / 2.0,
            axes,
        }
    }

    /// Sorts `tris` by centroid along `axis` and returns the split that minimizes volume × area
    /// of the two halves' world boxes.
    fn split(&self, tris: &mut [u32], axis: DVec3) -> usize {
        let n = tris.len();
        tris.sort_by(|&a, &b| {
            let (da, db) = (self.centroid(a).dot(axis), self.centroid(b).dot(axis));
            da.total_cmp(&db).then(a.cmp(&b))
        });
        let grow = |acc: &mut (DVec3, DVec3, f64), &t: &u32| {
            for p in self.corners(t) {
                acc.0 = acc.0.min(p);
                acc.1 = acc.1.max(p);
            }
            acc.2 += self.area[t as usize];
            Some(*acc)
        };
        let empty = (DVec3::INFINITY, DVec3::NEG_INFINITY, 0.0);
        let left: Vec<_> = tris.iter().scan(empty, grow).collect();
        let right: Vec<_> = tris.iter().rev().scan(empty, grow).collect();
        let cost = |b: &(DVec3, DVec3, f64)| (b.1 - b.0).element_product() * b.2;
        let split_cost = |i: usize| cost(&left[i]) + cost(&right[n - 2 - i]);
        (0..n - 1)
            .min_by(|&i, &j| split_cost(i).total_cmp(&split_cost(j)))
            .map_or(1, |i| i + 1)
    }

    /// Three planes fitted to a leaf's triangles, each with the leaf's footprint on it.
    fn fit_planes(&self, leaf: &Leaf, tris: &[u32]) -> [Plane; 3] {
        let max_half = leaf.half.max_element();
        let scale_sq = (max_half * max_half).max(1e-12);
        let fallback = |i: usize| leaf.axes[2 - i];
        let mut planes = [0, 1, 2].map(|i| Plane::new(leaf.center, fallback(i)));

        // Seed each plane on a large triangle not parallel to the planes before it.
        for i in 0..3 {
            let mut best: Option<(f64, u32, DVec3)> = None;
            for &t in tris {
                let area = self.area[t as usize];
                if area <= 0.0 {
                    continue;
                }
                let n = self.normal(t).unwrap_or(planes[i].normal);
                let separation = planes[..i]
                    .iter()
                    .fold(1f64, |s, p| s.min(1.0 - n.dot(p.normal).abs()));
                let score = area * separation.max(0.001);
                if best.is_none_or(|b| score > b.0) {
                    best = Some((score, t, n));
                }
            }
            if let Some((_, t, n)) = best {
                planes[i] = Plane::new(self.centroid(t), n);
            }
        }

        // Mean squared corner distance, plus misalignment in squared leaf sizes.
        let cost = |t: u32, plane: &Plane| {
            let distance = self
                .corners(t)
                .iter()
                .map(|&p| (p - plane.center).dot(plane.normal).powi(2))
                .sum::<f64>()
                / 3.0;
            let align = self
                .normal(t)
                .unwrap_or(plane.normal)
                .dot(plane.normal)
                .abs()
                .min(1.0);
            distance + PLANE_ANGLE_WEIGHT * (1.0 - align) * scale_sq
        };
        let best = |t: u32, planes: &[Plane; 3]| {
            (1..3).fold(0, |b, i| {
                if cost(t, &planes[i]) < cost(t, &planes[b]) {
                    i
                } else {
                    b
                }
            })
        };

        let mut assignment = vec![0usize; tris.len()];
        for iteration in 0..PLANE_FIT_ITERATIONS {
            let mut changed = false;
            let mut counts = [0usize; 3];
            for (a, &t) in assignment.iter_mut().zip(tris) {
                let b = best(t, &planes);
                changed |= *a != b;
                *a = b;
                counts[b] += 1;
            }
            for i in 0..3 {
                if counts[i] == 0 {
                    // Reseat an empty plane on the worst-fitting triangle.
                    let worst = tris
                        .iter()
                        .zip(&assignment)
                        .map(|(&t, &a)| (self.area[t as usize] * cost(t, &planes[a]), t))
                        .max_by(|a, b| a.0.total_cmp(&b.0));
                    planes[i] = match worst {
                        Some((_, t)) => Plane::new(
                            self.centroid(t),
                            self.normal(t).unwrap_or_else(|| fallback(i)),
                        ),
                        None => Plane::new(leaf.center, fallback(i)),
                    };
                } else {
                    self.refit(&mut planes[i], tris, &assignment, i);
                }
            }
            if !changed && iteration > 0 {
                break;
            }
        }

        // Each plane's footprint: every leaf corner projected onto it, padded.
        let pad = (max_half * 1e-4).max(1e-6);
        let corners: Vec<DVec3> = tris
            .iter()
            .filter(|&&t| self.area[t as usize] > 0.0)
            .flat_map(|&t| self.corners(t))
            .collect();
        for plane in &mut planes {
            if corners.is_empty() {
                plane.footprint = [[-pad; 2], [pad; 2]];
                continue;
            }
            let mut lo = [f64::INFINITY; 2];
            let mut hi = [f64::NEG_INFINITY; 2];
            for &p in &corners {
                let uv = [
                    (p - plane.center).dot(plane.tangent),
                    (p - plane.center).dot(plane.bitangent),
                ];
                for k in 0..2 {
                    lo[k] = lo[k].min(uv[k]);
                    hi[k] = hi[k].max(uv[k]);
                }
            }
            for k in 0..2 {
                lo[k] -= pad;
                hi[k] += pad;
            }
            plane.footprint = [lo, hi];
        }
        planes
    }

    /// Least-squares plane of the triangles assigned to plane `i`: area-weighted centroid, and
    /// the least-spread axis as normal, on the side of the old one.
    fn refit(&self, plane: &mut Plane, tris: &[u32], assignment: &[usize], i: usize) {
        let mine = || {
            tris.iter()
                .zip(assignment)
                .filter(move |&(&t, &a)| a == i && self.area[t as usize] > 0.0)
                .map(|(&t, _)| t)
        };
        let weight: f64 = mine().map(|t| self.area[t as usize]).sum();
        if weight <= 0.0 {
            return;
        }
        let center = mine()
            .map(|t| self.centroid(t) * self.area[t as usize])
            .sum::<DVec3>()
            / weight;
        let points = mine().flat_map(|t| self.corners(t).map(|p| (p, self.area[t as usize] / 3.0)));
        let normal = eigen(covariance(points, center))[2];
        let normal = if normal.dot(plane.normal) < 0.0 {
            -normal
        } else {
            normal
        };
        *plane = Plane::new(center, normal);
    }
}

/// Weight of a triangle's misalignment with a plane against its squared distance, in squared
/// leaf sizes.
const PLANE_ANGLE_WEIGHT: f64 = 0.05;

/// Most assign-and-refit rounds of a plane fit.
const PLANE_FIT_ITERATIONS: usize = 8;

/// A fitted card plane with a tangent frame and the leaf's footprint on it.
#[derive(Copy, Clone)]
struct Plane {
    center: DVec3,
    normal: DVec3,
    tangent: DVec3,
    bitangent: DVec3,
    /// Lower and upper (u, v) of the footprint.
    footprint: [[f64; 2]; 2],
}

impl Plane {
    fn new(center: DVec3, normal: DVec3) -> Self {
        let normal = normal.normalize_or(DVec3::Z);
        let helper = if normal.z.abs() < 0.9 {
            DVec3::Z
        } else {
            DVec3::Y
        };
        let tangent = helper.cross(normal).normalize_or(DVec3::X);
        Self {
            center,
            normal,
            tangent,
            bitangent: normal.cross(tangent),
            footprint: [[0.0; 2]; 2],
        }
    }

    /// The card over the footprint.
    fn enclosing(&self) -> [DVec3; 3] {
        let [lo, hi] = self.footprint;
        let c = self.center
            + self.tangent * ((lo[0] + hi[0]) / 2.0)
            + self.bitangent * ((lo[1] + hi[1]) / 2.0);
        enclosing(
            c,
            self.tangent,
            self.bitangent,
            (hi[0] - lo[0]) / 2.0,
            (hi[1] - lo[1]) / 2.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The proxy's level card stands halfway up the box's upper half; the upright two cross at
    /// its center.
    #[test]
    fn proxy_raises_its_level_card() {
        let cards = proxy([-1.0, 0.0, -2.0], [1.0, 8.0, 2.0], &CardSettings::new(0.1));
        let heights: Vec<[f64; 3]> = cards
            .iter()
            .map(|c| c.corners.map(|p| f64::from(p[1])))
            .collect();
        let level: Vec<&[f64; 3]> = heights
            .iter()
            .filter(|h| h[0] == h[1] && h[1] == h[2])
            .collect();
        assert_eq!(level, [&[6.0; 3]]);
    }

    /// Leaves scattered as small quads: every leaf's corners, projected onto each of its group's
    /// cards, fall inside the card, between the card's distances.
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
            ..CardSettings::new(0.05)
        };
        let carded = cards(&positions, &indices, &settings);
        assert!(carded.kept.is_empty());
        assert!(
            carded.cards.len() < indices.len() / 3,
            "{} cards",
            carded.cards.len()
        );
        for (t, &g) in carded.group.iter().enumerate() {
            for card in carded.cards.iter().filter(|c| c.group == g) {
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
                    let q = p - n * d;
                    for e in 0..3 {
                        let edge = (k[(e + 1) % 3] - k[e]).cross(q - k[e]);
                        assert!(edge.dot(n) >= -1e-9, "corner outside card {card:?}");
                    }
                }
            }
        }
    }
}
