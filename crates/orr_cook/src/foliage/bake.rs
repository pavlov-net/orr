//! The card bake: van Antwerpen et al., "Real-time Path Tracing of Massive Dynamic Foliage"
//! (HPG 2026) §6.2-6.3, as NVIDIA's CPU bake builds it (vk_forest_ray_tracing,
//! `libs/ommlod/src/ommlod_omm_bake_cpu.cpp`, a port of `shaders/ommlod_omm_bake.slang`,
//! Apache 2.0).
//!
//! Each card's micromap has `4^(level + super_sample)` micro-triangles; each aligned run of
//! `4^super_sample` of them is one shading fragment. Every micro-triangle casts one ray through a
//! random point of it across the card's span, against the source triangles of the card's group.
//! The hits' coverage (a triangle seen by several of the group's cards counts on each by how well
//! it fits that card's plane, softmax with water-filling) makes the micro-triangle opaque, as a
//! sure thing at 1 or dithered below it. Fragments group in blocks of 32; a block stores a record
//! for each fragment opaque enough, front and back: the nearest and farthest source hit's texture
//! coordinates, shading normal in the card's frame, material offset, and the ratio of the
//! source's ambient occlusion to the card's.
//!
//! NVIDIA's leaves are always modeled; this bake also takes alpha-tested ones, whose hits count
//! only where the source triangle's opacity passes, so `opaque` samples the cooked opacity there.
//! NVIDIA's leaves also shade alike on both sides; a record here also says which side of the
//! source it saw, so that a two-sided material shows the side the source would. The ambient
//! occlusion rays pass through a card where its micromap is clear, as NVIDIA's GPU bake traces
//! them against the cards with their micromaps built (`ommlod_omm_bake.slang`, pass 1); its CPU
//! port's tracer meets the cards as solid.

use orr_math::DVec3;
use orr_pack::mesh::{
    CARD_AO_SCALE as AO_SCALE, CARD_SOURCE_BACK, CardBlock as Block, CardRecord as Record,
};

use super::bvh::{Bvh, Hit};
use super::carded::micro_index;
use super::cards::{Card, Carded};
use crate::par::prelude::*;

/// The source mesh the cards stand in for, in the cards' space.
pub(crate) struct Source<'a> {
    pub(crate) positions: &'a [[f32; 3]],
    pub(crate) normals: &'a [[f32; 3]],
    pub(crate) uvs: &'a [[f32; 2]],
    pub(crate) indices: &'a [u32],
    /// Per triangle, its material.
    pub(crate) material: &'a [u32],
}

/// One baked card.
#[derive(Clone, Debug, Default)]
pub(crate) struct Baked {
    /// One bit per micro-triangle, set where opaque, in micromap order.
    pub(crate) opacity: Vec<u32>,
    pub(crate) blocks: Vec<Block>,
    /// Front and back record per stored fragment.
    pub(crate) records: Vec<[Record; 2]>,
    /// The material that record offsets count from: the least of the card's group.
    pub(crate) material: u32,
}

pub(super) const NORMAL_BITS: u32 = 13;
const MATERIAL_SHIFT: u32 = 28;
const UV_MASK: f32 = 4095.0;
const AO_MASK: f32 = 255.0;

const AO_SAMPLES: u32 = 32;
/// Planes of one group a coverage fit compares.
const MAX_COVERAGE_PLANES: usize = 8;
const COVERAGE_SOFTMAX_BETA: f32 = 24.0;
/// The card's unoccluded fraction never counts as less than this share of the source's.
const MIN_CARD_ATTENUATION: f32 = 0.1;
/// Fragments store a record when at least this fraction of their micro-triangles is opaque.
const STORE_DIVISOR: u32 = 4;

/// Bakes every card of `carded` from `source`. `opaque(triangle, [b1, b2])` is whether a source
/// triangle is opaque at a point, by its barycentrics. `occlusion` false leaves the records
/// without an occlusion ratio.
pub(crate) fn bake(
    carded: &Carded,
    source: &Source,
    super_sample: u32,
    opaque: &(dyn Fn(u32, [f64; 2]) -> bool + Sync),
    occlusion: bool,
) -> Vec<Baked> {
    let corners = |t: usize| {
        [0, 1, 2].map(|k| {
            DVec3::from(source.positions[source.indices[3 * t + k] as usize].map(f64::from))
        })
    };
    let tri_count = source.indices.len() / 3;
    let sources = Bvh::new((0..tri_count).map(corners).collect());
    // The card's own occlusion: its cards and the triangles it keeps.
    let mut targets: Vec<[DVec3; 3]> = carded
        .cards
        .iter()
        .map(|c| c.corners.map(|p| DVec3::from(p.map(f64::from))))
        .collect();
    targets.extend(carded.kept.iter().map(|&t| corners(t as usize)));
    let card_count = carded.cards.len() as u32;
    let targets = Bvh::new(targets);

    // One bake unit is the source's box diagonal; rays reach past the span by a tenth of it.
    let (lo, hi) =
        source
            .positions
            .iter()
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| {
                let p = DVec3::from(p.map(f64::from));
                (lo.min(p), hi.max(p))
            });
    let unit = if hi.cmpge(lo).all() && (hi - lo).length() > 0.0 {
        (hi - lo).length()
    } else {
        1.0
    };
    let radius = 2.0 * unit;

    let mut material = vec![
        u32::MAX;
        carded
            .group
            .iter()
            .filter(|&&g| g != Carded::KEPT)
            .max()
            .map_or(0, |&g| g as usize + 1)
    ];
    for (t, &g) in carded.group.iter().enumerate() {
        if g != Carded::KEPT {
            material[g as usize] = material[g as usize].min(source.material[t]);
        }
    }

    let frames: Vec<Frame> = carded.cards.iter().map(Frame::new).collect();
    let mut ctx = Context {
        carded,
        source,
        sources,
        targets,
        card_count,
        frames,
        opaque,
        super_sample,
        ray_epsilon: (0.05 * radius).max(1e-3 * unit),
        occlusion,
        ao_length: 2.0 * radius,
        ao_offset: 1e-6 * radius,
        group_material: material,
        opacity: Vec::new(),
    };
    let cards: Vec<usize> = (0..carded.cards.len()).collect();
    let mut first: Vec<(Baked, Vec<Found>)> = cards.par_iter().map(|&c| ctx.card(c)).collect();
    // The cards shadow each other through the holes between their opaque micro-triangles.
    ctx.opacity = first
        .iter_mut()
        .map(|b| std::mem::take(&mut b.0.opacity))
        .collect();
    let records: Vec<Vec<[Record; 2]>> = cards
        .par_iter()
        .map(|&c| {
            let (b, found) = &first[c];
            found
                .iter()
                .map(|&(fragment, front, back)| {
                    [
                        ctx.record(c, fragment, front, b.material, 1.0),
                        ctx.record(c, fragment, back, b.material, -1.0),
                    ]
                })
                .collect()
        })
        .collect();
    first
        .into_iter()
        .zip(records)
        .zip(ctx.opacity)
        .map(|((b, records), opacity)| Baked {
            opacity,
            records,
            ..b.0
        })
        .collect()
}

/// A fragment that stores a record, and its front and back samples.
type Found = (u32, Option<Sample>, Option<Sample>);

/// A card's frame: corners, unit normal, tangent along the first edge.
struct Frame {
    v: [DVec3; 3],
    n: DVec3,
    t: DVec3,
    b: DVec3,
    /// The largest squared edge.
    scale_sq: f64,
}

impl Frame {
    fn new(card: &Card) -> Self {
        let v = card.corners.map(|p| DVec3::from(p.map(f64::from)));
        let (e1, e2) = (v[1] - v[0], v[2] - v[0]);
        let n = e1.cross(e2).normalize();
        let t = e1.normalize();
        let scale_sq = e1
            .length_squared()
            .max(e2.length_squared())
            .max((v[2] - v[1]).length_squared());
        Self {
            v,
            n,
            t,
            b: n.cross(t),
            scale_sq,
        }
    }
}

struct Context<'a> {
    carded: &'a Carded,
    source: &'a Source<'a>,
    sources: Bvh,
    targets: Bvh,
    card_count: u32,
    frames: Vec<Frame>,
    opaque: &'a (dyn Fn(u32, [f64; 2]) -> bool + Sync),
    super_sample: u32,
    ray_epsilon: f64,
    occlusion: bool,
    ao_length: f64,
    ao_offset: f64,
    group_material: Vec<u32>,
    /// Per card, its micromap, once every card has one.
    opacity: Vec<Vec<u32>>,
}

/// The nearest or farthest opaque in-group hit a fragment shades from.
#[derive(Copy, Clone)]
struct Sample {
    hit: Hit,
    /// The point on the card the ray started from.
    on_card: DVec3,
}

impl Context<'_> {
    fn tri(&self, t: u32) -> [u32; 3] {
        let i = 3 * t as usize;
        [
            self.source.indices[i],
            self.source.indices[i + 1],
            self.source.indices[i + 2],
        ]
    }

    fn uv(&self, h: &Hit) -> [f32; 2] {
        let tri = self.tri(h.triangle);
        let b = [1.0 - h.b1 - h.b2, h.b1, h.b2];
        let mut uv = [0.0; 2];
        for k in 0..3 {
            let c = self.source.uvs[tri[k] as usize];
            uv[0] += b[k] * f64::from(c[0]);
            uv[1] += b[k] * f64::from(c[1]);
        }
        uv.map(|x| x as f32)
    }

    /// Whether a source hit counts: in the card's group and opaque.
    fn counts(&self, group: u32, h: &Hit) -> bool {
        self.carded.group[h.triangle as usize] == group && (self.opaque)(h.triangle, [h.b1, h.b2])
    }

    /// Whether card `c` is opaque at barycentrics `b` of its corners 1 and 2.
    fn card_opaque(&self, c: u32, b: [f64; 2]) -> bool {
        let level = self.carded.cards[c as usize].level + self.super_sample;
        let m = micro_index(b.map(|x| x as f32), level);
        self.opacity[c as usize][m as usize / 32] >> (m % 32) & 1 != 0
    }

    fn card(&self, c: usize) -> (Baked, Vec<Found>) {
        let card = &self.carded.cards[c];
        let s = self.super_sample;
        let level = card.level + s;
        let samples = 1u32 << (2 * s);
        let fragments = 1u32 << (2 * card.level);
        // The group's cards, in order, for the coverage fit.
        let first = self
            .carded
            .cards
            .iter()
            .position(|o| o.group == card.group)
            .unwrap_or(c);
        let planes: Vec<usize> = (first..self.carded.cards.len())
            .take_while(|&i| self.carded.cards[i].group == card.group)
            .take(MAX_COVERAGE_PLANES)
            .collect();
        let own = planes.iter().position(|&i| i == c).unwrap_or(0);

        let mut out = Baked {
            opacity: vec![0; (1usize << (2 * level)).div_ceil(32)],
            material: self.group_material[card.group as usize],
            ..Default::default()
        };
        let mut kept: Vec<Found> = Vec::new();
        for block_start in (0..fragments).step_by(32) {
            let lanes = (fragments - block_start).min(32);
            let mut masks = [0u32; 32];
            let mut found = [(None, None); 32];
            for lane in 0..lanes {
                let fragment = block_start + lane;
                let (mask, front, back) = self.coverage(c, &planes, own, level, samples, fragment);
                masks[lane as usize] = mask;
                found[lane as usize] = (front, back);
                let base = fragment * samples;
                out.opacity[(base / 32) as usize] |= mask << (base % 32);
            }
            // Lower the bar until some lane qualifies, so a block with any opaque fragment
            // stores at least one record.
            let mut mask = 0u32;
            if masks.iter().any(|&m| m != 0) {
                let mut threshold = (samples / STORE_DIVISOR).max(1);
                while mask == 0 {
                    for lane in 0..lanes {
                        if masks[lane as usize].count_ones() >= threshold {
                            mask |= 1 << lane;
                        }
                    }
                    threshold /= 2;
                }
            }
            out.blocks.push(Block {
                first: kept.len() as u32,
                mask,
            });
            for lane in 0..lanes {
                if mask & (1 << lane) != 0 {
                    let (front, back) = found[lane as usize];
                    kept.push((block_start + lane, front, back));
                }
            }
        }
        (out, kept)
    }

    /// A fragment's opacity bits and the front and back samples latched up to the first opaque
    /// micro-triangle.
    fn coverage(
        &self,
        c: usize,
        planes: &[usize],
        own: usize,
        level: u32,
        samples: u32,
        fragment: u32,
    ) -> (u32, Option<Sample>, Option<Sample>) {
        let card = &self.carded.cards[c];
        let f = &self.frames[c];
        let ray_min = f64::from(card.distance[0]) - self.ray_epsilon;
        let ray_max = f64::from(card.distance[1]) + self.ray_epsilon;
        let length = (ray_max - ray_min).max(self.ray_epsilon);
        let mut mask = 0u32;
        let (mut front, mut back) = (None, None);
        let mut hits: Vec<(u32, f32)> = Vec::new();
        for i in 0..samples {
            let micro = fragment * samples + i;
            let corners = micro_corners(micro, level);
            let su = stochastic(micro, 2).sqrt();
            let sy = stochastic(micro, 3);
            let w = [1.0 - su, su * (1.0 - sy), su * sy];
            let bu = w[0] * corners[0][0] + w[1] * corners[1][0] + w[2] * corners[2][0];
            let bv = w[0] * corners[0][1] + w[1] * corners[1][1] + w[2] * corners[2][1];
            let pos =
                f.v[0] * f64::from(1.0 - bu - bv) + f.v[1] * f64::from(bu) + f.v[2] * f64::from(bv);
            let origin = pos + f.n * ray_max;
            let dir = -f.n;

            hits.clear();
            let mut near: Option<Hit> = None;
            let mut far: Option<Hit> = None;
            self.sources.hits(origin, dir, length, |h| {
                if !self.counts(card.group, &h) {
                    return false;
                }
                // At equal distances the lowest triangle wins, so the order of hits is moot.
                if near.is_none_or(|n| h.t < n.t || (h.t == n.t && h.triangle < n.triangle)) {
                    near = Some(h);
                }
                if far.is_none_or(|n| h.t > n.t || (h.t == n.t && h.triangle < n.triangle)) {
                    far = Some(h);
                }
                hits.push((h.triangle, self.plane_coverage(planes, own, h.triangle)));
                false
            });
            if mask == 0 {
                if let Some(hit) = near {
                    front = Some(Sample { hit, on_card: pos });
                }
                if let Some(hit) = far {
                    back = Some(Sample { hit, on_card: pos });
                }
            }
            // Dithering: a triangle split across several planes covers each in part.
            hits.sort_by_key(|h| h.0);
            let coverage: f32 = hits.iter().map(|h| h.1).sum();
            if coverage >= 1.0 || stochastic(micro, 11) < coverage {
                mask |= 1 << i;
            }
        }
        (mask, front, back)
    }

    /// The share of a source triangle card `planes[own]` covers: softmax of each plane's fit,
    /// water-filled so no plane takes more than the triangle's projected area on it.
    fn plane_coverage(&self, planes: &[usize], own: usize, triangle: u32) -> f32 {
        if planes.len() == 1 {
            return 1.0;
        }
        let tri = self.tri(triangle);
        let p = tri.map(|i| DVec3::from(self.source.positions[i as usize].map(f64::from)));
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let mut area = [0f32; MAX_COVERAGE_PLANES];
        let mut fit = [0f32; MAX_COVERAGE_PLANES];
        for (k, &pi) in planes.iter().enumerate() {
            let f = &self.frames[pi];
            let d = p.map(|q| (q - f.v[0]).dot(f.n));
            let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / (3.0 * f.scale_sq);
            area[k] = n.dot(f.n).abs().min(1.0) as f32;
            fit[k] = (1.0 - area[k]) + 4.0 * distance as f32;
        }
        let best = fit[..planes.len()]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let mut weight = [0f32; MAX_COVERAGE_PLANES];
        for k in 0..planes.len() {
            weight[k] = (-COVERAGE_SOFTMAX_BETA * (fit[k] - best).max(0.0)).exp();
        }
        // Water-filling: a plane that would take more than all of its projection saturates at
        // it (marked -1) and the rest share what is left.
        let mut left = 1.0f32;
        for _ in 0..planes.len() {
            let denom: f32 = (0..planes.len())
                .filter(|&k| weight[k] != -1.0)
                .map(|k| area[k] * weight[k])
                .sum();
            if denom <= 0.0 {
                break;
            }
            let scale = left / denom;
            let mut saturated = false;
            for k in 0..planes.len() {
                if weight[k] == -1.0 {
                    continue;
                }
                weight[k] *= scale;
                if weight[k] > 1.0 {
                    weight[k] = -1.0;
                    left -= area[k];
                    saturated = true;
                }
            }
            if !saturated {
                break;
            }
        }
        weight[own].abs()
    }

    /// One side's record: `side` 1 shades the front from the nearest hit, -1 the back from the
    /// farthest, in the card's frame turned over.
    fn record(
        &self,
        c: usize,
        fragment: u32,
        sample: Option<Sample>,
        base: u32,
        side: f64,
    ) -> Record {
        let f = &self.frames[c];
        let (pn, pt, pb) = (f.n * side, f.t * side, f.b * side);
        let Some(sample) = sample else {
            return encode([0.0; 2], DVec3::ZERO, None, 0, false);
        };
        let h = sample.hit;
        let tri = self.tri(h.triangle);
        let p = tri.map(|i| DVec3::from(self.source.positions[i as usize].map(f64::from)));
        let tc = tri.map(|i| self.source.uvs[i as usize].map(f64::from));
        let b = [1.0 - h.b1 - h.b2, h.b1, h.b2];
        let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
        let (d1, d2) = (
            [tc[1][0] - tc[0][0], tc[1][1] - tc[0][1]],
            [tc[2][0] - tc[0][0], tc[2][1] - tc[0][1]],
        );
        let mut geo_n = e1.cross(e2).normalize();
        let det = d1[0] * d2[1] - d2[0] * d1[1];
        let uv_tangent = e1 * d2[1] - e2 * d1[1];
        let mut geo_t = match uv_tangent.try_normalize() {
            Some(t) if det != 0.0 => t * det.signum(),
            _ => geo_n
                .cross(if geo_n.x.abs() < 0.9 {
                    DVec3::X
                } else {
                    DVec3::Y
                })
                .normalize(),
        };

        let normal = tri
            .iter()
            .zip(b)
            .map(|(&i, w)| DVec3::from(self.source.normals[i as usize].map(f64::from)) * w)
            .sum::<DVec3>()
            .normalize_or_zero();
        let normal = if pn.dot(normal) < 0.0 {
            -normal
        } else {
            normal
        };
        let shading =
            DVec3::new(normal.dot(pt), normal.dot(pb), normal.dot(pn)).normalize_or_zero();

        let back = geo_n.dot(pn) < 0.0;
        if back {
            geo_n = -geo_n;
            geo_t = -geo_t;
        }
        let geo_b = geo_n.cross(geo_t).normalize();
        let geo_t = geo_b.cross(geo_n).normalize();

        let hit_point = p[0] * b[0] + p[1] * b[1] + p[2] * b[2];
        let ao = self.occlusion.then(|| {
            self.occlusion_ratio(fragment, sample.on_card, pn, hit_point, geo_t, geo_b, geo_n)
        });
        let uv = self.uv(&h).map(|x| x - x.floor());
        let material = self.source.material[h.triangle as usize] - base;
        encode(uv, shading, ao, material, back)
    }

    /// The source's unoccluded fraction at `hit_point` over the card's at `on_card`, along the
    /// same directions about the source's frame.
    #[expect(clippy::too_many_arguments, reason = "one record's frames and points")]
    fn occlusion_ratio(
        &self,
        fragment: u32,
        on_card: DVec3,
        pn: DVec3,
        hit_point: DVec3,
        geo_t: DVec3,
        geo_b: DVec3,
        geo_n: DVec3,
    ) -> f32 {
        let (mut card_hits, mut source_hits) = (0u32, 0u32);
        for j in 0..AO_SAMPLES {
            let seed = j + fragment * AO_SAMPLES;
            let hemi = hemisphere(stochastic(seed, 5), stochastic(seed, 7));
            let dir = (geo_t * hemi.x + geo_b * hemi.y + geo_n * hemi.z).normalize();
            let off = if dir.dot(pn) >= 0.0 {
                self.ao_offset
            } else {
                -self.ao_offset
            };
            if self
                .targets
                .hits(on_card + pn * off, dir, self.ao_length, |t| {
                    if t.triangle < self.card_count {
                        self.card_opaque(t.triangle, [t.b1, t.b2])
                    } else {
                        let kept = self.carded.kept[(t.triangle - self.card_count) as usize];
                        (self.opaque)(kept, [t.b1, t.b2])
                    }
                })
            {
                card_hits += 1;
            }
            if self.sources.hits(
                hit_point + geo_n * self.ao_offset,
                dir,
                self.ao_length,
                |s| (self.opaque)(s.triangle, [s.b1, s.b2]),
            ) {
                source_hits += 1;
            }
        }
        let source_open = 1.0 - source_hits as f32 / AO_SAMPLES as f32;
        let card_open = 1.0 - card_hits as f32 / AO_SAMPLES as f32;
        source_open
            / (MIN_CARD_ATTENUATION * source_open)
                .max(card_open)
                .max(1e-6)
    }
}

/// Packs a record, `back` where the source shows its back. A zero normal (a hit with no sample)
/// takes the reserved code, and a record without an occlusion ratio code 0.
fn encode(uv: [f32; 2], normal: DVec3, ao: Option<f32>, material: u32, back: bool) -> Record {
    let n = octahedral(normal.as_vec3().to_array(), NORMAL_BITS);
    let [u, v] = uv.map(|x| (saturate(x) * UV_MASK) as u32);
    let ao = ao.map_or(0, |ao| ((saturate(ao / AO_SCALE) * AO_MASK) as u32).max(1));
    Record {
        normal_section: n | (material << MATERIAL_SHIFT) | if back { CARD_SOURCE_BACK } else { 0 },
        uv_ao: u | (v << 12) | (ao << 24),
    }
}

/// NaN maps to 0.
fn saturate(x: f32) -> f32 {
    if x >= 0.0 { x.min(1.0) } else { 0.0 }
}

/// A unit vector in `2 × bits` bits, octahedral; a zero or non-finite vector takes the all-ones
/// code, which no unit vector does.
fn octahedral(n: [f32; 3], bits: u32) -> u32 {
    let reserved = u32::MAX >> (32 - 2 * bits);
    let sum = n[0].abs() + n[1].abs() + n[2].abs();
    if !(sum > 0.0 && sum.is_finite()) {
        return reserved;
    }
    let mask = (1u32 << bits) - 1;
    let max_q = (mask >> 1) as i32;
    let d = max_q as f32 / sum;
    let mut x = (n[0] * d).round() as i32;
    let mut y = (n[1] * d).round() as i32;
    if n[2] < 0.0 {
        let (mx, my) = (x >> 31, y >> 31);
        let tmp = max_q + mx + my;
        let tx = x;
        x = (tmp - (y ^ my)) ^ mx;
        y = (tmp - (tx ^ mx)) ^ my;
    }
    let packed = (((y + max_q) as u32 & mask) << bits) | ((x + max_q) as u32 & mask);
    if packed == reserved {
        reserved - 1
    } else {
        packed
    }
}

fn wang_hash(mut seed: u32) -> u32 {
    seed = (seed ^ 61) ^ (seed >> 16);
    seed = seed.wrapping_mul(9);
    seed ^= seed >> 4;
    seed = seed.wrapping_mul(0x27d4_eb2d);
    seed ^ (seed >> 15)
}

fn pcg(state: &mut u32) -> u32 {
    let prev = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((prev >> ((prev >> 28) + 4)) ^ prev).wrapping_mul(277_803_737);
    *state = prev;
    (word >> 22) ^ word
}

/// A number in [0, 1] from an index and a stream, as the bake kernel draws it.
fn stochastic(index: u32, stream: u32) -> f32 {
    let mut seed = wang_hash(index.wrapping_add(wang_hash(stream)));
    pcg(&mut seed) as f32 * (1.0 / u32::MAX as f32)
}

/// A direction on the +z hemisphere, uniform in solid angle.
fn hemisphere(ux: f32, uy: f32) -> DVec3 {
    let phi = 2.0 * std::f32::consts::PI * ux;
    let cos = 1.0 - uy;
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    DVec3::new(
        f64::from(sin * phi.cos()),
        f64::from(sin * phi.sin()),
        f64::from(cos),
    )
}

/// The barycentrics (of corners 1 and 2) of micro-triangle `index`'s corners at `level`, in the
/// micromap order Vulkan and Metal share.
pub(crate) fn micro_corners(index: u32, level: u32) -> [[f32; 2]; 3] {
    if level == 0 {
        return [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    }
    let prefix_eor = |mut x: u32| {
        x ^= x >> 1;
        x ^= x >> 2;
        x ^= x >> 4;
        x ^ (x >> 8)
    };
    let even = |mut x: u32| {
        x &= 0x5555_5555;
        x = (x | (x >> 1)) & 0x3333_3333;
        x = (x | (x >> 2)) & 0x0f0f_0f0f;
        x = (x | (x >> 4)) & 0x00ff_00ff;
        (x | (x >> 8)) & 0x0000_ffff
    };
    let b0 = even(index);
    let b1 = even(index >> 1);
    let fx = prefix_eor(b0);
    let fy = prefix_eor(b0 & !b1);
    let t = fy ^ b1;
    let level_mask = (1u32 << level) - 1;
    let iu = ((fx & !t) | (b0 & !t) | (!b0 & !fx & t)) & level_mask;
    let iv = (fy ^ b0) & level_mask;
    let iw = ((!fx & !t) | (b0 & !t) | (!b0 & fx & t)) & level_mask;

    let y_flip = (iu & 1) ^ (iv & 1) ^ (iw & 1) ^ 1;
    const LITERAL: u64 = 0x8888_8888_8888_8888 ^ 0xf000_f000_f000_f000 ^ 0xffff_0000_0000_0000;
    let x_flip =
        ((LITERAL >> (index & 63)) as u32 & 1) ^ ((LITERAL >> ((index >> 6) & 63)) as u32 & 1);
    let s = (-(level as f32)).exp2();
    let (u, v) = (iu as f32 * s, iv as f32 * s);
    [
        [u + x_flip as f32 * s, v + y_flip as f32 * s],
        [u + (1 - x_flip) as f32 * s, v + y_flip as f32 * s],
        [u + y_flip as f32 * s, v + (1 - y_flip) as f32 * s],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foliage::cards::{CardSettings, cards};

    /// The micro-triangles of a level tile the triangle: their areas sum to the whole, and the
    /// four of each parent lie inside it.
    #[test]
    fn micro_triangles_tile_their_parent() {
        let area = |c: [[f32; 2]; 3]| {
            ((c[1][0] - c[0][0]) * (c[2][1] - c[0][1]) - (c[2][0] - c[0][0]) * (c[1][1] - c[0][1]))
                .abs()
                / 2.0
        };
        for level in 1..5 {
            let n = 1u32 << (2 * level);
            let total: f32 = (0..n).map(|i| area(micro_corners(i, level))).sum();
            assert!((total - 0.5).abs() < 1e-5, "level {level}: {total}");
            for i in 0..n {
                let parent = micro_corners(i / 4, level - 1);
                let child = micro_corners(i, level);
                let centroid = [0, 1].map(|k| (child[0][k] + child[1][k] + child[2][k]) / 3.0);
                let sub = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
                let cross = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
                let sides: Vec<f32> = (0..3)
                    .map(|e| {
                        cross(
                            sub(parent[(e + 1) % 3], parent[e]),
                            sub(centroid, parent[e]),
                        )
                    })
                    .collect();
                assert!(
                    sides.iter().all(|&s| s >= 0.0) || sides.iter().all(|&s| s <= 0.0),
                    "level {level} index {i}"
                );
            }
        }
    }

    #[test]
    fn octahedral_round_trips() {
        let mask = (1u32 << NORMAL_BITS) - 1;
        let decode = |p: u32| {
            let max_q = (mask >> 1) as f32;
            let mut x = (p & mask) as f32 - max_q;
            let mut y = (p >> NORMAL_BITS) as f32 - max_q;
            let z = max_q - x.abs() - y.abs();
            if z < 0.0 {
                (x, y) = (
                    (max_q - y.abs()) * x.signum(),
                    (max_q - x.abs()) * y.signum(),
                );
            }
            let v = [x, y, z];
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            v.map(|c| c / l)
        };
        for n in [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.6, -0.48, 0.64],
            [-0.36, 0.48, -0.8],
        ] {
            let d = decode(octahedral(n, NORMAL_BITS));
            let dot = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
            assert!(dot > 0.9999, "{n:?} -> {d:?}");
        }
    }

    /// Three crossed leaves, each textured opaque where u < 0.5: the card over the leaf in the
    /// xy plane is opaque over that leaf's opaque half and clear over its other half, and its
    /// records point into the opaque half and see the leaf's front from the side it faces.
    #[test]
    fn bake_follows_leaf_opacity() {
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        let mut normals = Vec::new();
        let mut indices = Vec::new();
        for (u, v) in [
            (DVec3::X, DVec3::Y),
            (DVec3::X, DVec3::Z),
            (DVec3::Y, DVec3::Z),
        ] {
            let base = positions.len() as u32;
            for (a, b) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                positions.push((u * (a - 0.5) + v * (b - 0.5)).as_vec3().to_array());
                uvs.push([a as f32, b as f32]);
                normals.push(u.cross(v).as_vec3().to_array());
            }
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let carded = cards(
            &positions,
            &indices,
            &CardSettings {
                flatten: false,
                ..CardSettings::new(0.5)
            },
        );
        let source = Source {
            positions: &positions,
            normals: &normals,
            uvs: &uvs,
            indices: &indices,
            material: &[0; 6],
        };
        let u = |t: u32, [b1, b2]: [f64; 2]| {
            let c = [0, 1, 2].map(|k| f64::from(uvs[indices[3 * t as usize + k] as usize][0]));
            c[0] * (1.0 - b1 - b2) + c[1] * b1 + c[2] * b2
        };
        let baked = bake(&carded, &source, 2, &|t, b| u(t, b) < 0.5, true);
        let (c, card) = carded
            .cards
            .iter()
            .enumerate()
            .find(|(_, c)| Frame::new(c).n.z.abs() > 0.99)
            .expect("a card in the xy leaf's plane");
        let f = Frame::new(card);
        let level = card.level + 2;
        let (mut clear_left, mut opaque_right, mut left, mut right) = (0, 0, 0, 0);
        for i in 0..1u32 << (2 * level) {
            let k = micro_corners(i, level);
            let b = [0, 1].map(|j| (k[0][j] + k[1][j] + k[2][j]) / 3.0);
            let p = f.v[0] * f64::from(1.0 - b[0] - b[1])
                + f.v[1] * f64::from(b[0])
                + f.v[2] * f64::from(b[1]);
            if p.x.abs() > 0.45 || p.y.abs() > 0.45 || p.x.abs() < 0.05 || p.y.abs() < 0.05 {
                continue;
            }
            let opaque = baked[c].opacity[(i / 32) as usize] >> (i % 32) & 1 == 1;
            if p.x < 0.0 {
                left += 1;
                clear_left += usize::from(!opaque);
            } else {
                right += 1;
                opaque_right += usize::from(opaque);
            }
        }
        assert!(left > 0 && right > 0);
        assert_eq!(clear_left, 0, "clear micro-triangles over the opaque half");
        assert_eq!(
            opaque_right, 0,
            "opaque micro-triangles over the clear half"
        );
        assert!(!baked[c].records.is_empty());
        // The leaf's front faces +z.
        let front_seen = f.n.z > 0.0;
        for r in &baked[c].records {
            let u = (r[0].uv_ao & 0xfff) as f32 / UV_MASK;
            assert!(u < 0.5, "front record at u {u}");
            let backs = r.map(|r| r.normal_section & CARD_SOURCE_BACK != 0);
            assert_eq!(backs, [!front_seen, front_seen]);
        }
    }
}
