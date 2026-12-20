//! The far forms of a foliage mesh, as NVIDIA's sample makes a plant's LOD1+ model and its proxy
//! (vk_forest_ray_tracing, `plant_lod_bake.cpp`, Apache 2.0): the mesh simplified at the cards'
//! error with the foliage margin, part by part, then each part's leaves turned into baked cards,
//! a part that cards don't pay for simplified by the motion the first part level loses instead;
//! or three baked cards over the whole mesh.
//!
//! The result is an ordinary mesh: the source's vertices and sections with the triangles kept,
//! then one more section holding the cards. Each card has three vertices of its own, its uv set 0
//! holding the card's index and corner, so welding never joins two cards. The page stores
//! [`CardMap::uvs`] in their place.

use orr_math::{DAffine3, DVec3};
use orr_pack::mesh::{CARD_SUPER_SAMPLE, Section, SurfaceClass};
use rustc_hash::FxHashMap;

use super::bake::{self, Baked, Source};
use super::cards::{self, Card, CardSettings, Carded};
use super::levels::{self, PartTriangles};
use super::motion::Element;
use super::simplify::Simplifier;
use crate::mesh::maps::Opacity;
use crate::mesh::{Elements, MapSpec, MeshData, Pivots, SectionData};
use crate::par::prelude::*;

/// Which far form to make.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Form {
    /// The simplified mesh with its leaves as cards, part by part.
    Cards,
    /// Three cards over the whole mesh, one part.
    Proxy,
}

/// One card's micromap and shading, in the pack's layout.
pub(crate) struct CardMap {
    /// Micromap level: the shading level plus [`CARD_SUPER_SAMPLE`].
    pub(crate) level: u8,
    /// A bit per micro-triangle, lowest first.
    pub(crate) states: Vec<u8>,
    /// The section record materials count from.
    pub(crate) section: u16,
    /// Shading level.
    pub(crate) shading_level: u8,
    /// Its blocks, then its records.
    pub(crate) shading: Vec<u8>,
    /// The rotation its states and shading already have: 0 for a card baked here, a cooked
    /// triangle's for one read back from a page.
    pub(crate) rotation: u8,
    /// Per corner, both uv sets the page stores: the card's plane at the source's mean uv density,
    /// so that a hit's texture footprint is the source's, as NVIDIA's sample takes it.
    pub(crate) uvs: [[f32; 2]; 3],
}

impl CardMap {
    /// The states for a triangle whose corner `j` is the card's corner `(j + rotation) % 3`.
    pub(crate) fn rotated_states(&self, rotation: u32) -> Vec<u8> {
        if rotation == 0 {
            return self.states.clone();
        }
        let level = u32::from(self.level);
        let mut out = vec![0u8; self.states.len()];
        for m in 0..1u32 << (2 * level) {
            let c = bake::micro_corners(m, level);
            let b1 = (c[0][0] + c[1][0] + c[2][0]) / 3.0;
            let b2 = (c[0][1] + c[1][1] + c[2][1]) / 3.0;
            let mut card = [0.0f32; 3];
            for (j, b) in [1.0 - b1 - b2, b1, b2].into_iter().enumerate() {
                card[(j + rotation as usize) % 3] = b;
            }
            let from = micro_index([card[1], card[2]], level);
            if self.states[from as usize / 8] >> (from % 8) & 1 == 1 {
                out[m as usize / 8] |= 1 << (m % 8);
            }
        }
        out
    }
}

/// The micro-triangle of a micromap at `level` that barycentrics `bary` fall in, in the order of
/// Vulkan's opacity micromaps, as the Metal trace and card shading find it.
pub(crate) fn micro_index(bary: [f32; 2], level: u32) -> u32 {
    let n = 1u32 << level;
    let at = bary.map(|x| x.clamp(0.0, 1.0) * n as f32);
    let mut u = (at[0] as u32).min(n - 1);
    let v = (at[1] as u32).min(n - 1);
    if u + v >= n {
        u = n - 1 - v;
    }
    let mut w = !(u + v);
    let upper = (at[0] - u as f32) + (at[1] - v as f32) >= 1.0;
    if upper && u + v < n - 1 {
        w = w.wrapping_sub(1);
    }
    let low = !(u ^ w) & (n - 1);
    let t = (u ^ v) & low;
    let mut f = t;
    f ^= f >> 1;
    f ^= f >> 2;
    f ^= f >> 4;
    f ^= f >> 8;
    let high = ((f ^ u) & !low) | t;
    let spread = |mut b: u32| {
        b &= n - 1;
        b = (b | (b << 8)) & 0x00ff_00ff;
        b = (b | (b << 4)) & 0x0f0f_0f0f;
        b = (b | (b << 2)) & 0x3333_3333;
        (b | (b << 1)) & 0x5555_5555
    };
    spread(low) | (spread(high) << 1)
}

/// The most sections a carded mesh's records can name: 4 bits of offset.
pub(crate) const MAX_SECTIONS: usize = 16;

/// A foliage mesh split into its rigid parts and the copies of source geometry they hold, each
/// with its collapse chains, ready to take its far forms at any error.
pub(crate) struct Foliage<'a> {
    m: &'a MeshData,
    section_of: Vec<u16>,
    /// Per rigid part, its triangles outside copies.
    parts: Vec<Chains>,
    /// The source geometry copies place, each in its own space.
    sources: Vec<Shared>,
    copies: Vec<Copy>,
}

/// Triangles over their own vertices, with their collapse chains.
struct Chains {
    /// Its triangles in the mesh.
    tris: Vec<u32>,
    /// Per local vertex, the mesh vertex.
    vertices: Vec<u32>,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    simplifier: Simplifier,
    /// Per triangle, ascending, the error from which simplification drops it.
    vanish: Vec<f32>,
    /// The skeleton joint that moves it; 0 where parts follow no skeleton.
    joint: u16,
}

/// A source geometry copies place, in its own space: the sample simplifies and bakes a geometry
/// once for every element that references it.
struct Shared {
    /// Over its first copy's triangles and vertices, positions and normals in its own space.
    chains: Chains,
    /// Its copies' largest scale (the sample's `maxElementTransformScale`).
    scale: f64,
    copies: u32,
}

/// One copy of a source geometry.
struct Copy {
    source: usize,
    joint: u16,
    /// Model space from the source's: a turn and a uniform `scale`.
    placement: DAffine3,
    scale: f64,
    /// Per local vertex of its source's chains, its mesh vertex.
    vertices: Vec<u32>,
}

impl<'a> Foliage<'a> {
    /// `m`'s parts and copies with their chains at the foliage `margin`. A part's triangles
    /// never collapse into another's. With `rigged`, the parts follow a skeleton's joints.
    pub(crate) fn new(m: &'a MeshData, margin: f32, rigged: bool) -> Result<Self, String> {
        if m.sections.len() > MAX_SECTIONS {
            return Err(format!(
                "{} sections; cards name at most {MAX_SECTIONS}",
                m.sections.len()
            ));
        }
        let section_of = triangle_sections(m);
        let plan = Plan::new(m, &section_of);
        let parts = plan
            .parts
            .into_par_iter()
            .map(|(key, tris)| {
                let (indices, vertices) = local(m, &tris);
                let positions = vertices.iter().map(|&v| m.positions[v as usize]).collect();
                let normals = vertices.iter().map(|&v| m.normals[v as usize]).collect();
                let joint = part_joint(m, key, rigged);
                Chains::new(tris, vertices, positions, normals, indices, margin, joint)
            })
            .collect();
        let mut sources: Vec<Option<Shared>> = Vec::new();
        let mut copies = Vec::with_capacity(plan.copies.len());
        let mut source_of: FxHashMap<u32, usize> = FxHashMap::default();
        for c in plan.copies {
            let (indices, vertices) = local(m, &c.tris);
            let s = *source_of.entry(c.source).or_insert_with(|| {
                sources.push(None);
                sources.len() - 1
            });
            match &mut sources[s] {
                Some(shared) => {
                    shared.scale = shared.scale.max(c.scale);
                    shared.copies += 1;
                }
                slot @ None => {
                    let inverse = c.placement.inverse();
                    let turn = c.placement.matrix3.transpose();
                    let positions = vertices
                        .iter()
                        .map(|&v| {
                            let p = DVec3::from(m.positions[v as usize].map(f64::from));
                            inverse.transform_point3(p).as_vec3().to_array()
                        })
                        .collect();
                    let normals = vertices
                        .iter()
                        .map(|&v| {
                            let n = DVec3::from(m.normals[v as usize].map(f64::from));
                            (turn * n).normalize_or_zero().as_vec3().to_array()
                        })
                        .collect();
                    let tris = c.tris.clone();
                    *slot = Some(Shared {
                        chains: Chains::new(
                            tris,
                            vertices.clone(),
                            positions,
                            normals,
                            indices,
                            margin,
                            0,
                        ),
                        scale: c.scale,
                        copies: 1,
                    });
                }
            }
            copies.push(Copy {
                source: s,
                joint: part_joint(m, c.key, rigged),
                placement: c.placement,
                scale: c.scale,
                vertices,
            });
        }
        Ok(Self {
            m,
            section_of,
            parts,
            sources: sources
                .into_iter()
                .map(|s| s.expect("a source has a copy"))
                .collect(),
            copies,
        })
    }

    /// Per part and per copy, the joint that moves it, its area and its vertices, for a refit.
    pub(crate) fn weighed(&self) -> Vec<(u16, f64, Vec<DVec3>)> {
        let mesh_points = |vertices: &[u32]| -> Vec<DVec3> {
            vertices
                .iter()
                .map(|&v| DVec3::from(self.m.positions[v as usize].map(f64::from)))
                .collect()
        };
        let area = |points: &[DVec3], indices: &[u32]| -> f64 {
            indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|v| points[v as usize]);
                    (b - a).cross(c - a).length() / 2.0
                })
                .sum()
        };
        let parts = self.parts.iter().map(|p| {
            let points = mesh_points(&p.vertices);
            (p.joint, area(&points, &p.indices), points)
        });
        let copies = self.copies.iter().map(|c| {
            let points = mesh_points(&c.vertices);
            let indices = &self.sources[c.source].chains.indices;
            (c.joint, area(&points, indices), points)
        });
        parts.chain(copies).collect()
    }

    /// The error of the three-card proxy: its cards stand five times their error across, as
    /// the widest side of the mesh's box.
    pub(crate) fn proxy_error(&self) -> f64 {
        let (lo, hi) = bounds(&self.m.positions);
        (hi - lo).max_element() / f64::from(CardSettings::new(1.0).scale)
    }

    /// The parts simplified at `error`.
    fn simplified(&self, error: f32) -> Vec<Part> {
        self.parts
            .par_iter()
            .map(|c| c.simplify(error, &self.section_of))
            .collect()
    }

    /// Each source at `error` in its copies' space, as the sample prices a geometry for all
    /// its references: simplified and its cards.
    fn shared(&self, error: f32) -> Vec<(Part, Carded)> {
        self.sources
            .par_iter()
            .map(|s| {
                let e = (f64::from(error) / s.scale) as f32;
                let settings = CardSettings::new(e).placed(s.copies);
                let part = s.chains.simplify(e, &self.section_of);
                let carded = cards::cards(&part.positions, &part.indices, &settings);
                (part, carded)
            })
            .collect()
    }

    /// What the cards model at `error` holds, per part and per copy, without baking it, with
    /// the triangles of those without cards at each of `record_errors`.
    pub(crate) fn census(&self, error: f32, record_errors: &[f32]) -> levels::Cards {
        let settings = CardSettings::new(error);
        let fragments = |carded: &Carded| -> f64 {
            carded.cards.iter().map(|k| 4f64.powi(k.level as i32)).sum()
        };
        let mut micromaps = 0.0;
        let mut total = 0.0;
        let mut parts: Vec<PartTriangles> = self
            .simplified(error)
            .par_iter()
            .zip(&self.parts)
            .map(|(part, c)| {
                let carded = cards::cards(&part.positions, &part.indices, &settings);
                let left = || left_at(c, record_errors, 1.0);
                (triangles(c.joint, &carded, left), fragments(&carded))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|(p, f)| {
                micromaps += f64::from(p.cards);
                total += f;
                p
            })
            .collect();
        let shared = self.shared(error);
        for (_, carded) in &shared {
            micromaps += carded.cards.len() as f64;
            total += fragments(carded);
        }
        for c in &self.copies {
            let chains = &self.sources[c.source].chains;
            let left = || left_at(chains, record_errors, c.scale);
            parts.push(triangles(c.joint, &shared[c.source].1, left));
        }
        levels::Cards {
            parts,
            micromaps,
            fragments: total,
            error: f64::from(error),
            proxy_error: self.proxy_error(),
        }
    }

    /// The far form `form` at `error` meters ([`Self::proxy_error`] for the proxy): the mesh to
    /// cook and, per card in the order of the card section's triangles, its micromap. Parts and
    /// sources the cards leave whole keep their triangles simplified at `whole_error` instead,
    /// as the sample simplifies a plant's triangles by the motion its first part level loses.
    /// A source's cards bake once and every copy places them. `opacity` is per section of the
    /// mesh.
    pub(crate) fn far(
        &self,
        opacity: &[Option<&Opacity>],
        form: Form,
        error: f32,
        whole_error: f32,
    ) -> (MeshData, Vec<CardMap>) {
        let m = self.m;
        let settings = CardSettings::new(error);
        let uv = |set: usize, v: u32| m.uvs.get(set).map_or([0.0; 2], |u| u[v as usize]);
        // Whether simplified triangle `t` of `part` passes its alpha test at barycentrics `b`.
        let passes = |part: &Part, t: u32, [b1, b2]: [f64; 2]| {
            let s = part.sections[t as usize] as usize;
            let Some(o) = opacity[s] else { return true };
            let set = o.uv_set();
            let corners =
                [0, 1, 2].map(|k| part.vertices[part.indices[3 * t as usize + k] as usize]);
            let b = [1.0 - b1 - b2, b1, b2];
            let mut at = [0.0f64; 2];
            for (c, w) in corners.iter().zip(b) {
                let p = uv(set, *c);
                at[0] += f64::from(p[0]) * w;
                at[1] += f64::from(p[1]) * w;
            }
            o.passes_at(at.map(|x| x as f32))
        };

        let bark: Vec<bool> = m
            .sections
            .iter()
            .map(|s| s.flags & Section::DOUBLE_SIDED == 0)
            .collect();
        let mut out = Builder::new(m, uv_density(m));
        match form {
            Form::Cards => {
                let baked: Vec<(Part, Carded, Vec<Baked>)> = self
                    .simplified(error)
                    .into_par_iter()
                    .zip(&self.parts)
                    .map(|(part, c)| {
                        let part = part.smooth_bark(&bark);
                        let carded = cards::cards(&part.positions, &part.indices, &settings);
                        if carded.cards.is_empty() {
                            let whole =
                                c.simplify(whole_error, &self.section_of).smooth_bark(&bark);
                            let carded = Carded::whole(whole.indices.len() / 3);
                            return (whole, carded, Vec::new());
                        }
                        let baked = part.bake(m, &carded, &|t, b| passes(&part, t, b), true);
                        (part, carded, baked)
                    })
                    .collect();
                for (part, carded, baked) in &baked {
                    out.place(part, carded, baked, DAffine3::IDENTITY);
                }
                let shared: Vec<(Part, Carded, Vec<Baked>)> = self
                    .shared(error)
                    .into_par_iter()
                    .map(|(part, carded)| {
                        let part = part.smooth_bark(&bark);
                        let baked = if carded.cards.is_empty() {
                            Vec::new()
                        } else {
                            part.bake(m, &carded, &|t, b| passes(&part, t, b), true)
                        };
                        (part, carded, baked)
                    })
                    .collect();
                for c in &self.copies {
                    let (part, carded, baked) = &shared[c.source];
                    if carded.cards.is_empty() {
                        let chains = &self.sources[c.source].chains;
                        let e = (f64::from(whole_error) / c.scale) as f32;
                        let whole = c
                            .part(m, &chains.simplify(e, &self.section_of))
                            .smooth_bark(&bark);
                        out.place(
                            &whole,
                            &Carded::whole(whole.indices.len() / 3),
                            &[],
                            c.placement,
                        );
                    } else {
                        let part = c.part(m, part).smooth_bark(&bark);
                        out.place(&part, carded, baked, c.placement);
                    }
                }
            }
            Form::Proxy => {
                // The proxy bakes the source, as the sample's does.
                let mut pieces = self.simplified(0.0);
                let sources: Vec<Part> = self
                    .sources
                    .par_iter()
                    .map(|s| s.chains.simplify(0.0, &self.section_of))
                    .collect();
                pieces.extend(self.copies.iter().map(|c| c.part(m, &sources[c.source])));
                let whole = Part::join(&pieces);
                let b = crate::mesh::position_bounds(&whole.positions);
                let carded = Carded {
                    cards: cards::proxy(b.min, b.max, &settings).to_vec(),
                    kept: Vec::new(),
                    group: vec![0; whole.indices.len() / 3],
                };
                // Unlike the sample's, the proxy's records hold no occlusion ratio. The ratio is
                // the share of the sky the plant's own leaves hide and its cards don't, measured
                // on the plant alone. Three cards over its box hide little of it, so the ratio
                // stands for nearly all of the plant's self-shadowing, but among neighbors that
                // hide much of the same sky it counts that shadow again, darkening the proxy
                // further than shading it without the ratio brightens it.
                let baked = whole.bake(m, &carded, &|t, b| passes(&whole, t, b), false);
                // The cards take any part's place: at the proxy's level every joint has merged
                // into its root, the joint NVIDIA's sample moves its last level by.
                let anchor = whole.vertices[whole.indices[0] as usize];
                for (card, b) in carded.cards.iter().zip(&baked) {
                    out.card(card, b, anchor);
                }
            }
        }
        out.finish(m)
    }
}

/// A part's or copy's counts at the cards' error, with `left` for one without cards.
fn triangles(joint: u16, carded: &Carded, left: impl FnOnce() -> Vec<u32>) -> PartTriangles {
    PartTriangles {
        joint,
        cards: carded.cards.len() as u32,
        kept: carded.kept.len() as u32,
        left: if carded.cards.is_empty() {
            left()
        } else {
            Vec::new()
        },
    }
}

/// Per error of `record_errors`, the triangles of `chains` left there, placed at `scale`.
fn left_at(chains: &Chains, record_errors: &[f32], scale: f64) -> Vec<u32> {
    record_errors
        .iter()
        .map(|&e| chains.left_at((f64::from(e) / scale) as f32))
        .collect()
}

impl Chains {
    fn new(
        tris: Vec<u32>,
        vertices: Vec<u32>,
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        indices: Vec<u32>,
        margin: f32,
        joint: u16,
    ) -> Self {
        let simplifier = Simplifier::new(&positions, &indices, margin);
        let mut vanish = simplifier.vanish(&indices);
        vanish.sort_unstable_by(f32::total_cmp);
        Self {
            tris,
            vertices,
            positions,
            normals,
            indices,
            simplifier,
            vanish,
            joint,
        }
    }

    /// Its triangles left at `error` meters.
    fn left_at(&self, error: f32) -> u32 {
        self.vanish.len() as u32 - self.vanish.partition_point(|&v| v <= error) as u32
    }

    fn simplify(&self, error: f32, section_of: &[u16]) -> Part {
        let (indices, source) = self.simplifier.simplify(&self.indices, error);
        let sections = source
            .iter()
            .map(|&s| section_of[self.tris[s as usize] as usize])
            .collect();
        Part {
            vertices: self.vertices.clone(),
            positions: self.positions.clone(),
            normals: self.normals.clone(),
            indices,
            sections,
        }
    }
}

impl Copy {
    /// `source`, a simplification of its source, as this copy places it: its own vertices.
    fn part(&self, m: &MeshData, source: &Part) -> Part {
        let at = |v: &u32| *v as usize;
        Part {
            positions: self.vertices.iter().map(|v| m.positions[at(v)]).collect(),
            normals: self.vertices.iter().map(|v| m.normals[at(v)]).collect(),
            vertices: self.vertices.clone(),
            indices: source.indices.clone(),
            sections: source.sections.clone(),
        }
    }
}

/// Triangles `tris` of `m` over their own vertices: local corners, and per local vertex, in
/// order of first use, its mesh vertex.
fn local(m: &MeshData, tris: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut at: FxHashMap<u32, u32> = FxHashMap::default();
    let mut vertices = Vec::new();
    let mut indices = Vec::with_capacity(3 * tris.len());
    for &t in tris {
        for k in 0..3 {
            let v = m.indices[3 * t as usize + k];
            indices.push(*at.entry(v).or_insert_with(|| {
                vertices.push(v);
                vertices.len() as u32 - 1
            }));
        }
    }
    (indices, vertices)
}

/// How `m`'s triangles split: per rigid part in key order its triangles outside copies, and
/// the copies of source geometry ([`crate::mesh::Elements`]) that share their source's.
struct Plan {
    parts: Vec<(u32, Vec<u32>)>,
    copies: Vec<Planned>,
}

/// A copy: its source, the part it belongs to, its placement and scale, and its triangles in
/// mesh order.
struct Planned {
    source: u32,
    key: u32,
    placement: DAffine3,
    scale: f64,
    tris: Vec<u32>,
}

impl Plan {
    /// A copy shares its source's only where its placement is a turn and a uniform scale, its
    /// triangles lie in one part and match the source's first copy's, triangle by triangle
    /// and corner by corner; the rest stay with their parts.
    fn new(m: &MeshData, section_of: &[u16]) -> Self {
        let mut by_part: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let elements = m.parts.as_ref().and_then(|p| p.elements.as_ref());
        let mut of_element: Vec<Vec<u32>> =
            vec![Vec::new(); elements.map_or(0, |e| e.sources.len())];
        for t in 0..m.indices.len() as u32 / 3 {
            let e = elements.map_or(Elements::NONE, |e| e.of[m.indices[3 * t as usize] as usize]);
            if e == Elements::NONE {
                by_part
                    .entry(part_key(m, t, section_of))
                    .or_default()
                    .push(t);
            } else {
                of_element[e as usize].push(t);
            }
        }
        let mut copies = Vec::new();
        // Per source, its first copy's sections and corners.
        let mut first: FxHashMap<u32, (Vec<u16>, Vec<u32>)> = FxHashMap::default();
        if let Some(e) = elements {
            for (i, tris) in of_element.into_iter().enumerate() {
                let key = tris.first().map(|&t| part_key(m, t, section_of));
                let placement = e.placements[i];
                let shape = || {
                    let sections: Vec<u16> = tris.iter().map(|&t| section_of[t as usize]).collect();
                    (sections, local(m, &tris).0)
                };
                let kept = match (key, similarity(placement)) {
                    (Some(key), Some(scale))
                        if tris.iter().all(|&t| part_key(m, t, section_of) == key) =>
                    {
                        let shape = shape();
                        let same = first.entry(e.sources[i]).or_insert_with(|| shape.clone());
                        (*same == shape).then_some((key, scale))
                    }
                    _ => None,
                };
                match kept {
                    Some((key, scale)) => copies.push(Planned {
                        source: e.sources[i],
                        key,
                        placement,
                        scale,
                        tris,
                    }),
                    None => {
                        for t in tris {
                            by_part
                                .entry(part_key(m, t, section_of))
                                .or_default()
                                .push(t);
                        }
                    }
                }
            }
        }
        let mut parts: Vec<(u32, Vec<u32>)> = by_part
            .into_iter()
            .map(|(k, mut tris)| {
                tris.sort_unstable();
                (k, tris)
            })
            .collect();
        parts.sort_unstable_by_key(|p| p.0);
        Self { parts, copies }
    }
}

/// The scale of `a` where its linear part is a turn (no mirror) and a uniform scale.
fn similarity(a: DAffine3) -> Option<f64> {
    let l = a.matrix3;
    let det = l.determinant();
    if det.is_nan() || det <= 0.0 {
        return None;
    }
    let scale = det.cbrt();
    let turn = l * (1.0 / scale);
    let gram = turn.transpose() * turn;
    gram.abs_diff_eq(orr_math::DMat3::IDENTITY, 1e-4)
        .then_some(scale)
}

/// The area-weighted geometric mean of `m`'s uv set 0 length per meter, NVIDIA's average texture
/// uv density; 0 without uvs.
fn uv_density(m: &MeshData) -> f64 {
    let Some(uvs) = m.uvs.first() else { return 0.0 };
    let (mut log_sum, mut area_sum) = (0.0f64, 0.0f64);
    for t in m.indices.as_chunks::<3>().0 {
        let p = t.map(|v| DVec3::from(m.positions[v as usize].map(f64::from)));
        let u = t.map(|v| uvs[v as usize].map(f64::from));
        let area = (p[1] - p[0]).cross(p[2] - p[0]).length();
        let uv_area = ((u[1][0] - u[0][0]) * (u[2][1] - u[0][1])
            - (u[2][0] - u[0][0]) * (u[1][1] - u[0][1]))
            .abs();
        if area > 0.0 && uv_area > 0.0 {
            log_sum += area * (uv_area / area).sqrt().ln();
            area_sum += area;
        }
    }
    if area_sum > 0.0 {
        (log_sum / area_sum).exp()
    } else {
        0.0
    }
}

/// Per triangle of `m`, its section.
fn triangle_sections(m: &MeshData) -> Vec<u16> {
    let mut out = vec![0u16; m.indices.len() / 3];
    for (s, sec) in m.sections.iter().enumerate() {
        out[sec.indices.start / 3..sec.indices.end / 3].fill(s as u16);
    }
    out
}

/// The skeleton joint that moves part `key` of `m`, where its parts follow one (`rigged`); 0
/// where they do not.
fn part_joint(m: &MeshData, key: u32, rigged: bool) -> u16 {
    match &m.parts {
        Some(p) if rigged => {
            let value = if p.by_section {
                key / m.sections.len() as u32
            } else {
                key
            };
            // Without a joint per value, the value is the joint.
            p.joints
                .as_ref()
                .map_or(value as u16, |j| j[value as usize])
        }
        _ => 0,
    }
}

/// Per rigid part of `m` and per copy of source geometry it holds, the joint that moves it and
/// its bounds, a copy's in its source's space. With `joints`, the parts follow a skeleton of
/// that many joints. Also the number of rigid parts.
pub(crate) fn elements(
    m: &MeshData,
    joints: Option<usize>,
) -> Result<(Vec<Element>, usize), String> {
    let section_of = triangle_sections(m);
    let plan = Plan::new(m, &section_of);
    let joint_of = |key: u32| {
        let joint = part_joint(m, key, joints.is_some());
        match joints {
            Some(n) if usize::from(joint) >= n => {
                Err(format!("a part follows joint {joint} of {n}"))
            }
            _ => Ok(joint),
        }
    };
    let points = |tris: &[u32]| -> Vec<[f32; 3]> {
        tris.iter()
            .flat_map(|&t| (0..3).map(move |k| m.indices[3 * t as usize + k]))
            .map(|v| m.positions[v as usize])
            .collect()
    };
    let mut keys: Vec<u32> = plan.parts.iter().map(|p| p.0).collect();
    let mut out = Vec::new();
    for (key, tris) in &plan.parts {
        let (lo, hi) = bounds(&points(tris));
        out.push(Element::part(joint_of(*key)?, lo, hi));
    }
    for c in &plan.copies {
        let inverse = c.placement.inverse();
        let local: Vec<[f32; 3]> = points(&c.tris)
            .into_iter()
            .map(|p| {
                let p = inverse.transform_point3(DVec3::from(p.map(f64::from)));
                p.as_vec3().to_array()
            })
            .collect();
        let (lo, hi) = bounds(&local);
        out.push(Element::placed(joint_of(c.key)?, lo, hi, c.placement));
        keys.push(c.key);
    }
    keys.sort_unstable();
    keys.dedup();
    Ok((out, keys.len()))
}

/// The rigid part triangle `t` belongs to, as [`crate::mesh::PartData`] names parts.
fn part_key(m: &MeshData, t: u32, section_of: &[u16]) -> u32 {
    let Some(p) = &m.parts else { return 0 };
    let value = u32::from(p.values[m.indices[3 * t as usize] as usize]);
    if p.by_section {
        value * m.sections.len() as u32 + u32::from(section_of[t as usize])
    } else {
        value
    }
}

fn bounds(positions: &[[f32; 3]]) -> (DVec3, DVec3) {
    let b = crate::mesh::position_bounds(positions);
    (b.min.map(f64::from).into(), b.max.map(f64::from).into())
}

/// Simplified triangles over their own vertices.
struct Part {
    /// Per local vertex, the mesh vertex.
    vertices: Vec<u32>,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    /// Simplified triangles, local corners.
    indices: Vec<u32>,
    /// Per simplified triangle, its section.
    sections: Vec<u16>,
}

impl Part {
    /// Parts side by side as one.
    fn join(parts: &[Part]) -> Self {
        let mut out = Self {
            vertices: Vec::new(),
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            sections: Vec::new(),
        };
        for p in parts {
            let base = out.vertices.len() as u32;
            out.vertices.extend_from_slice(&p.vertices);
            out.positions.extend_from_slice(&p.positions);
            out.normals.extend_from_slice(&p.normals);
            out.indices.extend(p.indices.iter().map(|&i| i + base));
            out.sections.extend_from_slice(&p.sections);
        }
        out
    }

    /// With the normals of its bark's vertices recomputed over the simplified surface, as the
    /// sample does before it bakes or keeps a simplified geometry (`recomputeBarkVertexNormals`):
    /// simplification leaves a vertex the normal of faces it collapsed. A vertex takes the
    /// area-weighted sum of its bark triangles' normals, turned to the side of the normal it
    /// had; one no bark triangle reaches, or whose sum cancels, keeps its own. Bark is what a
    /// one-sided section holds (per section, `bark`); leaves keep the normals they are given.
    fn smooth_bark(mut self, bark: &[bool]) -> Self {
        let mut sum = vec![DVec3::ZERO; self.positions.len()];
        for (t, &section) in self.indices.as_chunks::<3>().0.iter().zip(&self.sections) {
            if !bark[usize::from(section)] {
                continue;
            }
            let [a, b, c] = t.map(|v| DVec3::from(self.positions[v as usize].map(f64::from)));
            let n = (b - a).cross(c - a);
            if n.is_finite() {
                t.iter().for_each(|&v| sum[v as usize] += n);
            }
        }
        for (normal, n) in self.normals.iter_mut().zip(sum) {
            if n.length_squared() > 1e-20 {
                let n = n.normalize();
                let had = DVec3::from(normal.map(f64::from));
                *normal = if n.dot(had) < 0.0 { -n } else { n }.as_vec3().to_array();
            }
        }
        self
    }

    fn bake(
        &self,
        m: &MeshData,
        carded: &Carded,
        passes: &(dyn Fn(u32, [f64; 2]) -> bool + Sync),
        occlusion: bool,
    ) -> Vec<Baked> {
        let uvs: Vec<[f32; 2]> = self
            .vertices
            .iter()
            .map(|&v| m.uvs.first().map_or([0.0; 2], |u| u[v as usize]))
            .collect();
        let material: Vec<u32> = self.sections.iter().map(|&s| u32::from(s)).collect();
        let source = Source {
            positions: &self.positions,
            normals: &self.normals,
            uvs: &uvs,
            indices: &self.indices,
            material: &material,
        };
        bake::bake(
            carded,
            &source,
            u32::from(CARD_SUPER_SAMPLE),
            passes,
            occlusion,
        )
    }

    /// The mesh vertex a card takes its part, pivot and skin from: the first corner of its
    /// group's first triangle.
    fn anchor(&self, carded: &Carded, card: &Card) -> u32 {
        let t = carded
            .group
            .iter()
            .position(|&g| g == card.group)
            .expect("a card stands for some triangle");
        self.vertices[self.indices[3 * t] as usize]
    }
}

/// The far form's mesh as it grows.
struct Builder {
    /// Kept triangles per section, mesh corners.
    kept: Vec<Vec<u32>>,
    /// Per mesh vertex, its normal: the kept triangles' part's.
    normals: Vec<[f32; 3]>,
    cards: Vec<([[f32; 3]; 3], u32)>,
    maps: Vec<CardMap>,
    /// uv length per meter of the cards' uvs.
    density: f64,
}

impl Builder {
    fn new(m: &MeshData, density: f64) -> Self {
        Self {
            kept: vec![Vec::new(); m.sections.len()],
            normals: m.normals.clone(),
            cards: Vec::new(),
            maps: Vec::new(),
            density,
        }
    }

    /// `part`'s kept triangles and its cards, the cards placed by `placement`.
    fn place(&mut self, part: &Part, carded: &Carded, baked: &[Baked], placement: DAffine3) {
        for &t in &carded.kept {
            self.keep(part, t);
        }
        for (card, b) in carded.cards.iter().zip(baked) {
            let corners = card.corners.map(|c| {
                let p = placement.transform_point3(DVec3::from(c.map(f64::from)));
                p.as_vec3().to_array()
            });
            let placed = Card { corners, ..*card };
            self.card(&placed, b, part.anchor(carded, card));
        }
    }

    fn keep(&mut self, part: &Part, t: u32) {
        let s = part.sections[t as usize] as usize;
        for k in 0..3 {
            let local = part.indices[3 * t as usize + k] as usize;
            let v = part.vertices[local];
            self.normals[v as usize] = part.normals[local];
            self.kept[s].push(v);
        }
    }

    fn card(&mut self, card: &Card, b: &Baked, anchor: u32) {
        let level = card.level as u8 + CARD_SUPER_SAMPLE as u8;
        let bits = 1usize << (2 * u32::from(level));
        let mut states: Vec<u8> = bytemuck::cast_slice(&b.opacity).to_vec();
        states.resize(bits.div_ceil(8), 0);
        let mut shading: Vec<u8> = bytemuck::cast_slice(&b.blocks).to_vec();
        shading.extend_from_slice(bytemuck::cast_slice(&b.records));
        let [a, bc, c] = card.corners.map(|p| DVec3::from(p.map(f64::from)));
        let along = (bc - a).normalize_or(DVec3::X);
        let across = (bc - a).cross(c - a).normalize_or(DVec3::Z).cross(along);
        let uvs = [a, bc, c]
            .map(|p| [along.dot(p - a), across.dot(p - a)].map(|x| (x * self.density) as f32));
        self.maps.push(CardMap {
            level,
            states,
            section: b.material as u16,
            shading_level: card.level as u8,
            shading,
            rotation: 0,
            uvs,
        });
        self.cards.push((card.corners, anchor));
    }

    fn finish(self, m: &MeshData) -> (MeshData, Vec<CardMap>) {
        let mut indices = Vec::new();
        let mut sections: Vec<SectionData> = Vec::with_capacity(m.sections.len() + 1);
        for (s, kept) in m.sections.iter().zip(&self.kept) {
            let start = indices.len();
            indices.extend_from_slice(kept);
            sections.push(SectionData {
                indices: (start..indices.len()).into(),
                ..s.clone()
            });
        }
        let mut out = MeshData {
            positions: m.positions.clone(),
            normals: self.normals,
            tangents: m.tangents.clone(),
            uvs: m.uvs.clone(),
            colors: m.colors.clone(),
            indices,
            sections: Vec::new(),
            skin: None,
            parts: None,
            min_exponent: m.min_exponent,
        };
        if out.uvs.is_empty() {
            out.uvs.push(vec![[0.0; 2]; out.positions.len()]);
        }
        let mut anchors = Vec::with_capacity(3 * self.cards.len());
        let start = out.indices.len();
        for (i, (corners, anchor)) in self.cards.iter().enumerate() {
            let [a, b, c] = corners.map(|p| DVec3::from(p.map(f64::from)));
            let n = (b - a)
                .cross(c - a)
                .normalize_or(DVec3::Z)
                .as_vec3()
                .to_array();
            let t = (b - a).normalize_or(DVec3::X).as_vec3();
            for (k, p) in corners.iter().enumerate() {
                out.indices.push(out.positions.len() as u32);
                out.positions.push(*p);
                out.normals.push(n);
                if let Some(ts) = &mut out.tangents {
                    ts.push([t.x, t.y, t.z, 1.0]);
                }
                out.uvs[0].push([i as f32, k as f32]);
                for set in &mut out.uvs[1..] {
                    set.push([0.0; 2]);
                }
                if let Some(cs) = &mut out.colors {
                    cs.push([1.0; 4]);
                }
                anchors.push(*anchor);
            }
        }
        sections.push(SectionData {
            indices: (start..out.indices.len()).into(),
            flags: Section::DOUBLE_SIDED | SurfaceClass::Opaque.flags(),
            subsurface: false,
            maps: MapSpec::default(),
            frame: None,
        });
        out.sections = sections;
        // The far forms keep the parts and skin, each card taking its anchor's.
        {
            let card_vertices = out.positions.len() - m.positions.len();
            let at = |a: &u32| *a as usize;
            out.skin = m.skin.as_ref().map(|s| crate::mesh::Skin {
                joints: s
                    .joints
                    .iter()
                    .copied()
                    .chain(anchors.iter().map(|a| s.joints[at(a)]))
                    .collect(),
                weights: s
                    .weights
                    .iter()
                    .copied()
                    .chain(anchors.iter().map(|a| s.weights[at(a)]))
                    .collect(),
            });
            out.parts = m.parts.as_ref().map(|p| crate::mesh::PartData {
                values: p
                    .values
                    .iter()
                    .copied()
                    .chain(anchors.iter().map(|a| p.values[at(a)]))
                    .collect(),
                count: p.count,
                by_section: p.by_section,
                pivots: match &p.pivots {
                    Pivots::PerVertex(v) => Pivots::PerVertex(
                        v.iter()
                            .copied()
                            .chain(anchors.iter().map(|a| v[at(a)]))
                            .collect(),
                    ),
                    Pivots::PerValue(v) => Pivots::PerValue(v.clone()),
                    Pivots::Origin => Pivots::Origin,
                },
                joints: p.joints.clone(),
                elements: None,
            });
            debug_assert_eq!(anchors.len(), card_vertices);
        }
        (out, self.maps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bark vertex takes the area-weighted normal of the simplified faces around it, on the
    /// side of its own; a leaf's vertex keeps its own.
    #[test]
    fn bark_normals_follow_the_simplified_surface() {
        // A bark tent over its ridge, then a leaf, both with normals pointing down.
        let part = Part {
            vertices: (0..7).collect(),
            positions: vec![
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 5.0],
                [1.0, 0.0, 5.0],
                [0.0, 1.0, 5.0],
            ],
            normals: vec![[0.0, -1.0, 0.0]; 7],
            indices: vec![0, 1, 2, 0, 2, 3, 4, 5, 6],
            sections: vec![0, 0, 1],
        };
        let p = part.smooth_bark(&[true, false]);
        let tri = |a: usize, b: usize, c: usize| {
            let [a, b, c] = [a, b, c].map(|v| DVec3::from(p.positions[v].map(f64::from)));
            (b - a).cross(c - a)
        };
        let (left, right) = (tri(0, 1, 2), tri(0, 2, 3));
        let down = |n: DVec3| if n.y > 0.0 { -n } else { n };
        let close = |v: usize, n: DVec3| {
            let n = down(n.normalize());
            assert!(
                DVec3::from(p.normals[v].map(f64::from)).distance(n) < 1e-6,
                "{v}"
            );
        };
        close(0, left + right);
        close(1, left);
        close(3, right);
        assert_eq!(p.normals[4..], [[0.0, -1.0, 0.0]; 3]);
    }

    /// Every micro-triangle's centroid indexes back to it, and a rotation by three thirds is
    /// none.
    #[test]
    fn micro_index_inverts_micro_corners() {
        for level in 0..6 {
            for m in 0..1u32 << (2 * level) {
                let c = bake::micro_corners(m, level);
                let b = [0, 1].map(|a| (c[0][a] + c[1][a] + c[2][a]) / 3.0);
                assert_eq!(micro_index(b, level), m, "level {level}");
            }
        }
        let map = CardMap {
            level: 3,
            states: (0..8u8).map(|i| i.wrapping_mul(37) ^ 0x5a).collect(),
            section: 0,
            shading_level: 1,
            shading: Vec::new(),
            uvs: [[0.0; 2]; 3],
            rotation: 0,
        };
        let once = CardMap {
            states: map.rotated_states(1),
            ..map
        };
        let twice = CardMap {
            states: once.rotated_states(1),
            ..once
        };
        assert_eq!(twice.rotated_states(1), map_states());
        fn map_states() -> Vec<u8> {
            (0..8u8).map(|i| i.wrapping_mul(37) ^ 0x5a).collect()
        }
    }

    /// A leaf, a bent fan of triangles, and copies of it turned about the vertical, one at
    /// twice the size, each an element of one source.
    fn leaves() -> (MeshData, Vec<DAffine3>) {
        let ring = 8;
        let mut source = vec![[0.0f32, 0.0, 0.0]];
        for k in 0..ring {
            let a = std::f32::consts::TAU * k as f32 / ring as f32;
            source.push([0.1 * a.cos(), 0.02 * (2.0 * a).sin(), 0.05 * a.sin()]);
        }
        let fan: Vec<u32> = (0..ring)
            .flat_map(|k| [0, 1 + k, 1 + (k + 1) % ring])
            .collect();
        let placements: Vec<DAffine3> = (0..6)
            .map(|k| {
                let turn = orr_math::DQuat::from_rotation_y(f64::from(k) * 1.0);
                let scale = if k == 5 { 2.0 } else { 1.0 };
                DAffine3::from_scale_rotation_translation(
                    DVec3::splat(scale),
                    turn,
                    turn * DVec3::new(1.0, 1.0, 0.0),
                )
            })
            .collect();
        let mut m = MeshData {
            positions: Vec::new(),
            normals: Vec::new(),
            tangents: None,
            uvs: vec![Vec::new()],
            colors: None,
            indices: Vec::new(),
            sections: Vec::new(),
            skin: None,
            parts: None,
            min_exponent: None,
        };
        let mut of = Vec::new();
        for (e, a) in placements.iter().enumerate() {
            let base = m.positions.len() as u32;
            for p in &source {
                let q = a.transform_point3(DVec3::from(p.map(f64::from)));
                m.positions.push(q.as_vec3().to_array());
                m.normals.push(
                    a.matrix3
                        .mul_vec3(DVec3::Y)
                        .normalize()
                        .as_vec3()
                        .to_array(),
                );
                m.uvs[0].push([p[0], p[2]]);
                of.push(e as u32);
            }
            m.indices.extend(fan.iter().map(|&i| base + i));
        }
        m.sections.push(SectionData {
            indices: (0..m.indices.len()).into(),
            flags: 0,
            subsurface: false,
            maps: MapSpec::default(),
            frame: None,
        });
        m.parts = Some(crate::mesh::PartData {
            values: vec![0; m.positions.len()],
            count: 1,
            by_section: false,
            pivots: Pivots::Origin,
            joints: None,
            elements: Some(Elements {
                of,
                sources: vec![7; placements.len()],
                placements: placements.clone(),
            }),
        });
        (m, placements)
    }

    #[test]
    fn copies_of_a_source_share_its_cards_and_bounds() {
        let (m, placements) = leaves();
        let f = Foliage::new(&m, 0.03, false).unwrap();
        assert_eq!((f.parts.len(), f.sources.len(), f.copies.len()), (0, 1, 6));
        let scale = f.sources[0].scale;
        assert!((scale - 2.0).abs() < 1e-9, "{scale}");

        let (far, maps) = f.far(&[None], Form::Cards, 0.1, 0.0);
        let per_copy = maps.len() / placements.len();
        assert!(per_copy > 0 && per_copy * placements.len() == maps.len());
        let card_section = far.sections.last().unwrap().indices;
        let corner = |card: usize, k: usize| {
            let v = far.indices[card_section.start + 3 * card + k];
            DVec3::from(far.positions[v as usize].map(f64::from))
        };
        for (c, a) in placements.iter().enumerate().skip(1) {
            for i in 0..per_copy {
                let (first, this) = (&maps[i], &maps[c * per_copy + i]);
                assert_eq!(first.states, this.states, "copy {c} card {i}");
                assert_eq!(first.shading, this.shading, "copy {c} card {i}");
                // The same card in the source's space, placed by each copy.
                for k in 0..3 {
                    let source = placements[0].inverse().transform_point3(corner(i, k));
                    let placed = corner(c * per_copy + i, k);
                    assert!(a.transform_point3(source).distance(placed) < 1e-5);
                }
            }
        }

        let (elements, parts) = elements(&m, None).unwrap();
        assert_eq!((elements.len(), parts), (6, 1));
        for e in &elements {
            assert!((e.hi - e.lo).max_element() < 0.21, "{:?} {:?}", e.lo, e.hi);
        }
    }
}
