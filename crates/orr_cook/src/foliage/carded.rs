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

use orr_math::DVec3;
use orr_pack::mesh::{CARD_SUPER_SAMPLE, Section, SurfaceClass};
use rustc_hash::FxHashMap;

use super::bake::{self, Baked, Source};
use super::cards::{self, Card, CardSettings, Carded};
use super::levels::{self, PartTriangles};
use super::motion::Element;
use super::simplify::Simplifier;
use crate::mesh::maps::Opacity;
use crate::mesh::{MapSpec, MeshData, Pivots, SectionData};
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

/// A foliage mesh split into its rigid parts, each with its collapse chains, ready to take its
/// far forms at any error.
pub(crate) struct Foliage<'a> {
    m: &'a MeshData,
    section_of: Vec<u16>,
    parts: Vec<Chains>,
}

/// One rigid part of the source, over its own vertices.
struct Chains {
    /// Its triangles in the source.
    tris: Vec<u32>,
    /// Per local vertex, the mesh vertex.
    vertices: Vec<u32>,
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
    simplifier: Simplifier,
    /// Per triangle, ascending, the error from which simplification drops it.
    vanish: Vec<f32>,
    /// The skeleton joint that moves it; 0 where parts follow no skeleton.
    joint: u16,
}

impl<'a> Foliage<'a> {
    /// `m`'s parts with their chains at the foliage `margin`. A part's triangles never collapse
    /// into another's. With `rigged`, the parts follow a skeleton's joints.
    pub(crate) fn new(m: &'a MeshData, margin: f32, rigged: bool) -> Result<Self, String> {
        if m.sections.len() > MAX_SECTIONS {
            return Err(format!(
                "{} sections; cards name at most {MAX_SECTIONS}",
                m.sections.len()
            ));
        }
        let section_of = triangle_sections(m);
        let parts = part_triangles(m, &section_of)
            .into_par_iter()
            .map(|(key, tris)| Chains::new(m, key, tris, margin, rigged))
            .collect();
        Ok(Self {
            m,
            section_of,
            parts,
        })
    }

    /// Per part, the joint that moves it, its area and its vertices, for a refit.
    pub(crate) fn weighed(&self) -> Vec<(u16, f64, Vec<DVec3>)> {
        self.parts
            .iter()
            .map(|p| {
                let points: Vec<DVec3> = p
                    .positions
                    .iter()
                    .map(|q| DVec3::from(q.map(f64::from)))
                    .collect();
                let area = p
                    .indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| {
                        let [a, b, c] = t.map(|v| points[v as usize]);
                        (b - a).cross(c - a).length() / 2.0
                    })
                    .sum();
                (p.joint, area, points)
            })
            .collect()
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

    /// What the cards model at `error` holds, per part, without baking it, with the triangles
    /// of parts without cards at each of `record_errors`.
    pub(crate) fn census(&self, error: f32, record_errors: &[f32]) -> levels::Cards {
        let settings = CardSettings::new(error);
        let parts: Vec<(PartTriangles, f64)> = self
            .simplified(error)
            .par_iter()
            .zip(&self.parts)
            .map(|(part, c)| {
                let carded = cards::cards(&part.positions, &part.indices, &settings);
                let fragments = carded.cards.iter().map(|k| 4f64.powi(k.level as i32)).sum();
                let left = if carded.cards.is_empty() {
                    record_errors.iter().map(|&e| c.left_at(e)).collect()
                } else {
                    Vec::new()
                };
                let counts = PartTriangles {
                    joint: c.joint,
                    cards: carded.cards.len() as u32,
                    kept: carded.kept.len() as u32,
                    left,
                };
                (counts, fragments)
            })
            .collect();
        levels::Cards {
            fragments: parts.iter().map(|p| p.1).sum(),
            parts: parts.into_iter().map(|p| p.0).collect(),
            error: f64::from(error),
            proxy_error: self.proxy_error(),
        }
    }

    /// The far form `form` at `error` meters ([`Self::proxy_error`] for the proxy): the mesh to
    /// cook and, per card in the order of the card section's triangles, its micromap. Parts the
    /// cards leave whole keep their triangles simplified at `whole_error` instead, as the sample
    /// simplifies a plant's triangles by the motion its first part level loses. `opacity` is
    /// per section of the mesh.
    pub(crate) fn far(
        &self,
        opacity: &[Option<&Opacity>],
        form: Form,
        error: f32,
        whole_error: f32,
    ) -> (MeshData, Vec<CardMap>) {
        let m = self.m;
        let settings = CardSettings::new(error);
        // The proxy bakes the source, as the sample's does.
        let simplified = self.simplified(match form {
            Form::Cards => error,
            Form::Proxy => 0.0,
        });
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

        let mut out = Builder::new(m, uv_density(m));
        match form {
            Form::Cards => {
                let baked: Vec<(Part, Carded, Vec<Baked>)> = simplified
                    .into_par_iter()
                    .zip(&self.parts)
                    .map(|(part, c)| {
                        let carded = cards::cards(&part.positions, &part.indices, &settings);
                        if carded.cards.is_empty() {
                            let whole = c.simplify(whole_error, &self.section_of);
                            let carded = Carded::whole(whole.indices.len() / 3);
                            return (whole, carded, Vec::new());
                        }
                        let baked = part.bake(m, &carded, &|t, b| passes(&part, t, b));
                        (part, carded, baked)
                    })
                    .collect();
                for (part, carded, baked) in &baked {
                    for &t in &carded.kept {
                        out.keep(part, t);
                    }
                    for (card, b) in carded.cards.iter().zip(baked) {
                        let anchor = part.anchor(carded, card);
                        out.card(card, b, anchor);
                    }
                }
            }
            Form::Proxy => {
                let whole = Part::join(&simplified);
                let b = crate::mesh::position_bounds(&whole.positions);
                let carded = Carded {
                    cards: cards::proxy(b.min, b.max, &settings).to_vec(),
                    kept: Vec::new(),
                    group: vec![0; whole.indices.len() / 3],
                };
                let baked = whole.bake(m, &carded, &|t, b| passes(&whole, t, b));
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

impl Chains {
    fn new(m: &MeshData, key: u32, tris: Vec<u32>, margin: f32, rigged: bool) -> Self {
        let mut local: FxHashMap<u32, u32> = FxHashMap::default();
        let mut vertices = Vec::new();
        let mut indices = Vec::with_capacity(3 * tris.len());
        for &t in &tris {
            for k in 0..3 {
                let v = m.indices[3 * t as usize + k];
                let l = *local.entry(v).or_insert_with(|| {
                    vertices.push(v);
                    vertices.len() as u32 - 1
                });
                indices.push(l);
            }
        }
        let positions: Vec<[f32; 3]> = vertices.iter().map(|&v| m.positions[v as usize]).collect();
        let simplifier = Simplifier::new(&positions, &indices, margin);
        let mut vanish = simplifier.vanish(&indices);
        vanish.sort_unstable_by(f32::total_cmp);
        let joint = part_joint(m, key, rigged);
        Self {
            tris,
            vertices,
            positions,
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
            indices,
            sections,
        }
    }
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

/// Per rigid part of `m` in key order, its key and triangles.
fn part_triangles(m: &MeshData, section_of: &[u16]) -> Vec<(u32, Vec<u32>)> {
    let mut by_part: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    for t in 0..m.indices.len() as u32 / 3 {
        by_part
            .entry(part_key(m, t, section_of))
            .or_default()
            .push(t);
    }
    let mut parts: Vec<(u32, Vec<u32>)> = by_part.into_iter().collect();
    parts.sort_unstable_by_key(|p| p.0);
    parts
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

/// Per rigid part of `m`, in the order of [`Foliage`]'s, the joint that moves it and its
/// bounds. With `joints`, the parts follow a skeleton of that many joints.
pub(crate) fn elements(m: &MeshData, joints: Option<usize>) -> Result<Vec<Element>, String> {
    let section_of = triangle_sections(m);
    let mut out = Vec::new();
    for (key, tris) in part_triangles(m, &section_of) {
        let joint = part_joint(m, key, joints.is_some());
        if let Some(n) = joints
            && usize::from(joint) >= n
        {
            return Err(format!("a part follows joint {joint} of {n}"));
        }
        let corners = tris
            .iter()
            .flat_map(|&t| (0..3).map(move |k| 3 * t as usize + k));
        let points: Vec<[f32; 3]> = corners
            .map(|c| m.positions[m.indices[c] as usize])
            .collect();
        let (lo, hi) = bounds(&points);
        out.push(Element { joint, lo, hi });
    }
    Ok(out)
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

/// One part simplified, over its own vertices.
struct Part {
    /// Per local vertex, the mesh vertex.
    vertices: Vec<u32>,
    positions: Vec<[f32; 3]>,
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
            indices: Vec::new(),
            sections: Vec::new(),
        };
        for p in parts {
            let base = out.vertices.len() as u32;
            out.vertices.extend_from_slice(&p.vertices);
            out.positions.extend_from_slice(&p.positions);
            out.indices.extend(p.indices.iter().map(|&i| i + base));
            out.sections.extend_from_slice(&p.sections);
        }
        out
    }

    fn bake(
        &self,
        m: &MeshData,
        carded: &Carded,
        passes: &(dyn Fn(u32, [f64; 2]) -> bool + Sync),
    ) -> Vec<Baked> {
        let normals: Vec<[f32; 3]> = self
            .vertices
            .iter()
            .map(|&v| m.normals[v as usize])
            .collect();
        let uvs: Vec<[f32; 2]> = self
            .vertices
            .iter()
            .map(|&v| m.uvs.first().map_or([0.0; 2], |u| u[v as usize]))
            .collect();
        let material: Vec<u32> = self.sections.iter().map(|&s| u32::from(s)).collect();
        let source = Source {
            positions: &self.positions,
            normals: &normals,
            uvs: &uvs,
            indices: &self.indices,
            material: &material,
        };
        bake::bake(carded, &source, u32::from(CARD_SUPER_SAMPLE), passes)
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
    cards: Vec<([[f32; 3]; 3], u32)>,
    maps: Vec<CardMap>,
    /// uv length per meter of the cards' uvs.
    density: f64,
}

impl Builder {
    fn new(m: &MeshData, density: f64) -> Self {
        Self {
            kept: vec![Vec::new(); m.sections.len()],
            cards: Vec::new(),
            maps: Vec::new(),
            density,
        }
    }

    fn keep(&mut self, part: &Part, t: u32) {
        let s = part.sections[t as usize] as usize;
        let corners = (0..3).map(|k| part.vertices[part.indices[3 * t as usize + k] as usize]);
        self.kept[s].extend(corners);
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
            normals: m.normals.clone(),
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
            });
            debug_assert_eq!(anchors.len(), card_vertices);
        }
        (out, self.maps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
