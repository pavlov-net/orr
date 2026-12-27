//! The far forms of a foliage mesh, as van Antwerpen et al., "Real-time Path Tracing of Massive
//! Dynamic Foliage" (HPG 2026) §6-7 makes a plant's LOD 1+ geometry and its last level, after
//! NVIDIA's sample (vk_forest_ray_tracing, `plant_lod_bake.cpp`, Apache 2.0): every part and
//! source geometry simplified at one LOD 1 error by conservative contraction, then its chunks
//! that pay for it turned into baked cards; or three baked cards over the whole plant's box.
//!
//! A source's copies share its chunks and their micromaps, as the paper's and the sample's do, or
//! flatten into the parts that hold them, where their triangles chunk with their neighbors':
//! sharing pays for each micromap once, flattening makes fewer and fuller chunks. [`choose`]
//! takes the cheaper per source.
//!
//! The result is an ordinary mesh: the source's vertices and sections with the triangles kept,
//! then one more section holding the cards. Each card has three vertices of its own, its uv set 0
//! holding the card's index and corner, so welding never joins two cards. The page stores
//! [`PlacedCard::uvs`] in their place. The cards' micromaps and shading go to card sets
//! ([`orr_pack::cards`]): one per source geometry whose copies share its cards, which every copy
//! of it and, where its family shares it, every model of the family names, and one for the parts.

use std::sync::Arc;

use orr_math::{DAffine3, DVec3};
use orr_pack::cards::{self as card_sets, CardIn, MAX_CARDS};
use orr_pack::mesh::{Section, SurfaceClass};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::collections::hash_map::Entry;

use super::bake::{self, Baked, Source};
use super::cards::{self, Card, CardSettings, Carded};
use super::levels::{self, Triangles, micromap_bytes};
use super::math::bounds;
use super::motion::Element;
use super::simplify::Simplifier;
use crate::mesh::copies::{Plan, compact, local};
use crate::mesh::maps::Opacity;
use crate::mesh::{CookedCards, MapSpec, MeshData, Pivots, SectionData};
use crate::par::prelude::*;

/// Which far form to make.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Form {
    /// The simplified mesh with its leaves as cards, part by part.
    Cards,
    /// Three cards over the whole mesh, one part.
    Proxy,
}

/// A far form's cards: the card sets they name, and per triangle of the card section, by the card
/// index its vertices' uv set 0 holds, where it takes its card from.
pub(crate) struct Cards {
    pub(crate) sets: Vec<CardSet>,
    pub(crate) placed: Vec<PlacedCard>,
}

/// A card set as a mesh names it, and per section of the set the section of the mesh it is.
pub(crate) struct CardSet {
    pub(crate) cards: Arc<CookedCards>,
    pub(crate) sections: Vec<u16>,
}

/// One card triangle: its card, the set and the card in it, whose micromap states and frame count
/// from the triangle's corners in order.
#[derive(Copy, Clone)]
pub(crate) struct PlacedCard {
    pub(crate) set: u32,
    pub(crate) card: u32,
    /// Per corner, both uv sets the page stores: the card's plane at the source's mean uv density,
    /// so that a hit's texture footprint is the source's, as NVIDIA's sample takes it.
    pub(crate) uvs: [[f32; 2]; 3],
}

/// The most sections a carded mesh's records can name: 4 bits of offset.
pub(crate) const MAX_SECTIONS: usize = 16;

/// The cards model's simplification and cards at one LOD 1 error `ε`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Lod {
    /// The simplification target, meters: `λg·ε`.
    pub(crate) geometry: f32,
    /// The farthest a card stands from a triangle it replaces, meters: `λo·ε`.
    pub(crate) bound: f64,
    /// The pixels `bound` spans where the cards stand in.
    pub(crate) pixels: f64,
}

/// A foliage mesh split into its rigid parts and the copies of source geometry they hold, each
/// with its contraction sequence, ready to take its far forms at any error.
pub(crate) struct Foliage<'a> {
    m: &'a MeshData,
    /// The plant's box: the union of its elements' boxes' corners.
    plant: (DVec3, DVec3),
    section_of: Vec<u16>,
    parts: Vec<RigidPart>,
    /// The source geometry copies place, each in its own space.
    sources: Vec<Shared>,
    copies: Vec<Copy>,
    /// The most cards a cluster holds.
    cluster_cards: u64,
}

/// Triangles over their own vertices, in the space they simplify in, with their contraction
/// sequence. A source's are its family's where it shares it.
pub(crate) struct Geometry {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    simplifier: Simplifier,
}

/// Triangles of the mesh as a geometry of their own.
struct Chains {
    /// Its triangles in the mesh.
    tris: Vec<u32>,
    /// Per local vertex, the mesh vertex.
    vertices: Vec<u32>,
    geometry: Arc<Geometry>,
}

/// What one joint moves of a section or of the whole mesh.
struct RigidPart {
    /// The skeleton joint that moves it; 0 where parts follow no skeleton.
    joint: u16,
    /// Its triangles outside copies, where it has any.
    own: Option<Chains>,
    /// The copies it holds.
    copies: Vec<usize>,
}

/// A geometry at one error: the triangles simplification keeps, local corners, per one the
/// triangle it was, and the cards that stand for them.
struct Piece {
    indices: Vec<u32>,
    source: Vec<u32>,
    carded: Carded,
}

/// A rigid part at one error with the copies flattened into it: the triangles simplification
/// keeps of its own, then of each such copy, and the cards that stand for them all.
struct Merged {
    /// Per corner, its mesh vertex.
    corners: Vec<u32>,
    /// Per triangle, the mesh triangle it was.
    source: Vec<u32>,
    /// Per copy flattened into it, the copy and its triangles here.
    copies: Vec<(usize, std::ops::Range<usize>)>,
    /// Whether simplification removed a triangle.
    simplified: bool,
    carded: Carded,
}

/// The parts of a foliage mesh at one [`Lod`], and per source whose copies share its cards, the
/// source in its own space for every copy of it at once, as the sample prices a geometry for all
/// its references.
pub(crate) struct Pieces {
    parts: Vec<Merged>,
    sources: Vec<Option<Piece>>,
}

/// What a part, or one copy of a source, holds in the cards model.
#[derive(Clone)]
struct Tally {
    cards: u64,
    kept: u64,
    /// Bytes of its cards' micromaps.
    micromaps: f64,
    /// Whether simplification or cards change it.
    changed: bool,
    /// Per copy flattened into it, the copy and its triangles' share of their chunks' bytes.
    copies: Vec<(usize, f64)>,
}

/// A source geometry copies place, in its own space: the sample simplifies and bakes a geometry
/// once for every element that references it.
pub(crate) struct Shared {
    /// Over its first copy's triangles and vertices, positions and normals in its own space.
    chains: Chains,
    /// Its copies' largest scale and their number ([`Source::cards`]).
    ///
    /// [`Source::cards`]: crate::mesh::copies::Source::cards
    scale: f64,
    copies: u32,
    /// Whether this model's bytes count its micromaps.
    maps: bool,
}

/// One copy of a source geometry.
struct Copy {
    source: usize,
    joint: u16,
    /// Model space from the source's: a turn and a uniform `scale`.
    placement: DAffine3,
    scale: f64,
    /// Its triangles in the mesh.
    tris: Vec<u32>,
    /// Per local vertex of its source's chains, its mesh vertex.
    vertices: Vec<u32>,
}

impl<'a> Foliage<'a> {
    /// `m`'s parts and copies as `plan` splits them, with their sequences at the foliage
    /// `margin`, in the plant box of `elements` ([`plant_box`]), to cook with at most
    /// `cluster_cards` cards a cluster. A part's triangles never collapse into another's. With
    /// `rigged`, the parts follow a skeleton's joints.
    pub(crate) fn new(
        m: &'a MeshData,
        plan: &Plan,
        margin: f32,
        rigged: bool,
        elements: &[Element],
        cluster_cards: usize,
    ) -> Result<Self, String> {
        if m.sections.len() > MAX_SECTIONS {
            return Err(format!(
                "{} sections; cards name at most {MAX_SECTIONS}",
                m.sections.len()
            ));
        }
        let mut held: BTreeMap<u32, (&[u32], Vec<usize>)> = BTreeMap::new();
        for (key, tris) in &plan.parts {
            held.entry(*key).or_default().0 = tris;
        }
        for (i, c) in plan.copies.iter().enumerate() {
            held.entry(c.key).or_default().1.push(i);
        }
        let held: Vec<_> = held.into_iter().collect();
        let parts = held
            .into_par_iter()
            .map(|(key, (tris, copies))| {
                let own = (!tris.is_empty()).then(|| {
                    let (indices, vertices) = local(m, tris);
                    let positions = vertices.iter().map(|&v| m.positions[v as usize]).collect();
                    let normals = vertices.iter().map(|&v| m.normals[v as usize]).collect();
                    Chains {
                        tris: tris.to_vec(),
                        vertices,
                        geometry: Arc::new(Geometry::new(positions, normals, indices, margin)),
                    }
                });
                RigidPart {
                    joint: part_joint(m, key, rigged),
                    own,
                    copies,
                }
            })
            .collect();
        let sources = plan
            .sources
            .par_iter()
            .map(|s| {
                let first = &plan.copies[s.first];
                let (indices, vertices) = local(m, &first.tris);
                let (scale, copies) = s.source.cards;
                Shared {
                    chains: Chains {
                        tris: first.tris.clone(),
                        vertices,
                        geometry: s.source.geometry(indices, margin),
                    },
                    scale,
                    copies,
                    maps: s.maps,
                }
            })
            .collect();
        let copies = plan
            .copies
            .par_iter()
            .map(|c| Copy {
                source: c.source,
                joint: part_joint(m, c.key, rigged),
                placement: c.placement,
                scale: c.scale,
                tris: c.tris.clone(),
                vertices: local(m, &c.tris).1,
            })
            .collect();
        Ok(Self {
            m,
            plant: plant_box(elements),
            section_of: plan.section_of.clone(),
            parts,
            sources,
            copies,
            cluster_cards: cluster_cards as u64,
        })
    }

    /// The proxy error of the three cards over the plant's box ([`cards::proxy_error`]).
    pub(crate) fn proxy_bound(&self) -> f64 {
        cards::proxy_error(self.plant.0, self.plant.1)
    }

    /// Its parts and sources at `lod`, the copies of the sources `shared` names, by source, sharing
    /// their source's cards and the others flattened into their parts.
    pub(crate) fn at(&self, lod: &Lod, shared: &[bool]) -> Pieces {
        Pieces {
            parts: (self.parts.par_iter())
                .map(|p| self.merged(p, lod, shared))
                .collect(),
            sources: (self.sources.par_iter().zip(shared))
                .map(|(s, &shared)| shared.then(|| s.at(lod)))
                .collect(),
        }
    }

    /// `part` at `lod` with the copies it holds whose source `shared` does not name. A copy
    /// simplifies in its source's sequence, to the error that `lod`'s is at its scale.
    fn merged(&self, part: &RigidPart, lod: &Lod, shared: &[bool]) -> Merged {
        let mut out = Merged {
            corners: Vec::new(),
            source: Vec::new(),
            copies: Vec::new(),
            simplified: false,
            carded: Carded::default(),
        };
        let mut add = |g: &Geometry, error: f32, vertices: &[u32], tris: &[u32]| {
            let (indices, source) = g.simplifier.simplify(&g.indices, error);
            let start = out.source.len();
            out.simplified |= indices.len() < g.indices.len();
            (out.corners).extend(indices.iter().map(|&v| vertices[v as usize]));
            (out.source).extend(source.iter().map(|&t| tris[t as usize]));
            start..out.source.len()
        };
        if let Some(c) = &part.own {
            add(&c.geometry, lod.geometry, &c.vertices, &c.tris);
        }
        let mut copies = Vec::new();
        for &i in &part.copies {
            let c = &self.copies[i];
            if !shared[c.source] {
                let geometry = &self.sources[c.source].chains.geometry;
                let error = (f64::from(lod.geometry) / c.scale) as f32;
                copies.push((i, add(geometry, error, &c.vertices, &c.tris)));
            }
        }
        out.copies = copies;
        let settings = CardSettings::new(lod.bound, lod.pixels);
        out.carded = cards::cards(&self.m.positions, &out.corners, &settings);
        out
    }

    /// What the cards model of `pieces`, its parts and sources at `lod`, holds, without baking it.
    pub(crate) fn census(&self, lod: &Lod, pieces: &Pieces) -> levels::Cards {
        let parts: Vec<Tally> = (pieces.parts.iter())
            .map(|p| p.tally(self.cluster_cards))
            .collect();
        let sources: Vec<Option<Tally>> = (self.sources.iter().zip(&pieces.sources))
            .map(|(s, p)| p.as_ref().map(|p| s.tally(p)))
            .collect();
        self.count(lod, &parts, |s| sources[s].as_ref())
    }

    /// The cards model of `parts` and of the copies whose `source` has a tally. Its error is the
    /// largest geometric error of a part or copy that simplification or cards change, scaled to
    /// the copy, and 0 where none changes.
    fn count<'t>(
        &self,
        lod: &Lod,
        parts: &[Tally],
        source: impl Fn(usize) -> Option<&'t Tally>,
    ) -> levels::Cards {
        let joints = self.parts.iter().map(|p| usize::from(p.joint) + 1).max();
        // Per joint, its kept triangles and its cards by card set: the parts' set, then each
        // source's.
        let mut joints = vec![(0, FxHashMap::default()); joints.unwrap_or(0)];
        let mut micromaps = 0.0;
        let mut error = 0.0f64;
        let mut place = |joint: u16, set: usize, t: &Tally, at: f64| {
            let (kept, cards) = &mut joints[usize::from(joint)];
            *kept += t.kept;
            *cards.entry(set).or_insert(0) += t.cards;
            if t.changed {
                error = error.max(at);
            }
        };
        for (part, t) in self.parts.iter().zip(parts) {
            place(part.joint, 0, t, f64::from(lod.geometry));
            micromaps += t.micromaps;
        }
        for c in &self.copies {
            if let Some(t) = source(c.source) {
                let at = f64::from(lod.geometry) * c.scale / self.sources[c.source].scale;
                place(c.joint, 1 + c.source, t, at);
            }
        }
        for (i, s) in self.sources.iter().enumerate() {
            if s.maps
                && let Some(t) = source(i)
            {
                micromaps += t.micromaps;
            }
        }
        let joints = (joints.into_iter())
            .map(|(kept, cards)| Triangles::of(kept, cards.into_values(), self.cluster_cards))
            .collect();
        levels::Cards {
            joints,
            micromaps,
            error,
        }
    }

    /// Whether simplified triangle `t` of `part` passes its section's alpha test, of `opacity` per
    /// section of the mesh, at barycentrics `b`.
    fn passes(
        &self,
        opacity: &[Option<&Opacity>],
        part: &Part,
        t: u32,
        [b1, b2]: [f64; 2],
    ) -> bool {
        let s = part.sections[t as usize] as usize;
        let Some(o) = opacity[s] else { return true };
        let uvs = self.m.uvs.get(o.uv_set());
        let corners = [0, 1, 2].map(|k| part.vertices[part.indices[3 * t as usize + k] as usize]);
        let b = [1.0 - b1 - b2, b1, b2];
        let mut at = [0.0f64; 2];
        for (c, w) in corners.into_iter().zip(b) {
            let p = uvs.map_or([0.0; 2], |u| u[c as usize]);
            at[0] += f64::from(p[0]) * w;
            at[1] += f64::from(p[1]) * w;
        }
        o.passes_at(at.map(|x| x as f32))
    }

    /// Per section of the mesh, whether it is bark ([`Part::smooth_bark`]).
    fn bark(&self) -> Vec<bool> {
        self.m
            .sections
            .iter()
            .map(|s| s.flags & Section::DOUBLE_SIDED == 0)
            .collect()
    }

    /// The cards model of `pieces`: the mesh to cook and its cards. The cards of a source whose
    /// copies share them bake once into a set of their own that every copy names, and the parts'
    /// into one more. `opacity` is per section of the mesh.
    pub(crate) fn cards(&self, opacity: &[Option<&Opacity>], pieces: &Pieces) -> (MeshData, Cards) {
        let m = self.m;
        let bark = self.bark();
        let bake = |part: &Part, carded: &Carded, sections: &[u16]| {
            if carded.cards.is_empty() {
                return Vec::new();
            }
            let passes = |t, b| self.passes(opacity, part, t, b);
            part.bake(m, carded, sections, &passes)
        };
        let mut out = Builder::new(m, uv_density(m));
        let sections = self.sections(pieces.parts.iter().flat_map(|p| &p.source));
        let baked: Vec<(Part, Vec<Baked>)> = (pieces.parts.par_iter())
            .map(|p| {
                let part = p.part(m, &self.section_of).smooth_bark(&bark);
                let baked = bake(&part, &p.carded, &sections);
                (part, baked)
            })
            .collect();
        out.begin_set(sections);
        for ((part, baked), piece) in baked.iter().zip(&pieces.parts) {
            let cards = out.add_cards(&piece.carded, baked);
            out.place(part, &piece.carded, &cards, DAffine3::IDENTITY);
        }
        /// A source whose copies share its cards, simplified and baked.
        struct Made<'p> {
            part: Part,
            carded: &'p Carded,
            sections: Vec<u16>,
            baked: Vec<Baked>,
        }
        let shared: Vec<Option<Made<'_>>> = (self.sources.par_iter().zip(&pieces.sources))
            .map(|(s, piece)| {
                let Piece {
                    indices,
                    source,
                    carded,
                } = piece.as_ref()?;
                let part = s.chains.part(indices, source, &self.section_of);
                let part = part.smooth_bark(&bark);
                let sections = self.sections(&s.chains.tris);
                let baked = bake(&part, carded, &sections);
                Some(Made {
                    part,
                    carded,
                    sections,
                    baked,
                })
            })
            .collect();
        let cards: Vec<Vec<(u32, u32)>> = (shared.iter())
            .map(|made| {
                made.as_ref().map_or_else(Vec::new, |s| {
                    out.begin_set(s.sections.clone());
                    out.add_cards(s.carded, &s.baked)
                })
            })
            .collect();
        for c in &self.copies {
            if let Some(s) = &shared[c.source] {
                let part = c.part(m, &s.part).smooth_bark(&bark);
                out.place(&part, s.carded, &cards[c.source], c.placement);
            }
        }
        out.finish(m)
    }

    /// The proxy, its cards standing in where [`Self::proxy_bound`] spans `pixels`: the mesh to
    /// cook and its cards, baked into one set. The proxy bakes the source, as the sample's does.
    /// `opacity` is per section of the mesh.
    pub(crate) fn proxy(&self, opacity: &[Option<&Opacity>], pixels: f64) -> (MeshData, Cards) {
        let m = self.m;
        let whole = |c: &Chains| {
            let (indices, source) = c.geometry.simplifier.simplify(&c.geometry.indices, 0.0);
            c.part(&indices, &source, &self.section_of)
        };
        let own = self.parts.par_iter().filter_map(|p| p.own.as_ref());
        let own: Vec<Part> = own.map(whole).collect();
        let sources: Vec<Part> = (self.sources.par_iter())
            .map(|s| whole(&s.chains))
            .collect();
        let copies = self.copies.iter().map(|c| c.part(m, &sources[c.source]));
        let whole = Part::join(own.into_iter().chain(copies));
        let settings = CardSettings::new(self.proxy_bound(), pixels);
        let carded = Carded {
            cards: cards::proxy(self.plant.0, self.plant.1, &settings).to_vec(),
            group: vec![0; whole.indices.len() / 3],
            ..Default::default()
        };
        let mut sections = whole.sections.clone();
        sections.sort_unstable();
        sections.dedup();
        let passes = |t, b| self.passes(opacity, &whole, t, b);
        let baked = whole.bake(m, &carded, &sections, &passes);
        let mut out = Builder::new(m, uv_density(m));
        out.begin_set(sections);
        let placed = out.add_cards(&carded, &baked);
        // The cards take any part's place: at the proxy's level every joint has merged into its
        // root, the joint NVIDIA's sample moves its last level by.
        let anchor = whole.vertices[whole.indices[0] as usize];
        for (card, &at) in carded.cards.iter().zip(&placed) {
            out.card(card, at, anchor);
        }
        out.finish(m)
    }

    /// The sections of the mesh's triangles `tris`, ascending: those of the card set of their
    /// cards, whose records name them by rank.
    fn sections<'t>(&self, tris: impl IntoIterator<Item = &'t u32>) -> Vec<u16> {
        let mut has = [false; MAX_SECTIONS];
        for &t in tris {
            has[usize::from(self.section_of[t as usize])] = true;
        }
        (0..).zip(has).filter(|s| s.1).map(|s| s.0).collect()
    }
}

/// Of `models`, whose copies may place the same sources, the cards models at `lod` whose bytes,
/// `bytes` of a model and what it holds, come to the least: those bytes, and per model per source,
/// whether the source's copies share its cards or flatten into their parts. A source takes one way
/// in every model that places it.
///
/// Flattened, a copy's triangles bear their share of the chunks they fall in with their
/// neighbors; a source shares its cards where they cost all its copies no more than that. As a
/// neighbor's leaving changes those chunks, the models take that split only where it comes to
/// fewer bytes than sharing every source and than sharing none.
pub(crate) fn choose(
    models: &[&Foliage<'_>],
    lod: &Lod,
    bytes: impl Fn(usize, &levels::Cards) -> f64 + Sync,
) -> (f64, Vec<Vec<bool>>) {
    // The sources of all models, and per model per source its index there.
    let mut sources: Vec<&Shared> = Vec::new();
    let mut found: FxHashMap<usize, usize> = FxHashMap::default();
    let of: Vec<Vec<usize>> = (models.iter())
        .map(|f| {
            let index = |s| match found.entry(Shared::address(s)) {
                Entry::Occupied(at) => *at.get(),
                Entry::Vacant(at) => {
                    sources.push(s);
                    *at.insert(sources.len() - 1)
                }
            };
            f.sources.iter().map(index).collect()
        })
        .collect();
    let pieces: Vec<Tally> = (sources.par_iter()).map(|s| s.tally(&s.at(lod))).collect();
    let per_model = |shared: &[bool]| -> Vec<Vec<bool>> {
        let own = |of: &Vec<usize>| of.iter().map(|&s| shared[s]).collect();
        of.iter().map(own).collect()
    };
    // The models with the sources `shared` names sharing, their parts as in a way `known` where
    // they hold the same copies there.
    let way = |shared: &[bool], known: &[&Way]| -> Way {
        let shared = per_model(shared);
        let models: Vec<(Vec<Tally>, f64)> = (models.par_iter().zip(&shared).enumerate())
            .map(|(i, (f, shared))| {
                let parts: Vec<Tally> = (f.parts.par_iter().enumerate())
                    .map(|(p, part)| {
                        let same = |k: &&&Way| {
                            let source = |&c: &usize| f.copies[c].source;
                            (part.copies.iter().map(source)).all(|s| k.shared[i][s] == shared[s])
                        };
                        match known.iter().find(same) {
                            Some(k) => k.parts[i][p].clone(),
                            None => f.merged(part, lod, shared).tally(f.cluster_cards),
                        }
                    })
                    .collect();
                let source = |s: usize| shared[s].then(|| &pieces[of[i][s]]);
                let bytes = bytes(i, &f.count(lod, &parts, source));
                (parts, bytes)
            })
            .collect();
        let bytes = models.iter().map(|m| m.1).sum();
        Way {
            shared,
            parts: models.into_iter().map(|m| m.0).collect(),
            bytes,
        }
    };
    let none = way(&vec![false; sources.len()], &[]);
    let every = way(&vec![true; sources.len()], &[&none]);
    // Per source, the bytes of its copies flattened and sharing.
    let mut apart = vec![0.0; sources.len()];
    let mut together: Vec<f64> = pieces.iter().map(|t| t.micromaps).collect();
    for ((f, of), parts) in models.iter().zip(&of).zip(&none.parts) {
        for &(copy, bytes) in parts.iter().flat_map(|t| &t.copies) {
            apart[of[f.copies[copy].source]] += bytes;
        }
        let mut held: FxHashMap<(u16, usize), u64> = FxHashMap::default();
        for c in &f.copies {
            *held.entry((c.joint, of[c.source])).or_insert(0) += 1;
        }
        for ((_, s), n) in held {
            let t = &pieces[s];
            let placed = Triangles::of(n * t.kept, [n * t.cards], f.cluster_cards);
            together[s] += placed.placed_bytes();
        }
    }
    let split: Vec<bool> = (together.iter().zip(&apart))
        .map(|(together, apart)| together <= apart)
        .collect();
    let split = way(&split, &[&none, &every]);
    let least = [every, none, split]
        .into_iter()
        .min_by(|a, b| a.bytes.total_cmp(&b.bytes))
        .expect("three ways");
    (least.bytes, least.shared)
}

/// One way for the sources of some models to share their cards or not: per model, per source
/// whether it shares, and its parts; and the models' bytes.
struct Way {
    shared: Vec<Vec<bool>>,
    parts: Vec<Vec<Tally>>,
    bytes: f64,
}

impl Tally {
    fn new(carded: &Carded, simplified: bool) -> Self {
        let fragments = |k: &Card| 4f64.powi(k.level as i32);
        Self {
            cards: carded.cards.len() as u64,
            kept: carded.kept.len() as u64,
            micromaps: (carded.cards.iter())
                .map(|k| micromap_bytes(fragments(k)))
                .sum(),
            changed: simplified || !carded.cards.is_empty(),
            copies: Vec::new(),
        }
    }
}

impl Merged {
    /// What it holds, in clusters of at most `cluster_cards` cards.
    fn tally(&self, cluster_cards: u64) -> Tally {
        let mut out = Tally::new(&self.carded, self.simplified);
        // The chunks were priced in clusters of average fill: a triangle bears its share of that
        // in the bytes of the clusters there are.
        let placed = Triangles::of(out.kept, [out.cards], cluster_cards).placed_bytes();
        let share = (placed + out.micromaps) / self.carded.bytes.iter().sum::<f64>();
        let bytes = |r: &std::ops::Range<usize>| self.carded.bytes[r.clone()].iter().sum::<f64>();
        out.copies = (self.copies.iter())
            .map(|(c, r)| (*c, share * bytes(r)))
            .collect();
        out
    }

    /// Its triangles over their own vertices.
    fn part(&self, m: &MeshData, section_of: &[u16]) -> Part {
        let (indices, vertices) = compact(self.corners.iter().copied());
        let at = |v: &u32| *v as usize;
        Part {
            positions: vertices.iter().map(|v| m.positions[at(v)]).collect(),
            normals: vertices.iter().map(|v| m.normals[at(v)]).collect(),
            vertices,
            indices,
            sections: self.source.iter().map(|t| section_of[at(t)]).collect(),
        }
    }
}

impl Geometry {
    pub(crate) fn new(
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        indices: Vec<u32>,
        margin: f32,
    ) -> Self {
        Self {
            simplifier: Simplifier::new(&positions, &indices, margin),
            positions,
            normals,
            indices,
        }
    }
}

impl Shared {
    fn address(&self) -> usize {
        Arc::as_ptr(&self.chains.geometry).addr()
    }

    /// It at `lod`, at its largest copy's scale, for all its copies.
    fn at(&self, lod: &Lod) -> Piece {
        let g = &self.chains.geometry;
        let error = (f64::from(lod.geometry) / self.scale) as f32;
        let (indices, source) = g.simplifier.simplify(&g.indices, error);
        let settings = CardSettings::new(lod.bound / self.scale, lod.pixels).placed(self.copies);
        Piece {
            carded: cards::cards(&g.positions, &indices, &settings),
            indices,
            source,
        }
    }

    /// What `piece`, it at an error, holds in one copy.
    fn tally(&self, piece: &Piece) -> Tally {
        let whole = self.chains.geometry.indices.len();
        Tally::new(&piece.carded, piece.indices.len() < whole)
    }
}

impl Chains {
    /// Its simplified triangles `indices`, each the triangle `source` gives.
    fn part(&self, indices: &[u32], source: &[u32], section_of: &[u16]) -> Part {
        let sections = source
            .iter()
            .map(|&s| section_of[self.tris[s as usize] as usize])
            .collect();
        Part {
            vertices: self.vertices.clone(),
            positions: self.geometry.positions.clone(),
            normals: self.geometry.normals.clone(),
            indices: indices.to_vec(),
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

/// Per rigid part of `m` and per copy of source geometry it holds, its element: the joint that
/// moves it, its vertices with their shares of its area, and its bounds, a copy's in its source's
/// space. With `joints`, the parts follow a skeleton of that many joints. Also the number of
/// rigid parts.
pub(crate) fn elements(
    m: &MeshData,
    plan: &Plan,
    joints: Option<usize>,
) -> Result<(Vec<Element>, usize), String> {
    let joint_of = |key: u32| {
        let joint = part_joint(m, key, joints.is_some());
        match joints {
            Some(n) if usize::from(joint) >= n => {
                Err(format!("a part follows joint {joint} of {n}"))
            }
            _ => Ok(joint),
        }
    };
    // Per vertex of the triangles, its position and a third of the area of each it is a corner of.
    let weighed = |tris: &[u32]| -> (Vec<DVec3>, Vec<f64>) {
        let (indices, vertices) = local(m, tris);
        let points: Vec<DVec3> = vertices
            .iter()
            .map(|&v| DVec3::from(m.positions[v as usize].map(f64::from)))
            .collect();
        let mut weights = vec![0.0; points.len()];
        for t in indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|v| points[v as usize]);
            let third = (b - a).cross(c - a).length() / 6.0;
            for &v in t {
                weights[v as usize] += third;
            }
        }
        (points, weights)
    };
    let mut keys: Vec<u32> = plan.parts.iter().map(|p| p.0).collect();
    let mut out = Vec::new();
    for (key, tris) in &plan.parts {
        let (points, weights) = weighed(tris);
        let (lo, hi) = bounds(points.iter().copied());
        out.push(Element {
            joint: joint_of(*key)?,
            points,
            weights,
            lo,
            hi,
            placement: DAffine3::IDENTITY,
        });
    }
    for c in &plan.copies {
        let (points, weights) = weighed(&c.tris);
        let inverse = c.placement.inverse();
        let own: Vec<DVec3> = points
            .iter()
            .map(|&p| inverse.transform_point3(p))
            .collect();
        let (lo, hi) = bounds(own.iter().copied());
        out.push(Element {
            joint: joint_of(c.key)?,
            points,
            weights,
            lo,
            hi,
            placement: c.placement,
        });
        keys.push(c.key);
    }
    keys.sort_unstable();
    keys.dedup();
    Ok((out, keys.len()))
}

/// The plant's box: the union of the corners of its elements' boxes, each placed, as the sample
/// bounds a plant for its last level and the search.
pub(crate) fn plant_box(elements: &[Element]) -> (DVec3, DVec3) {
    bounds(elements.iter().flat_map(Element::corners))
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
    fn join(parts: impl IntoIterator<Item = Self>) -> Self {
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
    /// sample intends before it bakes or keeps a simplified geometry (`recomputeBarkVertexNormals`):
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

    /// Its cards' micromaps and shading, their records naming each section by its rank in
    /// `sections`, which holds every section of its triangles.
    fn bake(
        &self,
        m: &MeshData,
        carded: &Carded,
        sections: &[u16],
        passes: &(dyn Fn(u32, [f64; 2]) -> bool + Sync),
    ) -> Vec<Baked> {
        let uvs: Vec<[f32; 2]> = self
            .vertices
            .iter()
            .map(|&v| m.uvs.first().map_or([0.0; 2], |u| u[v as usize]))
            .collect();
        let material: Vec<u32> = (self.sections.iter())
            .map(|s| {
                sections
                    .binary_search(s)
                    .expect("the set holds the section") as u32
            })
            .collect();
        let source = Source {
            positions: &self.positions,
            normals: &self.normals,
            uvs: &uvs,
            indices: &self.indices,
            material: &material,
        };
        bake::bake(carded, &source, passes)
    }

    /// Per card group, the mesh vertex its cards take their part, pivot and skin from: the first
    /// corner of its first triangle.
    fn anchors(&self, carded: &Carded) -> Vec<u32> {
        let groups = carded.cards.last().map_or(0, |c| c.group + 1);
        let mut out = vec![0; groups as usize];
        for (t, &g) in carded.group.iter().enumerate().rev() {
            if g != Carded::KEPT {
                out[g as usize] = self.vertices[self.indices[3 * t] as usize];
            }
        }
        out
    }
}

/// A card set as the far form's builder fills it: the sections its records name by rank, and
/// per card its shading level, section, states and shading ([`CardIn`]).
struct BuiltSet {
    sections: Vec<u16>,
    cards: Vec<(u8, u16, Vec<u8>, Vec<u8>)>,
}

/// The far form's mesh as it grows.
struct Builder {
    /// Kept triangles per section, mesh corners.
    kept: Vec<Vec<u32>>,
    /// Per mesh vertex, its normal: the kept triangles' part's.
    normals: Vec<[f32; 3]>,
    /// Per card triangle: its corners, the vertex it takes its part from, and its card.
    cards: Vec<([[f32; 3]; 3], u32, PlacedCard)>,
    /// The card sets so far.
    sets: Vec<BuiltSet>,
    /// The sections the cards added next take their set by, and that set once one is open.
    sections: Vec<u16>,
    open: Option<usize>,
    /// uv length per meter of the cards' uvs.
    density: f64,
}

impl Builder {
    fn new(m: &MeshData, density: f64) -> Self {
        Self {
            kept: vec![Vec::new(); m.sections.len()],
            normals: m.normals.clone(),
            cards: Vec::new(),
            sets: Vec::new(),
            sections: Vec::new(),
            open: None,
            density,
        }
    }

    /// Starts a card set for the cards added next, whose records name `sections` by rank.
    fn begin_set(&mut self, sections: Vec<u16>) {
        self.sections = sections;
        self.open = None;
    }

    /// Adds baked cards to the open set, another of the same sections once it is full: per card,
    /// its set and its index there.
    fn add_cards(&mut self, carded: &Carded, baked: &[Baked]) -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity(baked.len());
        for (card, b) in carded.cards.iter().zip(baked) {
            let set = match self.open {
                Some(s) if self.sets[s].cards.len() < MAX_CARDS => s,
                _ => {
                    self.sets.push(BuiltSet {
                        sections: self.sections.clone(),
                        cards: Vec::new(),
                    });
                    *self.open.insert(self.sets.len() - 1)
                }
            };
            let level = card.level + cards::SUPER_SAMPLE;
            let bits = 1usize << (2 * level);
            let mut states: Vec<u8> = bytemuck::cast_slice(&b.opacity).to_vec();
            states.resize(bits.div_ceil(8), 0);
            let mut shading: Vec<u8> = bytemuck::cast_slice(&b.blocks).to_vec();
            shading.extend_from_slice(bytemuck::cast_slice(&b.records));
            let cards = &mut self.sets[set].cards;
            cards.push((card.level as u8, b.material as u16, states, shading));
            out.push((set as u32, cards.len() as u32 - 1));
        }
        out
    }

    /// `part`'s kept triangles and its cards, `cards` per card, the cards placed by `placement`.
    fn place(&mut self, part: &Part, carded: &Carded, cards: &[(u32, u32)], placement: DAffine3) {
        for &t in &carded.kept {
            self.keep(part, t);
        }
        let anchors = part.anchors(carded);
        for (card, &at) in carded.cards.iter().zip(cards) {
            let corners = card.corners.map(|c| {
                let p = placement.transform_point3(DVec3::from(c.map(f64::from)));
                p.as_vec3().to_array()
            });
            let placed = Card { corners, ..*card };
            self.card(&placed, at, anchors[card.group as usize]);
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

    /// Card triangle `card`, showing card `index` of set `set`.
    fn card(&mut self, card: &Card, (set, index): (u32, u32), anchor: u32) {
        let [a, bc, c] = card.corners.map(|p| DVec3::from(p.map(f64::from)));
        let along = (bc - a).normalize_or(DVec3::X);
        let across = (bc - a).cross(c - a).normalize_or(DVec3::Z).cross(along);
        let uvs = [a, bc, c]
            .map(|p| [along.dot(p - a), across.dot(p - a)].map(|x| (x * self.density) as f32));
        let placed = PlacedCard {
            set,
            card: index,
            uvs,
        };
        self.cards.push((card.corners, anchor, placed));
    }

    fn finish(self, m: &MeshData) -> (MeshData, Cards) {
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
        for (i, (corners, anchor, _)) in self.cards.iter().enumerate() {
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
        let sets = (self.sets.into_iter())
            .map(|BuiltSet { sections, cards }| {
                let cards: Vec<CardIn<'_>> = (cards.iter())
                    .map(|(level, section, states, shading)| CardIn {
                        level: *level,
                        section: *section,
                        states,
                        shading,
                    })
                    .collect();
                let blob = card_sets::encode(&cards, sections.len() as u32);
                CardSet {
                    cards: Arc::new(CookedCards::new(blob)),
                    sections,
                }
            })
            .collect();
        let placed = self.cards.into_iter().map(|c| c.2).collect();
        (out, Cards { sets, placed })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::MeshCopies;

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

    /// The micro-triangle of a micromap at `level` that barycentrics `bary` fall in, in the order of
    /// Vulkan's opacity micromaps, as the Metal trace and card shading find it.
    fn micro_index(bary: [f32; 2], level: u32) -> u32 {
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

    /// Every micro-triangle's centroid indexes back to it: the bake numbers micro-triangles as
    /// the trace does.
    #[test]
    fn micro_index_inverts_micro_corners() {
        for level in 0..6 {
            for m in 0..1u32 << (2 * level) {
                let c = bake::micro_corners(m, level);
                let b = [0, 1].map(|a| (c[0][a] + c[1][a] + c[2][a]) / 3.0);
                assert_eq!(micro_index(b, level), m, "level {level}");
            }
        }
    }

    /// A leaf, a bent fan of triangles, and copies of it turned about the vertical, one at
    /// twice the size, each an element of one source.
    fn leaves() -> (MeshData, Vec<DAffine3>) {
        let ring = 64;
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
            elements: Some(MeshCopies {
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
        let plan = Plan::of(&m);
        let (elements, parts) = elements(&m, &plan, None).unwrap();
        assert_eq!((elements.len(), parts), (6, 1));
        for e in &elements {
            assert!((e.hi - e.lo).max_element() < 0.21, "{:?} {:?}", e.lo, e.hi);
        }
        let f = Foliage::new(&m, &plan, 0.95, false, &elements, 85).unwrap();
        assert_eq!((f.parts.len(), f.sources.len(), f.copies.len()), (1, 1, 6));
        let scale = f.sources[0].scale;
        assert!((scale - 2.0).abs() < 1e-9, "{scale}");

        let lod = Lod {
            geometry: 0.0,
            bound: 0.3,
            pixels: 4.5,
        };
        let pieces = f.at(&lod, &[true]);
        let (far, cards) = f.cards(&[None], &pieces);
        let maps = &cards.placed;
        let per_copy = maps.len() / placements.len();
        assert!(per_copy > 0 && per_copy * placements.len() == maps.len());
        // The source's cards are one set, which every copy names.
        assert_eq!(cards.sets.len(), 1);
        let card_section = far.sections.last().unwrap().indices;
        let corner = |card: usize, k: usize| {
            let v = far.indices[card_section.start + 3 * card + k];
            DVec3::from(far.positions[v as usize].map(f64::from))
        };
        for (c, a) in placements.iter().enumerate().skip(1) {
            for i in 0..per_copy {
                let (first, this) = (&maps[i], &maps[c * per_copy + i]);
                assert_eq!(
                    (first.set, first.card),
                    (this.set, this.card),
                    "copy {c} card {i}"
                );
                // The same card in the source's space, placed by each copy.
                for k in 0..3 {
                    let source = placements[0].inverse().transform_point3(corner(i, k));
                    let placed = corner(c * per_copy + i, k);
                    assert!(a.transform_point3(source).distance(placed) < 1e-5);
                }
            }
        }

        // Where no card pays, a copy keeps its own triangles, sharing or flattened.
        let near = Lod { bound: 1e-6, ..lod };
        for shared in [true, false] {
            let (kept, _) = f.cards(&[None], &f.at(&near, &[shared]));
            let mut kept = kept.indices.as_chunks::<3>().0.to_vec();
            kept.sort_unstable();
            assert_eq!(kept, m.indices.as_chunks::<3>().0, "sharing {shared}");
        }
    }
}
