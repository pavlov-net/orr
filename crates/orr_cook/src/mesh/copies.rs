//! Copies of source geometry in a mesh ([`MeshCopies`]) that can share their source's triangles.

use orr_math::{DAffine3, DMat3, DVec3};
use orr_pack::Hash32;
use orr_pack::mesh::Section;
use rustc_hash::FxHashMap;
use std::sync::{Arc, Mutex, OnceLock};

use super::{CookedShape, MeshCopies, MeshData, SectionData, frame_key};
use crate::foliage::carded::Geometry;
use crate::par::prelude::*;

/// Triangles `tris` of `m` over their own vertices ([`compact`]).
pub(crate) fn local(m: &MeshData, tris: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let corners = |&t: &u32| (0..3).map(move |k| m.indices[3 * t as usize + k]);
    compact(tris.iter().flat_map(corners))
}

/// The mesh vertices `corners` over their own numbers: per corner its local vertex, and per
/// local vertex, in order of first use, its mesh vertex.
pub(crate) fn compact(corners: impl Iterator<Item = u32>) -> (Vec<u32>, Vec<u32>) {
    let mut at: FxHashMap<u32, u32> = FxHashMap::default();
    let mut vertices = Vec::new();
    let indices = corners
        .map(|v| {
            *at.entry(v).or_insert_with(|| {
                vertices.push(v);
                vertices.len() as u32 - 1
            })
        })
        .collect();
    (indices, vertices)
}

/// How `m`'s triangles split: per rigid part in key order its triangles outside copies, and
/// the copies of source geometry ([`crate::mesh::MeshCopies`]) that share their source's.
pub(crate) struct Plan {
    /// Per triangle, its section.
    pub(crate) section_of: Vec<u16>,
    pub(crate) parts: Vec<(u32, Vec<u32>)>,
    pub(crate) copies: Vec<Planned>,
    /// The sources `copies` place, in order of first copy.
    pub(crate) sources: Vec<PlannedSource>,
}

/// A source geometry a plan's copies place.
pub(crate) struct PlannedSource {
    /// As [`MeshCopies::sources`] names it.
    pub(crate) name: u32,
    /// Its first copy.
    pub(crate) first: usize,
    /// Its geometry: its widest copy's here, or its family's ([`crate::foliage::family`]).
    pub(crate) source: Arc<Source>,
    /// Whether the mesh's cards model counts the source's micromaps in its bytes: of the models
    /// of a family with far forms one does, as the sample counts a geometry's micromap array once.
    pub(crate) maps: bool,
}

/// A copy: its source in the plan, the part it belongs to, its placement and scale, and its triangles in
/// mesh order.
pub(crate) struct Planned {
    pub(crate) source: usize,
    pub(crate) key: u32,
    pub(crate) placement: DAffine3,
    pub(crate) scale: f64,
    pub(crate) tris: Vec<u32>,
}

impl Plan {
    /// A copy shares its source's only where its placement is a turn and a uniform scale, its
    /// triangles lie in one part, in no section that emits light, casts caustics or displaces,
    /// and repeat those of the source's closest copy ([`sharing`]); the rest stay with their parts.
    /// Light and caustic lists count each cluster of a copy once, and displacement in meters
    /// would scale with the copy.
    pub(crate) fn of(m: &MeshData) -> Self {
        let owned = triangle_sections(m);
        let section_of = owned.as_slice();
        let mut by_part: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let elements = m.parts.as_ref().and_then(|p| p.elements.as_ref());
        let mut of_element: Vec<Vec<u32>> =
            vec![Vec::new(); elements.map_or(0, |e| e.sources.len())];
        for t in 0..m.indices.len() as u32 / 3 {
            let e = elements.map_or(MeshCopies::NONE, |e| {
                e.of[m.indices[3 * t as usize] as usize]
            });
            if e == MeshCopies::NONE {
                by_part
                    .entry(part_key(m, t, section_of))
                    .or_default()
                    .push(t);
            } else {
                of_element[e as usize].push(t);
            }
        }
        let mut copies: Vec<Planned> = Vec::new();
        // Per source, its name, its first copy and its widest: the first of largest scale, which
        // rounds least taken back to source space.
        let mut found: Vec<(u32, usize, usize)> = Vec::new();
        if let Some(e) = elements {
            let mut source_of: FxHashMap<u32, usize> = FxHashMap::default();
            let kept = sharing(m, e, &of_element, section_of);
            for ((i, tris), kept) in of_element.into_iter().enumerate().zip(kept) {
                match kept {
                    Some(Sharing { key, scale, .. }) => {
                        let at = copies.len();
                        let source = *source_of.entry(e.sources[i]).or_insert_with(|| {
                            found.push((e.sources[i], at, at));
                            found.len() - 1
                        });
                        copies.push(Planned {
                            source,
                            key,
                            placement: e.placements[i],
                            scale,
                            tris,
                        });
                        let widest = &mut found[source].2;
                        if scale > copies[*widest].scale {
                            *widest = at;
                        }
                    }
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
        let mut counts = vec![0; found.len()];
        for c in &copies {
            counts[c.source] += 1;
        }
        let sources = (found.into_par_iter().zip(counts))
            .map(|((name, first, widest), count)| {
                let w = &copies[widest];
                let source = Source::new(Canonical::of(m, w), w.scale, (w.scale, count));
                PlannedSource {
                    name,
                    first,
                    source: Arc::new(source),
                    maps: true,
                }
            })
            .collect();
        Self {
            section_of: owned,
            parts,
            copies,
            sources,
        }
    }
}

/// Source geometry in its own space, as every copy of it places it: a mesh's, or those of all
/// the models of a family that share it.
pub(crate) struct Source {
    /// Its widest copy, taken back to source space.
    pub(crate) canonical: Canonical,
    /// Its copies' largest scale, by which its shape's levels shrink.
    pub(crate) scale: f64,
    /// The largest scale and the number of its copies in models with far forms, by which their
    /// cards models simplify and price it (the sample's `maxElementTransformScale` and
    /// `referenceCount`).
    pub(crate) cards: (f64, u32),
    /// Its shape mesh, once a model's cook has made it: every model's is the same.
    pub(crate) shape: Mutex<Option<Arc<CookedShape>>>,
    geometry: OnceLock<Arc<Geometry>>,
}

impl Source {
    pub(crate) fn new(canonical: Canonical, scale: f64, cards: (f64, u32)) -> Self {
        Self {
            canonical,
            scale,
            cards,
            shape: Mutex::new(None),
            geometry: OnceLock::new(),
        }
    }

    /// Its contraction sequence at the foliage `margin`, over the corners `indices` of a copy's
    /// triangles; both are the same in every model.
    pub(crate) fn geometry(&self, indices: Vec<u32>, margin: f32) -> Arc<Geometry> {
        let c = &self.canonical;
        let new = || Geometry::new(c.positions.clone(), c.normals.clone(), indices, margin);
        Arc::clone(self.geometry.get_or_init(|| Arc::new(new())))
    }
}

/// A copy's triangles over their own vertices ([`local`]): their sections, local corners and
/// per local vertex its mesh vertex; and how it goes back to its source's space.
struct Copy {
    sections: Vec<u16>,
    corners: Vec<u32>,
    vertices: Vec<u32>,
    back: Back,
    /// See [`reach`].
    reach: f64,
}

/// Source space from mesh space for a copy: of points, and of directions, by the turn alone.
struct Back {
    points: DAffine3,
    turn: DMat3,
}

impl Back {
    fn new(placement: DAffine3, scale: f64) -> Self {
        Self {
            points: placement.inverse(),
            turn: (placement.matrix3 * (1.0 / scale)).transpose(),
        }
    }
}

/// An element that may share its source's triangles, as it repeats the source's closest copy.
struct Sharing {
    /// The part it belongs to.
    key: u32,
    scale: f64,
    /// The closest copy; for that one, itself.
    closest: usize,
}

/// Per element of `m`, whose elements `e` hold the triangles `of_element`, how it shares its
/// source's; none for one that does not repeat the source's closest copy or whose triangles lie in
/// several parts, emit light, cast caustics or are displaced. The closest is the one of those left
/// whose positions round least ([`reach`]), so one that rounds a lot stands in for no other.
fn sharing(
    m: &MeshData,
    e: &MeshCopies,
    of_element: &[Vec<u32>],
    section_of: &[u16],
) -> Vec<Option<Sharing>> {
    // The part, scale and reach of an element that may share its source's triangles.
    let shares = |i: usize, tris: &[u32]| {
        let key = part_key(m, *tris.first()?, section_of);
        let scale = similarity(e.placements[i])?;
        let shared = tris.iter().all(|&t| {
            let sec = &m.sections[usize::from(section_of[t as usize])];
            part_key(m, t, section_of) == key
                && sec.flags & (Section::EMISSIVE | Section::CASTER) == 0
                && sec.maps.displacement.is_none()
                && sec.maps.tangent_displacement.iter().all(Option::is_none)
        });
        shared.then(|| {
            let vertices: Vec<u32> = (tris.iter())
                .flat_map(|&t| m.indices[3 * t as usize..][..3].iter().copied())
                .collect();
            (key, scale, reach(m, &vertices, e.placements[i], scale))
        })
    };
    let shared: Vec<Option<(u32, f64, f64)>> = of_element
        .par_iter()
        .enumerate()
        .map(|(i, tris)| shares(i, tris))
        .collect();
    // Per source, its closest copy, of several the first, and that one's scale and reach.
    let mut closest: FxHashMap<u32, (usize, f64, f64)> = FxHashMap::default();
    for (i, shared) in shared.iter().enumerate() {
        if let &Some((_, scale, reach)) = shared {
            let c = closest.entry(e.sources[i]).or_insert((i, scale, reach));
            if reach < c.2 {
                *c = (i, scale, reach);
            }
        }
    }
    let copy = |i: usize, scale: f64, reach: f64| {
        Copy::new(m, &of_element[i], section_of, e.placements[i], scale, reach)
    };
    let closest: FxHashMap<u32, (usize, Copy)> = closest
        .into_iter()
        .map(|(source, (i, scale, reach))| (source, (i, copy(i, scale, reach))))
        .collect();
    shared
        .into_par_iter()
        .enumerate()
        .map(|(i, shared)| {
            let (key, scale, reach) = shared?;
            let (at, closest) = &closest[&e.sources[i]];
            (*at == i || repeats(m, closest, &copy(i, scale, reach))).then_some(Sharing {
                key,
                scale,
                closest: *at,
            })
        })
        .collect()
}

/// Which elements of a mesh repeat their source's closest copy ([`sharing`]).
pub(super) struct Repeats {
    /// Per element that does, what takes that copy's directions to its own, the two alike once
    /// each is taken back to source space.
    pub(super) turns: Vec<Option<DMat3>>,
    /// Per triangle of the mesh, the one it repeats, or itself.
    pub(super) triangles: Vec<u32>,
}

impl Repeats {
    pub(super) fn of(m: &MeshData, e: &MeshCopies) -> Self {
        let mut triangles: Vec<u32> = (0..m.indices.len() as u32 / 3).collect();
        let mut of_element: Vec<Vec<u32>> = vec![Vec::new(); e.sources.len()];
        for &t in &triangles {
            let e = e.of[m.indices[3 * t as usize] as usize];
            if e != MeshCopies::NONE {
                of_element[e as usize].push(t);
            }
        }
        let sharing = sharing(m, e, &of_element, &triangle_sections(m));
        let back = |i: usize| Some(Back::new(e.placements[i], sharing[i].as_ref()?.scale).turn);
        let turns = (sharing.iter().enumerate())
            .map(|(i, s)| {
                let closest = s.as_ref()?.closest;
                if closest == i {
                    return None;
                }
                for (&t, &source) in of_element[i].iter().zip(&of_element[closest]) {
                    triangles[t as usize] = source;
                }
                Some(back(i)?.inverse() * back(closest)?)
            })
            .collect();
        Self { turns, triangles }
    }
}

/// How far from the origin mesh vertices `vertices` of a copy and its placement's own origin
/// lie at most along an axis, in source space: f32 positions placed there round to a few ulps of
/// that.
fn reach(m: &MeshData, vertices: &[u32], placement: DAffine3, scale: f64) -> f64 {
    let far = vertices
        .iter()
        .map(|&v| f64s(m.positions[v as usize]).abs().max_element());
    far.fold(placement.translation.abs().max_element(), f64::max) / scale
}

impl Copy {
    fn new(
        m: &MeshData,
        tris: &[u32],
        section_of: &[u16],
        placement: DAffine3,
        scale: f64,
        reach: f64,
    ) -> Self {
        let (corners, vertices) = local(m, tris);
        Self {
            sections: tris.iter().map(|&t| section_of[t as usize]).collect(),
            reach,
            corners,
            vertices,
            back: Back::new(placement, scale),
        }
    }
}

fn f64s(v: [f32; 3]) -> DVec3 {
    DVec3::from(v.map(f64::from))
}

/// How far apart one position of a source may land in two copies of these [`reach`]es taken back
/// to its space: the rounding of an f32 position placed there.
fn close(a: f64, b: f64) -> f64 {
    8.0 * f64::from(f32::EPSILON) * (a + b)
}

/// How far apart, per axis, one direction of a source may be in two copies: a step of the 16-bit
/// octahedral codes the cook stores normals and tangents in.
const DIRECTION_STEP: f64 = 1.0 / i16::MAX as f64;

/// Whether copy `b` repeats copy `a` of the same source: the same sections and corners,
/// triangle by triangle, and per local vertex in source space the same position ([`close`]), the
/// same normal and tangent ([`DIRECTION_STEP`]), and the same uvs and color.
fn repeats(m: &MeshData, a: &Copy, b: &Copy) -> bool {
    if a.sections != b.sections || a.corners != b.corners {
        return false;
    }
    let close = close(a.reach, b.reach);
    let near = |p: DVec3, q: DVec3, within: f64| (p - q).abs().max_element() <= within;
    let turned = |p: [f32; 3], q: [f32; 3]| {
        let (p, q) = (a.back.turn * f64s(p), b.back.turn * f64s(q));
        near(p, q, DIRECTION_STEP)
    };
    a.vertices.iter().zip(&b.vertices).all(|(&x, &y)| {
        let (x, y) = (x as usize, y as usize);
        let (px, py) = (f64s(m.positions[x]), f64s(m.positions[y]));
        near(
            a.back.points.transform_point3(px),
            b.back.points.transform_point3(py),
            close,
        ) && turned(m.normals[x], m.normals[y])
            && m.tangents.as_ref().is_none_or(|t| {
                let xyz = |v: [f32; 4]| [v[0], v[1], v[2]];
                t[x][3] == t[y][3] && turned(xyz(t[x]), xyz(t[y]))
            })
            && m.uvs.iter().all(|u| u[x] == u[y])
            && m.colors.as_ref().is_none_or(|c| c[x] == c[y])
    })
}

/// How far from the identity the Gram matrix of a placement's turn may be for [`similarity`] to
/// take it as a turn and a uniform scale.
const TURN_TOLERANCE: f64 = 1e-4;

/// The scale of `a` where its linear part is a turn (no mirror) and a uniform scale.
fn similarity(a: DAffine3) -> Option<f64> {
    let l = a.matrix3;
    let det = l.determinant();
    if det <= 0.0 {
        return None;
    }
    let scale = det.cbrt();
    let turn = l * (1.0 / scale);
    let gram = turn.transpose() * turn;
    gram.abs_diff_eq(DMat3::IDENTITY, TURN_TOLERANCE)
        .then_some(scale)
}

/// The power of two at or above `scale`, a scale [`similarity`] gives: one within its tolerance
/// above a power is that power, as a placement's scale along each axis is known no closer than
/// `TURN_TOLERANCE` lets it differ from `scale`, and a turn's rounding puts a unit scale there.
fn scale_log2(scale: f64) -> i8 {
    (scale / (1.0 + TURN_TOLERANCE).sqrt()).log2().ceil() as i8
}

/// Per triangle of `m`, its section.
fn triangle_sections(m: &MeshData) -> Vec<u16> {
    let mut out = vec![0u16; m.indices.len() / 3];
    for (s, sec) in m.sections.iter().enumerate() {
        out[sec.indices.start / 3..sec.indices.end / 3].fill(s as u16);
    }
    out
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

/// How a discrete mesh traces and draws its copies of source geometry, as NVIDIA's foliage sample
/// does a plant's elements: the copies of a source that can share its triangles ([`Plan`]) place
/// one shape, a mesh of their source's triangles in its own space that every model placing the
/// same geometry shares. The copies stay in the mesh only for the levels whose parts merge into
/// the body.
pub(crate) struct Instanced {
    /// Per triangle, whether it is of a copy that places a shape.
    pub(crate) placed: Vec<bool>,
    pub(crate) shapes: Vec<Shape>,
    /// Per element: its shape, the part key that moves it (as [`part_key`]) where that part
    /// moves, mesh space from the shape's and the scale of that.
    pub(crate) elements: Vec<(u32, Option<u32>, DAffine3, f64)>,
}

/// The mesh of a source's geometry that its copies place.
pub(crate) struct Shape {
    /// Its triangles over the sections they lie in, in ascending order.
    pub(crate) mesh: MeshData,
    /// Per section of `mesh`, the section of the placing mesh it is.
    pub(crate) sections: Vec<u16>,
    /// The power of two at or above the source's largest scale ([`scale_log2`]): its levels and
    /// grid are those the placing mesh asks for, shrunk by it, so that no copy shows them coarser
    /// than that. Copies of the same source in other models round to the same power, which lets
    /// them share the shape.
    pub(crate) scale_log2: i8,
    pub(crate) source: Arc<Source>,
}

impl Instanced {
    /// None where `plan` holds no copy that can share its source's triangles.
    pub(crate) fn new(m: &MeshData, plan: &Plan) -> Option<Self> {
        if plan.copies.is_empty() {
            return None;
        }
        let per_value = match &m.parts {
            Some(p) if p.by_section => m.sections.len() as u32,
            _ => 1,
        };
        let shapes = plan.sources.iter().map(|s| source_shape(m, plan, s));
        let shapes = shapes.collect();
        let mut placed = vec![false; m.indices.len() / 3];
        let elements = plan
            .copies
            .iter()
            .map(|c| {
                for &t in &c.tris {
                    placed[t as usize] = true;
                }
                let moves = c.key / per_value != 0;
                (
                    c.source as u32,
                    moves.then_some(c.key),
                    c.placement,
                    c.scale,
                )
            })
            .collect();
        Some(Self {
            placed,
            shapes,
            elements,
        })
    }
}

/// The shape of source `s` of `plan`.
fn source_shape(m: &MeshData, plan: &Plan, s: &PlannedSource) -> Shape {
    let c = &plan.copies[s.first];
    let section = |t: u32| plan.section_of[t as usize];
    let mut tris = c.tris.clone();
    tris.sort_by_key(|&t| section(t));
    let (indices, vertices) = local(m, &tris);
    let mut sections: Vec<u16> = Vec::new();
    let mut ranges: Vec<SectionData> = Vec::new();
    for (k, &t) in tris.iter().enumerate() {
        let s = section(t);
        if sections.last() != Some(&s) {
            sections.push(s);
            ranges.push(SectionData {
                indices: (3 * k..3 * k).into(),
                ..m.sections[usize::from(s)].clone()
            });
        }
        ranges.last_mut().expect("pushed above").indices.end += 3;
    }
    // The canonical geometry follows a copy's order of first use.
    let (_, order) = local(m, &c.tris);
    let place: FxHashMap<u32, usize> = order.into_iter().zip(0..).collect();
    let geometry = &s.source.canonical;
    let scale_log2 = scale_log2(s.source.scale);
    let at = |v: &u32| *v as usize;
    let mesh = MeshData {
        positions: vertices
            .iter()
            .map(|v| geometry.positions[place[v]])
            .collect(),
        normals: vertices
            .iter()
            .map(|v| geometry.normals[place[v]])
            .collect(),
        tangents: geometry
            .tangents
            .as_ref()
            .map(|t| vertices.iter().map(|v| t[place[v]]).collect()),
        uvs: m
            .uvs
            .iter()
            .map(|u| vertices.iter().map(|v| u[at(v)]).collect())
            .collect(),
        colors: m
            .colors
            .as_ref()
            .map(|c| vertices.iter().map(|v| c[at(v)]).collect()),
        indices,
        sections: ranges,
        skin: None,
        parts: None,
        min_exponent: m.min_exponent.map(|k| k.saturating_sub(scale_log2)),
    };
    Shape {
        mesh,
        sections,
        scale_log2,
        source: Arc::clone(&s.source),
    }
}

/// What placement turns and scales of a source's vertices, taken back to its own space from one
/// copy, per vertex of a copy in order of first use.
#[derive(Clone)]
pub(crate) struct Canonical {
    pub(crate) positions: Vec<[f32; 3]>,
    pub(crate) normals: Vec<[f32; 3]>,
    pub(crate) tangents: Option<Vec<[f32; 4]>>,
    /// See [`reach`].
    reach: f64,
}

impl Canonical {
    /// Copy `c` of `m`, taken back by its placement.
    fn of(m: &MeshData, c: &Planned) -> Self {
        let (_, vertices) = local(m, &c.tris);
        let back = Back::new(c.placement, c.scale);
        let turned = |v: [f32; 3]| {
            (back.turn * f64s(v))
                .normalize_or_zero()
                .as_vec3()
                .to_array()
        };
        let at = |v: &u32| *v as usize;
        Self {
            reach: reach(m, &vertices, c.placement, c.scale),
            positions: vertices
                .iter()
                .map(|v| {
                    let p = back.points.transform_point3(f64s(m.positions[at(v)]));
                    p.as_vec3().to_array()
                })
                .collect(),
            normals: vertices.iter().map(|v| turned(m.normals[at(v)])).collect(),
            tangents: m.tangents.as_ref().map(|t| {
                vertices
                    .iter()
                    .map(|v| {
                        let [x, y, z, w] = t[at(v)];
                        let [x, y, z] = turned([x, y, z]);
                        [x, y, z, w]
                    })
                    .collect()
            }),
        }
    }

    /// Whether `other`, whose [key](source_keys) is the same, is the same geometry: per vertex the
    /// same position, normal and tangent, as [`repeats`] compares a mesh's own copies. The key
    /// settles the rest: the vertices' number and order, whether they have tangents, and those'
    /// signs.
    pub(crate) fn same(&self, other: &Self) -> bool {
        fn near<const N: usize>(p: &[[f32; N]], q: &[[f32; N]], within: f64) -> bool {
            let near = |(x, y): (&f32, &f32)| (f64::from(*x) - f64::from(*y)).abs() <= within;
            p.as_flattened().iter().zip(q.as_flattened()).all(near)
        }
        let close = close(self.reach, other.reach);
        near(&self.positions, &other.positions, close)
            && near(&self.normals, &other.normals, DIRECTION_STEP)
            && (self.tangents.iter().zip(&other.tangents)).all(|(s, t)| near(s, t, DIRECTION_STEP))
    }

    /// Bytes that name it.
    pub(crate) fn hash(&self) -> Hash32 {
        let mut h = blake3::Hasher::new();
        h.update(bytemuck::cast_slice(&self.positions));
        h.update(bytemuck::cast_slice(&self.normals));
        if let Some(t) = &self.tangents {
            h.update(bytemuck::cast_slice(t));
        }
        Hash32(*h.finalize().as_bytes())
    }
}

/// Per source of `plan`, what any copy of the same geometry in a mesh cooked alike holds exactly,
/// to find it among other meshes' (NVIDIA's sample shares a geometry between the plants that
/// reference it by name; here, by content): the mesh's settings, which `settings` names, a copy's
/// triangles' corners, their sections and the order those put them in, and per vertex its uvs,
/// color and tangent sign.
pub(crate) fn source_keys(m: &MeshData, plan: &Plan, settings: &str) -> Vec<Hash32> {
    let sections: Vec<Hash32> = m
        .sections
        .iter()
        .map(|s| {
            let named = format!(
                "{} {} {} {:?}",
                s.flags,
                s.subsurface,
                s.maps.fingerprint(),
                frame_key(s.frame)
            );
            Hash32::of(named.as_bytes())
        })
        .collect();
    plan.sources
        .iter()
        .map(|s| {
            let c = &plan.copies[s.first];
            let (corners, vertices) = local(m, &c.tris);
            let mut h = blake3::Hasher::new();
            let mut part = |b: &[u8]| {
                h.update(&(b.len() as u64).to_le_bytes());
                h.update(b);
            };
            part(settings.as_bytes());
            part(format!("{:?}", m.min_exponent).as_bytes());
            part(&[
                m.uvs.len() as u8,
                m.tangents.is_some().into(),
                m.colors.is_some().into(),
            ]);
            part(bytemuck::cast_slice(&corners));
            let section = |t: u32| plan.section_of[t as usize];
            for &t in &c.tris {
                part(&sections[usize::from(section(t))].0);
            }
            let mut sorted: Vec<u32> = (0..c.tris.len() as u32).collect();
            sorted.sort_by_key(|&k| section(c.tris[k as usize]));
            part(bytemuck::cast_slice(&sorted));
            let at = |v: u32| v as usize;
            for u in &m.uvs {
                let uvs: Vec<[f32; 2]> = vertices.iter().map(|&v| u[at(v)]).collect();
                part(bytemuck::cast_slice(&uvs));
            }
            if let Some(colors) = &m.colors {
                let c: Vec<[f32; 4]> = vertices.iter().map(|&v| colors[at(v)]).collect();
                part(bytemuck::cast_slice(&c));
            }
            if let Some(t) = &m.tangents {
                let signs: Vec<f32> = vertices.iter().map(|&v| t[at(v)][3]).collect();
                part(bytemuck::cast_slice(&signs));
            }
            Hash32(*h.finalize().as_bytes())
        })
        .collect()
}
