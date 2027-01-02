//! `UsdGeomMesh` faces as welded triangles: ngons by ear clipping, holes dropped, normals
//! and `st` by their interpolation (where no normals are authored, face normals on the
//! polygons of schemes `none` and `bilinear` and smooth point normals on other hulls), uvs
//! flipped from USD's bottom-left origin to the cook's top-left. Or as a subdivision cage
//! ([`CageBuilder`]): faces as authored with their creases, corners, holes and boundary
//! rules, and its materials' uv sets and each primvar they read through the vertex color stream
//! as their interpolation asks: `vertex` on the surface's basis, `faceVarying` on its own topology
//! (unindexed values weld where a point's corners agree), `varying`, `uniform` and `constant`
//! linear over each face. Or as the triangles of its limit surface ([`MeshPrim::refined`]), which
//! hold the same values and then go the way of authored ones.
//! Tangents are the frame primvars a material names, or MikkTSpace-compatible ones from its
//! frame's uvs, in the mesh's own space; a cage's come from its limit surface on the GPU.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use orr_math::{DMat3, DMat4, DVec3, Vec2, Vec4};
use orr_pack::mesh::Frame;
use orr_pack::subd::Influence as SkinInfluence;

use openusd_schemas::geom::{
    self, FaceVaryingLinearInterpolation, GprimSchema, InterpolateBoundary, Interpolation,
    MeshSchema, Orientation, SubdivisionScheme, TriangleSubdivisionRule,
};

use super::curves::blend;
use super::read::{PrimReader, Primvar};
use super::skel::Influences;
use super::{CURVES, Subdivision};
use crate::import::normal_matrix;
use crate::mesh::{MeshCopies, tangents};
use crate::par::prelude::*;
use crate::shading::VertexRead;
use crate::subd::{
    self, Boundary, CageColor, CageInput, CageUv, CageValues, Corner, Crease, FaceVarying, Scheme,
    UvLinear,
};

/// The primvar that says which of two overlapping dielectrics is there, as Karma reads it.
const DIELECTRIC_PRIORITY: &str = "karma:object:dielectricpriority";

/// The authored topology and attributes of one mesh prim.
pub(super) struct MeshPrim {
    pub(super) counts: Vec<usize>,
    indices: Vec<usize>,
    pub(super) points: Vec<DVec3>,
    normals: Option<Primvar>,
    /// Its faces wind clockwise from outside.
    pub(super) left_handed: bool,
    holes: Vec<usize>,
    scheme: SubdivisionScheme,
    creases: Vec<Crease>,
    corners: Vec<Corner>,
    boundary: Boundary,
    uv_linear: UvLinear,
    smooth_triangles: bool,
}

/// What a drawn prim cooks to.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub(super) enum Shape {
    /// A mesh's faces, as triangles.
    Faces,
    /// A mesh as a subdivision cage.
    Cage,
    /// A subdivision mesh's limit surface, as triangles.
    Refined,
    /// Curves, as strands.
    Strands,
}

impl Shape {
    /// Whether subdivision smooths it.
    pub(super) fn smooth(self) -> bool {
        matches!(self, Self::Cage | Self::Refined)
    }
}

/// What a drawn prim says of itself without any of its arrays.
pub(super) struct DrawnFacts {
    pub(super) shape: Shape,
    pub(super) double_sided: bool,
}

impl DrawnFacts {
    /// The facts of prim `r` of type `ty`.
    pub(super) fn read(
        r: &PrimReader<'_>,
        ty: &str,
        subdivision: Subdivision,
    ) -> Result<Self, String> {
        if ty == CURVES {
            // A strand is closed, so its inside is not seen.
            return Ok(Self {
                shape: Shape::Strands,
                double_sided: false,
            });
        }
        let shape = match subdivision {
            _ if polygonal(scheme(r)?) => Shape::Faces,
            Subdivision::Hull => Shape::Faces,
            Subdivision::Cage => Shape::Cage,
            Subdivision::Refined => Shape::Refined,
        };
        Ok(Self {
            shape,
            double_sided: double_sided(r)?,
        })
    }
}

/// The mesh view of a prim of type `Mesh`.
fn view(r: &PrimReader<'_>) -> geom::Mesh {
    geom::Mesh::from_prim_unchecked(r.prim.clone())
}

fn scheme(r: &PrimReader<'_>) -> Result<SubdivisionScheme, String> {
    r.or_fallback("subdivisionScheme", view(r).subdivision_scheme())
}

fn polygonal(scheme: SubdivisionScheme) -> bool {
    matches!(
        scheme,
        SubdivisionScheme::None | SubdivisionScheme::Bilinear
    )
}

fn double_sided(r: &PrimReader<'_>) -> Result<bool, String> {
    r.or_fallback("doubleSided", view(r).double_sided())
}

/// The [`Material::priority`](orr_pack::material::Material::priority) prim `r` gives its material:
/// its [`DIELECTRIC_PRIORITY`] or an ancestor's, which ranks the lowest number highest.
pub(super) fn priority(r: &PrimReader<'_>) -> Result<i32, String> {
    let api = geom::PrimvarsAPI::from_prim_unchecked(r.prim.clone());
    let held = api
        .primvar_with_inheritance(DIELECTRIC_PRIORITY)
        .map_err(|e| format!("{} primvar {DIELECTRIC_PRIORITY}: {e}", r.path()))?;
    let Some(held) = held else {
        return Ok(0);
    };
    let owner = PrimReader {
        prim: &held.attribute().prim(),
        time: r.time,
    };
    let rank = owner.numbers(held.attribute().name())?;
    Ok(rank
        .and_then(|v| v.first().copied())
        .map_or(0, |v| -v as i32))
}

impl MeshPrim {
    pub(super) fn read(r: &PrimReader<'_>) -> Result<Self, String> {
        Ok(Self {
            normals: r.primvar("normals", 3, Some("normals"))?,
            ..Self::shape(r)?
        })
    }

    /// Its surface alone, without normals.
    pub(super) fn shape(r: &PrimReader<'_>) -> Result<Self, String> {
        let path = r.path();
        let mesh = view(r);
        let points = r
            .points(&mesh)?
            .ok_or_else(|| format!("{path}: no points"))?;
        let usize_list = |held: Vec<i32>, name: &str| -> Result<Vec<usize>, String> {
            held.into_iter()
                .map(|i| usize::try_from(i).map_err(|_| format!("{path} {name}: {i}")))
                .collect()
        };
        let counts = r.or_fallback("faceVertexCounts", mesh.face_vertex_counts_at(r.time))?;
        let counts = usize_list(counts, "faceVertexCounts")?;
        let indices = r.or_fallback("faceVertexIndices", mesh.face_vertex_indices_at(r.time))?;
        let indices = usize_list(indices, "faceVertexIndices")?;
        if counts.iter().sum::<usize>() != indices.len() {
            return Err(format!(
                "{path}: face counts do not add up to the index count"
            ));
        }
        if let Some(i) = indices.iter().find(|&&i| i >= points.len()) {
            return Err(format!(
                "{path}: face vertex index {i} past {} points",
                points.len()
            ));
        }
        let index = |i: i32, what: &str| {
            u32::try_from(i)
                .ok()
                .filter(|&i| (i as usize) < points.len())
                .ok_or_else(|| format!("{path} {what}: point {i}"))
        };
        let mut creases = Vec::new();
        let chain = r.or_fallback("creaseIndices", mesh.crease_indices_at(r.time))?;
        let lengths = r.or_fallback("creaseLengths", mesh.crease_lengths_at(r.time))?;
        let sharp = r.or_fallback("creaseSharpnesses", mesh.crease_sharpnesses_at(r.time))?;
        let edges: i64 = lengths.iter().map(|&l| i64::from(l - 1).max(0)).sum();
        let per_edge = sharp.len() as i64 == edges && sharp.len() != lengths.len();
        if !per_edge && sharp.len() != lengths.len() {
            return Err(format!(
                "{path}: {} crease sharpnesses for {} creases",
                sharp.len(),
                lengths.len()
            ));
        }
        let (mut at, mut edge) = (0usize, 0usize);
        for (c, &len) in lengths.iter().enumerate() {
            let len = usize::try_from(len).map_err(|_| format!("{path}: crease length {len}"))?;
            let run = chain
                .get(at..at + len)
                .ok_or_else(|| format!("{path}: crease lengths pass the crease indices"))?;
            for pair in run.windows(2) {
                creases.push(Crease {
                    edge: [
                        index(pair[0], "creaseIndices")?,
                        index(pair[1], "creaseIndices")?,
                    ],
                    sharpness: sharp[if per_edge { edge } else { c }],
                });
                edge += 1;
            }
            at += len;
        }
        let corner_points = r.or_fallback("cornerIndices", mesh.corner_indices_at(r.time))?;
        let corner_sharp =
            r.or_fallback("cornerSharpnesses", mesh.corner_sharpnesses_at(r.time))?;
        if corner_points.len() != corner_sharp.len() {
            return Err(format!(
                "{path}: corner indices and sharpnesses differ in count"
            ));
        }
        let corners = corner_points
            .iter()
            .zip(&corner_sharp)
            .map(|(&p, &s)| {
                Ok(Corner {
                    point: index(p, "cornerIndices")?,
                    sharpness: s,
                })
            })
            .collect::<Result<_, String>>()?;
        let boundary =
            match r.or_fallback("interpolateBoundary", mesh.interpolate_boundary_at(r.time))? {
                InterpolateBoundary::None => Boundary::None,
                InterpolateBoundary::EdgeOnly => Boundary::Edges,
                InterpolateBoundary::EdgeAndCorner => Boundary::EdgesAndCorners,
            };
        let uv_linear = match r.or_fallback(
            "faceVaryingLinearInterpolation",
            mesh.face_varying_linear_interpolation_at(r.time),
        )? {
            FaceVaryingLinearInterpolation::None => UvLinear::None,
            FaceVaryingLinearInterpolation::CornersOnly => UvLinear::CornersOnly,
            FaceVaryingLinearInterpolation::CornersPlus1 => UvLinear::CornersPlus1,
            FaceVaryingLinearInterpolation::CornersPlus2 => UvLinear::CornersPlus2,
            FaceVaryingLinearInterpolation::Boundaries => UvLinear::Boundaries,
            FaceVaryingLinearInterpolation::All => UvLinear::All,
        };
        let smooth_triangles = r.or_fallback(
            "triangleSubdivisionRule",
            mesh.triangle_subdivision_rule_at(r.time),
        )? == TriangleSubdivisionRule::Smooth;
        Ok(Self {
            creases,
            corners,
            boundary,
            uv_linear,
            smooth_triangles,
            counts,
            indices,
            points,
            normals: None,
            left_handed: r.or_fallback("orientation", mesh.orientation())?
                == Orientation::LeftHanded,
            holes: usize_list(
                r.or_fallback("holeIndices", mesh.hole_indices_at(r.time))?,
                "holeIndices",
            )?,
            scheme: scheme(r)?,
        })
    }

    /// The triangles of its faces, without its holes.
    pub(super) fn triangles(&self) -> Vec<Triangle> {
        let holes: std::collections::HashSet<usize> = self.holes.iter().copied().collect();
        let mut triangles = Vec::new();
        let mut base = 0;
        for (face, &count) in self.counts.iter().enumerate() {
            let ring: Vec<usize> = (base..base + count).collect();
            base += count;
            if count < 3 || holes.contains(&face) {
                continue;
            }
            let pts: Vec<DVec3> = ring.iter().map(|&c| self.points[self.indices[c]]).collect();
            triangles.extend(triangulate(&pts).into_iter().map(|t| Triangle {
                face,
                corners: t.map(|k| (ring[k], self.indices[ring[k]])),
            }));
        }
        triangles
    }

    /// Its surface as a cage in its own space, wound as its faces are.
    pub(super) fn cage(&self) -> CageInput {
        CageInput {
            positions: self.points.iter().map(|p| p.as_vec3()).collect(),
            face_counts: self.counts.iter().map(|&c| c as u32).collect(),
            face_indices: self.indices.iter().map(|&i| i as u32).collect(),
            creases: self.creases.clone(),
            corners: self.corners.clone(),
            holes: self.holes.iter().map(|&h| h as u32).collect(),
            boundary: self.boundary,
            uv_linear: self.uv_linear,
            smooth_triangles: self.smooth_triangles,
            ..CageInput::default()
        }
    }

    /// Its limit surface as triangles that lie within `error` of it, in its own units, with what it
    /// wears. Each triangle is one of the face it is part of, so what is alike over whole faces
    /// stays as it is.
    pub(super) fn refined(
        &self,
        error: f64,
        worn: Worn<'_>,
        path: &str,
    ) -> Result<Refined, String> {
        let scheme = match self.scheme {
            SubdivisionScheme::Loop => Scheme::Loop,
            _ => Scheme::CatmullClark,
        };
        let on_surface =
            |p: &Primvar| !matches!(p.interp, Interpolation::Constant | Interpolation::Uniform);
        let Worn {
            mut uvs,
            mut reads,
            skin,
            parts,
        } = worn;
        uvs.retain(|p| on_surface(p));
        reads.retain(|r| on_surface(r.1));
        let mut held: Vec<CageValues<subd::Value>> = Vec::new();
        for p in &uvs {
            let element = |v: Option<&[f64]>, face| {
                let v = covered(v, "uvs", face, path)?;
                Ok([v[0], v[1], 0.0, 0.0])
            };
            held.push(over_faces(self, p, element)?);
        }
        for (read, p) in &reads {
            held.push(over_faces(self, p, |v, _| Ok(read.take(v)))?);
        }
        let cage = self.cage();
        let fail = |e: String| format!("{path}: {e}");
        subd::check(&cage, 1).map_err(fail)?;
        let posed = skin.is_some() || parts.is_some();
        let made = subd::dice(cage, scheme, &self.points, &held, error, posed).map_err(fail)?;

        let mut values = made.values.into_iter().map(|values| match values {
            CageValues::Vertex(values) => Primvar::new(values, Interpolation::Vertex, None),
            CageValues::FaceVarying(v) | CageValues::Linear(v) => {
                Primvar::new(v.values, Interpolation::FaceVarying, Some(v.indices))
            }
        });
        for (p, made) in uvs.into_iter().zip(&mut values) {
            *p = made;
        }
        let reads = reads.into_iter().map(|r| r.0.clone()).zip(values).collect();
        let points = 0..made.points.len();
        let at = made.stencils.as_ref();
        // `jointIndices` and `jointWeights` are vertex primvars, which take the basis of the
        // surface.
        let skin = at.zip(skin).map(|(at, skin)| {
            let points = points.clone().into_par_iter();
            let posed = points.map(|p| blend(&skin, &at.of(p).collect::<Vec<_>>()));
            posed.collect()
        });
        // A point moves with the one that has the largest weight in it.
        let parts = at.zip(parts).map(|(at, parts)| {
            let most = |p| at.of(p).max_by(|a, b| a.1.total_cmp(&b.1));
            let parts = points.map(|p| parts[most(p).expect("a point is made of others").0]);
            parts.collect()
        });
        let warning = made.over.map(|over| {
            let times = over / error;
            format!(
                "{path}: its subdivision surface is cut as finely as it can be, which leaves it up \
                 to {times:.2} times as far off as its error allows"
            )
        });
        let turn = if self.left_handed { -1.0 } else { 1.0 };
        let normals = made.normals.values.iter().map(|&n| (turn * n).to_array());
        let corners = made.corners.as_chunks::<3>().0.iter().zip(&made.faces);
        let triangles = corners.enumerate().map(|(t, (points, &face))| Triangle {
            face: face as usize,
            corners: std::array::from_fn(|c| (3 * t + c, points[c] as usize)),
        });
        Ok(Refined {
            faces: Faces {
                triangles: triangles.collect(),
                points: made.points,
                normals: Primvar::new(
                    normals.collect(),
                    Interpolation::FaceVarying,
                    Some(made.normals.indices),
                ),
                left_handed: self.left_handed,
            },
            reads,
            skin,
            parts,
            warning,
        })
    }

    /// How many elements a primvar of interpolation `interp` holds over it.
    pub(super) fn domain(&self, interp: Interpolation) -> usize {
        match interp {
            Interpolation::Constant => 1,
            Interpolation::Uniform => self.counts.len(),
            Interpolation::Vertex | Interpolation::Varying => self.points.len(),
            Interpolation::FaceVarying => self.indices.len(),
        }
    }
}

/// What a subdivision mesh holds beside its shape, for its surface to take.
#[derive(Default)]
pub(super) struct Worn<'a> {
    /// The uv sets, which turn into those of the surface.
    pub(super) uvs: Vec<&'a mut Primvar>,
    /// What materials read through the vertex color stream.
    pub(super) reads: Vec<(&'a VertexRead, &'a Primvar)>,
    /// The joints that pose each point.
    pub(super) skin: Option<Vec<Influences>>,
    /// The rigid part of each point.
    pub(super) parts: Option<Vec<u16>>,
}

/// A subdivision mesh's limit surface as triangles ([`MeshPrim::refined`]).
pub(super) struct Refined {
    pub(super) faces: Faces,
    /// What the surface holds of those of [`Worn::reads`] that differ over a face.
    pub(super) reads: Vec<(VertexRead, Primvar)>,
    pub(super) skin: Option<Vec<Influences>>,
    pub(super) parts: Option<Vec<u16>>,
    /// What to warn of where the surface is farther from the triangles than asked.
    pub(super) warning: Option<String>,
}

/// One triangle of a face.
pub(super) struct Triangle {
    pub(super) face: usize,
    /// Per corner, as the face winds: its face-vertex and its point.
    pub(super) corners: [(usize, usize); 3],
}

/// A mesh's surface as triangles.
pub(super) struct Faces {
    pub(super) points: Vec<DVec3>,
    pub(super) triangles: Vec<Triangle>,
    normals: Primvar,
    left_handed: bool,
}

impl Faces {
    /// The faces of `mesh`, without its holes, with the normals it authors or else its own.
    pub(super) fn new(mut mesh: MeshPrim) -> Self {
        let made = |normals: Vec<DVec3>, interp| {
            let normals = normals.iter().map(DVec3::to_array).collect();
            Primvar::new(normals, interp, None)
        };
        let normals = match mesh.normals.take() {
            Some(normals) => normals,
            None if polygonal(mesh.scheme) => made(face_normals(&mesh), Interpolation::Uniform),
            None => made(smooth_normals(&mesh), Interpolation::Vertex),
        };
        Self {
            triangles: mesh.triangles(),
            points: mesh.points,
            normals,
            left_handed: mesh.left_handed,
        }
    }

    /// The normal of corner `c` of triangle `t`, in the space of its points.
    fn normal(&self, t: &Triangle, c: usize, path: &str) -> Result<DVec3, String> {
        let (corner, point) = t.corners[c];
        let v = self.normals.at(point, t.face, corner);
        Ok(DVec3::from_slice(covered(v, "normals", t.face, path)?))
    }
}

/// Element `v` of the primvar `what` that a corner of `face` reads, which the mesh must hold.
fn covered<'a>(
    v: Option<&'a [f64]>,
    what: &str,
    face: usize,
    path: &str,
) -> Result<&'a [f64], String> {
    v.ok_or_else(|| format!("{path}: {what} do not cover face {face}"))
}

/// The uv of corner `c` of triangle `t` in `uvs`, zero without them, in the cook's top-left
/// origin.
fn corner_uv(uvs: FaceUvs<'_>, t: &Triangle, c: usize, path: &str) -> Result<[f32; 2], String> {
    let (corner, point) = t.corners[c];
    let st = match uvs {
        Some((_, uv)) => {
            let v = covered(uv.at(point, t.face, corner), "uvs", t.face, path)?;
            Vec2::new(v[0] as f32, v[1] as f32)
        }
        None => Vec2::ZERO,
    };
    Ok([st.x, 1.0 - st.y])
}

/// A primvar read as uvs, by name; `None` where the mesh doesn't hold it.
pub(super) type FaceUvs<'a> = Option<(&'a str, &'a Primvar)>;

/// What a face's tangent frame reads, PS `frame:*`.
#[derive(Copy, Clone)]
pub(super) struct FaceFrame<'a> {
    /// The uvs it follows.
    pub(super) uvs: FaceUvs<'a>,
    pub(super) tangents: Option<&'a Primvar>,
    pub(super) binormals: Option<&'a Primvar>,
}

/// The tangent of each triangle corner of `faces` in the mesh's own space, xyz and bitangent
/// sign: `frame` states it per face, or the corners of faces on the same uvs make one
/// MikkTSpace-compatible surface. A sign no binormal states is the one that surface gives.
pub(super) fn corner_tangents<'a>(
    faces: &Faces,
    frame: &dyn Fn(usize) -> FaceFrame<'a>,
    path: &str,
) -> Result<Vec<[f32; 4]>, String> {
    let mut surfaces: BTreeMap<&str, (FaceUvs<'_>, Vec<usize>)> = BTreeMap::new();
    for (k, t) in faces.triangles.iter().enumerate() {
        let f = frame(t.face);
        if f.tangents.is_some() && f.binormals.is_some() {
            continue;
        }
        let key = f.uvs.map_or("", |u| u.0);
        surfaces.entry(key).or_insert((f.uvs, Vec::new())).1.push(k);
    }
    // MikkTSpace reads the winding, which a left-handed mesh reverses.
    let order = if faces.left_handed {
        [0, 2, 1]
    } else {
        [0, 1, 2]
    };
    let mut out = vec![tangents::UNREAD; 3 * faces.triangles.len()];
    for (uvs, triangles) in surfaces.into_values() {
        let (mut positions, mut normals, mut sts) = (Vec::new(), Vec::new(), Vec::new());
        for &k in &triangles {
            let t = &faces.triangles[k];
            for c in order {
                positions.push(faces.points[t.corners[c].1].as_vec3().to_array());
                let n = faces.normal(t, c, path)?.normalize_or_zero();
                normals.push(n.as_vec3().to_array());
                sts.push(corner_uv(uvs, t, c, path)?);
            }
        }
        let made = tangents::generate(None, &positions, &normals, &sts);
        for (&k, made) in triangles.iter().zip(made.as_chunks::<3>().0) {
            for (&c, &t) in order.iter().zip(made) {
                out[3 * k + c] = t;
            }
        }
    }
    for (k, t) in faces.triangles.iter().enumerate() {
        let f = frame(t.face);
        let Some(stated) = f.tangents else { continue };
        for c in 0..3 {
            let (corner, point) = t.corners[c];
            let v = covered(stated.at(point, t.face, corner), "tangents", t.face, path)?;
            let tangent = DVec3::from_slice(v);
            let sign = match f.binormals {
                Some(b) => {
                    let b = covered(b.at(point, t.face, corner), "binormals", t.face, path)?;
                    let n = faces.normal(t, c, path)?;
                    if n.cross(tangent).dot(DVec3::from_slice(b)) < 0.0 {
                        -1.0
                    } else {
                        1.0
                    }
                }
                None => match v.get(3) {
                    Some(&w) if w < 0.0 => -1.0,
                    Some(_) => 1.0,
                    None => out[3 * k + c][3],
                },
            };
            let [x, y, z] = tangent.as_vec3().to_array();
            out[3 * k + c] = [x, y, z, sign];
        }
    }
    Ok(out)
}

/// Per-vertex skin influences: four joints and unorm16 weights.
pub(super) type Influence = ([u8; 4], [u16; 4]);

/// One model's welded vertices and its triangles per scene material.
#[derive(Default)]
pub(super) struct Welder {
    pub(super) positions: Vec<[f32; 3]>,
    pub(super) normals: Vec<[f32; 3]>,
    pub(super) tangents: Vec<[f32; 4]>,
    /// The model carries tangents, on every mesh: one states them or a material reads them,
    /// and a prototype's material can read them on the others.
    pub(super) carries_tangents: bool,
    pub(super) uvs: Vec<[f32; 2]>,
    pub(super) uvs1: Vec<[f32; 2]>,
    pub(super) colors: Vec<[f32; 4]>,
    /// A material of the model reads the vertex color stream.
    pub(super) carries_colors: bool,
    pub(super) joints: Vec<[u8; 4]>,
    /// Per vertex, its rigid part.
    pub(super) parts: Vec<u16>,
    /// The copies of source geometry it holds ([`MeshCopies`]).
    elements: MeshCopies,
    pub(crate) weights: Vec<[u16; 4]>,
    /// Triangle corners per scene material and frame.
    pub(super) groups: BTreeMap<Slot, Vec<u32>>,
    /// Scene materials drawn on a mesh without the primvar of their uv set 1.
    pub(super) missing_uv1: BTreeSet<usize>,
    seen: HashMap<[u32; 23], u32>,
}

/// A model's section: its scene material and the bits of its frame ([`orr_pack::mesh::Frame`]).
pub(super) type Slot = (usize, Option<crate::mesh::FrameKey>);

/// The slot of material `m` under frame `frame`.
pub(super) fn slot(m: usize, frame: Option<Frame>) -> Slot {
    (m, crate::mesh::frame_key(frame))
}

/// The frame of slot `s`.
pub(super) fn slot_frame(s: &Slot) -> Option<Frame> {
    s.1.map(|f| f.map(|c| c.map(f32::from_bits)))
}

/// How a mesh's faces land in a model.
pub(super) struct Placing<'a> {
    /// Model space from the mesh's points.
    pub(super) transform: DMat4,
    /// Scene material per face.
    pub(super) face_material: &'a dyn Fn(usize) -> usize,
    /// The uv sets of a face.
    pub(super) uvs: &'a dyn Fn(usize) -> [FaceUvs<'a>; 2],
    /// What a face's displacement passes through, where the transform is not a turn.
    pub(super) face_frame: &'a dyn Fn(usize) -> Option<Frame>,
    /// Influences per point when skinned.
    pub(super) skin: Option<&'a [Influence]>,
    /// The rigid part the mesh makes up.
    pub(super) part: u16,
    /// Or the rigid part of each point.
    pub(super) parts: Option<&'a [u16]>,
    /// The source geometry the mesh copies as an element of a joint-bound instancer.
    pub(super) element: Option<u32>,
    /// The vertex color stream at a triangle's corner: its face, face corner and point.
    pub(super) color: &'a dyn Fn(usize, usize, usize) -> [f32; 4],
    /// What a cage's faces read of the stream.
    pub(super) color_reads: &'a [ColorRead<'a>],
}

/// A primvar faces of a cage read through the vertex color stream.
pub(super) struct ColorRead<'a> {
    pub(super) read: &'a VertexRead,
    /// What the mesh holds of it.
    pub(super) held: Option<&'a Primvar>,
    /// The faces that read it.
    pub(super) faces: Vec<usize>,
}

/// Which [`CageColor`] of a model a read lands in: meshes share one where they read a primvar
/// alike, so a model's face-varying channels don't grow with its meshes.
#[derive(PartialEq, Eq, Hash)]
struct ColorKey {
    name: String,
    first: u8,
    width: u8,
    fallback: [u32; 4],
    scale: u32,
    interpolation: CageBasis,
}

/// How a primvar interpolates over a cage, as [`CageValues`] states.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
enum CageBasis {
    Surface,
    Own,
    Linear,
}

impl CageBasis {
    /// `UsdGeomPrimvar`: `vertex` takes "the basis function of the surface", `varying` "bilinear
    /// interpolation", and only `faceVarying` values may differ across an edge. A primvar the mesh
    /// doesn't hold reads its fallback, which is linear.
    fn of(held: Option<&Primvar>) -> Self {
        match held.map(|p| p.interp) {
            Some(Interpolation::Vertex) => Self::Surface,
            Some(Interpolation::FaceVarying) => Self::Own,
            _ => Self::Linear,
        }
    }

    /// Values of this basis with no mesh in them yet. Corners of a mesh that doesn't read them
    /// take value 0.
    fn values<T: Default>(self) -> CageValues<T> {
        let corners = || FaceVarying {
            values: vec![T::default()],
            indices: Vec::new(),
        };
        match self {
            Self::Surface => CageValues::Vertex(Vec::new()),
            Self::Own => CageValues::FaceVarying(corners()),
            Self::Linear => CageValues::Linear(corners()),
        }
    }
}

impl ColorKey {
    fn new(r: &ColorRead<'_>) -> Self {
        Self {
            name: r.read.name.clone(),
            first: r.read.first,
            width: r.read.width,
            fallback: r.read.fallback.map(f32::to_bits),
            scale: r.read.scale.to_bits(),
            interpolation: CageBasis::of(r.held),
        }
    }

    /// The color it names, with no mesh in it yet.
    fn color(&self) -> CageColor {
        CageColor {
            values: self.interpolation.values(),
            channels: ((1 << self.width) - 1) << self.first,
            faces: Vec::new(),
        }
    }
}

impl Welder {
    fn vertex(
        &mut self,
        p: [f32; 3],
        n: [f32; 3],
        t: [f32; 4],
        uv: [[f32; 2]; 2],
        color: [f32; 4],
        (skin, part, element): (Influence, u16, u32),
    ) -> u32 {
        let mut key = [0u32; 23];
        let values = p.iter().chain(&n).chain(&t).chain(uv.as_flattened());
        for (k, v) in key.iter_mut().zip(values) {
            *k = v.to_bits();
        }
        let w = skin.1.map(u32::from);
        key[14] = u32::from_le_bytes(skin.0);
        key[15] = u32::from(part);
        key[16] = w[0] | w[1] << 16;
        key[17] = w[2] | w[3] << 16;
        key[18..22].copy_from_slice(&color.map(f32::to_bits));
        key[22] = element;
        if let Some(&i) = self.seen.get(&key) {
            return i;
        }
        let i = self.positions.len() as u32;
        self.positions.push(p);
        self.normals.push(n);
        self.tangents.push(t);
        self.uvs.push(uv[0]);
        self.uvs1.push(uv[1]);
        self.colors.push(color);
        self.joints.push(skin.0);
        self.weights.push(skin.1);
        self.parts.push(part);
        self.elements.of.push(element);
        self.seen.insert(key, i);
        i
    }

    /// The copies of source geometry it holds, if any.
    pub(super) fn elements(&mut self) -> Option<MeshCopies> {
        (!self.elements.sources.is_empty()).then(|| std::mem::take(&mut self.elements))
    }

    /// Adds the mesh's triangles, with `corners` from [`corner_tangents`].
    pub(super) fn add(
        &mut self,
        faces: &Faces,
        corners: Option<&[[f32; 4]]>,
        at: &Placing<'_>,
        path: &str,
    ) -> Result<(), String> {
        let linear = DMat3::from_mat4(at.transform);
        let mirrors = linear.determinant() < 0.0;
        let flip = mirrors != faces.left_handed;
        let normal_m = normal_matrix(linear);
        let element = at.element.map_or(MeshCopies::NONE, |source| {
            let e = &mut self.elements;
            e.sources.push(source);
            e.placements
                .push(orr_math::DAffine3::from_mat4(at.transform));
            e.sources.len() as u32 - 1
        });
        for (k, t) in faces.triangles.iter().enumerate() {
            let material = (at.face_material)(t.face);
            let uvs = (at.uvs)(t.face);
            let mut out = [0u32; 3];
            for (c, o) in out.iter_mut().enumerate() {
                let point = t.corners[c].1;
                let p = at.transform.transform_point3(faces.points[point]);
                let n = (normal_m * faces.normal(t, c, path)?).normalize_or_zero();
                let tangent = corners.map_or(tangents::UNREAD, |corners| {
                    let [x, y, z, w] = corners[3 * k + c];
                    let v = linear * DVec3::new(f64::from(x), f64::from(y), f64::from(z));
                    let [x, y, z] = v.normalize_or_zero().as_vec3().to_array();
                    [x, y, z, if mirrors { -w } else { w }]
                });
                let uv = [
                    corner_uv(uvs[0], t, c, path)?,
                    corner_uv(uvs[1], t, c, path)?,
                ];
                let skin = at.skin.map_or(([0; 4], [0; 4]), |s| s[point]);
                *o = self.vertex(
                    p.as_vec3().to_array(),
                    n.as_vec3().to_array(),
                    tangent,
                    uv,
                    (at.color)(t.face, t.corners[c].0, point),
                    (skin, at.parts.map_or(at.part, |p| p[point]), element),
                );
            }
            if flip {
                out.swap(1, 2);
            }
            if uvs[1].is_none() {
                self.missing_uv1.insert(material);
            }
            let section = slot(material, (at.face_frame)(t.face));
            self.groups.entry(section).or_default().extend(out);
        }
        Ok(())
    }
}

/// One model's subdivision cage, appended mesh by mesh, in model space and right-handed.
#[derive(Default)]
pub(super) struct CageBuilder {
    pub(super) cage: CageInput,
    pub(super) skin: Vec<SkinInfluence>,
    /// Scene material and frame per face.
    pub(super) slots: Vec<Slot>,
    /// The place in the cage's uvs of each uv set's primvars, per basis: meshes of a model share
    /// one.
    uvs: HashMap<(u8, String, CageBasis), usize>,
    /// Each read's place in the cage's colors.
    colors: HashMap<ColorKey, usize>,
    /// The first mesh's path, naming the rules every other must share.
    first: Option<String>,
}

impl CageBuilder {
    pub(super) fn is_empty(&self) -> bool {
        self.cage.face_counts.is_empty()
    }

    /// Adds the mesh's faces, creases, corners, holes and uvs.
    pub(super) fn add(
        &mut self,
        mesh: &MeshPrim,
        at: &Placing<'_>,
        path: &str,
    ) -> Result<(), String> {
        if mesh.scheme != SubdivisionScheme::CatmullClark {
            return Err(format!(
                "{path}: subdivision scheme {}; subdivision cages cook as Catmull-Clark",
                mesh.scheme.as_token()
            ));
        }
        let rules = (mesh.boundary, mesh.uv_linear, mesh.smooth_triangles);
        let c = &mut self.cage;
        match &self.first {
            None => {
                (c.boundary, c.uv_linear, c.smooth_triangles) = rules;
                self.first = Some(path.into());
            }
            Some(first) if (c.boundary, c.uv_linear, c.smooth_triangles) != rules => {
                return Err(format!(
                    "{path}: its boundary, face-varying or triangle rules differ from {first}'s \
                     in the same model; select them as separate models"
                ));
            }
            Some(_) => {}
        }
        let flip = (DMat3::from_mat4(at.transform).determinant() < 0.0) != mesh.left_handed;
        let base = c.positions.len() as u32;
        let first_face = c.face_counts.len() as u32;
        let first_corner = c.face_indices.len();
        for &p in &mesh.points {
            c.positions.push(at.transform.transform_point3(p).as_vec3());
        }
        if let Some(s) = at.skin {
            self.skin.extend(
                s.iter()
                    .map(|&(joints, weights)| SkinInfluence { joints, weights }),
            );
        }
        let mut corner = 0;
        // Face corners as the cage holds them.
        let mut read_order = Vec::with_capacity(mesh.indices.len());
        for (face, &count) in mesh.counts.iter().enumerate() {
            self.slots
                .push(slot((at.face_material)(face), (at.face_frame)(face)));
            c.face_counts.push(count as u32);
            let ring: Vec<usize> = if flip {
                std::iter::once(corner)
                    .chain((corner + 1..corner + count).rev())
                    .collect()
            } else {
                (corner..corner + count).collect()
            };
            corner += count;
            read_order.extend(&ring);
            c.face_indices
                .extend(ring.into_iter().map(|k| base + mesh.indices[k] as u32));
        }
        for cr in &mesh.creases {
            c.creases.push(Crease {
                edge: cr.edge.map(|p| base + p),
                sharpness: cr.sharpness,
            });
        }
        for co in &mesh.corners {
            c.corners.push(Corner {
                point: base + co.point,
                sharpness: co.sharpness,
            });
        }
        let holes: BTreeSet<usize> = mesh.holes.iter().copied().collect();
        for h in holes {
            if h >= mesh.counts.len() {
                return Err(format!("{path}: hole {h} past the faces"));
            }
            c.holes.push(first_face + h as u32);
        }
        let spot = CageSpot {
            read_order: &read_order,
            first_point: base as usize,
            first_corner,
        };
        self.add_uvs(mesh, at, &spot, first_face, path)?;
        self.add_colors(mesh, at, &spot, first_face)?;
        let c = &mut self.cage;
        let (points, corners) = (c.positions.len(), c.face_indices.len());
        for uv in &mut c.uvs {
            pad(&mut uv.values, points, corners);
        }
        for color in &mut c.colors {
            pad(&mut color.values, points, corners);
        }
        Ok(())
    }

    /// Adds the uv sets of the mesh's faces. A face without a set reads uv 0.
    fn add_uvs(
        &mut self,
        mesh: &MeshPrim,
        at: &Placing<'_>,
        spot: &CageSpot<'_>,
        first_face: u32,
        path: &str,
    ) -> Result<(), String> {
        let c = &mut self.cage;
        let mut sets: BTreeMap<(u8, &str), (&Primvar, Vec<u32>)> = BTreeMap::new();
        for (face, id) in (0..mesh.counts.len()).zip(first_face..) {
            for (set, uvs) in (0..).zip((at.uvs)(face)) {
                let Some((name, held)) = uvs else { continue };
                let read = sets.entry((set, name)).or_insert((held, Vec::new()));
                read.1.push(id);
            }
        }
        for ((set, name), (held, faces)) in sets {
            let basis = CageBasis::of(Some(held));
            let l = *self
                .uvs
                .entry((set, name.into(), basis))
                .or_insert_with(|| {
                    c.uvs.push(CageUv {
                        values: basis.values(),
                        set,
                        faces: Vec::new(),
                    });
                    c.uvs.len() - 1
                });
            let uv = &mut c.uvs[l];
            uv.faces.extend(faces);
            let element = |v: Option<&[f64]>, face: usize| {
                let v = covered(v, "uvs", face, path)?;
                Ok(Vec2::new(v[0] as f32, 1.0 - v[1] as f32))
            };
            add_values(&mut uv.values, mesh, Some(held), element, spot)?;
        }
        Ok(())
    }

    /// Adds what the mesh's faces read of the vertex color stream, its faces starting at
    /// `first_face`. A color spans the cage, so the values of faces that don't read it stay
    /// beside those of faces that do, and the surface between them shapes both.
    fn add_colors(
        &mut self,
        mesh: &MeshPrim,
        at: &Placing<'_>,
        spot: &CageSpot<'_>,
        first_face: u32,
    ) -> Result<(), String> {
        let c = &mut self.cage;
        for r in at.color_reads {
            let element = |v: Option<&[f64]>, _: usize| {
                let mut color = [0.0; 4];
                r.read.put(v, &mut color);
                Ok(Vec4::from_array(color))
            };
            let l = *self
                .colors
                .entry(ColorKey::new(r))
                .or_insert_with_key(|key| {
                    c.colors.push(key.color());
                    c.colors.len() - 1
                });
            let color = &mut c.colors[l];
            color
                .faces
                .extend(r.faces.iter().map(|&f| first_face + f as u32));
            add_values(&mut color.values, mesh, r.held, element, spot)?;
        }
        Ok(())
    }
}

/// Where a mesh lands in a cage: its corners in the cage's order, and its first point and corner.
struct CageSpot<'a> {
    read_order: &'a [usize],
    first_point: usize,
    first_corner: usize,
}

/// Adds a mesh's `held` primvar to `values`, the elements of the mesh and face `element` takes;
/// without a primvar it takes none, on every corner.
fn add_values<T: Default + Clone>(
    values: &mut CageValues<T>,
    mesh: &MeshPrim,
    held: Option<&Primvar>,
    element: impl Fn(Option<&[f64]>, usize) -> Result<T, String>,
    at: &CageSpot<'_>,
) -> Result<(), String> {
    match (values, held) {
        (CageValues::Vertex(values), Some(held)) => {
            values.resize(at.first_point, T::default());
            for p in 0..mesh.points.len() {
                values.push(element(held.at(p, 0, 0), 0)?);
            }
        }
        (CageValues::Vertex(_), None) => {
            unreachable!("a primvar the mesh doesn't hold has no point values")
        }
        (CageValues::FaceVarying(corners) | CageValues::Linear(corners), held) => {
            let (values, index) = match held {
                Some(p) => corner_values(mesh, p, &element)?,
                None => (vec![element(None, 0)?], vec![0; mesh.indices.len()]),
            };
            let first = corners.values.len() as u32;
            corners.values.extend(values);
            corners.indices.resize(at.first_corner, 0);
            corners
                .indices
                .extend(at.read_order.iter().map(|&k| first + index[k]));
        }
    }
    Ok(())
}

/// The elements that `element` takes of the mesh's `held` primvar and their faces, as its surface
/// interpolates them.
fn over_faces<T>(
    mesh: &MeshPrim,
    held: &Primvar,
    element: impl Fn(Option<&[f64]>, usize) -> Result<T, String>,
) -> Result<CageValues<T>, String> {
    let on_corners = || {
        let (values, indices) = corner_values(mesh, held, &element)?;
        Ok::<_, String>(FaceVarying { values, indices })
    };
    Ok(match CageBasis::of(Some(held)) {
        CageBasis::Surface => {
            let points = 0..mesh.points.len();
            let values = points.map(|p| element(held.element(p), 0));
            CageValues::Vertex(values.collect::<Result<_, _>>()?)
        }
        CageBasis::Own => CageValues::FaceVarying(on_corners()?),
        CageBasis::Linear => CageValues::Linear(on_corners()?),
    })
}

/// Gives `values` an entry for every point and face corner of the cage so far.
fn pad<T: Default + Clone>(values: &mut CageValues<T>, points: usize, corners: usize) {
    match values {
        CageValues::Vertex(values) => values.resize(points, T::default()),
        CageValues::FaceVarying(c) | CageValues::Linear(c) => c.indices.resize(corners, 0),
    }
}

/// A primvar's values by `value`, which takes an element and its face, and one value index per
/// face corner: indexed and point primvars keep their sharing, unindexed face-varying values
/// weld where a point's corners agree in the four numbers a reader can take of them.
fn corner_values<T>(
    mesh: &MeshPrim,
    p: &Primvar,
    value: impl Fn(Option<&[f64]>, usize) -> Result<T, String>,
) -> Result<(Vec<T>, Vec<u32>), String> {
    let mut values = Vec::new();
    let mut index = Vec::with_capacity(mesh.indices.len());
    let mut seen: HashMap<(usize, Option<[u64; 4]>), u32> = HashMap::new();
    let mut corner = 0;
    for (face, &count) in mesh.counts.iter().enumerate() {
        for (k, &point) in (corner..).zip(&mesh.indices[corner..corner + count]) {
            let v = p.at(point, face, k);
            let element = match (p.interp, &p.indices) {
                (Interpolation::FaceVarying, Some(ix)) => {
                    ix.get(k).map_or(usize::MAX, |&i| i as usize)
                }
                (Interpolation::FaceVarying, None)
                | (Interpolation::Vertex | Interpolation::Varying, _) => point,
                (Interpolation::Uniform, _) => usize::MAX - face,
                (Interpolation::Constant, _) => usize::MAX,
            };
            let bits = v.map(|v| std::array::from_fn(|i| v.get(i).map_or_default(|x| x.to_bits())));
            let key = (element, bits);
            let id = match seen.get(&key) {
                Some(&id) => id,
                None => {
                    values.push(value(v, face)?);
                    let id = values.len() as u32 - 1;
                    seen.insert(key, id);
                    id
                }
            };
            index.push(id);
        }
        corner += count;
    }
    Ok((values, index))
}

/// Per face, Newell's normal: twice the area along the face's normal.
fn face_normals(mesh: &MeshPrim) -> Vec<DVec3> {
    let mut base = 0;
    let faces = mesh.counts.iter().map(|&count| {
        let ring = &mesh.indices[base..base + count];
        base += count;
        let mut n = DVec3::ZERO;
        for (i, &a) in ring.iter().enumerate() {
            let (p, q) = (mesh.points[a], mesh.points[ring[(i + 1) % ring.len()]]);
            n += DVec3::new(
                (p.y - q.y) * (p.z + q.z),
                (p.z - q.z) * (p.x + q.x),
                (p.x - q.x) * (p.y + q.y),
            );
        }
        if mesh.left_handed { -n } else { n }
    });
    faces.collect()
}

/// Area-weighted point normals from the faces around each point.
fn smooth_normals(mesh: &MeshPrim) -> Vec<DVec3> {
    let mut acc = vec![DVec3::ZERO; mesh.points.len()];
    let mut base = 0;
    for (&count, n) in mesh.counts.iter().zip(face_normals(mesh)) {
        for &a in &mesh.indices[base..base + count] {
            acc[a] += n;
        }
        base += count;
    }
    acc.into_iter().map(DVec3::normalize_or_zero).collect()
}

/// Triangles of a polygon as corner triplets, wound like the polygon: a fan for triangles
/// and convex quads, ear clipping otherwise (a fan where clipping finds no ear).
fn triangulate(pts: &[DVec3]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    let mut normal = DVec3::ZERO;
    for i in 0..n {
        let (p, q) = (pts[i], pts[(i + 1) % n]);
        normal += p.cross(q);
    }
    let fan = || (1..n - 1).map(|i| [0, i, i + 1]).collect();
    if normal.length_squared() == 0.0 {
        return fan();
    }
    let turn = |a: DVec3, b: DVec3, c: DVec3| (b - a).cross(c - b).dot(normal);
    let convex = |a, b, c| turn(a, b, c) > 0.0;
    let mut ring: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n - 2);
    while ring.len() > 3 {
        let m = ring.len();
        let ear = (0..m).find(|&i| {
            let (a, b, c) = (ring[(i + m - 1) % m], ring[i], ring[(i + 1) % m]);
            if !convex(pts[a], pts[b], pts[c]) {
                return false;
            }
            // No other corner inside the ear or on its edges.
            ring.iter().all(|&j| {
                j == a
                    || j == b
                    || j == c
                    || !(turn(pts[a], pts[b], pts[j]) >= 0.0
                        && turn(pts[b], pts[c], pts[j]) >= 0.0
                        && turn(pts[c], pts[a], pts[j]) >= 0.0)
            })
        });
        let Some(i) = ear else {
            return fan();
        };
        out.push([ring[(i + m - 1) % m], ring[i], ring[(i + 1) % m]]);
        ring.remove(i);
    }
    out.push([ring[0], ring[1], ring[2]]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(pts: &[DVec3], tris: &[[usize; 3]]) -> f64 {
        tris.iter()
            .map(|t| (pts[t[1]] - pts[t[0]]).cross(pts[t[2]] - pts[t[0]]).z / 2.0)
            .sum()
    }

    #[test]
    fn ear_clipping_keeps_concave_polygons_inside() {
        // An L shape, counter-clockwise, area 3; a fan from corner 0 would leave it.
        let pts: Vec<DVec3> = [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]
            .iter()
            .map(|&[x, y]| DVec3::new(f64::from(x), f64::from(y), 0.0))
            .collect();
        let tris = triangulate(&pts);
        assert_eq!(tris.len(), 4);
        assert!((area(&pts, &tris) - 3.0).abs() < 1e-12);
        for t in &tris {
            let a = (pts[t[1]] - pts[t[0]]).cross(pts[t[2]] - pts[t[0]]).z;
            assert!(a > 0.0, "{t:?} keeps the polygon's winding");
        }
    }
}
