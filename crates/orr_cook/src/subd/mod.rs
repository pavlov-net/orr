//! Subdivision cages: Catmull-Clark topology refined by OpenSubdiv Far into feature-adaptive
//! patches, cooked as a [`orr_pack::subd`] entry, or the limit surface that a [`Scheme`] gives a
//! cage as triangles, which cook as any mesh's ([`dice()`]).
//!
//! Every ptex face's patches come from one patch table refined to
//! [`SubdSettings::isolation`] around creases, corners and boundaries and to
//! [`SubdSettings::smooth_isolation`] around smooth extraordinary vertices, with Gregory
//! basis patches where isolation stops. Faces are ordered by section, then by cage face, and
//! packed whole into pages; a page holds the stencils of the points its patches read. A
//! face's bounds are the box of its patches' Bezier control points (the limit surface lies
//! in their hull), grown by its section's declared displacement range. A cage's uvs
//! ([`CageUv`]) and colors ([`CageColor`]) go through as positions do, by the interpolation each
//! states ([`CageValues`]).

mod build;
mod dice;
pub(crate) mod osd;

pub(crate) use dice::{Value, dice};
use orr_math::{Vec2, Vec3, Vec4};
use orr_pack::material::Material;
use orr_pack::mesh::{Frame, MAX_SECTIONS};
use orr_pack::subd::{Influence, SubdInfo};
use serde::Deserialize;

use crate::shading::stream_holds;

/// A Catmull-Clark cage in model space, built by a library caller.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CageInput {
    /// Per cage point, model space, meters.
    pub positions: Vec<Vec3>,
    /// Corner count per face, 3 to 255.
    pub face_counts: Vec<u32>,
    /// Point per face corner, faces in order.
    pub face_indices: Vec<u32>,
    /// Section (material) per face; empty puts every face in section 0.
    pub face_sections: Vec<u16>,
    /// Sharp edges.
    pub creases: Vec<Crease>,
    /// Sharp points.
    pub corners: Vec<Corner>,
    /// Faces left out of the surface.
    pub holes: Vec<u32>,
    /// What the uv sets read. A later entry of a set takes a face from an earlier one; a face none
    /// gives reads uv 0.
    pub uvs: Vec<CageUv>,
    /// What the vertex color stream reads, as [`crate::MeshInput::colors`] holds it. A later entry
    /// takes a channel of a face from an earlier one; a channel none gives reads 1.
    pub colors: Vec<CageColor>,
    /// Faces wind clockwise.
    pub left_handed: bool,
    /// How boundary edges and corners interpolate.
    pub boundary: Boundary,
    /// Where face-varying values interpolate linearly.
    pub uv_linear: UvLinear,
    /// Triangles use the smooth-triangle rule rather than plain Catmull-Clark.
    pub smooth_triangles: bool,
}

/// An edge between two points and its sharpness; 10 and above is infinitely sharp.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Crease {
    /// The edge's two cage points.
    pub edge: [u32; 2],
    /// Refinement levels the edge stays sharp for.
    pub sharpness: f32,
}

/// A sharp corner point and its sharpness.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Corner {
    /// The cage point.
    pub point: u32,
    /// Refinement levels the point stays sharp for; 10 and above is infinitely sharp.
    pub sharpness: f32,
}

/// Face-varying values: uvs by default, top-left origin. Values and one value per face corner.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FaceVarying<T = Vec2> {
    /// The values.
    pub values: Vec<T>,
    /// Per face corner, faces in order, an index into [`Self::values`].
    pub indices: Vec<u32>,
}

/// A uv set over some of a cage's faces, top-left origin.
#[derive(Clone, Debug, PartialEq)]
pub struct CageUv {
    /// The uvs and how they interpolate.
    pub values: CageValues<Vec2>,
    /// Its uv set, 0 or 1.
    pub set: u8,
    /// The faces that read it; empty for every face. The surface around them still shapes it:
    /// its values span the whole cage.
    pub faces: Vec<u32>,
}

/// Some channels of a cage's vertex color stream over some of its faces.
#[derive(Clone, Debug, PartialEq)]
pub struct CageColor {
    /// The colors and how they interpolate.
    pub values: CageValues<Vec4>,
    /// The stream's channels it gives: bit `i` for channel `i`, at least one of the four.
    pub channels: u8,
    /// The faces that read it; empty for every face. The surface around them still shapes it:
    /// its values span the whole cage.
    pub faces: Vec<u32>,
}

/// How a [`CageUv`] or [`CageColor`] interpolates.
#[derive(Clone, Debug, PartialEq)]
pub enum CageValues<T> {
    /// One value per cage point, on the surface's own basis, so it refines as positions do:
    /// creases, corners and the boundary rule shape it, and a cage point's value is a control
    /// point, not what the limit surface reads there.
    Vertex(Vec<T>),
    /// Refined on its own topology by [`CageInput::uv_linear`]: corners that share a value join
    /// and the surface between other values is a seam, which refines the patches around it.
    FaceVarying(FaceVarying<T>),
    /// Bilinear over each face from its corners' values, smoothing nothing: a face's center and
    /// edge middles read averages, as subdividing them linearly gives.
    Linear(FaceVarying<T>),
}

/// How boundary edges and corners interpolate.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Boundary {
    /// Boundary faces are not part of the surface.
    None,
    /// Boundary edges are sharp.
    Edges,
    /// Boundary edges are sharp, and so are corners of two faces or fewer.
    #[default]
    EdgesAndCorners,
}

/// Where face-varying channels interpolate linearly rather than smoothly.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UvLinear {
    /// Smooth everywhere.
    None,
    /// Linear at corners of islands.
    CornersOnly,
    /// Linear at corners and at junctions of three or more islands.
    #[default]
    CornersPlus1,
    /// As [`Self::CornersPlus1`], and at darts and concave corners.
    CornersPlus2,
    /// Linear along island boundaries.
    Boundaries,
    /// Linear everywhere.
    All,
}

impl Boundary {
    /// The `SubdHeader` code, also OpenSubdiv's `VtxBoundaryInterpolation`.
    pub(crate) fn code(self) -> u8 {
        use orr_pack::subd::SubdHeader as H;
        match self {
            Self::None => H::BOUNDARY_NONE,
            Self::Edges => H::BOUNDARY_EDGES,
            Self::EdgesAndCorners => H::BOUNDARY_EDGES_AND_CORNERS,
        }
    }
}

impl UvLinear {
    /// The `SubdHeader` code, also OpenSubdiv's `FVarLinearInterpolation`.
    pub(crate) fn code(self) -> u8 {
        use orr_pack::subd::SubdHeader as H;
        match self {
            Self::None => H::UV_LINEAR_NONE,
            Self::CornersOnly => H::UV_LINEAR_CORNERS_ONLY,
            Self::CornersPlus1 => H::UV_LINEAR_CORNERS_PLUS1,
            Self::CornersPlus2 => H::UV_LINEAR_CORNERS_PLUS2,
            Self::Boundaries => H::UV_LINEAR_BOUNDARIES,
            Self::All => H::UV_LINEAR_ALL,
        }
    }
}

/// How a subdivision cage refines.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SubdSettings {
    /// Refinement levels around creases, corners and boundaries, 1 to
    /// [`orr_pack::subd::ISOLATION_MAX`].
    pub isolation: u8,
    /// Refinement levels around smooth extraordinary vertices, 1 to [`isolation`](Self::isolation).
    pub smooth_isolation: u8,
}

impl Default for SubdSettings {
    fn default() -> Self {
        Self {
            isolation: 4,
            smooth_isolation: 2,
        }
    }
}

/// A cage with what the importer adds: skin influences per point.
pub(crate) struct CageData {
    pub(crate) cage: CageInput,
    pub(crate) skin: Option<Vec<Influence>>,
    /// Per section, what its displacement passes through where the importer baked into its
    /// points a transform that is not a turn; a section past its end has none.
    pub(crate) frames: Vec<Option<Frame>>,
}

impl CageData {
    pub(crate) fn hash(&self) -> orr_pack::Hash32 {
        let frames: Vec<_> = self
            .frames
            .iter()
            .map(|&f| crate::mesh::frame_key(f))
            .collect();
        orr_pack::Hash32::of(format!("{:?} {:?} {frames:?}", self.cage, self.skin).as_bytes())
    }

    /// The least and most a height of 1 moves a point of section `s`
    /// ([`SectionData::stretch`](crate::mesh::SectionData::stretch)).
    pub(crate) fn stretch(&self, s: usize) -> [f32; 2] {
        crate::mesh::frame_stretch(self.frames.get(s).copied().flatten())
    }

    pub(crate) fn faces(&self) -> u64 {
        self.cage.face_counts.len() as u64
    }
}

/// A cooked cage: blob 0 and the pages.
pub(crate) struct Cooked {
    pub(crate) info: SubdInfo,
    pub(crate) pages: Vec<Vec<u8>>,
    pub(crate) warnings: Vec<String>,
}

/// The rules a cage's surface follows, for what cooks as triangles; the renderer's own cut takes
/// Catmull-Clark alone.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Scheme {
    /// Catmull-Clark's.
    CatmullClark,
    /// Loop's, over triangles.
    Loop,
}

/// Ptex faces that Catmull-Clark makes of a cage face with `corners` corners: one for a quad, one
/// per corner otherwise.
fn ptex_count(corners: u32) -> u32 {
    if corners == 4 { 1 } else { corners }
}

/// Per face of a cage with these corner `counts`, its first face corner and its first ptex face
/// ([`ptex_count`]).
fn face_starts(counts: &[u32]) -> Vec<[u32; 2]> {
    let mut next = [0, 0];
    let starts = counts.iter().map(|&count| {
        let first = next;
        next = [next[0] + count, next[1] + ptex_count(count)];
        first
    });
    starts.collect()
}

/// Calls `put` with corners of a face of `count`, each with a part of its weight at `uv` of the
/// quad at corner `quad` of the face, where values are linear over it: a face's center and the
/// middles of its edges are the averages of its corners. A face of four is one quad.
fn linear_weights(count: u32, quad: u32, uv: [f64; 2], mut put: impl FnMut(u32, f64)) {
    let [u, v] = uv;
    let w = [(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v];
    if count == 4 {
        (0..).zip(w).for_each(|(k, w)| put(k, w));
        return;
    }
    // Its points are the corner, the middle of the edge from it, the center, and the middle of the
    // edge to it.
    let [own, next, center, last] = w;
    put(quad, own + (next + last) / 2.0);
    put((quad + 1) % count, next / 2.0);
    put((quad + count - 1) % count, last / 2.0);
    (0..count).for_each(|k| put(k, center / f64::from(count)));
}

/// Checks the cage against its section count.
pub(crate) fn check(cage: &CageInput, sections: usize) -> Result<(), String> {
    if sections > MAX_SECTIONS {
        return Err(format!(
            "{sections} sections, expected at most {MAX_SECTIONS}: a face names its section in a u16"
        ));
    }
    let n = cage.positions.len();
    if cage.face_counts.is_empty() {
        return Err("the cage has no faces".into());
    }
    if let Some(c) = cage.face_counts.iter().find(|&&c| !(3..=255).contains(&c)) {
        return Err(format!("a face has {c} corners; faces have 3 to 255"));
    }
    let corners: u64 = cage.face_counts.iter().map(|&c| u64::from(c)).sum();
    if corners != cage.face_indices.len() as u64 {
        return Err(format!(
            "face counts add up to {corners} corners, the cage has {} indices",
            cage.face_indices.len()
        ));
    }
    if let Some(i) = cage.face_indices.iter().find(|&&i| i as usize >= n) {
        return Err(format!("face corner names point {i} of {n}"));
    }
    let finite = |&&i: &&u32| cage.positions[i as usize].is_finite();
    if let Some(i) = cage.face_indices.iter().find(|i| !finite(i)) {
        return Err(format!("point {i} is not finite"));
    }
    if !cage.face_sections.is_empty() && cage.face_sections.len() != cage.face_counts.len() {
        return Err(format!(
            "{} face sections for {} faces",
            cage.face_sections.len(),
            cage.face_counts.len()
        ));
    }
    if let Some(s) = cage
        .face_sections
        .iter()
        .find(|&&s| usize::from(s) >= sections)
    {
        return Err(format!("a face is in section {s} of {sections}"));
    }
    let point = |i: u32| (i as usize) < n;
    if cage.creases.iter().any(|c| !c.edge.into_iter().all(point)) {
        return Err("a crease names a point past the cage".into());
    }
    if cage.corners.iter().any(|c| !point(c.point)) {
        return Err("a corner names a point past the cage".into());
    }
    if let Some(h) = cage
        .holes
        .iter()
        .find(|&&h| h as usize >= cage.face_counts.len())
    {
        return Err(format!("hole {h} is past the faces"));
    }
    let sharp = cage.creases.iter().map(|c| c.sharpness);
    if sharp
        .chain(cage.corners.iter().map(|c| c.sharpness))
        .any(|s| s.is_nan() || s < 0.0)
    {
        return Err("a sharpness is negative or not a number".into());
    }
    for u in &cage.uvs {
        if u.set > 1 {
            return Err(format!("a cage uv of set {}; sets are 0 and 1", u.set));
        }
        check_values(cage, &u.values, &u.faces, "uv")?;
    }
    for c in &cage.colors {
        check_color(cage, c)?;
    }
    Ok(())
}

fn check_color(cage: &CageInput, c: &CageColor) -> Result<(), String> {
    if !(1..16).contains(&c.channels) {
        return Err(format!(
            "a cage color gives channels {:#b} of the stream's four",
            c.channels
        ));
    }
    let values = check_values(cage, &c.values, &c.faces, "color")?;
    if !values.iter().flat_map(Vec4::to_array).all(stream_holds) {
        return Err("a cage color past what the stream's half floats hold".into());
    }
    Ok(())
}

/// The values of a [`CageUv`] or [`CageColor`], `what` it is, once they cover the cage.
fn check_values<'a, T>(
    cage: &CageInput,
    values: &'a CageValues<T>,
    faces: &[u32],
    what: &str,
) -> Result<&'a [T], String> {
    if let Some(f) = faces
        .iter()
        .find(|&&f| f as usize >= cage.face_counts.len())
    {
        return Err(format!("a cage {what} names face {f}, past the faces"));
    }
    match values {
        CageValues::Vertex(v) => {
            if v.len() != cage.positions.len() {
                return Err(format!(
                    "{} vertex {what}s for {} points",
                    v.len(),
                    cage.positions.len()
                ));
            }
            Ok(v)
        }
        CageValues::FaceVarying(f) | CageValues::Linear(f) => {
            if f.indices.len() != cage.face_indices.len() {
                return Err(format!(
                    "{} {what} indices for {} face corners",
                    f.indices.len(),
                    cage.face_indices.len()
                ));
            }
            if let Some(i) = f.indices.iter().find(|&&i| i as usize >= f.values.len()) {
                return Err(format!(
                    "a {what} index names value {i} of {}",
                    f.values.len()
                ));
            }
            Ok(&f.values)
        }
    }
}

pub(crate) fn cook(
    data: &CageData,
    materials: &[Material],
    settings: &SubdSettings,
) -> Result<Cooked, String> {
    use orr_pack::subd::ISOLATION_MAX;

    if !(1..=ISOLATION_MAX).contains(&settings.isolation)
        || !(1..=settings.isolation).contains(&settings.smooth_isolation)
    {
        return Err(format!(
            "isolation {} and smooth isolation {}: 1 <= smooth <= isolation <= {ISOLATION_MAX}",
            settings.isolation, settings.smooth_isolation
        ));
    }
    let cage = &data.cage;
    check(cage, materials.len())?;
    if let Some(skin) = &data.skin
        && skin.len() != cage.positions.len()
    {
        return Err(format!(
            "{} skin influences for {} points",
            skin.len(),
            cage.positions.len()
        ));
    }
    let refined = osd::refine(cage, settings)?;
    build::build(data, materials, settings, &refined)
}
