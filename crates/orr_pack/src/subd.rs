//! Subdivision cage class: a Catmull-Clark cage and the patches of its limit surface.
//!
//! Blob 0 holds a [`SubdHeader`] and its tables ([`SubdInfo`]): the cage's control points and
//! faces, the values its uvs and colors read, per-point skin influences, the sections and the
//! pages. The blobs after it are pages of whole faces ([`Page`]), each read alone.
//!
//! Faces are ptex faces: a quad of the cage is one face, an n-sided face is n faces, one per
//! corner. Each face is covered by patches: one bicubic B-spline patch for a regular face,
//! or the feature-adaptive patches of its isolated sub-faces, B-spline where regular and
//! Gregory basis patches at the isolation level. A patch's points are page points; each page
//! point is a stencil, a weighted sum of cage points, so an animated cage deforms by moving its
//! points and re-applying the page stencils. [`Page::limit`] is the reference evaluator.
//!
//! A patch's uvs and colors are [`Part`]s, each a patch of its own over value points, which are
//! stencils of the cage's values: on the position patch for values the surface's basis carries,
//! on a face-varying patch, or bilinear over the patch's corners. Each gives a uv set or some of
//! the vertex color stream's four channels, so values of different interpolations share a face.

use bytemuck::{CheckedBitPattern, NoUninit, Pod, Zeroable};
use orr_math::{Affine3, Vec3};

use crate::blob::{put_table, read, table};
use crate::mesh::{Frame, Section};
use crate::{Aabb, Error, Result, Span};

/// The subdivision cage class's format version, the [`Entry::schema`](crate::Entry::schema) of its
/// entries.
pub const SCHEMA: u16 = 6;

/// Largest page.
pub const PAGE_MAX: usize = 128 << 10;

/// Deepest isolation, OpenSubdiv's: a patch's depth and position fit Far's packed patch param.
pub const ISOLATION_MAX: u8 = 10;

/// Blob 0 header. Spans name tables in blob 0: [`first`](crate::Span::first) is a byte offset,
/// [`count`](crate::Span::count) a record count.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct SubdHeader {
    /// Rest-pose bounds of the limit surface, displaced by every section's declared range.
    pub bounds: Aabb,
    /// Ptex faces over all pages.
    pub face_count: u32,
    /// Patches over all pages.
    pub patch_count: u32,
    /// Isolation levels the cage was refined to: sharp features, smooth irregular vertices.
    pub isolation: u8,
    /// Isolation level of smooth irregular vertices, at most [`Self::isolation`].
    pub smooth_isolation: u8,
    /// [`Self::BOUNDARY_NONE`], [`Self::BOUNDARY_EDGES`] or [`Self::BOUNDARY_EDGES_AND_CORNERS`].
    pub boundary: u8,
    /// Face-varying linear interpolation, [`Self::UV_LINEAR_NONE`] to [`Self::UV_LINEAR_ALL`].
    pub uv_linear: u8,
    /// [`Self::UV`], [`Self::SKIN`], [`Self::COLOR`] and [`Self::UV1`].
    pub attributes: u8,
    /// Zero.
    pub _pad: [u8; 3],
    /// [`Section`] per material slot.
    pub sections: Span,
    /// `[f32; 3]` rest position per cage point, model space.
    pub points: Span,
    /// `[f32; 4]` per cage value [`Part`]s read: a color as the vertex color stream holds it, a
    /// uv in its first two, top-left origin.
    pub values: Span,
    /// [`Influence`] per cage point; empty without [`Self::SKIN`].
    pub skin: Span,
    /// [`PageInfo`] per page.
    pub pages: Span,
    /// u32 per cage face plus one: face `f`'s corners are
    /// `cage_corners[cage_faces[f]..cage_faces[f + 1]]`.
    pub cage_faces: Span,
    /// u32 cage point per face corner, counter-clockwise from the face's first corner as the
    /// refiner reads it (a left-handed face's corners after its first are reversed).
    pub cage_corners: Span,
    /// [`Frame`] per section, or none where no section's cage points left a displacement's
    /// space.
    pub frames: Span,
}

impl SubdHeader {
    /// A uv set.
    pub const UV: u8 = 1;
    /// A skin influence per cage point.
    pub const SKIN: u8 = 2;
    /// The vertex color stream.
    pub const COLOR: u8 = 4;
    /// Its copies carry uv set 1; without it that set reads uv set 0, as other producers' do.
    pub const UV1: u8 = 8;

    /// Boundary edges and corners are smooth.
    pub const BOUNDARY_NONE: u8 = 0;
    /// Boundary edges are sharp.
    pub const BOUNDARY_EDGES: u8 = 1;
    /// Boundary edges are sharp, and corners with two faces or fewer.
    pub const BOUNDARY_EDGES_AND_CORNERS: u8 = 2;

    /// Face-varying values are smooth everywhere (OpenSubdiv's `FVAR_LINEAR_NONE`).
    pub const UV_LINEAR_NONE: u8 = 0;
    /// Face-varying values are linear at corners only.
    pub const UV_LINEAR_CORNERS_ONLY: u8 = 1;
    /// As [`Self::UV_LINEAR_CORNERS_ONLY`], and at junctions of three or more regions.
    pub const UV_LINEAR_CORNERS_PLUS1: u8 = 2;
    /// As [`Self::UV_LINEAR_CORNERS_PLUS1`], and at darts and concave corners.
    pub const UV_LINEAR_CORNERS_PLUS2: u8 = 3;
    /// Face-varying values are linear along boundaries and at corners.
    pub const UV_LINEAR_BOUNDARIES: u8 = 4;
    /// Face-varying values are linear everywhere.
    pub const UV_LINEAR_ALL: u8 = 5;
}

/// A cage point's skin: four skeleton joints and unorm16 weights ([`crate::mesh::unorm16`])
/// that sum to 65535.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Influence {
    /// Skeleton joints.
    pub joints: [u8; 4],
    /// Unorm16 weights of [`Self::joints`].
    pub weights: [u16; 4],
}

/// One page: the blob that holds it, its size and what it covers.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct PageInfo {
    /// Blob index within the entry.
    pub blob: u32,
    /// Length of the page's blob.
    pub len: u32,
    /// The number of ptex faces in the page.
    pub face_count: u32,
    /// The number of patches in the page.
    pub patch_count: u32,
    /// The union of its faces' bounds.
    pub bounds: Aabb,
}

/// A blob-0 table set.
#[derive(Clone, Debug, PartialEq)]
pub struct SubdInfo {
    /// The header.
    pub header: SubdHeader,
    /// The [`SubdHeader::sections`] table.
    pub sections: Vec<Section>,
    /// The [`SubdHeader::points`] table.
    pub points: Vec<[f32; 3]>,
    /// The [`SubdHeader::values`] table.
    pub values: Vec<[f32; 4]>,
    /// The [`SubdHeader::skin`] table.
    pub skin: Vec<Influence>,
    /// The [`SubdHeader::pages`] table.
    pub pages: Vec<PageInfo>,
    /// The [`SubdHeader::cage_faces`] table.
    pub cage_faces: Vec<u32>,
    /// The [`SubdHeader::cage_corners`] table.
    pub cage_corners: Vec<u32>,
    /// The [`SubdHeader::frames`] table.
    pub frames: Vec<Frame>,
}

/// A point of the cage's topology that ptex faces meet at.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CagePoint {
    /// A cage point.
    Point(u32),
    /// The middle of the cage edge between two points, the lower first.
    EdgeMiddle(u32, u32),
    /// The center of a cage face that is not a quad.
    FaceCenter(u32),
}

impl SubdInfo {
    /// Reads blob 0, checking that every table lies in it and the cage's faces and corners
    /// agree with its points.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let header: SubdHeader = read(blob, 0).ok_or(Error::Malformed("subd header"))?;
        let info = Self {
            sections: table(blob, header.sections)?,
            points: table(blob, header.points)?,
            values: table(blob, header.values)?,
            skin: table(blob, header.skin)?,
            pages: table(blob, header.pages)?,
            cage_faces: table(blob, header.cage_faces)?,
            cage_corners: table(blob, header.cage_corners)?,
            frames: table(blob, header.frames)?,
            header,
        };
        if !info.frames.is_empty() && info.frames.len() != info.sections.len() {
            return Err(Error::Malformed("subd frames"));
        }
        let faces_ok = info.cage_faces.windows(2).all(|w| w[0] < w[1])
            && info
                .cage_faces
                .last()
                .is_some_and(|&l| l as usize == info.cage_corners.len());
        if !faces_ok
            || info
                .cage_corners
                .iter()
                .any(|&c| c as usize >= info.points.len())
        {
            return Err(Error::Malformed("subd cage faces"));
        }
        Ok(info)
    }

    /// The cage points of cage face `face`, counter-clockwise.
    fn face_points(&self, face: u32) -> &[u32] {
        let f = face as usize;
        &self.cage_corners[self.cage_faces[f] as usize..self.cage_faces[f + 1] as usize]
    }

    /// The corners of ptex face `face` at face coordinates (0, 0), (1, 0), (1, 1) and
    /// (0, 1). A quad's are its points; the face of corner `k` of an n-sided face runs
    /// from point `k` to the middle of the edge after it, the face center and the middle
    /// of the edge before it.
    pub fn ptex_corners(&self, face: &Face) -> [CagePoint; 4] {
        let p = self.face_points(face.base);
        let edge = |a: u32, b: u32| CagePoint::EdgeMiddle(a.min(b), a.max(b));
        if p.len() == 4 {
            return [0, 1, 2, 3].map(|i| CagePoint::Point(p[i]));
        }
        let n = p.len();
        let k = usize::from(face.corner);
        let (here, next, before) = (p[k], p[(k + 1) % n], p[(k + n - 1) % n]);
        [
            CagePoint::Point(here),
            edge(here, next),
            CagePoint::FaceCenter(face.base),
            edge(before, here),
        ]
    }

    /// The cage points posed by a skinning palette (`model[j] * inverse_binds[j]` per joint).
    pub fn skinned_points(&self, palette: &[Affine3]) -> Vec<[f32; 3]> {
        self.points
            .iter()
            .zip(&self.skin)
            .map(|(&p, s)| {
                let p = Vec3::from(p);
                let mut out = Vec3::ZERO;
                for (&j, &w) in s.joints.iter().zip(&s.weights) {
                    let q = palette[usize::from(j)].transform_point3(p);
                    out += crate::mesh::unorm16(w) * q;
                }
                out.to_array()
            })
            .collect()
    }

    /// Blob bytes; the header's spans are set from the tables.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut h = self.header;
        let mut out = vec![0; size_of::<SubdHeader>()];
        h.sections = put_table(&mut out, &self.sections);
        h.points = put_table(&mut out, &self.points);
        h.values = put_table(&mut out, &self.values);
        h.skin = put_table(&mut out, &self.skin);
        h.pages = put_table(&mut out, &self.pages);
        h.cage_faces = put_table(&mut out, &self.cage_faces);
        h.cage_corners = put_table(&mut out, &self.cage_corners);
        h.frames = put_table(&mut out, &self.frames);
        out[..size_of::<SubdHeader>()].copy_from_slice(bytemuck::bytes_of(&h));
        out
    }
}

/// Page header. Spans name tables in the page: [`first`](crate::Span::first) is a byte offset,
/// [`count`](crate::Span::count) a record count.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct PageHeader {
    /// [`Face`] per face.
    pub faces: Span,
    /// [`Patch`] per patch; a face's patches are contiguous.
    pub patches: Span,
    /// u16 page point per patch point.
    pub cvs: Span,
    /// u32 per page point plus one: point `i`'s stencil terms are
    /// `stencils[i]..stencils[i + 1]`.
    pub stencils: Span,
    /// u32 cage point per stencil term.
    pub stencil_points: Span,
    /// f32 weight per stencil term.
    pub stencil_weights: Span,
    /// [`Part`] per part; a patch's parts are contiguous.
    pub parts: Span,
    /// u16 part point per part patch point; this and the value stencil tables are the part
    /// counterparts of [`Self::cvs`] and the stencil tables, over the cage's values. Empty without
    /// parts.
    pub part_cvs: Span,
    /// u32 per part point plus one, as [`Self::stencils`].
    pub value_stencils: Span,
    /// u32 cage value per value stencil term.
    pub value_stencil_points: Span,
    /// f32 weight per value stencil term.
    pub value_stencil_weights: Span,
}

/// One ptex face of the cage.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Face {
    /// Rest-pose bounds of its limit surface displaced by its section's declared range.
    pub bounds: Aabb,
    /// Ptex face index: cage faces in order, an n-sided face taking n.
    pub ptex: u32,
    /// Cage face.
    pub base: u32,
    /// The face's [`Section`].
    pub section: u16,
    /// For a face of an n-sided cage face, the corner it starts at; 0 for a quad.
    pub corner: u8,
    /// Zero.
    pub _pad: u8,
    /// Range of the page's patches.
    pub patches: Span,
}

/// How a patch's points combine.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, NoUninit, CheckedBitPattern)]
pub enum PatchKind {
    /// Bicubic B-spline, 16 points.
    #[default]
    Regular = 0,
    /// Gregory basis, 20 points.
    Gregory = 1,
    /// Bilinear, 4 points.
    Linear = 2,
}

impl PatchKind {
    /// The number of points a patch of this kind combines.
    pub const fn cv_count(self) -> usize {
        match self {
            Self::Regular => 16,
            Self::Gregory => 20,
            Self::Linear => 4,
        }
    }
}

impl TryFrom<u8> for PatchKind {
    type Error = u8;

    fn try_from(code: u8) -> std::result::Result<Self, u8> {
        bytemuck::checked::try_cast(code).map_err(|_| code)
    }
}

/// Where a patch sits in its face and how its points combine.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, NoUninit, CheckedBitPattern)]
pub struct PatchParam {
    /// Position of the patch in its face's grid of $2^{\mathit{levels}()}$ patches per side.
    pub u: u16,
    /// See [`Self::u`].
    pub v: u16,
    /// Refinement level, at most [`ISOLATION_MAX`] and at least 1 with [`Self::NON_QUAD`].
    pub depth: u8,
    /// Edges 0..3 (bits 0..3: v = 0, u = 1, v = 1, u = 0) beyond which a B-spline patch
    /// extrapolates its missing points.
    pub boundary: u8,
    /// Edges whose neighbor is one level finer, for crack-free tessellation.
    pub transition: u8,
    /// How the patch's points combine.
    pub kind: PatchKind,
    /// [`Self::NON_QUAD`].
    pub flags: u8,
    /// Zero.
    pub _pad: [u8; 3],
}

impl PatchParam {
    /// The patch belongs to a sub-face of an n-sided cage face, whose root is at depth 1.
    pub const NON_QUAD: u8 = 1;

    /// The number of points the patch combines.
    pub fn cv_count(&self) -> usize {
        self.kind.cv_count()
    }

    /// Subdivision levels of the face's grid of patches: $2^{\mathit{levels}}$ patches per side.
    pub fn levels(&self) -> u8 {
        self.depth - u8::from(self.flags & Self::NON_QUAD != 0)
    }

    /// Whether the fields hold what the cook writes: a known flag, a depth within
    /// [`ISOLATION_MAX`] and at or below a sub-face's root, and a position in the grid.
    fn valid(&self) -> bool {
        let non_quad = self.flags & Self::NON_QUAD != 0;
        self.flags & !Self::NON_QUAD == 0
            && self.depth <= ISOLATION_MAX
            && (!non_quad || self.depth >= 1)
            && self.u >> self.levels() == 0
            && self.v >> self.levels() == 0
    }

    /// Whether face coordinates `(u, v)` lie in the patch.
    fn contains(&self, u: f32, v: f32) -> bool {
        let n = f32::from(1u16 << self.levels());
        let (s, t) = (u * n - f32::from(self.u), v * n - f32::from(self.v));
        (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t)
    }

    /// Weights of the patch's points and of their derivatives in face coordinates at face
    /// coordinates `(u, v)`; returns the point count.
    fn basis(
        &self,
        u: f32,
        v: f32,
        w: &mut [f32; 20],
        du: &mut [f32; 20],
        dv: &mut [f32; 20],
    ) -> usize {
        let n = f32::from(1u16 << self.levels());
        let s = u * n - f32::from(self.u);
        let t = v * n - f32::from(self.v);
        match self.kind {
            PatchKind::Regular => {
                bspline(s, t, w, du, dv);
                if self.boundary != 0 {
                    for x in [&mut *w, &mut *du, &mut *dv] {
                        bspline_boundary(self.boundary, x);
                    }
                }
            }
            PatchKind::Gregory => gregory(s, t, w, du, dv),
            PatchKind::Linear => linear(s, t, w, du, dv),
        }
        let count = self.kind.cv_count();
        for i in 0..count {
            du[i] *= n;
            dv[i] *= n;
        }
        count
    }
}

/// One patch: its parameters and first point for positions, and its parts.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, NoUninit, CheckedBitPattern)]
pub struct Patch {
    /// The patch's parameters for positions.
    pub param: PatchParam,
    /// First entry of the page's [`cvs`](PageHeader::cvs) table.
    pub cvs: u32,
    /// Range of the page's [`parts`](PageHeader::parts). Color channels none of them gives read 1,
    /// and a uv set none of them gives reads 0.
    pub parts: Span,
}

/// A uv set or some channels of the vertex color stream over one patch.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, NoUninit, CheckedBitPattern)]
pub struct Part {
    /// Where the part's own patch sits in the face.
    pub param: PatchParam,
    /// First entry of the page's [`part_cvs`](PageHeader::part_cvs) table.
    pub cvs: u32,
    /// What it gives: bit `i` below [`Self::UV`] for color channel `i`, [`Self::UV`] for uv set 0
    /// and the next bit for set 1. A later part of a patch takes either from an earlier one.
    pub channels: u32,
}

impl Part {
    /// [`Self::channels`] of uv set 0.
    pub const UV: u32 = 16;
}

/// A limit surface sample: position and derivatives in face coordinates.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Limit {
    /// Position, model space.
    pub position: [f32; 3],
    /// Derivative of the position in the face's u.
    pub du: [f32; 3],
    /// Derivative of the position in the face's v.
    pub dv: [f32; 3],
}

impl Limit {
    /// The unit normal, oriented by the face winding; zero where the derivatives degenerate.
    pub fn normal(&self) -> [f32; 3] {
        Vec3::from(self.du)
            .cross(Vec3::from(self.dv))
            .normalize_or_zero()
            .to_array()
    }
}

/// A parsed page.
#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    /// The [`PageHeader::faces`] table.
    pub faces: Vec<Face>,
    /// The [`PageHeader::patches`] table.
    pub patches: Vec<Patch>,
    /// The [`PageHeader::cvs`] table.
    pub cvs: Vec<u16>,
    /// The [`PageHeader::stencils`] table.
    pub stencils: Vec<u32>,
    /// The [`PageHeader::stencil_points`] table.
    pub stencil_points: Vec<u32>,
    /// The [`PageHeader::stencil_weights`] table.
    pub stencil_weights: Vec<f32>,
    /// The [`PageHeader::parts`] table.
    pub parts: Vec<Part>,
    /// The [`PageHeader::part_cvs`] table.
    pub part_cvs: Vec<u16>,
    /// The [`PageHeader::value_stencils`] table.
    pub value_stencils: Vec<u32>,
    /// The [`PageHeader::value_stencil_points`] table.
    pub value_stencil_points: Vec<u32>,
    /// The [`PageHeader::value_stencil_weights`] table.
    pub value_stencil_weights: Vec<f32>,
}

impl Page {
    /// Reads a page, checking that its tables agree: every stencil term, patch point and part a
    /// record names lies in its table. Cage points and values are not checked against a cage.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let h: PageHeader = read(blob, 0).ok_or(Error::Malformed("subd page header"))?;
        let page = Self {
            faces: table(blob, h.faces)?,
            patches: table(blob, h.patches)?,
            cvs: table(blob, h.cvs)?,
            stencils: table(blob, h.stencils)?,
            stencil_points: table(blob, h.stencil_points)?,
            stencil_weights: table(blob, h.stencil_weights)?,
            parts: table(blob, h.parts)?,
            part_cvs: table(blob, h.part_cvs)?,
            value_stencils: table(blob, h.value_stencils)?,
            value_stencil_points: table(blob, h.value_stencil_points)?,
            value_stencil_weights: table(blob, h.value_stencil_weights)?,
        };
        page.check()?;
        Ok(page)
    }

    fn check(&self) -> Result<()> {
        let bad = Error::Malformed("subd page tables disagree");
        let stencils_ok = |s: &[u32], terms: usize| {
            s.windows(2).all(|w| w[0] <= w[1]) && s.last().is_none_or(|&l| l as usize == terms)
        };
        if !stencils_ok(&self.stencils, self.stencil_points.len())
            || !stencils_ok(&self.value_stencils, self.value_stencil_points.len())
            || self.stencil_points.len() != self.stencil_weights.len()
            || self.value_stencil_points.len() != self.value_stencil_weights.len()
        {
            return Err(bad);
        }
        let points = self.stencils.len().saturating_sub(1);
        let value_points = self.value_stencils.len().saturating_sub(1);
        let cvs = |at: u32, n: usize, table: &[u16], limit: usize| {
            table
                .get(at as usize..at as usize + n)
                .is_some_and(|c| c.iter().all(|&i| usize::from(i) < limit))
        };
        for p in &self.patches {
            if !p.param.valid()
                || !cvs(p.cvs, p.param.cv_count(), &self.cvs, points)
                || p.parts.first as usize + p.parts.count as usize > self.parts.len()
            {
                return Err(bad);
            }
        }
        for c in &self.parts {
            if !c.param.valid() || !cvs(c.cvs, c.param.cv_count(), &self.part_cvs, value_points) {
                return Err(bad);
            }
        }
        if self
            .faces
            .iter()
            .any(|f| f.patches.first as usize + f.patches.count as usize > self.patches.len())
        {
            return Err(bad);
        }
        Ok(())
    }

    /// Blob bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0; size_of::<PageHeader>()];
        let h = PageHeader {
            faces: put_table(&mut out, &self.faces),
            patches: put_table(&mut out, &self.patches),
            cvs: put_table(&mut out, &self.cvs),
            stencils: put_table(&mut out, &self.stencils),
            stencil_points: put_table(&mut out, &self.stencil_points),
            stencil_weights: put_table(&mut out, &self.stencil_weights),
            parts: put_table(&mut out, &self.parts),
            part_cvs: put_table(&mut out, &self.part_cvs),
            value_stencils: put_table(&mut out, &self.value_stencils),
            value_stencil_points: put_table(&mut out, &self.value_stencil_points),
            value_stencil_weights: put_table(&mut out, &self.value_stencil_weights),
        };
        out[..size_of::<PageHeader>()].copy_from_slice(bytemuck::bytes_of(&h));
        out
    }

    /// The page points from the cage points.
    pub fn points(&self, cage: &[[f32; 3]]) -> Vec<[f32; 3]> {
        apply_stencils(
            &self.stencils,
            &self.stencil_points,
            &self.stencil_weights,
            cage,
        )
    }

    /// The page value points from the cage's values.
    pub fn value_points(&self, values: &[[f32; 4]]) -> Vec<[f32; 4]> {
        apply_stencils(
            &self.value_stencils,
            &self.value_stencil_points,
            &self.value_stencil_weights,
            values,
        )
    }

    /// The patch of face `face` (an index into [`Self::faces`]) that holds face coordinates
    /// `(u, v)` in `[0, 1]`.
    fn patch_at(&self, face: usize, u: f32, v: f32) -> Option<usize> {
        let s = self.faces.get(face)?.patches;
        (s.first as usize..(s.first + s.count) as usize)
            .find(|&p| self.patches[p].param.contains(u, v))
    }

    /// The limit surface of face `face` at face coordinates `(u, v)`, from [`Self::points`].
    pub fn limit(&self, face: usize, u: f32, v: f32, points: &[[f32; 3]]) -> Option<Limit> {
        Some(self.patch_limit(self.patch_at(face, u, v)?, u, v, points))
    }

    /// The limit surface of patch `patch` at face coordinates `(u, v)` of its face, from
    /// [`Self::points`].
    pub fn patch_limit(&self, patch: usize, u: f32, v: f32, points: &[[f32; 3]]) -> Limit {
        let p = &self.patches[patch];
        let (mut w, mut du, mut dv) = ([0.0; 20], [0.0; 20], [0.0; 20]);
        let n = p.param.basis(u, v, &mut w, &mut du, &mut dv);
        let cvs = &self.cvs[p.cvs as usize..p.cvs as usize + n];
        let sum = |w: &[f32; 20]| {
            let mut acc = [0.0f64; 3];
            for (i, &c) in cvs.iter().enumerate() {
                let q = points[usize::from(c)];
                for k in 0..3 {
                    acc[k] += f64::from(w[i]) * f64::from(q[k]);
                }
            }
            acc.map(|a| a as f32)
        };
        Limit {
            position: sum(&w),
            du: sum(&du),
            dv: sum(&dv),
        }
    }

    /// The parts of the patch of face `face` that holds face coordinates `(u, v)`.
    fn parts_at(&self, face: usize, u: f32, v: f32) -> Option<&[Part]> {
        let s = self.patches[self.patch_at(face, u, v)?].parts;
        Some(&self.parts[s.first as usize..(s.first + s.count) as usize])
    }

    /// Part `part` at face coordinates `(u, v)`, from [`Self::value_points`].
    fn part_value(&self, part: &Part, u: f32, v: f32, points: &[[f32; 4]]) -> [f32; 4] {
        let (mut w, mut du, mut dv) = ([0.0; 20], [0.0; 20], [0.0; 20]);
        let n = part.param.basis(u, v, &mut w, &mut du, &mut dv);
        let mut acc = [0.0f64; 4];
        let cvs = &self.part_cvs[part.cvs as usize..part.cvs as usize + n];
        for (i, &c) in cvs.iter().enumerate() {
            let q = points[usize::from(c)];
            for k in 0..4 {
                acc[k] += f64::from(w[i]) * f64::from(q[k]);
            }
        }
        acc.map(|a| a as f32)
    }

    /// The limit uv of set `set` of face `face` at face coordinates `(u, v)`, from
    /// [`Self::value_points`].
    pub fn limit_uv(
        &self,
        face: usize,
        u: f32,
        v: f32,
        set: u32,
        points: &[[f32; 4]],
    ) -> Option<[f32; 2]> {
        let parts = self.parts_at(face, u, v)?;
        let last = parts.iter().rfind(|p| p.channels & (Part::UV << set) != 0);
        Some(last.map_or_default(|part| {
            let [x, y, ..] = self.part_value(part, u, v, points);
            [x, y]
        }))
    }

    /// The vertex color stream of face `face` at face coordinates `(u, v)`, from
    /// [`Self::value_points`].
    pub fn limit_color(
        &self,
        face: usize,
        u: f32,
        v: f32,
        points: &[[f32; 4]],
    ) -> Option<[f32; 4]> {
        let mut color = [1.0; 4];
        for part in self.parts_at(face, u, v)? {
            let value = self.part_value(part, u, v, points);
            for k in (0..4).filter(|k| part.channels & (1 << k) != 0) {
                color[k] = value[k];
            }
        }
        Some(color)
    }
}

/// Points from stencils over `source`: point `i` is the sum of `weights[t] * source[points[t]]` for
/// `t` in `offsets[i]..offsets[i + 1]`, accumulated in f64.
pub fn apply_stencils<const N: usize>(
    offsets: &[u32],
    points: &[u32],
    weights: &[f32],
    source: &[[f32; N]],
) -> Vec<[f32; N]> {
    offsets
        .windows(2)
        .map(|r| {
            let mut acc = [0.0f64; N];
            for t in r[0] as usize..r[1] as usize {
                let q = source[points[t] as usize];
                for k in 0..N {
                    acc[k] += f64::from(weights[t]) * f64::from(q[k]);
                }
            }
            acc.map(|a| a as f32)
        })
        .collect()
}

/// Uniform cubic B-spline basis at `t` and its derivative.
fn bspline_curve(t: f32) -> ([f32; 4], [f32; 4]) {
    let (t2, t3) = (t * t, t * t * t);
    (
        [
            (1.0 - 3.0 * (t - t2) - t3) / 6.0,
            (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0,
            (1.0 + 3.0 * (t + t2 - t3)) / 6.0,
            t3 / 6.0,
        ],
        [
            -0.5 * t2 + t - 0.5,
            1.5 * t2 - 2.0 * t,
            -1.5 * t2 + t + 0.5,
            0.5 * t2,
        ],
    )
}

/// Bicubic B-spline weights, points row-major from `(0, 0)` with `s` along a row.
fn bspline(s: f32, t: f32, w: &mut [f32; 20], du: &mut [f32; 20], dv: &mut [f32; 20]) {
    let (bs, ds) = bspline_curve(s);
    let (bt, dt) = bspline_curve(t);
    for i in 0..4 {
        for j in 0..4 {
            w[4 * i + j] = bs[j] * bt[i];
            du[4 * i + j] = ds[j] * bt[i];
            dv[4 * i + j] = bs[j] * dt[i];
        }
    }
}

/// Moves the weights of points beyond boundary edges onto the points that extrapolate them:
/// a missing point is $2 \times \text{next} - \text{next but one}$.
fn bspline_boundary(boundary: u8, w: &mut [f32; 20]) {
    if boundary & 1 != 0 {
        for i in 0..4 {
            w[i + 8] -= w[i];
            w[i + 4] += 2.0 * w[i];
            w[i] = 0.0;
        }
    }
    if boundary & 2 != 0 {
        for i in (0..16).step_by(4) {
            w[i + 1] -= w[i + 3];
            w[i + 2] += 2.0 * w[i + 3];
            w[i + 3] = 0.0;
        }
    }
    if boundary & 4 != 0 {
        for i in 0..4 {
            w[i + 4] -= w[i + 12];
            w[i + 8] += 2.0 * w[i + 12];
            w[i + 12] = 0.0;
        }
    }
    if boundary & 8 != 0 {
        for i in (0..16).step_by(4) {
            w[i + 2] -= w[i];
            w[i + 1] += 2.0 * w[i];
            w[i] = 0.0;
        }
    }
}

fn bezier_curve(t: f32) -> ([f32; 4], [f32; 4]) {
    let c = 1.0 - t;
    (
        [c * c * c, 3.0 * c * c * t, 3.0 * t * t * c, t * t * t],
        [
            -3.0 * c * c,
            9.0 * t * t - 12.0 * t + 3.0,
            -9.0 * t * t + 6.0 * t,
            3.0 * t * t,
        ],
    )
}

/// Gregory basis weights. The 20 points group by corner (corner, edge points, face points);
/// the face-point pairs blend rationally into the four interior Bezier points. Derivatives
/// are those of the Bezier patch at `(s, t)`, as OpenSubdiv's.
fn gregory(s: f32, t: f32, w: &mut [f32; 20], du: &mut [f32; 20], dv: &mut [f32; 20]) {
    const BOUNDARY: [usize; 12] = [0, 1, 7, 5, 2, 6, 16, 12, 15, 17, 11, 10];
    const BOUNDARY_COL: [usize; 12] = [0, 1, 2, 3, 0, 3, 0, 3, 0, 1, 2, 3];
    const BOUNDARY_ROW: [usize; 12] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 3];
    const INTERIOR: [usize; 8] = [3, 4, 8, 9, 13, 14, 18, 19];
    const INTERIOR_COL: [usize; 8] = [1, 1, 2, 2, 2, 2, 1, 1];
    const INTERIOR_ROW: [usize; 8] = [1, 1, 1, 1, 2, 2, 2, 2];
    let (bs, ds) = bezier_curve(s);
    let (bt, dt) = bezier_curve(t);
    let (sc, tc) = (1.0 - s, 1.0 - t);
    let inv = |d: f32| if d <= 0.0 { 1.0 } else { 1.0 / d };
    let (d0, d1, d2, d3) = (inv(s + t), inv(sc + t), inv(sc + tc), inv(s + tc));
    let g = [
        s * d0,
        1.0 - s * d0,
        t * d1,
        1.0 - t * d1,
        sc * d2,
        1.0 - sc * d2,
        tc * d3,
        1.0 - tc * d3,
    ];
    for i in 0..12 {
        let (c, r) = (BOUNDARY_COL[i], BOUNDARY_ROW[i]);
        w[BOUNDARY[i]] = bs[c] * bt[r];
        du[BOUNDARY[i]] = ds[c] * bt[r];
        dv[BOUNDARY[i]] = bs[c] * dt[r];
    }
    for i in 0..8 {
        let (c, r) = (INTERIOR_COL[i], INTERIOR_ROW[i]);
        w[INTERIOR[i]] = bs[c] * bt[r] * g[i];
        du[INTERIOR[i]] = ds[c] * bt[r] * g[i];
        dv[INTERIOR[i]] = bs[c] * dt[r] * g[i];
    }
}

/// Bilinear weights, points counter-clockwise from `(0, 0)`.
fn linear(s: f32, t: f32, w: &mut [f32; 20], du: &mut [f32; 20], dv: &mut [f32; 20]) {
    let (sc, tc) = (1.0 - s, 1.0 - t);
    w[..4].copy_from_slice(&[sc * tc, s * tc, s * t, sc * t]);
    du[..4].copy_from_slice(&[-tc, tc, t, -t]);
    dv[..4].copy_from_slice(&[-sc, -s, s, sc]);
}
