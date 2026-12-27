//! Mesh cook: welding, rigid parts, static displacement, discrete levels or cluster DAGs,
//! grid quantization, spatial clusters and the stored pages.
//!
//! The cook welds the mesh and splits it per (part, section). With `displace_static`,
//! displaced sections are baked first ([`displace`]). In discrete mode level 0 is the
//! source; level `i` simplifies level `i - 1` to an absolute error of `errors[i - 1]`
//! (permissive simplification that keeps uv seams, with part and section borders locked),
//! falling back to sloppy simplification when that keeps more than three quarters of its
//! input. From `merge_level` on, the parts of a section simplify together into the body
//! (part 0, [`Cluster::MERGED`]). Each piece of each level is cut into spatial clusters;
//! pages hold whole clusters of one level, coarsest level first, and the coarsest level's
//! pages are pinned. DAG mode builds the clusters, groups, pages and hierarchy in [`dag`].
//! A discrete mesh's copies of source geometry that can share it ([`copies::Instanced`]) cook
//! as shape meshes of their own, named by what they hold so that every model placing the same
//! geometry shares one, and elements that place them; the copies themselves stay only in the
//! levels whose parts merge into the body. A copy whose elements find no room for their instances
//! traces the model that stands in for the mesh's ([`ModelHeader::stand_in`]), or where none does
//! a level that holds them, of which such a mesh always has one: past its last level, one with
//! that level's parts merged, where none merges.
//! Alpha-tested clusters put opaque triangles first and carry opacity micromaps over the
//! rest. Clusters of subsurface sections carry their minimum thickness ([`thickness`]). Blob 0
//! ends with the sets of emissive and caster sections for every cut ([`sets`]).

mod clod;
pub(crate) mod copies;
mod dag;
mod displace;
mod lod;
pub(crate) mod maps;
mod omm;
mod sets;
pub(crate) mod tangents;
mod thickness;

use std::range::Range;
use std::sync::Arc;

use crate::par::prelude::*;
use meshopt::VertexDataAdapter;
use orr_math::{DAffine3, DMat3, DVec3, Mat3, Vec2, Vec3};
use orr_pack::instance::section_bit;
use orr_pack::material::{Material, slot};
use orr_pack::mesh::{
    CardSetRef, Cluster, ClusterSets, Element, FLAT_NORMAL, Frame, LOCAL_LOW_MAX, Level,
    MAX_SECTIONS, MeshHeader, MeshInfo, OMM_ALIGN, PAGE_MAX, PageHeader, PageInfo, Part, PartLevel,
    Section, ShapeRef, SurfaceClass, cluster_resident_len, oct_encode, oct_encode_tangent,
};
use orr_pack::{Aabb, AffineRows, AssetId, EncodedBlob, GDeflate, Hash32, Span, Sphere};
use serde::Deserialize;

use crate::assembly::AssemblySettings;
use crate::foliage::FoliageSettings;
pub(crate) use crate::foliage::Rig;
pub(crate) use crate::foliage::carded::Form;
use crate::foliage::carded::{Cards, PlacedCard};
use crate::foliage::family::Solve;
use crate::foliage::{self, Motion};
use crate::shading::stream_holds;
use crate::simd::{self, dispatch, simd};
use crate::state::Memo;
use crate::texture::Wrap;
use crate::texture::tiles::Cell;
use crate::{Error, Result};
use copies::{Instanced, Shape, Source};
use fearless_simd::prelude::*;
pub(crate) use lod::root as union_root;
use maps::{Displacement, Emission, Map, Opacity, Raster};
pub use omm::OmmSettings;
use omm::{ClusterOmm, OmmAlpha, OmmRead};
pub(crate) use tangents::TangentCheck;

/// How meshes are simplified, clustered and quantized.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeshSettings {
    /// Discrete levels or a cluster DAG.
    pub lod: LodMode,
    /// Cluster vertex limit on solid sections.
    pub max_vertices: u16,
    /// Cluster vertex limit on alpha-tested or double-sided sections, dielectric ones aside.
    pub max_vertices_foliage: u16,
    /// Cluster triangle limit, a multiple of 16 up to 128; clusters aim for at least a quarter.
    pub max_triangles: u16,
    /// Grid step, log2 of meters. A mesh with a position past $2^{23}$ steps from its origin gets
    /// the smallest coarser step that holds every position in 24 bits.
    pub position_step_log2: i8,
    /// Meters a skinned vertex may move from its rest position, for every cluster of a
    /// skinned mesh outside animated parts (the bound GPU skinning builds cluster templates
    /// with); ignored without a skin.
    pub deformation_bound: f32,
    /// First discrete level whose parts merge into the body; `None` keeps parts at every
    /// level. Ignored on meshes without parts.
    pub merge_level: Option<u8>,
    /// DAG mode: the error in meters from which the parts of each section continue as one
    /// merged stage; `None` keeps parts at every error. Ignored on meshes without parts.
    pub merge_error: Option<f32>,
    /// Simplification that keeps foliage's leaves whole; `None` simplifies foliage like
    /// any other surface.
    pub foliage: Option<FoliageSettings>,
    /// DAG mode: dilate the open borders of simplified double-sided sections, dielectric
    /// ones aside, so foliage keeps its coverage.
    pub dilate_double_sided: bool,
    /// DAG mode: node bytes kept in blob 0, resident from mount; a larger hierarchy is
    /// paged.
    pub hierarchy_resident_max: u32,
    /// Opacity micromaps on alpha-tested clusters; `None` for content whose coverage
    /// changes at run time, which never uses them.
    pub omm: Option<OmmSettings>,
    /// Bakes the displacement texture of displaced sections into their geometry.
    pub displace_static: Option<StaticDisplacement>,
    /// Repeated rigid pieces of a static, unskinned, unjoined mesh cook once as unit models
    /// `<model>/unit/<i>`, placed by the instance sources that place the model.
    pub assemblies: Option<AssemblySettings>,
    /// Combine overlapping static models in a scene layout when their placements can
    /// match exactly. Reads candidates during import. Each group keeps the name of
    /// the model that starts it and one set of placements.
    /// Leave off when addressing models or their sections individually.
    pub group_static: bool,
    /// Degrees: a mesh drops `TANGENT` when tangents derived per triangle from positions and
    /// uvs shade its normal maps within this of its tangents, stated or MikkTSpace's, at the
    /// 99th percentile; `None` keeps them.
    pub tangent_error_max: Option<f32>,
}

/// Cook-time displacement: triangles split until no edge is over [`max_edge`](Self::max_edge),
/// vertices moved along their normal by the material's displacement, then simplified to
/// [`target_error`](Self::target_error).
#[derive(Copy, Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StaticDisplacement {
    /// Meters.
    pub max_edge: f32,
    /// Meters.
    pub target_error: f32,
}

impl Default for MeshSettings {
    fn default() -> Self {
        Self {
            lod: LodMode::default(),
            max_vertices: 128,
            max_vertices_foliage: 256,
            max_triangles: 128,
            position_step_log2: -11,
            deformation_bound: 0.0,
            merge_level: None,
            merge_error: None,
            foliage: None,
            dilate_double_sided: true,
            hierarchy_resident_max: 512 << 10,
            omm: Some(OmmSettings::default()),
            displace_static: None,
            assemblies: None,
            group_static: false,
            tangent_error_max: Some(1.0),
        }
    }
}

impl MeshSettings {
    /// The most cards a cluster holds: a card section is foliage, and a card's vertices are its own.
    pub(crate) fn cluster_cards(&self) -> usize {
        usize::from(self.max_triangles.min(self.max_vertices_foliage / 3))
    }
}

/// Level of detail representation.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum LodMode {
    /// Discrete levels: level 0 is the source and level `i` simplifies level `i - 1` to an
    /// absolute error of `errors[i - 1]` meters. Empty gives one level.
    Discrete {
        /// Per level after the first, its absolute error in meters, ascending.
        errors: Vec<f32>,
    },
    /// Cluster DAGs simplified until they stop reducing: one per (part, section), and with
    /// [`merge_error`](MeshSettings::merge_error) one merged stage per section.
    Dag,
}

impl Default for LodMode {
    fn default() -> Self {
        Self::Discrete { errors: Vec::new() }
    }
}

/// Makes the mesh of a [`crate::Source::MakeMesh`], the same one every time.
#[derive(Clone)]
pub struct MeshMaker(Arc<dyn Fn() -> MeshInput + Send + Sync>);

impl MeshMaker {
    /// A maker that calls `make`.
    pub fn new(make: impl Fn() -> MeshInput + Send + Sync + 'static) -> Self {
        Self(Arc::new(make))
    }

    pub(crate) fn make(&self) -> MeshInput {
        (self.0)()
    }
}

impl std::fmt::Debug for MeshMaker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MeshMaker")
    }
}

/// A mesh built by a library caller ([`crate::Source::Mesh`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshInput {
    /// Per vertex, mesh space, meters.
    pub positions: Vec<Vec3>,
    /// Per vertex, unit length.
    pub normals: Vec<Vec3>,
    /// xyz, unit length, and bitangent sign. Without them, a mesh whose materials read tangents gets
    /// MikkTSpace-compatible ones, whose sign takes triangles to wind counter-clockwise seen
    /// from the side of [`normals`](Self::normals).
    pub tangents: Option<Vec<orr_math::Vec4>>,
    /// Uv set 0, which material slots on set 0 read.
    pub uvs: Option<Vec<Vec2>>,
    /// Uv set 1, which material slots on set 1 read.
    pub uvs1: Option<Vec<Vec2>>,
    /// Per vertex, the values
    /// [`TextureBinding::vertex`](orr_pack::material::TextureBinding::vertex) reads, colors in
    /// linear Rec.709.
    pub colors: Option<Vec<orr_math::Vec4>>,
    /// Three vertex indices per triangle.
    pub indices: Vec<u32>,
    /// Index ranges, one per material.
    pub sections: Vec<Span>,
    /// Rigid parts; `None` for a mesh that moves as one.
    pub parts: Option<MeshParts>,
}

/// Rigid parts of a [`MeshInput`], as
/// [`parts_from_attribute`](crate::GltfSettings::parts_from_attribute) reads them from glTF.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshParts {
    /// Per vertex: the part value. A triangle whose corners carry several values belongs to
    /// each of their parts, so parts overlap where they meet.
    pub values: Vec<u16>,
    /// Declared value count; every value is below it.
    pub count: u16,
    /// One part per (value, section):
    /// $\mathit{part} = \mathit{value} \times \mathit{sections} + \mathit{section}$.
    pub by_section: bool,
    /// Per vertex: the pivot of its part, alike for every vertex of a part within one grid
    /// step. Without it pivots are the model origin.
    pub pivots: Option<Vec<Vec3>>,
    /// The joints the parts follow, one per value, in place of [`pivots`](Self::pivots).
    pub joints: Option<MeshJoints>,
    /// Copies of source geometry among the parts, which the cook may hold once per source and
    /// place per copy.
    pub copies: Option<MeshCopies>,
}

/// The skeleton of a [`MeshInput`]'s parts, whose value names a joint. A
/// [foliage](MeshSettings::foliage) mesh sways by it as one from glTF does by its skin's.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshJoints {
    /// Per joint: the joint it hangs from, which comes before it, or
    /// [`NO_PARENT`](orr_pack::skeleton::NO_PARENT), as for the first joint, from which the
    /// others without one hang.
    pub parents: Vec<u16>,
    /// Per joint: its rest position, mesh space, meters.
    pub pivots: Vec<Vec3>,
}

/// Copies of source geometry in a mesh's parts, as an instancer places them. A copy
/// shares its source's triangles where it repeats the source's copy that rounds least, triangle by
/// triangle and corner by corner, with the same vertex attributes placed by a turn and a uniform
/// scale, within one part and in no section that emits, casts caustics or displaces; the rest cook
/// where they stand.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshCopies {
    /// Per vertex: its copy, or [`MeshCopies::NONE`].
    pub of: Vec<u32>,
    /// Per copy: the source geometry it copies.
    pub sources: Vec<u32>,
    /// Per copy: model space from its source's.
    pub placements: Vec<DAffine3>,
}

impl MeshCopies {
    /// A vertex of no copy.
    pub const NONE: u32 = u32::MAX;
}

/// A mesh ready to cook: one vertex array, index ranges per section.
#[derive(Clone)]
pub(crate) struct MeshData {
    pub(crate) positions: Vec<[f32; 3]>,
    pub(crate) normals: Vec<[f32; 3]>,
    pub(crate) tangents: Option<Vec<[f32; 4]>>,
    /// Per uv set, one or two, a uv per vertex.
    pub(crate) uvs: Vec<Vec<[f32; 2]>>,
    /// The vertex color stream.
    pub(crate) colors: Option<Vec<[f32; 4]>>,
    pub(crate) indices: Vec<u32>,
    pub(crate) sections: Vec<SectionData>,
    pub(crate) skin: Option<Skin>,
    pub(crate) parts: Option<PartData>,
    /// The grid step may not be finer than $2^{\mathit{min\_exponent}}\,\mathrm{m}$ (models joined
    /// crack-free).
    pub(crate) min_exponent: Option<i8>,
}

/// The hash of a mesh with geometry hash `geometry` and these sections.
fn sections_hash(geometry: Hash32, sections: &[SectionData]) -> Hash32 {
    let mut h = blake3::Hasher::new();
    h.update(&geometry.0);
    for s in sections {
        h.update(&(s.indices.start as u64).to_le_bytes());
        h.update(&(s.indices.end as u64).to_le_bytes());
        h.update(&[s.flags, s.subsurface.into()]);
        h.update(bytemuck::cast_slice(
            s.frame.as_ref().map_or(&[][..], |f| f.as_slice()),
        ));
        let f = s.maps.fingerprint();
        h.update(&(f.len() as u64).to_le_bytes());
        h.update(f.as_bytes());
    }
    Hash32(*h.finalize().as_bytes())
}

/// A mesh to cook: in memory, shared by the cooks of its far forms until one changes it, or read when its cook starts.
#[derive(Clone)]
pub(crate) enum MeshSource {
    Data(Arc<MeshData>),
    Lazy(LazyMesh),
}

type LoadMesh = dyn Fn(&Memo) -> Result<MeshData> + Send + Sync;

/// A mesh read when its cook starts.
#[derive(Clone)]
pub(crate) struct LazyMesh {
    /// Sections of the mesh `load` returns; the plan sets their maps.
    pub(crate) sections: Vec<SectionData>,
    pub(crate) triangles: u64,
    /// Vertices of the mesh `load` returns, besides the copies its tangents add.
    pub(crate) vertices: u64,
    /// Hash of everything `load` reads, besides the sections.
    pub(crate) source: Hash32,
    /// Reads the mesh; its sections are left empty.
    pub(crate) load: Arc<LoadMesh>,
}

impl MeshSource {
    pub(crate) fn sections(&self) -> &[SectionData] {
        match self {
            Self::Data(m) => &m.sections,
            Self::Lazy(l) => &l.sections,
        }
    }

    pub(crate) fn sections_mut(&mut self) -> &mut [SectionData] {
        match self {
            Self::Data(m) => &mut Arc::make_mut(m).sections,
            Self::Lazy(l) => &mut l.sections,
        }
    }

    pub(crate) fn hash(&self) -> Hash32 {
        match self {
            Self::Data(m) => m.hash(),
            Self::Lazy(l) => sections_hash(l.source, &l.sections),
        }
    }

    pub(crate) fn triangles(&self) -> u64 {
        match self {
            Self::Data(m) => m.triangles(),
            Self::Lazy(l) => l.triangles,
        }
    }

    pub(crate) fn vertices(&self) -> u64 {
        match self {
            Self::Data(m) => m.positions.len() as u64,
            Self::Lazy(l) => l.vertices,
        }
    }

    /// The mesh of a source read at import, as importers read every mesh that a skeleton moves
    /// or a joint carries.
    pub(crate) fn data(&self) -> &MeshData {
        match self {
            Self::Data(m) => m,
            Self::Lazy(_) => panic!("a mesh a skeleton moves is read at import"),
        }
    }

    /// The mesh, read now if it is lazy. A lazy mesh whose triangles no longer match its sections
    /// fails as changed.
    pub(crate) fn read(self, asset: &str, memo: &Memo) -> Result<MeshData> {
        let _z = crate::profile::zone!("mesh.load");
        match self {
            Self::Data(m) => Ok(Arc::unwrap_or_clone(m)),
            Self::Lazy(l) => {
                let mut m = (l.load)(memo)?;
                if m.triangles() != l.triangles {
                    return Err(Error::Mesh {
                        asset: asset.into(),
                        message: format!(
                            "{} triangles read, {} planned: the source changed",
                            m.triangles(),
                            l.triangles
                        ),
                    });
                }
                debug_assert_eq!(m.positions.len() as u64, l.vertices, "the plan's count");
                m.sections = l.sections;
                Ok(m)
            }
        }
    }
}

/// Per vertex: four skeleton joints and their unorm16 weights, summing to 65535.
#[derive(Clone)]
pub(crate) struct Skin {
    pub(crate) joints: Vec<[u8; 4]>,
    pub(crate) weights: Vec<[u16; 4]>,
}

/// Rigid parts from a per-vertex value.
#[derive(Clone)]
pub(crate) struct PartData {
    pub(crate) values: Vec<u16>,
    pub(crate) count: u16,
    pub(crate) by_section: bool,
    pub(crate) pivots: Pivots,
    /// `Part::joint` per value; the value itself without it.
    pub(crate) joints: Option<Vec<u16>>,
    /// Copies of source geometry the parts hold, as an instancer places them: what NVIDIA's
    /// foliage sample calls a plant's elements.
    pub(crate) elements: Option<MeshCopies>,
}

#[derive(Clone)]
pub(crate) enum Pivots {
    PerValue(Vec<[f32; 3]>),
    PerVertex(Vec<[f32; 3]>),
    Origin,
}

#[derive(Clone)]
pub(crate) struct SectionData {
    pub(crate) indices: Range<usize>,
    /// [`Section`] flags.
    pub(crate) flags: u8,
    /// The material scatters below the surface (not thin-walled, no transmission).
    pub(crate) subsurface: bool,
    pub(crate) maps: MapSpec,
    /// What the section's displacement passes through, where the importer baked into its
    /// vertices a transform that is not a turn.
    pub(crate) frame: Option<Frame>,
}

/// Whether material `m` binds a texture on uv set 1.
fn binds_uv1(m: &Material) -> bool {
    m.textures
        .iter()
        .any(|b| b.texture != AssetId::NONE && b.uv_set & 1 == 1)
}

/// Whether a mesh section drawn with material `m` reads uv set 1, for a texture or for the
/// tangent frame it reads.
pub(crate) fn reads_uv1(m: &Material) -> bool {
    let frame = reads_tangent(m) || m.tangent_map(slot::NORMAL);
    let coat = m.tangent_map(slot::COAT_NORMAL) || m.coat_anisotropy > 0.0;
    binds_uv1(m) || (frame && m.tangent_set() == 1) || (coat && m.coat_tangent_set() == 1)
}

/// Whether material `m` reads the tangent with or without a normal map.
pub(crate) fn reads_tangent(m: &Material) -> bool {
    let coat_map = m.tangent_map(slot::COAT_NORMAL);
    m.specular_anisotropy > 0.0 || m.coat_anisotropy > 0.0 || coat_map || m.surface != 0
}

/// [`Section`] flags of a section drawn with material `m`, whose back is `back` where it has
/// one of its own: the section emits where either side does.
pub(crate) fn section_flags(m: &Material, back: Option<&Material>) -> u8 {
    let mut flags = 0;
    if m.alpha_mode == Material::MASK {
        flags |= Section::ALPHA_TESTED;
    }
    if m.double_sided != 0 {
        flags |= Section::DOUBLE_SIDED;
    }
    if m.emits() || back.is_some_and(Material::emits) {
        flags |= Section::EMISSIVE;
    }
    if m.casts() {
        flags |= Section::CASTER;
    }
    if m.class() == SurfaceClass::Dielectric && m.thin_walled == 0 {
        flags |= Section::SOLID;
    }
    flags | m.class().flags()
}

impl SectionData {
    /// Whether the section's alpha-tested clusters take micromaps. Rays force micromaps to two
    /// states, where a micro-triangle is either skipped or a hit the traversal commits, so none
    /// of them could send a dielectric or presence candidate to the ray's handler. Those classes
    /// run the alpha test there.
    fn takes_micromaps(&self) -> bool {
        SurfaceClass::from_flags(self.flags) == Some(SurfaceClass::Opaque)
    }

    /// The most bytes the section's micromaps bake from for its opacity texture, whose units'
    /// mip 0 sizes are `sizes`, under `settings`: a byte per texel of each unit that fits the
    /// rasterizer, and as many again for the entries it keeps. The bake reads the tiles of a set
    /// the mesh's uvs reach, which are not known before it is read, and bakes when those all fit.
    pub(crate) fn micromap_bytes(&self, settings: &MeshSettings, sizes: &[[u32; 2]]) -> u64 {
        if settings.omm.is_none() || !self.takes_micromaps() {
            return 0;
        }
        sizes
            .iter()
            .filter(|&&[w, h]| w <= OmmAlpha::MAX_SIZE && h <= OmmAlpha::MAX_SIZE)
            .map(|&[w, h]| 2 * u64::from(w) * u64::from(h))
            .sum()
    }

    /// A section of `indices` drawn with material `m`, whose back is `back` where it has one
    /// of its own.
    pub(crate) fn new(
        indices: Range<usize>,
        m: &Material,
        back: Option<&Material>,
        maps: MapSpec,
    ) -> Self {
        Self {
            indices,
            flags: section_flags(m, back),
            subsurface: m.subsurface_weight > 0.0
                && m.thin_walled == 0
                && m.transmission_weight == 0.0,
            maps,
            frame: None,
        }
    }

    /// The least and most a height of 1 moves a vertex: its frame's least and largest singular
    /// values, or 1 without a frame.
    pub(crate) fn stretch(&self) -> [f32; 2] {
        frame_stretch(self.frame)
    }
}

/// The least and most a height of 1 moves a point through `frame`: its least and largest singular
/// values, or 1 without one.
pub(crate) fn frame_stretch(frame: Option<Frame>) -> [f32; 2] {
    frame.map_or([1.0; 2], |f| {
        let (least, most) = crate::skin::singular_values(frame_matrix(&f));
        [least as f32, most as f32]
    })
}

/// The bits of a [`Frame`], which key the sections that share one.
pub(crate) type FrameKey = [[u32; 3]; 3];

/// The key of `frame`.
pub(crate) fn frame_key(frame: Option<Frame>) -> Option<FrameKey> {
    frame.map(|f| f.map(|c| c.map(f32::to_bits)))
}

/// What the displacement of a mesh whose points `linear` takes to its vertices passes through:
/// `linear`'s symmetric stretch ([`crate::skin::left_stretch`]), none where `linear` is a turn or
/// collapses more than one axis. Its entries lie on a grid of $2^{-20}$ of the largest, so prims
/// that only rounding parts share one.
pub(crate) fn section_frame(linear: DMat3) -> Option<Frame> {
    let stretch = crate::skin::left_stretch(linear);
    let largest = crate::import::largest(stretch);
    if !stretch.is_finite() || largest == 0.0 {
        return None;
    }
    let step = 2f64.powi(largest.log2().floor() as i32 - 20);
    // Adding zero turns -0.0 into 0.0.
    let on_grid = stretch
        .to_cols_array()
        .map(|x| (x / step).round() * step + 0.0);
    let on_grid = DMat3::from_cols_array(&on_grid);
    (on_grid != DMat3::IDENTITY).then(|| on_grid.as_mat3().to_cols_array_2d())
}

/// A [`Frame`] as a matrix.
pub(crate) fn frame_matrix(f: &Frame) -> DMat3 {
    DMat3::from_cols_array_2d(&f.map(|c| c.map(f64::from)))
}

/// [`MeshInfo::frames`] or [`orr_pack::subd::SubdInfo::frames`] of sections with `frames`: one
/// per section, the identity where it has none, or none at all.
pub(crate) fn packed_frames(frames: impl IntoIterator<Item = Option<Frame>>) -> Vec<Frame> {
    let frames: Vec<Option<Frame>> = frames.into_iter().collect();
    if frames.iter().all(Option::is_none) {
        return Vec::new();
    }
    let identity = Mat3::IDENTITY.to_cols_array_2d();
    frames.into_iter().map(|f| f.unwrap_or(identity)).collect()
}

/// The cooked textures a section's clusters depend on.
#[derive(Clone, Debug, Default)]
pub(crate) struct MapSpec {
    pub(crate) opacity: OpacitySpec,
    pub(crate) displacement: Option<DisplacementSpec>,
    /// Along the surface's u and v, beside `displacement`.
    pub(crate) tangent_displacement: [Option<DisplacementSpec>; 2],
    pub(crate) normal: NormalSpec,
    pub(crate) emission: Option<EmissionSpec>,
    pub(crate) uv1: bool,
}

/// A cooked texture or tile set a material slot binds.
#[derive(Clone, Debug)]
pub(crate) struct MapTexture {
    pub(crate) unit: String,
    pub(crate) key: Hash32,
    /// What its texels are cooked from, naming no asset: a texture's content key
    /// ([`crate::texture::content_key`]), or a set's tiles' with their cells.
    pub(crate) content: Hash32,
    /// A set's tiles: each one's column and row, unit and key. Empty for a lone texture.
    pub(crate) tiles: Vec<(Cell, String, Hash32)>,
}

impl MapTexture {
    pub(crate) fn lone(unit: &str, key: Hash32, content: Hash32) -> Self {
        Self {
            unit: unit.to_string(),
            key,
            content,
            tiles: Vec::new(),
        }
    }

    /// Set `unit` of key `key` of `tiles`: each one's column and row, unit, key and content key.
    pub(crate) fn tiled(
        unit: &str,
        key: Hash32,
        tiles: impl IntoIterator<Item = (Cell, String, Hash32, Hash32)>,
    ) -> Self {
        let mut content = blake3::Hasher::new();
        let tiles = tiles
            .into_iter()
            .map(|(cell, unit, key, of)| {
                content.update(bytemuck::cast_slice(&cell));
                content.update(&of.0);
                (cell, unit, key)
            })
            .collect();
        Self {
            unit: unit.to_string(),
            key,
            content: Hash32(*content.finalize().as_bytes()),
            tiles,
        }
    }

    /// The units whose texels it reads.
    pub(crate) fn units(&self) -> impl Iterator<Item = &str> {
        let lone = self.tiles.is_empty().then_some(self.unit.as_str());
        lone.into_iter()
            .chain(self.tiles.iter().map(|t| t.1.as_str()))
    }
}

/// How a material slot reads a cooked texture: [`maps::Raster`]'s edge modes and uv transform,
/// and per channel what it reads past 0..1.
#[derive(Copy, Clone, Debug)]
pub(crate) struct MapRead {
    pub(crate) wrap: [Wrap; 2],
    pub(crate) uv: [f32; 6],
    pub(crate) outside: [f32; 4],
}

/// The cooked emission texture of a section whose material emits, how it reads and the uv set
/// it reads.
#[derive(Clone, Debug)]
pub(crate) struct EmissionSpec {
    pub(crate) texture: MapTexture,
    pub(crate) read: MapRead,
    pub(crate) uv_set: usize,
}

/// What a section's material reads the vertex tangent for.
#[derive(Clone, Debug, Default)]
pub(crate) enum NormalSpec {
    /// Nothing.
    #[default]
    None,
    /// Only to turn this cooked normal map, read on uv set `uv_set`. Tangents follow
    /// `frame_set`, a [`Material::tangent_set`].
    Texture {
        texture: MapTexture,
        read: MapRead,
        uv_set: usize,
        frame_set: usize,
    },
    /// More than a normal map the cook can read: anisotropy, a linked surface, or a normal
    /// map not cooked here.
    Tangent { frame_set: usize },
}

impl NormalSpec {
    /// What tangents follow, when the material reads them: a [`Material::tangent_set`].
    fn tangent_set(&self) -> Option<usize> {
        match self {
            Self::None => None,
            Self::Texture { frame_set, .. } | Self::Tangent { frame_set } => Some(*frame_set),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) enum OpacitySpec {
    /// Not alpha-tested.
    #[default]
    None,
    Constant(bool),
    /// This cooked opacity texture.
    Texture {
        texture: MapTexture,
        cutoff: f32,
        read: MapRead,
        uv_set: usize,
    },
    Unknown,
}

#[derive(Clone, Debug)]
pub(crate) struct DisplacementSpec {
    pub(crate) scale: f32,
    pub(crate) offset: f32,
    pub(crate) min: f32,
    pub(crate) max: f32,
    pub(crate) texture: Option<DisplacementTexture>,
}

/// The cooked displacement texture, and how and on which uv set it reads.
#[derive(Clone, Debug)]
pub(crate) struct DisplacementTexture {
    pub(crate) texture: MapTexture,
    pub(crate) read: MapRead,
    pub(crate) uv_set: usize,
}

impl MapSpec {
    /// The texture units the spec reads.
    pub(crate) fn units(&self) -> impl Iterator<Item = &str> {
        let opacity = match &self.opacity {
            OpacitySpec::Texture { texture, .. } => Some(texture),
            _ => None,
        };
        let displacement = self
            .displacement
            .as_ref()
            .and_then(|d| d.texture.as_ref().map(|t| &t.texture));
        let normal = match &self.normal {
            NormalSpec::Texture { texture, .. } => Some(texture),
            _ => None,
        };
        let tangents = self.tangent_displacement.iter().flatten();
        let tangents = tangents.filter_map(|d| d.texture.as_ref().map(|t| &t.texture));
        let emission = self.emission.as_ref().map(|e| &e.texture);
        let textures = opacity
            .into_iter()
            .chain(displacement)
            .chain(tangents)
            .chain(normal)
            .chain(emission);
        textures.flat_map(MapTexture::units)
    }

    /// Everything of the spec that shapes the cooked mesh: values and the content keys of the
    /// textures, which name no asset, so that meshes reading the same texels under other names
    /// fingerprint alike.
    fn fingerprint(&self) -> String {
        let opacity = match &self.opacity {
            OpacitySpec::Texture {
                texture,
                cutoff,
                read,
                uv_set,
            } => format!("texture {:?} {cutoff:?} {read:?} {uv_set}", texture.content),
            o => format!("{o:?}"),
        };
        let height = |d: &DisplacementSpec| {
            (
                [d.scale, d.offset, d.min, d.max],
                d.texture
                    .as_ref()
                    .map(|t| (t.texture.content, t.read, t.uv_set)),
            )
        };
        let displacement = self.displacement.as_ref().map(height);
        let tangents = self
            .tangent_displacement
            .each_ref()
            .map(|d| d.as_ref().map(height));
        let normal = match &self.normal {
            NormalSpec::Texture {
                texture,
                read,
                uv_set,
                frame_set,
            } => format!(
                "texture {:?} {read:?} {uv_set} {frame_set}",
                texture.content
            ),
            n => format!("{n:?}"),
        };
        let emission = self
            .emission
            .as_ref()
            .map(|e| (e.texture.content, e.read, e.uv_set));
        format!(
            "{opacity} {displacement:?} {tangents:?} {normal} {emission:?} {}",
            self.uv1
        )
    }
}

/// What a section's cluster build reads, resolved from its [`MapSpec`].
#[derive(Clone, Default)]
pub(crate) struct SectionMaps {
    pub(crate) opacity: Option<Opacity>,
    pub(crate) displacement: Option<Displacement>,
    /// Along the surface's u and v.
    pub(crate) tangent_displacement: [Option<Displacement>; 2],
    /// Mip 0 of the [`NormalSpec::Texture`] map, stored x and y.
    pub(crate) normal: Option<Map<[Raster; 2]>>,
    pub(crate) emission: Option<Emission>,
}

impl SectionMaps {
    /// Static displacement bakes this section into the geometry.
    fn bakes(&self) -> bool {
        self.displacement.as_ref().is_some_and(|d| d.map.is_some())
    }
}

/// How cooked pages are compressed: as the archive writer would, with this zstd level and
/// GDeflate codec.
#[derive(Clone, Copy)]
pub(crate) struct Compress<'a> {
    pub(crate) zstd_level: i32,
    pub(crate) gdeflate: Option<&'a dyn GDeflate>,
}

pub(crate) struct CookedMesh {
    pub(crate) info: MeshInfo,
    /// Page blobs, compressed, in [`MeshInfo::pages`] order; pinned pages are mount blobs.
    pub(crate) pages: Vec<EncodedBlob<'static>>,
    /// Node page blobs, in [`MeshInfo::node_pages`] order; the first is the top page.
    pub(crate) node_pages: Vec<Vec<u8>>,
    pub(crate) warnings: Vec<String>,
    /// The tangent check of a mesh with tangents.
    pub(crate) tangents: Option<TangentCheck>,
    /// The shape meshes its elements place, to be written beside it.
    pub(crate) shapes: Vec<Arc<CookedShape>>,
    /// The card sets its cards name ([`MeshInfo::card_sets`]), to be written beside it.
    pub(crate) card_sets: Vec<Arc<CookedCards>>,
    /// A shape mesh's level 0 vertices, which its placing mesh bounds its elements by.
    points: Vec<[f32; 3]>,
}

/// A shape mesh ([`MeshHeader::SHAPE`]) and its entry name, which hashes what it holds.
pub(crate) struct CookedShape {
    pub(crate) name: String,
    pub(crate) mesh: CookedMesh,
}

/// A card set ([`orr_pack::cards`]): its entry name, which hashes what it holds, and its blob 0.
pub(crate) struct CookedCards {
    pub(crate) name: String,
    pub(crate) blob: Vec<u8>,
}

impl CookedCards {
    pub(crate) fn new(blob: Vec<u8>) -> Self {
        Self {
            name: orr_pack::names::cards(&blake3::hash(&blob).to_hex()),
            blob,
        }
    }
}

/// A mesh as the cooks of it and of its far forms take it: its uv sets padded, its tangents
/// computed and its parts split.
pub(crate) struct Prepared {
    pub(crate) mesh: MeshData,
    /// How `mesh` splits.
    pub(crate) plan: copies::Plan,
    pub(crate) warnings: Vec<String>,
}

impl Prepared {
    /// `m` prepared for cooks with settings `s`; fails where it fails their [`check`].
    pub(crate) fn new(mut m: MeshData, s: &MeshSettings) -> std::result::Result<Self, String> {
        let warnings = m.pad_uv_sets();
        check(&m, s)?;
        m.compute_tangents();
        m.split_parts();
        Ok(Self {
            plan: copies::Plan::of(&m),
            mesh: m,
            warnings,
        })
    }
}

/// Cooks a mesh, dropping its vertex streams once the welded mesh holds them and its normal maps
/// once the tangent check has read them. With `stood_in` its model names one that stands in for a
/// copy whose run finds no room ([`orr_pack::model::ModelHeader::stand_in`]). A cards model of a
/// `family` takes the family's choice for it, by its index there.
#[expect(clippy::too_many_arguments, reason = "a mesh unit's inputs")]
pub(crate) fn cook(
    asset: &str,
    p: Arc<Prepared>,
    s: &MeshSettings,
    mut maps: Vec<SectionMaps>,
    form: Option<Form>,
    stood_in: bool,
    rig: Option<&Rig>,
    family: Option<(&Solve, usize)>,
    compress: Compress<'_>,
) -> Result<CookedMesh> {
    let _z = crate::profile::zone!("mesh.cook");
    let fail = |message: String| Error::Mesh {
        asset: asset.into(),
        message,
    };
    if let Some(form) = form {
        let far = {
            let _z = crate::profile::zone!("mesh.carded");
            let opacity: Vec<Option<&Opacity>> = maps.iter().map(|m| m.opacity.as_ref()).collect();
            foliage::far(&p, &opacity, form, s, rig, family).map_err(fail)?
        };
        drop(p);
        maps.push(SectionMaps::default());
        // One discrete level of what is already simplified.
        let s = MeshSettings {
            lod: LodMode::Discrete { errors: Vec::new() },
            foliage: None,
            ..s.clone()
        };
        let role = Role::Far {
            cards: far.cards,
            error: far.error,
            proxy: form == Form::Proxy,
            motion: far.motion,
        };
        return cook_built(asset, far.mesh, &s, maps, role, compress);
    }
    let motion = match &s.foliage {
        Some(f) => foliage::motion(&p, f, rig).map_err(fail)?,
        None => Motion::default(),
    };
    let instanced = if places(&p.mesh, &s.lod) {
        Instanced::new(&p.mesh, &p.plan)
    } else {
        None
    };
    let m = match Arc::try_unwrap(p) {
        Ok(p) => p.mesh,
        Err(p) => p.mesh.clone(),
    };
    let placing = instanced
        .map(|i| cook_shapes(asset, i, s, &maps, compress))
        .transpose()?;
    let role = Role::Source {
        motion,
        placing: placing.as_ref(),
        whole: !stood_in,
    };
    let mut cooked = cook_built(asset, m, s, maps, role, compress)?;
    if let Some(placing) = placing {
        cooked.shapes = placing.shapes.into_iter().map(|s| s.0).collect();
        for shape in &cooked.shapes {
            let w = shape.mesh.warnings.iter();
            cooked
                .warnings
                .extend(w.map(|w| format!("shape {}: {w}", shape.name)));
        }
    }
    Ok(cooked)
}

/// Whether a mesh cooked with levels `lod` traces and draws its copies of source geometry as
/// elements: a skinned copy moves with its own joints, and a DAG cut picks each copy's clusters on
/// their own.
pub(crate) fn places(m: &MeshData, lod: &LodMode) -> bool {
    matches!(lod, LodMode::Discrete { .. }) && m.skin.is_none()
}

/// What a discrete mesh's elements place ([`Instanced`]), once its shapes are cooked.
struct Placing {
    /// Per triangle, whether it is of a copy that places a shape.
    placed: Vec<bool>,
    /// Per element: its shape, its part key where its part moves, mesh space from the shape's and
    /// the scale of that.
    elements: Vec<(u32, Option<u32>, DAffine3, f64)>,
    /// Per shape: its mesh, and per section of it the section of this mesh it shows.
    shapes: Vec<(Arc<CookedShape>, Vec<u16>)>,
}

impl Placing {
    /// Per level of the shapes, the greatest error of theirs where the elements place them.
    fn errors(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for (shape, _, _, scale) in &self.elements {
            let levels = &self.shapes[*shape as usize].0.mesh.info.levels;
            out.resize(levels.len().max(out.len()), 0f32);
            for (out, level) in out.iter_mut().zip(levels) {
                *out = out.max(level.error * *scale as f32);
            }
        }
        out
    }

    /// Each element's shape's vertices where the element places them, mesh space.
    fn points(&self) -> impl Iterator<Item = DVec3> + '_ {
        self.elements.iter().flat_map(|(shape, _, placement, _)| {
            let points = &self.shapes[*shape as usize].0.mesh.points;
            points
                .iter()
                .map(|q| placement.transform_point3(DVec3::from(q.map(f64::from))))
        })
    }
}

/// Cooks the shapes of `instanced`, a discrete mesh's, as meshes of their own at the levels that
/// mesh's settings `s` ask for before its parts merge, their errors and grid shrunk by the scale
/// they are placed at ([`copies::Shape::scale_log2`]); their sections read the mesh's `maps`. One
/// that its family shares cooks in whichever model's cook takes it first.
fn cook_shapes(
    asset: &str,
    instanced: Instanced,
    s: &MeshSettings,
    maps: &[SectionMaps],
    compress: Compress<'_>,
) -> Result<Placing> {
    let _z = crate::profile::zone!("mesh.shapes");
    let LodMode::Discrete { errors } = &s.lod else {
        unreachable!("only a discrete mesh places shapes")
    };
    // Level `i` past 0 simplifies to `errors[i - 1]` and merges parts from `merge_level` on.
    let own = s.merge_level.map_or(errors.len(), |l| usize::from(l) - 1);
    let cook = |shape: Shape| -> Result<Arc<CookedShape>> {
        let scale = 2f32.powi(i32::from(shape.scale_log2));
        let settings = MeshSettings {
            lod: LodMode::Discrete {
                errors: errors[..own].iter().map(|e| e / scale).collect(),
            },
            position_step_log2: s.position_step_log2.saturating_sub(shape.scale_log2),
            merge_level: None,
            ..s.clone()
        };
        let maps = shape
            .sections
            .iter()
            .map(|&o| maps[usize::from(o)].clone())
            .collect();
        let mesh = cook_built(asset, shape.mesh, &settings, maps, Role::Shape, compress)?;
        let name = orr_pack::names::shape(&shape_hash(&mesh));
        Ok(Arc::new(CookedShape { name, mesh }))
    };
    let Instanced {
        placed,
        shapes,
        elements,
    } = instanced;
    let sections: Vec<Vec<u16>> = shapes.iter().map(|s| s.sections.clone()).collect();
    let sources: Vec<Arc<Source>> = shapes.iter().map(|s| Arc::clone(&s.source)).collect();
    // This thread holds what it takes, not the pool's: one of those that waits for a piece of a
    // shape's cook runs other cooks meanwhile, and could come to wait for a shape it holds.
    let taken: Vec<_> = sources
        .iter()
        .map(|s| s.shape.try_lock().ok().filter(|s| s.is_none()))
        .collect();
    let mine: Vec<bool> = taken.iter().map(Option::is_some).collect();
    let made: Vec<std::result::Result<Arc<CookedShape>, Shape>> = shapes
        .into_par_iter()
        .zip(mine)
        .map(|(shape, mine)| {
            if mine {
                cook(shape).map(Ok)
            } else {
                Ok(Err(shape))
            }
        })
        .collect::<Result<_>>()?;
    for (slot, made) in taken.into_iter().zip(&made) {
        if let (Some(mut slot), Ok(shape)) = (slot, made) {
            *slot = Some(Arc::clone(shape));
        }
    }
    // With none held, waiting for the shapes other cooks took cannot end in a ring.
    let shapes = (made.into_iter().zip(&sources).zip(sections))
        .map(|((made, source), sections)| {
            let shape = match made {
                Ok(shape) => shape,
                Err(shape) => {
                    let mut slot = source.shape.lock().expect("no shape's cook panicked");
                    match &*slot {
                        Some(shape) => Arc::clone(shape),
                        // The cook that took it failed.
                        None => Arc::clone(slot.insert(cook(shape)?)),
                    }
                }
            };
            Ok((shape, sections))
        })
        .collect::<Result<_>>()?;
    Ok(Placing {
        placed,
        elements,
        shapes,
    })
}

/// What names a shape mesh: a hash of its blob 0 and of every page it holds.
fn shape_hash(m: &CookedMesh) -> String {
    let mut h = blake3::Hasher::new();
    h.update(&m.info.to_bytes());
    for p in &m.pages {
        h.update(&p.key().0);
    }
    h.finalize().to_hex().to_string()
}

/// Cooks mesh `m`, whose last section holds the triangles of `cards` (by the card index its
/// vertices' uv set 0 holds), as one discrete level that stands in at `error` m: a far form made
/// elsewhere, such as an instance page's aggregate of its copies' proxies.
pub(crate) fn cook_cards(
    asset: &str,
    m: MeshData,
    cards: Cards,
    error: f32,
    compress: Compress<'_>,
) -> Result<CookedMesh> {
    let maps = (0..m.sections.len())
        .map(|_| SectionMaps::default())
        .collect();
    let s = MeshSettings {
        lod: LodMode::Discrete { errors: Vec::new() },
        ..MeshSettings::default()
    };
    let role = Role::Far {
        cards,
        error,
        proxy: false,
        motion: Motion::default(),
    };
    cook_built(asset, m, &s, maps, role, compress)
}

/// What [`cook_built`] makes of a mesh.
enum Role<'a> {
    /// The mesh a model shows close by, with the motion of its parts, what its elements place and
    /// whether a level holds them in its clusters for copies whose runs find no room.
    Source {
        motion: Motion,
        placing: Option<&'a Placing>,
        whole: bool,
    },
    /// A mesh elements place ([`MeshHeader::SHAPE`]).
    Shape,
    /// A form made elsewhere to stand in from afar at `error` m, whose last section holds the
    /// triangles of `cards`; a plant's three cards ([`MeshHeader::PROXY`]) where `proxy`.
    Far {
        cards: Cards,
        error: f32,
        proxy: bool,
        motion: Motion,
    },
}

fn cook_built(
    asset: &str,
    mut m: MeshData,
    s: &MeshSettings,
    mut maps: Vec<SectionMaps>,
    role: Role<'_>,
    compress: Compress<'_>,
) -> Result<CookedMesh> {
    let shape = matches!(role, Role::Shape);
    let (motion, placing, whole, far) = match role {
        Role::Source {
            motion,
            placing,
            whole,
        } => (motion, placing, whole, None),
        Role::Shape => (Motion::default(), None, false, None),
        Role::Far {
            cards,
            error,
            proxy,
            motion,
        } => (motion, None, false, Some((cards, error, proxy))),
    };
    let (far_cards, far_error, proxy) = match far {
        Some((cards, error, proxy)) => (Some(cards), Some(error), proxy),
        None => (None, None, false),
    };
    let mut warnings = Vec::new();
    let fail = |message: String| Error::Mesh {
        asset: asset.into(),
        message,
    };
    let (card_sets, placed_cards) = match far_cards {
        Some(c) if !c.placed.is_empty() => (c.sets, c.placed),
        _ => (Vec::new(), Vec::new()),
    };
    // A cluster names its card set in 16 bits.
    if card_sets.len() > 1 << 16 {
        return Err(fail(format!(
            "{} card sets; a mesh names at most 65536",
            card_sets.len()
        )));
    }
    let cards = (!placed_cards.is_empty()).then(|| FarCards {
        section: (m.sections.len() - 1) as u16,
        placed: &placed_cards,
    });
    // Baked displacement moves the geometry the derived tangents would follow.
    let bakes = s.displace_static.is_some() && maps.iter().any(SectionMaps::bakes);
    let tangent_check = match (&m.tangents, s.tangent_error_max) {
        (Some(t), Some(max)) if !bakes => {
            let b = referenced_bounds(&m.positions, &m.indices);
            let k = mesh_exponent(&b, s.position_step_log2, m.min_exponent);
            tangents::check(&m, t, &maps, max, Snap::new(k))
        }
        _ => TangentCheck::KEPT,
    };
    for sm in &mut maps {
        sm.normal = None;
    }
    let maps = maps.as_slice();
    let stretch_zone = crate::profile::zone!("mesh.stretch");
    let stretch: Vec<[f32; 2]> = m.sections.iter().map(SectionData::stretch).collect();
    drop(stretch_zone);
    let mut w = lod::Welded::new(&m, !tangent_check.derive);
    let min_exponent = m.min_exponent;
    let source_grid = Grid::new(&w.positions, s.position_step_log2, min_exponent);
    let placed = placing.map(|p| p.placed.as_slice());
    let mut parts = lod::Parts::new(&w, &m, &source_grid, placed).map_err(fail)?;
    let (skinned, stored_tangents) = (m.skin.is_some(), m.tangents.is_some());
    let sections = std::mem::take(&mut m.sections);
    {
        let _z = crate::profile::zone!("mesh.free");
        drop(m);
    }
    for (si, sec) in sections.iter().enumerate() {
        let tangents = maps[si].tangent_displacement.iter().flatten();
        for d in maps[si].displacement.iter().chain(tangents) {
            d.check_range()
                .map_err(|e| fail(format!("section {si}: {e}")))?;
            warnings.extend(lod::displacement_seams(&w, &source_grid, si, d));
        }
        if sec.subsurface {
            let n = lod::border_edges(&w, &source_grid, si);
            if n > 0 {
                warnings.push(format!(
                    "section {si}: subsurface material on {n} border edges; the subsurface walk leaks through them"
                ));
            }
        }
    }
    let mut baked = vec![false; sections.len()];
    let mut grid = match s.displace_static {
        Some(d) => {
            let frames: Vec<Option<DMat3>> = sections
                .iter()
                .map(|s| s.frame.as_ref().map(frame_matrix))
                .collect();
            baked = displace::bake(&mut w, &mut parts, maps, &frames, d);
            if baked.iter().any(|&b| b) {
                drop(source_grid);
                let mut grid = Grid::new(&w.positions, s.position_step_log2, min_exponent);
                let keep: Vec<bool> = sections
                    .iter()
                    .map(|sec| !dag::dilates(s, sec.flags))
                    .collect();
                displace::simplify(&mut w, &mut parts, &mut grid, &baked, &keep, d.target_error);
                grid
            } else {
                source_grid
            }
        }
        None => source_grid,
    };
    let bounds_zone = crate::profile::zone!("mesh.bounds");
    let mut bounds = Aabb::EMPTY;
    grid.floats.iter().for_each(|&p| bounds.extend(p));
    let placed = || placing.into_iter().flat_map(Placing::points);
    for p in placed() {
        bounds.min = std::array::from_fn(|a| bounds.min[a].min(f32_down(p[a])));
        bounds.max = std::array::from_fn(|a| bounds.max[a].max(f32_up(p[a])));
    }
    let mut sphere = meshopt::compute_sphere_bounds(
        meshopt::PositionDataAdapter {
            data: bytemuck::cast_slice(&grid.floats),
            position_count: grid.floats.len(),
            position_stride: 12,
            position_offset: 0,
        },
        None,
    );
    let center = DVec3::from(sphere.center.map(f64::from));
    for p in placed() {
        sphere.radius = sphere.radius.max(f32_up(p.distance(center)));
    }
    drop(bounds_zone);
    let closed: Vec<bool> = (0..sections.len())
        .into_par_iter()
        .map(|i| lod::closed(&w, &grid, i))
        .collect();
    let met = placing.map(|_| lod::copies_met(&w, &parts, &grid));
    if placing.is_some() && !whole && s.merge_level.is_none() {
        lod::drop_copies(&mut w, &mut parts);
    }
    let flags: Vec<u8> = sections.iter().map(|sec| sec.flags).collect();
    let kept = lod::foliage_kept(&w, &parts, s, &flags);
    // Only discrete levels read the float positions past here.
    let levels = match &s.lod {
        LodMode::Discrete { errors } => {
            let keep: Vec<bool> = sections
                .iter()
                .map(|sec| !dag::dilates(s, sec.flags))
                .collect();
            let levels = lod::levels(
                &mut w,
                &mut grid,
                &parts,
                s,
                errors,
                &keep,
                kept.as_deref(),
                met.as_deref(),
                &placing.map_or_default(Placing::errors),
                whole,
            );
            // They can hold one more than the settings name, which merges the elements.
            check_levels(levels.len()).map_err(fail)?;
            Some(levels)
        }
        LodMode::Dag => {
            grid.floats = Vec::new();
            None
        }
    };
    let mut omm_alpha = Vec::with_capacity(maps.len());
    for (si, (sm, sec)) in maps.iter().zip(&sections).enumerate() {
        let alpha = match (&s.omm, &sm.opacity) {
            (Some(_), Some(Opacity::Texture { map, cutoff, .. })) if sec.takes_micromaps() => {
                let a = map.try_map(|t| OmmRead::new(t, *cutoff));
                if a.is_none() {
                    let [w, h] = map
                        .each()
                        .fold([0, 0], |[w, h], t| [w.max(t.mip0.w), h.max(t.mip0.h)]);
                    warnings.push(format!(
                        "section {si}: opacity texture {w}x{h} is over {} texels a side; no \
                         micromaps",
                        OmmAlpha::MAX_SIZE
                    ));
                }
                a
            }
            _ => None,
        };
        omm_alpha.push(alpha);
    }

    let attributes = if w.tangents.is_some() {
        MeshHeader::TANGENT
    } else {
        0
    } | if skinned { MeshHeader::SKIN } else { 0 }
        | if w.uvs.len() > 1 { MeshHeader::UV1 } else { 0 }
        | if w.colors.is_some() {
            MeshHeader::COLOR
        } else {
            0
        }
        | if cards.is_some() {
            MeshHeader::CARDS
        } else {
            0
        }
        | if proxy { MeshHeader::PROXY } else { 0 }
        | if shape { MeshHeader::SHAPE } else { 0 };
    let cx = Ctx {
        w: &w,
        grid: &grid,
        parts: &parts,
        sections: &sections,
        maps,
        omm_alpha: &omm_alpha,
        baked: &baked,
        stretch: &stretch,
        kept: kept.as_deref(),
        cards,
        s,
        compress,
        deformation_bound: if skinned {
            f16_up(s.deformation_bound)
        } else {
            0
        },
        stride: orr_pack::mesh::attr_stride(attributes) as usize,
    };
    let mut built = match levels {
        Some(levels) => discrete(&cx, &levels, placing)?,
        None => dag::cook(&cx).map_err(fail)?,
    };

    built.info.header = MeshHeader {
        bounds,
        sphere: Sphere {
            center: sphere.center,
            radius: sphere.radius,
        },
        position_step_log2: s.position_step_log2,
        position_exponent: grid.k,
        clas_truncate_bits: grid.truncate_bits,
        attributes,
        max_vertices: sections
            .iter()
            .map(|sec| cx.max_vertices(sec.flags))
            .max()
            .unwrap_or(0),
        max_triangles: s.max_triangles,
        ..built.info.header
    };
    built.info.sections = sections
        .iter()
        .enumerate()
        .map(|(i, sec)| Section {
            material_slot: i as u16,
            flags: sec.flags | if closed[i] { Section::CLOSED } else { 0 },
            _pad: 0,
        })
        .collect();
    built.info.frames = packed_frames(sections.iter().map(|s| s.frame));
    if let Some(e) = far_error {
        built.info.levels[0].error = e;
    }
    built.info.motion_levels = motion.levels;
    built.info.joint_motion = motion.joints;
    built.info.survivors = motion.survivors;
    built.info.header.still_arc = motion.still_arc;
    built.info.joints = motion.rest;
    built.info.header.deepest_joint = motion.deepest;
    built.info.header.aggregate_reach = motion.aggregate_reach;
    let mut cooked_cards = Vec::with_capacity(card_sets.len());
    for set in card_sets {
        built.info.card_sets.push(CardSetRef {
            set: AssetId::from_name(&set.cards.name),
            sections: Span {
                first: built.info.card_sections.len() as u32,
                count: set.sections.len() as u32,
            },
            _pad: [0; 2],
        });
        (built.info.card_sections).extend(set.sections.iter().map(|&s| u32::from(s)));
        cooked_cards.push(set.cards);
    }
    let h = &mut built.info.header;
    for (i, sec) in built.info.sections.iter().enumerate() {
        let bit = section_bit(i);
        match sec.class().expect("sections take one class") {
            SurfaceClass::Opaque => h.opaque_sections |= bit,
            _ => h.layer_sections |= bit,
        }
    }
    sets::build(&mut built.info, &sections, &built.clusters);
    let points = if shape {
        std::mem::take(&mut grid.floats)
    } else {
        Vec::new()
    };
    let _free = crate::profile::zone!("mesh.free");
    drop((built.clusters, w, parts, grid, omm_alpha));
    Ok(CookedMesh {
        info: built.info,
        pages: built.pages,
        node_pages: built.node_pages,
        warnings,
        tangents: stored_tangents.then_some(tangent_check),
        shapes: Vec::new(),
        card_sets: cooked_cards,
        points,
    })
}

/// What both LOD modes leave for [`cook`] to finish: the info without its header's mesh
/// facts and sections.
struct Built {
    info: MeshInfo,
    pages: Vec<EncodedBlob<'static>>,
    node_pages: Vec<Vec<u8>>,
    /// What the sets read of every cluster, in mesh cluster order.
    clusters: Vec<sets::SetCluster>,
}

/// What every cluster of a mesh is built from.
struct Ctx<'a> {
    w: &'a lod::Welded,
    grid: &'a Grid,
    parts: &'a lod::Parts,
    sections: &'a [SectionData],
    maps: &'a [SectionMaps],
    omm_alpha: &'a [Option<Map<OmmRead<'a>>>],
    /// Sections whose displacement is in their geometry: no displacement bounds.
    baked: &'a [bool],
    /// Per section, the least and most a height of 1 moves a vertex ([`SectionData::stretch`]).
    stretch: &'a [[f32; 2]],
    /// Per welded vertex, whether foliage simplification keeps it ([`lod::foliage_kept`]).
    kept: Option<&'a [bool]>,
    /// A far form's cards.
    cards: Option<FarCards<'a>>,
    s: &'a MeshSettings,
    compress: Compress<'a>,
    deformation_bound: u16,
    stride: usize,
}

/// The cards of a far form: the section of their triangles, and each triangle's card by the
/// index its vertices' uv set 0 holds.
struct FarCards<'a> {
    section: u16,
    placed: &'a [PlacedCard],
}

impl FarCards<'_> {
    /// The card triangles `indices` (welded vertices, three of their own each) in clusters of at
    /// most `max_triangles` triangles and of one card set, set by set and otherwise in order:
    /// each cluster's vertices and its local corners, the vertices in each card's corner order so
    /// that the page keeps the corners where its micromap and frame count from them.
    fn clusters(
        &self,
        w: &lod::Welded,
        indices: &[u32],
        max_triangles: usize,
    ) -> Vec<(Vec<u32>, Vec<u8>)> {
        let set = |t: &[u32; 3]| self.placed[w.uvs[0][t[0] as usize][0] as usize].set;
        let mut tris = indices.as_chunks::<3>().0.to_vec();
        tris.sort_by_key(set);
        let mut out: Vec<(Vec<u32>, Vec<u8>)> = Vec::new();
        let mut open = None;
        for t in &tris {
            let full = out
                .last()
                .is_none_or(|(_, tris)| tris.len() / 3 == max_triangles || open != Some(set(t)));
            if full {
                out.push((Vec::new(), Vec::new()));
                open = Some(set(t));
            }
            let (verts, tris) = out.last_mut().expect("a cluster is open");
            // A triangle's winding is its card's corner order, which it may start anywhere in.
            let first = (0..3)
                .find(|&k| w.uvs[0][t[k] as usize][1] == 0.0)
                .expect("a card triangle has the card's corner 0");
            let at = verts.len() as u8;
            verts.extend((0..3).map(|k| t[(first + k) % 3]));
            tris.extend([at, at + 1, at + 2]);
        }
        out
    }
}

/// Whether a section with `flags` is foliage: alpha-tested or double-sided, and not a
/// dielectric.
pub(crate) fn foliage(flags: u8) -> bool {
    let dielectric = SurfaceClass::from_flags(flags) == Some(SurfaceClass::Dielectric);
    flags & (Section::ALPHA_TESTED | Section::DOUBLE_SIDED) != 0 && !dielectric
}

impl Ctx<'_> {
    fn max_vertices(&self, flags: u8) -> u16 {
        if foliage(flags) {
            self.s.max_vertices_foliage
        } else {
            self.s.max_vertices
        }
    }

    /// A cluster of section `section` and part `part` over vertices `v`, with cluster-local
    /// corners `tris`. Its errors and spheres are the caller's to set.
    fn cluster(
        &self,
        section: u16,
        part: u16,
        merged: bool,
        v: ClusterVertices<'_>,
        mut tris: Vec<u8>,
    ) -> ClusterData {
        let _z = crate::profile::zone!("mesh.cluster");
        let w = self.w;
        let n = v.shading.len();
        let cards = self.cards.as_ref().filter(|c| c.section == section);
        let mut order = IDENTITY;
        // Card clusters keep their corners in card order (FarCards::clusters).
        if cards.is_none() {
            meshopt::optimize_meshlet_level(&mut order[..n], &mut tris, 3);
        }
        let (mut by_order, mut placing_by_order, mut cells_by_order) = (
            [0; MAX_CLUSTER_VERTICES],
            [0; MAX_CLUSTER_VERTICES],
            [[0; 3]; MAX_CLUSTER_VERTICES],
        );
        let mut normals_by_order = [[0.0; 3]; MAX_CLUSTER_VERTICES];
        let mut uvs_by_order = [[[0.0; 2]; 2]; MAX_CLUSTER_VERTICES];
        for (k, &i) in order[..n].iter().enumerate() {
            by_order[k] = v.shading[i as usize];
            cells_by_order[k] = v.cells[i as usize];
            normals_by_order[k] = v
                .normals
                .get(i as usize)
                .copied()
                .unwrap_or(w.normals[by_order[k] as usize]);
            uvs_by_order[k] = v
                .uvs
                .get(i as usize)
                .copied()
                .unwrap_or_else(|| lod::uvs_of(w, by_order[k]));
            if !v.placing.is_empty() {
                placing_by_order[k] = v.placing[i as usize];
            }
        }
        // A card's vertex names its card and corner; the page stores the card's own uvs.
        let card_of = |v: u32| w.uvs[0][v as usize].map(|x| x as u32);
        if let Some(cards) = cards {
            for (u, &v) in uvs_by_order[..n].iter_mut().zip(&by_order[..n]) {
                let [id, corner] = card_of(v);
                *u = [cards.placed[id as usize].uvs[corner as usize]; 2];
            }
        }
        let (normals, vertex_uvs) = (&normals_by_order[..n], &uvs_by_order[..n]);
        let placing = &placing_by_order[..v.placing.len()];
        let (verts, cells) = (&by_order[..n], &cells_by_order[..n]);
        let sec = &self.sections[usize::from(section)];
        let section_maps = &self.maps[usize::from(section)];
        let mut uv = [ClusterUvs::ZERO; 2];
        for (set, r) in uv.iter_mut().enumerate().take(w.uvs.len()) {
            *r = ClusterUvs::new(vertex_uvs.iter().map(|u| u[set]));
        }
        let uv = &uv[..w.uvs.len()];
        // The uvs of set `set` as the page stores them, per cluster vertex.
        let stored = |set: usize| {
            let mut out = [[0.0f32; 2]; MAX_CLUSTER_VERTICES];
            for (o, u) in out.iter_mut().zip(vertex_uvs) {
                *o = uv[set].stored(u[set]);
            }
            out
        };
        let uvs = stored(
            section_maps
                .opacity
                .as_ref()
                .map_or_default(Opacity::uv_set),
        );
        let opaque = {
            let _z = crate::profile::zone!("mesh.cluster.opaque");
            partition_opaque(&uvs[..n], &mut tris, section_maps.opacity.as_ref())
        };
        let flat = if sec.flags & Section::CASTER != 0 {
            let _z = crate::profile::zone!("mesh.cluster.flat");
            partition_flat(
                w,
                self.grid,
                verts,
                normals,
                cells,
                &mut tris[..3 * usize::from(opaque)],
            )
        } else {
            0
        };
        stored_corner_order(&mut tris);
        // Each card triangle names its card in the cluster's set, its corners still in card order.
        let card_set = cards.map(|cards| {
            let card = |v: u8| card_of(verts[usize::from(v)]);
            let placed = |t: &[u8; 3]| cards.placed[card(t[0])[0] as usize];
            let tris = tris.as_chunks::<3>().0;
            let set = placed(&tris[0]).set;
            debug_assert!(tris.iter().all(|t| {
                let id = card(t[0])[0];
                t.iter()
                    .enumerate()
                    .all(|(k, &v)| card(v) == [id, k as u32])
                    && placed(t).set == set
            }));
            let omm = ClusterOmm::cards(tris.iter().map(|t| placed(t).card));
            (set, omm)
        });
        let ordered = ClusterVertices {
            shading: verts,
            normals,
            uvs: vertex_uvs,
            placing,
            cells,
        };
        let mut c = build_cluster(w, self.grid, ordered, tris, sec.flags, uv);
        if sec.flags & (Section::EMISSIVE | Section::CASTER) != 0 {
            let _z = if section_maps.emission.is_some() {
                crate::profile::zone!("mesh.cluster.emission")
            } else {
                crate::profile::zone!("mesh.cluster.bounds")
            };
            let step = self.grid.step();
            let mut positions = [DVec3::ZERO; MAX_CLUSTER_VERTICES];
            for (p, g) in positions.iter_mut().zip(cells) {
                *p = DVec3::from(g.map(|v| f64::from(v) * step));
            }
            let mut emission_uvs = [[0.0f32; 2]; MAX_CLUSTER_VERTICES];
            let emission = section_maps.emission.as_ref().map(|e| {
                for (o, u) in emission_uvs.iter_mut().zip(vertex_uvs) {
                    *o = u[e.uv_set];
                }
                (e, &emission_uvs[..n])
            });
            c.bounds = Some(sets::ClusterBounds::new(
                &positions[..n],
                c.tris.as_chunks::<3>().0,
                emission,
            ));
        }
        c.record.flat_triangles = flat;
        if self.s.omm.is_some() && section_maps.opacity.is_some() && sec.takes_micromaps() {
            c.uvs = uvs[..n].to_vec();
        }
        c.record.section = section;
        c.record.part = part;
        let frame = sec.maps.normal.tangent_set().unwrap_or(0) as u8;
        c.record.flags |= frame << Cluster::TANGENT_SET_SHIFT;
        c.record.alpha_first = opaque;
        if let Some((set, omm)) = card_set {
            c.record.alpha_first = 0;
            c.record.flags |= Cluster::CARDS;
            c.record.card_set = set as u16;
            c.omm = Some(omm);
        }
        if merged {
            c.record.flags |= Cluster::MERGED;
        }
        if self.parts.animated[usize::from(part)] && !merged {
            c.record.flags |= Cluster::ANIMATED_PART;
        } else {
            c.record.deformation_bound = self.deformation_bound;
        }
        if let Some(d) = &section_maps.displacement
            && !self.baked[usize::from(section)]
        {
            // Stored uvs, which the runtime reads: their rounding can cross a tile's edge.
            let bounds = |d: &Displacement| {
                let stored = stored(d.uv_set);
                let at = |i: u8| stored[usize::from(i)];
                d.bounds(c.tris.as_chunks::<3>().0.iter().map(|t| t.map(at)))
            };
            let [lo, hi] = bounds(d);
            // A move across the surface is no longer than these, in any direction.
            let across: f32 = section_maps
                .tangent_displacement
                .iter()
                .flatten()
                .map(|d| {
                    let [lo, hi] = bounds(d);
                    lo.abs().max(hi.abs())
                })
                .sum();
            // A move across is `t h / |V⁻¹ t|`, at most the frame's largest stretch of `h`.
            let [least, most] = self.stretch[usize::from(section)];
            let across = across * most;
            c.record.displacement_min = f16_down((lo * least).min(lo * most) - across);
            c.record.displacement_max = f16_up((hi * least).max(hi * most) + across);
        }
        c
    }

    /// Micromaps of an alpha-tested cluster from its stored uvs, at most `bytes_max`. A
    /// smaller cap than the one that made `c`'s micromaps never takes a higher level, so
    /// measuring starts at their level.
    fn omm(&self, c: &ClusterData, bytes_max: u32) -> Option<ClusterOmm> {
        let o = self.s.omm.as_ref()?;
        let section = usize::from(c.record.section);
        if !self.sections[section].takes_micromaps() {
            return None;
        }
        let opacity = self.maps[section].opacity.as_ref()?;
        let alpha = &c.tris.as_chunks::<3>().0[usize::from(c.record.alpha_first)..];
        let s = OmmSettings {
            cluster_bytes_max: bytes_max,
            max_level: c.omm.as_ref().map_or(o.max_level, |m| m.max_level),
            ..o.clone()
        };
        omm::cluster_omm(opacity, self.omm_alpha[section].as_ref(), &c.uvs, alpha, &s)
    }

    fn omm_all(&self, clusters: Vec<&mut ClusterData>) {
        if let Some(o) = &self.s.omm {
            let _z = crate::profile::zone!("omm");
            clusters
                .into_par_iter()
                .filter(|c| c.record.flags & Cluster::CARDS == 0)
                .for_each(|c| {
                    c.omm = self.omm(c, o.cluster_bytes_max);
                });
        }
    }
}

/// Discrete levels: pages of whole clusters of one level, coarsest level first, and the elements
/// of `placing`.
fn discrete(
    cx: &Ctx<'_>,
    levels: &[lod::LevelGeometry],
    placing: Option<&Placing>,
) -> Result<Built> {
    let level_count = levels.len();
    let copies = cx.parts.copies;
    let part_count = copies.map_or(cx.parts.table.len(), usize::from);
    let adapter = VertexDataAdapter::new(bytemuck::cast_slice(&cx.grid.floats), 12, 0)
        .expect("positions are 12-byte vertices");
    let mut by_level: Vec<Vec<ClusterData>> = Vec::with_capacity(level_count);
    for (li, level) in levels.iter().enumerate() {
        let parent_error = levels.get(li + 1).map_or(f32::INFINITY, |l| l.error);
        let mut clusters = Vec::new();
        for piece in &level.pieces {
            // The copies that place shapes stand in their elements until parts merge.
            if Some(piece.part) == copies {
                continue;
            }
            let sec = &cx.sections[usize::from(piece.section)];
            let maxt = usize::from(cx.s.max_triangles);
            if let Some(set) = cx.cards.as_ref().filter(|c| c.section == piece.section) {
                for (verts, tris) in set.clusters(cx.w, &piece.indices, cx.s.cluster_cards()) {
                    let cells: Vec<[i32; 3]> =
                        verts.iter().map(|&v| cx.grid.cells[v as usize]).collect();
                    let v = ClusterVertices {
                        shading: &verts,
                        normals: &[],
                        uvs: &[],
                        placing: &[],
                        cells: &cells,
                    };
                    let mut c = cx.cluster(piece.section, piece.part, piece.merged, v, tris);
                    c.record.self_error = level.error;
                    c.record.parent_error = parent_error;
                    clusters.push(c);
                }
                continue;
            }
            let ml = meshopt::build_meshlets_spatial(
                &piece.indices,
                &adapter,
                usize::from(cx.max_vertices(sec.flags)),
                maxt / 4,
                maxt,
                0.5,
            );
            for r in &ml.meshlets {
                let (vo, vc) = (r.vertex_offset as usize, r.vertex_count as usize);
                let (to, tc) = (r.triangle_offset as usize, r.triangle_count as usize);
                let verts = &ml.vertices[vo..vo + vc];
                let cells: Vec<[i32; 3]> =
                    verts.iter().map(|&v| cx.grid.cells[v as usize]).collect();
                let tris = ml.triangles[to..to + tc * 3].to_vec();
                let v = ClusterVertices {
                    shading: verts,
                    normals: &[],
                    uvs: &[],
                    placing: &[],
                    cells: &cells,
                };
                let mut c = cx.cluster(piece.section, piece.part, piece.merged, v, tris);
                c.record.self_error = level.error;
                c.record.parent_error = parent_error;
                clusters.push(c);
            }
        }
        by_level.push(clusters);
    }
    cx.omm_all(by_level.iter_mut().flatten().collect());
    by_level
        .iter_mut()
        .flatten()
        .for_each(|c| c.uvs = Vec::new());
    thickness::assign(
        by_level.iter_mut().flatten().collect(),
        cx.grid,
        cx.sections,
    );

    // Pages, coarsest level first; mesh cluster indices count in page order.
    let mut pages = Vec::new();
    let mut page_info = Vec::new();
    let mut level_spans = vec![Span::default(); level_count];
    let mut part_level_spans = vec![Span::default(); part_count * level_count];
    let mut parts = cx.parts.table[..part_count].to_vec();
    let mut projections = Projections::default();
    let mut set_clusters = Vec::new();
    let mut next = 0u32;
    let mut pinned_pages = 0;
    for li in (0..level_count).rev() {
        let clusters = &by_level[li];
        level_spans[li] = Span {
            first: next,
            count: clusters.len() as u32,
        };
        for p in 0..part_count {
            part_level_spans[p * level_count + li].first = next;
        }
        set_clusters.extend(clusters.iter().map(|c| c.set_cluster(0, -1)));
        for (i, c) in clusters.iter().enumerate() {
            let p = usize::from(c.record.part);
            c.add_to(&mut parts, cx.grid, &mut projections);
            let span = &mut part_level_spans[p * level_count + li];
            if span.count == 0 {
                span.first = next + i as u32;
            }
            span.count += 1;
        }
        let paged = paginate(clusters, cx.stride);
        // The coarsest level's pages are pinned.
        let pinned = li + 1 == level_count;
        let stored = paged
            .par_iter()
            .map(|(bytes, ..)| store_page(bytes, pinned, cx.compress))
            .collect::<Result<Vec<_>>>()?;
        for ((bytes, n, [tri_count, vertex_count]), stored) in paged.into_iter().zip(stored) {
            page_info.push(PageInfo {
                blob: pages.len() as u32 + 1,
                resident_len: bytes.len() as u32,
                tri_count,
                vertex_count,
                cluster_count: n as u16,
                _pad: 0,
                deps: Span::default(),
            });
            pages.push(stored);
        }
        if li + 1 == level_count {
            pinned_pages = pages.len() as u32;
        }
        next += clusters.len() as u32;
    }
    for p in placing.into_iter().flat_map(Placing::points) {
        projections.add_point(p / cx.grid.step());
    }
    let merge_level = levels
        .iter()
        .position(|l| l.pieces.iter().any(|p| p.merged))
        .map_or(MeshHeader::NO_MERGE_LEVEL, |l| l as u8);
    let selectable_levels = levels.iter().filter(|l| l.selectable).count() as u8;
    let elements = placing.map_or_default(|p| {
        p.elements
            .iter()
            .map(|(shape, part, placement, scale)| Element {
                placement: AffineRows::from(placement.as_affine3()),
                shape: *shape,
                part: part.unwrap_or(Element::BODY),
                scale: *scale as f32,
                _pad: 0,
            })
            .collect()
    });
    let mut shape_sections = Vec::new();
    let mut shapes = Vec::new();
    for (shape, sections) in placing.map_or_default(|p| &p.shapes[..]) {
        shapes.push(ShapeRef {
            mesh: AssetId::from_name(&shape.name),
            sections: Span {
                first: shape_sections.len() as u32,
                count: sections.len() as u32,
            },
            _pad: [0; 2],
        });
        shape_sections.extend(sections.iter().map(|&s| u32::from(s)));
    }
    let info = MeshInfo {
        header: MeshHeader {
            projections: projections.finish(cx.grid.step()),
            merge_level,
            selectable_levels,
            merge_error: f32::INFINITY,
            pinned_pages,
            ..bytemuck::Zeroable::zeroed()
        },
        sections: Vec::new(),
        parts,
        part_levels: part_level_spans
            .into_iter()
            .map(|clusters| PartLevel { clusters })
            .collect(),
        levels: levels
            .iter()
            .zip(level_spans)
            .map(|(l, clusters)| Level {
                error: l.error,
                clusters,
            })
            .collect(),
        nodes: Vec::new(),
        groups: Vec::new(),
        node_pages: Vec::new(),
        roots: Vec::new(),
        pages: page_info,
        page_deps: Vec::new(),
        cut_rows: Vec::new(),
        fine_keys: Vec::new(),
        emissive: ClusterSets::default(),
        casters: ClusterSets::default(),
        frames: Vec::new(),
        motion_levels: Vec::new(),
        joint_motion: Vec::new(),
        survivors: Vec::new(),
        joints: Vec::new(),
        shapes,
        shape_sections,
        card_sets: Vec::new(),
        card_sections: Vec::new(),
        elements,
    };
    Ok(Built {
        info,
        pages,
        node_pages: Vec::new(),
        clusters: set_clusters,
    })
}

/// The stored form of a resident page, checked to decode to the same bytes (micromaps
/// follow the stored corner order), compressed as a blob, in the mount section when
/// `pinned`.
fn store_page(bytes: &[u8], pinned: bool, compress: Compress<'_>) -> Result<EncodedBlob<'static>> {
    let stored = {
        let _z = crate::profile::zone!("page.encode");
        orr_pack::mesh::encode_page(bytes)?
    };
    {
        let _z = crate::profile::zone!("page.verify");
        let mut decoded = vec![0; bytes.len()];
        orr_pack::mesh::decode_page(&stored, &mut decoded)?;
        assert!(decoded == bytes, "a cooked page decodes to itself");
    }
    let _z = crate::profile::zone!("page.compress");
    Ok(EncodedBlob::owned(
        stored,
        pinned,
        compress.zstd_level,
        compress.gdeflate,
    )?)
}

/// Fails where a mesh of `levels` discrete levels would number one [`MeshHeader::NO_MERGE_LEVEL`].
fn check_levels(levels: usize) -> Result<(), String> {
    let most = usize::from(MeshHeader::NO_MERGE_LEVEL);
    if levels > most {
        return Err(format!("{levels} levels; at most {most}"));
    }
    Ok(())
}

pub(crate) fn check(m: &MeshData, s: &MeshSettings) -> Result<(), String> {
    let n = m.positions.len();
    if s.max_triangles == 0 || s.max_triangles > 128 || !s.max_triangles.is_multiple_of(16) {
        return Err(format!(
            "max_triangles {} is not a multiple of 16 up to 128",
            s.max_triangles
        ));
    }
    for v in [s.max_vertices, s.max_vertices_foliage] {
        if !(3..=256).contains(&v) {
            return Err(format!("cluster vertex limit {v} is outside 3..=256"));
        }
    }
    if !(1..=2).contains(&m.uvs.len()) {
        return Err(format!("{} uv sets; meshes carry one or two", m.uvs.len()));
    }
    if let LodMode::Discrete { errors } = &s.lod {
        check_levels(errors.len() + 1)?;
        if errors.iter().any(|e| !(e.is_finite() && *e > 0.0)) || !errors.is_sorted() {
            return Err(format!(
                "level errors {errors:?} are not positive, finite and ascending"
            ));
        }
        if let Some(l) = s.merge_level
            && (l == 0 || usize::from(l) > errors.len())
        {
            return Err(format!(
                "merge_level {l} is not a level after the first of {}",
                errors.len() + 1
            ));
        }
    }
    if let Some(t) = s.tangent_error_max
        && !(t.is_finite() && t >= 0.0)
    {
        return Err(format!(
            "tangent_error_max {t} deg is not finite and non-negative"
        ));
    }
    if let Some(e) = s.merge_error
        && !(e.is_finite() && e > 0.0)
    {
        return Err(format!("merge_error {e} m is not positive and finite"));
    }
    if let Some(f) = &s.foliage {
        f.check()?;
    }
    if let Some(d) = &s.displace_static
        && !(d.max_edge.is_finite()
            && d.max_edge > 0.0
            && d.target_error.is_finite()
            && d.target_error >= 0.0)
    {
        return Err(format!(
            "displace_static max_edge {} m and target_error {} m are not a positive edge and an error",
            d.max_edge, d.target_error
        ));
    }
    if m.normals.len() != n
        || m.uvs.iter().any(|u| u.len() != n)
        || m.tangents.as_ref().is_some_and(|t| t.len() != n)
        || m.colors.as_ref().is_some_and(|c| c.len() != n)
        || m.skin
            .as_ref()
            .is_some_and(|k| k.joints.len() != n || k.weights.len() != n)
        || m.parts.as_ref().is_some_and(|p| {
            p.values.len() != n
                || matches!(&p.pivots, Pivots::PerVertex(v) if v.len() != n)
                || p.elements.as_ref().is_some_and(|e| e.of.len() != n)
        })
    {
        return Err("vertex attribute counts differ".into());
    }
    if let Some(e) = m.parts.as_ref().and_then(|p| p.elements.as_ref()) {
        let copies = e.sources.len();
        if e.placements.len() != copies
            || e.of
                .iter()
                .any(|&c| c != MeshCopies::NONE && c as usize >= copies)
        {
            return Err(format!("mesh copies name copies past their {copies}"));
        }
        if !e.placements.iter().all(DAffine3::is_finite) {
            return Err("non-finite copy placement".into());
        }
    }
    if let Some(o) = &s.omm {
        o.check()?;
    }
    if !(0.0..=65504.0).contains(&s.deformation_bound) {
        return Err(format!(
            "deformation_bound {} m is outside 0..=65504",
            s.deformation_bound
        ));
    }
    if m.sections.is_empty() || m.sections.len() > MAX_SECTIONS {
        return Err(format!(
            "{} sections, expected 1 to {MAX_SECTIONS}: a cluster names its section in a u16",
            m.sections.len()
        ));
    }
    for sec in &m.sections {
        let r = &sec.indices;
        if r.start > r.end || r.end > m.indices.len() || !r.iter().len().is_multiple_of(3) {
            return Err("section index range".into());
        }
    }
    if let Some(&i) = m.indices.iter().find(|&&i| i as usize >= n) {
        return Err(format!("index {i} past {n} vertices"));
    }
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
    if !m.positions.iter().all(|p| finite(p))
        || !m.normals.iter().all(|p| finite(p))
        || !m.uvs.iter().flatten().all(|p| finite(p))
        || !m.tangents.iter().flatten().all(|p| finite(p))
        || !m.colors.iter().flatten().all(|p| finite(p))
        || !m
            .sections
            .iter()
            .flat_map(|s| s.frame.iter().flatten())
            .all(|c| finite(c))
    {
        return Err("non-finite vertex attribute".into());
    }
    if !m
        .colors
        .iter()
        .flatten()
        .flatten()
        .all(|&x| stream_holds(x))
    {
        return Err("a vertex color past what the stream's half floats hold".into());
    }
    Ok(())
}

/// Stable partition of a cluster's triangles over its stored vertex uvs: opaque ones first.
/// Returns their count.
fn partition_opaque(uvs: &[[f32; 2]], tris: &mut [u8], opacity: Option<&Opacity>) -> u8 {
    let n = tris.len() / 3;
    let Some(opacity) = opacity else {
        return n as u8;
    };
    let mut opaque = [false; MAX_CLUSTER_CORNERS / 3];
    for (o, t) in opaque.iter_mut().zip(tris.as_chunks::<3>().0) {
        *o = opacity.opaque(t.map(|i| uvs[usize::from(i)]));
    }
    stable_partition(tris, &opaque[..n])
}

/// Moves the triangles marked in `first` ahead of the rest, each side in order; returns how
/// many are marked.
fn stable_partition(tris: &mut [u8], first: &[bool]) -> u8 {
    let mut out = [0u8; MAX_CLUSTER_CORNERS];
    let mut k = 0;
    for pass in [true, false] {
        for (t, _) in tris
            .as_chunks::<3>()
            .0
            .iter()
            .zip(first)
            .filter(|(_, f)| **f == pass)
        {
            out[k..k + 3].copy_from_slice(t);
            k += 3;
        }
    }
    tris.copy_from_slice(&out[..tris.len()]);
    first.iter().filter(|&&f| f).count() as u8
}

/// Stable partition of a cluster's triangles: those whose vertex normals all lie within
/// [`FLAT_NORMAL`] of the face normal first. Returns their count. A corner at `cells` off its
/// welded grid position, moved by border dilation, has no welded face to compare with. Vertex
/// `k`'s normal is `normals[k]`.
fn partition_flat(
    w: &lod::Welded,
    grid: &Grid,
    verts: &[u32],
    normals: &[[f32; 3]],
    cells: &[[i32; 3]],
    tris: &mut [u8],
) -> u8 {
    // Per cluster vertex: whether it sits at its welded grid position, its welded position
    // and its unit normal.
    let mut welded = [false; MAX_CLUSTER_VERTICES];
    let (mut p, mut unit) = (
        [DVec3::ZERO; MAX_CLUSTER_VERTICES],
        [DVec3::ZERO; MAX_CLUSTER_VERTICES],
    );
    for (k, &v) in verts.iter().enumerate() {
        let v = v as usize;
        welded[k] = cells[k] == grid.cells[v];
        p[k] = Vec3::from(w.positions[v]).as_dvec3();
        unit[k] = Vec3::from(normals[k]).as_dvec3().normalize_or_zero();
    }
    let mut flat = [false; MAX_CLUSTER_CORNERS / 3];
    for (f, t) in flat.iter_mut().zip(tris.as_chunks::<3>().0) {
        let t = t.map(usize::from);
        let face = (p[t[1]] - p[t[0]])
            .cross(p[t[2]] - p[t[0]])
            .normalize_or_zero();
        *f = t.iter().all(|&i| welded[i])
            && t.iter()
                .all(|&i| unit[i].distance(face) <= f64::from(FLAT_NORMAL));
    }
    stable_partition(tris, &flat[..tris.len() / 3])
}

/// Rotates each triangle's corners as the page codec stores them; order and winding stay.
/// meshoptimizer's meshlet encoder (`encodeTriangles`) rotates a triangle to start at the
/// edge it shares with one of the last 6 of the 8 edges it remembers, or else at its largest
/// corner, and remembers its two new edges.
fn stored_corner_order(tris: &mut [u8]) {
    const ROTATIONS: [usize; 5] = [0, 1, 2, 0, 1];
    let mut fifo = [[u16::MAX; 2]; 8];
    let mut next = 0;
    for t in tris.as_chunks_mut::<3>().0 {
        let [a, b, c] = t.map(u16::from);
        let shared = (0..8).find_map(|i| {
            let [e0, e1] = fifo[(next + 7 - i) & 7];
            [(a, b), (b, c), (c, a)]
                .iter()
                .position(|&e| e == (e0, e1))
                .map(|edge| (i, edge))
        });
        let rotation = match shared {
            Some((i, edge)) if i < 6 => edge,
            _ if a > b && a > c => 1,
            _ if b > c => 2,
            _ => 0,
        };
        let r = &ROTATIONS[rotation..rotation + 3];
        *t = [t[r[0]], t[r[1]], t[r[2]]];
        let [a, b, c] = t.map(u16::from);
        fifo[next] = [c, b];
        fifo[(next + 1) & 7] = [a, c];
        next = (next + 2) & 7;
    }
}

/// Most vertices and corners a cluster holds ([`check`] bounds the limits).
const MAX_CLUSTER_VERTICES: usize = 256;
const MAX_CLUSTER_CORNERS: usize = 3 * 128;

/// Cluster-local vertex `i` at index `i`.
const IDENTITY: [u32; MAX_CLUSTER_VERTICES] = {
    let mut a = [0; MAX_CLUSTER_VERTICES];
    let mut i = 0;
    while i < MAX_CLUSTER_VERTICES {
        a[i] = i as u32;
        i += 1;
    }
    a
};

/// A cluster's uvs of one set as the page stores them: per axis the point
/// $\mathit{offset} + q \times \mathit{step}$ nearest each uv, q a u16, `step` a power of two and
/// `offset` a multiple of it. Every point is exact in f32, and the points of two clusters' grids
/// nest.
#[derive(Copy, Clone)]
struct ClusterUvs {
    offset: [f32; 2],
    step: [f32; 2],
}

/// Log2 of the finest uv step: a finer one is a subnormal float, which a GPU may flush to zero.
const UV_STEP_LOG2_MIN: i32 = -126;

impl ClusterUvs {
    const ZERO: Self = Self {
        offset: [0.0; 2],
        step: [0.0; 2],
    };

    fn new(uvs: impl Iterator<Item = [f32; 2]>) -> Self {
        let (lo, hi) = uvs.fold((Vec2::INFINITY, Vec2::NEG_INFINITY), |(lo, hi), uv| {
            let uv = Vec2::from(uv);
            (lo.min(uv), hi.max(uv))
        });
        let axes = [0, 1].map(|a| uv_grid(lo[a], hi[a]));
        Self {
            offset: axes.map(|g| g.0),
            step: axes.map(|g| g.1),
        }
    }

    fn quantize(&self, uv: [f32; 2]) -> [u32; 2] {
        [0, 1].map(|a| {
            let step = f64::from(self.step[a]);
            (nearest(f64::from(uv[a]), step) - f64::from(self.offset[a]) / step) as u32
        })
    }

    /// The uv a page reader decodes for `uv`.
    fn stored(&self, uv: [f32; 2]) -> [f32; 2] {
        let q = self.quantize(uv);
        [0, 1].map(|a| self.offset[a] + q[a] as f32 * self.step[a])
    }
}

/// The offset and step of the finest grid of power-of-two step, at least
/// `2^`[`UV_STEP_LOG2_MIN`], on which `lo..=hi` rounded to the nearest point spans at most
/// 65535 steps from the multiple of the step at or below `lo`.
fn uv_grid(lo: f32, hi: f32) -> (f32, f32) {
    let (lo, hi) = (f64::from(lo), f64::from(hi));
    // A span under 2^(n + 1) needs a step of at least 2^(n - 16).
    let mut k = if hi > lo {
        ((hi - lo).log2().floor() as i32 - 17).max(UV_STEP_LOG2_MIN)
    } else {
        UV_STEP_LOG2_MIN
    };
    loop {
        let step = 2f64.powi(k);
        let first = (lo / step).floor().max(-largest(step));
        if nearest(hi, step) - first <= 65535.0 {
            return ((first * step) as f32, step as f32);
        }
        k += 1;
    }
}

/// The multiple of `step`, a power of two, nearest `v` among those f32 holds, in steps: the
/// nearest one of a value within half a step of the f32 range lies past it.
fn nearest(v: f64, step: f64) -> f64 {
    (v / step).round().clamp(-largest(step), largest(step))
}

/// The largest multiple of `step` f32 holds, in steps.
fn largest(step: f64) -> f64 {
    (f64::from(f32::MAX) / step).floor()
}

/// The least f32 at or above `v`.
pub(super) fn f32_up(v: f64) -> f32 {
    let x = v as f32;
    if f64::from(x) < v { x.next_up() } else { x }
}

/// The greatest f32 at or below `v`.
fn f32_down(v: f64) -> f32 {
    let x = v as f32;
    if f64::from(x) > v { x.next_down() } else { x }
}

/// f16 bits of the smallest half at or above `v` that is 0 or normal.
fn f16_up(v: f32) -> u16 {
    let h = half::f16::from_f32(v);
    let b = if h.to_f32() < v {
        f16_next(h, true)
    } else {
        h.to_bits()
    };
    normal_or_zero(b, true)
}

/// f16 bits of the largest half at or below `v` that is 0 or normal.
fn f16_down(v: f32) -> u16 {
    let h = half::f16::from_f32(v);
    let b = if h.to_f32() > v {
        f16_next(h, false)
    } else {
        h.to_bits()
    };
    normal_or_zero(b, false)
}

/// Half bits `b`, a subnormal taken up (`up`) or down to the nearest 0 or normal half. A device
/// may flush a subnormal half to 0 as it reads it, which would move a bound to the wrong side.
fn normal_or_zero(b: u16, up: bool) -> u16 {
    if b & 0x7c00 != 0 || b & 0x03ff == 0 {
        b
    } else if (b & 0x8000 == 0) == up {
        (b & 0x8000) | 0x0400
    } else {
        0
    }
}

/// Bits of the neighboring finite half above or below `h`.
fn f16_next(h: half::f16, up: bool) -> u16 {
    let b = h.to_bits();
    if h.to_f32() == 0.0 {
        return if up { 0x0001 } else { 0x8001 };
    }
    if (b & 0x8000 == 0) == up {
        b + 1
    } else {
        b - 1
    }
}

/// The grid exponent `k` of positions: the smallest `k` at or over `step_log2` on whose grid
/// every position's cell is within $2^{23}$ of the origin, so that it and every offset between two
/// of them is exact in an f32.
pub(crate) fn grid_exponent(positions: &[[f32; 3]], step_log2: i8) -> i8 {
    bounds_exponent(&position_bounds(positions), step_log2)
}

/// The box of `positions`, found in parallel.
pub(crate) fn position_bounds(positions: &[[f32; 3]]) -> Aabb {
    positions
        .par_chunks(1 << 16)
        .map(|c| {
            let mut b = Aabb::EMPTY;
            c.iter().for_each(|&p| b.extend(p));
            b
        })
        .reduce(|| Aabb::EMPTY, union)
}

/// The box of the positions `indices` name: those welding keeps.
fn referenced_bounds(positions: &[[f32; 3]], indices: &[u32]) -> Aabb {
    indices
        .par_chunks(1 << 16)
        .map(|c| {
            let mut b = Aabb::EMPTY;
            c.iter().for_each(|&i| b.extend(positions[i as usize]));
            b
        })
        .reduce(|| Aabb::EMPTY, union)
}

fn union(a: Aabb, b: Aabb) -> Aabb {
    Aabb {
        min: [0, 1, 2].map(|i| a.min[i].min(b.min[i])),
        max: [0, 1, 2].map(|i| a.max[i].max(b.max[i])),
    }
}

/// The exponent of the grid a mesh whose positions have box `b` is stored on: its own
/// [`bounds_exponent`], no finer than $2^{\mathit{min}}$.
fn mesh_exponent(b: &Aabb, step_log2: i8, min: Option<i8>) -> i8 {
    bounds_exponent(b, step_log2).max(min.unwrap_or(i8::MIN))
}

/// [`grid_exponent`] of positions with box `b`. [`Snap::cell`] rises with the coordinate, so
/// the box's corners hold the extreme cells.
pub(crate) fn bounds_exponent(b: &Aabb, step_log2: i8) -> i8 {
    let holds = |snap: Snap| {
        let fits = |x: f32| snap.cell(x).unsigned_abs() < 1 << 23;
        b.min.into_iter().chain(b.max).all(fits)
    };
    let mut k = step_log2;
    // The empty box of no positions has no cell to hold.
    while b.min[0] <= b.max[0] && !holds(Snap::new(k)) {
        k += 1;
    }
    k
}

/// The grid of step $2^k\,\mathrm{m}$: where it puts a coordinate.
#[derive(Copy, Clone)]
pub(crate) struct Snap {
    step: f64,
    inverse: f64,
}

impl Snap {
    fn new(k: i8) -> Self {
        let k = i32::from(k);
        // Dividing by a power of two is multiplying by its exact inverse.
        Self {
            step: 2f64.powi(k),
            inverse: 2f64.powi(-k),
        }
    }

    /// The cell of coordinate `x`. `as` saturates, so a cell past $2^{23}$ stays past it.
    fn cell(&self, x: f32) -> i32 {
        (f64::from(x) * self.inverse + 0.5).floor() as i32
    }

    fn coordinate(&self, cell: i32) -> f32 {
        (f64::from(cell) * self.step) as f32
    }

    /// Position `p` on the grid.
    pub(crate) fn position(&self, p: [f32; 3]) -> [f32; 3] {
        p.map(|x| self.coordinate(self.cell(x)))
    }
}

/// The mesh grid: every position as an integer multiple of $2^k$ meters.
struct Grid {
    k: i8,
    truncate_bits: u8,
    cells: Vec<[i32; 3]>,
    /// The least and greatest cell per axis; both 0 without positions.
    lo: [i32; 3],
    hi: [i32; 3],
    floats: Vec<[f32; 3]>,
    /// Per vertex: the first vertex at its grid position, the id of that position.
    reps: Vec<u32>,
}

#[simd]
fn snap_cells<S: Simd>(s: S, snap: Snap, positions: &[[f32; 3]], cells: &mut [[i32; 3]]) {
    let positions = positions.as_flattened();
    let cells = cells.as_flattened_mut();
    let width = S::f32s::LEN;
    let mut px = positions.chunks_exact(width);
    let mut out = cells.chunks_exact_mut(width);
    for (p, cell) in px.by_ref().zip(out.by_ref()) {
        let (lo, hi) = S::f32s::from_slice(s, p).widen();
        let convert = |v: S::f64s| (v * snap.inverse + 0.5).floor().to_int_precise::<S::i64s>();
        convert(lo).saturating_narrow(convert(hi)).store_slice(cell);
    }
    for (&p, cell) in px.remainder().iter().zip(out.into_remainder()) {
        *cell = snap.cell(p);
    }
}

impl Grid {
    fn new(positions: &[[f32; 3]], step_log2: i8, min: Option<i8>) -> Self {
        let _z = crate::profile::zone!("mesh.grid");
        let b = position_bounds(positions);
        let k = mesh_exponent(&b, step_log2, min);
        let snap = Snap::new(k);
        let mut cells = vec![[0; 3]; positions.len()];
        cells
            .par_chunks_mut(simd::PIECE)
            .zip(positions.par_chunks(simd::PIECE))
            .for_each(|(cells, positions)| {
                dispatch!(simd::level(), s => snap_cells(s, snap, positions, cells));
            });
        // The box's corners hold the extreme cells, which `k` keeps within 2^23.
        let (lo, hi) = if positions.is_empty() {
            ([0; 3], [0; 3])
        } else {
            (b.min.map(|x| snap.cell(x)), b.max.map(|x| snap.cell(x)))
        };
        let max_abs = lo
            .into_iter()
            .chain(hi)
            .map(i32::unsigned_abs)
            .max()
            .unwrap_or(0);
        let floats = simd::mapped(&cells, |g| g.map(|v| snap.coordinate(v)));
        // Grid positions are exact floats, so equal floats are equal cells.
        let reps = meshopt::generate_position_remap(
            &VertexDataAdapter::new(bytemuck::cast_slice(&floats), 12, 0)
                .expect("positions are 12-byte vertices"),
        );
        Self {
            k,
            truncate_bits: (24 - max_abs.bit_width()) as u8,
            cells,
            lo,
            hi,
            floats,
            reps,
        }
    }

    fn step(&self) -> f64 {
        2f64.powi(i32::from(self.k))
    }

    /// Adds a vertex at `at`'s position, as [`lod::Welded::wedge`] does.
    fn wedge(&mut self, at: u32) {
        let at = at as usize;
        self.cells.push(self.cells[at]);
        self.floats.push(self.floats[at]);
        self.reps.push(self.reps[at]);
    }

    /// Whether a cluster may span more than the low halves of its grid offsets hold.
    fn may_be_wide(&self) -> bool {
        (0..3).any(|a| self.hi[a].abs_diff(self.lo[a]) > LOCAL_LOW_MAX)
    }
}

struct ClusterData {
    record: Cluster,
    local: Vec<[u32; 3]>,
    attrs: Vec<u32>,
    tris: Vec<u8>,
    /// Vertex uvs as the page stores them, until the micromaps are made.
    uvs: Vec<[f32; 2]>,
    omm: Option<ClusterOmm>,
    /// On sections with a set.
    bounds: Option<sets::ClusterBounds>,
}

// Include simplified and merged vertices too. A PTLAS address update reuses the box
// across cuts. Each snapped coordinate fits in 24 bits, so sums of three fit in i32.
struct Projections([[i32; 2]; 13]);

impl Default for Projections {
    fn default() -> Self {
        Self([[i32::MAX, i32::MIN]; 13])
    }
}

impl Projections {
    /// The 13 directions' projections of point `[x, y, z]`.
    fn directions<T>([x, y, z]: [T; 3]) -> [T; 13]
    where
        T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
    {
        [
            x,
            y - x,
            y,
            y + x,
            z - y - x,
            z - y,
            z - y + x,
            z - x,
            z,
            z + x,
            z + y - x,
            z + y,
            z + y + x,
        ]
    }

    fn add(&mut self, p: [i32; 3]) {
        for ([lo, hi], d) in self.0.iter_mut().zip(Self::directions(p)) {
            *lo = (*lo).min(d);
            *hi = (*hi).max(d);
        }
    }

    /// Adds point `p`, in grid steps, rounding outward.
    fn add_point(&mut self, p: DVec3) {
        for ([lo, hi], d) in self.0.iter_mut().zip(Self::directions(p.to_array())) {
            *lo = (*lo).min(d.floor() as i32);
            *hi = (*hi).max(d.ceil() as i32);
        }
    }

    fn finish(self, step: f64) -> [[f32; 2]; 13] {
        self.0
            .map(|[lo, hi]| [f32_down(f64::from(lo) * step), f32_up(f64::from(hi) * step)])
    }
}

impl ClusterData {
    fn slots(&self) -> usize {
        self.local.len().next_multiple_of(2)
    }

    /// What the sets read of the cluster, in DAG `group` and simplified from group `refined`
    /// (-1 for none).
    fn set_cluster(&self, group: u32, refined: i32) -> sets::SetCluster {
        sets::SetCluster {
            self_error: self.record.self_error,
            parent_error: self.record.parent_error,
            flags: self.record.flags,
            section: self.record.section,
            group,
            refined,
            bounds: self.bounds,
        }
    }

    /// Adds the cluster to its part's record in `parts`: its rest AABB unless it is merged, and
    /// its section when it is of an animated part.
    fn add_to(&self, parts: &mut [Part], grid: &Grid, projections: &mut Projections) {
        let r = &self.record;
        for local in &self.local {
            projections.add(std::array::from_fn(|i| r.anchor[i] + local[i] as i32));
        }
        let part = &mut parts[usize::from(r.part)];
        if r.flags & Cluster::MERGED == 0 {
            self.extend(&mut part.bounds, grid);
        }
        if r.flags & Cluster::ANIMATED_PART != 0 {
            part.sections |= section_bit(usize::from(r.section));
        }
    }

    /// Extends `b` by the cluster's rest AABB.
    fn extend(&self, b: &mut Aabb, grid: &Grid) {
        let corner = |l: [u32; 3]| {
            [0, 1, 2].map(|a| {
                ((f64::from(self.record.anchor[a]) + f64::from(l[a])) * grid.step()) as f32
            })
        };
        b.extend(corner([0; 3]));
        b.extend(corner(self.record.local_max));
    }
}

/// A cluster's vertices: per vertex the welded vertex that shades it, its normal and uvs, the
/// welded vertex that places it by its skin, and its grid position. `normals` and `uvs` are
/// empty where each vertex's are its shading vertex's, and `placing` where each vertex's is the
/// one that shades it.
#[derive(Copy, Clone)]
struct ClusterVertices<'a> {
    shading: &'a [u32],
    normals: &'a [[f32; 3]],
    uvs: &'a [dag::Uvs],
    placing: &'a [u32],
    cells: &'a [[i32; 3]],
}

fn build_cluster(
    w: &lod::Welded,
    grid: &Grid,
    vertices: ClusterVertices<'_>,
    tris: Vec<u8>,
    flags: u8,
    uv: &[ClusterUvs],
) -> ClusterData {
    let (verts, cells) = (vertices.shading, vertices.cells);
    let anchor = [0, 1, 2].map(|a| cells.iter().map(|g| g[a]).min().unwrap());
    let local: Vec<[u32; 3]> = cells
        .iter()
        .map(|g| [0, 1, 2].map(|a| g[a].abs_diff(anchor[a])))
        .collect();
    let local_max = [0, 1, 2].map(|a| local.iter().map(|l| l[a]).max().unwrap());
    let step = grid.step();
    let mut floats = [[0.0f32; 3]; MAX_CLUSTER_VERTICES];
    for (f, g) in floats.iter_mut().zip(cells) {
        *f = g.map(|v| (f64::from(v) * step) as f32);
    }
    let floats = &floats[..cells.len()];
    let adapter = VertexDataAdapter::new(bytemuck::cast_slice(floats), 12, 0)
        .expect("positions are 12-byte vertices");
    let bounds = meshopt::compute_meshlet_bounds(
        meshopt::Meshlet {
            vertices: &IDENTITY[..verts.len()],
            triangles: &tris,
        },
        &adapter,
    );

    let mut attrs = Vec::with_capacity(verts.len() * 3);
    for (k, &shading) in verts.iter().enumerate() {
        let v = shading as usize;
        attrs.push(oct_encode(
            Vec3::from(vertices.normals[k])
                .normalize_or(Vec3::Z)
                .to_array(),
        ));
        if let Some(t) = &w.tangents {
            let [x, y, z, s] = t[v];
            let t = Vec3::new(x, y, z).normalize_or(Vec3::X).to_array();
            attrs.push(oct_encode_tangent(t, s));
        }
        for (set, r) in uv.iter().enumerate() {
            let q = r.quantize(vertices.uvs[k][set]);
            attrs.push(q[0] | q[1] << 16);
        }
        if let Some(c) = &w.colors {
            let h = c[v].map(|x| u32::from(half::f16::from_f32(x).to_bits()));
            attrs.push(h[0] | h[1] << 16);
            attrs.push(h[2] | h[3] << 16);
        }
        if let Some(skin) = &w.skin {
            let p = vertices.placing.get(k).copied().unwrap_or(shading) as usize;
            let w = skin.weights[p].map(u32::from);
            attrs.push(u32::from_le_bytes(skin.joints[p]));
            attrs.push(w[0] | w[1] << 16);
            attrs.push(w[2] | w[3] << 16);
        }
    }

    let area: f64 = tris
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            let p = t.map(|i| Vec3::from(floats[usize::from(i)]).as_dvec3());
            0.5 * (p[1] - p[0]).cross(p[2] - p[0]).length()
        })
        .sum();
    let tri_count = (tris.len() / 3) as u8;
    let sphere = Sphere {
        center: bounds.center,
        radius: bounds.radius,
    };
    let record = Cluster {
        self_sphere: sphere,
        parent_sphere: sphere,
        cull_sphere: sphere,
        cone: [
            bounds.cone_axis_s8[0],
            bounds.cone_axis_s8[1],
            bounds.cone_axis_s8[2],
            bounds.cone_cutoff_s8,
        ],
        anchor,
        vertex_count: verts.len() as u16,
        tri_count,
        alpha_first: tri_count,
        flags: flags & (Section::CLASS_MASK | Section::SOLID),
        local_max,
        uv_offset: [0, 1].map(|s| uv.get(s).map_or_default(|u| u.offset)),
        uv_step: [0, 1].map(|s| uv.get(s).map_or_default(|u| u.step)),
        omm_first: Cluster::NO_OMM,
        area: area as f32,
        from_group: Cluster::SOURCE,
        ..bytemuck::Zeroable::zeroed()
    };
    ClusterData {
        record,
        local,
        attrs,
        tris,
        uvs: Vec::new(),
        omm: None,
        bounds: None,
    }
}

/// A resident page as clusters join it in order: no shorter than [`write_page`] writes it.
#[derive(Copy, Clone)]
struct PageFill {
    /// The header, then per cluster its record, low halves, attributes, triangles and
    /// micromaps.
    bytes: usize,
    slots: usize,
    highs: bool,
    omm: bool,
}

impl PageFill {
    const EMPTY: Self = Self {
        bytes: size_of::<PageHeader>(),
        slots: 0,
        highs: false,
        omm: false,
    };

    fn add(self, c: &ClusterData, stride: usize) -> Self {
        let resident = cluster_resident_len(c.local.len(), c.tris.len() / 3, stride, false);
        Self {
            bytes: self.bytes + resident + c.omm.as_ref().map_or_default(ClusterOmm::bytes),
            slots: self.slots + c.slots(),
            highs: self.highs || c.record.wide(),
            omm: self.omm || c.omm.is_some(),
        }
    }

    fn with<'a>(self, clusters: impl IntoIterator<Item = &'a ClusterData>, stride: usize) -> Self {
        clusters.into_iter().fold(self, |f, c| f.add(c, stride))
    }

    /// Its bytes, with the high halves of every slot once a cluster needs them and room to
    /// align the micromap region.
    fn len(&self) -> usize {
        self.bytes
            + if self.highs { 6 * self.slots } else { 0 }
            + if self.omm { OMM_ALIGN as usize - 1 } else { 0 }
    }
}

/// Packs clusters in order into resident pages of at most [`PAGE_MAX`] bytes; returns each
/// page, its cluster count and its [`page_counts`].
fn paginate(clusters: &[ClusterData], stride: usize) -> Vec<(Vec<u8>, usize, [u32; 2])> {
    let mut pages = Vec::new();
    let mut first = 0;
    while first < clusters.len() {
        let mut fill = PageFill::EMPTY;
        let mut end = first;
        while end < clusters.len() {
            let next = fill.add(&clusters[end], stride);
            if next.len() > PAGE_MAX {
                break;
            }
            fill = next;
            end += 1;
        }
        let page: Vec<&ClusterData> = clusters[first..end].iter().collect();
        pages.push((write_page(&page, stride), end - first, page_counts(&page)));
        first = end;
    }
    pages
}

/// The triangles and vertices of a page's clusters.
fn page_counts(clusters: &[&ClusterData]) -> [u32; 2] {
    clusters.iter().fold([0; 2], |[t, v], c| {
        [
            t + u32::from(c.record.tri_count),
            v + u32::from(c.record.vertex_count),
        ]
    })
}

fn write_page(clusters: &[&ClusterData], stride: usize) -> Vec<u8> {
    let slots: usize = clusters.iter().map(|c| c.slots()).sum();
    let tris_len: usize = clusters
        .iter()
        .map(|c| c.tris.len().next_multiple_of(4))
        .sum();
    let positions = size_of::<PageHeader>() + clusters.len() * size_of::<Cluster>();
    let highs = positions + slots * 6;
    let attrs = if clusters.iter().any(|c| c.record.wide()) {
        highs + slots * 6
    } else {
        highs
    };
    let tris = attrs + slots * stride;
    let micromaps: Vec<Option<&ClusterOmm>> = clusters.iter().map(|c| c.omm.as_ref()).collect();
    let region = omm::page_region(&micromaps);
    let omm = if region.bytes.is_empty() {
        tris + tris_len
    } else {
        (tris + tris_len).next_multiple_of(OMM_ALIGN as usize)
    };
    let len = omm + region.bytes.len();
    let header = PageHeader {
        cluster_count: clusters.len() as u32,
        attr_stride: stride as u32,
        positions_offset: positions as u32,
        highs_offset: highs as u32,
        attrs_offset: attrs as u32,
        tris_offset: tris as u32,
        omm_offset: omm as u32,
        len: len as u32,
        omm_usage: region.usage,
        ..bytemuck::Zeroable::zeroed()
    };
    let mut page = vec![0u8; len];
    page[..size_of::<PageHeader>()].copy_from_slice(bytemuck::bytes_of(&header));
    page[omm..].copy_from_slice(&region.bytes);
    let (mut vertex_first, mut tri_first) = (0, 0);
    for (i, c) in clusters.iter().enumerate() {
        let mut r = c.record;
        r.vertex_first = vertex_first as u32;
        r.tri_first = tri_first as u32;
        r.omm_first = region.omm_first[i].unwrap_or(Cluster::NO_OMM);
        let at = size_of::<PageHeader>() + i * size_of::<Cluster>();
        page[at..at + size_of::<Cluster>()].copy_from_slice(bytemuck::bytes_of(&r));
        for (v, l) in c.local.iter().enumerate() {
            let p = positions + (vertex_first + v) * 6;
            let low = l.map(|x| x as u16);
            page[p..p + 6].copy_from_slice(bytemuck::cast_slice(&low));
            if attrs != highs {
                let h = highs + (vertex_first + v) * 6;
                let high = l.map(|x| (x >> 16) as u16);
                page[h..h + 6].copy_from_slice(bytemuck::cast_slice(&high));
            }
        }
        let a = attrs + vertex_first * stride;
        page[a..a + c.attrs.len() * 4].copy_from_slice(bytemuck::cast_slice(&c.attrs));
        let t = tris + tri_first;
        page[t..t + c.tris.len()].copy_from_slice(&c.tris);
        vertex_first += c.slots();
        tri_first += c.tris.len().next_multiple_of(4);
    }
    page
}

impl MeshData {
    /// Gives what a section reads of a uv set the mesh lacks the reading the shaders give it, a
    /// uv of zero. Returns a warning per such section.
    pub(crate) fn pad_uv_sets(&mut self) -> Vec<String> {
        if self.uvs.len() >= 2 {
            return Vec::new();
        }
        let sections = self.sections.iter().enumerate();
        let warnings: Vec<String> = sections
            .filter(|(_, s)| s.maps.uv1)
            .map(|(i, _)| {
                format!("section {i} reads uv set 1, which the mesh lacks; it reads uv 0")
            })
            .collect();
        if !warnings.is_empty() {
            self.uvs.push(vec![[0.0; 2]; self.positions.len()]);
        }
        warnings
    }

    /// Gives a mesh without tangents MikkTSpace-compatible ones when a section reads them,
    /// section by section, and every copy of source geometry by itself, whatever it touches.
    /// Copies that repeat one another take those of one of them, turned as each is: the positions
    /// of each round where it stands, which turns the tangents of small triangles too far for the
    /// copies to share them. A section reading none still gets them, from uv set 0: instances can
    /// bind it a material that reads them. The mesh must pass [`check`].
    pub(crate) fn compute_tangents(&mut self) {
        let reads = |s: &SectionData| s.maps.normal.tangent_set().is_some();
        if self.tangents.is_some() || !self.sections.iter().any(reads) {
            return;
        }
        // One corner holds one tangent, so sections sharing corners get their own.
        let mut taken: Vec<Range<usize>> = Vec::with_capacity(self.sections.len());
        for s in &mut self.sections {
            if taken
                .iter()
                .any(|r| r.start < s.indices.end && s.indices.start < r.end)
            {
                let start = self.indices.len();
                self.indices.extend_from_within(s.indices);
                s.indices = (start..self.indices.len()).into();
            }
            taken.push(s.indices);
        }
        let zeros = vec![[0.0; 2]; self.positions.len()];
        let mut corners = vec![tangents::UNREAD; self.indices.len()];
        let elements = self.parts.as_ref().and_then(|p| p.elements.as_ref());
        // Per triangle, its copy.
        let owners: Vec<u32> = elements.map_or_default(|e| {
            let triangles = self.indices.as_chunks::<3>().0.iter();
            triangles.map(|t| e.of[t[0] as usize]).collect()
        });
        let owner = |t: usize| owners.get(t).copied().unwrap_or(MeshCopies::NONE);
        let repeats = elements.map(|e| copies::Repeats::of(self, e));
        let source_of = |t: usize| (repeats.as_ref()).map_or(t, |r| r.triangles[t] as usize);
        for s in &self.sections {
            let set = s.maps.normal.tangent_set().unwrap_or(0);
            // A frame on uvs outside the mesh's sets falls back to set 0, as the shaders do
            // without a tangent stream.
            let other = set == usize::from(Material::TANGENT_SET_OTHER);
            let uvs = self.uvs.get(if other { 0 } else { set }).unwrap_or(&zeros);
            let generate = |triangles: &[(u32, u32)]| {
                let vertices: Vec<usize> = (triangles.iter())
                    .flat_map(|&(_, t)| {
                        [0, 1, 2].map(|k| self.indices[3 * t as usize + k] as usize)
                    })
                    .collect();
                let positions: Vec<_> = vertices.iter().map(|&v| self.positions[v]).collect();
                let normal =
                    |&v: &usize| Vec3::from(self.normals[v]).normalize_or_zero().to_array();
                let normals: Vec<_> = vertices.iter().map(normal).collect();
                let uvs: Vec<_> = vertices.iter().map(|&v| uvs[v]).collect();
                tangents::generate(None, &positions, &normals, &uvs)
            };
            let triangles = s.indices.start / 3..s.indices.end / 3;
            let own = triangles.filter(|&t| source_of(t) == t);
            let mut triangles: Vec<(u32, u32)> = own.map(|t| (owner(t), t as u32)).collect();
            triangles.par_sort_unstable();
            let surfaces: Vec<_> = triangles.chunk_by(|a, b| a.0 == b.0).collect();
            let made: Vec<Vec<[f32; 4]>> = surfaces.par_iter().map(|s| generate(s)).collect();
            let made = made.iter().flat_map(|made| made.as_chunks::<3>().0);
            for (&(_, t), made) in triangles.iter().zip(made) {
                corners[3 * t as usize..][..3].copy_from_slice(made);
            }
        }
        for t in 0..self.indices.len() / 3 {
            let source = source_of(t);
            if source != t {
                corners.copy_within(3 * source..3 * source + 3, 3 * t);
            }
        }
        let turns = repeats.map_or_default(|r| r.turns);
        // Split before the copies' are turned, which can round two to one: a copy then has the
        // vertices of the one it repeats.
        let count = self.positions.len();
        let (mut tangents, copies) =
            tangents::per_vertex(count, &mut self.indices, &corners, |c| owner(c / 3));
        fn copy<T: Copy>(v: &mut Vec<T>, copies: &[u32]) {
            *v = tangents::with_copies(std::mem::take(v), copies);
        }
        copy(&mut self.positions, &copies);
        copy(&mut self.normals, &copies);
        for u in &mut self.uvs {
            copy(u, &copies);
        }
        if let Some(c) = &mut self.colors {
            copy(c, &copies);
        }
        if let Some(k) = &mut self.skin {
            copy(&mut k.joints, &copies);
            copy(&mut k.weights, &copies);
        }
        if let Some(p) = &mut self.parts {
            copy(&mut p.values, &copies);
            if let Pivots::PerVertex(v) = &mut p.pivots {
                copy(v, &copies);
            }
        }
        if let Some(e) = self.parts.as_mut().and_then(|p| p.elements.as_mut()) {
            // A vertex that copies shared is now each one's own.
            copy(&mut e.of, &copies);
            for (t, &of) in self.indices.as_chunks::<3>().0.iter().zip(&owners) {
                t.iter().for_each(|&v| e.of[v as usize] = of);
            }
            tangents.par_iter_mut().zip(&e.of).for_each(|(t, &of)| {
                if let Some(Some(turn)) = turns.get(of as usize) {
                    let [x, y, z, sign] = *t;
                    let [x, y, z] = (turn * DVec3::from([x, y, z].map(f64::from)))
                        .as_vec3()
                        .to_array();
                    *t = [x, y, z, sign];
                }
            });
        }
        self.tangents = Some(tangents);
    }

    /// Hash of everything the mesh cook reads but its settings and the cooked textures,
    /// which enter through their keys.
    fn hash(&self) -> Hash32 {
        let mut h = blake3::Hasher::new();
        let mut part = |b: &[u8]| {
            h.update(&(b.len() as u64).to_le_bytes());
            h.update(b);
        };
        part(bytemuck::cast_slice(&self.positions));
        part(bytemuck::cast_slice(&self.normals));
        part(
            self.tangents
                .as_deref()
                .map_or_default(bytemuck::cast_slice),
        );
        part(self.colors.as_deref().map_or_default(bytemuck::cast_slice));
        for u in &self.uvs {
            part(bytemuck::cast_slice(u));
        }
        part(bytemuck::cast_slice(&self.indices));
        if let Some(k) = &self.skin {
            part(bytemuck::cast_slice(&k.joints));
            part(bytemuck::cast_slice(&k.weights));
        }
        if let Some(p) = &self.parts {
            part(bytemuck::cast_slice(&p.values));
            part(&p.count.to_le_bytes());
            part(&[p.by_section.into()]);
            match &p.pivots {
                Pivots::PerValue(v) => {
                    part(b"value");
                    part(bytemuck::cast_slice(v));
                }
                Pivots::PerVertex(v) => {
                    part(b"vertex");
                    part(bytemuck::cast_slice(v));
                }
                Pivots::Origin => part(b"origin"),
            }
            part(p.joints.as_deref().map_or_default(bytemuck::cast_slice));
            if let Some(e) = &p.elements {
                part(bytemuck::cast_slice(&e.of));
                part(bytemuck::cast_slice(&e.sources));
                for a in &e.placements {
                    part(bytemuck::cast_slice(&a.to_cols_array()));
                }
            }
        }
        part(format!("{:?}", self.min_exponent).as_bytes());
        sections_hash(Hash32(*h.finalize().as_bytes()), &self.sections)
    }

    pub(crate) fn triangles(&self) -> u64 {
        self.indices.len() as u64 / 3
    }

    /// Copies each triangle whose corners carry several part values into each of their parts,
    /// as NVIDIA's foliage sample splits a skinned mesh by bone (`splitMeshesByBoneId`): a
    /// copy's corners all carry its part's value, so each part stays rigid and the parts overlap
    /// where they meet.
    pub(crate) fn split_parts(&mut self) {
        let Some(p) = &self.parts else { return };
        let value = |i: u32| p.values[i as usize];
        let spans = |t: &[u32]| value(t[0]) != value(t[1]) || value(t[0]) != value(t[2]);
        if !self.indices.as_chunks::<3>().0.iter().any(|t| spans(t)) {
            return;
        }
        // Per added vertex: the vertex it copies, its value and a corner of that value, whose
        // pivot it takes.
        let mut added: Vec<(u32, u16, u32)> = Vec::new();
        let mut copies: rustc_hash::FxHashMap<(u32, u16), u32> = Default::default();
        let base = self.positions.len() as u32;
        let old = std::mem::take(&mut self.indices);
        let mut indices = Vec::with_capacity(old.len());
        for s in &mut self.sections {
            let start = indices.len();
            for t in old[s.indices].as_chunks::<3>().0 {
                if !spans(t) {
                    indices.extend_from_slice(t);
                    continue;
                }
                for (k, &own) in t.iter().enumerate() {
                    let x = value(own);
                    if t[..k].iter().any(|&c| value(c) == x) {
                        continue;
                    }
                    for &c in t {
                        indices.push(if value(c) == x {
                            c
                        } else {
                            *copies.entry((c, x)).or_insert_with(|| {
                                added.push((c, x, own));
                                base + added.len() as u32 - 1
                            })
                        });
                    }
                }
            }
            s.indices = (start..indices.len()).into();
        }
        self.indices = indices;

        fn extend<T: Copy>(
            v: &mut Vec<T>,
            added: &[(u32, u16, u32)],
            of: impl Fn(&(u32, u16, u32)) -> u32,
        ) {
            v.extend(added.iter().map(|a| v[of(a) as usize]).collect::<Vec<_>>());
        }
        let source = |a: &(u32, u16, u32)| a.0;
        extend(&mut self.positions, &added, source);
        extend(&mut self.normals, &added, source);
        if let Some(t) = &mut self.tangents {
            extend(t, &added, source);
        }
        for uv in &mut self.uvs {
            extend(uv, &added, source);
        }
        if let Some(c) = &mut self.colors {
            extend(c, &added, source);
        }
        if let Some(skin) = &mut self.skin {
            extend(&mut skin.joints, &added, source);
            extend(&mut skin.weights, &added, source);
        }
        let p = self.parts.as_mut().expect("checked above");
        p.values.extend(added.iter().map(|a| a.1));
        if let Pivots::PerVertex(pivots) = &mut p.pivots {
            extend(pivots, &added, |a| a.2);
        }
        if let Some(e) = &mut p.elements {
            extend(&mut e.of, &added, source);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{f16_down, f16_up, stored_corner_order};

    /// Rounded bounds lie on the right side of their value and are never subnormal, so a
    /// device that flushes subnormal halves reads them unchanged.
    #[test]
    fn f16_bounds_hold_their_value_and_are_never_subnormal() {
        let value = |b: u16| half::f16::from_bits(b).to_f32();
        let subnormal = |b: u16| b & 0x7c00 == 0 && b & 0x03ff != 0;
        let mut v = 1e-9_f32;
        while v < 65000.0 {
            for x in [v, -v] {
                let (up, down) = (f16_up(x), f16_down(x));
                assert!(
                    value(up) >= x && value(down) <= x,
                    "{x}: {up:#06x} {down:#06x}"
                );
                assert!(
                    !subnormal(up) && !subnormal(down),
                    "{x}: {up:#06x} {down:#06x}"
                );
            }
            v *= 1.37;
        }
        let tiny = 1e-6;
        assert_eq!(
            [f16_up(tiny), f16_down(tiny), f16_up(-tiny), f16_down(-tiny)],
            [0x0400, 0, 0, 0x8400]
        );
    }

    /// The port of the meshlet encoder's rotations matches the codec: random clusters and
    /// strips that reuse edges, after an encode and decode.
    #[test]
    fn stored_corner_order_matches_the_meshlet_codec() {
        let mut state = 0x9e37_79b9_u32;
        let mut random = |n: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state % n
        };
        for case in 0..400 {
            let n = 1 + random(128) as usize;
            let verts = 4 + random(252);
            let mut tris = Vec::with_capacity(3 * n);
            for k in 0..n {
                let t = if case % 2 == 0 || k == 0 {
                    let a = random(verts);
                    let b = (a + 1 + random(verts - 1)) % verts;
                    let mut c = random(verts);
                    while c == a || c == b {
                        c = random(verts);
                    }
                    [a, b, c]
                } else {
                    // A neighbor of the previous triangle across one of its edges.
                    let p: [u32; 3] =
                        [tris[3 * k - 3], tris[3 * k - 2], tris[3 * k - 1]].map(u32::from);
                    let e = random(3) as usize;
                    let mut c = random(verts);
                    while p.contains(&c) {
                        c = random(verts);
                    }
                    [p[(e + 1) % 3], p[e], c]
                };
                tris.extend(t.map(|v| v as u8));
            }
            let stored = meshopt::encode_meshlet(meshopt::Meshlet {
                vertices: &[],
                triangles: &tris,
            })
            .unwrap();
            let (_, decoded) = meshopt::decode_meshlet(&stored, 0, n).unwrap();
            stored_corner_order(&mut tris);
            assert_eq!(tris, decoded[..3 * n], "case {case}");
        }
    }
}
