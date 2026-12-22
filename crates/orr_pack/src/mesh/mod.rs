//! Mesh class: blob 0 holds a [`MeshHeader`] and its tables ([`MeshInfo`]); the blobs after
//! it are the pages of whole clusters ([`PageInfo`]), then in DAG mode the hierarchy's node
//! pages when it is paged ([`NodePage`], records read by [`nodes`]).
//!
//! Blob 0 also holds the cluster sets a light or photon sampler picks from ([`ClusterSets`]):
//! per cut row and section, a section's clusters in spatial order with a fixed-point CDF.
//!
//! A page is stored in the codec form [`encode_page`] writes, and [`decode_page`] turns it
//! into the resident layout the GPU reads:
//!
//! - [`PageHeader`], then [`cluster_count`](PageHeader::cluster_count) [`Cluster`] records of 156
//!   B.
//! - Positions at [`positions_offset`](PageHeader::positions_offset): u16x3 per vertex, the low 16
//!   bits of the grid offset `local` from the cluster's anchor. A page holding a cluster that spans
//!   more than 16 bits ([`Cluster::local_max`]) has the high 16 bits of every vertex's offset at
//!   [`highs_offset`](PageHeader::highs_offset), u16x3 per vertex alike, so `local = low | high <<
//!   16`; on other pages that region is empty. Mesh-space position is
//!   $(\mathit{anchor} + \mathit{local}) \times 2^{\mathit{position\_exponent}}$.
//! - Attributes at [`attrs_offset`](PageHeader::attrs_offset),
//!   [`attr_stride`](PageHeader::attr_stride) bytes per vertex: normal (octahedral, 2x16 snorm,
//!   [`oct_encode`]), tangent when the mesh has [`MeshHeader::TANGENT`] (octahedral, x 16-bit and y
//!   15-bit snorm with the bitangent sign between them, [`oct_encode_tangent`]), uv set 0 (2x16
//!   steps of the cluster's `uv_step[0]` from its `uv_offset[0]`), uv set 1 likewise when the mesh
//!   has [`MeshHeader::UV1`], with [`MeshHeader::COLOR`] four half floats, and with
//!   [`MeshHeader::SKIN`] joints u8x4 and weights unorm16x4 ([`unorm16`]) whose codes sum to 65535.
//! - Vertex `i` of a cluster sits at index `vertex_first + i` in the position, high half and
//!   attribute arrays. [`vertex_first`](Cluster::vertex_first) is even, so every cluster's
//!   positions start 4-aligned.
//! - Triangles at `tris_offset + tri_first`: u8x3 cluster-local corners, opaque triangles
//!   first and alpha-tested ones from [`alpha_first`](Cluster::alpha_first), 4-aligned per cluster.
//! - Opacity micromaps from [`omm_offset`](PageHeader::omm_offset) to the end of the page
//!   ([`Micromaps`]). A cards mesh's card micromaps and shading are entries of their own
//!   ([`crate::cards`]), which [`MeshHeader::card_sets`] names.

mod codec;
mod omm;

use bytemuck::{Pod, Zeroable};
use orr_math::{Affine3, Vec3};

pub use codec::{check_stored_page, decode_page, encode_page, stored_head_len};
pub use omm::*;

use crate::blob::{put_table, put_table_aligned, read, table};
use crate::{Aabb, AffineRows, AssetId, Error, Result, Span, Sphere};

/// The mesh class's format version, the [`Entry::schema`](crate::Entry::schema) of its entries.
pub const SCHEMA: u16 = 13;

/// Largest streamed hierarchy node page. The top page holds what the pinned pages need,
/// whatever its size.
pub const NODE_PAGE_MAX: usize = 64 << 10;

/// Largest resident page, its high halves aside: a cooked page holds them within it, and an
/// edit's copy that [`widen_page`] gave them may take more.
pub const PAGE_MAX: usize = 128 << 10;

/// The most sections a mesh or a subdivision cage holds: [`Cluster::section`] and
/// [`crate::subd::Face::section`] name one in a u16.
pub const MAX_SECTIONS: usize = 1 << 16;

/// Blob 0 header.
///
/// Spans name tables in blob 0: [`first`](crate::Span::first) is the table's byte offset in the
/// blob and [`count`](crate::Span::count) its record count.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct MeshHeader {
    /// Rest-pose bounds of the positions as stored on the grid.
    pub bounds: Aabb,
    /// Min and max projections over every cut for tighter transformed instance bounds.
    /// Direction (x,y,z) in {-1,0,1}³ has index x + 3y + 9z - 1 for positive codes.
    pub projections: [[f32; 2]; 13],
    /// Rest-pose bounding sphere of the positions, mesh space.
    pub sphere: Sphere,
    /// The grid step the mesh was cooked asking for, log2 of meters.
    pub position_step_log2: i8,
    /// The grid step `k`: positions are integers times $2^k$ meters. Coarser than
    /// [`position_step_log2`](Self::position_step_log2) only where a position needs it to fit 24
    /// bits.
    pub position_exponent: i8,
    /// Low mantissa bits a CLAS build may truncate without moving any position.
    pub clas_truncate_bits: u8,
    /// [`Self::TANGENT`], [`Self::SKIN`], [`Self::UV1`], [`Self::COLOR`], [`Self::CARDS`],
    /// [`Self::PROXY`] and [`Self::SHAPE`].
    pub attributes: u8,
    /// Cluster limits the mesh was cooked with.
    pub max_vertices: u16,
    /// The most triangles a cluster holds.
    pub max_triangles: u16,
    /// [`Section`] per material slot.
    pub sections: Span,
    /// [`Part`] table; a mesh without parts has one part covering everything.
    pub parts: Span,
    /// [`PartLevel`] per part and discrete level, part-major.
    pub part_levels: Span,
    /// [`Level`] per discrete level, finest first.
    pub levels: Span,
    /// First discrete level whose parts are merged into the body, or [`Self::NO_MERGE_LEVEL`].
    pub merge_level: u8,
    /// The discrete levels a copy picks among by their errors, from the finest on: all of them, or
    /// all but the last where that one only holds the [`Element`]s in its clusters, for copies
    /// that find no room to trace them on a run and trace no other model instead
    /// ([`ModelHeader::stand_in`](crate::model::ModelHeader::stand_in)). 0 in DAG mode.
    pub selectable_levels: u8,
    /// Zero.
    pub _pad: [u8; 2],
    /// Error from which the merged stage serves in DAG mode; infinity for none.
    pub merge_error: f32,
    /// DAG mode: [`Node`] table when the hierarchy is resident; empty when it is paged.
    pub nodes: Span,
    /// DAG mode: [`Group`] per group, in page order.
    pub groups: Span,
    /// DAG mode: [`NodePage`] per node page when the hierarchy is paged; the first is the
    /// top page, which holds the roots and every node above a leaf of a group in a pinned
    /// page, so that what the pinned pages hold is reachable from mount.
    pub node_pages: Span,
    /// DAG mode: u32 root node per (part, section), part-major, then one per section for
    /// the merged stage. A stage may cover several sections: its root sits at its first
    /// section's slot and covers clusters of all of them. [`Self::NO_ROOT`] where no stage
    /// starts.
    pub roots: Span,
    /// [`PageInfo`] per page.
    pub pages: Span,
    /// Pages `0..pinned_pages` are resident from mount.
    pub pinned_pages: u32,
    /// u32 page indices that [`PageInfo::deps`] ranges index.
    pub page_deps: Span,
    /// The sections of opaque class: a bit per section an instance can hide, below
    /// [`MAX_HIDDEN_SECTION`](crate::instance::MAX_HIDDEN_SECTION), then one for all the rest.
    pub opaque_sections: u32,
    /// The sections of dielectric or presence class, likewise.
    pub layer_sections: u32,
    /// DAG mode: f32 threshold per cut row. Row 0 is the finest cut whose clusters all sit in
    /// pinned pages, at 0 when no streamed group has an error; [`cut_thresholds`] follow.
    /// Discrete mode has a row per level and no thresholds.
    pub cut_rows: Span,
    /// Signatures of rows finer than the pinned cut, in threshold order.
    pub fine_keys: Span,
    /// The sections that emit light.
    pub emissive: SetSpans,
    /// The sections light bends or mirrors off into a caustic.
    pub casters: SetSpans,
    /// [`Frame`] per section, or none where no section's vertices left a displacement's space.
    pub frames: Span,
    /// [`MotionLevel`] per part level of a model whose joints sway in the wind, finest first, at
    /// most [`MAX_MOTION_LEVELS`]; none for other models.
    pub motion_levels: Span,
    /// [`JointMotion`] per motion level and skeleton joint, level-major.
    pub joint_motion: Span,
    /// u16 per motion level and skeleton joint, level-major: the joint it moves with at the
    /// level, itself or an ancestor its motion merged into.
    pub survivors: Span,
    /// Meters of swing a model whose joints sway loses standing still, whole: copies far enough
    /// off that it is too small to see need not sway. 0 for other models.
    pub still_arc: f32,
    /// [`JointRest`] per skeleton joint of a model whose joints sway; none for other models.
    pub joints: Span,
    /// The depth of the deepest joint in [`Self::joints`].
    pub deepest_joint: u32,
    /// A foliage proxy's ([`Self::PROXY`]): meters off per pixel at one pixel per radian, mesh
    /// space, past which an instance page's aggregate stands in for a copy, where the proxy
    /// stands in and the copy stands still (NVIDIA's forest sample's group start distance). 0 for
    /// other meshes and for proxies of plants smaller than medium, which no aggregate takes.
    pub aggregate_reach: f32,
    /// Discrete mode: [`ShapeRef`] table, the shape meshes its [`Element`]s place.
    pub shapes: Span,
    /// Discrete mode: u32 per section of each shape mesh, shape after shape in [`Self::shapes`]
    /// order: the section of this mesh it shows.
    pub shape_sections: Span,
    /// Discrete mode: [`Element`] table.
    pub elements: Span,
    /// Discrete mode: [`CardSetRef`] table, the card sets its [`Cluster::CARDS`] clusters name,
    /// one or more with [`Self::CARDS`] and none without.
    pub card_sets: Span,
    /// u32 per section of each card set, set after set in [`Self::card_sets`] order: the
    /// section of this mesh it is.
    pub card_sections: Span,
}

/// A joint's wind amplitudes in radians, after NVIDIA's foliage sample: it leans `lean` and sways
/// `sway` about the axis across the wind at full wind influence, and keeps a sway of
/// `sway_still` as the wind dies. With `end`, the far end of its shaft at its level, which a body
/// brushing through it pushes (`BoneData::objectEnd`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct JointMotion {
    /// The lean, radians at full wind influence.
    pub lean: f32,
    /// The sway that grows with the wind, radians at full wind influence.
    pub sway: f32,
    /// The sway that stays as the wind dies, radians.
    pub sway_still: f32,
    /// Model space: the mean pivot of the joints below it that the level keeps apart from it, or
    /// without any, its pivot continued as far again from its kept parent's, or without one, its
    /// pivot. Zero for a joint the level merges.
    pub end: [f32; 3],
}

/// A skeleton joint of a model whose joints sway in the wind, at rest: what NVIDIA's foliage sample
/// keeps per bone besides its amplitudes (`BoneData`), its period and phase coming from its depth
/// and whether it ends a chain.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct JointRest {
    /// The point the joint turns about, model space.
    pub pivot: [f32; 3],
    /// Its parent joint, or [`NO_PARENT`](crate::skeleton::NO_PARENT) for a root.
    pub parent: u16,
    /// Joints above it, at most 255.
    pub depth: u8,
    /// [`Self::LEAF`].
    pub flags: u8,
}

impl JointRest {
    /// The joint has no children.
    pub const LEAF: u8 = 1;
}

/// The most part levels a model's [`MeshHeader::motion_levels`] holds: a copy's state names its
/// part level in 6 bits.
pub const MAX_MOTION_LEVELS: usize = 64;

/// One part level of a model whose joints sway in the wind: a copy may take it where moving
/// its parts by their survivors' motion alone ([`MeshHeader::survivors`]) loses at most `error`
/// meters of any part's swing. A proxy has one level, at which every joint has merged into its
/// root, from whose error on it may stand in for the cards model.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MotionLevel {
    /// Meters of swing its merges lose at most; 0 on the first level, which merges nothing.
    pub error: f32,
}

/// What a section's displacement heights pass through: the symmetric stretch `V` of the linear
/// transform the cook baked into its vertices, as columns, heights being lengths of the space
/// before it. A height `h` along unit normal `n` moves a point by $V \operatorname{unit}(V n) h$,
/// and one along a unit tangent `t` by $t h / \lvert V^{-1} t \rvert$: the move in the space
/// before, taken through the transform, which `V` does to lengths and angles as the transform does
/// without its turn. A move is never longer than `h` times `V`'s largest singular value. An axis
/// `V` collapses takes no tangent move.
pub type Frame = [[f32; 3]; 3];

impl MeshHeader {
    /// A tangent per vertex.
    pub const TANGENT: u8 = 1;
    /// Four skeleton joints and weights per vertex.
    pub const SKIN: u8 = 2;
    /// A second uv set.
    pub const UV1: u8 = 4;
    /// Per vertex, four values a material reads through
    /// [`TextureBinding::vertex`](crate::material::TextureBinding::vertex); 1 without them.
    pub const COLOR: u8 = 8;
    /// Clusters of cards ([`Cluster::CARDS`]).
    pub const CARDS: u8 = 16;
    /// A foliage model's farthest form: cards over the whole model, which an instance page's
    /// aggregate gathers from its copies.
    pub const PROXY: u8 = 32;
    /// A shape: geometry the [`Element`]s of other meshes in its pack place ([`ShapeRef`]), with
    /// discrete levels and no parts, skin, motion or elements of its own.
    pub const SHAPE: u8 = 64;
    /// [`Self::merge_level`] of a mesh whose parts never merge.
    pub const NO_MERGE_LEVEL: u8 = 0xFF;
    /// [`Self::roots`] entry where no stage starts.
    pub const NO_ROOT: u32 = !0;

    /// Bytes per vertex in the attribute array.
    pub fn attr_stride(&self) -> u32 {
        attr_stride(self.attributes)
    }

    /// The grid step in meters.
    pub fn step(&self) -> f32 {
        exp2(self.position_exponent)
    }

    /// Low mantissa bits a CLAS build may truncate without moving any grid position inside
    /// `b` (mesh space): [`Self::clas_truncate_bits`] for the box of the stored positions.
    pub fn clas_truncate_bits_within(&self, b: &Aabb) -> u8 {
        // The largest cell magnitude any rounding of a coordinate in the box can reach.
        let inverse = 1.0 / f64::from(self.step());
        let largest = b
            .min
            .iter()
            .chain(&b.max)
            .map(|&x| (f64::from(x).abs() * inverse + 0.5).floor() as u32)
            .fold(0, u32::max);
        24u32.saturating_sub(largest.bit_width()) as u8
    }
}

/// One material slot of the mesh.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Section {
    /// Index into the model's material table.
    pub material_slot: u16,
    /// [`Self::ALPHA_TESTED`], [`Self::DOUBLE_SIDED`], [`Self::EMISSIVE`], [`Self::CLOSED`],
    /// [`Self::CASTER`], [`Self::SOLID`] and the [`SurfaceClass`] at [`Self::CLASS_SHIFT`].
    pub flags: u8,
    /// Zero.
    pub _pad: u8,
}

impl Section {
    /// Its material cuts the surface out where coverage is below the cutoff.
    pub const ALPHA_TESTED: u8 = 1;
    /// Its material shows back faces.
    pub const DOUBLE_SIDED: u8 = 2;
    /// Its material emits light.
    pub const EMISSIVE: u8 = 4;
    /// The [`SurfaceClass`] in bits 5-6, the same bits as [`Cluster::flags`].
    pub const CLASS_SHIFT: u8 = 5;
    /// The bits of [`Self::flags`] holding the class.
    pub const CLASS_MASK: u8 = 3 << Self::CLASS_SHIFT;
    /// On the mesh grid, its triangles use each edge as often in one direction as in the
    /// other.
    pub const CLOSED: u8 = 8;
    /// In [`MeshHeader::casters`]: a smooth dielectric or metal.
    pub const CASTER: u8 = 16;
    /// A dielectric with an interior, not thin-walled: rays stop at it, and its clusters trace
    /// their triangles before [`alpha_first`](Cluster::alpha_first) as opaque. The same bit as on
    /// [`Cluster::flags`].
    pub const SOLID: u8 = 128;

    /// The section's class, `None` for the value no class has.
    pub fn class(self) -> Option<SurfaceClass> {
        SurfaceClass::from_flags(self.flags)
    }
}

/// What a section's rays do at its surface. It sets how the section's clusters are traced
/// and rastered, and stays with the mesh: no material set changes it.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SurfaceClass {
    /// Neither dielectric nor blended: rays stop at the surface, except where alpha-tested
    /// triangles (from [`Cluster::alpha_first`]) let them through.
    Opaque = 0,
    /// A transmissive dielectric: light passes through it, and rays meet both sides.
    Dielectric = 1,
    /// The surface is partly see-through by coverage, which blends.
    Presence = 2,
}

impl SurfaceClass {
    /// The class bits of [`Section::flags`] or [`Cluster::flags`]; `None` for the value no
    /// class has.
    pub fn from_flags(flags: u8) -> Option<Self> {
        match (flags & Section::CLASS_MASK) >> Section::CLASS_SHIFT {
            0 => Some(Self::Opaque),
            1 => Some(Self::Dielectric),
            2 => Some(Self::Presence),
            _ => None,
        }
    }

    /// The bits of [`Section::flags`] and [`Cluster::flags`] holding the class.
    pub fn flags(self) -> u8 {
        (self as u8) << Section::CLASS_SHIFT
    }
}

/// A rigid part, as stored in the [`MeshHeader::parts`] table of blob 0 (not in mesh pages).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Part {
    /// Rest-pose bounds in model space; [`Aabb::EMPTY`] for a part without triangles.
    pub bounds: Aabb,
    /// The point the part turns about, model space.
    pub pivot: [f32; 3],
    /// The skeleton joint that moves the part.
    pub joint: u16,
    /// Zero.
    pub _pad: u16,
    /// The sections of its clusters with [`Cluster::ANIMATED_PART`], a bit each as in
    /// [`MeshHeader::opaque_sections`]: of every page, streamed ones too. 0 on a part that isn't
    /// animated.
    pub sections: u32,
}

/// A shape mesh ([`MeshHeader::SHAPE`]) of the same pack whose geometry a mesh's [`Element`]s
/// place, as NVIDIA's foliage sample instances a geometry its plants share. Stored in the
/// [`MeshHeader::shapes`] table of blob 0.
///
/// Meshes that place the same geometry name the same shape mesh. Each section of the shape mesh
/// shows the section of the placing mesh that [`MeshHeader::shape_sections`] names, so a copy's
/// section materials, material sets and hidden sections hold for its elements as for the rest of
/// it. Those sections ascend, so that a shape section a copy can hide
/// ([`MAX_HIDDEN_SECTION`](crate::instance::MAX_HIDDEN_SECTION)) is one it can hide on the shape
/// mesh too.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct ShapeRef {
    /// The shape mesh.
    pub mesh: AssetId,
    /// Its entries of [`MeshHeader::shape_sections`], one per section of the shape mesh.
    pub sections: Span,
    /// Zero.
    pub _pad: [u32; 2],
}

/// A card set ([`crate::cards`]) of the same pack whose cards a mesh's [`Cluster::CARDS`]
/// clusters trace and shade. Stored in the [`MeshHeader::card_sets`] table of blob 0.
///
/// Cards meshes whose cards come from the same baked geometry, such as the models of a plant
/// family sharing a leaf, name the same set. Each section of the set is the section of the naming
/// mesh that [`MeshHeader::card_sections`] names, so each mesh shades the set's cards with its
/// own materials.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct CardSetRef {
    /// The card set.
    pub set: AssetId,
    /// Its entries of [`MeshHeader::card_sections`], one per section of the set.
    pub sections: Span,
    /// Zero.
    pub _pad: [u32; 2],
}

/// A placement of a shape mesh ([`ShapeRef`]): what NVIDIA's foliage sample calls an element, a
/// shared geometry, the bone that moves it and its transform. Stored in the
/// [`MeshHeader::elements`] table of blob 0.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Element {
    /// Mesh space from its shape mesh's space: a turn, a uniform scale and a translation.
    pub placement: AffineRows,
    /// Its entry of [`MeshHeader::shapes`].
    pub shape: u32,
    /// The part whose pose moves it, or [`Self::BODY`] where it stays with the body.
    pub part: u32,
    /// The uniform scale of [`Self::placement`], which the shape mesh's level errors grow by in
    /// mesh space.
    pub scale: f32,
    /// Zero.
    pub _pad: u32,
}

impl Element {
    /// [`Self::part`] of an element that moves with the mesh as a whole.
    pub const BODY: u32 = u32::MAX;
}

/// The clusters of one part at one discrete level: a range of mesh cluster indices. Stored in
/// the [`MeshHeader::part_levels`] table of blob 0, not in mesh pages.
///
/// Mesh cluster indices count clusters page by page in page order.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct PartLevel {
    /// The part's clusters at the level.
    pub clusters: Span,
}

/// A discrete level: its simplification error and its range of mesh cluster indices.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Level {
    /// The level's simplification error, in meters.
    pub error: f32,
    /// The level's clusters.
    pub clusters: Span,
}

/// One page: the blob that holds it, the size it decodes to and its clusters' counts.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct PageInfo {
    /// Blob index within the mesh entry.
    pub blob: u32,
    /// Length the page takes once decoded ([`PageHeader::len`]).
    pub resident_len: u32,
    /// The sum of its clusters' [`Cluster::tri_count`], which with [`Self::vertex_count`] sizes
    /// the acceleration structures a streamed page builds before it loads.
    pub tri_count: u32,
    /// The sum of its clusters' [`Cluster::vertex_count`].
    pub vertex_count: u32,
    /// The number of clusters in the page.
    pub cluster_count: u16,
    /// Zero.
    pub _pad: u16,
    /// Range of [`MeshInfo::page_deps`]: the earlier pages holding the coarser clusters this
    /// page's groups simplify into, those whose [`Cluster::from_group`] is one of its groups.
    /// Empty in discrete mode.
    pub deps: Span,
}

/// A DAG hierarchy node. Traversal enters a node while its projected [`max_error`](Self::max_error)
/// is over the threshold; a leaf names a group. Stored in the [`MeshHeader::nodes`] table of blob 0
/// when the hierarchy is resident and in [`NodePage`] blobs when it is paged, not in mesh pages.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Node {
    /// Bounds every group below the node.
    pub sphere: Sphere,
    /// The largest group error below the node; infinity when a terminal group is below.
    pub max_error: f32,
    /// Children are nodes `child_first..child_first + child_count`, in one node page.
    pub child_first: u32,
    /// The number of children.
    pub child_count: u16,
    /// Zero.
    pub _pad: u16,
    /// Group index for a leaf, -1 for an internal node.
    pub group: i32,
}

/// A DAG group: clusters that stream and are replaced together. Stored in the
/// [`MeshHeader::groups`] table of blob 0, not in mesh pages.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Group {
    /// Bounds and error of the coarser geometry the group simplifies into; every cluster of the
    /// group has them as [`parent_sphere`](Cluster::parent_sphere) and
    /// [`parent_error`](Cluster::parent_error).
    pub simplified: Sphere,
    /// Infinity for a terminal group.
    pub error: f32,
    /// The page holding the group's clusters.
    pub page: u32,
    /// The group's clusters are `first_cluster..first_cluster + cluster_count` of its page.
    pub first_cluster: u16,
    /// The number of the group's clusters.
    pub cluster_count: u16,
    /// Simplification steps from the stage's source geometry.
    pub depth: u8,
    /// Zero.
    pub _pad: [u8; 3],
    /// The node page holding the group's leaf; 0, the top page, where the hierarchy is
    /// resident and for every group in a pinned page.
    pub node_page: u32,
}

/// A page of hierarchy nodes: a contiguous node range whose parents all sit in one page.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct NodePage {
    /// The page's first node.
    pub first_node: u32,
    /// The number of nodes in the page.
    pub node_count: u32,
    /// Blob index within the mesh entry; the blob holds [`node_count`](Self::node_count) [`Node`]
    /// records.
    pub blob: u32,
    /// The earlier page holding these nodes' parents; [`Self::TOP`] for the top page.
    pub parent_page: u32,
}

impl NodePage {
    /// [`Self::parent_page`] of the top page.
    pub const TOP: u32 = !0;
}

const _: () = assert!(size_of::<Node>() == 32);
const _: () = assert!(size_of::<Group>() == 36);

/// Header of a resident page.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct PageHeader {
    /// The number of [`Cluster`] records after the header.
    pub cluster_count: u32,
    /// Bytes per vertex in the attribute array ([`MeshHeader::attr_stride`]).
    pub attr_stride: u32,
    /// Byte offset of the positions.
    pub positions_offset: u32,
    /// The high halves run from here to [`attrs_offset`](Self::attrs_offset): empty, or as long as
    /// the positions.
    pub highs_offset: u32,
    /// Byte offset of the attribute array.
    pub attrs_offset: u32,
    /// Byte offset of the triangles.
    pub tris_offset: u32,
    /// Byte offset of the micromaps, which run to the end of the page.
    pub omm_offset: u32,
    /// Resident length of the page.
    pub len: u32,
    /// 4-state micromaps per subdivision level, for the micromap build.
    pub omm_usage: [u32; 13],
    /// Zero.
    pub _pad2: [u32; 3],
}

impl PageHeader {
    /// Whether the page holds high halves of its grid offsets.
    pub fn has_highs(&self) -> bool {
        self.highs_offset != self.attrs_offset
    }
}

/// One cluster record in a resident page.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Cluster {
    /// Bounds the cluster's own geometry, which [`Self::self_error`] projects from.
    pub self_sphere: Sphere,
    /// Error of the cluster's own geometry; 0 for source clusters.
    pub self_error: f32,
    /// Bounds the next coarser geometry, which [`Self::parent_error`] projects from.
    pub parent_sphere: Sphere,
    /// Error of the next coarser geometry; infinity when there is none.
    pub parent_error: f32,
    /// Bounds the cluster's rest-pose triangles for culling.
    pub cull_sphere: Sphere,
    /// Backface cone: axis and cutoff, snorm8.
    pub cone: [i8; 4],
    /// Minimum corner in grid steps.
    pub anchor: [i32; 3],
    /// Index of the cluster's first vertex in the page's position and attribute arrays; even.
    pub vertex_first: u32,
    /// Byte offset of the cluster's triangles from the page's
    /// [`tris_offset`](PageHeader::tris_offset).
    pub tri_first: u32,
    /// The number of vertices.
    pub vertex_count: u16,
    /// The number of triangles.
    pub tri_count: u8,
    /// The first alpha-tested triangle; those before it are opaque.
    pub alpha_first: u8,
    /// The cluster's [`Section`].
    pub section: u16,
    /// On clusters of [`Section::CASTER`] sections: triangles `0..flat_triangles`, all before
    /// [`alpha_first`](Self::alpha_first), have every vertex normal within [`FLAT_NORMAL`] of the
    /// face normal. 0 elsewhere.
    pub flat_triangles: u8,
    /// [`Self::ANIMATED_PART`], [`Self::MERGED`], [`Self::CARDS`], [`Self::SOLID`], the tangent set at
    /// [`Self::TANGENT_SET_SHIFT`] and the [`SurfaceClass`] at [`Section::CLASS_SHIFT`].
    pub flags: u8,
    /// Rest AABB is $(\mathit{anchor}, \mathit{anchor} + \mathit{local\_max}) \times 2^k$. Past
    /// [`LOCAL_LOW_MAX`] on an axis, the cluster's page holds high halves.
    pub local_max: [u32; 3],
    /// f16 bits, meters, each 0 or normal and rounded outward, so a device that flushes
    /// subnormal halves reads the same bound.
    pub deformation_bound: u16,
    /// f16 bits, meters: the lowest height the cluster's displacement reaches, rounded down.
    pub displacement_min: u16,
    /// f16 bits, meters: the highest height the cluster's displacement reaches, rounded up.
    pub displacement_max: u16,
    /// On a [`Self::CARDS`] cluster, its entry of [`MeshHeader::card_sets`], whose cards its
    /// micromap indices name; 0 elsewhere.
    pub card_set: u16,
    /// Per uv set, the grid its 2x16 values `q` count on: a uv is
    /// $\mathit{uv\_offset} + q \times \mathit{uv\_step}$, with [`uv_step`](Self::uv_step) a power
    /// of two and `uv_offset` a multiple of it, so every uv is exact.
    pub uv_offset: [[f32; 2]; 2],
    /// Per uv set: the grid step, a power of two.
    pub uv_step: [[f32; 2]; 2],
    /// Byte offset of the cluster's micromap block from [`omm_offset`](PageHeader::omm_offset), or
    /// [`Self::NO_OMM`].
    pub omm_first: u32,
    /// Triangle area at the cluster's own level, model space, square meters.
    pub area: f32,
    /// f16 bits, meters: on clusters of subsurface sections the smallest distance a ray cast
    /// inward from one of its triangles travels to the geometry drawn with it (infinity when
    /// none hits); 0 elsewhere. 0 or normal, rounded down.
    pub min_thickness: u16,
    /// The [`Part`] the cluster belongs to.
    pub part: u16,
    /// DAG mode: the group, in [`MeshInfo::groups`], whose simplification made the cluster, whose
    /// [`simplified`](Group::simplified) and [`error`](Group::error) are the cluster's
    /// [`self_sphere`](Self::self_sphere) and [`self_error`](Self::self_error); in discrete mode,
    /// and for the source clusters of a stage, [`Self::SOURCE`].
    pub from_group: u32,
}

impl Cluster {
    /// A cluster of a part that moves with its joint.
    pub const ANIMATED_PART: u8 = 1;
    /// A cluster of the merged stage, where the parts simplified together into the body.
    pub const MERGED: u8 = 2;
    /// Where in [`flags`](Self::flags) two bits hold what the mesh's tangents here follow:
    /// [`crate::material::Material::tangent_set`] of the section's material.
    pub const TANGENT_SET_SHIFT: u8 = 3;
    /// [`Section::SOLID`] of the cluster's section.
    pub const SOLID: u8 = Section::SOLID;
    /// A cluster of cards: every triangle names a card of its [`card_set`](Self::card_set), a
    /// 2-state micromap with shading records ([`crate::cards::CardEntry`]), and its section's
    /// material is the records' to choose.
    pub const CARDS: u8 = 4;
    /// [`Self::omm_first`] of a cluster without micromaps.
    pub const NO_OMM: u32 = !0;
    /// [`Self::from_group`] of a cluster simplified from no group.
    pub const SOURCE: u32 = !0;

    /// The cluster's class, `None` for the value no class has.
    pub fn class(&self) -> Option<SurfaceClass> {
        SurfaceClass::from_flags(self.flags)
    }

    /// Whether the cluster's grid offsets need more than their low halves.
    pub fn wide(&self) -> bool {
        self.local_max.iter().any(|&m| m > LOCAL_LOW_MAX)
    }
}

/// The largest grid offset the low halves hold.
pub const LOCAL_LOW_MAX: u32 = 0xFFFF;

/// How far a flat triangle's vertex normals lie from its face normal, as the length of their
/// difference.
pub const FLAT_NORMAL: f32 = 1e-4;

/// Whether a cluster with these errors and flags is in the cut at threshold `t` of a mesh
/// with `merge_error`: its own error at or under `t` and its parent's over it, from the
/// merged stage once `t` reaches the merge error.
pub fn in_cut(self_error: f32, parent_error: f32, flags: u8, t: f32, merge_error: f32) -> bool {
    (flags & Cluster::MERGED != 0) == (t >= merge_error) && self_error <= t && parent_error > t
}

/// `orr_scene.tables`' `cluster_hash` of one mesh cluster.
fn cluster_hash(mesh_cluster: u32) -> [u32; 2] {
    let mut a = mesh_cluster
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add(0x7f4a_7c15);
    a ^= a >> 16;
    a = a.wrapping_mul(0x85eb_ca6b);
    a ^= a >> 13;
    a = a.wrapping_mul(0xc2b2_ae35);
    a ^= a >> 16;
    let mut b = (mesh_cluster ^ 0x5bd1_e995).wrapping_mul(0x27d4_eb2f);
    b ^= b >> 15;
    b = b.wrapping_mul(0x1656_67b1);
    b ^= b >> 13;
    [a, b]
}

/// An order-independent signature of a cut's mesh cluster indices.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CutKey {
    /// Number of clusters.
    pub count: u32,
    /// Sum of both cluster hashes modulo 2^32.
    pub hash: [u32; 2],
}

impl FromIterator<u32> for CutKey {
    fn from_iter<I: IntoIterator<Item = u32>>(iter: I) -> Self {
        let mut key = Self::default();
        for c in iter {
            key.count += 1;
            let h = cluster_hash(c);
            key.hash[0] = key.hash[0].wrapping_add(h[0]);
            key.hash[1] = key.hash[1].wrapping_add(h[1]);
        }
        key
    }
}

/// The thresholds a DAG mesh with these cluster self errors takes cuts at, finest first: 0,
/// the smallest positive error and its powers of 4 up to the first at or over the largest.
pub fn cut_thresholds(errors: impl Iterator<Item = f32>) -> Vec<f32> {
    let (mut smallest, mut largest) = (f32::INFINITY, 0.0f32);
    for e in errors.filter(|e| e.is_finite() && *e > 0.0) {
        smallest = smallest.min(e);
        largest = largest.max(e);
    }
    let mut out = vec![0.0];
    let mut t = smallest;
    while t.is_finite() {
        out.push(t);
        if t >= largest {
            break;
        }
        t *= 4.0;
    }
    out
}

/// A set tree leaf holds at most this many clusters; a set no larger has no tree.
pub const SET_LEAF: u32 = 16;

/// [`ClusterSets::ranks`] entry of a section with no set.
pub const NO_RANK: u32 = !0;

/// One section's clusters in the cut of one row: a range of each [`ClusterSets`] list, and of
/// its nodes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ClusterSet {
    /// Clusters `first..first + count` of [`ClusterSets::clusters`], [`cdf`](ClusterSets::cdf) and
    /// [`index`](ClusterSets::index).
    pub first: u32,
    /// The number of clusters.
    pub count: u32,
    /// Nodes `first_node..first_node + node_count` of [`ClusterSets::nodes`]; none for a set
    /// of [`SET_LEAF`] clusters or fewer.
    pub first_node: u32,
    /// The number of nodes.
    pub node_count: u32,
    /// The section whose clusters the set holds.
    pub section: u32,
    /// The sum of the clusters' weights: area in square meters, on emissive sets times the
    /// emission texture's mean over the cluster.
    pub total: f32,
}

/// A node of a set's tree over a range of the set's clusters: a perfect binary heap, node
/// `i`'s children at $2i + 1$ and $2i + 2$, its leaves all one depth. Each node splits its
/// clusters at their median along the longest axis of their centers.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SetNode {
    /// Bounds every vertex below the node, mesh space.
    pub center: [f32; 3],
    /// Radius of the sphere around [`Self::center`].
    pub radius: f32,
    /// Octahedral 2x16 snorm ([`oct_encode`]): the axis of the cone holding the front face
    /// normals below the node.
    pub axis: u32,
    /// Cosine of the cone's half angle; -1 where faces of any direction may emit.
    pub cone_cos: f32,
    /// Positions `first..first + count` within the set.
    pub first: u32,
    /// The number of positions.
    pub count: u32,
}

/// Where blob 0 holds a [`ClusterSets`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SetSpans {
    /// Where [`ClusterSets::ranks`] lies.
    pub ranks: Span,
    /// Where [`ClusterSets::sets`] lies.
    pub sets: Span,
    /// Where [`ClusterSets::clusters`] lies.
    pub clusters: Span,
    /// Where [`ClusterSets::cdf`] lies.
    pub cdf: Span,
    /// Where [`ClusterSets::index`] lies.
    pub index: Span,
    /// Where [`ClusterSets::nodes`] lies.
    pub nodes: Span,
    /// [`ClusterSets::widest`].
    pub widest: u32,
}

/// The sets of one purpose: for each cut row, one per ranked section. A row is a discrete
/// level, or a threshold of [`MeshHeader::cut_rows`]; two rows with the same clusters share
/// their ranges.
///
/// A set's [`clusters`](Self::clusters), [`cdf`](Self::cdf) and [`index`](Self::index) ranges cover
/// one list. A cluster of zero weight is left out of it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClusterSets {
    /// Per section: its rank, or [`NO_RANK`].
    pub ranks: Vec<u32>,
    /// The set of rank `k` at row `r` is `sets[r * rank_count + k]`.
    pub sets: Vec<ClusterSet>,
    /// Mesh cluster indices in tree leaf order.
    pub clusters: Vec<u32>,
    /// Per list position: the inclusive sum of weights in fixed point, ascending by at least
    /// 1 and ending at `u32::MAX`, so a cluster's probability is its step over `u32::MAX`.
    pub cdf: Vec<u32>,
    /// (mesh cluster, position in the set), ascending by cluster.
    pub index: Vec<[u32; 2]>,
    /// Every set's tree nodes, each set's at its [`ClusterSet::first_node`].
    pub nodes: Vec<SetNode>,
    /// The most clusters one ranked section can have in any cut a copy traces, those of zero
    /// weight included: on a discrete mesh its largest level, on a DAG mesh a bound over every
    /// traversal cut.
    pub widest: u32,
}

impl ClusterSets {
    /// Sections with a set.
    pub fn rank_count(&self) -> u32 {
        self.ranks.iter().filter(|&&r| r != NO_RANK).count() as u32
    }

    fn parse(blob: &[u8], s: SetSpans) -> Result<Self> {
        Ok(Self {
            ranks: table(blob, s.ranks)?,
            sets: table(blob, s.sets)?,
            clusters: table(blob, s.clusters)?,
            cdf: table(blob, s.cdf)?,
            index: table(blob, s.index)?,
            nodes: table(blob, s.nodes)?,
            widest: s.widest,
        })
    }

    fn put(&self, out: &mut Vec<u8>) -> SetSpans {
        SetSpans {
            ranks: put_table(out, &self.ranks),
            sets: put_table(out, &self.sets),
            clusters: put_table(out, &self.clusters),
            cdf: put_table(out, &self.cdf),
            index: put_table_aligned(out, &self.index, 8),
            nodes: put_table_aligned(out, &self.nodes, 16),
            widest: self.widest,
        }
    }
}

const _: () = assert!(size_of::<Cluster>() == 156);
const _: () = assert!(size_of::<PageHeader>() == 96);

/// Blob 0 of a mesh: the header and its tables.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshInfo {
    /// The header.
    pub header: MeshHeader,
    /// The [`MeshHeader::sections`] table.
    pub sections: Vec<Section>,
    /// The [`MeshHeader::parts`] table.
    pub parts: Vec<Part>,
    /// The [`MeshHeader::part_levels`] table.
    pub part_levels: Vec<PartLevel>,
    /// The [`MeshHeader::levels`] table.
    pub levels: Vec<Level>,
    /// The [`MeshHeader::nodes`] table.
    pub nodes: Vec<Node>,
    /// The [`MeshHeader::groups`] table.
    pub groups: Vec<Group>,
    /// The [`MeshHeader::node_pages`] table.
    pub node_pages: Vec<NodePage>,
    /// The [`MeshHeader::roots`] table.
    pub roots: Vec<u32>,
    /// The [`MeshHeader::pages`] table.
    pub pages: Vec<PageInfo>,
    /// The [`MeshHeader::page_deps`] table.
    pub page_deps: Vec<u32>,
    /// The [`MeshHeader::cut_rows`] table.
    pub cut_rows: Vec<f32>,
    /// The [`MeshHeader::fine_keys`] table.
    pub fine_keys: Vec<CutKey>,
    /// The sets of the sections that emit light ([`MeshHeader::emissive`]).
    pub emissive: ClusterSets,
    /// The sets of the sections that cast caustics ([`MeshHeader::casters`]).
    pub casters: ClusterSets,
    /// A [`Frame`] per section, or none. The cook's static bake has applied them; a consumer that
    /// displaces the cooked mesh at run time passes its heights through them.
    pub frames: Vec<Frame>,
    /// The [`MeshHeader::motion_levels`] table.
    pub motion_levels: Vec<MotionLevel>,
    /// The [`MeshHeader::joint_motion`] table.
    pub joint_motion: Vec<JointMotion>,
    /// The [`MeshHeader::survivors`] table.
    pub survivors: Vec<u16>,
    /// The [`MeshHeader::joints`] table.
    pub joints: Vec<JointRest>,
    /// The [`MeshHeader::shapes`] table.
    pub shapes: Vec<ShapeRef>,
    /// The [`MeshHeader::shape_sections`] table.
    pub shape_sections: Vec<u32>,
    /// The [`MeshHeader::elements`] table.
    pub elements: Vec<Element>,
    /// The [`MeshHeader::card_sets`] table.
    pub card_sets: Vec<CardSetRef>,
    /// The [`MeshHeader::card_sections`] table.
    pub card_sections: Vec<u32>,
}

/// Whether each of `spans` names a section or more in `table`, one span after another through all
/// of it, and every one named is a section of a mesh of `sections`.
fn maps_sections(mut spans: impl Iterator<Item = Span>, table: &[u32], sections: usize) -> bool {
    let mut next = 0;
    spans.all(|s| {
        let at = s.range();
        let follows = at.start == next && !at.is_empty();
        next = at.end;
        follows
    }) && next == table.len()
        && table.iter().all(|&s| (s as usize) < sections)
}

impl MeshInfo {
    /// Reads blob 0, checking that every table lies in it.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let header: MeshHeader = read(blob, 0).ok_or(Error::Malformed("mesh header"))?;
        let sections: Vec<Section> = table(blob, header.sections)?;
        if sections.iter().any(|s| s.class().is_none()) {
            return Err(Error::Malformed("section class"));
        }
        let info = Self {
            sections,
            parts: table(blob, header.parts)?,
            part_levels: table(blob, header.part_levels)?,
            levels: table(blob, header.levels)?,
            nodes: table(blob, header.nodes)?,
            groups: table(blob, header.groups)?,
            node_pages: table(blob, header.node_pages)?,
            roots: table(blob, header.roots)?,
            pages: table(blob, header.pages)?,
            page_deps: table(blob, header.page_deps)?,
            cut_rows: table(blob, header.cut_rows)?,
            fine_keys: table(blob, header.fine_keys)?,
            emissive: ClusterSets::parse(blob, header.emissive)?,
            casters: ClusterSets::parse(blob, header.casters)?,
            frames: table(blob, header.frames)?,
            motion_levels: table(blob, header.motion_levels)?,
            joint_motion: table(blob, header.joint_motion)?,
            survivors: table(blob, header.survivors)?,
            joints: table(blob, header.joints)?,
            shapes: table(blob, header.shapes)?,
            shape_sections: table(blob, header.shape_sections)?,
            elements: table(blob, header.elements)?,
            card_sets: table(blob, header.card_sets)?,
            card_sections: table(blob, header.card_sections)?,
            header,
        };
        if usize::from(info.header.selectable_levels) > info.levels.len()
            || (info.header.selectable_levels == 0) != info.levels.is_empty()
        {
            return Err(Error::Malformed("mesh levels"));
        }
        let levels = info.motion_levels.len();
        let joints = info.survivors.len().checked_div(levels).unwrap_or(0);
        if levels > MAX_MOTION_LEVELS
            || info.joint_motion.len() != levels * joints
            || info.survivors.len() != levels * joints
            || info.joints.len() != joints
            // Parents come first, so a walk to the root ends.
            || info.joints.iter().enumerate().any(|(i, j)| {
                j.parent != crate::skeleton::NO_PARENT && usize::from(j.parent) >= i
            })
            || (joints > 0 && info.parts.iter().any(|p| usize::from(p.joint) >= joints))
            || info
                .survivors
                .chunks(joints.max(1))
                .any(|row| row.iter().any(|&s| usize::from(s) >= joints))
        {
            return Err(Error::Malformed("mesh motion levels"));
        }
        if !info.frames.is_empty() && info.frames.len() != info.sections.len() {
            return Err(Error::Malformed("mesh frames"));
        }
        if let Some((&pinned, rows)) = info.cut_rows.split_first()
            && info.fine_keys.len() != rows.iter().filter(|&&t| t < pinned).count()
        {
            return Err(Error::Malformed("mesh fine cut keys"));
        }
        // Elements are placed on discrete meshes whose copies trace their own clusters: no level
        // of a DAG holds them, and a skinned copy traces the BLAS its skinning builds.
        if !info.elements.is_empty()
            && (info.levels.is_empty() || info.header.attributes & MeshHeader::SKIN != 0)
        {
            return Err(Error::Malformed("mesh elements on a DAG or skinned mesh"));
        }
        if !maps_sections(
            info.shapes.iter().map(|s| s.sections),
            &info.shape_sections,
            info.sections.len(),
        ) || (!info.elements.is_empty()
            && info.header.merge_level != MeshHeader::NO_MERGE_LEVEL
            && usize::from(info.header.merge_level) >= info.levels.len())
            || info.elements.iter().any(|e| {
                e.shape as usize >= info.shapes.len()
                    || (e.part != Element::BODY && e.part as usize >= info.parts.len())
            })
            || !info
                .shapes
                .iter()
                .all(|s| info.shape_sections[s.sections.range()].is_sorted_by(|a, b| a < b))
        {
            return Err(Error::Malformed("mesh elements"));
        }
        let cards = info.header.attributes & MeshHeader::CARDS != 0;
        let shape = info.header.attributes & MeshHeader::SHAPE != 0;
        if !maps_sections(
            info.card_sets.iter().map(|s| s.sections),
            &info.card_sections,
            info.sections.len(),
        ) || cards == info.card_sets.is_empty()
            || cards && (shape || info.levels.is_empty())
        {
            return Err(Error::Malformed("mesh card sets"));
        }
        if shape
            && (info.levels.is_empty()
                || info.parts.len() > 1
                || info.header.attributes & MeshHeader::SKIN != 0
                || !info.motion_levels.is_empty()
                || !info.shapes.is_empty())
        {
            return Err(Error::Malformed("shape mesh"));
        }
        info.check_dag()?;
        Ok(info)
    }

    /// Checks what the runtime indexes by in the group and node page tables: groups are in
    /// page order, each group's clusters lie in its page and its leaf in a node page, the top
    /// one when its page is pinned, and the top page is the first node page and the only one
    /// without a parent.
    fn check_dag(&self) -> Result<()> {
        let pinned = self.header.pinned_pages as usize;
        if pinned > self.pages.len() {
            return Err(Error::Malformed("pinned pages"));
        }
        if !self.groups.is_sorted_by_key(|g| g.page) {
            return Err(Error::Malformed("group order"));
        }
        for (i, p) in self.node_pages.iter().enumerate() {
            if (i == 0) != (p.parent_page == NodePage::TOP)
                || (i > 0 && p.parent_page as usize >= i)
            {
                return Err(Error::Malformed("node page parents"));
            }
        }
        for g in &self.groups {
            let Some(page) = self.pages.get(g.page as usize) else {
                return Err(Error::Malformed("group page"));
            };
            if u32::from(g.first_cluster) + u32::from(g.cluster_count)
                > u32::from(page.cluster_count)
            {
                return Err(Error::Malformed("group outside its page"));
            }
            let pages = self.node_pages.len().max(1);
            if g.node_page as usize >= pages || ((g.page as usize) < pinned && g.node_page != 0) {
                return Err(Error::Malformed("group node page"));
            }
        }
        Ok(())
    }

    /// Blob 0 bytes; the header's table spans are set from the tables.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut h = self.header;
        let mut out = vec![0; size_of::<MeshHeader>()];
        h.sections = put_table(&mut out, &self.sections);
        h.parts = put_table(&mut out, &self.parts);
        h.part_levels = put_table(&mut out, &self.part_levels);
        h.levels = put_table(&mut out, &self.levels);
        h.nodes = put_table(&mut out, &self.nodes);
        h.groups = put_table(&mut out, &self.groups);
        h.node_pages = put_table(&mut out, &self.node_pages);
        h.roots = put_table(&mut out, &self.roots);
        h.pages = put_table(&mut out, &self.pages);
        h.page_deps = put_table(&mut out, &self.page_deps);
        h.cut_rows = put_table(&mut out, &self.cut_rows);
        h.fine_keys = put_table(&mut out, &self.fine_keys);
        h.emissive = self.emissive.put(&mut out);
        h.casters = self.casters.put(&mut out);
        h.frames = put_table(&mut out, &self.frames);
        h.motion_levels = put_table(&mut out, &self.motion_levels);
        h.joint_motion = put_table(&mut out, &self.joint_motion);
        h.survivors = put_table(&mut out, &self.survivors);
        h.joints = put_table(&mut out, &self.joints);
        h.shapes = put_table(&mut out, &self.shapes);
        h.shape_sections = put_table(&mut out, &self.shape_sections);
        h.elements = put_table(&mut out, &self.elements);
        h.card_sets = put_table(&mut out, &self.card_sets);
        h.card_sections = put_table(&mut out, &self.card_sections);
        out[..size_of::<MeshHeader>()].copy_from_slice(bytemuck::bytes_of(&h));
        out
    }
}

/// The [`Node`] records of a node page blob.
pub fn nodes(blob: &[u8]) -> Result<Vec<Node>> {
    if !blob.len().is_multiple_of(size_of::<Node>()) {
        return Err(Error::Malformed("node page length"));
    }
    Ok(blob
        .as_chunks::<{ size_of::<Node>() }>()
        .0
        .iter()
        .map(|&b| bytemuck::cast(b))
        .collect())
}

/// Bytes per vertex in the attribute array of a mesh with these [`MeshHeader::attributes`].
pub fn attr_stride(attributes: u8) -> u32 {
    let has = |a: u8| u32::from(attributes & a != 0);
    8 + 4 * has(MeshHeader::TANGENT)
        + 4 * has(MeshHeader::UV1)
        + 8 * has(MeshHeader::COLOR)
        + 12 * has(MeshHeader::SKIN)
}

/// Bytes a cluster of `vertices` and `triangles` takes in a resident page, its record
/// included and its micromaps not, on a page with high halves when `highs`.
pub fn cluster_resident_len(
    vertices: usize,
    triangles: usize,
    attr_stride: usize,
    highs: bool,
) -> usize {
    size_of::<Cluster>()
        + vertices.next_multiple_of(2) * (if highs { 12 } else { 6 } + attr_stride)
        + (triangles * 3).next_multiple_of(4)
}

/// Resident page `page`, which holds no high halves, with zero high halves: every region after
/// the positions moves by their length, and a micromap region keeps its [`OMM_ALIGN`]
/// alignment. An edit's copy takes them when its kernel may move vertices past 16 bits from
/// their anchors.
pub fn widen_page(page: &[u8]) -> Result<Vec<u8>> {
    let mut h = check_page(page)?;
    assert!(!h.has_highs(), "the page holds high halves");
    let highs = (h.highs_offset - h.positions_offset) as usize;
    let (at, omm, len) = (
        h.attrs_offset as usize,
        h.omm_offset as usize,
        h.len as usize,
    );
    let moved_omm = if omm < len {
        (omm + highs).next_multiple_of(OMM_ALIGN as usize)
    } else {
        omm + highs
    };
    let mut out = Vec::with_capacity(moved_omm + len - omm);
    out.extend_from_slice(&page[..at]);
    out.resize(at + highs, 0);
    out.extend_from_slice(&page[at..omm]);
    out.resize(moved_omm, 0);
    out.extend_from_slice(&page[omm..]);
    h.attrs_offset += highs as u32;
    h.tris_offset += highs as u32;
    h.omm_offset = moved_omm as u32;
    h.len = out.len() as u32;
    out[..size_of::<PageHeader>()].copy_from_slice(bytemuck::bytes_of(&h));
    Ok(out)
}

fn exp2(k: i8) -> f32 {
    f32::from_bits(((i32::from(k) + 127) as u32) << 23)
}

/// One page for `orr_pack.page_codec`, which decodes a stored page on the GPU into the bytes
/// [`decode_page`] writes. Addresses are device addresses, both 4-aligned;
/// [`resident_capacity`](Self::resident_capacity) is the bytes the page may take at
/// [`resident`](Self::resident).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StoredPage {
    /// Device address of the stored page.
    pub stored: u64,
    /// Device address to write the resident page at.
    pub resident: u64,
    /// Length of the stored page.
    pub stored_len: u32,
    /// The bytes the page may take at [`Self::resident`].
    pub resident_capacity: u32,
}

/// Where the regions of a resident page lie.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PageLayout {
    /// The number of clusters.
    pub cluster_count: u32,
    /// Byte offset of the positions.
    pub positions_offset: u32,
    /// Byte offset of the high halves of the grid offsets; equal to [`Self::attrs_offset`] when the
    /// page has none.
    pub highs_offset: u32,
    /// Byte offset of the attribute array.
    pub attrs_offset: u32,
    /// Bytes per vertex in the attribute array.
    pub attr_stride: u32,
    /// Byte offset of the triangles.
    pub tris_offset: u32,
    /// Byte offset of the micromaps.
    pub omm_offset: u32,
    /// Resident length of the page.
    pub len: u32,
}

impl PageLayout {
    fn of(h: &PageHeader) -> Self {
        Self {
            cluster_count: h.cluster_count,
            positions_offset: h.positions_offset,
            highs_offset: h.highs_offset,
            attrs_offset: h.attrs_offset,
            attr_stride: h.attr_stride,
            tris_offset: h.tris_offset,
            omm_offset: h.omm_offset,
            len: h.len,
        }
    }
}

/// Checks the regions a page header names; returns the vertex slots and the bytes of the
/// triangle region.
fn layout(h: &PageHeader) -> Result<(usize, usize)> {
    let bad = |what| Err(Error::Malformed(what));
    let n = h.cluster_count as usize;
    let regions_ordered = h.positions_offset as usize
        == size_of::<PageHeader>() + n * size_of::<Cluster>()
        && h.highs_offset >= h.positions_offset
        && h.attrs_offset >= h.highs_offset
        && h.tris_offset >= h.attrs_offset
        && h.omm_offset >= h.tris_offset
        && h.len >= h.omm_offset
        && (h.len - (h.attrs_offset - h.highs_offset)) as usize <= PAGE_MAX;
    let aligned = h.attr_stride.is_multiple_of(4)
        && h.highs_offset.is_multiple_of(4)
        && h.attrs_offset.is_multiple_of(4)
        && h.omm_offset.is_multiple_of(4);
    if !regions_ordered || h.attr_stride < 8 || !aligned {
        return bad("page regions");
    }
    let positions = (h.highs_offset - h.positions_offset) as usize;
    let highs = (h.attrs_offset - h.highs_offset) as usize;
    let slots = positions / 6;
    if slots * 6 != positions
        || (highs != 0 && highs != positions)
        || slots * h.attr_stride as usize != (h.tris_offset - h.attrs_offset) as usize
    {
        return bad("page vertex arrays");
    }
    Ok((slots, (h.omm_offset - h.tris_offset) as usize))
}

/// Checks cluster `c`'s ranges against the page and against `prev`, the cluster before it:
/// clusters take their vertex slots and triangle bytes in order, so no two overlap.
fn check_cluster(c: &Cluster, prev: Option<&Cluster>, slots: usize, tris_len: usize) -> Result<()> {
    let (v0, vn) = (c.vertex_first as usize, usize::from(c.vertex_count));
    let (t0, tn) = (c.tri_first as usize, usize::from(c.tri_count));
    if !v0.is_multiple_of(2) || v0 + vn > slots || !t0.is_multiple_of(4) || t0 + tn * 3 > tris_len {
        return Err(Error::Malformed("cluster outside its page"));
    }
    if let Some(p) = prev {
        let vertices_end =
            p.vertex_first as usize + usize::from(p.vertex_count).next_multiple_of(2);
        let tris_end = p.tri_first as usize + (usize::from(p.tri_count) * 3).next_multiple_of(4);
        if v0 < vertices_end || t0 < tris_end {
            return Err(Error::Malformed("clusters overlap"));
        }
    }
    if c.alpha_first > c.tri_count || c.flat_triangles > c.alpha_first {
        return Err(Error::Malformed("cluster triangle counts"));
    }
    if c.class().is_none() {
        return Err(Error::Malformed("cluster class"));
    }
    Ok(())
}

/// Checks a resident page: its regions, every cluster's ranges and triangle corners.
fn check_page(p: &[u8]) -> Result<PageHeader> {
    let Some(h) = read::<PageHeader>(p, 0) else {
        return Err(Error::Malformed("page shorter than its header"));
    };
    let (slots, tris_len) = layout(&h)?;
    if h.len as usize != p.len() {
        return Err(Error::Malformed("page regions"));
    }
    let mut prev = None;
    for i in 0..h.cluster_count as usize {
        let c: Cluster = read(p, size_of::<PageHeader>() + i * size_of::<Cluster>()).unwrap();
        check_cluster(&c, prev.as_ref(), slots, tris_len)?;
        prev = Some(c);
        let vn = usize::from(c.vertex_count);
        let tris = &p[(h.tris_offset + c.tri_first) as usize..][..usize::from(c.tri_count) * 3];
        if tris.iter().any(|&v| usize::from(v) >= vn) {
            return Err(Error::Malformed("triangle corner outside its cluster"));
        }
    }
    Ok(h)
}

/// CPU reader over a resident page, mirroring the GPU loaders.
pub struct PageView<'a> {
    page: &'a [u8],
    header: PageHeader,
    step: f32,
    /// The mesh's [`MeshHeader::attributes`].
    attributes: u8,
}

impl<'a> PageView<'a> {
    /// Checks the page like [`decode_page`].
    pub fn new(page: &'a [u8], mesh: &MeshHeader) -> Result<Self> {
        let header = check_page(page)?;
        if header.attr_stride != mesh.attr_stride() {
            return Err(Error::Malformed("page attribute stride"));
        }
        Ok(Self {
            page,
            header,
            step: mesh.step(),
            attributes: mesh.attributes,
        })
    }

    /// The number of clusters in the page.
    pub fn cluster_count(&self) -> u32 {
        self.header.cluster_count
    }

    /// Cluster record `i`. Panics if `i` is not below [`Self::cluster_count`].
    pub fn cluster(&self, i: u32) -> Cluster {
        assert!(i < self.header.cluster_count);
        read(
            self.page,
            size_of::<PageHeader>() + i as usize * size_of::<Cluster>(),
        )
        .unwrap()
    }

    /// Grid offset of a vertex from its cluster's anchor.
    pub fn local(&self, c: &Cluster, v: u32) -> [u32; 3] {
        let h = &self.header;
        let low: [u16; 3] = self.vertex(h.positions_offset, 6, c, v);
        let high: [u16; 3] = if h.has_highs() {
            self.vertex(h.highs_offset, 6, c, v)
        } else {
            [0; 3]
        };
        [0, 1, 2].map(|a| u32::from(low[a]) | u32::from(high[a]) << 16)
    }

    /// Grid position of a vertex: `anchor + local`, wrapping as the GPU's does.
    pub fn grid(&self, c: &Cluster, v: u32) -> [i32; 3] {
        let local = self.local(c, v);
        [0, 1, 2].map(|a| c.anchor[a].wrapping_add_unsigned(local[a]))
    }

    /// Mesh-space position of a vertex; exact, since grid values fit 24 bits.
    pub fn position(&self, c: &Cluster, v: u32) -> [f32; 3] {
        self.grid(c, v).map(|g| g as f32 * self.step)
    }

    /// Unit normal of a vertex.
    pub fn normal(&self, c: &Cluster, v: u32) -> [f32; 3] {
        oct_decode(self.attr(c, v, 0))
    }

    /// Tangent xyz and bitangent sign, when the mesh has tangents.
    pub fn tangent(&self, c: &Cluster, v: u32) -> Option<[f32; 4]> {
        self.has(MeshHeader::TANGENT)
            .then(|| oct_decode_tangent(self.attr(c, v, 4)))
    }

    /// The color stream of a vertex, 1 without [`MeshHeader::COLOR`].
    pub fn color(&self, c: &Cluster, v: u32) -> [f32; 4] {
        if !self.has(MeshHeader::COLOR) {
            return [1.0; 4];
        }
        let at = attr_stride(self.attributes & !(MeshHeader::SKIN | MeshHeader::COLOR));
        let [x, y] = [self.attr(c, v, at), self.attr(c, v, at + 4)];
        [x & 0xFFFF, x >> 16, y & 0xFFFF, y >> 16].map(|h| half::f16::from_bits(h as u16).to_f32())
    }

    /// Uv `set` of a vertex. Panics on set 1 when the mesh has no [`MeshHeader::UV1`].
    pub fn uv(&self, c: &Cluster, v: u32, set: usize) -> [f32; 2] {
        assert!(
            set == 0 || self.has(MeshHeader::UV1),
            "the mesh has no uv set {set}"
        );
        // Uv sets follow the normal and tangent words.
        let at = attr_stride(self.attributes & MeshHeader::TANGENT) - 4 + 4 * set as u32;
        let q = self.attr(c, v, at);
        let q = [q & 0xFFFF, q >> 16];
        [0, 1].map(|a| c.uv_offset[set][a] + q[a] as f32 * c.uv_step[set][a])
    }

    /// Skeleton joints of a vertex, when the mesh has [`MeshHeader::SKIN`].
    pub fn joints(&self, c: &Cluster, v: u32) -> Option<[u8; 4]> {
        self.has(MeshHeader::SKIN)
            .then(|| self.attr(c, v, self.skin_at()).to_le_bytes())
    }

    /// Weights of [`Self::joints`], whose codes sum to 65535.
    pub fn weights(&self, c: &Cluster, v: u32) -> Option<[f32; 4]> {
        self.has(MeshHeader::SKIN).then(|| {
            let at = self.skin_at();
            let [a, b] = [self.attr(c, v, at + 4), self.attr(c, v, at + 8)];
            [a, a >> 16, b, b >> 16].map(|q| unorm16(q as u16))
        })
    }

    /// Skin words come last.
    fn skin_at(&self) -> u32 {
        attr_stride(self.attributes & !MeshHeader::SKIN)
    }

    fn has(&self, attribute: u8) -> bool {
        self.attributes & attribute != 0
    }

    /// Cluster-local corners of triangle `t`. Panics if `t` is not below the cluster's
    /// [`Cluster::tri_count`].
    pub fn triangle(&self, c: &Cluster, t: u32) -> [u8; 3] {
        assert!(t < u32::from(c.tri_count));
        let at = (self.header.tris_offset + c.tri_first + t * 3) as usize;
        self.page[at..at + 3].try_into().unwrap()
    }

    /// Micromap index of triangle `t`: an entry of the page's [`Micromaps`], or negative for a
    /// special index. `None` for opaque triangles (before [`alpha_first`](Cluster::alpha_first))
    /// and clusters without micromaps.
    pub fn omm_index(&self, c: &Cluster, t: u32) -> Option<i16> {
        assert!(t < u32::from(c.tri_count));
        let alpha = u32::from(c.alpha_first);
        if c.omm_first == Cluster::NO_OMM || t < alpha {
            return None;
        }
        let at = [self.header.omm_offset, c.omm_first, 2 * (t - alpha)]
            .map(|o| o as usize)
            .iter()
            .sum();
        Some(read(self.page, at).expect("micromap index outside the page"))
    }

    fn attr(&self, c: &Cluster, v: u32, at: u32) -> u32 {
        let base = self.header.attrs_offset + at;
        self.vertex(base, self.header.attr_stride, c, v)
    }

    fn vertex<T: Pod>(&self, base: u32, stride: u32, c: &Cluster, v: u32) -> T {
        assert!(v < u32::from(c.vertex_count));
        read(self.page, (base + (c.vertex_first + v) * stride) as usize).unwrap()
    }
}

/// Linear blend skinning of a cluster's vertices: vertex `i` lands in `out[i]` at
/// $\sum_k \mathit{weight}_k \times (\mathit{palette}[\mathit{joint}_k] \times \mathit{position})$,
/// in mesh space. `palette` holds the skinning matrices
/// ([`crate::skeleton::SkeletonInfo::palette`]).
///
/// Panics if the mesh has no [`MeshHeader::SKIN`], a vertex names a joint past `palette`,
/// or `out` is shorter than the cluster's vertices.
pub fn skin(view: &PageView<'_>, c: &Cluster, palette: &[Affine3], out: &mut [[f32; 3]]) {
    assert!(view.has(MeshHeader::SKIN), "the mesh has no skin");
    let n = usize::from(c.vertex_count);
    for (v, o) in (0..).zip(&mut out[..n]) {
        let p = Vec3::from(view.position(c, v));
        let joints = view.joints(c, v).unwrap();
        let weights = view.weights(c, v).unwrap();
        let mut sum = Vec3::ZERO;
        for (j, w) in joints.into_iter().zip(weights) {
            if w > 0.0 {
                sum += w * palette[usize::from(j)].transform_point3(p);
            }
        }
        *o = sum.to_array();
    }
}

/// The value of unorm16 code `q`, $q \times (1 / 65535)$: a product, which rounds alike on every
/// device where a division need not, and takes 65535 to exactly 1. `orr_shaders.packing`'s
/// `unpack_unorm4x16`.
pub fn unorm16(q: u16) -> f32 {
    f32::from(q) * (1.0 / 65535.0)
}

/// Octahedral encoding of a unit vector as 2x16 snorm in one u32, x low: `orr_shaders.packing`'s
/// `oct_encode_snorm16`.
pub fn oct_encode(n: [f32; 3]) -> u32 {
    let [x, y] = oct_wrap(n).map(|v| snorm(v, 32767.0));
    (x & 0xFFFF) | y << 16
}

/// Decodes [`oct_encode`]'s form to a unit vector.
pub fn oct_decode(e: u32) -> [f32; 3] {
    let lane = |h: u32| (f32::from(h as u16 as i16) / 32767.0).max(-1.0);
    oct_unwrap([lane(e), lane(e >> 16)])
}

/// Octahedral encoding of a unit tangent and its bitangent sign in one u32: x as 16-bit snorm in
/// bits 0-15, the sign in bit 16 (set for -1), y as 15-bit snorm (to 16383) in bits 17-31.
/// `orr_shaders.packing`'s `oct_encode_tangent`.
pub fn oct_encode_tangent(t: [f32; 3], sign: f32) -> u32 {
    let [x, y] = oct_wrap(t);
    (snorm(x, 32767.0) & 0xFFFF) | u32::from(sign < 0.0) << 16 | snorm(y, 16383.0) << 17
}

/// Xyz and the bitangent sign of an [`oct_encode_tangent`] code.
pub fn oct_decode_tangent(e: u32) -> [f32; 4] {
    let x = (f32::from(e as u16 as i16) / 32767.0).max(-1.0);
    let y = (((e as i32) >> 17) as f32 / 16383.0).max(-1.0);
    let [tx, ty, tz] = oct_unwrap([x, y]);
    [tx, ty, tz, if e & 1 << 16 != 0 { -1.0 } else { 1.0 }]
}

/// The point of the octahedral square for unit `n`.
fn oct_wrap(n: [f32; 3]) -> [f32; 2] {
    let l = n[0].abs() + n[1].abs() + n[2].abs();
    let (x, y) = (n[0] / l, n[1] / l);
    if n[2] < 0.0 {
        [(1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y)]
    } else {
        [x, y]
    }
}

/// The unit vector of a point of the octahedral square.
fn oct_unwrap([mut x, mut y]: [f32; 2]) -> [f32; 3] {
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        (x, y) = ((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y));
    }
    let inv = 1.0 / (x * x + y * y + z * z).sqrt();
    [x * inv, y * inv, z * inv]
}

/// $\operatorname{round}(\operatorname{clamp}(v, -1, 1) \times \mathit{max})$ as two's complement
/// bits.
fn snorm(v: f32, max: f32) -> u32 {
    ((v.clamp(-1.0, 1.0) * max).round() as i32).cast_unsigned()
}

fn sign(v: f32) -> f32 {
    if v >= 0.0 { 1.0 } else { -1.0 }
}
