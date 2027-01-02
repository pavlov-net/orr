//! Physics class: the rigid bodies, colliders and joints of a cooked source or of one of its
//! models, in one mount blob ([`PhysicsInfo`]), as any physics engine can build them.
//!
//! Lengths are meters, masses kilograms, times seconds and angles radians, Y is up, and no record
//! carries a scale: what the source scales is in the numbers. The records stand in the entry's
//! space: scene space for a source's own entry, [`names::physics`](crate::names::physics) of the
//! source, which holds every body the source places, and the model's space for a model's, which
//! holds what one copy of the model does, so a consumer can add more copies of it. What the
//! copies of an instancer inside the model hold is in the entry of that instancer's prototype.
//!
//! The entries of a source share its [`worlds`](PhysicsInfo::worlds),
//! [`materials`](PhysicsInfo::materials), [`groups`](PhysicsInfo::groups) and
//! [`filters`](PhysicsInfo::filters): each holds the same tables, so an index of one entry means
//! the same in the others.
//!
//! Records name what they are made of in the source, such as a USD prim path, and each other by
//! index. A [`Body`] moves the models it lists, and [`Shape`]s are what it collides with; a shape
//! of no body stands still. Triangle and hull geometry is an entry of its own
//! ([`collision`](crate::collision)).
//!
//! [`PhysicsInfo::to_bytes`] writes the blob and [`PhysicsInfo::parse`] reads it; its records are
//! private to this crate.

use bytemuck::{Pod, Zeroable};
use orr_math::{Affine3, DVec3, Quat, Vec3};

use crate::blob::{Strings, append, ascending, put_table, read, slice, string, table};
use crate::sound::SoundMaterial;
use crate::{AffineRows, AssetId, Error, Result, Span};

/// The physics class's format version, the [`Entry::schema`](crate::Entry::schema) of its
/// entries.
pub const SCHEMA: u16 = 3;

/// An index that names nothing.
const NONE: u32 = u32::MAX;

// The header's spans name tables in the same blob: `first` is a byte offset and `count` a record
// count. Spans in records index other tables, `first` the first index, and strings are spans of
// the string table's UTF-8 bytes. An index of [`NONE`] is an absent one.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PhysicsHeader {
    worlds: Span,
    materials: Span,
    bodies: Span,
    shapes: Span,
    joints: Span,
    /// Group names, a [`Span`] of the string table each.
    groups: Span,
    filters: Span,
    excluded: Span,
    /// The models bodies move, a [`BodyModelRecord`] each.
    models: Span,
    follows: Span,
    /// The indices records name: the materials of shapes, the shapes of joints, the groups and
    /// filters of filters.
    indices: Span,
    drives: Span,
    /// An [`AssetId`] each.
    rest_sources: Span,
    strings: Span,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WorldRecord {
    name: Span,
    gravity: [f32; 3],
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MaterialRecord {
    name: Span,
    static_friction: f32,
    dynamic_friction: f32,
    restitution: f32,
    sound: u8,
    /// Whether it has a surface.
    surface: u8,
    _pad: [u8; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PoseRecord {
    position: [f64; 3],
    rotation: [f32; 4],
}

impl From<Pose> for PoseRecord {
    fn from(p: Pose) -> Self {
        Self {
            position: p.position.to_array(),
            rotation: p.rotation.to_array(),
        }
    }
}

impl From<PoseRecord> for Pose {
    fn from(p: PoseRecord) -> Self {
        Self {
            position: DVec3::from_array(p.position),
            rotation: Quat::from_array(p.rotation),
        }
    }
}

/// `BodyRecord::flags`: a [`BodyKind::Kinematic`] body.
const BODY_KINEMATIC: u32 = 1;
/// `BodyRecord::flags`: [`Body::starts_asleep`].
const BODY_ASLEEP: u32 = 2;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BodyRecord {
    pose: PoseRecord,
    name: Span,
    partition: u32,
    world: u32,
    flags: u32,
    follow: u32,
    models: Span,
    mass: f32,
    center_of_mass: [f32; 3],
    inertia: [f32; 3],
    _pad: u32,
    inertia_rotation: [f32; 4],
    linear_velocity: [f32; 3],
    angular_velocity: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BodyModelRecord {
    model: AssetId,
    placement: AffineRows,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FollowRecord {
    /// Entry space from the skeleton's: the translation apart from the linear part, a column at
    /// a time.
    position: [f64; 3],
    linear: [[f32; 3]; 3],
    joint: u32,
    offset: AffineRows,
    skeleton: AssetId,
}

/// `ShapeRecord::kind`.
const SHAPE_SPHERE: u32 = 1;
const SHAPE_BOX: u32 = 2;
const SHAPE_CAPSULE: u32 = 3;
const SHAPE_CYLINDER: u32 = 4;
const SHAPE_PLANE: u32 = 5;
const SHAPE_MESH: u32 = 6;
const SHAPE_DOUBLE_SIDED_MESH: u32 = 7;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ShapeRecord {
    pose: PoseRecord,
    name: Span,
    body: u32,
    partition: u32,
    world: u32,
    filter: u32,
    follow: u32,
    kind: u32,
    /// Indices into the index table.
    materials: Span,
    /// [`SHAPE_SPHERE`]: the radius. [`SHAPE_BOX`]: the half extents. [`SHAPE_CAPSULE`] and
    /// [`SHAPE_CYLINDER`]: the half height, the bottom's radius and the top's. The rest are 0.
    size: [f32; 3],
    _pad: u32,
    /// Of the mesh kinds, else [`AssetId::NONE`].
    geometry: AssetId,
}

/// `JointRecord::kind`.
const JOINT_FIXED: u32 = 1;
const JOINT_REVOLUTE: u32 = 2;
const JOINT_PRISMATIC: u32 = 3;
const JOINT_SPHERICAL: u32 = 4;
const JOINT_DISTANCE: u32 = 5;
const JOINT_SIX_AXIS: u32 = 6;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct JointRecord {
    frames: [PoseRecord; 2],
    name: Span,
    bodies: [u32; 2],
    partition: u32,
    collides: u32,
    break_force: f32,
    break_torque: f32,
    kind: u32,
    /// Indices into the drive table: none or one for [`JOINT_REVOLUTE`] and [`JOINT_PRISMATIC`].
    drives: Span,
    /// Indices into the index table.
    held_to: Span,
    _pad: u32,
    /// [`JOINT_REVOLUTE`] and [`JOINT_PRISMATIC`]: the limit in the first. [`JOINT_SPHERICAL`]:
    /// the two cone angles as the `high` of the first two. [`JOINT_DISTANCE`]: the distance in
    /// the first. [`JOINT_SIX_AXIS`]: along x, y and z, about them, and the distance. The rest
    /// are 0.
    limits: [[f32; 2]; 7],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DriveRecord {
    /// Of a [`JOINT_SIX_AXIS`] joint: 0 to 2 along x, y and z, 3 to 5 about them.
    axis: u32,
    /// 1 for [`Drive::acceleration`].
    acceleration: u32,
    target_position: f32,
    target_velocity: f32,
    stiffness: f32,
    damping: f32,
    max_force: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FilterRecord {
    /// Indices into the index table.
    groups: Span,
    ignores: Span,
}

/// `ColliderRecord::kind`.
const COLLIDER_BODY: u32 = 1;
const COLLIDER_SHAPE: u32 = 2;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ColliderRecord {
    kind: u32,
    index: u32,
}

/// A place and a turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// Meters.
    pub position: DVec3,
    /// A unit quaternion.
    pub rotation: Quat,
}

impl Pose {
    /// The origin, unturned.
    pub const IDENTITY: Self = Self {
        position: DVec3::ZERO,
        rotation: Quat::IDENTITY,
    };
}

/// A simulation bodies and shapes belong to, such as a USD `PhysicsScene`.
#[derive(Clone, Debug, PartialEq)]
pub struct World {
    /// The name of what states it in the source.
    pub name: String,
    /// Acceleration, m/s².
    pub gravity: Vec3,
}

/// What a shape is made of.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    /// The name of what states it in the source.
    pub name: String,
    /// How it rubs and bounces; `None` for the consumer's own, where the source says only how the
    /// shape looks.
    pub surface: Option<Surface>,
    /// What it sounds like when something hits it or walks on it.
    pub sound: SoundMaterial,
}

/// How a [`Material`] rubs and bounces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    /// The friction coefficient between surfaces at rest.
    pub static_friction: f32,
    /// The friction coefficient between sliding surfaces.
    pub dynamic_friction: f32,
    /// The share of the approach speed a contact returns, 0 for none and 1 for all.
    pub restitution: f32,
}

/// What moves a body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    /// Forces, contacts and joints.
    Dynamic,
    /// The consumer or an animation: it pushes dynamic bodies, and nothing pushes it.
    Kinematic,
}

/// A rigid body. Its space is unscaled, and its [`pose`](Self::pose) takes it to the entry's.
#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    /// The name of what states it in the source. The copies an instancer places of one body
    /// start with the instancer's name and the copy's index in brackets.
    pub name: String,
    /// Index into [`LayoutInfo::partitions`](crate::layout::LayoutInfo::partitions) of the
    /// partition that holds it; 0 in a model's entry.
    pub partition: u32,
    /// Index into [`PhysicsInfo::worlds`]; `None` where the source has none.
    pub world: Option<u32>,
    /// What moves it.
    pub kind: BodyKind,
    /// It starts at rest, until something disturbs it.
    pub starts_asleep: bool,
    /// Where it starts.
    pub pose: Pose,
    /// Its mass, above 0.
    pub mass: f32,
    /// In its space.
    pub center_of_mass: Vec3,
    /// The moments of inertia about the center of mass along the principal axes, kg·m².
    pub inertia: Vec3,
    /// The turn from the principal axes to its space.
    pub inertia_rotation: Quat,
    /// The velocity of its center of mass at the start, in the entry's space, m/s.
    pub linear_velocity: Vec3,
    /// Its angular velocity at the start, in the entry's space, rad/s.
    pub angular_velocity: Vec3,
    /// The models it carries. What the clips of an animated prim move isn't among them, nor is
    /// what is skinned: the skeleton moves these.
    pub models: Vec<BodyModel>,
    /// The joint of a skeleton the body stands for: a kinematic body follows it, and a dynamic one
    /// moves it, as part of a ragdoll. `None` for a body of no joint.
    pub follow: Option<Follow>,
}

/// A model a body carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyModel {
    /// The model.
    pub model: AssetId,
    /// The body's space from the one the model entry is cooked in, scale included. That is the
    /// skeleton's space for a model that has one, as in the instance pages that place it.
    pub placement: Affine3,
}

/// The joint of a skeleton that a body, or a shape of no body, stands for. With $J(t)$ the joint's
/// transform in skeleton space
/// ([`SkeletonInfo::model_pose`](crate::skeleton::SkeletonInfo::model_pose)) at time $t$, it
/// stands at the rotation and position of $\mathit{placement}\,J(t)\,\mathit{offset}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Follow {
    /// The skeleton.
    pub skeleton: AssetId,
    /// Index of the joint.
    pub joint: u32,
    /// The joint's space from that of what stands for it.
    pub offset: Affine3,
    /// The placement, the entry's space from the skeleton's: its linear part, scale included.
    pub linear: orr_math::Mat3,
    /// The placement's translation.
    pub position: DVec3,
}

/// A collider: geometry at a [`pose`](Self::pose) in its body's space, or in the entry's where
/// it has none.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// The name of what states it in the source, as [`Body::name`]. The spheres of one point
    /// cloud share it.
    pub name: String,
    /// Index into [`PhysicsInfo::bodies`]; `None` for a shape that stands still.
    pub body: Option<u32>,
    /// As [`Body::partition`].
    pub partition: u32,
    /// As [`Body::world`]: its body's where it has one.
    pub world: Option<u32>,
    /// Where it stands.
    pub pose: Pose,
    /// What it is.
    pub geometry: Geometry,
    /// Indices into [`PhysicsInfo::materials`], `None` for the consumer's own: one per material
    /// slot of a triangle mesh, and one for any other geometry.
    pub materials: Vec<Option<u32>>,
    /// Index into [`PhysicsInfo::filters`].
    pub filter: u32,
    /// The joint that moves a shape of no body without giving what it touches its velocity.
    pub follow: Option<Follow>,
}

/// The geometry of a [`Shape`], in its own space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Geometry {
    /// A ball around the origin.
    Sphere {
        /// Meters.
        radius: f32,
    },
    /// A box around the origin.
    Box {
        /// Half its edges along x, y and z, meters; one is 0 for a box around a flat mesh.
        half_extents: Vec3,
    },
    /// The hull of two balls at `half_height` up and down the y axis.
    Capsule {
        /// Meters.
        half_height: f32,
        /// The radius of the ball below, meters.
        bottom: f32,
        /// The radius of the ball above, meters.
        top: f32,
    },
    /// The hull of two disks across the y axis at `half_height` up and down it: a cylinder, or a
    /// cone where one of them is a point.
    Cylinder {
        /// Meters.
        half_height: f32,
        /// The radius of the disk below, meters.
        bottom: f32,
        /// The radius of the disk above, meters.
        top: f32,
    },
    /// Everything below y = 0.
    Plane,
    /// Triangles or convex hulls, in an entry of their own.
    Mesh {
        /// The [`CollisionGeometry`](crate::collision::CollisionGeometry).
        geometry: AssetId,
        /// The source shows both sides of its triangles.
        double_sided: bool,
    },
}

/// A joint, which holds a frame of one body to a frame of another. The second frame's place and
/// turn in the first are what its limits bound and its drives act on.
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    /// The name of what states it in the source, as [`Body::name`].
    pub name: String,
    /// Indices into [`PhysicsInfo::bodies`]; `None`, for at most one, holds the other body to
    /// the entry's space.
    pub bodies: [Option<u32>; 2],
    /// Its frame in the space of each body, or in the entry's.
    pub frames: [Pose; 2],
    /// As [`Body::partition`].
    pub partition: u32,
    /// The shapes of no body that it holds its body to, indices into [`PhysicsInfo::shapes`] in
    /// order. Empty where it holds two bodies, or one to nothing that collides.
    pub held_to: Vec<u32>,
    /// What it holds collides with each other: its two bodies, or its body with
    /// [`held_to`](Self::held_to).
    pub collides: bool,
    /// Newtons past which it breaks; infinite for never.
    pub break_force: f32,
    /// Newton meters past which it breaks; infinite for never.
    pub break_torque: f32,
    /// What it leaves free.
    pub kind: JointKind,
}

/// What a [`Joint`] leaves free.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointKind {
    /// Nothing.
    Fixed,
    /// A turn about the frames' x axis, radians.
    Revolute {
        /// The turns it allows.
        limit: Limit,
        /// What drives it.
        drive: Option<Drive>,
    },
    /// A slide along the frames' x axis, meters.
    Prismatic {
        /// The positions it allows.
        limit: Limit,
        /// What drives it.
        drive: Option<Drive>,
    },
    /// Every turn: the x axis swings in a cone, and twists freely.
    Spherical {
        /// The most it swings toward y and toward z, radians; infinite for no limit.
        cone: [f32; 2],
    },
    /// Every turn and slide that keeps the frames' origins this far apart, meters.
    Distance {
        /// The distances it allows.
        limit: Limit,
    },
    /// What each axis allows.
    SixAxis {
        /// Slides along x, y and z, meters.
        linear: [Axis; 3],
        /// Turns about x, y and z, radians.
        angular: [Axis; 3],
        /// The distances between the frames' origins it allows, meters.
        distance: Limit,
    },
}

/// One axis of a [`JointKind::SixAxis`] joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    /// The positions it allows.
    pub limit: Limit,
    /// What drives it.
    pub drive: Option<Drive>,
}

impl Axis {
    /// No limit and no drive.
    pub const FREE: Self = Self {
        limit: Limit::FREE,
        drive: None,
    };
}

/// The range a joint keeps a position in, its ends infinite where it has none. `low` is at most
/// `high`, and where the two are one the axis is locked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limit {
    /// The least.
    pub low: f32,
    /// The most.
    pub high: f32,
}

impl Limit {
    /// No limit.
    pub const FREE: Self = Self {
        low: f32::NEG_INFINITY,
        high: f32::INFINITY,
    };

    /// Held where the frames meet.
    pub const LOCKED: Self = Self {
        low: 0.0,
        high: 0.0,
    };
}

/// A spring and damper that drive an axis of a joint with
/// $\mathit{stiffness}\,(\mathit{target\_position} - p) +
/// \mathit{damping}\,(\mathit{target\_velocity} - v)$, in the axis's meters or radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    /// It gives an acceleration, whatever the bodies' masses, rather than a force or torque.
    pub acceleration: bool,
    /// The position it drives to.
    pub target_position: f32,
    /// The velocity it drives to.
    pub target_velocity: f32,
    /// Per meter or radian off the target.
    pub stiffness: f32,
    /// Per meter or radian per second off the target.
    pub damping: f32,
    /// The most force, N, or torque, N·m, it applies; infinite for no limit.
    pub max_force: f32,
}

/// What the shapes that share it collide with, by the groups they are in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Filter {
    /// Indices into [`PhysicsInfo::groups`], ascending.
    pub groups: Vec<u32>,
    /// Indices into [`PhysicsInfo::filters`], ascending, of those whose shapes its shapes pass
    /// through, itself among them where they pass through each other. Each of those lists this
    /// one.
    pub ignores: Vec<u32>,
}

/// One side of an excluded pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Collider {
    /// Every shape of a body, by its index in [`PhysicsInfo::bodies`].
    Body(u32),
    /// A shape, by its index in [`PhysicsInfo::shapes`].
    Shape(u32),
}

/// A physics blob, read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhysicsInfo {
    /// The simulations, in the source's order.
    pub worlds: Vec<World>,
    /// The materials of shapes.
    pub materials: Vec<Material>,
    /// The bodies.
    pub bodies: Vec<Body>,
    /// The shapes.
    pub shapes: Vec<Shape>,
    /// The joints.
    pub joints: Vec<Joint>,
    /// The names of the collision groups [`filters`](Self::filters) name.
    pub groups: Vec<String>,
    /// The sets of groups shapes are in, and which of them collide.
    pub filters: Vec<Filter>,
    /// Pairs that pass through each other whatever their filters say. What a joint holds is not
    /// among them ([`Joint::collides`]).
    pub excluded: Vec<[Collider; 2]>,
    /// The instance sources of the layout that place, where bodies start, the models they carry:
    /// nothing else does ([`Partition::sources`](crate::layout::Partition::sources),
    /// [`Partition::posed_sources`](crate::layout::Partition::posed_sources)). A consumer that
    /// moves the bodies places their models itself and leaves these out.
    pub rest_sources: Vec<AssetId>,
}

fn index(i: Option<u32>) -> u32 {
    i.unwrap_or(NONE)
}

/// The index `i` of a table of `len` records, or `None` for [`NONE`].
fn optional(i: u32, len: usize, what: &'static str) -> Result<Option<u32>> {
    match i {
        NONE => Ok(None),
        i if (i as usize) < len => Ok(Some(i)),
        _ => Err(Error::Malformed(what)),
    }
}

impl From<&Follow> for FollowRecord {
    fn from(f: &Follow) -> Self {
        Self {
            position: f.position.to_array(),
            linear: f.linear.to_cols_array_2d(),
            joint: f.joint,
            offset: f.offset.into(),
            skeleton: f.skeleton,
        }
    }
}

impl From<&FollowRecord> for Follow {
    fn from(f: &FollowRecord) -> Self {
        Self {
            skeleton: f.skeleton,
            joint: f.joint,
            offset: f.offset.into(),
            linear: orr_math::Mat3::from_cols_array_2d(&f.linear),
            position: DVec3::from_array(f.position),
        }
    }
}

impl Geometry {
    /// Its record kind, sizes and entry.
    fn encode(self) -> (u32, [f32; 3], AssetId) {
        match self {
            Self::Sphere { radius } => (SHAPE_SPHERE, [radius, 0.0, 0.0], AssetId::NONE),
            Self::Box { half_extents } => (SHAPE_BOX, half_extents.to_array(), AssetId::NONE),
            Self::Capsule {
                half_height,
                bottom,
                top,
            } => (SHAPE_CAPSULE, [half_height, bottom, top], AssetId::NONE),
            Self::Cylinder {
                half_height,
                bottom,
                top,
            } => (SHAPE_CYLINDER, [half_height, bottom, top], AssetId::NONE),
            Self::Plane => (SHAPE_PLANE, [0.0; 3], AssetId::NONE),
            Self::Mesh {
                geometry,
                double_sided,
            } => {
                let kind = match double_sided {
                    true => SHAPE_DOUBLE_SIDED_MESH,
                    false => SHAPE_MESH,
                };
                (kind, [0.0; 3], geometry)
            }
        }
    }

    fn decode(r: &ShapeRecord) -> Result<Self> {
        let [a, bottom, top] = r.size;
        Ok(match r.kind {
            SHAPE_SPHERE => Self::Sphere { radius: a },
            SHAPE_BOX => Self::Box {
                half_extents: Vec3::from_array(r.size),
            },
            SHAPE_CAPSULE => Self::Capsule {
                half_height: a,
                bottom,
                top,
            },
            SHAPE_CYLINDER => Self::Cylinder {
                half_height: a,
                bottom,
                top,
            },
            SHAPE_PLANE => Self::Plane,
            SHAPE_MESH | SHAPE_DOUBLE_SIDED_MESH => Self::Mesh {
                geometry: r.geometry,
                double_sided: r.kind == SHAPE_DOUBLE_SIDED_MESH,
            },
            _ => return Err(Error::Malformed("physics shape kind")),
        })
    }
}

impl JointKind {
    /// Its record kind, limits and drives by axis.
    fn encode(&self) -> (u32, [[f32; 2]; 7], Vec<(u32, Drive)>) {
        let ends = |l: Limit| [l.low, l.high];
        let one = |l: Limit| {
            let mut limits = [[0.0; 2]; 7];
            limits[0] = ends(l);
            limits
        };
        let first = |d: Option<Drive>| d.map(|d| (0, d)).into_iter().collect();
        match *self {
            Self::Fixed => (JOINT_FIXED, [[0.0; 2]; 7], Vec::new()),
            Self::Revolute { limit, drive } => (JOINT_REVOLUTE, one(limit), first(drive)),
            Self::Prismatic { limit, drive } => (JOINT_PRISMATIC, one(limit), first(drive)),
            Self::Spherical { cone } => {
                let mut limits = [[0.0; 2]; 7];
                limits[0][1] = cone[0];
                limits[1][1] = cone[1];
                (JOINT_SPHERICAL, limits, Vec::new())
            }
            Self::Distance { limit } => (JOINT_DISTANCE, one(limit), Vec::new()),
            Self::SixAxis {
                linear: [x, y, z],
                angular: [rx, ry, rz],
                distance,
            } => {
                let axes = [x, y, z, rx, ry, rz];
                let limits = [x.limit, y.limit, z.limit, rx.limit, ry.limit, rz.limit];
                let [a, b, c, d, e, f] = limits.map(ends);
                let drives = axes.iter().zip(0..);
                (
                    JOINT_SIX_AXIS,
                    [a, b, c, d, e, f, ends(distance)],
                    drives.filter_map(|(a, i)| Some((i, a.drive?))).collect(),
                )
            }
        }
    }

    fn decode(r: &JointRecord, drives: &[DriveRecord]) -> Result<Self> {
        const BAD: Error = Error::Malformed("physics joint drive");
        let limit = |i: usize| Limit {
            low: r.limits[i][0],
            high: r.limits[i][1],
        };
        let mut held = [None; 6];
        for d in slice(drives, r.drives)? {
            let slot = held.get_mut(d.axis as usize).ok_or(BAD)?;
            let drive = Drive {
                acceleration: match d.acceleration {
                    0 => false,
                    1 => true,
                    _ => return Err(BAD),
                },
                target_position: d.target_position,
                target_velocity: d.target_velocity,
                stiffness: d.stiffness,
                damping: d.damping,
                max_force: d.max_force,
            };
            if slot.replace(drive).is_some() {
                return Err(BAD);
            }
        }
        // How many of the drives' axes the kind has.
        let axes = match r.kind {
            JOINT_REVOLUTE | JOINT_PRISMATIC => 1,
            JOINT_SIX_AXIS => 6,
            _ => 0,
        };
        if held[axes..].iter().any(Option::is_some) {
            return Err(BAD);
        }
        let axis = |i: usize| Axis {
            limit: limit(i),
            drive: held[i],
        };
        Ok(match r.kind {
            JOINT_FIXED => Self::Fixed,
            JOINT_REVOLUTE => Self::Revolute {
                limit: limit(0),
                drive: held[0],
            },
            JOINT_PRISMATIC => Self::Prismatic {
                limit: limit(0),
                drive: held[0],
            },
            JOINT_SPHERICAL => Self::Spherical {
                cone: [r.limits[0][1], r.limits[1][1]],
            },
            JOINT_DISTANCE => Self::Distance { limit: limit(0) },
            JOINT_SIX_AXIS => Self::SixAxis {
                linear: [0, 1, 2].map(axis),
                angular: [3, 4, 5].map(axis),
                distance: limit(6),
            },
            _ => return Err(Error::Malformed("physics joint kind")),
        })
    }
}

impl PhysicsInfo {
    /// Whether shapes of filters `a` and `b` collide, by their groups.
    pub fn filters_collide(&self, a: u32, b: u32) -> bool {
        self.filters[a as usize].ignores.binary_search(&b).is_err()
    }

    /// Reads a physics blob, checking every span, string and index.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let h: PhysicsHeader = read(blob, 0).ok_or(Error::Malformed("physics header"))?;
        let strings: Vec<u8> = table(blob, h.strings)?;
        let string = |s: Span| string(&strings, s);
        let indices: Vec<u32> = table(blob, h.indices)?;
        let models: Vec<BodyModelRecord> = table(blob, h.models)?;
        let follows: Vec<FollowRecord> = table(blob, h.follows)?;
        let drives: Vec<DriveRecord> = table(blob, h.drives)?;
        let worlds = table::<WorldRecord>(blob, h.worlds)?
            .iter()
            .map(|w| {
                Ok(World {
                    name: string(w.name)?,
                    gravity: Vec3::from_array(w.gravity),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let materials = table::<MaterialRecord>(blob, h.materials)?
            .iter()
            .map(|m| {
                Ok(Material {
                    name: string(m.name)?,
                    surface: (m.surface != 0).then_some(Surface {
                        static_friction: m.static_friction,
                        dynamic_friction: m.dynamic_friction,
                        restitution: m.restitution,
                    }),
                    sound: SoundMaterial::from_u8(m.sound)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let world = |i: u32| optional(i, worlds.len(), "physics world index");
        let follow = |i: u32| {
            let i = optional(i, follows.len(), "physics follow index")?;
            Ok::<_, Error>(i.map(|i| Follow::from(&follows[i as usize])))
        };
        let bodies = table::<BodyRecord>(blob, h.bodies)?
            .iter()
            .map(|b| {
                if b.flags & !(BODY_KINEMATIC | BODY_ASLEEP) != 0 {
                    return Err(Error::Malformed("physics body flags"));
                }
                Ok(Body {
                    name: string(b.name)?,
                    partition: b.partition,
                    world: world(b.world)?,
                    kind: match b.flags & BODY_KINEMATIC {
                        0 => BodyKind::Dynamic,
                        _ => BodyKind::Kinematic,
                    },
                    starts_asleep: b.flags & BODY_ASLEEP != 0,
                    pose: b.pose.into(),
                    mass: b.mass,
                    center_of_mass: Vec3::from_array(b.center_of_mass),
                    inertia: Vec3::from_array(b.inertia),
                    inertia_rotation: Quat::from_array(b.inertia_rotation),
                    linear_velocity: Vec3::from_array(b.linear_velocity),
                    angular_velocity: Vec3::from_array(b.angular_velocity),
                    models: slice(&models, b.models)?
                        .iter()
                        .map(|m| BodyModel {
                            model: m.model,
                            placement: m.placement.into(),
                        })
                        .collect(),
                    follow: follow(b.follow)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let body = |i: u32| optional(i, bodies.len(), "physics body index");
        let groups = table::<Span>(blob, h.groups)?
            .into_iter()
            .map(string)
            .collect::<Result<Vec<_>>>()?;
        let filters = table::<FilterRecord>(blob, h.filters)?
            .iter()
            .map(|f| {
                Ok(Filter {
                    groups: ascending(&indices, f.groups, groups.len())?,
                    ignores: ascending(&indices, f.ignores, h.filters.count as usize)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mutual = |(a, f): (usize, &Filter)| {
            let mut ignores = f.ignores.iter();
            ignores.all(|&b| {
                let back = &filters[b as usize].ignores;
                back.binary_search(&(a as u32)).is_ok()
            })
        };
        if !filters.iter().enumerate().all(mutual) {
            return Err(Error::Malformed("physics filter"));
        }
        let shapes = table::<ShapeRecord>(blob, h.shapes)?
            .iter()
            .map(|s| {
                if s.filter as usize >= filters.len() {
                    return Err(Error::Malformed("physics filter index"));
                }
                Ok(Shape {
                    name: string(s.name)?,
                    body: body(s.body)?,
                    partition: s.partition,
                    world: world(s.world)?,
                    pose: s.pose.into(),
                    geometry: Geometry::decode(s)?,
                    materials: slice(&indices, s.materials)?
                        .iter()
                        .map(|&m| optional(m, materials.len(), "physics material index"))
                        .collect::<Result<_>>()?,
                    filter: s.filter,
                    follow: follow(s.follow)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let joints = table::<JointRecord>(blob, h.joints)?
            .iter()
            .map(|j| {
                Ok(Joint {
                    name: string(j.name)?,
                    bodies: match [body(j.bodies[0])?, body(j.bodies[1])?] {
                        [None, None] => return Err(Error::Malformed("physics joint bodies")),
                        bodies => bodies,
                    },
                    frames: j.frames.map(Pose::from),
                    partition: j.partition,
                    held_to: ascending(&indices, j.held_to, shapes.len())?,
                    collides: match j.collides {
                        0 => false,
                        1 => true,
                        _ => return Err(Error::Malformed("physics joint flags")),
                    },
                    break_force: j.break_force,
                    break_torque: j.break_torque,
                    kind: JointKind::decode(j, &drives)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let excluded = table::<[ColliderRecord; 2]>(blob, h.excluded)?
            .iter()
            .map(|pair| {
                let side = |c: ColliderRecord| {
                    let i = c.index;
                    match c.kind {
                        COLLIDER_BODY if (i as usize) < bodies.len() => Ok(Collider::Body(i)),
                        COLLIDER_SHAPE if (i as usize) < shapes.len() => Ok(Collider::Shape(i)),
                        _ => Err(Error::Malformed("physics excluded pair")),
                    }
                };
                Ok([side(pair[0])?, side(pair[1])?])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            worlds,
            materials,
            bodies,
            shapes,
            joints,
            groups,
            filters,
            excluded,
            rest_sources: table(blob, h.rest_sources)?,
        })
    }

    /// Blob bytes, which [`Self::parse`] reads where every index names a record.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut strings = Strings::default();
        let mut indices: Vec<u32> = Vec::new();
        let mut models = Vec::new();
        let mut follows: Vec<FollowRecord> = Vec::new();
        let mut drives = Vec::new();
        let mut follow = |f: &Option<Follow>| match f {
            None => NONE,
            Some(f) => append(&mut follows, [f.into()]).first,
        };
        let worlds: Vec<WorldRecord> = self
            .worlds
            .iter()
            .map(|w| WorldRecord {
                name: strings.add(&w.name),
                gravity: w.gravity.to_array(),
                _pad: 0,
            })
            .collect();
        let materials: Vec<MaterialRecord> = self
            .materials
            .iter()
            .map(|m| {
                let surface = m.surface.unwrap_or(Surface {
                    static_friction: 0.0,
                    dynamic_friction: 0.0,
                    restitution: 0.0,
                });
                MaterialRecord {
                    name: strings.add(&m.name),
                    static_friction: surface.static_friction,
                    dynamic_friction: surface.dynamic_friction,
                    restitution: surface.restitution,
                    sound: m.sound.into(),
                    surface: m.surface.is_some().into(),
                    _pad: [0; 2],
                }
            })
            .collect();
        let bodies: Vec<BodyRecord> = self
            .bodies
            .iter()
            .map(|b| {
                let kinematic = match b.kind {
                    BodyKind::Dynamic => 0,
                    BodyKind::Kinematic => BODY_KINEMATIC,
                };
                let carried = b.models.iter().map(|m| BodyModelRecord {
                    model: m.model,
                    placement: m.placement.into(),
                });
                BodyRecord {
                    pose: b.pose.into(),
                    name: strings.add(&b.name),
                    partition: b.partition,
                    world: index(b.world),
                    flags: kinematic | if b.starts_asleep { BODY_ASLEEP } else { 0 },
                    follow: follow(&b.follow),
                    models: append(&mut models, carried),
                    mass: b.mass,
                    center_of_mass: b.center_of_mass.to_array(),
                    inertia: b.inertia.to_array(),
                    _pad: 0,
                    inertia_rotation: b.inertia_rotation.to_array(),
                    linear_velocity: b.linear_velocity.to_array(),
                    angular_velocity: b.angular_velocity.to_array(),
                }
            })
            .collect();
        let shapes: Vec<ShapeRecord> = self
            .shapes
            .iter()
            .map(|s| {
                let (kind, size, geometry) = s.geometry.encode();
                ShapeRecord {
                    pose: s.pose.into(),
                    name: strings.add(&s.name),
                    body: index(s.body),
                    partition: s.partition,
                    world: index(s.world),
                    filter: s.filter,
                    follow: follow(&s.follow),
                    kind,
                    materials: append(&mut indices, s.materials.iter().map(|&m| index(m))),
                    size,
                    _pad: 0,
                    geometry,
                }
            })
            .collect();
        let joints: Vec<JointRecord> = self
            .joints
            .iter()
            .map(|j| {
                let (kind, limits, driven) = j.kind.encode();
                let driven = driven.into_iter().map(|(axis, d)| DriveRecord {
                    axis,
                    acceleration: u32::from(d.acceleration),
                    target_position: d.target_position,
                    target_velocity: d.target_velocity,
                    stiffness: d.stiffness,
                    damping: d.damping,
                    max_force: d.max_force,
                });
                JointRecord {
                    frames: j.frames.map(PoseRecord::from),
                    name: strings.add(&j.name),
                    bodies: j.bodies.map(index),
                    partition: j.partition,
                    collides: u32::from(j.collides),
                    break_force: j.break_force,
                    break_torque: j.break_torque,
                    kind,
                    drives: append(&mut drives, driven),
                    held_to: append(&mut indices, j.held_to.iter().copied()),
                    _pad: 0,
                    limits,
                }
            })
            .collect();
        let groups: Vec<Span> = self.groups.iter().map(|g| strings.add(g)).collect();
        let filters: Vec<FilterRecord> = self
            .filters
            .iter()
            .map(|f| FilterRecord {
                groups: append(&mut indices, f.groups.iter().copied()),
                ignores: append(&mut indices, f.ignores.iter().copied()),
            })
            .collect();
        let excluded: Vec<[ColliderRecord; 2]> = self
            .excluded
            .iter()
            .map(|pair| {
                pair.map(|c| match c {
                    Collider::Body(index) => ColliderRecord {
                        kind: COLLIDER_BODY,
                        index,
                    },
                    Collider::Shape(index) => ColliderRecord {
                        kind: COLLIDER_SHAPE,
                        index,
                    },
                })
            })
            .collect();
        let mut out = vec![0; size_of::<PhysicsHeader>()];
        let h = PhysicsHeader {
            worlds: put_table(&mut out, &worlds),
            materials: put_table(&mut out, &materials),
            bodies: put_table(&mut out, &bodies),
            shapes: put_table(&mut out, &shapes),
            joints: put_table(&mut out, &joints),
            groups: put_table(&mut out, &groups),
            filters: put_table(&mut out, &filters),
            excluded: put_table(&mut out, &excluded),
            models: put_table(&mut out, &models),
            follows: put_table(&mut out, &follows),
            indices: put_table(&mut out, &indices),
            drives: put_table(&mut out, &drives),
            rest_sources: put_table(&mut out, &self.rest_sources),
            strings: put_table(&mut out, strings.bytes()),
        };
        out[..size_of::<PhysicsHeader>()].copy_from_slice(bytemuck::bytes_of(&h));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> PhysicsInfo {
        let pose = |x: f64| Pose {
            position: DVec3::new(x, 1e6, -2.0),
            rotation: Quat::from_rotation_y(0.5),
        };
        let follow = Follow {
            skeleton: AssetId::from_name("rig/skeleton"),
            joint: 3,
            offset: Affine3::from_scale(Vec3::new(1.0, 2.0, 3.0)),
            linear: orr_math::Mat3::from_rotation_z(0.25),
            position: DVec3::new(7.0, 8.0, 9.0),
        };
        let body = Body {
            name: "/World/Crate".into(),
            partition: 1,
            world: Some(0),
            kind: BodyKind::Dynamic,
            starts_asleep: true,
            pose: pose(1.0),
            mass: 12.5,
            center_of_mass: Vec3::new(0.0, 0.5, 0.0),
            inertia: Vec3::new(1.0, 2.0, 3.0),
            inertia_rotation: Quat::from_rotation_x(0.1),
            linear_velocity: Vec3::X,
            angular_velocity: Vec3::Y,
            models: vec![
                BodyModel {
                    model: AssetId::from_name("crate"),
                    placement: Affine3::from_translation(Vec3::Z),
                };
                2
            ],
            follow: None,
        };
        let platform = Body {
            name: "/World/Platform".into(),
            world: None,
            kind: BodyKind::Kinematic,
            starts_asleep: false,
            models: Vec::new(),
            follow: Some(follow),
            ..body
        };
        let shape = |geometry, body| Shape {
            name: "/World/Crate/Hull".into(),
            body,
            partition: 1,
            world: Some(0),
            pose: pose(2.0),
            geometry,
            materials: vec![Some(0), None],
            filter: 1,
            follow: body.is_none().then_some(follow),
        };
        let mesh = |double_sided| Geometry::Mesh {
            geometry: AssetId::from_name("collision/0"),
            double_sided,
        };
        let drive = Drive {
            acceleration: true,
            target_position: 1.0,
            target_velocity: 2.0,
            stiffness: 3.0,
            damping: 4.0,
            max_force: f32::INFINITY,
        };
        let limit = Limit {
            low: -0.5,
            high: f32::INFINITY,
        };
        let axis = |drive| Axis { limit, drive };
        let kinds = [
            JointKind::Fixed,
            JointKind::Revolute {
                limit,
                drive: Some(drive),
            },
            JointKind::Prismatic { limit, drive: None },
            JointKind::Spherical {
                cone: [0.5, f32::INFINITY],
            },
            JointKind::Distance { limit },
            JointKind::SixAxis {
                linear: [axis(None), Axis::FREE, axis(Some(drive))],
                angular: [axis(Some(drive)), axis(None), axis(Some(drive))],
                distance: Limit::LOCKED,
            },
        ];
        PhysicsInfo {
            worlds: vec![World {
                name: "/World/Physics".into(),
                gravity: Vec3::new(0.0, -9.81, 0.0),
            }],
            materials: vec![
                Material {
                    name: "/World/Looks/Rubber".into(),
                    surface: Some(Surface {
                        static_friction: 1.0,
                        dynamic_friction: 0.8,
                        restitution: 0.6,
                    }),
                    sound: SoundMaterial::Rubber,
                },
                Material {
                    name: "/World/Looks/Oak".into(),
                    surface: None,
                    sound: SoundMaterial::Wood,
                },
            ],
            bodies: vec![body, platform],
            shapes: vec![
                shape(Geometry::Sphere { radius: 0.5 }, Some(0)),
                shape(
                    Geometry::Box {
                        half_extents: Vec3::new(1.0, 2.0, 3.0),
                    },
                    Some(0),
                ),
                shape(
                    Geometry::Capsule {
                        half_height: 1.0,
                        bottom: 0.5,
                        top: 0.25,
                    },
                    Some(1),
                ),
                shape(
                    Geometry::Cylinder {
                        half_height: 1.0,
                        bottom: 0.5,
                        top: 0.0,
                    },
                    Some(1),
                ),
                shape(Geometry::Plane, None),
                shape(mesh(false), None),
                shape(mesh(true), None),
            ],
            joints: kinds
                .into_iter()
                .zip(
                    [[Some(0), Some(1)], [Some(1), None], [None, Some(0)]]
                        .iter()
                        .cycle(),
                )
                .map(|(kind, &bodies)| Joint {
                    name: "/World/Joint".into(),
                    bodies,
                    frames: [pose(3.0), Pose::IDENTITY],
                    partition: 0,
                    held_to: match bodies[1] {
                        Some(_) => Vec::new(),
                        None => vec![4, 5],
                    },
                    collides: bodies[1].is_none(),
                    break_force: 100.0,
                    break_torque: f32::INFINITY,
                    kind,
                })
                .collect(),
            groups: vec!["/World/Debris".into(), "/World/Vehicles".into()],
            filters: vec![
                Filter {
                    groups: Vec::new(),
                    ignores: vec![1],
                },
                Filter {
                    groups: vec![0, 1],
                    ignores: vec![0, 1],
                },
            ],
            excluded: vec![[Collider::Body(1), Collider::Shape(4)]],
            rest_sources: vec![AssetId::from_name("scene/instances/1")],
        }
    }

    #[test]
    fn round_trips() {
        let info = sample();
        assert_eq!(PhysicsInfo::parse(&info.to_bytes()).unwrap(), info);
        assert!(info.filters_collide(0, 0) && !info.filters_collide(0, 1));
    }

    #[test]
    fn bad_blobs_are_errors() {
        let good = sample().to_bytes();
        for n in 0..good.len() {
            assert!(PhysicsInfo::parse(&good[..n]).is_err(), "{n} bytes");
        }
        let breaks: [fn(&mut PhysicsInfo); 10] = [
            |p| p.bodies[0].world = Some(1),
            |p| p.shapes[0].body = Some(2),
            |p| p.shapes[0].world = Some(1),
            |p| p.shapes[0].filter = 2,
            |p| p.shapes[0].materials[0] = Some(2),
            |p| p.joints[0].bodies = [None; 2],
            |p| p.joints[1].held_to[1] = 7,
            |p| p.filters[1].groups = vec![0, 2],
            |p| p.filters[0].ignores.clear(),
            |p| p.excluded[0][1] = Collider::Shape(7),
        ];
        for (i, f) in breaks.iter().enumerate() {
            let mut info = sample();
            f(&mut info);
            assert!(PhysicsInfo::parse(&info.to_bytes()).is_err(), "break {i}");
        }
    }
}
