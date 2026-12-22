//! UsdPhysics: the bodies, colliders, joints, materials, scenes and filters of the stage as physics
//! records ([`orr_pack::physics`]), by the rules of the usdPhysics `overview.dox` and
//! `schema.usda`, and where they leave a value open, of OpenUSD's own `parseUtils.cpp` and
//! `UsdPhysicsRigidBodyAPI::ComputeMassProperties`. Every value is in meters, kilograms, seconds
//! and radians with Y up, through `metersPerUnit`, `kilogramsPerUnit` and `upAxis`.
//!
//! - A prim with an enabled `PhysicsRigidBodyAPI` is a body, and what its subtree holds moves
//!   with it, up to the next enabled body below. A disabled body is as if it weren't one. A body
//!   takes the rotation and position of its prim's transform, and what is left, scale and shear, is
//!   in the numbers of its shapes, mass and joints.
//! - Attributes are read at [`UsdSettings::time`](super::UsdSettings::time); one that changes over
//!   time warns. A body's `physics:velocity` and `physics:angularVelocity` are in its parent's
//!   space, as its xform is.
//! - A sampled xform moves a kinematic body, and a collider of no body, which follow the joint of
//!   the clip that holds it. A dynamic body stands where the time read puts it: samples of its own
//!   xform are not read, with a warning. So does, with a warning, a kinematic body that moves
//!   against a body above it that no xform moves, and a collider that moves against its body.
//! - A `PhysicsCollisionAPI` makes a shape of a `Mesh`, `Cube`, `Sphere`, `Capsule`, `Cylinder`,
//!   `Cone`, `Capsule_1`, `Cylinder_1`, `Plane` or `Points` prim, drawn or not; another type
//!   warns. A round shape takes the larger scale across it, and warns where the scales differ,
//!   as every shape does under shear. A plane has no edge, and warns on a dynamic body, which it
//!   leaves without it. A point cloud is a sphere per point.
//! - A mesh collides as its `physics:approximation` says ([`Approximation`]): its triangles, as
//!   the mesh is drawn, those simplified, its convex hull, or the least box or ball around it.
//!   `convexDecomposition` takes the convex hull, and a token the schema doesn't allow the
//!   triangles, each with a warning.
//! - A shape's material is the `Material` with `PhysicsMaterialAPI` that `ComputeBoundMaterial`
//!   resolves for the `physics` purpose, per `GeomSubset` of a mesh; geometry other than triangles
//!   takes the prim's, else its first subset's.
//! - Mass, center of mass and inertia follow `ComputeMassProperties`: the body's
//!   `PhysicsMassAPI`, then its colliders', then their densities, those of their materials and
//!   1000 kg/m³. An open mesh weighs what its convex hull does. A body with no volume
//!   to weigh takes mass 1 in the stage's unit, and the inertia of a ball of radius 0.1 m, with a
//!   warning where it is dynamic.
//! - A joint holds frames of the nearest bodies at or above the first targets of
//!   `physics:body0` and `physics:body1`; one without a target, or with one outside every body,
//!   stands still. A joint whose sides are one body, or neither a body, or name no prim, warns and
//!   is left out, as is one that is not enabled. A limit of an axis whose low end is over its high
//!   one locks it.
//! - Collision groups go through as they are, merged and inverted as
//!   `ComputeCollisionGroupTable` does, and so do filtered pairs, an articulation root's for every
//!   body its joints connect.
//! - A `PhysicsScene` is a world; a body or collider that names none belongs to the first.
//! - A body, collider or copy whose transform collapses an axis is not simulated, with a warning.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use openusd::{gf, sdf, usd};
use openusd_schemas::geom;
use openusd_schemas::physics::{
    self as usd_physics, CollisionApprox as Approximation, CollisionGroup, CollisionGroupTable,
    Dof, MassProperties, tokens,
};
use orr_math::{DMat3, DMat4, DQuat, DVec3, Quat, Vec3};
use orr_pack::physics::{
    Axis, Body, BodyKind, Collider, Drive, Filter, Geometry, Joint, JointKind, Limit, Material,
    Pose, Shape, World,
};
use orr_pack::{AssetId, Hash32, names};
use serde::Deserialize;

use super::mesh::{MeshFacts, MeshPrim};
use super::read;
use super::{Bakes, Building, Framed, Importer, Instancing, RigJoint, Subdivision, lux, skel};
use crate::collision::{self, Hull, Solid, Surface};
use crate::import::{Collision, SceneFollow, ScenePhysics, collapses};
use crate::skin::{spectral_norm, stretch_rotation};
use crate::subd;

/// How a stage's UsdPhysics prims cook, into the source's physics entry
/// ([`orr_pack::physics`]) and those of its models.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhysicsSettings {
    /// Whether they cook at all. Without it nothing of them is read, and the prims of bodies
    /// cook with the rest of the stage.
    pub cook: bool,
    /// The most points a convex hull keeps, at least 4.
    pub hull_points: usize,
    /// How far a simplified collision mesh, and the faces that stand in for a subdivision
    /// surface, may stand from their source, as a share of the mesh's longest side.
    pub error: f32,
}

impl Default for PhysicsSettings {
    fn default() -> Self {
        Self {
            cook: true,
            hull_points: 255,
            error: 0.01,
        }
    }
}

/// The most levels a collider's subdivision surface refines to.
const MOST_LEVELS: u8 = 5;

/// `usdPhysicsSentinelLimit`: a limit past it is infinite.
const SENTINEL: f64 = 0.5e38;

/// `COMPARE_TOLERANCE` of `rigidBodyAPI.cpp`: an inertia, or axes, this near 0 are not given.
const GIVEN: f64 = 1e-5;

/// How far a scale may differ across a round shape, or a transform shear, before a shape no
/// longer fits: past what single precision composes.
const UNEVEN: f64 = 1e-5;

/// The physics prims of a stage by node, ascending.
#[derive(Default)]
pub(super) struct Prims {
    /// The enabled bodies.
    bodies: HashMap<usize, BodyKind>,
    /// The enabled colliders.
    colliders: HashSet<usize>,
    joints: HashSet<usize>,
    /// Those with `PhysicsFilteredPairsAPI`.
    pairs: HashSet<usize>,
    /// Each of the above.
    all: Vec<usize>,
    /// The `PhysicsScene`s outside instancers.
    scenes: Vec<usize>,
}

impl Prims {
    pub(super) fn is_empty(&self) -> bool {
        self.all.is_empty() && self.scenes.is_empty()
    }

    /// The enabled bodies, by node.
    pub(super) fn bodies(&self) -> impl Iterator<Item = usize> {
        self.all
            .iter()
            .copied()
            .filter(|n| self.bodies.contains_key(n))
    }

    /// Those among `nodes`.
    fn among(&self, nodes: std::ops::Range<usize>) -> &[usize] {
        let at = |n| self.all.partition_point(|&k| k < n);
        &self.all[at(nodes.start)..at(nodes.end)]
    }
}

/// Where the transforms of a part of the stage start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Base {
    /// The stage, in scene space.
    Stage,
    /// The root of a prototype, in its model's space.
    Prototype(usize),
    /// A selected prim, in its model's space.
    Selected(usize),
}

/// A prim as an entry holds it: the index of its site among the entry's, and its node.
pub(super) type SitePrim = (usize, usize);

/// The body that holds an instancer.
#[derive(Clone, Copy)]
pub(super) struct Within {
    pub(super) body: SitePrim,
    /// The body prim's space from the prototype's model.
    pub(super) local: DMat4,
    /// Its consumer moves it ([`Importer::carried`]).
    pub(super) carried: bool,
}

/// A part of the stage that stands once in an entry.
pub(super) struct Site {
    pub(super) base: Base,
    /// The entry's space from the base's.
    pub(super) copy: DMat4,
    /// What the name of its root is, for a copy an instancer places; others keep their paths.
    pub(super) name: Option<String>,
    /// The partition of what it holds; without one, each prim's own.
    pub(super) partition: Option<usize>,
    pub(super) within: Option<Within>,
    /// The joint its instancer hangs from.
    pub(super) frame: Option<RigJoint>,
}

impl Site {
    pub(super) fn new(base: Base) -> Self {
        Self {
            base,
            copy: DMat4::IDENTITY,
            name: None,
            partition: None,
            within: None,
            frame: None,
        }
    }
}

/// The rigs that move what no consumer does.
pub(super) struct Rigs<'a> {
    pub(super) models: &'a [Building],
    pub(super) rigs: &'a HashMap<usize, skel::PrimRig>,
    /// The index of the first rig's skeleton among the scene's.
    pub(super) first: usize,
    /// The model whose rig moves a prim of the stage.
    pub(super) stage: &'a HashMap<usize, usize>,
    /// The model whose rig moves a prim within a prototype or selected prim, by the root and the
    /// prim.
    pub(super) inner: &'a HashMap<(usize, usize), usize>,
}

/// A turn and a place.
#[derive(Clone, Copy)]
struct Rigid {
    position: DVec3,
    rotation: DQuat,
}

impl Rigid {
    const IDENTITY: Self = Self {
        position: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
    };

    fn matrix(self) -> DMat4 {
        DMat4::from_rotation_translation(self.rotation, self.position)
    }

    /// Its inverse as a matrix.
    fn inverse(self) -> DMat4 {
        let back = self.rotation.conjugate();
        DMat4::from_rotation_translation(back, back * -self.position)
    }

    /// `inner`, then this.
    fn after(self, inner: Self) -> Self {
        Self {
            position: self.position + self.rotation * inner.position,
            rotation: (self.rotation * inner.rotation).normalize(),
        }
    }

    fn pose(self) -> Pose {
        Pose {
            position: self.position + DVec3::ZERO,
            rotation: self.rotation.normalize().as_quat(),
        }
    }
}

/// What a transform does before it turns and moves: the bits of an upper triangular matrix, its
/// diagonal and what lies above it ([`stretch_rotation`]), a mirror a negative x scale. They lie
/// on a grid of 2⁻⁴⁰ of the largest, so transforms that differ by the rounding of what they are
/// composed of share them.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Stretch([u64; 6]);

impl Stretch {
    /// The rigid part of `m` and what is left.
    fn split(m: DMat4) -> (Rigid, Self) {
        let (scale, rotation, above) = stretch_rotation(DMat3::from_mat4(m));
        let parts = [scale.x, scale.y, scale.z, above.x, above.y, above.z];
        let largest = parts.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        // The power of two at or below it.
        let step = f64::from_bits(largest.to_bits() & (0x7ff << 52)) * 2f64.powi(-40);
        let snapped = parts.map(|v| ((v / step).round() * step + 0.0).to_bits());
        let rigid = Rigid {
            position: m.w_axis.truncate(),
            rotation: rotation.normalize(),
        };
        (rigid, Self(snapped))
    }

    fn matrix(self) -> DMat3 {
        let [x, y, z, xy, xz, yz] = self.0.map(f64::from_bits);
        DMat3::from_cols(
            DVec3::new(x, 0.0, 0.0),
            DVec3::new(xy, y, 0.0),
            DVec3::new(xz, yz, z),
        )
    }

    /// It turns the prim inside out.
    fn mirrors(self) -> bool {
        f64::from_bits(self.0[0]) < 0.0
    }

    /// How long it makes each axis.
    fn lengths(self) -> DVec3 {
        let m = self.matrix();
        DVec3::new(m.x_axis.length(), m.y_axis.length(), m.z_axis.length())
    }

    fn shears(self) -> bool {
        let [x, y, z, above @ ..] = self.0.map(|b| f64::from_bits(b).abs());
        above.into_iter().any(|v| v > UNEVEN * x.max(y).max(z))
    }

    /// The turn that a turn or an axis of rotation in the prim's space takes. A mirror is a half
    /// turn about x and a point reflection, which changes neither, so `UsdGeom`'s rotation of the
    /// transform is this one after the rigid part's.
    fn turn(self) -> DQuat {
        match self.mirrors() {
            true => DQuat::from_xyzw(1.0, 0.0, 0.0, 0.0),
            false => DQuat::IDENTITY,
        }
    }
}

/// What `PhysicsMassAPI` states of a prim, in kilograms and meters.
#[derive(Clone, Copy, Default)]
struct Mass {
    /// 0 where it isn't given.
    mass: f64,
    /// 0 where it isn't given.
    density: f64,
    /// About the principal axes.
    inertia: Option<DVec3>,
    /// The turn from the principal axes to the prim's.
    axes: Option<DQuat>,
    /// In the prim's space.
    center: Option<DVec3>,
}

/// What a collider prim is, in its own space.
enum Form {
    Sphere {
        radius: f64,
    },
    Cube {
        half: f64,
    },
    /// Around an axis of the prim.
    Round {
        axis: usize,
        half: f64,
        /// At the axis's low end.
        bottom: f64,
        top: f64,
        capped: bool,
    },
    Plane {
        axis: usize,
    },
    /// Centers and radii.
    Points(Vec<(DVec3, f64)>),
    Mesh(MeshForm),
}

struct MeshForm {
    points: Vec<DVec3>,
    /// With a material slot each.
    triangles: Vec<([usize; 3], u16)>,
    /// They wind clockwise from outside.
    left_handed: bool,
    double_sided: bool,
    approximation: Approximation,
}

/// A collider prim, the same for every copy of it.
struct ColliderFacts {
    form: Form,
    mass: Mass,
    /// Of its material, 0 where it isn't given.
    density: f64,
    /// [`Shape::materials`] of its triangles, and of any other geometry.
    materials: Vec<Option<u32>>,
    material: Option<u32>,
    world: Option<u32>,
    filter: u32,
}

/// A body prim, the same for every copy of it.
struct BodyFacts {
    mass: Mass,
    world: Option<u32>,
    starts_asleep: bool,
    /// In its parent's space and units.
    velocity: DVec3,
    /// In its parent's space, radians a second.
    angular_velocity: DVec3,
}

/// A shape of a collider at one [`Stretch`].
struct Piece {
    geometry: Geometry,
    /// The collider's space, without its stretch, from the shape's.
    pose: Rigid,
    /// What it holds, in the shape's space.
    solid: Solid,
    /// How far it reaches from the shape's origin.
    radius: f64,
}

/// A collider of a body, as its mass counts it.
struct Weight {
    facts: Rc<ColliderFacts>,
    stretch: Stretch,
    /// The body's space from the collider's, without its stretch.
    pose: Rigid,
    /// What its shapes hold, in the collider's space without its stretch.
    solid: Solid,
}

/// The records the entries of a source share, and what the stage's prims read as.
#[derive(Default)]
pub(super) struct Records {
    worlds: Vec<World>,
    world_of: HashMap<String, u32>,
    materials: Vec<Material>,
    /// Per material, 0 where it states none.
    densities: Vec<f64>,
    material_of: HashMap<String, Option<u32>>,
    groups: CollisionGroupTable,
    /// Per group, what it holds.
    members: Vec<usd::MembershipQuery>,
    /// The groups of each [`Filter`].
    filters: Vec<Vec<u32>>,
    filter_of: HashMap<Vec<u32>, u32>,
    prims: HashMap<Base, Rc<[usize]>>,
    bodies: HashMap<usize, Rc<BodyFacts>>,
    colliders: HashMap<usize, Option<Rc<ColliderFacts>>>,
    /// By collider, how it is stretched, and whether a body weighs it.
    pieces: HashMap<(usize, Stretch, bool), Rc<Vec<Piece>>>,
    /// Collision entries by name.
    pub(super) collision: Collision,
    /// The warnings given, each once however many copies call for it.
    heard: HashSet<String>,
}

/// An entry being written.
struct Entry<'a> {
    out: ScenePhysics,
    sites: &'a [Site],
    /// Its sites by what they are copies of.
    sites_of: Vec<(Base, Vec<usize>)>,
    body_of: HashMap<SitePrim, u32>,
    /// How each body is stretched.
    stretches: Vec<Stretch>,
    /// What each body weighs.
    weights: Vec<Vec<Weight>>,
    shapes_of: HashMap<SitePrim, std::ops::Range<u32>>,
    /// The bodies of each joint that can be part of an articulation.
    links: HashMap<SitePrim, [Option<u32>; 2]>,
    excluded: BTreeSet<[Collider; 2]>,
}

impl<'a> Entry<'a> {
    fn new(sites: &'a [Site]) -> Self {
        let mut sites_of: Vec<(Base, Vec<usize>)> = Vec::new();
        let mut index: HashMap<Base, usize> = HashMap::new();
        for (s, site) in sites.iter().enumerate() {
            let k = *index.entry(site.base).or_insert_with(|| {
                sites_of.push((site.base, Vec::new()));
                sites_of.len() - 1
            });
            sites_of[k].1.push(s);
        }
        Self {
            out: ScenePhysics::default(),
            sites,
            sites_of,
            body_of: HashMap::new(),
            stretches: Vec::new(),
            weights: Vec::new(),
            shapes_of: HashMap::new(),
            links: HashMap::new(),
            excluded: BTreeSet::new(),
        }
    }

    /// Whether it holds the stage, and not what one copy of a model does.
    fn whole(&self) -> bool {
        self.sites.first().is_some_and(|s| s.base == Base::Stage)
    }

    fn exclude(&mut self, a: Collider, b: Collider) {
        if a != b {
            self.excluded.insert([a.min(b), a.max(b)]);
        }
    }
}

/// Where one side of a joint stands.
struct Side {
    body: Option<u32>,
    /// The joint's frame in the body's space, or the entry's.
    frame: Rigid,
    /// What it stands on is turned inside out.
    mirrors: bool,
    /// The collider it stands on, where no body holds it.
    collider: Option<SitePrim>,
}

/// The models each body carries, and the entry's space from theirs.
pub(super) type Carries = HashMap<SitePrim, Vec<(usize, DMat4)>>;

/// The physics of one copy of a model.
pub(super) struct ModelPhysics {
    /// The model whose name the entry takes.
    pub(super) model: usize,
    /// Its one site.
    pub(super) base: Base,
    pub(super) carries: Carries,
}

/// The warning of a light or camera, `what`, on a body: nothing a body lists carries one.
pub(super) fn left_behind(path: &str, what: &str) -> String {
    format!("{path}: a {what} on a body stays where the body starts")
}

/// Radians from degrees.
fn radians(v: f64) -> f64 {
    v.to_radians()
}

/// A limit's end, infinite past the sentinel.
fn end(v: f64) -> f64 {
    match v.abs() > SENTINEL {
        true => f64::INFINITY.copysign(v),
        false => v,
    }
}

/// A shape's turn from +Y to `axis`, X, Y or Z.
fn from_y(axis: usize) -> DQuat {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    match axis {
        0 => DQuat::from_xyzw(0.0, 0.0, -half, half),
        1 => DQuat::IDENTITY,
        _ => DQuat::from_xyzw(half, 0.0, 0.0, half),
    }
}

/// A joint frame's turn from +X to `axis`, X, Y or Z, which takes +Y to the next axis.
fn from_x(axis: usize) -> DQuat {
    match axis {
        0 => DQuat::IDENTITY,
        1 => DQuat::from_xyzw(0.5, 0.5, 0.5, 0.5),
        _ => DQuat::from_xyzw(-0.5, -0.5, -0.5, 0.5),
    }
}

/// The moments of inertia tensor `m` about its principal axes and the turn from those axes.
fn principal(m: DMat3) -> (DVec3, DQuat) {
    let mut rows = m.to_cols_array();
    // What rounding leaves between axes that are principal already would turn them.
    let floor = 1e-12 * (rows[0] + rows[4] + rows[8]).abs();
    for (i, v) in rows.iter_mut().enumerate() {
        if i % 4 != 0 && v.abs() <= floor {
            *v = 0.0;
        }
    }
    let (moments, axes) = MassProperties::mass_space_inertia(gf::Mat3d(rows));
    (
        DVec3::from_array(moments.into()),
        read::quat(&<[f64; 4]>::from(axes)),
    )
}

/// What `mass` says a collider or body weighs whose shapes hold `solid`, with `density` where it
/// states neither mass nor density: `_ParseCollisionShapeForMass`.
fn weigh(w: &Weight, body: &Mass) -> Solid {
    let given = &w.facts.mass;
    let density = [given.density, body.density, w.facts.density]
        .into_iter()
        .find(|&d| d > 0.0)
        .unwrap_or(1000.0);
    let volume = w.solid.volume;
    let mut out = match given.mass > 0.0 {
        true if volume > 0.0 => w.solid.times(given.mass / volume),
        true => Solid {
            volume: given.mass,
            inertia: DMat3::ZERO,
            ..w.solid
        },
        false => w.solid.times(density),
    };
    if let Some(moments) = given.inertia {
        out.inertia = DMat3::from_diagonal(moments);
    }
    if let Some(axes) = given.axes {
        let turn = w.stretch.turn();
        let r = DMat3::from_quat(turn.conjugate() * axes * turn);
        out.inertia = r * out.inertia * r.transpose();
    }
    if let Some(center) = given.center {
        let center = w.stretch.matrix() * center;
        if given.inertia.is_none() {
            out.inertia += collision::offset(center - out.center) * out.volume;
        }
        out.center = center;
    }
    out.placed(w.pose.rotation, w.pose.position)
}

impl Importer<'_> {
    /// Finds the stage's physics prims, and stops the xforms physics takes over.
    pub(super) fn find_physics(&mut self) -> Result<(), String> {
        if !self.settings.physics.cook {
            return Ok(());
        }
        for n in 0..self.nodes.len() {
            let prim = self.nodes[n].prim.clone();
            let path = prim.path().as_str();
            let schemas = prim.api_schemas().map_err(|e| format!("{path}: {e}"))?;
            let has = |name: &str| schemas.iter().any(|s| s.as_str() == name);
            let mut held = false;
            if has(tokens::PHYSICS_RIGID_BODY_API)
                && self.flag(n, tokens::PHYSICS_RIGID_BODY_ENABLED)?
            {
                let xformable = geom::Xformable::from_prim(prim.clone());
                if xformable.map_err(|e| format!("{path}: {e}"))?.is_some() {
                    self.find_body(n)?;
                    held = true;
                } else {
                    self.warnings.push(format!(
                        "{path}: applies PhysicsRigidBodyAPI and is not Xformable, so it is no body"
                    ));
                }
            }
            if has(tokens::PHYSICS_COLLISION_API)
                && self.flag(n, tokens::PHYSICS_COLLISION_ENABLED)?
            {
                self.physics.colliders.insert(n);
                held = true;
            }
            if has(tokens::PHYSICS_FILTERED_PAIRS_API) {
                self.physics.pairs.insert(n);
                held = true;
            }
            match self.nodes[n].ty.as_str() {
                tokens::PHYSICS_SCENE if !self.nodes[n].instanced => self.physics.scenes.push(n),
                tokens::PHYSICS_JOINT
                | tokens::PHYSICS_FIXED_JOINT
                | tokens::PHYSICS_REVOLUTE_JOINT
                | tokens::PHYSICS_PRISMATIC_JOINT
                | tokens::PHYSICS_SPHERICAL_JOINT
                | tokens::PHYSICS_DISTANCE_JOINT => {
                    self.physics.joints.insert(n);
                    held = true;
                }
                _ => {}
            }
            if held {
                self.physics.all.push(n);
            }
        }
        Ok(())
    }

    /// Takes node `n` as an enabled body, below those found so far.
    fn find_body(&mut self, n: usize) -> Result<(), String> {
        let path = self.nodes[n].prim.path().as_str().to_string();
        let kind = match self.flag(n, tokens::PHYSICS_KINEMATIC_ENABLED)? {
            true => BodyKind::Kinematic,
            false => BodyKind::Dynamic,
        };
        let sampled = !self.nodes[n].stack.times.is_empty();
        let free = match kind {
            BodyKind::Dynamic => {
                if sampled {
                    self.warnings.push(format!(
                        "{path}: its xform holds time samples, which a dynamic body does not \
                         follow; it starts where the time read puts it"
                    ));
                }
                true
            }
            BodyKind::Kinematic => {
                // The consumer moves the body above, and a clip can't follow it.
                let above = self.nodes[n]
                    .parent
                    .and_then(|p| self.body_at(Base::Stage, p));
                let free = above.is_some_and(|b| {
                    self.moves_below(n, b) && (self.nodes[b].free || !self.moves(b, None))
                });
                if free {
                    self.warnings.push(format!(
                        "{path}: its xform moves it against the body above it, which no xform \
                         moves; it stays where the time read puts it"
                    ));
                }
                free
            }
        };
        if free {
            self.nodes[n].stack.times.clear();
            self.nodes[n].free = true;
        }
        self.physics.bodies.insert(n, kind);
        Ok(())
    }

    /// The numbers of attribute `name` of node `n` at the time read, none without a value. One
    /// that changes over time warns.
    fn held(&mut self, n: usize, name: &str) -> Result<Vec<f64>, String> {
        let prim = self.nodes[n].prim.clone();
        let r = self.reader(&prim);
        let varies = r.varies(name)?;
        let numbers = r.numbers(name)?.unwrap_or_default();
        if varies {
            let path = prim.path().as_str();
            self.warnings.push(format!(
                "{path}: {name} changes over time, and its value at the time read holds"
            ));
        }
        Ok(numbers)
    }

    /// Attribute `name` of node `n`, whose schema has a fallback, as one number.
    fn number(&mut self, n: usize, name: &str) -> Result<f64, String> {
        Ok(self.held(n, name)?.first().copied().unwrap_or_default())
    }

    fn flag(&mut self, n: usize, name: &str) -> Result<bool, String> {
        Ok(self.number(n, name)? != 0.0)
    }

    fn vector(&mut self, n: usize, name: &str) -> Result<DVec3, String> {
        let v = self.held(n, name)?;
        Ok(v.first_chunk()
            .map_or(DVec3::ZERO, |v| DVec3::from_array(*v)))
    }

    /// A rotation, unit, or `None` for the zero that stands for none.
    fn rotation(&mut self, n: usize, name: &str) -> Result<Option<DQuat>, String> {
        let v = self.held(n, name)?;
        let given = v.len() == 4 && v.iter().map(|x| x * x).sum::<f64>().sqrt() > GIVEN;
        Ok(given.then(|| read::quat(&v).normalize()))
    }

    /// The axis token of attribute `name`.
    fn axis(&self, n: usize, name: &str) -> Result<usize, String> {
        let token = self.reader(&self.nodes[n].prim).token(name)?;
        match token.as_deref() {
            Some(tokens::X) => Ok(0),
            Some(tokens::Y) => Ok(1),
            Some(tokens::Z) => Ok(2),
            other => Err(format!(
                "{} {name}: {} is no axis",
                self.nodes[n].prim.path().as_str(),
                other.unwrap_or("nothing")
            )),
        }
    }

    /// The targets of relationship `name` of node `n`.
    fn targets(&self, n: usize, name: &str) -> Result<Vec<sdf::Path>, String> {
        let prim = &self.nodes[n].prim;
        let targets = prim.relationship(name).targets();
        targets.map_err(|e| format!("{} {name}: {e}", prim.path().as_str()))
    }

    /// Whether node `n` has API schema `name`.
    fn applies(&self, n: usize, name: &str) -> Result<bool, String> {
        let prim = &self.nodes[n].prim;
        let has = prim.has_api_schema(name);
        has.map_err(|e| format!("{}: {e}", prim.path().as_str()))
    }

    fn tell(&mut self, records: &mut Records, warning: String) {
        if records.heard.insert(warning.clone()) {
            self.warnings.push(warning);
        }
    }

    /// The nearest enabled body at or above node `n`, within `base`.
    pub(super) fn body_at(&self, base: Base, n: usize) -> Option<usize> {
        let top = match base {
            Base::Stage => None,
            Base::Prototype(root) | Base::Selected(root) => Some(root),
        };
        let mut at = Some(n);
        while let Some(i) = at {
            if self.physics.bodies.contains_key(&i) {
                return Some(i);
            }
            at = self.nodes[i].parent.filter(|_| Some(i) != top);
        }
        None
    }

    /// Whether a sampled xform moves node `n` against node `top` above it.
    fn moves_below(&self, n: usize, top: usize) -> bool {
        let mut at = Some(n);
        while let Some(i) = at.filter(|&i| i != top) {
            let node = &self.nodes[i];
            if !node.stack.times.is_empty() {
                return true;
            }
            at = node.parent.filter(|_| !node.reset && !node.free);
        }
        false
    }

    /// Whether a sampled xform moves node `n` within `base`. What moves a selected prim moves
    /// its model's copy.
    pub(super) fn moves_in(&self, base: Base, n: usize) -> bool {
        match base {
            Base::Stage => self.moves(n, None),
            Base::Prototype(root) => self.moves(n, Some(root)),
            Base::Selected(root) => self.moves_below(n, root),
        }
    }

    /// The body whose model holds what node `n` draws within `base`: the nearest one, unless a
    /// clip moves it, which its model's rig does.
    pub(super) fn holder(&self, base: Base, n: usize) -> Option<usize> {
        self.body_at(base, n).filter(|&b| !self.moves_in(base, b))
    }

    /// Whether a consumer moves body `b` of `site`: a dynamic one, and a kinematic one that no
    /// clip moves.
    pub(super) fn carried(&self, site: &Site, b: usize) -> bool {
        self.nodes[b].free || (site.frame.is_none() && !self.moves_in(site.base, b))
    }

    /// The space of `base` from node `n`'s.
    fn base_space(&self, base: Base, n: usize) -> Result<DMat4, String> {
        match base {
            Base::Stage => Ok(self.nodes[n].world),
            Base::Prototype(root) => Ok(self.to_prototype(root, n)),
            Base::Selected(root) => self.to_frame(root, n),
        }
    }

    /// The entry's space from node `n`'s, in `site`.
    fn space(&self, site: &Site, n: usize) -> Result<DMat4, String> {
        Ok(site.copy * self.base_space(site.base, n)?)
    }

    /// Whether what stands at `m` can't be simulated.
    pub(super) fn flat(m: DMat4) -> bool {
        !m.is_finite() || collapses(DMat3::from_mat4(m))
    }

    /// Node `b`'s space from that of node `n` under it, in `base`.
    pub(super) fn relative(&self, base: Base, b: usize, n: usize) -> Result<DMat4, String> {
        let (mut m, mut at) = (DMat4::IDENTITY, n);
        while at != b {
            let node = &self.nodes[at];
            m = node.local * m;
            match node.parent.filter(|_| !node.reset) {
                Some(p) => at = p,
                None => {
                    let from = self.base_space(base, b)?;
                    return Ok(from.inverse() * self.base_space(base, n)?);
                }
            }
        }
        Ok(m)
    }

    /// What entries name node `n` of `site`.
    fn name_in(&self, site: &Site, n: usize) -> String {
        let path = self.nodes[n].prim.path().as_str();
        let (Some(name), Base::Prototype(root)) = (&site.name, site.base) else {
            return path.to_string();
        };
        let above = self.nodes[root].prim.path().as_str();
        format!("{name}{}", &path[above.len()..])
    }

    /// The physics prims `base` holds: not those below its instancers, whose copies are sites of
    /// their own.
    pub(super) fn physics_in(&self, base: Base) -> Vec<usize> {
        let below_instancer = |n: usize, root: usize| {
            let above = std::iter::successors(Some(n).filter(|&n| n != root), |&k| {
                self.nodes[k].parent.filter(|&p| p != root)
            });
            above.skip(1).any(|k| self.nodes[k].ty == "PointInstancer")
                || (n != root && self.nodes[root].ty == "PointInstancer")
        };
        match base {
            Base::Stage => {
                let all = self.physics.all.iter().copied();
                all.filter(|&n| !self.nodes[n].instanced).collect()
            }
            Base::Prototype(root) => {
                let all = self.physics.among(self.subtree(root)).iter().copied();
                all.filter(|&n| !below_instancer(n, root)).collect()
            }
            Base::Selected(root) => {
                let all = self.physics.among(self.subtree(root)).iter().copied();
                all.filter(|&n| !self.nodes[n].instanced).collect()
            }
        }
    }

    /// Whether the prototypes of instancer `ins` hold physics prims, in their own instancers
    /// too.
    pub(super) fn places_physics(&self, ins: usize) -> Result<bool, String> {
        if self.physics.all.is_empty() {
            return Ok(false);
        }
        let (mut left, mut seen) = (vec![ins], HashSet::new());
        while let Some(ins) = left.pop() {
            if !seen.insert(ins) {
                continue;
            }
            for path in self.targets(ins, "prototypes")? {
                let Some(&root) = self.by_path.get(path.as_str()) else {
                    continue;
                };
                if !self.physics_in(Base::Prototype(root)).is_empty() {
                    return Ok(true);
                }
                let nested = self.subtree(root);
                left.extend(nested.filter(|&k| self.nodes[k].ty == "PointInstancer"));
            }
        }
        Ok(false)
    }

    /// The prims of `site` that follow a clip which moves them within its base: kinematic
    /// bodies, and colliders of no body.
    pub(super) fn followers(&self, site: &Site) -> Vec<usize> {
        let mut out = self.physics_in(site.base);
        out.retain(|&n| {
            let body = self.body_at(site.base, n);
            let own = body == Some(n) || (body.is_none() && self.physics.colliders.contains(&n));
            own && self.moves_in(site.base, n) && self.cooks(site, n)
        });
        out
    }

    /// The body of `site` at or above node `n` that its consumer moves, with what `n` holds.
    pub(super) fn carrier(&self, site: &Site, n: usize) -> Result<Option<usize>, String> {
        let Some(b) = self.body_at(site.base, n) else {
            return Ok(None);
        };
        let moved = self.cooks(site, b) && self.carried(site, b);
        Ok((moved && !Self::flat(self.space(site, b)?)).then_some(b))
    }

    /// Warns where an xform moves node `n`, whose copies `body` carries, against it.
    pub(super) fn warn_moving(&mut self, n: usize, body: usize) {
        if self.moves_below(n, body) {
            let path = self.nodes[n].prim.path().as_str();
            self.warnings.push(format!(
                "{path}: its xform moves it against the body that carries it, where it stays as \
                 the time read puts it"
            ));
        }
    }

    /// Warns of the stage's lights and cameras on bodies, which no body lists.
    pub(super) fn warn_carried(&mut self, stage: &Site) -> Result<(), String> {
        if self.physics.bodies.is_empty() {
            return Ok(());
        }
        let mut warnings = Vec::new();
        for (n, node) in self.nodes.iter().enumerate() {
            let path = node.prim.path().as_str();
            let mesh = matches!(node.ty.as_str(), "Mesh" | "PortalLight");
            let what = if !mesh && !node.shown.hidden() && lux::is_light(&node.prim)? {
                "light"
            } else if node
                .prim
                .is_a("Camera")
                .map_err(|e| format!("{path}: {e}"))?
            {
                "camera"
            } else {
                continue;
            };
            if !node.instanced && self.carrier(stage, n)?.is_some() {
                warnings.push(left_behind(path, what));
            }
        }
        self.warnings.append(&mut warnings);
        Ok(())
    }

    /// The physics of one copy of each model with some of its own: each drawn prototype that
    /// has a copy which can be simulated, and each selected prim. `framed` are the models of
    /// selected prims and bodies, and `roots` those of the skeletal roots that bodies carry, with
    /// the nodes of the root and the body.
    pub(super) fn own_physics(
        &self,
        instancing: &Instancing,
        framed: &[Framed],
        roots: &[(usize, usize, usize)],
        models: &mut Vec<Building>,
        holders: &mut [Vec<(usize, DMat4)>],
        bakes: &mut Bakes,
    ) -> Result<Vec<ModelPhysics>, String> {
        let mut out = Vec::new();
        let standing: HashSet<Base> = instancing
            .sites
            .iter()
            .filter(|s| !Self::flat(s.copy))
            .map(|s| s.base)
            .collect();
        for (&(root, drawn), p) in &instancing.prototypes {
            let base = Base::Prototype(root);
            if !drawn || !p.physical || !standing.contains(&base) {
                continue;
            }
            let site = Site::new(base);
            let mut carries = Carries::new();
            for &(m, holder) in &p.models {
                if let Some(b) = holder
                    && self.carrier(&site, b)?.is_some()
                {
                    let held = carries.entry((0, b)).or_default();
                    held.push((m, DMat4::IDENTITY));
                }
            }
            out.push(ModelPhysics {
                model: p.models[0].0,
                base,
                carries,
            });
        }
        for &(model, top, _) in framed {
            let base = Base::Selected(top);
            if !models[model].chosen || self.physics_in(base).is_empty() {
                continue;
            }
            let site = Site::new(base);
            let mut carries = Carries::new();
            let back = self.root.inverse();
            for &(m, f, _) in framed.iter().filter(|f| self.under(f.1, top)) {
                if let Some(b) = self.carrier(&site, f)? {
                    let copy = self.to_frame(top, f)? * back;
                    let (m, copy, _) = bakes.settle(models, holders, m, copy)?;
                    carries.entry((0, b)).or_default().push((m, copy));
                }
            }
            let world = self.nodes[top].world * back;
            let reached = roots
                .iter()
                .filter(|r| self.under(r.1, top) && !Self::flat(world));
            for &(m, n, _) in reached {
                if let Some(b) = self.carrier(&site, n)? {
                    let (m, copy, _) = bakes.settle(models, holders, m, world.inverse())?;
                    carries.entry((0, b)).or_default().push((m, copy));
                }
            }
            out.push(ModelPhysics {
                model,
                base,
                carries,
            });
        }
        Ok(out)
    }

    /// The physics entries of the stage, `sites`, whose bodies carry `carries`, and of its models,
    /// `own`, with their collision geometry by entry name.
    pub(super) fn physics_entries(
        &mut self,
        sites: &[Site],
        carries: &Carries,
        own: &[ModelPhysics],
        rigs: &Rigs<'_>,
    ) -> Result<(Vec<ScenePhysics>, Collision), String> {
        if self.physics.is_empty() {
            return Ok(Default::default());
        }
        let mut records = self.physics_records()?;
        let stage = self.physics_entry(&mut records, sites, carries, rigs)?;
        let mut out = Vec::new();
        if !(records.worlds.is_empty() && stage.is_empty()) {
            out.push(stage);
        }
        for p in own {
            let site = Site {
                partition: Some(0),
                ..Site::new(p.base)
            };
            let mut entry = self.physics_entry(&mut records, &[site], &p.carries, rigs)?;
            entry.model = Some(rigs.models[p.model].name.clone());
            if !entry.is_empty() {
                out.push(entry);
            }
        }
        records.share(&mut out);
        Ok((out, records.collision))
    }

    /// Whether the entry of `site` holds node `n`: with [`UsdSettings::models`], the stage's
    /// holds what is under a selected prim, and the bodies that hold one or an instancer.
    ///
    /// [`UsdSettings::models`]: super::UsdSettings::models
    fn cooks(&self, site: &Site, n: usize) -> bool {
        site.base != Base::Stage
            || self.settings.models.is_empty()
            || self.chosen[n].is_some()
            || (self.physics.bodies.contains_key(&n)
                && self
                    .subtree(n)
                    .any(|k| self.chosen[k] == Some(k) || self.nodes[k].ty == "PointInstancer"))
    }

    /// Reads what the entries of the source share: its worlds and collision groups.
    pub(super) fn physics_records(&mut self) -> Result<Records, String> {
        let mut records = Records::default();
        for n in std::mem::take(&mut self.physics.scenes) {
            let name = self.nodes[n].prim.path().as_str().to_string();
            let direction = self.vector(n, tokens::PHYSICS_GRAVITY_DIRECTION)?;
            let direction = match direction == DVec3::ZERO {
                true => DVec3::NEG_Y,
                false => {
                    let turned = DMat3::from_mat4(self.root) * direction.normalize();
                    turned.normalize()
                }
            };
            let magnitude = self.number(n, tokens::PHYSICS_GRAVITY_MAGNITUDE)?;
            let magnitude = match magnitude < -SENTINEL {
                true => 9.81,
                false => magnitude * self.meters_per_unit()?,
            };
            let index = records.worlds.len() as u32;
            records.world_of.insert(name.clone(), index);
            records.worlds.push(World {
                name,
                gravity: (direction * magnitude + DVec3::ZERO).as_vec3(),
            });
        }
        let fail = |e: openusd::Error| format!("collision groups: {e}");
        records.groups = usd_physics::collision_group_table(&self.stage).map_err(fail)?;
        for path in records.groups.groups() {
            let prim = self.stage.prim(path.clone());
            let prim = prim.map_err(|e| format!("{path}: {e}"))?;
            let group = CollisionGroup::from_prim_unchecked(prim);
            let query = group.colliders_collection().membership_query();
            records.members.push(query.map_err(fail)?);
        }
        Ok(records)
    }

    /// The world node `n` names, else the first.
    fn world(&mut self, records: &mut Records, n: usize) -> Result<Option<u32>, String> {
        let owners = self.targets(n, tokens::PHYSICS_SIMULATION_OWNER)?;
        let first = (!records.worlds.is_empty()).then_some(0);
        let Some(owner) = owners.first() else {
            return Ok(first);
        };
        let path = self.nodes[n].prim.path().as_str().to_string();
        if owners.len() > 1 {
            self.tell(
                records,
                format!("{path}: names several simulation owners, and belongs to {owner} alone"),
            );
        }
        let world = records.world_of.get(owner.as_str()).copied();
        if world.is_none() {
            self.tell(
                records,
                format!("{path}: its simulation owner {owner} is no PhysicsScene of the stage"),
            );
        }
        Ok(world.or(first))
    }

    /// What `PhysicsMassAPI` states of node `n`.
    fn mass(&mut self, n: usize) -> Result<Mass, String> {
        if !self.applies(n, tokens::PHYSICS_MASS_API)? {
            return Ok(Mass::default());
        }
        let (mpu, kpu) = (self.meters_per_unit()?, self.kilograms_per_unit()?);
        let inertia = self.vector(n, tokens::PHYSICS_DIAGONAL_INERTIA)?;
        let center = self.vector(n, tokens::PHYSICS_CENTER_OF_MASS)?;
        Ok(Mass {
            mass: self.number(n, tokens::PHYSICS_MASS)?.max(0.0) * kpu,
            density: self.number(n, tokens::PHYSICS_DENSITY)?.max(0.0) * kpu / mpu.powi(3),
            inertia: (inertia.length() > GIVEN).then(|| inertia * (kpu * mpu * mpu)),
            axes: self.rotation(n, tokens::PHYSICS_PRINCIPAL_AXES)?,
            center: center.is_finite().then_some(center),
        })
    }

    fn kilograms_per_unit(&self) -> Result<f64, String> {
        let held = usd_physics::mass_units::stage_kilograms_per_unit(&self.stage);
        held.map_err(|e| format!("kilogramsPerUnit: {e}"))
    }

    fn body_facts(&mut self, records: &mut Records, n: usize) -> Result<Rc<BodyFacts>, String> {
        if let Some(b) = records.bodies.get(&n) {
            return Ok(Rc::clone(b));
        }
        let spin = self.vector(n, tokens::PHYSICS_ANGULAR_VELOCITY)?;
        let facts = Rc::new(BodyFacts {
            mass: self.mass(n)?,
            world: self.world(records, n)?,
            starts_asleep: self.flag(n, tokens::PHYSICS_STARTS_ASLEEP)?,
            velocity: self.vector(n, tokens::PHYSICS_VELOCITY)?,
            angular_velocity: spin * std::f64::consts::PI / 180.0,
        });
        records.bodies.insert(n, Rc::clone(&facts));
        Ok(facts)
    }

    /// The physics material `prim` binds.
    fn physics_material(
        &mut self,
        records: &mut Records,
        prim: &usd::Prim,
    ) -> Result<Option<u32>, String> {
        let Some(path) = self.bound_material(prim, usd_physics::MATERIAL_PURPOSE)? else {
            return Ok(None);
        };
        if let Some(&m) = records.material_of.get(path.as_str()) {
            return Ok(m);
        }
        let node = self.by_path.get(path.as_str()).copied();
        let node = match node {
            Some(n) if self.applies(n, tokens::PHYSICS_MATERIAL_API)? => n,
            _ => {
                records.material_of.insert(path.as_str().to_string(), None);
                return Ok(None);
            }
        };
        let (mpu, kpu) = (self.meters_per_unit()?, self.kilograms_per_unit()?);
        let material = Material {
            name: path.as_str().to_string(),
            static_friction: self.number(node, tokens::PHYSICS_STATIC_FRICTION)? as f32,
            dynamic_friction: self.number(node, tokens::PHYSICS_DYNAMIC_FRICTION)? as f32,
            restitution: self.number(node, tokens::PHYSICS_RESTITUTION)? as f32,
        };
        let density = self.number(node, tokens::PHYSICS_DENSITY)?;
        let index = records.materials.len() as u32;
        records.materials.push(material);
        records.densities.push(density.max(0.0) * kpu / mpu.powi(3));
        records
            .material_of
            .insert(path.as_str().to_string(), Some(index));
        Ok(Some(index))
    }

    /// Collider `n`, or `None` with a warning for one that has no shape.
    fn collider_facts(
        &mut self,
        records: &mut Records,
        n: usize,
    ) -> Result<Option<Rc<ColliderFacts>>, String> {
        if let Some(c) = records.colliders.get(&n) {
            return Ok(c.clone());
        }
        let prim = self.nodes[n].prim.clone();
        let base = self.physics_material(records, &prim)?;
        let mut material = base;
        let mut materials = Vec::new();
        let round = |axis, height: f64, bottom: f64, top: f64, capped| Form::Round {
            axis,
            half: height / 2.0,
            bottom,
            top,
            capped,
        };
        let ty = self.nodes[n].ty.clone();
        let form = match ty.as_str() {
            "Sphere" => Some(Form::Sphere {
                radius: self.number(n, "radius")?,
            }),
            "Cube" => Some(Form::Cube {
                half: self.number(n, "size")?.abs() / 2.0,
            }),
            "Capsule" | "Cylinder" | "Cone" => {
                let r = self.number(n, "radius")?;
                let top = if ty == "Cone" { 0.0 } else { r };
                let height = self.number(n, "height")?;
                Some(round(
                    self.axis(n, "axis")?,
                    height,
                    r,
                    top,
                    ty == "Capsule",
                ))
            }
            "Capsule_1" | "Cylinder_1" => {
                let (bottom, top) = (
                    self.number(n, "radiusBottom")?,
                    self.number(n, "radiusTop")?,
                );
                let height = self.number(n, "height")?;
                let capped = ty == "Capsule_1";
                Some(round(self.axis(n, "axis")?, height, bottom, top, capped))
            }
            "Plane" => Some(Form::Plane {
                axis: self.axis(n, "axis")?,
            }),
            "Points" => self.point_cloud(records, n)?.map(Form::Points),
            "Mesh" => {
                let mesh = self.mesh_form(records, n, base, &mut materials)?;
                material = base.or_else(|| materials.iter().copied().flatten().next());
                Some(Form::Mesh(mesh))
            }
            _ => {
                let path = prim.path().as_str();
                self.warnings.push(format!(
                    "{path}: applies PhysicsCollisionAPI to a {}, which has no collision shape",
                    match ty.as_str() {
                        "" => "prim without a type",
                        ty => ty,
                    }
                ));
                None
            }
        };
        let facts = match form {
            None => None,
            Some(form) => Some(Rc::new(ColliderFacts {
                form,
                mass: self.mass(n)?,
                density: base.map_or(0.0, |m| records.densities[m as usize]),
                materials,
                material,
                world: self.world(records, n)?,
                filter: records.filter(prim.path()),
            })),
        };
        records.colliders.insert(n, facts.clone());
        Ok(facts)
    }

    /// The centers and radii of `Points` prim `n`: `_ParseSpherePointsShapeDesc`, which needs a
    /// width per point.
    fn point_cloud(
        &mut self,
        records: &mut Records,
        n: usize,
    ) -> Result<Option<Vec<(DVec3, f64)>>, String> {
        let points = self.held(n, "points")?;
        let (points, _) = points.as_chunks::<3>();
        let prim = self.nodes[n].prim.clone();
        let widths = self.reader(&prim).primvar("widths", 1, Some("widths"))?;
        let width = |i: usize| widths.as_ref().and_then(|w| Some(w.at(i, 0, i)?[0]));
        let at = points.iter().enumerate();
        let spheres: Option<Vec<_>> = at
            .map(|(i, &p)| Some((DVec3::from_array(p), width(i)? / 2.0)))
            .collect();
        if spheres.is_none() {
            let path = prim.path().as_str();
            let warning = format!("{path}: states no width for each point, so they have no shape");
            self.tell(records, warning);
        }
        Ok(spheres)
    }

    /// `Mesh` prim `n`, the slots of whose triangles go to `materials`; `base` is what the mesh
    /// itself binds.
    fn mesh_form(
        &mut self,
        records: &mut Records,
        n: usize,
        base: Option<u32>,
        materials: &mut Vec<Option<u32>>,
    ) -> Result<MeshForm, String> {
        let prim = self.nodes[n].prim.clone();
        let path = prim.path().as_str();
        for name in ["points", "faceVertexCounts", "faceVertexIndices"] {
            self.held(n, name)?;
        }
        let mesh = MeshPrim::shape(&self.reader(&prim))?;
        let double_sided = MeshFacts::read(&self.reader(&prim))?.double_sided;
        let mut bound = vec![base; mesh.counts.len()];
        for (subset, faces) in self.material_subsets(n)? {
            let material = self.physics_material(records, &subset)?;
            for f in faces {
                let face = usize::try_from(f).ok().and_then(|f| bound.get_mut(f));
                let at = subset.path();
                *face.ok_or_else(|| format!("{at}: face {f} past the mesh"))? = material;
            }
        }
        let approximation = match self.applies(n, tokens::PHYSICS_MESH_COLLISION_API)? {
            false => Approximation::None,
            true => {
                let token = self.reader(&prim).token(tokens::PHYSICS_APPROXIMATION)?;
                let token = token.unwrap_or_default();
                Approximation::from_token(&token).unwrap_or_else(|| {
                    self.warnings.push(format!(
                        "{path}: {token} is no approximation of the schema's; it collides as its \
                         triangles"
                    ));
                    Approximation::None
                })
            }
        };
        if approximation == Approximation::ConvexDecomposition {
            self.warnings.push(format!(
                "{path}: collides as its convex hull, not as a set of them"
            ));
        }
        let smooth = !mesh.polygonal() && self.settings.subdivision == Subdivision::Cage;
        if smooth && !mesh.catmull_clark() {
            return Err(format!(
                "{path}: collides as a subdivision surface, which only Catmull-Clark meshes do"
            ));
        }
        let (points, faces) = match smooth {
            false => (mesh.points.clone(), mesh.triangles()),
            true => {
                let cage = mesh.cage();
                let fail = |e: String| format!("{path}: {e}");
                subd::check(&cage, 1).map_err(fail)?;
                let size = longest_side(&mesh.points);
                let error = f64::from(self.settings.physics.error) * size;
                let made = subd::quads(&cage, error, MOST_LEVELS).map_err(fail)?;
                let points = made.points.iter().map(|&p| Vec3::from(p).as_dvec3());
                let halves = made.quads.iter().zip(&made.faces).flat_map(|(q, &face)| {
                    [([q[0], q[1], q[2]], face), ([q[0], q[2], q[3]], face)]
                });
                (points.collect(), halves.collect())
            }
        };
        let mut triangles = Vec::with_capacity(faces.len());
        for (corners, face) in faces {
            let slot = match materials.iter().position(|&m| m == bound[face]) {
                Some(s) => s,
                None => {
                    materials.push(bound[face]);
                    materials.len() - 1
                }
            };
            let slot = u16::try_from(slot)
                .map_err(|_| format!("{path}: binds more than 65536 physics materials"))?;
            triangles.push((corners, slot));
        }
        Ok(MeshForm {
            points,
            triangles,
            left_handed: mesh.left_handed(),
            double_sided,
            approximation,
        })
    }

    /// The shapes of collider `n`, `facts`, at `stretch`, and with `weighed` what they hold.
    fn pieces(
        &mut self,
        records: &mut Records,
        n: usize,
        facts: &ColliderFacts,
        stretch: Stretch,
        weighed: bool,
    ) -> Rc<Vec<Piece>> {
        let key = (n, stretch, weighed);
        if let Some(p) = records.pieces.get(&key) {
            return Rc::clone(p);
        }
        let path = self.nodes[n].prim.path().as_str().to_string();
        let lengths = stretch.lengths();
        let hulled = matches!(&facts.form, Form::Mesh(_) | Form::Plane { .. });
        if stretch.shears() && !hulled {
            self.tell(
                records,
                format!("{path}: is sheared, which its collision shape is not"),
            );
        }
        let across = |axis: usize| (lengths[(axis + 1) % 3], lengths[(axis + 2) % 3]);
        let uneven = |a: f64, b: f64| (a - b).abs() > UNEVEN * a.max(b);
        let round = match &facts.form {
            Form::Sphere { .. } | Form::Points(_) => {
                uneven(lengths.min_element(), lengths.max_element())
            }
            Form::Round { axis, .. } => {
                let (a, b) = across(*axis);
                uneven(a, b)
            }
            _ => false,
        };
        if round {
            let warning = format!(
                "{path}: is scaled unevenly across its round shape, which takes the larger scale"
            );
            self.tell(records, warning);
        }
        let largest = lengths.max_element();
        let pieces = match &facts.form {
            Form::Sphere { radius } => ball(radius * largest, DVec3::ZERO).into_iter().collect(),
            Form::Points(points) => {
                let m = stretch.matrix();
                let each = points.iter().filter_map(|&(p, r)| ball(r * largest, m * p));
                each.collect()
            }
            Form::Cube { half } => {
                let half = lengths * *half;
                let full = half.min_element() > 0.0;
                let piece = || Piece {
                    geometry: Geometry::Box {
                        half_extents: half.as_vec3(),
                    },
                    pose: Rigid::IDENTITY,
                    solid: Solid::of_box(half),
                    radius: half.length(),
                };
                full.then(piece).into_iter().collect()
            }
            &Form::Round {
                axis,
                half,
                bottom,
                top,
                capped,
            } => {
                let (a, b) = across(axis);
                let mut ends = [bottom.max(0.0) * a.max(b), top.max(0.0) * a.max(b)];
                // The rigid part keeps x where the mirror turned it.
                if axis == 0 && stretch.mirrors() {
                    ends.reverse();
                }
                round_piece(half.max(0.0) * lengths[axis], ends, capped, from_y(axis))
                    .into_iter()
                    .collect()
            }
            &Form::Plane { axis } => {
                let turn = match axis == 0 && stretch.mirrors() {
                    true => from_y(0).conjugate(),
                    false => from_y(axis),
                };
                vec![Piece {
                    geometry: Geometry::Plane,
                    pose: Rigid {
                        position: DVec3::ZERO,
                        rotation: turn,
                    },
                    solid: Solid::EMPTY,
                    radius: 0.0,
                }]
            }
            Form::Mesh(mesh) => self.mesh_piece(records, mesh, stretch, weighed),
        };
        if pieces.is_empty() {
            self.tell(
                records,
                format!("{path}: has no extent, so it collides with nothing"),
            );
        }
        let pieces = Rc::new(pieces);
        records.pieces.insert(key, Rc::clone(&pieces));
        pieces
    }

    fn mesh_piece(
        &self,
        records: &mut Records,
        mesh: &MeshForm,
        stretch: Stretch,
        weighed: bool,
    ) -> Vec<Piece> {
        let m = stretch.matrix();
        let points: Vec<DVec3> = mesh.points.iter().map(|&p| m * p).collect();
        let flip = mesh.left_handed != stretch.mirrors();
        let surface = Surface::new(&points, mesh.triangles.iter().copied(), flip);
        if surface.is_empty() {
            return Vec::new();
        }
        let settings = &self.settings.physics;
        let points = surface.points();
        let radius = |from: DVec3| points.iter().map(|p| p.distance(from)).fold(0.0, f64::max);
        let hull = || Hull::new(&points, settings.hull_points.max(4));
        let still = |geometry, solid| Piece {
            geometry,
            pose: Rigid::IDENTITY,
            solid,
            radius: radius(DVec3::ZERO),
        };
        let piece = match mesh.approximation {
            Approximation::None | Approximation::MeshSimplification => {
                let surface = match mesh.approximation {
                    Approximation::None => surface,
                    _ => surface.simplified(settings.error),
                };
                let solid = match weighed {
                    true => surface.solid().or_else(|| Some(hull()?.solid())),
                    false => None,
                };
                let geometry = Geometry::Mesh {
                    geometry: records.geometry(surface.into_geometry().to_bytes()),
                    double_sided: mesh.double_sided,
                };
                Some(still(geometry, solid.unwrap_or(Solid::EMPTY)))
            }
            Approximation::ConvexHull | Approximation::ConvexDecomposition => hull().map(|h| {
                let solid = h.solid();
                let geometry = Geometry::Mesh {
                    geometry: records.geometry(collision::hulls(&[h]).to_bytes()),
                    double_sided: false,
                };
                still(geometry, solid)
            }),
            Approximation::BoundingSphere => {
                let (center, radius) = collision::ball(&points);
                ball(radius, center)
            }
            Approximation::BoundingCube => hull().map(|h| {
                let b = collision::fitting_box(&points, &h);
                Piece {
                    geometry: Geometry::Box {
                        half_extents: b.half.as_vec3(),
                    },
                    pose: Rigid {
                        position: b.center,
                        rotation: b.rotation,
                    },
                    solid: Solid::of_box(b.half),
                    radius: b.half.length(),
                }
            }),
        };
        piece.into_iter().collect()
    }

    /// The clip that moves node `n` of `site`, which stands at `pose`, and the reach of a point
    /// `radius` from it.
    fn follow(
        &mut self,
        records: &mut Records,
        site: &Site,
        n: usize,
        pose: Rigid,
        rigs: &Rigs<'_>,
    ) -> Result<Option<SceneFollow>, String> {
        let inner = self.moves_in(site.base, n);
        let path = self.nodes[n].prim.path().as_str();
        let (model, joint, placement) = match (site.base, inner, site.frame) {
            (_, false, None) => return Ok(None),
            (_, false, Some((m, joint))) => (m, joint, DMat4::IDENTITY),
            (_, true, Some(_)) => {
                let warning = format!(
                    "{path}: moves within an instance that moves too, which one joint can't \
                     follow; it stays where the time read puts it"
                );
                self.tell(records, warning);
                return Ok(None);
            }
            (base, true, None) => {
                let model = match base {
                    Base::Stage => rigs.stage.get(&n),
                    Base::Prototype(root) | Base::Selected(root) => rigs.inner.get(&(root, n)),
                };
                let &model = model.ok_or_else(|| format!("{path}: no rig moves it"))?;
                let (joint, _) = self.attach(&rigs.rigs[&model], &rigs.models[model], n)?;
                (model, joint, site.copy)
            }
        };
        let at = placement * rigs.rigs[&model].binds[usize::from(joint)];
        if Self::flat(at) {
            let warning = format!(
                "{path}: follows a joint that collapses an axis; it stays where the time read \
                 puts it"
            );
            self.tell(records, warning);
            return Ok(None);
        }
        Ok(Some(SceneFollow {
            skeleton: rigs.first
                + rigs.models[model]
                    .rig_skeleton
                    .expect("a rig has a skeleton"),
            joint,
            offset: at.inverse() * pose.matrix(),
            placement,
            reach: 0.0,
        }))
    }
}

impl Importer<'_> {
    /// The entry of `sites`, whose tables [`Records::share`] fills in.
    pub(super) fn physics_entry(
        &mut self,
        records: &mut Records,
        sites: &[Site],
        carries: &Carries,
        rigs: &Rigs<'_>,
    ) -> Result<ScenePhysics, String> {
        let mut entry = Entry::new(sites);
        let mut held = Vec::with_capacity(sites.len());
        for site in sites {
            let prims = match records.prims.get(&site.base) {
                Some(p) => Rc::clone(p),
                None => {
                    let prims: Rc<[usize]> = self.physics_in(site.base).into();
                    records.prims.insert(site.base, Rc::clone(&prims));
                    prims
                }
            };
            held.push(prims);
        }
        let all = || {
            held.iter()
                .enumerate()
                .flat_map(|(s, p)| p.iter().map(move |&n| (s, n)))
        };
        for (s, n) in all() {
            if self.physics.bodies.contains_key(&n) {
                self.add_body(records, &mut entry, (s, n), carries, rigs)?;
            }
        }
        for (s, n) in all() {
            if self.physics.colliders.contains(&n) {
                self.add_shapes(records, &mut entry, (s, n), rigs)?;
            }
        }
        self.weigh_bodies(records, &mut entry, &all().collect::<Vec<_>>())?;
        for (s, n) in all() {
            if self.physics.joints.contains(&n) {
                self.add_joint(records, &mut entry, (s, n))?;
            }
        }
        for (s, n) in all() {
            if self.physics.pairs.contains(&n) {
                self.add_pairs(records, &mut entry, (s, n))?;
            }
        }
        let mut out = entry.out;
        out.info.excluded = entry.excluded.into_iter().collect();
        Ok(out)
    }

    fn partition_in(&self, site: &Site, n: usize) -> u32 {
        site.partition.unwrap_or_else(|| self.partition_of[n]) as u32
    }

    fn add_body(
        &mut self,
        records: &mut Records,
        entry: &mut Entry<'_>,
        (s, n): SitePrim,
        carries: &Carries,
        rigs: &Rigs<'_>,
    ) -> Result<(), String> {
        let site = &entry.sites[s];
        if !self.cooks(site, n) {
            return Ok(());
        }
        let path = self.nodes[n].prim.path().as_str().to_string();
        let at = self.space(site, n)?;
        if Self::flat(at) {
            let warning = format!("{path}: its transform collapses an axis, so it is no body");
            self.tell(records, warning);
            return Ok(());
        }
        let (pose, stretch) = Stretch::split(at);
        let facts = self.body_facts(records, n)?;
        let parent = at * self.nodes[n].local.inverse();
        let (above, turned) = Stretch::split(parent);
        let turn = above.rotation * turned.turn();
        let carried = self.carried(site, n);
        let follow = match carried {
            true => None,
            false => self.follow(records, site, n, pose, rigs)?,
        };
        let models = carries.get(&(s, n)).into_iter().flatten();
        let models = models
            .filter(|(m, _)| !rigs.models[*m].is_empty())
            .map(|&(m, copy)| (rigs.models[m].name.clone(), pose.inverse() * copy));
        let out = &mut entry.out;
        entry.body_of.insert((s, n), out.info.bodies.len() as u32);
        out.carries.push(models.collect());
        out.bodies.push(follow);
        out.info.bodies.push(Body {
            name: self.name_in(site, n),
            partition: self.partition_in(site, n),
            world: facts.world,
            kind: self.physics.bodies[&n],
            starts_asleep: facts.starts_asleep,
            pose: pose.pose(),
            // `weigh_bodies` settles these.
            mass: 0.0,
            center_of_mass: Vec3::ZERO,
            inertia: Vec3::ZERO,
            inertia_rotation: Quat::IDENTITY,
            linear_velocity: narrow(DMat3::from_mat4(parent) * facts.velocity),
            angular_velocity: narrow(turn * facts.angular_velocity),
            models: Vec::new(),
            follow: None,
        });
        entry.stretches.push(stretch);
        entry.weights.push(Vec::new());
        Ok(())
    }

    /// The body that holds node `n` of site `s` of `sites`, by site and node, and its prim's space
    /// from the node's.
    fn on_body(
        &self,
        sites: &[Site],
        (s, n): SitePrim,
    ) -> Result<Option<(SitePrim, DMat4)>, String> {
        let site = &sites[s];
        if let Some(b) = self.body_at(site.base, n) {
            return Ok(Some(((s, b), self.relative(site.base, b, n)?)));
        }
        let Some(w) = &site.within else {
            return Ok(None);
        };
        Ok(Some((w.body, w.local * self.base_space(site.base, n)?)))
    }

    /// Whether a clip moves node `n` of `site` against the body at `b`, by site and node, that
    /// holds it, or without one against the entry.
    fn moves_against(&self, site: &Site, body: Option<SitePrim>, n: usize) -> bool {
        match body {
            Some((_, b)) if self.body_at(site.base, n) == Some(b) => self.moves_below(n, b),
            Some(_) => self.moves_in(site.base, n),
            None => site.frame.is_some() || self.moves_in(site.base, n),
        }
    }

    fn add_shapes(
        &mut self,
        records: &mut Records,
        entry: &mut Entry<'_>,
        (s, n): SitePrim,
        rigs: &Rigs<'_>,
    ) -> Result<(), String> {
        let site = &entry.sites[s];
        let holder = self.on_body(entry.sites, (s, n))?;
        let body = match holder {
            Some((key, _)) => match entry.body_of.get(&key) {
                Some(&b) => Some(b),
                None => return Ok(()),
            },
            None => {
                // A body above a selected prim is not of its model.
                let outside = match site.base {
                    Base::Selected(root) => self.body_at(Base::Stage, root).is_some(),
                    _ => false,
                };
                if outside || !self.cooks(site, n) {
                    return Ok(());
                }
                None
            }
        };
        let Some(facts) = self.collider_facts(records, n)? else {
            return Ok(());
        };
        let path = self.nodes[n].prim.path().as_str().to_string();
        let at = match (body, holder) {
            (Some(b), Some((_, m))) => DMat4::from_mat3(entry.stretches[b as usize].matrix()) * m,
            _ => self.space(site, n)?,
        };
        if Self::flat(at) {
            let warning = format!("{path}: its transform collapses an axis, so it has no shape");
            self.tell(records, warning);
            return Ok(());
        }
        if body.is_some() && self.moves_against(site, holder.map(|h| h.0), n) {
            let warning = format!(
                "{path}: its xform moves it against its body, where it stays as the time read \
                 puts it"
            );
            self.tell(records, warning);
        }
        let dynamic = body
            .map(|b| entry.out.info.bodies[b as usize].kind)
            .is_some_and(|k| k == BodyKind::Dynamic);
        let of_triangles = matches!(&facts.form, Form::Mesh(m) if m.of_triangles());
        if dynamic && matches!(facts.form, Form::Plane { .. }) {
            let warning = format!(
                "{path}: is an endless plane, which a dynamic body can't collide with, so it is \
                 left out"
            );
            self.tell(records, warning);
            return Ok(());
        }
        if dynamic && of_triangles {
            let warning = format!(
                "{path}: is a triangle mesh on a dynamic body, which engines may not collide with \
                 others; an approximation of it is"
            );
            self.tell(records, warning);
        }
        let (pose, stretch) = Stretch::split(at);
        let pieces = self.pieces(records, n, &facts, stretch, body.is_some());
        let (name, partition) = (self.name_in(site, n), self.partition_in(site, n));
        let first = entry.out.info.shapes.len() as u32;
        for p in pieces.iter() {
            let pose = pose.after(p.pose);
            let mut follow = match body {
                Some(_) => None,
                None => self.follow(records, site, n, pose, rigs)?,
            };
            let body_follow = body.and_then(|b| entry.out.bodies[b as usize].as_mut());
            if let Some(f) = body_follow.or(follow.as_mut()) {
                let center = match body {
                    Some(_) => pose.position,
                    None => DVec3::ZERO,
                };
                let far = f.offset.transform_point3(center).length()
                    + spectral_norm(DMat3::from_mat4(f.offset)) * p.radius;
                f.reach = f.reach.max(far);
            }
            entry.out.shapes.push(follow);
            entry.out.info.shapes.push(Shape {
                name: name.clone(),
                body,
                partition,
                world: match body {
                    Some(b) => entry.out.info.bodies[b as usize].world,
                    None => facts.world,
                },
                pose: pose.pose(),
                geometry: p.geometry,
                materials: match of_triangles {
                    true => facts.materials.clone(),
                    false => vec![facts.material],
                },
                filter: facts.filter,
                follow: None,
            });
        }
        let last = entry.out.info.shapes.len() as u32;
        entry.shapes_of.insert((s, n), first..last);
        if let Some(b) = body {
            let own = |p: &Piece| p.solid.placed(p.pose.rotation, p.pose.position);
            let solids: Vec<Solid> = pieces.iter().map(own).collect();
            entry.weights[b as usize].push(Weight {
                facts,
                stretch,
                pose,
                solid: Solid::sum(&solids),
            });
        }
        Ok(())
    }

    /// Settles the mass, center of mass and inertia of the bodies among `prims`, by site and node:
    /// `ComputeMassProperties`.
    fn weigh_bodies(
        &mut self,
        records: &mut Records,
        entry: &mut Entry<'_>,
        prims: &[SitePrim],
    ) -> Result<(), String> {
        for key in prims {
            let Some(&index) = entry.body_of.get(key) else {
                continue;
            };
            let given = self.body_facts(records, key.1)?.mass;
            let stretch = entry.stretches[index as usize];
            let turn = stretch.turn();
            let axes = given.axes.map(|q| turn.conjugate() * q);
            let center = given.center.map(|c| stretch.matrix() * c);
            let weights = &entry.weights[index as usize];
            let parts: Vec<Solid> = weights.iter().map(|w| weigh(w, &given)).collect();
            let mut sum = Solid::sum(&parts);
            let (mut mass, mut moments, mut rotation) = (given.mass, given.inertia, axes);
            if sum.volume > 0.0 {
                if mass > 0.0 {
                    sum = sum.times(mass / sum.volume);
                }
                mass = sum.volume;
                let complete = given.mass > 0.0 && moments.is_some() && center.is_some();
                if !complete {
                    if let Some(center) = center {
                        sum.inertia += collision::offset(center - sum.center) * mass;
                    }
                    let (held, turned) = principal(sum.inertia);
                    moments = moments.or_else(|| (held.min_element() > 0.0).then_some(held));
                    rotation = rotation.or(Some(turned));
                }
            }
            if mass <= 0.0 {
                mass = self.kilograms_per_unit()?;
            }
            let moments = match moments {
                Some(m) => m,
                None => {
                    // Nothing pushes a kinematic body, so its inertia does nothing.
                    if entry.out.info.bodies[index as usize].kind == BodyKind::Dynamic {
                        let path = self.nodes[key.1].prim.path().as_str();
                        let warning = format!(
                            "{path}: states no inertia, and has no collider with a volume to \
                             compute it from; it takes a ball's of radius 0.1 m"
                        );
                        self.tell(records, warning);
                    }
                    DVec3::splat(0.4 * mass * 0.1 * 0.1)
                }
            };
            let body = &mut entry.out.info.bodies[index as usize];
            body.mass = mass as f32;
            body.center_of_mass = narrow(center.unwrap_or(sum.center));
            body.inertia = narrow(moments);
            body.inertia_rotation = rotation.unwrap_or(DQuat::IDENTITY).normalize().as_quat();
        }
        Ok(())
    }

    /// Whether node `n` is among the prims of `base`.
    fn holds(&self, base: Base, n: usize) -> bool {
        match base {
            Base::Stage => !self.nodes[n].instanced,
            Base::Selected(root) => self.under(n, root) && !self.nodes[n].instanced,
            Base::Prototype(root) => {
                let above =
                    std::iter::successors(Some(n), |&k| self.nodes[k].parent.filter(|_| k != root));
                let mut last = n;
                for k in above {
                    if k != n && self.nodes[k].ty == "PointInstancer" {
                        return false;
                    }
                    last = k;
                }
                last == root
            }
        }
    }

    /// The prims of `entry` at `path`, by site and node, as a prim of site `s` names them: that
    /// site's, else each copy's.
    fn named(&self, entry: &Entry<'_>, s: usize, path: &sdf::Path) -> Vec<SitePrim> {
        let Some(&n) = self.by_path.get(path.as_str()) else {
            return Vec::new();
        };
        if self.holds(entry.sites[s].base, n) {
            return vec![(s, n)];
        }
        let bases = entry
            .sites_of
            .iter()
            .filter(|(base, _)| self.holds(*base, n));
        bases
            .flat_map(|(_, sites)| sites.iter().map(|&s| (s, n)))
            .collect()
    }

    /// Side `k` of joint `n` of site `s`, or `None` where it can't stand, which warns unless the
    /// entry leaves its body out.
    fn side(
        &mut self,
        records: &mut Records,
        entry: &Entry<'_>,
        (s, n): SitePrim,
        k: usize,
    ) -> Result<Option<Side>, String> {
        let path = self.nodes[n].prim.path().as_str().to_string();
        let rel = [tokens::PHYSICS_BODY0, tokens::PHYSICS_BODY1][k];
        let position = [tokens::PHYSICS_LOCAL_POS0, tokens::PHYSICS_LOCAL_POS1][k];
        let rotation = [tokens::PHYSICS_LOCAL_ROT0, tokens::PHYSICS_LOCAL_ROT1][k];
        let position = self.vector(n, position)?;
        let rotation = self.rotation(n, rotation)?.unwrap_or(DQuat::IDENTITY);
        let targets = self.targets(n, rel)?;
        let place = |m: DMat4| {
            let (pose, stretch) = Stretch::split(m);
            let frame = Rigid {
                position: m.transform_point3(position),
                rotation: pose.rotation * stretch.turn() * rotation,
            };
            (frame, stretch.mirrors())
        };
        let Some(target) = targets.first() else {
            // The frame of the world, or for a copy, of its instance.
            let site = &entry.sites[s];
            let world = match site.base {
                Base::Stage | Base::Prototype(_) => site.copy * self.root,
                Base::Selected(root) => self.root * self.nodes[root].world.inverse() * self.root,
            };
            if Self::flat(world) {
                return Ok(None);
            }
            let (frame, mirrors) = place(world);
            return Ok(Some(Side {
                body: None,
                frame,
                mirrors,
                collider: None,
            }));
        };
        if targets.len() > 1 {
            let warning = format!("{path}: {rel} names several prims, and holds {target} alone");
            self.tell(records, warning);
        }
        let named = self.named(entry, s, target);
        let &[(t, node)] = named.as_slice() else {
            // The entry of one model leaves out joints to what is not of it.
            if entry.whole() {
                let what = match named.is_empty() {
                    true => "no prim of the stage",
                    false => "a prim of several copies",
                };
                let warning = format!("{path}: {rel} names {target}, {what}, so it holds nothing");
                self.tell(records, warning);
            }
            return Ok(None);
        };
        let site = &entry.sites[t];
        let holder = self.on_body(entry.sites, (t, node))?;
        let (body, m) = match holder {
            Some((key, m)) => {
                let Some(&b) = entry.body_of.get(&key) else {
                    if self.cooks(&entry.sites[key.0], key.1) {
                        let warning = format!("{path}: holds {target}, which is no body");
                        self.tell(records, warning);
                    }
                    return Ok(None);
                };
                (
                    Some(b),
                    DMat4::from_mat3(entry.stretches[b as usize].matrix()) * m,
                )
            }
            None => (None, self.space(site, node)?),
        };
        if Self::flat(m) {
            let warning =
                format!("{path}: holds {target}, whose transform collapses an axis, so it is out");
            self.tell(records, warning);
            return Ok(None);
        }
        if self.moves_against(site, holder.map(|h| h.0), node) {
            let warning = format!(
                "{path}: holds {target}, which its xform moves; the joint stays where the time \
                 read puts it"
            );
            self.tell(records, warning);
        }
        let collider = match body {
            Some(_) => None,
            // The highest, as `_GetBodyPrim` finds it.
            None => std::iter::successors(Some(node), |&k| self.nodes[k].parent)
                .filter(|&k| entry.shapes_of.contains_key(&(t, k)))
                .last(),
        };
        let (frame, mirrors) = place(m);
        Ok(Some(Side {
            body,
            frame,
            mirrors,
            collider: collider.map(|c| (t, c)),
        }))
    }

    fn add_joint(
        &mut self,
        records: &mut Records,
        entry: &mut Entry<'_>,
        (s, n): SitePrim,
    ) -> Result<(), String> {
        if !self.flag(n, tokens::PHYSICS_JOINT_ENABLED)? {
            return Ok(());
        }
        let path = self.nodes[n].prim.path().as_str().to_string();
        let Some(a) = self.side(records, entry, (s, n), 0)? else {
            return Ok(());
        };
        let Some(b) = self.side(records, entry, (s, n), 1)? else {
            return Ok(());
        };
        if a.body == b.body {
            let what = match a.body {
                Some(_) => "one body to itself",
                None => "no body",
            };
            self.tell(records, format!("{path}: holds {what}, so it is left out"));
            return Ok(());
        }
        let collides = self.flag(n, tokens::PHYSICS_COLLISION_ENABLED)?;
        let (axis, kind) = self.joint_kind(records, n, a.mirrors)?;
        let frame = |side: &Side| {
            let turn = Rigid {
                position: DVec3::ZERO,
                rotation: from_x(axis),
            };
            side.frame.after(turn).pose()
        };
        let (mpu, kpu) = (self.meters_per_unit()?, self.kilograms_per_unit()?);
        let force = end(self.number(n, tokens::PHYSICS_BREAK_FORCE)?) * kpu * mpu;
        let torque = end(self.number(n, tokens::PHYSICS_BREAK_TORQUE)?) * kpu * mpu * mpu;
        let site = &entry.sites[s];
        entry.out.info.joints.push(Joint {
            name: self.name_in(site, n),
            bodies: [a.body, b.body],
            frames: [frame(&a), frame(&b)],
            partition: self.partition_in(site, n),
            collides,
            break_force: force as f32,
            break_torque: torque as f32,
            kind,
        });
        if !self.flag(n, tokens::PHYSICS_EXCLUDE_FROM_ARTICULATION)? {
            entry.links.insert((s, n), [a.body, b.body]);
        }
        // A joint holds no shape: the pair of a body and the collider it is held to is one of
        // its own.
        let still = [(&a, &b), (&b, &a)]
            .into_iter()
            .find_map(|(held, to)| Some((held.body?, to.collider.filter(|_| to.body.is_none())?)));
        if let Some((body, collider)) = still.filter(|_| !collides) {
            for shape in entry.shapes_of[&collider].clone() {
                entry.exclude(Collider::Body(body), Collider::Shape(shape));
            }
        }
        Ok(())
    }

    /// The axis joint `n` is about, and what it leaves free. Where what its first side stands on
    /// `mirrors`, slides run the other way.
    fn joint_kind(
        &mut self,
        records: &mut Records,
        n: usize,
        mirrors: bool,
    ) -> Result<(usize, JointKind), String> {
        let ty = self.nodes[n].ty.clone();
        let mpu = self.meters_per_unit()?;
        let prim = self.nodes[n].prim.clone();
        let path = prim.path().as_str();
        let axial = matches!(
            ty.as_str(),
            tokens::PHYSICS_REVOLUTE_JOINT
                | tokens::PHYSICS_PRISMATIC_JOINT
                | tokens::PHYSICS_SPHERICAL_JOINT
        );
        let axis = match axial {
            true => self.axis(n, tokens::PHYSICS_AXIS)?,
            false => 0,
        };
        let generic = ty == tokens::PHYSICS_JOINT;
        let drives: Vec<&str> = match ty.as_str() {
            tokens::PHYSICS_REVOLUTE_JOINT => vec![tokens::ANGULAR],
            tokens::PHYSICS_PRISMATIC_JOINT => vec![tokens::LINEAR],
            _ if generic => {
                let axes = Dof::ALL.into_iter().filter(|&d| d != Dof::Distance);
                axes.map(Dof::as_token).collect()
            }
            _ => Vec::new(),
        };
        let limits: Vec<&str> = match generic {
            true => Dof::ALL.map(Dof::as_token).to_vec(),
            false => Vec::new(),
        };
        let mut driven = Vec::new();
        let mut limited = Vec::new();
        for (schema, takes, held) in [
            (tokens::PHYSICS_DRIVE_API, &drives, &mut driven),
            (tokens::PHYSICS_LIMIT_API, &limits, &mut limited),
        ] {
            let names = prim.api_schema_instance_names(schema);
            for name in names.map_err(|e| format!("{path}: {e}"))? {
                if takes.contains(&name.as_str()) {
                    held.push(name.as_str().to_string());
                    continue;
                }
                let warning = format!("{path}: applies {schema}:{name}, which a {ty} doesn't take");
                self.tell(records, warning);
            }
        }
        let kind = match ty.as_str() {
            tokens::PHYSICS_FIXED_JOINT => JointKind::Fixed,
            tokens::PHYSICS_REVOLUTE_JOINT | tokens::PHYSICS_PRISMATIC_JOINT => {
                let low = self.number(n, tokens::PHYSICS_LOWER_LIMIT)?;
                let high = self.number(n, tokens::PHYSICS_UPPER_LIMIT)?;
                let slides = ty == tokens::PHYSICS_PRISMATIC_JOINT;
                let limit = match slides {
                    true => limit([low, high].map(|v| end(v) * mpu), mirrors),
                    false => limit([low, high].map(|v| radians(end(v))), false),
                };
                let drive = match driven.first() {
                    Some(name) => Some(self.drive(n, name, slides, mirrors)?),
                    None => None,
                };
                match slides {
                    true => JointKind::Prismatic { limit, drive },
                    false => JointKind::Revolute { limit, drive },
                }
            }
            tokens::PHYSICS_SPHERICAL_JOINT => {
                let mut cone = [f32::INFINITY; 2];
                let names = [
                    tokens::PHYSICS_CONE_ANGLE0_LIMIT,
                    tokens::PHYSICS_CONE_ANGLE1_LIMIT,
                ];
                for (angle, name) in cone.iter_mut().zip(names) {
                    let v = self.number(n, name)?;
                    if v >= 0.0 {
                        *angle = radians(end(v)) as f32;
                    }
                }
                JointKind::Spherical { cone }
            }
            tokens::PHYSICS_DISTANCE_JOINT => {
                let low = self.number(n, tokens::PHYSICS_MIN_DISTANCE)?;
                let high = self.number(n, tokens::PHYSICS_MAX_DISTANCE)?;
                let low = if low < 0.0 { f64::NEG_INFINITY } else { low };
                let high = if high < 0.0 { f64::INFINITY } else { high };
                if low > high {
                    let warning =
                        format!("{path}: its least distance is over its most, which holds alone");
                    self.tell(records, warning);
                }
                JointKind::Distance {
                    limit: limit([low.min(high), high].map(|v| end(v) * mpu), false),
                }
            }
            _ => {
                let mut axes = [Axis::FREE; 6];
                let mut distance = Limit::FREE;
                for name in &limited {
                    let low = self.number(n, &format!("limit:{name}:physics:low"))?;
                    let high = self.number(n, &format!("limit:{name}:physics:high"))?;
                    let dof = Dof::from_token(name).expect("one of its axes");
                    match degree(dof) {
                        None => distance = limit([low, high].map(|v| end(v) * mpu), false),
                        Some(k @ 0..3) => {
                            axes[k].limit = limit([low, high].map(|v| end(v) * mpu), mirrors);
                        }
                        Some(k) => {
                            axes[k].limit = limit([low, high].map(|v| radians(end(v))), false);
                        }
                    }
                }
                for name in &driven {
                    let dof = Dof::from_token(name).expect("one of its axes");
                    let k = degree(dof).expect("a distance takes no drive");
                    axes[k].drive = Some(self.drive(n, name, k < 3, mirrors)?);
                }
                let [x, y, z, about @ ..] = axes;
                JointKind::SixAxis {
                    linear: [x, y, z],
                    angular: about,
                    distance,
                }
            }
        };
        Ok((axis, kind))
    }

    /// The drive applied to joint `n` as `name`. Its force gains are per unit or degree
    /// of its axis (`schema.usda`: mass/second², or mass·distance²/degrees/second²).
    fn drive(
        &mut self,
        n: usize,
        name: &str,
        slides: bool,
        mirrors: bool,
    ) -> Result<Drive, String> {
        let attribute = |tail: &str| format!("drive:{name}:physics:{tail}");
        let (mpu, kpu) = (self.meters_per_unit()?, self.kilograms_per_unit()?);
        let prim = self.nodes[n].prim.clone();
        let ty = self.reader(&prim).token(&attribute("type"))?;
        let acceleration = ty.as_deref() == Some(tokens::ACCELERATION);
        let (step, most) = match slides {
            true => (mpu, kpu * mpu),
            false => (radians(1.0), kpu * mpu * mpu),
        };
        // An acceleration's are per second whatever the axis is measured in.
        let gain = match (acceleration, slides) {
            (true, _) => 1.0,
            (false, true) => kpu,
            (false, false) => most / step,
        };
        let step = if slides && mirrors { -step } else { step };
        let mut read = |tail: &str, by: f64| -> Result<f32, String> {
            Ok((end(self.number(n, &attribute(tail))?) * by + 0.0) as f32)
        };
        Ok(Drive {
            acceleration,
            target_position: read(usd_physics::DRIVE_SUB_TARGET_POSITION, step)?,
            target_velocity: read(usd_physics::DRIVE_SUB_TARGET_VELOCITY, step)?,
            stiffness: read(usd_physics::DRIVE_SUB_STIFFNESS, gain)?,
            damping: read(usd_physics::DRIVE_SUB_DAMPING, gain)?,
            max_force: read(usd_physics::DRIVE_SUB_MAX_FORCE, most)?,
        })
    }

    /// What filtered pairs on node `n` of site `s` mean: its body, its shapes, and for an
    /// articulation's root, each body its joints connect.
    fn paired(&self, entry: &Entry<'_>, (s, n): SitePrim) -> Result<Vec<Collider>, String> {
        let mut out: BTreeSet<Collider> = BTreeSet::new();
        let shapes = entry.shapes_of.get(&(s, n)).cloned().unwrap_or_default();
        match entry.body_of.get(&(s, n)) {
            Some(&b) => out.extend([Collider::Body(b)]),
            None => out.extend(shapes.map(Collider::Shape)),
        }
        if self.applies(n, tokens::PHYSICS_ARTICULATION_ROOT_API)? {
            let below = self.physics.among(self.subtree(n)).iter().map(|&k| (s, k));
            let mut left: Vec<u32> = below
                .flat_map(|k| {
                    let joint = entry.links.get(&k).copied().unwrap_or_default();
                    entry
                        .body_of
                        .get(&k)
                        .copied()
                        .into_iter()
                        .chain(joint.into_iter().flatten())
                })
                .collect();
            let mut seen = HashSet::new();
            while let Some(b) = left.pop() {
                if seen.insert(b) {
                    out.insert(Collider::Body(b));
                    let links = entry.links.values().filter(|l| l.contains(&Some(b)));
                    left.extend(links.flatten().flatten());
                }
            }
        }
        Ok(out.into_iter().collect())
    }

    fn add_pairs(
        &mut self,
        records: &mut Records,
        entry: &mut Entry<'_>,
        (s, n): SitePrim,
    ) -> Result<(), String> {
        let own = self.paired(entry, (s, n))?;
        if own.is_empty() {
            return Ok(());
        }
        for target in self.targets(n, tokens::PHYSICS_FILTERED_PAIRS)? {
            let mut others = Vec::new();
            for key in self.named(entry, s, &target) {
                others.extend(self.paired(entry, key)?);
            }
            if others.is_empty() && entry.whole() && self.settings.models.is_empty() {
                let path = self.nodes[n].prim.path().as_str();
                let warning = format!("{path}: is paired with {target}, which is no collider");
                self.tell(records, warning);
            }
            for &a in &own {
                others.iter().for_each(|&b| entry.exclude(a, b));
            }
        }
        Ok(())
    }
}

/// Where [`JointKind::SixAxis`] keeps an axis: along x, y and z, then about them; `None` for the
/// distance.
fn degree(dof: Dof) -> Option<usize> {
    Dof::ALL[1..].iter().position(|&d| d == dof)
}

/// The limit from `low` to `high`, or of an axis that runs the other way.
fn limit([low, high]: [f64; 2], flip: bool) -> Limit {
    if low > high {
        return Limit::LOCKED;
    }
    let [low, high] = match flip {
        true => [-high, -low],
        false => [low, high],
    };
    Limit {
        low: (low + 0.0) as f32,
        high: (high + 0.0) as f32,
    }
}

/// `v` in a record, without negative zeros.
fn narrow(v: DVec3) -> Vec3 {
    v.as_vec3() + Vec3::ZERO
}

impl MeshForm {
    /// It collides with its triangles, not with what stands in for them.
    fn of_triangles(&self) -> bool {
        matches!(
            self.approximation,
            Approximation::None | Approximation::MeshSimplification
        )
    }
}

/// The longest side of the box of `points`.
fn longest_side(points: &[DVec3]) -> f64 {
    let (lo, hi) = points
        .iter()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), &p| {
            (lo.min(p), hi.max(p))
        });
    (hi - lo).max_element().max(0.0)
}

fn ball(radius: f64, position: DVec3) -> Option<Piece> {
    (radius > 0.0).then(|| Piece {
        geometry: Geometry::Sphere {
            radius: radius as f32,
        },
        pose: Rigid {
            position,
            rotation: DQuat::IDENTITY,
        },
        solid: Solid::of_ball(radius),
        radius,
    })
}

/// A capsule or cylinder `half` up and down +Y, which `turn` takes to its axis, with the radii
/// of its low and high ends.
fn round_piece(half: f64, [bottom, top]: [f64; 2], capped: bool, turn: DQuat) -> Option<Piece> {
    let widest = bottom.max(top);
    if widest <= 0.0 || (!capped && half <= 0.0) {
        return None;
    }
    if half <= 0.0 {
        return ball(widest, DVec3::ZERO);
    }
    let (half_height, low, high) = (half as f32, bottom as f32, top as f32);
    let (geometry, solid, radius) = match capped {
        true => (
            Geometry::Capsule {
                half_height,
                bottom: low,
                top: high,
            },
            Solid::of_capsule(half, bottom, top),
            half + widest,
        ),
        false => (
            Geometry::Cylinder {
                half_height,
                bottom: low,
                top: high,
            },
            Solid::of_cylinder(half, bottom, top),
            half.hypot(widest),
        ),
    };
    Some(Piece {
        geometry,
        pose: Rigid {
            position: DVec3::ZERO,
            rotation: turn,
        },
        solid,
        radius,
    })
}

impl Records {
    /// The entry of collision geometry `bytes`.
    fn geometry(&mut self, bytes: Vec<u8>) -> AssetId {
        let name = names::collision(&crate::key::hex(Hash32::of(&bytes)));
        let id = AssetId::from_name(&name);
        self.collision.entry(name).or_insert(bytes);
        id
    }

    /// The filter of the collider at `path`.
    fn filter(&mut self, path: &sdf::Path) -> u32 {
        let groups: Vec<u32> = (0..)
            .zip(&self.members)
            .filter(|(_, q)| q.is_included(path))
            .map(|(g, _)| g)
            .collect();
        *self.filter_of.entry(groups).or_insert_with_key(|groups| {
            self.filters.push(groups.clone());
            self.filters.len() as u32 - 1
        })
    }

    /// Writes the tables every entry of the source holds alike into `entries`.
    pub(super) fn share(&self, entries: &mut [ScenePhysics]) {
        let collide = |a: &[u32], b: &[u32]| {
            let pairs = a.iter().flat_map(|a| b.iter().map(move |b| (a, b)));
            pairs
                .into_iter()
                .all(|(&a, &b)| self.groups.collides_at(a as usize, b as usize))
        };
        let filters: Vec<Filter> = self
            .filters
            .iter()
            .map(|groups| Filter {
                groups: groups.clone(),
                ignores: (0..)
                    .zip(&self.filters)
                    .filter(|(_, other)| !collide(groups, other))
                    .map(|(k, _)| k)
                    .collect(),
            })
            .collect();
        let groups = self.groups.groups().iter();
        let groups: Vec<String> = groups.map(|p| p.as_str().to_string()).collect();
        for e in entries {
            e.info.worlds.clone_from(&self.worlds);
            e.info.materials.clone_from(&self.materials);
            e.info.groups.clone_from(&groups);
            e.info.filters.clone_from(&filters);
        }
    }
}
