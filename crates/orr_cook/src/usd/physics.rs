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
//!   the clip that holds it. These stand where the time read puts them, with a warning: a dynamic
//!   body whose own xform is sampled, a kinematic body that moves against a body above it that no
//!   xform moves, and a collider that moves against its body.
//! - A collider that UsdSkel binds to one joint of a skeleton stands for that joint: it is where
//!   the skeleton puts it, whatever its own xform says, and starts in the skeleton's rest pose. So
//!   does the body that holds it, a dynamic one as part of a ragdoll. A binding to several joints
//!   warns, as do one to a skeleton that skins nothing drawn or that a body carries, and one to a
//!   joint that collapses an axis, and the collider stands where its xform puts it. A body whose
//!   colliders bind different joints warns too, and follows the first's.
//! - A `PhysicsCollisionAPI` makes a shape of a `Mesh`, `Cube`, `Sphere`, `Capsule`, `Cylinder`,
//!   `Cone`, `Capsule_1`, `Cylinder_1`, `Plane` or `Points` prim, drawn or not; another type
//!   warns. A round shape takes the larger scale across it, and warns where the scales differ,
//!   as every shape does under shear. A plane has no edge, and warns on a dynamic body, which it
//!   leaves without it. A point cloud is a sphere per point.
//! - A mesh collides as its `physics:approximation` says ([`Approximation`]): its triangles, as
//!   the mesh is drawn, those simplified, its convex hull, convex hulls of its parts, or the least
//!   box or ball around it. A token the schema doesn't allow takes the triangles, and a mesh drawn
//!   as a subdivision surface that can't be refined its control faces, each with a warning.
//! - A shape's material is the `Material` with `PhysicsMaterialAPI` that `ComputeBoundMaterial`
//!   resolves for the `physics` purpose, per `GeomSubset` of a mesh; geometry other than triangles
//!   takes the prim's, else its first subset's. It sounds as the `Material` that shades the shape
//!   does, unless it has an `orr:sound` of its own. A shape with that `Material` alone takes it, for
//!   its sound.
//! - Mass, center of mass and inertia follow `ComputeMassProperties`: the body's
//!   `PhysicsMassAPI`, then its colliders', then their densities, those of their materials and
//!   1000 kg/m³. A mesh that collides as triangles weighs what its surface holds before it is
//!   simplified, and one that collides as hulls what those hold. One whose surface is open weighs
//!   what its convex hull does, and so does a flat one that collides as hulls of its parts. What is
//!   flat has no volume, and spreads a mass that is stated over its area. A dynamic body that
//!   states no mass and has no volume to weigh takes mass 1 in the stage's unit, and one with no
//!   inertia and no collider that of a ball of radius 0.1 m, each with a warning. An inertia with a
//!   moment that is not positive warns and counts as none, as do its axes. A mass, density,
//!   friction or restitution that is negative or not finite warns and counts as 0.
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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use openusd::{gf, sdf, usd};
use openusd_schemas::geom;
use openusd_schemas::physics::{
    self as usd_physics, CollisionApprox as Approximation, CollisionGroup, CollisionGroupTable,
    Dof, MassProperties, tokens,
};
use orr_math::{Affine3, DMat3, DMat4, DQuat, DVec3, Mat4, Quat, Vec3};
use orr_pack::names::MaterialBase;
use orr_pack::physics::{
    Axis, Body, BodyKind, Collider, Drive, Filter, Joint, JointKind, Limit, Material, Shape,
    Surface, World,
};
use orr_pack::sound::SoundMaterial;
use serde::Deserialize;

use super::mesh::{MeshPrim, Triangle, Worn};
use super::read;
use super::splats::Particles;
use super::{
    Building, CarriedRoot, Framed, Importer, Instancing, Node, RigJoint, RootSkeleton, lux, skel,
};
use crate::collision::{self, Form, MeshForm, Piece, Rigid, Solid, Stretch, decomposed};
use crate::foliage::math::bounds;
use crate::import::{Collision, PhysicsSound, SceneFollow, ScenePhysics, collapses};
use crate::par::prelude::*;
use crate::skin::spectral_norm;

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
    /// surface, may stand from their source, as a share of the mesh's longest side. The faces of a
    /// surface may stand [`UsdSettings::subdivision_error`](super::UsdSettings::subdivision_error)
    /// from it in any case.
    pub error: f32,
    /// About how far the hulls of a convex decomposition may stand from the surface of the mesh,
    /// as a share of its longest side, from 0.005 to 0.5. A smaller one takes more hulls.
    pub concavity: f32,
}

impl Default for PhysicsSettings {
    fn default() -> Self {
        Self {
            cook: true,
            hull_points: 255,
            error: 0.01,
            concavity: 0.025,
        }
    }
}

impl PhysicsSettings {
    pub(super) fn check(&self) -> Result<(), String> {
        if self.hull_points < 4 {
            return Err(format!(
                "physics.hull_points is {}, and a convex hull has at least 4",
                self.hull_points
            ));
        }
        if !(self.error.is_finite() && self.error >= 0.0) {
            return Err(format!(
                "physics.error is {}, not a finite share from 0 on",
                self.error
            ));
        }
        if !(0.005..=0.5).contains(&self.concavity) {
            return Err(format!(
                "physics.concavity is {}, not a share from 0.005 to 0.5",
                self.concavity
            ));
        }
        Ok(())
    }
}

/// `usdPhysicsSentinelLimit`: a limit at or past it is infinite.
const SENTINEL: f64 = usd_physics::desc::Limit::SENTINEL as f64;

/// `COMPARE_TOLERANCE` of `rigidBodyAPI.cpp`: an inertia, or axes, this near 0 are not given.
const GIVEN: f64 = 1e-5;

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
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
    /// A clip moves the instancer, and the copies it draws, against the body.
    pub(super) moves: bool,
}

/// A part of the stage that stands once in an entry.
pub(super) struct Site {
    pub(super) base: Base,
    /// The entry's space from the base's.
    pub(super) copy: DMat4,
    /// The name its base prim takes in the records, for a copy an instancer places; without one
    /// that is the prim's path.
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
    /// The skeletons of skeletal roots, the first of the scene's: those of `rigs` follow them.
    pub(super) skels: &'a [RootSkeleton],
    /// The model whose rig moves a prim of the stage.
    pub(super) stage: &'a HashMap<usize, usize>,
    /// The model whose rig moves a prim within a prototype or selected prim, by the root and the
    /// prim.
    pub(super) inner: &'a HashMap<(usize, usize), usize>,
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

/// A collider prim, the same for every copy of it.
struct ColliderFacts {
    form: Form,
    mass: Mass,
    /// Of its material, 0 where it isn't given.
    density: f64,
    /// [`Shape::materials`].
    materials: Vec<Option<u32>>,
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

/// A joint prim, the same for every copy of it.
struct JointFacts {
    sides: [JointSide; 2],
    /// The axis it is about, X, Y or Z.
    axis: usize,
    kind: JointKind,
    collides: bool,
    break_force: f32,
    break_torque: f32,
    /// It can be part of an articulation.
    articulated: bool,
}

/// What a joint is held to at one end, and the frame it states there.
struct JointSide {
    /// The relationship that names it.
    rel: &'static str,
    target: Option<sdf::Path>,
    position: DVec3,
    rotation: DQuat,
}

impl JointSide {
    /// Its frame in the space `m` takes the target's to, and whether that turns it inside out.
    fn stands(&self, m: DMat4) -> (Rigid, bool) {
        let (pose, stretch) = Stretch::split(m);
        let frame = Rigid {
            position: m.transform_point3(self.position),
            rotation: pose.rotation * stretch.turn() * self.rotation,
        };
        (frame, stretch.mirrors())
    }
}

/// The records the entries of a source share, and what the stage's prims read as.
#[derive(Default)]
struct Records {
    worlds: Vec<World>,
    world_of: HashMap<String, u32>,
    materials: Vec<Material>,
    /// Per material, 0 where it states none.
    densities: Vec<f64>,
    sounds: Vec<PhysicsSound>,
    /// By the physics material and the look that a prim binds.
    material_of: HashMap<[Option<String>; 2], u32>,
    /// What prims that physics materials bind state, with the density.
    surface_of: HashMap<String, Option<(Surface, f64)>>,
    groups: CollisionGroupTable,
    /// Per group, what it holds.
    members: Vec<usd::MembershipQuery>,
    /// The groups of each [`Filter`].
    filters: Vec<Vec<u32>>,
    filter_of: HashMap<Vec<u32>, u32>,
    /// The physics prims of each base.
    prims: HashMap<Base, Vec<usize>>,
    /// The most that a site of each base scales it.
    scales: BTreeMap<Base, f64>,
    bodies: HashMap<usize, Rc<BodyFacts>>,
    colliders: HashMap<usize, Option<Rc<ColliderFacts>>>,
    joints: HashMap<usize, Option<Rc<JointFacts>>>,
    /// Per collider, within the stage or a prototype, the joint of a skeleton that moves it whole.
    whole: HashMap<(Option<usize>, usize), Option<WholeJoint>>,
    pieces: HashMap<PiecesOf, Vec<Piece>>,
    /// Collision entries by name.
    collision: Collision,
}

/// A collider, how it is stretched, and whether what its triangles hold is weighed.
type PiecesOf = (usize, Stretch, bool);

/// An entry being written.
struct Entry<'a> {
    out: ScenePhysics,
    sites: &'a [Site],
    /// Its sites by what they are copies of.
    sites_of: BTreeMap<Base, Vec<usize>>,
    body_of: HashMap<SitePrim, u32>,
    moved: Moved,
    /// The entry's space from that of each collider of no body that a joint of a skeleton moves.
    on_joints: HashMap<SitePrim, DMat4>,
    /// What hangs from each body.
    held: Vec<Held>,
    colliders: Vec<Standing>,
    shapes_of: HashMap<SitePrim, std::ops::Range<u32>>,
    /// The bodies of each joint that can be part of an articulation.
    links: HashMap<SitePrim, [Option<u32>; 2]>,
    excluded: BTreeSet<[Collider; 2]>,
}

/// What a body's prim says, and what hangs from the body.
struct Held {
    prim: usize,
    facts: Rc<BodyFacts>,
    stretch: Stretch,
    /// What each of its colliders weighs, in its space.
    weights: Vec<Solid>,
    /// The bodies that joints which can be part of an articulation hold it to.
    links: Vec<u32>,
}

impl Held {
    /// The space the body's prim stands in without its stretch, from the space `m` takes to the
    /// prim's.
    fn space(&self, m: DMat4) -> DMat4 {
        DMat4::from_mat3(self.stretch.matrix()) * m
    }
}

/// The joint that UsdSkel has move a prim whole.
#[derive(Clone, Copy)]
struct WholeJoint {
    /// Index into [`Rigs::skels`].
    skeleton: usize,
    joint: u16,
    /// The joint's space from the prim's.
    bind: DMat4,
    /// The space of the skeleton's model from the joint's, in the rest pose.
    rest: DMat4,
}

/// What stands on one joint of a skeleton.
#[derive(Clone, Copy)]
struct OnJoint {
    /// Index into [`Rigs::skels`].
    skeleton: usize,
    joint: u16,
    /// The joint's space from its own.
    bind: DMat4,
    /// The entry's space from the joint's, in the skeleton's rest pose.
    rest: DMat4,
    /// [`SceneFollow::placement`].
    placement: DMat4,
}

impl OnJoint {
    /// The entry's space from its own, in the skeleton's rest pose.
    fn stands(&self) -> DMat4 {
        self.rest * self.bind
    }

    /// How the joint moves what stands at `pose` in the rest pose.
    fn follow(&self, pose: Rigid) -> SceneFollow {
        SceneFollow {
            skeleton: self.skeleton,
            joint: self.joint,
            offset: self.rest.inverse() * pose.matrix(),
            placement: self.placement,
            reach: 0.0,
        }
    }
}

/// A collider where it stands.
struct Standing {
    at: SitePrim,
    /// The joint it is on, where no body holds it.
    joint: Option<OnJoint>,
    facts: Rc<ColliderFacts>,
    body: Option<u32>,
    /// The space of its body, or without one of the entry, from its own without its stretch.
    pose: Rigid,
    stretch: Stretch,
}

impl Standing {
    fn pieces(&self) -> PiecesOf {
        let weighed = self.body.is_some() && self.facts.form.of_triangles();
        (self.at.1, self.stretch, weighed)
    }
}

impl<'a> Entry<'a> {
    fn new(sites: &'a [Site]) -> Self {
        let mut sites_of: BTreeMap<Base, Vec<usize>> = BTreeMap::new();
        for (s, site) in sites.iter().enumerate() {
            sites_of.entry(site.base).or_default().push(s);
        }
        Self {
            out: ScenePhysics::default(),
            sites,
            sites_of,
            body_of: HashMap::new(),
            moved: Moved::new(),
            on_joints: HashMap::new(),
            held: Vec::new(),
            colliders: Vec::new(),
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

/// Per body that stands for a joint of a skeleton, what takes it there from where its xform puts it.
pub(super) type Moved = HashMap<SitePrim, DMat4>;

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
    format!("{path}: a {what} on a body does not move with it")
}

/// A limit's end, infinite past the sentinel.
fn end(v: f64) -> f64 {
    match v.abs() >= SENTINEL {
        true => f64::INFINITY.copysign(v),
        false => v,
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

/// What a collider of a body weighs whose shapes hold `solid`, in the body's space:
/// `_ParseCollisionShapeForMass`.
fn weigh(c: &Standing, solid: Solid, body: &Mass) -> Solid {
    let given = &c.facts.mass;
    let density = [given.density, body.density, c.facts.density]
        .into_iter()
        .find(|&d| d > 0.0)
        .unwrap_or(1000.0);
    let mut out = solid;
    out.mass = match given.mass > 0.0 {
        true => given.mass,
        false => solid.mass * density,
    };
    if let Some(moments) = given.inertia
        && out.mass > 0.0
    {
        out.inertia = DMat3::from_diagonal(moments / out.mass);
    }
    if let Some(axes) = given.axes {
        let turn = c.stretch.turn();
        let r = DMat3::from_quat(turn.conjugate() * axes * turn);
        out.inertia = r * out.inertia * r.transpose();
    }
    if let Some(center) = given.center {
        let center = c.stretch.matrix() * center;
        if given.inertia.is_none() {
            out.inertia += collision::offset(center - out.center);
        }
        out.center = center;
    }
    out.placed(c.pose.rotation, c.pose.position)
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
        // Whatever moves a skeleton moves its joints, and not the xforms above a body on one.
        for k in 0..self.physics.all.len() {
            let n = self.physics.all[k];
            if self.physics.colliders.contains(&n)
                && let Some(b) = self.body_at(Base::Stage, n)
                && !self.nodes[b].free
                && self.binds_one_joint(n)
            {
                self.free(b);
            }
        }
        Ok(())
    }

    /// Has the consumer move body `n`, and no xform.
    fn free(&mut self, n: usize) {
        self.nodes[n].stack.times.clear();
        self.nodes[n].free = true;
    }

    /// Whether UsdSkel binds prim `n` to one joint alone.
    fn binds_one_joint(&self, n: usize) -> bool {
        let bound = self.skel_root(n).map(|root| self.binding(n, root));
        let Some(Ok(Some(bound))) = bound else {
            return false;
        };
        let (joints, weights) = &bound.influences;
        let mut on = joints.iter().zip(weights).filter(|&(_, &w)| w != 0.0);
        on.next()
            .is_some_and(|(joint, _)| on.all(|(other, _)| other == joint))
    }

    /// Takes node `n` as an enabled body, below those found so far.
    fn find_body(&mut self, n: usize) -> Result<(), String> {
        let path = self.nodes[n].prim.path().as_str().to_string();
        let kind = match self.flag(n, tokens::PHYSICS_KINEMATIC_ENABLED)? {
            true => BodyKind::Kinematic,
            false => BodyKind::Dynamic,
        };
        let free = match kind {
            BodyKind::Dynamic => {
                if self.nodes[n].sampled() {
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
            self.free(n);
        }
        self.physics.bodies.insert(n, kind);
        Ok(())
    }

    /// Warns where attribute `name` of node `n` changes over time.
    fn hold(&mut self, n: usize, name: &str) -> Result<(), String> {
        let prim = &self.nodes[n].prim;
        if self.reader(prim).varies(name)? {
            let path = prim.path().as_str();
            self.warnings.push(format!(
                "{path}: {name} changes over time, and its value at the time read holds"
            ));
        }
        Ok(())
    }

    /// The numbers of attribute `name` of node `n` at the time read, none without a value.
    fn numbers(&mut self, n: usize, name: &str) -> Result<Vec<f64>, String> {
        self.hold(n, name)?;
        let numbers = self.reader(&self.nodes[n].prim).numbers(name)?;
        Ok(numbers.unwrap_or_default())
    }

    /// Attribute `name` of node `n`, whose schema has a fallback, as one number.
    fn number(&mut self, n: usize, name: &str) -> Result<f64, String> {
        Ok(self.numbers(n, name)?.first().copied().unwrap_or_default())
    }

    /// [`Self::number`] that is finite and at least 0. Any other warns, and counts as 0.
    fn amount(&mut self, n: usize, name: &str) -> Result<f64, String> {
        let number = self.number(n, name)?;
        if number.is_finite() && number >= 0.0 {
            return Ok(number);
        }
        let path = self.nodes[n].prim.path().as_str();
        self.warnings.push(format!(
            "{path}: has a {name} of {number}, which counts as 0"
        ));
        Ok(0.0)
    }

    fn flag(&mut self, n: usize, name: &str) -> Result<bool, String> {
        Ok(self.number(n, name)? != 0.0)
    }

    fn vector(&mut self, n: usize, name: &str) -> Result<DVec3, String> {
        let v = self.numbers(n, name)?;
        Ok(v.first_chunk()
            .map_or(DVec3::ZERO, |v| DVec3::from_array(*v)))
    }

    /// A rotation, unit, or `None` for the zero that stands for none.
    fn rotation(&mut self, n: usize, name: &str) -> Result<Option<DQuat>, String> {
        let v = self.numbers(n, name)?;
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
    pub(super) fn targets(&self, n: usize, name: &str) -> Result<Vec<sdf::Path>, String> {
        let prim = &self.nodes[n].prim;
        let targets = prim.relationship(name).targets();
        targets.map_err(|e| format!("{} {name}: {e}", prim.path().as_str()))
    }

    /// Whether node `n` has API schema `name`.
    pub(super) fn applies(&self, n: usize, name: &str) -> Result<bool, String> {
        let prim = &self.nodes[n].prim;
        let has = prim.has_api_schema(name);
        has.map_err(|e| format!("{}: {e}", prim.path().as_str()))
    }

    /// The nearest enabled body at or above node `n`, or the mesh it grows on, within `base`.
    pub(super) fn body_at(&self, base: Base, n: usize) -> Option<usize> {
        let top = match base {
            Base::Stage => None,
            Base::Prototype(root) | Base::Selected(root) => Some(root),
        };
        let mut at = self.scalps.get(&n).copied().or(Some(n));
        while let Some(i) = at {
            if self.physics.bodies.contains_key(&i) {
                return Some(i);
            }
            at = self.nodes[i].parent.filter(|_| Some(i) != top);
        }
        None
    }

    /// Whether a sampled xform moves node `n` against node `top` above it.
    pub(super) fn moves_below(&self, n: usize, top: usize) -> bool {
        std::iter::successors(Some(n), |&k| self.mover(k))
            .take_while(|&k| k != top)
            .any(|k| self.nodes[k].sampled())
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

    /// The space of `base` from scene space.
    fn to_base(&self, base: Base) -> DMat4 {
        match base {
            Base::Stage | Base::Prototype(_) => DMat4::IDENTITY,
            Base::Selected(root) => self.root * self.nodes[root].world.inverse(),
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
        match self.below(b, n) {
            Some(m) => Ok(m),
            None => Ok(self.base_space(base, b)?.inverse() * self.base_space(base, n)?),
        }
    }

    /// What entries name node `n` of `site`.
    fn name_in(&self, site: &Site, n: usize) -> String {
        match (&site.name, site.base) {
            (Some(name), Base::Prototype(root)) => format!("{name}{}", self.path_below(root, n)),
            _ => self.nodes[n].prim.path().as_str().to_string(),
        }
    }

    /// The physics prims `base` holds: not those below its instancers, whose copies are sites of
    /// their own.
    pub(super) fn physics_in(&self, base: Base) -> Vec<usize> {
        let all = match base {
            Base::Stage => self.physics.all.as_slice(),
            Base::Prototype(root) | Base::Selected(root) => self.physics.among(self.subtree(root)),
        };
        let held = all.iter().copied().filter(|&n| self.holds(base, n));
        held.collect()
    }

    /// Whether node `n` is among the prims of `base`.
    fn holds(&self, base: Base, n: usize) -> bool {
        match base {
            Base::Stage => !self.nodes[n].instanced,
            Base::Selected(root) => self.under(n, root) && !self.nodes[n].instanced,
            Base::Prototype(root) => {
                let parent = |&k: &usize| self.nodes[k].parent.filter(|_| k != root);
                let mut above = std::iter::successors(Some(n), parent).skip(1);
                self.under(n, root) && above.all(|k| self.nodes[k].ty != "PointInstancer")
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

    /// Warns of the stage's lights, splats, sounds and cameras on bodies, which no body lists.
    pub(super) fn warn_carried(&mut self, stage: &Site) -> Result<(), String> {
        if self.physics.bodies.is_empty() {
            return Ok(());
        }
        let mut warnings = Vec::new();
        for (n, node) in self.nodes.iter().enumerate() {
            if node.instanced || self.carrier(stage, n)?.is_none() {
                continue;
            }
            let path = node.prim.path().as_str();
            let mesh = matches!(node.ty.as_str(), "Mesh" | "PortalLight");
            if !mesh && !node.shown.hidden() && lux::is_light(&node.prim)? {
                warnings.push(left_behind(path, "light"));
            } else if !node.shown.hidden() && node.particles == Particles::Splats {
                warnings.push(left_behind(path, "splat field"));
            } else if !node.shown.hidden() && node.sound {
                warnings.push(left_behind(path, "sound"));
            } else if node
                .prim
                .is_a("Camera")
                .map_err(|e| format!("{path}: {e}"))?
            {
                warnings.push(left_behind(path, "camera"));
            }
        }
        self.warnings.extend(warnings);
        Ok(())
    }

    /// The physics of one copy of each model with some of its own: each drawn prototype that
    /// has a copy which can be simulated, and each selected prim. `framed` are the models of
    /// selected prims and bodies, and `roots` those of the skeletal roots that bodies carry.
    pub(super) fn own_physics(
        &self,
        instancing: &Instancing,
        framed: &[Framed],
        roots: &[CarriedRoot],
        models: &[Building],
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
        let back = self.root.inverse();
        // Per selected prim, the models under it and their prims.
        let mut under: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        let roots = roots.iter().map(|r| (r.model, r.root));
        for (m, n) in framed.iter().map(|f| (f.model, f.node)).chain(roots) {
            if let Some(top) = self.chosen[n] {
                under.entry(top).or_default().push((m, n));
            }
        }
        for f in framed.iter().filter(|f| models[f.model].chosen) {
            let base = Base::Selected(f.node);
            if self.physics_in(base).is_empty() {
                continue;
            }
            let site = Site::new(base);
            let mut carries = Carries::new();
            let to_base = self.to_base(base);
            for &(m, n) in &under[&f.node] {
                let Some(b) = self.carrier(&site, n)? else {
                    continue;
                };
                let copy = match models[m].frame {
                    Some(_) => self.to_frame(f.node, n)? * back,
                    // A skeletal root's model is in scene space.
                    None if Self::flat(to_base) => continue,
                    None => to_base,
                };
                carries.entry((0, b)).or_default().push((m, copy));
            }
            out.push(ModelPhysics {
                model: f.model,
                base,
                carries,
            });
        }
        Ok(out)
    }

    /// The physics entries of the stage, `sites`, whose bodies carry `carries`, and of its models,
    /// `own`, with their collision geometry by entry name, and what moves the stage's bodies.
    pub(super) fn physics_entries(
        &mut self,
        sites: &[Site],
        carries: &Carries,
        own: &[ModelPhysics],
        rigs: &Rigs<'_>,
    ) -> Result<(Vec<ScenePhysics>, Collision, Moved), String> {
        if self.physics.is_empty() {
            return Ok(Default::default());
        }
        let mut records = self.physics_records()?;
        let own_sites: Vec<Site> = own
            .iter()
            .map(|p| Site {
                partition: Some(0),
                ..Site::new(p.base)
            })
            .collect();
        for site in sites.iter().chain(&own_sites) {
            let most = records.scales.entry(site.base).or_default();
            *most = most.max(spectral_norm(DMat3::from_mat4(site.copy)));
        }
        let mut stage = self.stand(&mut records, sites, carries, rigs)?;
        let moved = std::mem::take(&mut stage.moved);
        let mut entries = vec![stage];
        for (p, site) in own.iter().zip(&own_sites) {
            let site = std::slice::from_ref(site);
            entries.push(self.stand(&mut records, site, &p.carries, rigs)?);
        }
        self.make_pieces(&mut records, &entries)?;
        let names = own.iter().map(|p| rigs.models[p.model].name.clone());
        let names = std::iter::once(None).chain(names.map(Some));
        let mut out = Vec::new();
        for (entry, model) in entries.into_iter().zip(names) {
            let mut entry = self.finish(&mut records, entry, rigs)?;
            entry.model = model;
            let worlds = entry.model.is_none() && !records.worlds.is_empty();
            if worlds || !entry.is_empty() {
                out.push(entry);
            }
        }
        records.share(&mut out);
        Ok((out, records.collision, moved))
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
    fn physics_records(&mut self) -> Result<Records, String> {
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
            // `parseUtils.cpp` asks for a negative infinite one, the schema's text for any.
            let magnitude = match magnitude < 0.0 {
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
        let group = |n: &Node| n.ty == tokens::PHYSICS_COLLISION_GROUP;
        if !self.nodes.iter().any(group) {
            return Ok(records);
        }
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
    fn world(&mut self, records: &Records, n: usize) -> Result<Option<u32>, String> {
        let owners = self.targets(n, tokens::PHYSICS_SIMULATION_OWNER)?;
        let first = (!records.worlds.is_empty()).then_some(0);
        let Some(owner) = owners.first() else {
            return Ok(first);
        };
        let path = self.nodes[n].prim.path().as_str().to_string();
        if owners.len() > 1 {
            self.warnings.push(format!(
                "{path}: names several simulation owners, and belongs to {owner} alone"
            ));
        }
        let world = records.world_of.get(owner.as_str()).copied();
        if world.is_none() {
            self.warnings.push(format!(
                "{path}: its simulation owner {owner} is no PhysicsScene of the stage"
            ));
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
        let mut inertia = Some(inertia).filter(|i| i.length() > GIVEN);
        let mut axes = self.rotation(n, tokens::PHYSICS_PRINCIPAL_AXES)?;
        if let Some(inertia) = inertia.take_if(|i| i.min_element() <= 0.0) {
            axes = None;
            self.warnings.push(format!(
                "{}: states an inertia of {inertia}, but nothing with mass has none about an axis; \
                 it takes its colliders' instead",
                self.nodes[n].prim.path().as_str()
            ));
        }
        let center = self.vector(n, tokens::PHYSICS_CENTER_OF_MASS)?;
        Ok(Mass {
            mass: self.amount(n, tokens::PHYSICS_MASS)? * kpu,
            density: self.amount(n, tokens::PHYSICS_DENSITY)? * kpu / mpu.powi(3),
            inertia: inertia.map(|i| i * (kpu * mpu * mpu)),
            axes,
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
            angular_velocity: spin * 1.0_f64.to_radians(),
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
        let mut own = self.bound_material(prim, usd_physics::MATERIAL_PURPOSE)?;
        let surface = match &own {
            Some(path) => self.surface(records, path)?,
            None => None,
        };
        own.take_if(|_| surface.is_none());
        let look = self.look(prim)?;
        let Some(path) = own.as_ref().or(look.as_ref()) else {
            return Ok(None);
        };
        let text = |p: &sdf::Path| p.as_str().to_string();
        let key = [&own, &look].map(|p| p.as_ref().map(text));
        if let Some(&m) = records.material_of.get(&key) {
            return Ok(Some(m));
        }
        let index = records.materials.len() as u32;
        records.materials.push(Material {
            name: text(path),
            surface: surface.map(|s| s.0),
            sound: SoundMaterial::Unknown,
        });
        records.densities.push(surface.map_or(0.0, |s| s.1));
        records.sounds.push(PhysicsSound {
            own: self.sound(path)?,
            look: match &look {
                Some(look) => Some((MaterialBase::Path(text(look)), self.sound(look)?)),
                None => None,
            },
        });
        records.material_of.insert(key, index);
        Ok(Some(index))
    }

    /// How the `PhysicsMaterialAPI` of material `path` rubs and bounces, and its density.
    fn surface(
        &mut self,
        records: &mut Records,
        path: &sdf::Path,
    ) -> Result<Option<(Surface, f64)>, String> {
        if let Some(&surface) = records.surface_of.get(path.as_str()) {
            return Ok(surface);
        }
        let node = self.by_path.get(path.as_str()).copied();
        let surface = match node {
            Some(n) if self.applies(n, tokens::PHYSICS_MATERIAL_API)? => {
                let (mpu, kpu) = (self.meters_per_unit()?, self.kilograms_per_unit()?);
                let surface = Surface {
                    static_friction: self.amount(n, tokens::PHYSICS_STATIC_FRICTION)? as f32,
                    dynamic_friction: self.amount(n, tokens::PHYSICS_DYNAMIC_FRICTION)? as f32,
                    restitution: self.amount(n, tokens::PHYSICS_RESTITUTION)? as f32,
                };
                let density = self.amount(n, tokens::PHYSICS_DENSITY)?;
                Some((surface, density * kpu / mpu.powi(3)))
            }
            _ => None,
        };
        let path = path.as_str().to_string();
        records.surface_of.insert(path, surface);
        Ok(surface)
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
            "Points" => self.point_cloud(n)?.map(Form::Points),
            "Mesh" => {
                let mesh = self.mesh_form(records, n, base, &mut materials)?;
                mesh.map(Form::Mesh)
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
                materials: match form.of_triangles() {
                    true => materials,
                    false => {
                        // What rubs and bounces comes before what only looks like something.
                        let mut all = base.into_iter().chain(materials.into_iter().flatten());
                        let rubs = |m: &u32| records.materials[*m as usize].surface.is_some();
                        vec![all.clone().find(rubs).or_else(|| all.next())]
                    }
                },
                form,
                mass: self.mass(n)?,
                density: base.map_or(0.0, |m| records.densities[m as usize]),
                world: self.world(records, n)?,
                filter: records.filter(prim.path()),
            })),
        };
        records.colliders.insert(n, facts.clone());
        Ok(facts)
    }

    /// The centers and radii of `Points` prim `n`: `_ParseSpherePointsShapeDesc`, which needs a
    /// width per point.
    fn point_cloud(&mut self, n: usize) -> Result<Option<Vec<(DVec3, f64)>>, String> {
        let points = self.numbers(n, "points")?;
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
            self.warnings.push(warning);
        }
        Ok(spheres)
    }

    /// `Mesh` prim `n`, the slots of whose triangles go to `materials`; `base` is what the mesh
    /// itself binds. `None` with a warning where its faces are no mesh.
    fn mesh_form(
        &mut self,
        records: &mut Records,
        n: usize,
        base: Option<u32>,
        materials: &mut Vec<Option<u32>>,
    ) -> Result<Option<MeshForm>, String> {
        let prim = self.nodes[n].prim.clone();
        let path = prim.path().as_str();
        for name in ["points", "faceVertexCounts", "faceVertexIndices"] {
            self.hold(n, name)?;
        }
        let mesh = match MeshPrim::shape(&self.reader(&prim)) {
            Ok(mesh) => mesh,
            Err(e) => {
                self.warnings.push(format!("{e}, so it has no shape"));
                return Ok(None);
            }
        };
        let drawn = self.drawn_facts(n)?;
        let mut bound = vec![base; mesh.counts.len()];
        for (subset, faces) in self.material_subsets(n)? {
            let material = self.physics_material(records, &subset)?;
            for f in faces {
                match usize::try_from(f).ok().and_then(|f| bound.get_mut(f)) {
                    Some(face) => *face = material,
                    None => self.warnings.push(format!(
                        "{}: names faces past the mesh, which get no physics material",
                        subset.path()
                    )),
                }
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
        let mut faces = mesh.triangles();
        let mut points = None;
        if drawn.shape.smooth() && !faces.is_empty() {
            let (lo, hi) = bounds(mesh.points.iter().copied());
            let error = f64::from(self.settings.physics.error) * (hi - lo).max_element();
            let mut scale = 0.0f64;
            for (&base, by) in &records.scales {
                if self.holds(base, n) {
                    let own = DMat3::from_mat4(self.base_space(base, n)?);
                    scale = scale.max(by * spectral_norm(own));
                }
            }
            let error = error.max(self.settings.subdivision_error / scale);
            match mesh.refined(error, Worn::default(), path) {
                Err(e) => self.warnings.push(format!(
                    "{e}; it collides as its control faces, not its subdivision surface"
                )),
                Ok(refined) => {
                    self.warnings.extend(refined.warning);
                    faces = refined.faces.triangles;
                    points = Some(refined.faces.points);
                }
            }
        }
        let mut triangles = Vec::with_capacity(faces.len());
        for Triangle { face, corners } in faces {
            let slot = match materials.iter().position(|&m| m == bound[face]) {
                Some(s) => s,
                None => {
                    materials.push(bound[face]);
                    materials.len() - 1
                }
            };
            let slot = u16::try_from(slot)
                .map_err(|_| format!("{path}: binds more than 65536 physics materials"))?;
            triangles.push((corners.map(|c| c.1 as u32), slot));
        }
        Ok(Some(MeshForm {
            points: points.unwrap_or(mesh.points),
            triangles,
            left_handed: mesh.left_handed,
            double_sided: drawn.double_sided,
            approximation,
        }))
    }

    /// Makes the shapes of the colliders of `entries`.
    fn make_pieces(&mut self, records: &mut Records, entries: &[Entry<'_>]) -> Result<(), String> {
        let mut met = HashSet::new();
        let colliders = entries.iter().flat_map(|e| &e.colliders);
        let (of, forms): (Vec<PiecesOf>, Vec<(&Form, Stretch)>) = colliders
            .map(|c| (c.pieces(), (&c.facts.form, c.pieces().1)))
            .filter(|(of, _)| met.insert(*of))
            .unzip();
        let settings = &self.settings.physics;
        let hulls = decomposed(&forms, settings, self.cache).map_err(|e| e.to_string())?;
        let made: Vec<_> = of
            .par_iter()
            .zip(&forms)
            .zip(&hulls)
            .map(|((&(_, _, weighed), &(form, stretch)), hulls)| {
                form.pieces(stretch, weighed, hulls, settings)
            })
            .collect();
        for (of, made) in of.into_iter().zip(made) {
            let path = self.nodes[of.0].prim.path().as_str();
            for w in made.warnings {
                self.warnings.push(format!("{path}: {w}"));
            }
            records.collision.extend(made.entry);
            records.pieces.insert(of, made.held);
        }
        Ok(())
    }

    /// The clip that moves node `n` of `site`, which stands at `pose`, and the reach of a point
    /// `radius` from it.
    fn follow(
        &mut self,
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
                self.warnings.push(warning);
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
            self.warnings.push(warning);
            return Ok(None);
        }
        Ok(Some(SceneFollow {
            skeleton: rigs.skels.len()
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
    /// The joint that moves collider `n` under skeletal root `root` whole, if UsdSkel binds it to one
    /// joint of a skeleton that skins a model, of the stage or of `prototype`.
    fn whole_joint(
        &mut self,
        n: usize,
        root: usize,
        prototype: Option<usize>,
        rigs: &Rigs<'_>,
    ) -> Result<Option<WholeJoint>, String> {
        let Some(bound) = self.binding(n, root)? else {
            return Ok(None);
        };
        let path = self.nodes[n].prim.path().as_str();
        let of_root = |s: &RootSkeleton| {
            (s.root, s.prototype) == (root, prototype) && s.path == bound.skeleton.as_str()
        };
        let of_binding = |s: &RootSkeleton| of_root(s) && s.sites.contains(&bound.site);
        let found = rigs.skels.iter().position(of_binding);
        let Some(skeleton) = found.or_else(|| rigs.skels.iter().position(of_root)) else {
            if bound.query.is_rigidly_deformed() {
                self.warnings.push(format!(
                    "{path}: binds {}, which skins no mesh that is drawn; it stays where its xform \
                     puts it",
                    bound.skeleton
                ));
            }
            return Ok(None);
        };
        let RootSkeleton { skel, space, .. } = &rigs.skels[skeleton];
        let Some((joint, bind)) = skel.whole_joint(path, &bound, space, self.time)? else {
            if bound.query.is_rigidly_deformed() {
                self.warnings.push(format!(
                    "{path}: binds several joints, and physics can follow only one; it stays where \
                     its xform puts it"
                ));
            }
            return Ok(None);
        };
        let mut pose = vec![Affine3::IDENTITY; skel.info.joint_count()];
        skel.info.model_pose(&skel.info.rest, &mut pose);
        let rest = Mat4::from(pose[usize::from(joint)]).as_dmat4();
        Ok(Some(WholeJoint {
            skeleton,
            joint,
            bind,
            rest: DMat4::from_translation(space.origin) * rest,
        }))
    }

    /// The joint that UsdSkel puts collider `n` of `site` on.
    fn on_joint(
        &mut self,
        records: &mut Records,
        site: &Site,
        n: usize,
        rigs: &Rigs<'_>,
    ) -> Result<Option<OnJoint>, String> {
        let Some(root) = self.skel_root(n).filter(|&k| self.holds(site.base, k)) else {
            return Ok(None);
        };
        let prototype = match site.base {
            Base::Prototype(root) => Some(root),
            Base::Stage | Base::Selected(_) => None,
        };
        let whole = match records.whole.get(&(prototype, n)) {
            Some(&whole) => whole,
            None => {
                let whole = self.whole_joint(n, root, prototype, rigs);
                let whole = whole.unwrap_or_else(|e| {
                    let warning = format!("{e}; it stays where its xform puts it");
                    self.warnings.push(warning);
                    None
                });
                records.whole.insert((prototype, n), whole);
                whole
            }
        };
        let Some(WholeJoint {
            skeleton,
            joint,
            bind,
            rest,
        }) = whole
        else {
            return Ok(None);
        };
        let path = self.nodes[n].prim.path().as_str();
        if self.carrier(site, root)?.is_some() {
            self.warnings.push(format!(
                "{path}: binds a skeleton that a body carries, which physics can't follow; it \
                 stays where its xform puts it"
            ));
            return Ok(None);
        }
        if site.frame.is_some() {
            self.warnings.push(format!(
                "{path}: binds a skeleton in an instance that moves too, which one joint can't \
                 follow; it stays where its xform puts it in the instance"
            ));
            return Ok(None);
        }
        // The model of a skeletal root stands in scene space.
        let to_unbaked = rigs.skels[skeleton].space.to_unbaked();
        let placement = site.copy * self.to_base(site.base) * to_unbaked;
        let rest = placement * rest;
        if Self::flat(rest) || Self::flat(rest * bind) {
            self.warnings.push(format!(
                "{path}: binds a joint that collapses an axis; it stays where its xform puts it"
            ));
            return Ok(None);
        }
        Ok(Some(OnJoint {
            skeleton,
            joint,
            bind,
            rest,
            placement,
        }))
    }

    /// The joint that body `n` of `site` stands for: the one that its first collider on a joint is
    /// on.
    fn body_joint(
        &mut self,
        records: &mut Records,
        site: &Site,
        n: usize,
        rigs: &Rigs<'_>,
    ) -> Result<Option<OnJoint>, String> {
        if self.skel_root(n).is_none() {
            return Ok(None);
        }
        let held = self.physics.among(self.subtree(n)).iter().copied();
        let held = held.filter(|k| self.physics.colliders.contains(k));
        let held: Vec<usize> = held
            .filter(|&k| self.holds(site.base, k) && self.body_at(site.base, k) == Some(n))
            .collect();
        let mut found: Option<(OnJoint, usize)> = None;
        for k in held {
            let from_collider = self.relative(site.base, n, k)?;
            if Self::flat(from_collider) {
                continue;
            }
            let Some(on) = self.on_joint(records, site, k, rigs)? else {
                continue;
            };
            match found {
                None => {
                    let bind = on.bind * from_collider.inverse();
                    found = Some((OnJoint { bind, ..on }, k));
                }
                Some((first, by)) if first.joint != on.joint => {
                    let [body, by, other] = [n, by, k].map(|n| self.nodes[n].prim.path().as_str());
                    self.warnings.push(format!(
                        "{body}: {by} and {other} bind different joints; it follows the first's"
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(found.map(|(on, _)| on))
    }

    /// Starts the entry of `sites`: its bodies, and where its colliders stand.
    fn stand<'a>(
        &mut self,
        records: &mut Records,
        sites: &'a [Site],
        carries: &Carries,
        rigs: &Rigs<'_>,
    ) -> Result<Entry<'a>, String> {
        let mut entry = Entry::new(sites);
        for key in self.prims_of(records, sites, |p, n| p.bodies.contains_key(&n)) {
            self.add_body(records, &mut entry, key, carries, rigs)?;
        }
        for key in self.prims_of(records, sites, |p, n| p.colliders.contains(&n)) {
            self.add_collider(records, &mut entry, key, rigs)?;
        }
        Ok(entry)
    }

    /// Finishes an entry with the shapes of its colliders, which [`Self::make_pieces`] made, its
    /// masses, joints and pairs. [`Records::share`] fills in its tables.
    fn finish(
        &mut self,
        records: &mut Records,
        mut entry: Entry<'_>,
        rigs: &Rigs<'_>,
    ) -> Result<ScenePhysics, String> {
        for c in std::mem::take(&mut entry.colliders) {
            let pieces = &records.pieces[&c.pieces()];
            self.add_shapes(&mut entry, &c, pieces, rigs)?;
        }
        for (held, body) in entry.held.iter().zip(&mut entry.out.info.bodies) {
            self.weigh_body(held, body)?;
        }
        for key in self.prims_of(records, entry.sites, |p, n| p.joints.contains(&n)) {
            self.add_joint(records, &mut entry, key)?;
        }
        for key in self.prims_of(records, entry.sites, |p, n| p.pairs.contains(&n)) {
            self.add_pairs(&mut entry, key)?;
        }
        let mut out = entry.out;
        out.info.excluded = entry.excluded.into_iter().collect();
        Ok(out)
    }

    /// The physics prims of `sites` of one `kind`, by site and node.
    fn prims_of(
        &self,
        records: &mut Records,
        sites: &[Site],
        kind: impl Fn(&Prims, usize) -> bool,
    ) -> Vec<SitePrim> {
        let mut out = Vec::new();
        for (s, site) in sites.iter().enumerate() {
            let held = records.prims.entry(site.base);
            let held = held.or_insert_with(|| self.physics_in(site.base));
            let of_kind = held.iter().filter(|&&n| kind(&self.physics, n));
            out.extend(of_kind.map(|&n| (s, n)));
        }
        out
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
        let own = self.space(site, n)?;
        if Self::flat(own) {
            let path = self.nodes[n].prim.path().as_str();
            self.warnings.push(format!(
                "{path}: its transform collapses an axis, so it is no body"
            ));
            return Ok(());
        }
        let joint = self.body_joint(records, site, n, rigs)?;
        let moved = joint.map(|joint| joint.stands() * own.inverse());
        let at = joint.map_or(own, |joint| joint.stands());
        let (pose, stretch) = Stretch::split(at);
        let facts = self.body_facts(records, n)?;
        let parent = own * self.nodes[n].local.inverse();
        let (above, turned) = Stretch::split(parent);
        let turn = above.rotation * turned.turn();
        let follow = match joint {
            Some(joint) => Some(joint.follow(pose)),
            None if self.carried(site, n) => None,
            None => self.follow(site, n, pose, rigs)?,
        };
        if let Some(moved) = moved {
            entry.moved.insert((s, n), moved);
        }
        let moved = moved.unwrap_or(DMat4::IDENTITY);
        let models = carries.get(&(s, n)).into_iter().flatten();
        let models = models
            .filter(|(m, _)| !rigs.models[*m].is_empty())
            .map(|&(m, copy)| (rigs.models[m].name.clone(), pose.inverse() * moved * copy));
        let out = &mut entry.out;
        entry.body_of.insert((s, n), out.info.bodies.len() as u32);
        out.carries.push(models.collect());
        out.body_follows.push(follow);
        out.info.bodies.push(Body {
            name: self.name_in(site, n),
            partition: self.partition_in(site, n),
            world: facts.world,
            kind: self.physics.bodies[&n],
            starts_asleep: facts.starts_asleep,
            pose: pose.pose(),
            // `weigh_body` settles these.
            mass: 0.0,
            center_of_mass: Vec3::ZERO,
            inertia: Vec3::ZERO,
            inertia_rotation: Quat::IDENTITY,
            linear_velocity: narrow(DMat3::from_mat4(parent) * facts.velocity),
            angular_velocity: narrow(turn * facts.angular_velocity),
            models: Vec::new(),
            follow: None,
        });
        entry.held.push(Held {
            prim: n,
            facts,
            stretch,
            weights: Vec::new(),
            links: Vec::new(),
        });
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
            Some(_) => site.within.is_some_and(|w| w.moves) || self.moves_in(site.base, n),
            None => site.frame.is_some() || self.moves_in(site.base, n),
        }
    }

    fn add_collider(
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
        let joint = match body {
            Some(_) => None,
            None => self.on_joint(records, site, n, rigs)?,
        };
        let at = match (body, holder, joint) {
            (Some(b), Some((_, m)), _) => entry.held[b as usize].space(m),
            (.., Some(joint)) => {
                entry.on_joints.insert((s, n), joint.stands());
                joint.stands()
            }
            _ => self.space(site, n)?,
        };
        let path = self.nodes[n].prim.path().as_str();
        if Self::flat(at) {
            self.warnings.push(format!(
                "{path}: its transform collapses an axis, so it has no shape"
            ));
            return Ok(());
        }
        let moved = body.is_some() && self.moves_against(site, holder.map(|h| h.0), n);
        if moved {
            self.warnings.push(format!(
                "{path}: its xform moves it against its body, where it stays as the time read \
                 puts it"
            ));
        }
        if body.is_some_and(|b| entry.out.info.bodies[b as usize].kind == BodyKind::Dynamic) {
            if matches!(facts.form, Form::Plane { .. }) {
                self.warnings.push(format!(
                    "{path}: is an endless plane, which a dynamic body can't collide with, so it \
                     is left out"
                ));
                return Ok(());
            }
            if facts.form.of_triangles() {
                self.warnings.push(format!(
                    "{path}: is a triangle mesh on a dynamic body, which engines may not collide \
                     with others; an approximation of it is"
                ));
            }
        }
        let (pose, stretch) = Stretch::split(at);
        entry.colliders.push(Standing {
            at: (s, n),
            joint,
            facts,
            body,
            pose,
            stretch,
        });
        Ok(())
    }

    /// Adds the shapes of collider `c`, and what they weigh to its body.
    fn add_shapes(
        &mut self,
        entry: &mut Entry<'_>,
        c: &Standing,
        pieces: &[Piece],
        rigs: &Rigs<'_>,
    ) -> Result<(), String> {
        let (s, n) = c.at;
        let site = &entry.sites[s];
        let (name, partition) = (self.name_in(site, n), self.partition_in(site, n));
        let body = c.body.map(|b| b as usize);
        let first = entry.out.info.shapes.len() as u32;
        for p in pieces {
            let pose = c.pose.after(p.pose);
            let mut follow = match (body, c.joint) {
                (Some(_), _) => None,
                (None, Some(joint)) => Some(joint.follow(pose)),
                (None, None) => self.follow(site, n, pose, rigs)?,
            };
            // What follows a joint, and where the shape stands in its space.
            let followed = match body {
                Some(b) => (entry.out.body_follows[b].as_mut(), pose.position),
                None => (follow.as_mut(), DVec3::ZERO),
            };
            if let (Some(f), center) = followed {
                let far = f.offset.transform_point3(center).length()
                    + spectral_norm(DMat3::from_mat4(f.offset)) * p.radius;
                f.reach = f.reach.max(far);
            }
            entry.out.shape_follows.push(follow);
            entry.out.info.shapes.push(Shape {
                name: name.clone(),
                body: c.body,
                partition,
                world: match body {
                    Some(b) => entry.out.info.bodies[b].world,
                    None => c.facts.world,
                },
                pose: pose.pose(),
                geometry: p.geometry,
                materials: c.facts.materials.clone(),
                filter: c.facts.filter,
                follow: None,
            });
        }
        let last = entry.out.info.shapes.len() as u32;
        entry.shapes_of.insert(c.at, first..last);
        if let Some(b) = body {
            let own = |p: &Piece| p.solid.placed(p.pose.rotation, p.pose.position);
            let solids: Vec<Solid> = pieces.iter().map(own).collect();
            let held = &mut entry.held[b];
            let weight = weigh(c, Solid::sum(&solids), &held.facts.mass);
            held.weights.push(weight);
        }
        Ok(())
    }

    /// Settles the mass, center of mass and inertia of `body`: `ComputeMassProperties`.
    fn weigh_body(&mut self, held: &Held, body: &mut Body) -> Result<(), String> {
        let given = &held.facts.mass;
        let turn = held.stretch.turn();
        let axes = given.axes.map(|q| turn.conjugate() * q);
        let center = given.center.map(|c| held.stretch.matrix() * c);
        let mut sum = Solid::sum(&held.weights);
        let mass = match [given.mass, sum.mass].into_iter().find(|&m| m > 0.0) {
            Some(mass) => mass,
            None => self.kilograms_per_unit()?,
        };
        let (mut moments, mut rotation) = (given.inertia, axes);
        let complete = given.mass > 0.0 && moments.is_some() && center.is_some();
        if (sum.mass > 0.0 || sum.area > 0.0) && !complete {
            if let Some(center) = center {
                sum.inertia += collision::offset(center - sum.center);
            }
            let (own, turned) = principal(sum.inertia * mass);
            moments = moments.or_else(|| (own.min_element() > 0.0).then_some(own));
            rotation = rotation.or(Some(turned));
        }
        // Nothing pushes a kinematic body, so what it weighs does nothing.
        if body.kind == BodyKind::Dynamic {
            let path = self.nodes[held.prim].prim.path().as_str();
            if given.mass.max(sum.mass) <= 0.0 {
                self.warnings.push(format!(
                    "{path}: states no mass, and has no collider with a volume to weigh; it takes \
                     1 in the stage's unit"
                ));
            }
            if moments.is_none() {
                self.warnings.push(format!(
                    "{path}: states no inertia, and has no collider to compute it from; it takes a \
                     ball's of radius 0.1 m"
                ));
            }
        }
        let moments = moments.unwrap_or_else(|| DVec3::splat(0.4 * mass * 0.1 * 0.1));
        body.mass = mass as f32;
        body.center_of_mass = narrow(center.unwrap_or(sum.center));
        body.inertia = narrow(moments);
        body.inertia_rotation = rotation.unwrap_or(DQuat::IDENTITY).normalize().as_quat();
        Ok(())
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
        let holding = entry.sites_of.iter().filter(|(b, _)| self.holds(**b, n));
        let sites = holding.flat_map(|(_, sites)| sites);
        sites.map(|&s| (s, n)).collect()
    }

    /// Where a joint of site `s` at `path` stands at `end`, or `None` where it can't, which warns
    /// unless the entry leaves its body out.
    fn side(
        &mut self,
        entry: &Entry<'_>,
        s: usize,
        path: &str,
        end: &JointSide,
    ) -> Result<Option<Side>, String> {
        let Some(target) = &end.target else {
            // The frame of the world, or for a copy, of its instance.
            let site = &entry.sites[s];
            let world = site.copy * self.to_base(site.base) * self.root;
            let (frame, mirrors) = end.stands(world);
            return Ok((!Self::flat(world)).then_some(Side {
                body: None,
                frame,
                mirrors,
                collider: None,
            }));
        };
        let named = self.named(entry, s, target);
        let &[(t, node)] = named.as_slice() else {
            // The entry of one model leaves out joints to what is not of it.
            if entry.whole() {
                let what = match named.is_empty() {
                    true => "no prim of the stage",
                    false => "a prim of several copies",
                };
                let rel = end.rel;
                self.warnings.push(format!(
                    "{path}: {rel} names {target}, {what}, so it holds nothing"
                ));
            }
            return Ok(None);
        };
        let site = &entry.sites[t];
        let holder = self.on_body(entry.sites, (t, node))?;
        let (body, m) = match holder {
            Some((key, m)) => {
                let Some(&b) = entry.body_of.get(&key) else {
                    if self.cooks(&entry.sites[key.0], key.1) {
                        self.warnings
                            .push(format!("{path}: holds {target}, which is no body"));
                    }
                    return Ok(None);
                };
                (Some(b), entry.held[b as usize].space(m))
            }
            None => match entry.on_joints.get(&(t, node)) {
                Some(&stands) => (None, stands),
                None => (None, self.space(site, node)?),
            },
        };
        if Self::flat(m) {
            self.warnings.push(format!(
                "{path}: holds {target}, whose transform collapses an axis, so it is out"
            ));
            return Ok(None);
        }
        if entry.on_joints.contains_key(&(t, node)) {
            self.warnings.push(format!(
                "{path}: holds {target}, which a skeleton moves; the joint stays where the rest \
                 pose puts it"
            ));
        } else if self.moves_against(site, holder.map(|h| h.0), node) {
            self.warnings.push(format!(
                "{path}: holds {target}, which its xform moves; the joint stays where the time \
                 read puts it"
            ));
        }
        let collider = match body {
            Some(_) => None,
            // The highest, as `_GetBodyPrim` finds it.
            None => std::iter::successors(Some(node), |&k| self.nodes[k].parent)
                .filter(|&k| entry.shapes_of.contains_key(&(t, k)))
                .last(),
        };
        let (frame, mirrors) = end.stands(m);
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
        let Some(facts) = self.joint_facts(records, n)? else {
            return Ok(());
        };
        let path = self.nodes[n].prim.path().as_str().to_string();
        let Some(a) = self.side(entry, s, &path, &facts.sides[0])? else {
            return Ok(());
        };
        let Some(b) = self.side(entry, s, &path, &facts.sides[1])? else {
            return Ok(());
        };
        if a.body == b.body {
            let what = match a.body {
                Some(_) => "one body to itself",
                None => "no body",
            };
            self.warnings
                .push(format!("{path}: holds {what}, so it is left out"));
            return Ok(());
        }
        let frame = |side: &Side| side.frame.after(Rigid::turn(from_x(facts.axis))).pose();
        let site = &entry.sites[s];
        entry.out.info.joints.push(Joint {
            name: self.name_in(site, n),
            bodies: [a.body, b.body],
            frames: [frame(&a), frame(&b)],
            partition: self.partition_in(site, n),
            held_to: a
                .collider
                .or(b.collider)
                .map_or_else(Vec::new, |c| entry.shapes_of[&c].clone().collect()),
            collides: facts.collides,
            break_force: facts.break_force,
            break_torque: facts.break_torque,
            kind: match a.mirrors {
                true => mirrored(facts.kind),
                false => facts.kind,
            },
        });
        if facts.articulated {
            entry.links.insert((s, n), [a.body, b.body]);
            if let (Some(a), Some(b)) = (a.body, b.body) {
                entry.held[a as usize].links.push(b);
                entry.held[b as usize].links.push(a);
            }
        }
        Ok(())
    }

    /// Joint `n`, or `None` for one that is not enabled.
    fn joint_facts(
        &mut self,
        records: &mut Records,
        n: usize,
    ) -> Result<Option<Rc<JointFacts>>, String> {
        if let Some(j) = records.joints.get(&n) {
            return Ok(j.clone());
        }
        let facts = match self.flag(n, tokens::PHYSICS_JOINT_ENABLED)? {
            false => None,
            true => {
                let (mpu, kpu) = (self.meters_per_unit()?, self.kilograms_per_unit()?);
                let force = end(self.number(n, tokens::PHYSICS_BREAK_FORCE)?) * kpu * mpu;
                let torque = end(self.number(n, tokens::PHYSICS_BREAK_TORQUE)?) * kpu * mpu * mpu;
                let (axis, kind) = self.joint_kind(n)?;
                Some(Rc::new(JointFacts {
                    sides: [
                        self.joint_side(
                            n,
                            tokens::PHYSICS_BODY0,
                            tokens::PHYSICS_LOCAL_POS0,
                            tokens::PHYSICS_LOCAL_ROT0,
                        )?,
                        self.joint_side(
                            n,
                            tokens::PHYSICS_BODY1,
                            tokens::PHYSICS_LOCAL_POS1,
                            tokens::PHYSICS_LOCAL_ROT1,
                        )?,
                    ],
                    axis,
                    kind,
                    collides: self.flag(n, tokens::PHYSICS_COLLISION_ENABLED)?,
                    break_force: force as f32,
                    break_torque: torque as f32,
                    articulated: !self.flag(n, tokens::PHYSICS_EXCLUDE_FROM_ARTICULATION)?,
                }))
            }
        };
        records.joints.insert(n, facts.clone());
        Ok(facts)
    }

    fn joint_side(
        &mut self,
        n: usize,
        rel: &'static str,
        position: &str,
        rotation: &str,
    ) -> Result<JointSide, String> {
        let targets = self.targets(n, rel)?;
        if let [target, _, ..] = targets.as_slice() {
            let path = self.nodes[n].prim.path().as_str();
            self.warnings.push(format!(
                "{path}: {rel} names several prims, and holds {target} alone"
            ));
        }
        Ok(JointSide {
            rel,
            target: targets.into_iter().next(),
            position: self.vector(n, position)?,
            rotation: self.rotation(n, rotation)?.unwrap_or(DQuat::IDENTITY),
        })
    }

    /// The names joint `n` applies API schema `schema` by, of those that it `takes`; it warns of
    /// others.
    fn applied(
        &mut self,
        n: usize,
        schema: &str,
        takes: impl Fn(&str) -> bool,
    ) -> Result<Vec<String>, String> {
        let prim = &self.nodes[n].prim;
        let path = prim.path().as_str();
        let names = prim.api_schema_instance_names(schema);
        let mut held = Vec::new();
        for name in names.map_err(|e| format!("{path}: {e}"))? {
            match takes(name.as_str()) {
                true => held.push(name.as_str().to_string()),
                false => self.warnings.push(format!(
                    "{path}: applies {schema}:{name}, which a {} doesn't take",
                    self.nodes[n].ty
                )),
            }
        }
        Ok(held)
    }

    /// The axis joint `n` is about, and what it leaves free.
    fn joint_kind(&mut self, n: usize) -> Result<(usize, JointKind), String> {
        let ty = self.nodes[n].ty.clone();
        let mpu = self.meters_per_unit()?;
        let drives = self.applied(n, tokens::PHYSICS_DRIVE_API, |name| match ty.as_str() {
            tokens::PHYSICS_REVOLUTE_JOINT => name == tokens::ANGULAR,
            tokens::PHYSICS_PRISMATIC_JOINT => name == tokens::LINEAR,
            tokens::PHYSICS_JOINT => Dof::from_token(name).is_some_and(|d| d != Dof::Distance),
            _ => false,
        })?;
        let limits = self.applied(n, tokens::PHYSICS_LIMIT_API, |name| {
            ty == tokens::PHYSICS_JOINT && Dof::from_token(name).is_some()
        })?;
        Ok(match ty.as_str() {
            tokens::PHYSICS_FIXED_JOINT => (0, JointKind::Fixed),
            tokens::PHYSICS_REVOLUTE_JOINT | tokens::PHYSICS_PRISMATIC_JOINT => {
                let slides = ty == tokens::PHYSICS_PRISMATIC_JOINT;
                let low = self.number(n, tokens::PHYSICS_LOWER_LIMIT)?;
                let high = self.number(n, tokens::PHYSICS_UPPER_LIMIT)?;
                let limit = limit([low, high], step(slides, mpu));
                let drive = match drives.first() {
                    Some(name) => Some(self.drive(n, name, slides)?),
                    None => None,
                };
                let kind = match slides {
                    true => JointKind::Prismatic { limit, drive },
                    false => JointKind::Revolute { limit, drive },
                };
                (self.axis(n, tokens::PHYSICS_AXIS)?, kind)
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
                        *angle = end(v).to_radians() as f32;
                    }
                }
                let axis = self.axis(n, tokens::PHYSICS_AXIS)?;
                (axis, JointKind::Spherical { cone })
            }
            tokens::PHYSICS_DISTANCE_JOINT => {
                let low = self.number(n, tokens::PHYSICS_MIN_DISTANCE)?;
                let high = self.number(n, tokens::PHYSICS_MAX_DISTANCE)?;
                let low = if low < 0.0 { f64::NEG_INFINITY } else { low };
                let high = if high < 0.0 { f64::INFINITY } else { high };
                if low > high {
                    let path = self.nodes[n].prim.path().as_str();
                    self.warnings.push(format!(
                        "{path}: its least distance is over its most, which holds alone"
                    ));
                }
                let limit = limit([low.min(high), high], mpu);
                (0, JointKind::Distance { limit })
            }
            _ => (0, self.six_axis(n, &limits, &drives)?),
        })
    }

    /// What a `PhysicsJoint` with `limits` and `drives` leaves free.
    fn six_axis(
        &mut self,
        n: usize,
        limits: &[String],
        drives: &[String],
    ) -> Result<JointKind, String> {
        let mpu = self.meters_per_unit()?;
        let mut axes = [Axis::FREE; 6];
        let mut distance = Limit::FREE;
        for name in limits {
            let low = self.number(n, &format!("limit:{name}:physics:low"))?;
            let high = self.number(n, &format!("limit:{name}:physics:high"))?;
            match degree(name) {
                None => distance = limit([low, high], mpu),
                Some(k) => axes[k].limit = limit([low, high], step(k < 3, mpu)),
            }
        }
        for name in drives {
            let k = degree(name).expect("a distance takes no drive");
            axes[k].drive = Some(self.drive(n, name, k < 3)?);
        }
        let [x, y, z, about @ ..] = axes;
        Ok(JointKind::SixAxis {
            linear: [x, y, z],
            angular: about,
            distance,
        })
    }

    /// The drive applied to joint `n` as `name`. Its force gains are per unit or degree
    /// of its axis (`schema.usda`: mass/second², or mass·distance²/degrees/second²).
    fn drive(&mut self, n: usize, name: &str, slides: bool) -> Result<Drive, String> {
        let attribute = |tail: &str| format!("drive:{name}:physics:{tail}");
        let (mpu, kpu) = (self.meters_per_unit()?, self.kilograms_per_unit()?);
        let ty = self.reader(&self.nodes[n].prim).token(&attribute("type"))?;
        let acceleration = ty.as_deref() == Some(tokens::ACCELERATION);
        let step = step(slides, mpu);
        let most = match slides {
            true => kpu * mpu,
            false => kpu * mpu * mpu,
        };
        // An acceleration's are per second whatever the axis is measured in.
        let gain = match (acceleration, slides) {
            (true, _) => 1.0,
            (false, true) => kpu,
            (false, false) => most / step,
        };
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
    fn paired(&self, entry: &Entry<'_>, (s, n): SitePrim) -> Result<BTreeSet<Collider>, String> {
        let mut out = BTreeSet::new();
        let shapes = entry.shapes_of.get(&(s, n)).cloned().unwrap_or_default();
        match entry.body_of.get(&(s, n)) {
            Some(&b) => out.extend([Collider::Body(b)]),
            None => out.extend(shapes.map(Collider::Shape)),
        }
        if self.applies(n, tokens::PHYSICS_ARTICULATION_ROOT_API)? {
            let below = self.physics.among(self.subtree(n)).iter().map(|&k| (s, k));
            let mut left: Vec<u32> = below
                .flat_map(|k| {
                    let [a, b] = entry.links.get(&k).copied().unwrap_or_default();
                    [entry.body_of.get(&k).copied(), a, b]
                })
                .flatten()
                .collect();
            let mut met = HashSet::new();
            while let Some(b) = left.pop() {
                if met.insert(b) {
                    out.insert(Collider::Body(b));
                    left.extend(&entry.held[b as usize].links);
                }
            }
        }
        Ok(out)
    }

    fn add_pairs(&mut self, entry: &mut Entry<'_>, (s, n): SitePrim) -> Result<(), String> {
        let own = self.paired(entry, (s, n))?;
        if own.is_empty() {
            return Ok(());
        }
        for target in self.targets(n, tokens::PHYSICS_FILTERED_PAIRS)? {
            let mut others = BTreeSet::new();
            for key in self.named(entry, s, &target) {
                others.append(&mut self.paired(entry, key)?);
            }
            if others.is_empty() && entry.whole() && self.settings.models.is_empty() {
                let path = self.nodes[n].prim.path().as_str();
                self.warnings.push(format!(
                    "{path}: is paired with {target}, which is no collider"
                ));
            }
            for &a in &own {
                others.iter().for_each(|&b| entry.exclude(a, b));
            }
        }
        Ok(())
    }
}

/// Where [`JointKind::SixAxis`] keeps the axis of token `name`: along x, y and z, then about
/// them; `None` for the distance.
fn degree(name: &str) -> Option<usize> {
    Dof::ALL[1..].iter().position(|d| d.as_token() == name)
}

/// The meters or radians of one unit of an axis that `slides` or turns.
fn step(slides: bool, meters_per_unit: f64) -> f64 {
    match slides {
        true => meters_per_unit,
        false => 1.0_f64.to_radians(),
    }
}

/// The limit from `low` to `high`, of `by` meters or radians each.
fn limit([low, high]: [f64; 2], by: f64) -> Limit {
    if low > high {
        return Limit::LOCKED;
    }
    let at = |v: f64| (end(v) * by + 0.0) as f32;
    Limit {
        low: at(low),
        high: at(high),
    }
}

/// `kind` where its slides run the other way.
fn mirrored(kind: JointKind) -> JointKind {
    let turned = |l: Limit| Limit {
        low: 0.0 - l.high,
        high: 0.0 - l.low,
    };
    let driven = |d: Drive| Drive {
        target_position: 0.0 - d.target_position,
        target_velocity: 0.0 - d.target_velocity,
        ..d
    };
    match kind {
        JointKind::Prismatic { limit, drive } => JointKind::Prismatic {
            limit: turned(limit),
            drive: drive.map(driven),
        },
        JointKind::SixAxis {
            linear,
            angular,
            distance,
        } => JointKind::SixAxis {
            linear: linear.map(|a| Axis {
                limit: turned(a.limit),
                drive: a.drive.map(driven),
            }),
            angular,
            distance,
        },
        kind => kind,
    }
}

/// `v` in a record, without negative zeros.
fn narrow(v: DVec3) -> Vec3 {
    v.as_vec3() + Vec3::ZERO
}

impl Records {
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
    fn share(&self, entries: &mut [ScenePhysics]) {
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
            e.sounds.clone_from(&self.sounds);
            e.info.groups.clone_from(&groups);
            e.info.filters.clone_from(&filters);
        }
    }
}
