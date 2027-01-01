//! Copies of cooked physics in a world.

use std::sync::Arc;

use jolt::{
    Activation, BodyId, BodySettings, CollisionGroup, Inertia, JointId, Motion, ObjectLayer, Shape,
};
use orr::math::{Affine3, DAffine3, DVec3, Quat, Vec3, stretch_rotation};
use orr::pack::AssetId;
use orr::pack::physics::{self, BodyKind, Follow, Pose, Surface};

use crate::asset::{PhysicsAsset, breaks};
use crate::contacts::{Passing, Skin};
use crate::joints::{Breakable, connect, set_strength};
use crate::{Result, Simulation, Step, pose};

/// Where and how [`Simulation::spawn`] adds a copy of cooked physics.
#[derive(Clone, Copy, Debug)]
pub struct SpawnDesc<'a> {
    /// Where the origin of the entry's space goes, such as that of a model or of a whole scene.
    pub position: DVec3,
    /// How to turn it.
    pub rotation: Quat,
    /// Index into [`PhysicsInfo::worlds`](physics::PhysicsInfo::worlds). Only adds what belongs to
    /// this one, or to none. Use a simulation for each, with its gravity
    /// ([`World::set_gravity`](jolt::World::set_gravity)).
    pub world: u32,
    /// Only adds what is in these partitions of the source, and the joints between it. None adds
    /// everything.
    pub partitions: Option<&'a [u32]>,
    /// The object layer of shapes that stand still.
    pub standing_layer: ObjectLayer,
    /// The object layer of everything else.
    pub moving_layer: ObjectLayer,
    /// The friction of shapes without a material.
    pub friction: f32,
    /// The restitution of shapes without a material.
    pub restitution: f32,
}

impl Default for SpawnDesc<'_> {
    /// Everything at the origin, with Jolt's default layers, friction and restitution.
    fn default() -> Self {
        let standing = BodySettings::new([0.0; 3], Motion::Static);
        let moving = BodySettings::new([0.0; 3], Motion::Dynamic);
        Self {
            position: DVec3::ZERO,
            rotation: Quat::IDENTITY,
            world: 0,
            partitions: None,
            standing_layer: standing.layer,
            moving_layer: moving.layer,
            friction: moving.friction,
            restitution: moving.restitution,
        }
    }
}

/// A copy of a [`PhysicsAsset`] in a [`Simulation`]. It stays there until
/// [`Simulation::despawn`].
#[must_use = "despawning it is the only way to remove its bodies at once"]
#[derive(Debug)]
pub struct Assembly {
    asset: Arc<PhysicsAsset>,
    placement: Pose,
    /// By [`PhysicsAsset::pieces`].
    pieces: Vec<Option<BodyId>>,
    /// What joints hold to the space of the entry instead of a body.
    anchors: Vec<BodyId>,
    /// By [`PhysicsInfo::joints`](physics::PhysicsInfo::joints).
    joints: Vec<Vec<JointId>>,
}

impl Assembly {
    /// What it is a copy of.
    pub fn asset(&self) -> &Arc<PhysicsAsset> {
        &self.asset
    }

    /// The body of a cooked one, by its index in
    /// [`PhysicsInfo::bodies`](physics::PhysicsInfo::bodies). None if it is in another world or
    /// partition than those of the [`SpawnDesc`].
    pub fn body(&self, index: u32) -> Option<&BodyId> {
        assert!((index as usize) < self.asset.info().bodies.len());
        self.pieces[index as usize].as_ref()
    }

    /// Every body and every shape without one.
    pub(crate) fn bodies(&self) -> impl Iterator<Item = &BodyId> {
        self.pieces.iter().flatten()
    }

    /// The body that holds a cooked shape, by its index in
    /// [`PhysicsInfo::shapes`](physics::PhysicsInfo::shapes).
    pub fn shape_body(&self, index: u32) -> Option<&BodyId> {
        self.pieces[self.asset.piece_of(index)].as_ref()
    }

    /// The joint of a cooked one, by its index in
    /// [`PhysicsInfo::joints`](physics::PhysicsInfo::joints). It takes two of Jolt's to limit both
    /// a distance and single axes. Empty if one of the bodies isn't in the world.
    pub fn joint(&self, index: u32) -> &[JointId] {
        &self.joints[index as usize]
    }

    /// Where the origin of the entry's space is ([`SpawnDesc::position`]).
    pub(crate) fn placed(&self) -> Pose {
        self.placement
    }

    /// Moves the origin of the entry's space, such as along with the model of a character that
    /// walks. What follows a joint gets there with the next [`Self::animate`]. Everything else stays
    /// where it is.
    pub fn move_to(&mut self, position: DVec3, rotation: Quat) {
        self.placement = Pose { position, rotation };
    }

    /// Moves everything that follows a joint of `skeleton` to where the animation has it at the end
    /// of `step`. Call it before each step, from the function that [`Simulation::advance`] takes.
    ///
    /// `pose` has the transform of each joint in skeleton space, as
    /// [`SkeletonInfo::model_pose`](orr::pack::skeleton::SkeletonInfo::model_pose) writes it.
    /// Kinematic bodies push what is in their way. The bodies of a ragdoll are dynamic, and stay out
    /// of this until [`Self::set_ragdoll`] ends it, as are those that are gone
    /// ([`Simulation::remove_body`]).
    pub fn animate(
        &self,
        step: &mut Step<'_>,
        skeleton: AssetId,
        pose: &[Affine3],
    ) -> Result<(), jolt::Error> {
        for (piece, body, at) in self.carried(skeleton, pose) {
            if !step.world.contains(body) || step.world.motion(body) == Motion::Dynamic {
                continue;
            }
            let position = pose::to_jolt(at.position);
            if (piece as usize) < self.asset.info().bodies.len() {
                step.world
                    .move_kinematic(body, position, at.rotation, step.seconds)?;
            } else {
                step.world
                    .set_pose(body, position, at.rotation, Activation::Activate)?;
            }
        }
        Ok(())
    }

    /// As [`Self::animate`], but everything gets there at once, the bodies of a ragdoll too, and
    /// shows no motion and pushes nothing on the way. Call it instead where a clip starts, or starts
    /// over. [`Simulation::place`] does the same between steps.
    pub fn place(
        &self,
        step: &mut Step<'_>,
        skeleton: AssetId,
        pose: &[Affine3],
    ) -> Result<(), jolt::Error> {
        for (_, body, at) in self.carried(skeleton, pose) {
            if step.world.contains(body) {
                step.teleport(body, at.position, at.rotation)?;
                step.world.set_velocities(body, Vec3::ZERO, Vec3::ZERO)?;
            }
        }
        Ok(())
    }

    /// The pieces that follow a joint of `skeleton`, their bodies, and where the joints of `pose`
    /// take them.
    fn carried(
        &self,
        skeleton: AssetId,
        pose: &[Affine3],
    ) -> impl Iterator<Item = (u32, &BodyId, Pose)> {
        self.asset
            .followers(skeleton)
            .filter_map(move |(_, piece)| {
                let body = self.pieces[piece as usize].as_ref()?;
                let follow = self.asset.follow(piece).expect("a follower");
                let at = followed(follow, pose[follow.joint as usize]);
                Some((piece, body, pose::place(self.placement, at)))
            })
    }
}

/// The space of the entry from that of the skeleton.
pub(crate) fn placement(follow: &Follow) -> DAffine3 {
    DAffine3::from_mat3_translation(follow.linear.as_dmat3(), follow.position)
}

/// Where something that follows a joint at `joint` stands in the space of the entry.
pub(crate) fn followed(follow: &Follow, joint: Affine3) -> Pose {
    let at = placement(follow) * joint.as_daffine3() * follow.offset.as_daffine3();
    let (_, rotation, _) = stretch_rotation(at.matrix3);
    Pose {
        position: at.translation,
        rotation: rotation.normalize().as_quat(),
    }
}

impl Simulation {
    /// Adds a copy of `asset` to the world.
    ///
    /// Bodies that share a joint or an excluded pair pass through each other as the source says,
    /// but not if they are spawned apart. The world's shape filter
    /// ([`World::set_shape_filter`](jolt::World::set_shape_filter)) applies the collision groups of
    /// the source, so don't set another one. Each copy takes the next number for a
    /// [`CollisionGroup`](jolt::CollisionGroup), from 0 up, so count your own down from
    /// 2<sup>31</sup> - 1. If you add a lot of shapes at once, call
    /// [`World::optimize_broad_phase`](jolt::World::optimize_broad_phase) afterwards.
    pub fn spawn(&mut self, asset: &Arc<PhysicsAsset>, desc: &SpawnDesc<'_>) -> Result<Assembly> {
        let mut assembly = Assembly {
            asset: Arc::clone(asset),
            placement: Pose {
                position: desc.position,
                rotation: desc.rotation,
            },
            pieces: Vec::new(),
            anchors: Vec::new(),
            joints: Vec::new(),
        };
        match self.fill(&mut assembly, desc) {
            Ok(()) => Ok(assembly),
            Err(error) => {
                self.despawn(assembly);
                Err(error)
            }
        }
    }

    fn fill(&mut self, assembly: &mut Assembly, desc: &SpawnDesc<'_>) -> Result<()> {
        let asset = Arc::clone(&assembly.asset);
        let info = asset.info();
        let plain = Surface {
            static_friction: desc.friction,
            dynamic_friction: desc.friction,
            restitution: desc.restitution,
        };
        let filter = asset.filter()?;
        let group = self.next_group;
        // Jolt keeps the upper half for ragdolls. Copies of long ago are gone.
        self.next_group = (group + 1) % (1 << 31);

        let wanted = |world: Option<u32>, partition: u32| {
            world.is_none_or(|world| world == desc.world)
                && desc.partitions.is_none_or(|some| some.contains(&partition))
        };
        for (piece, index) in asset.pieces.iter().zip(0..) {
            let (mut settings, world, partition) = match info.bodies.get(index as usize) {
                Some(body) => (moving(body, desc), body.world, body.partition),
                None => {
                    let shape = &info.shapes[piece.parts[0] as usize];
                    (standing(shape, desc), shape.world, shape.partition)
                }
            };
            if !wanted(world, partition) {
                assembly.pieces.push(None);
                continue;
            }
            let at = pose::place(assembly.placement, piece.pose);
            settings.position = jolt::Position::from(pose::to_jolt(at.position));
            settings.rotation = at.rotation;
            let skin = Skin::new(&asset, piece, plain);
            settings.friction = skin.friction;
            settings.restitution = skin.restitution;
            settings.merge_contacts = skin.uniform();

            let body = self.world.add_body(&piece.shape, settings)?;
            assembly.pieces.push(Some(body.clone()));
            let as_body = info.bodies.get(index as usize);
            if as_body.is_some_and(|body| body.follow.is_some()) {
                self.tracks.watch(&self.world, &body);
            }
            self.contacts.add(&body, &asset, skin);
            if piece.passes {
                let passing = Passing {
                    asset: Arc::clone(&asset),
                    piece: index,
                    assembly: group,
                };
                self.contacts.add_passing(&body, passing);
            }
            if let (true, Some(filter)) = (piece.paired, &filter) {
                let group = CollisionGroup {
                    filter: filter.clone(),
                    group,
                    member: index,
                };
                self.world.set_collision_group(&body, Some(&group))?;
            }
        }

        for joint in &info.joints {
            let joints = self.join(assembly, joint, desc)?;
            if !joints.is_empty() && breaks(joint) {
                self.breakables.add(Breakable {
                    joints: joints.clone(),
                    force: joint.break_force,
                    torque: joint.break_torque,
                    apart: asset.held_apart(joint),
                    filter: filter.clone(),
                    broken: false,
                });
            }
            assembly.joints.push(joints);
        }
        // Joints wake what they hold.
        for (body, id) in info.bodies.iter().zip(&assembly.pieces) {
            if let (true, Some(id)) = (body.starts_asleep, id) {
                self.world.deactivate(id);
            }
        }
        Ok(())
    }

    /// Adds a joint, unless one of its bodies wasn't.
    fn join(
        &mut self,
        assembly: &mut Assembly,
        joint: &physics::Joint,
        desc: &SpawnDesc<'_>,
    ) -> Result<Vec<JointId>> {
        let missing = |body: &u32| assembly.body(*body).is_none();
        if joint.bodies.iter().flatten().any(missing) {
            return Ok(Vec::new());
        }
        let mut frames = joint.frames;
        let mut ends = Vec::with_capacity(2);
        for (body, frame) in joint.bodies.iter().zip(&mut frames) {
            if let Some(body) = body.and_then(|body| assembly.body(body)) {
                ends.push(body.clone());
                continue;
            }
            // Jolt keeps the place of a joint in single precision, relative to a body.
            let at = pose::place(assembly.placement, *frame);
            let settings = BodySettings {
                rotation: at.rotation,
                layer: desc.standing_layer,
                ..BodySettings::new(pose::to_jolt(at.position), Motion::Static)
            };
            let anchor = self.world.add_body(&Shape::empty(Vec3::ZERO)?, settings)?;
            assembly.anchors.push(anchor.clone());
            *frame = Pose::IDENTITY;
            ends.push(anchor);
        }
        let bodies = [&ends[0], &ends[1]];
        let joints = connect(&mut self.world, bodies, frames, &joint.kind)?;
        set_strength(&mut self.world, &joints[0], &joint.kind, 1.0)?;
        Ok(joints)
    }

    /// As [`Assembly::place`], but between steps, such as right after [`Self::spawn`], which has the
    /// skeletons in their rest pose.
    pub fn place(
        &mut self,
        assembly: &Assembly,
        skeleton: AssetId,
        pose: &[Affine3],
    ) -> Result<(), jolt::Error> {
        assembly.place(&mut self.between_steps(), skeleton, pose)
    }

    /// Removes everything that [`Self::spawn`] added, and hides the models that follow it.
    pub fn despawn(&mut self, assembly: Assembly) {
        for id in assembly.joints.iter().flatten() {
            self.breakables.remove(id);
        }
        let pieces = assembly.pieces.into_iter().flatten();
        for body in pieces.chain(assembly.anchors) {
            self.remove_body(&body);
        }
    }
}

/// The settings of a cooked body, without its pose and materials.
fn moving(body: &physics::Body, desc: &SpawnDesc<'_>) -> BodySettings {
    let motion = match body.kind {
        BodyKind::Dynamic => Motion::Dynamic,
        BodyKind::Kinematic => Motion::Kinematic,
    };
    BodySettings {
        layer: desc.moving_layer,
        linear_velocity: desc.rotation * body.linear_velocity,
        angular_velocity: desc.rotation * body.angular_velocity,
        mass: Some(body.mass),
        inertia: Some(Inertia::new(body.inertia, body.inertia_rotation)),
        ..BodySettings::new([0.0; 3], motion)
    }
}

/// The settings of a cooked shape without a body.
fn standing(shape: &physics::Shape, desc: &SpawnDesc<'_>) -> BodySettings {
    if shape.follow.is_some() {
        return BodySettings {
            layer: desc.moving_layer,
            // Jolt wants to know, but nothing moves a kinematic body.
            mass: Some(1.0),
            inertia: Some(Inertia::new(Vec3::ONE, Quat::IDENTITY)),
            ..BodySettings::new([0.0; 3], Motion::Kinematic)
        };
    }
    BodySettings {
        layer: desc.standing_layer,
        ..BodySettings::new([0.0; 3], Motion::Static)
    }
}
