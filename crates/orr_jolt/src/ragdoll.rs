//! Bodies that stand for the joints of a skeleton.

use jolt::{Activation, BodyId, JointId, Motion, World};
use orr::math::{Affine3, DAffine3};
use orr::pack::AssetId;
use orr::pack::physics::{BodyKind, Follow, Joint, Pose};
use orr::pack::skeleton::{SkeletonInfo, Trs};

use crate::assembly::{Assembly, followed, placement};
use crate::{Simulation, Step, joints, pose};

impl Assembly {
    /// The bodies that stand for joints of `skeleton`, with the joint of each. Leaves out those that
    /// the [`SpawnDesc`](crate::SpawnDesc) left out.
    pub fn skeleton_bodies(&self, skeleton: AssetId) -> impl Iterator<Item = (u32, &BodyId)> {
        let bodies = self.bodies_on(skeleton);
        bodies.map(|(joint, _, body)| (joint, body))
    }

    /// As [`Self::skeleton_bodies`], with the piece of each.
    fn bodies_on(&self, skeleton: AssetId) -> impl Iterator<Item = (u32, u32, &BodyId)> {
        let bodies = self.asset().info().bodies.len();
        self.asset()
            .followers(skeleton)
            .filter(move |&(_, piece)| (piece as usize) < bodies)
            .filter_map(|(joint, piece)| Some((joint, piece, self.body(piece)?)))
    }

    /// Whether the bodies that stand for joints of `skeleton` are a ragdoll, which they are when they
    /// are spawned. If not, they are kinematic, and [`Self::animate`] moves them. They keep their
    /// velocities, so a ragdoll goes on the way that the animation moved it.
    ///
    /// Bodies that the source has as kinematic stay kinematic. For a part of a ragdoll, change the
    /// motion of some of [`Self::skeleton_bodies`] with [`World::set_motion`].
    pub fn set_ragdoll(
        &self,
        world: &mut World,
        skeleton: AssetId,
        ragdoll: bool,
    ) -> Result<(), jolt::Error> {
        let motion = match ragdoll {
            true => Motion::Dynamic,
            false => Motion::Kinematic,
        };
        for (_, piece, body) in self.bodies_on(skeleton) {
            let kind = self.asset().info().bodies[piece as usize].kind;
            // Setting it again would keep them awake.
            let changes = world.contains(body) && world.motion(body) != motion;
            if kind == BodyKind::Dynamic && changes {
                world.set_motion(body, motion, Activation::Activate)?;
            }
        }
        Ok(())
    }

    /// Has the motors of a ragdoll pull its joints toward an animated pose, which is as for
    /// [`Self::animate`]. Call it before each step, from the function that [`Simulation::advance`]
    /// takes.
    ///
    /// Only joints that the source drives have motors, and they pull as hard as it says
    /// ([`Self::set_drive_strength`]). Motors work between two bodies, so nothing holds the
    /// ragdoll as a whole in place. Each call wakes its bodies, so stop when the motors are off.
    pub fn drive(
        &self,
        step: &mut Step<'_>,
        skeleton: AssetId,
        pose: &[Affine3],
    ) -> Result<(), jolt::Error> {
        for (id, joint, follows) in self.driven(skeleton) {
            if !step.world.contains_joint(id) {
                continue;
            }
            let [a, b] = [0, 1].map(|side| {
                let follow = follows[side];
                let at = followed(follow, pose[follow.joint as usize]);
                pose::place(at, joint.frames[side])
            });
            joints::aim(step.world, id, &joint.kind, pose::from(a, b))?;
        }
        Ok(())
    }

    /// Lets the motors between the bodies of `skeleton` pull with `strength` times what the source
    /// gives them. They start with 1, and 0 turns them off, so that the ragdoll goes limp.
    pub fn set_drive_strength(
        &self,
        world: &mut World,
        skeleton: AssetId,
        strength: f32,
    ) -> Result<(), jolt::Error> {
        for (id, joint, _) in self.driven(skeleton) {
            if world.contains_joint(id) {
                joints::set_strength(world, id, &joint.kind, strength)?;
            }
        }
        Ok(())
    }

    /// The joints with motors between two bodies that stand for joints of `skeleton`,
    /// and what each of the two follows.
    fn driven(&self, skeleton: AssetId) -> impl Iterator<Item = (&JointId, &Joint, [&Follow; 2])> {
        self.asset().driven(skeleton).filter_map(|index| {
            let joint = &self.asset().info().joints[index as usize];
            let [a, b] = joint.bodies.map(|body| self.asset().follow(body?));
            Some((self.joint(index).first()?, joint, [a?, b?]))
        })
    }

    /// Writes the transform of each joint of `skeleton` in skeleton space to `out`, as
    /// [`SkeletonInfo::model_pose`] does from the same `locals`, but puts the joints that bodies
    /// stand for where [`Simulation::write`] shows the bodies, whatever moves them. The joints below
    /// follow them. The model that takes `out` stands where the source has it in the entry's space,
    /// which is where [`Self::move_to`] put it last.
    ///
    /// `skeleton_info` has the joints of `skeleton`. `locals` has the pose of each joint relative to
    /// its parent: that of the last animation, or [`SkeletonInfo::rest`]. Bodies don't change their
    /// size, so the joints they stand for keep the scale of the rest pose.
    ///
    /// Spawn a copy of the asset for each copy of the model. If there are several copies of the
    /// skeleton in one asset, such as those of an instancer, the bodies of only one of them count.
    pub fn skeleton_pose(
        &self,
        simulation: &Simulation,
        skeleton: AssetId,
        skeleton_info: &SkeletonInfo,
        locals: &[Trs],
        out: &mut [Affine3],
    ) {
        let world = simulation.world();
        let bodies = self.bodies_on(skeleton);
        let mut bodies = bodies.filter(|(.., body)| world.contains(body)).peekable();
        skeleton_info.model_pose_with(locals, out, |joint| {
            let mut shown = None;
            while let Some((_, piece, body)) = bodies.next_if(|&(of, ..)| of as usize == joint) {
                shown = Some(self.joint_under(simulation, piece, body));
            }
            shown
        });
    }

    /// The joint that the body of `piece` stands for, in skeleton space, where the body is shown.
    fn joint_under(&self, simulation: &Simulation, piece: u32, body: &BodyId) -> Affine3 {
        let follow = self.asset().follow(piece).expect("a follower");
        let (position, rotation) = simulation.pose(body);
        let shown = pose::from(self.placed(), Pose { position, rotation });
        let shown = DAffine3::from_rotation_translation(shown.rotation.as_dquat(), shown.position);
        let at = placement(follow).inverse() * shown * follow.offset.as_daffine3().inverse();
        at.as_affine3()
    }
}
