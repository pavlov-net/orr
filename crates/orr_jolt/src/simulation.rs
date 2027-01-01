//! Fixed steps of a Jolt world, and the transforms that show them.

use jolt::{Activation, BodyId, ContactListener, JointId, World};
use orr::math::{DVec3, Quat};
use orr::pack::AffineRows;
#[cfg(feature = "debug-draw")]
use orr::pack::physics::Pose;
use orr::scene::{GroupKind, GroupWriter, SceneWriter, TransformGroupDesc, TransformGroupId};

use crate::contacts::Contacts;
use crate::hair::{Hair, Hulls};
use crate::joints::Breakables;
use crate::pose;
use crate::soft::SoftBodies;
use crate::tracks::{Follower, Tracks};

/// How a [`Simulation`] turns time into steps.
#[derive(Clone, Copy, Debug)]
pub struct SimulationDesc {
    /// The simulated time of one step. Shorter steps are more exact and cost more.
    pub step_seconds: f32,
    /// The most steps one [`Simulation::advance`] takes. If a frame takes longer than that, the
    /// simulation slows down instead of making the next frame late too.
    pub max_steps: u32,
    /// Whether [`Simulation::touches`] has what touched and how hard. It takes time for each contact
    /// of a body that is awake.
    pub touches: bool,
}

impl Default for SimulationDesc {
    fn default() -> Self {
        Self {
            step_seconds: 1.0 / 60.0,
            max_steps: 4,
            touches: false,
        }
    }
}

/// Steps a [`World`] at a fixed rate and moves orr's models with its bodies.
pub struct Simulation {
    pub(crate) world: World,
    pub(crate) contacts: Contacts,
    pub(crate) breakables: Breakables,
    pub(crate) soft_bodies: SoftBodies,
    pub(crate) hairs: Vec<Hair>,
    /// There once hair was shown.
    pub(crate) hulls: Option<Hulls>,
    /// The number of the next collision group.
    pub(crate) next_group: u32,
    pub(crate) desc: SimulationDesc,
    /// The number of steps so far.
    pub(crate) steps: u64,
    /// Seconds not simulated yet, less than a step.
    pending: f64,
    pub(crate) tracks: Tracks,
}

/// A [`Simulation`] right before one of its steps, as [`Simulation::advance`] hands it out.
pub struct Step<'a> {
    /// For forces, kinematic bodies ([`World::move_kinematic`]) and everything else that Jolt can
    /// do. As with [`Simulation::world_mut`], place bodies with [`Self::teleport`] and remove them
    /// with [`Self::remove_body`].
    pub world: &'a mut World,
    /// How much time the step simulates.
    pub seconds: f32,
    tracks: &'a mut Tracks,
    contacts: &'a mut Contacts,
    pub(crate) soft_bodies: &'a mut SoftBodies,
    pub(crate) hairs: &'a mut Vec<Hair>,
}

impl Step<'_> {
    /// As [`Simulation::teleport`].
    pub fn teleport(
        &mut self,
        body: &BodyId,
        position: DVec3,
        rotation: Quat,
    ) -> Result<(), jolt::Error> {
        let position = pose::to_jolt(position);
        self.world
            .set_pose(body, position, rotation, Activation::Activate)?;
        self.tracks.jump(self.world, body);
        Ok(())
    }

    /// As [`Simulation::remove_body`].
    pub fn remove_body(&mut self, body: &BodyId) -> bool {
        self.tracks.remove_body(body);
        self.contacts.remove(body);
        self.soft_bodies.remove(self.world, body);
        self.hairs.iter_mut().for_each(|hair| hair.remove(body));
        self.world.remove(body)
    }
}

impl Simulation {
    /// Panics unless `desc` has a positive step and allows at least one.
    pub fn new(world: World, desc: SimulationDesc) -> Self {
        assert!(
            desc.step_seconds > 0.0 && desc.step_seconds.is_finite() && desc.max_steps > 0,
            "a simulation takes steps, not {desc:?}"
        );
        Self {
            world,
            contacts: Contacts::new(desc.touches),
            breakables: Breakables::default(),
            soft_bodies: SoftBodies::default(),
            hairs: Vec::new(),
            hulls: None,
            next_group: 0,
            desc,
            steps: 0,
            pending: 0.0,
            tracks: Tracks::default(),
        }
    }

    /// The world, for queries and anything else that reads it.
    pub fn world(&self) -> &World {
        &self.world
    }

    /// The world, for everything Jolt can do with it. Step it only through [`Self::advance`], and
    /// place bodies with [`Self::teleport`] and remove them with [`Self::remove_body`], or the
    /// models that follow them don't notice. The next step panics if clothes or hair follow a body
    /// that is gone.
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Moves the simulation `seconds` on in whole steps, and keeps what remains for the next call.
    ///
    /// `before_step` runs before each step. Apply forces and drive kinematic bodies in it.
    ///
    /// All of the steps run even if one of them reports lost contacts. The first such error is
    /// returned.
    pub fn advance(
        &mut self,
        seconds: f32,
        before_step: impl FnMut(&mut Step<'_>),
    ) -> Result<(), jolt::Error> {
        self.run(seconds, None, before_step)
    }

    /// As [`Self::advance`], and has `listener` decide on contacts before they are solved. They
    /// already have the friction and restitution of the cooked materials. [`Self::touches`] has how
    /// hard they turned out to be.
    pub fn advance_with_contacts(
        &mut self,
        seconds: f32,
        listener: &dyn ContactListener,
        before_step: impl FnMut(&mut Step<'_>),
    ) -> Result<(), jolt::Error> {
        self.run(seconds, Some(listener), before_step)
    }

    fn run(
        &mut self,
        seconds: f32,
        listener: Option<&dyn ContactListener>,
        mut before_step: impl FnMut(&mut Step<'_>),
    ) -> Result<(), jolt::Error> {
        assert!(seconds >= 0.0, "a simulation runs forward, not {seconds} s");
        let Self {
            world,
            contacts,
            breakables,
            soft_bodies,
            hairs,
            hulls,
            tracks,
            steps,
            ..
        } = self;
        let step = self.desc.step_seconds;
        let most = f64::from(step) * f64::from(self.desc.max_steps);
        self.pending = (self.pending + f64::from(seconds)).min(most);
        breakables.clear_broken();
        if let Some(touches) = &mut contacts.touches {
            touches.clear();
        }
        let mut result = Ok(());
        while self.pending >= f64::from(step) {
            self.pending -= f64::from(step);
            before_step(&mut Step {
                world,
                seconds: step,
                tracks,
                contacts,
                soft_bodies,
                hairs,
            });
            breakables.follow_app(world);
            soft_bodies.pull(world, step);
            let stepped = tracks.step(world, |world| {
                contacts.step(world, soft_bodies, step, listener)
            });
            breakables.step(world, step);
            contacts.step_worn(world, step, |world| {
                soft_bodies.step(world, step, tracks);
            });
            *steps += 1;
            if let Some(hulls) = hulls {
                for hair in &mut *hairs {
                    hair.follow(world, hulls, tracks, *steps, step, self.desc.max_steps);
                }
            }
            result = result.and(stepped);
        }
        result
    }

    /// The joints that broke during the last [`Self::advance`], because they held more than the
    /// source allows. They are disabled ([`World::set_joint_enabled`]), and the bodies they held
    /// collide with each other from then on. Enable one to repair it.
    pub fn broken_joints(&self) -> &[JointId] {
        self.breakables.broken()
    }

    /// The way through the last step, from 0 to 1, that is shown now.
    pub(crate) fn shown(&self) -> f32 {
        (self.pending / f64::from(self.desc.step_seconds)) as f32
    }

    /// Where [`Self::write`] shows `body`, which is on the way between its last two steps if a
    /// transform or the joint of a skeleton follows it. Place a camera or a light on a body with this.
    pub fn pose(&self, body: &BodyId) -> (DVec3, Quat) {
        let pose = self.tracks.pose(body, self.shown());
        let pose = pose.unwrap_or_else(|| pose::of(&self.world, body));
        (pose.position, pose.rotation)
    }

    /// Where the world has a body and where it is shown, if a transform follows it.
    #[cfg(feature = "debug-draw")]
    pub(crate) fn shown_from(&self, bits: u32) -> Option<[Pose; 2]> {
        let body = self.world.body_id_from_bits(bits)?;
        let shown = self.tracks.pose(&body, self.shown())?;
        Some([pose::of(&self.world, &body), shown])
    }

    /// Puts `body` somewhere else, and wakes it. The models that follow it show no motion from
    /// where it was.
    pub fn teleport(
        &mut self,
        body: &BodyId,
        position: DVec3,
        rotation: Quat,
    ) -> Result<(), jolt::Error> {
        self.between_steps().teleport(body, position, rotation)
    }

    pub(crate) fn between_steps(&mut self) -> Step<'_> {
        Step {
            world: &mut self.world,
            seconds: self.desc.step_seconds,
            tracks: &mut self.tracks,
            contacts: &mut self.contacts,
            soft_bodies: &mut self.soft_bodies,
            hairs: &mut self.hairs,
        }
    }

    /// Shows every body where the world has it now, without motion. Call it after
    /// [`World::restore_state`].
    pub fn resync(&mut self) {
        self.tracks.jump_all(&self.world);
        self.soft_bodies.jump_all(&mut self.world);
    }

    /// Removes `body` from the world, along with its joints, and hides the models that follow it.
    /// Returns false if it was already gone.
    pub fn remove_body(&mut self, body: &BodyId) -> bool {
        self.between_steps().remove_body(body)
    }

    /// Makes a transform group in the scene `w` writes, with a transform for each of `followers`, in
    /// order. Give it to the instances that show them. Use the same scene for all of a
    /// simulation's groups.
    ///
    /// Transforms are stored relative to `anchor`, and lose precision far from it. See
    /// [`Self::move_anchor`].
    pub fn follow(
        &mut self,
        w: &mut SceneWriter<'_>,
        anchor: DVec3,
        followers: &[Follower],
    ) -> orr::Result<TransformGroupId> {
        let count = followers.len() as u32;
        let group = w.create_transform_group(&TransformGroupDesc {
            count,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor,
        })?;
        match w.transforms_without_motion(group, 0, count) {
            Ok(out) => {
                self.tracks.add(&self.world, group, anchor, followers);
                fill(out, self.tracks.rows(group, self.shown()));
                Ok(group)
            }
            Err(error) => {
                w.remove_transform_group(group);
                Err(error.into())
            }
        }
    }

    /// Removes a group that [`Self::follow`] made. Remove the instances that use it first. The
    /// bodies stay in the world.
    pub fn unfollow(&mut self, w: &mut SceneWriter<'_>, group: TransformGroupId) {
        self.tracks.remove(group);
        w.remove_transform_group(group);
    }

    /// Stores the transforms of a group that [`Self::follow`] made relative to `anchor` from now
    /// on. The models stay where they are and keep their motion.
    pub fn move_anchor(
        &mut self,
        w: &mut SceneWriter<'_>,
        group: TransformGroupId,
        anchor: DVec3,
    ) -> orr::Result<()> {
        w.move_transform_group(group, anchor)?;
        self.tracks.move_anchor(group, anchor);
        let rows = self.tracks.rows(group, self.shown());
        fill(w.transforms(group, 0, rows.len() as u32)?, rows);
        Ok(())
    }

    /// Writes the transforms of the bodies that moved into the scene `w` writes, blended between
    /// the last two steps, so that motion is smooth at any frame rate. Call it once a frame, after
    /// [`Self::advance`].
    pub fn write(&mut self, w: &mut SceneWriter<'_>) -> orr::Result<()> {
        self.tracks.write(self.shown(), |run, rows| {
            let count = rows.len() as u32;
            let out = if run.still {
                w.transforms_without_motion(run.group, run.first, count)?
            } else {
                w.transforms(run.group, run.first, count)?
            };
            out.copy_from_slice(rows);
            Ok(())
        })
    }
}

fn fill(out: &mut [AffineRows], rows: impl Iterator<Item = AffineRows>) {
    for (out, row) in out.iter_mut().zip(rows) {
        *out = row;
    }
}
