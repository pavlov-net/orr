//! The last two poses of the bodies that transforms follow.

use bytemuck::Zeroable;
use jolt::{BodyId, World};
use orr::math::{Affine3, DVec3, Vec3};
use orr::pack::AffineRows;
use orr::pack::physics::Pose;
use orr::scene::TransformGroupId;

use crate::{pose, soft};

/// A transform that follows a body.
#[derive(Clone, Debug)]
pub struct Follower {
    /// The body.
    pub body: BodyId,
    /// From the model's space to the body's, whose origin is the origin of the body's shape.
    pub local: Affine3,
}

/// A body that something follows.
struct Moving {
    body: BodyId,
    center: Vec3,
    previous: Pose,
    current: Pose,
    /// Shows no motion in the next write.
    still: bool,
    /// How many times it was put somewhere else.
    jumps: u32,
    /// Followed even without a transform, until it is gone.
    watched: bool,
    /// Where it is in [`Tracks::unsettled`].
    listed: Option<u32>,
    transforms: Vec<Place>,
}

/// A transform of a group.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Place {
    group: u32,
    entry: u32,
}

struct Group {
    anchor: DVec3,
    followers: Vec<Follower>,
}

/// Consecutive transforms of one group to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub group: TransformGroupId,
    pub first: u32,
    /// Without motion.
    pub still: bool,
}

#[derive(Default)]
pub(crate) struct Tracks {
    /// By [`BodyId::index`].
    bodies: Vec<Option<Moving>>,
    /// By [`TransformGroupId`], which orr hands out from zero.
    groups: Vec<Option<Group>>,
    /// The bodies to write: any others show their current pose, and it equals their previous one.
    unsettled: Vec<u32>,
    /// The transforms to hide, because their body is gone.
    gone: Vec<Place>,
    // Kept for their memory.
    awake: Vec<u32>,
    places: Vec<(Place, Option<u32>)>,
    rows: Vec<AffineRows>,
}

impl Tracks {
    fn get(&self, body: &BodyId) -> Option<&Moving> {
        let moving = self.bodies.get(body.index() as usize)?.as_ref()?;
        // Another body can have taken the slot of a removed one.
        (moving.body == *body).then_some(moving)
    }

    fn followed(&mut self, index: u32) -> &mut Moving {
        self.bodies[index as usize].as_mut().expect("followed")
    }

    fn list(&mut self, index: u32) {
        let end = self.unsettled.len() as u32;
        let moving = self.followed(index);
        if moving.listed.is_none() {
            moving.listed = Some(end);
            self.unsettled.push(index);
        }
    }

    fn unlist(&mut self, index: u32) {
        if let Some(at) = self.followed(index).listed.take() {
            self.unsettled.swap_remove(at as usize);
            if let Some(&moved) = self.unsettled.get(at as usize) {
                self.followed(moved).listed = Some(at);
            }
        }
    }

    /// Has the transforms of the new group `id` follow `followers`, in order. Those of bodies that
    /// are gone stay hidden. The first [`Self::rows`] of the group are for the caller to write.
    pub(crate) fn add(
        &mut self,
        world: &World,
        id: TransformGroupId,
        anchor: DVec3,
        followers: &[Follower],
    ) {
        for (follower, entry) in followers.iter().zip(0..) {
            if !world.contains(&follower.body) {
                continue;
            }
            let place = Place { group: id.0, entry };
            self.start(world, &follower.body).transforms.push(place);
        }
        let slot = id.0 as usize;
        if self.groups.len() <= slot {
            self.groups.resize_with(slot + 1, || None);
        }
        self.groups[slot] = Some(Group {
            anchor,
            followers: followers.to_vec(),
        });
    }

    /// Follows `body` until [`Self::remove_body`], for [`Self::pose`].
    pub(crate) fn watch(&mut self, world: &World, body: &BodyId) {
        self.start(world, body).watched = true;
    }

    /// `body`, which is followed from now on.
    fn start(&mut self, world: &World, body: &BodyId) -> &mut Moving {
        let index = body.index();
        let slot = index as usize;
        if self.bodies.len() <= slot {
            self.bodies.resize_with(slot + 1, || None);
        }
        if self.get(body).is_none() {
            self.forget(index);
            let pose = pose::of(world, body);
            let center = pose::from_jolt(world.center_of_mass_position(body));
            self.bodies[slot] = Some(Moving {
                body: body.clone(),
                center: pose::to_local(pose, center),
                previous: pose,
                current: pose,
                still: false,
                jumps: 0,
                watched: false,
                listed: None,
                transforms: Vec::new(),
            });
        }
        self.followed(index)
    }

    /// Hides the transforms that follow `body`, which is about to leave its world.
    pub(crate) fn remove_body(&mut self, body: &BodyId) {
        if self.get(body).is_some() {
            self.forget(body.index());
        }
    }

    fn forget(&mut self, index: u32) {
        if self.bodies[index as usize].is_some() {
            self.unlist(index);
            let moving = self.bodies[index as usize].take();
            self.gone.extend(moving.expect("checked").transforms);
        }
    }

    /// Panics unless [`Self::add`] added `id`.
    pub(crate) fn remove(&mut self, id: TransformGroupId) {
        let group = self.groups.get_mut(id.0 as usize).and_then(Option::take);
        for Follower { body, .. } in group.expect("the group follows bodies").followers {
            if self.get(&body).is_none() {
                continue;
            }
            let moving = self.followed(body.index());
            moving.transforms.retain(|place| place.group != id.0);
            if moving.transforms.is_empty() && !moving.watched {
                self.unlist(body.index());
                self.bodies[body.index() as usize] = None;
            }
        }
        self.gone.retain(|place| place.group != id.0);
    }

    /// Stores the transforms of `id` relative to `anchor` from now on. All of its [`Self::rows`]
    /// are for the caller to write.
    pub(crate) fn move_anchor(&mut self, id: TransformGroupId, anchor: DVec3) {
        let group = self.groups[id.0 as usize].as_mut();
        group.expect("the group follows bodies").anchor = anchor;
    }

    /// Runs `step`, which steps `world` once, and takes the poses it leads to.
    pub(crate) fn step<R>(&mut self, world: &mut World, step: impl FnOnce(&mut World) -> R) -> R {
        for &index in &self.unsettled {
            let moving = self.bodies[index as usize].as_mut().expect("followed");
            moving.previous = moving.current;
        }
        let mut awake = std::mem::take(&mut self.awake);
        self.list_awake(world, &mut awake);
        let before = awake.len();
        let result = step(world);
        self.list_awake(world, &mut awake);
        for (at, index) in awake.drain(..).enumerate() {
            // One that fell asleep moved in this step as well.
            if at >= before || !world.is_active(&self.followed(index).body) {
                self.take(world, index);
            }
        }
        self.awake = awake;
        result
    }

    /// Adds the followed bodies that are awake in `world` to `awake`.
    fn list_awake(&self, world: &World, awake: &mut Vec<u32>) {
        let rigid = world.active_bodies().map(|body| self.get(body));
        awake.extend(rigid.flatten().map(|moving| moving.body.index()));
        let soft = soft::awake(world).map(|body| self.get(&body));
        awake.extend(soft.flatten().map(|moving| moving.body.index()));
    }

    fn take(&mut self, world: &World, index: u32) {
        let moving = self.followed(index);
        let pose = pose::of(world, &moving.body);
        if pose != moving.current {
            moving.current = pose;
            self.list(index);
        }
    }

    /// Takes the pose that the last step led `body` to, which `world` didn't step.
    pub(crate) fn moved(&mut self, world: &World, body: &BodyId) {
        if self.get(body).is_some() {
            self.take(world, body.index());
        }
    }

    /// Shows the pose that `body` has in `world` now, without motion from the one before.
    pub(crate) fn jump(&mut self, world: &World, body: &BodyId) {
        if self.get(body).is_some() {
            let moving = self.followed(body.index());
            moving.current = pose::of(world, body);
            moving.previous = moving.current;
            moving.still = true;
            moving.jumps += 1;
            self.list(body.index());
        }
    }

    /// [`Self::jump`] for every body.
    pub(crate) fn jump_all(&mut self, world: &World) {
        for index in 0..self.bodies.len() {
            if let Some(Moving { body, .. }) = &self.bodies[index]
                && world.contains(body)
            {
                let body = body.clone();
                self.jump(world, &body);
            }
        }
    }

    /// How many times `body` was put somewhere else, unless it is gone.
    pub(crate) fn jumps(&self, body: &BodyId) -> Option<u32> {
        self.get(body).map(|moving| moving.jumps)
    }

    /// The pose to show for `body`, `t` of the way through the last step.
    pub(crate) fn pose(&self, body: &BodyId, t: f32) -> Option<Pose> {
        self.get(body).map(|moving| moving.at(t))
    }

    /// All the transforms of `id`, at `t` of the way through the last step.
    pub(crate) fn rows(
        &self,
        id: TransformGroupId,
        t: f32,
    ) -> impl ExactSizeIterator<Item = AffineRows> {
        let group = self.groups[id.0 as usize].as_ref();
        let group = group.expect("the group follows bodies");
        let followers = group.followers.iter();
        followers.map(move |follower| match self.get(&follower.body) {
            Some(moving) => row(moving, t, group.anchor, follower),
            None => AffineRows::zeroed(),
        })
    }

    /// Hands `out` the transforms that changed since the last call, at `t` of the way through the
    /// last step.
    pub(crate) fn write<E>(
        &mut self,
        t: f32,
        mut out: impl FnMut(Run, &[AffineRows]) -> Result<(), E>,
    ) -> Result<(), E> {
        self.places.clear();
        self.places
            .extend(self.gone.iter().map(|&place| (place, None)));
        let moving = |index: u32| self.bodies[index as usize].as_ref().expect("followed");
        for &index in &self.unsettled {
            let places = moving(index).transforms.iter();
            self.places
                .extend(places.map(|&place| (place, Some(index))));
        }
        self.places.sort_unstable();
        let still = |index: Option<u32>| index.is_some_and(|index| moving(index).still);
        let runs = self.places.chunk_by(|&(a, x), &(b, y)| {
            a.group == b.group && a.entry + 1 == b.entry && still(x) == still(y)
        });
        for run in runs {
            let (first, index) = run[0];
            let group = self.groups[first.group as usize].as_ref().expect("held");
            self.rows.clear();
            self.rows.extend(run.iter().map(|&(place, index)| {
                index.map_or_else(AffineRows::zeroed, |index| {
                    let follower = &group.followers[place.entry as usize];
                    row(moving(index), t, group.anchor, follower)
                })
            }));
            let run = Run {
                group: TransformGroupId(first.group),
                first: first.entry,
                still: still(index),
            };
            out(run, &self.rows)?;
        }
        self.gone.clear();
        let mut at = 0;
        while let Some(&index) = self.unsettled.get(at) {
            let moving = self.followed(index);
            moving.still = false;
            if moving.previous == moving.current {
                self.unlist(index);
            } else {
                at += 1;
            }
        }
        Ok(())
    }
}

impl Moving {
    fn at(&self, t: f32) -> Pose {
        pose::blend(self.previous, self.current, self.center, t)
    }
}

fn row(moving: &Moving, t: f32, anchor: DVec3, follower: &Follower) -> AffineRows {
    let pose = moving.at(t);
    let offset = (pose.position - anchor).as_vec3();
    let body = Affine3::from_rotation_translation(pose.rotation, offset);
    AffineRows::from(body * follower.local)
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use jolt::{Activation, BodySettings, Motion, Shape, SoftBodyVertex};
    use orr::math::Quat;

    use super::*;

    const STEP: f32 = 1.0 / 60.0;
    const GROUP: TransformGroupId = TransformGroupId(3);

    fn at(row: AffineRows) -> Vec3 {
        match row == AffineRows::zeroed() {
            true => Vec3::NAN,
            false => Affine3::from(row).translation,
        }
    }

    /// The runs of a write, and where they put their transforms.
    fn write(tracks: &mut Tracks, t: f32) -> Vec<(u32, bool, Vec<Vec3>)> {
        let mut runs = Vec::new();
        tracks
            .write::<()>(t, |run, rows| {
                assert_eq!(run.group, GROUP);
                runs.push((run.first, run.still, rows.iter().copied().map(at).collect()));
                Ok(())
            })
            .unwrap();
        runs
    }

    #[test]
    fn writes_what_moved_between_the_last_two_steps() {
        let mut world = World::new();
        world.set_gravity([0.0; 3]).unwrap();
        let ball = |world: &World, y: f32| {
            let settings = BodySettings {
                linear_damping: 0.0,
                angular_damping: 0.0,
                ..BodySettings::new(
                    pose::to_jolt(DVec3::new(0.0, y.into(), 0.0)),
                    Motion::Dynamic,
                )
            };
            world
                .add_body(&Shape::sphere(0.1).unwrap(), settings)
                .unwrap()
        };
        let [a, b] = [0.0, 5.0].map(|y| ball(&world, y));
        let up = Affine3::from_translation(Vec3::Y);
        let follow = |body: &BodyId, local| Follower {
            body: body.clone(),
            local,
        };
        let anchor = DVec3::new(100.0, 0.0, 0.0);
        let mut tracks = Tracks::default();
        let still = Affine3::IDENTITY;
        let bodies = [follow(&a, still), follow(&b, still), follow(&a, up)];
        tracks.add(&world, GROUP, anchor, &bodies);
        let all = |tracks: &Tracks, t| tracks.rows(GROUP, t).map(at).collect::<Vec<_>>();
        let at = |x: f32, y: f32| Vec3::new(x - 100.0, y, 0.0);

        // Nothing moved yet.
        let start = [at(0.0, 0.0), at(0.0, 5.0), at(0.0, 1.0)];
        assert_eq!(all(&tracks, 0.5), start);
        assert_eq!(write(&mut tracks, 0.5), []);

        let step = |tracks: &mut Tracks, world: &mut World| {
            tracks.step(world, |world| world.step(STEP)).unwrap();
        };
        let moving = |x: f32| [(0, false, vec![at(x, 0.0)]), (2, false, vec![at(x, 1.0)])];
        world.set_linear_velocity(&a, [60.0, 0.0, 0.0]).unwrap();
        step(&mut tracks, &mut world);
        for t in [0.0, 0.25, 0.75] {
            assert_eq!(write(&mut tracks, t), moving(t));
        }
        assert_eq!(tracks.pose(&a, 0.5).unwrap().position.x, 0.5);
        // Two steps in a frame, which leave it between 2 and 3 m.
        step(&mut tracks, &mut world);
        step(&mut tracks, &mut world);
        assert_eq!(write(&mut tracks, 0.5), moving(2.5));

        // It stops, and gets to where it is before it is left alone.
        world.set_linear_velocity(&a, [0.0; 3]).unwrap();
        step(&mut tracks, &mut world);
        assert_eq!(write(&mut tracks, 0.0), moving(3.0));
        assert_eq!(write(&mut tracks, 0.5), []);

        // Falling asleep in the middle of a move doesn't lose the last step.
        world.set_linear_velocity(&a, [60.0, 0.0, 0.0]).unwrap();
        tracks
            .step(&mut world, |world| {
                let stepped = world.step(STEP);
                world.deactivate(&a);
                stepped
            })
            .unwrap();
        assert_eq!(write(&mut tracks, 0.5), moving(3.5));
        step(&mut tracks, &mut world);
        assert_eq!(write(&mut tracks, 0.5), moving(4.0));

        // A jump shows no motion, and doesn't blend.
        let far = pose::to_jolt(DVec3::new(50.0, 0.0, 0.0));
        let turn = Quat::IDENTITY;
        world.set_pose(&a, far, turn, Activation::Activate).unwrap();
        tracks.jump(&world, &a);
        let there = [
            (0, true, vec![at(50.0, 0.0)]),
            (2, true, vec![at(50.0, 1.0)]),
        ];
        assert_eq!(write(&mut tracks, 0.5), there);

        // Everything moves with the anchor.
        tracks.move_anchor(GROUP, anchor + DVec3::Y);
        let down = |x: f32, y: f32| at(x, y - 1.0);
        let moved = [down(50.0, 0.0), down(0.0, 5.0), down(50.0, 1.0)];
        assert_eq!(all(&tracks, 0.5), moved);

        // Another body in the place of a removed one has nothing to do with it.
        tracks.remove_body(&a);
        world.remove(&a);
        let c = ball(&world, 9.0);
        assert_eq!(c.index(), a.index());
        let hidden = write(&mut tracks, 0.5);
        assert_eq!(hidden.iter().map(|run| run.0).collect::<Vec<_>>(), [0, 2]);
        assert!(hidden.iter().all(|run| run.2[0].is_nan()));
        let still_hidden = all(&tracks, 0.5)
            .iter()
            .map(|at| at.is_nan())
            .collect::<Vec<_>>();
        assert_eq!(still_hidden, [true, false, true]);
        world.set_linear_velocity(&c, [60.0, 0.0, 0.0]).unwrap();
        step(&mut tracks, &mut world);
        assert_eq!(write(&mut tracks, 0.5), []);
        tracks.remove(GROUP);
        assert!(tracks.bodies.iter().all(Option::is_none));
    }

    #[test]
    fn follows_soft_bodies() {
        let mut world = World::new();
        let corners = [Vec3::ZERO, Vec3::X, Vec3::Z].map(|at| SoftBodyVertex::new(at, 1.0));
        let start = pose::to_jolt(DVec3::Y);
        let cloth = world.add_cloth(start, &corners, &[[0, 2, 1]]).unwrap();
        let follower = Follower {
            body: cloth,
            local: Affine3::IDENTITY,
        };
        let mut tracks = Tracks::default();
        tracks.add(&world, GROUP, DVec3::ZERO, &[follower]);
        let height = |tracks: &Tracks| tracks.rows(GROUP, 1.0).map(at).next().unwrap().y;
        let before = height(&tracks);
        tracks.step(&mut world, |world| world.step(STEP)).unwrap();
        assert!(height(&tracks) < before);
        assert_eq!(write(&mut tracks, 1.0).len(), 1);
    }

    #[test]
    fn a_blend_turns_around_the_center_of_mass() {
        let center = Vec3::X;
        let [a, b] = [0.0, PI / 2.0].map(|angle| {
            let rotation = Quat::from_rotation_z(angle);
            Pose {
                position: DVec3::Y * f64::from(angle) - (rotation * center).as_dvec3(),
                rotation,
            }
        });
        let half = pose::blend(a, b, center, 0.5);
        let at = half.position + (half.rotation * center).as_dvec3();
        assert!(at.distance(DVec3::Y * f64::from(PI / 4.0)) < 1e-6, "{at}");
    }
}
