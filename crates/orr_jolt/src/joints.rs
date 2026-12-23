//! Cooked joints as Jolt's, and those that break.

use std::f32::consts::{PI, TAU};

use jolt::{
    BodyId, GroupFilter, Joint, JointAxis, JointFrame, JointId, JointLimits, JointTarget, Motor,
    MotorMode, Spring, SwingShape, World,
};
use orr::math::{Quat, Vec3};
use orr::pack::physics::{Axis, Drive, JointKind, Limit, Pose};
use rustc_hash::FxHashMap;

use crate::asset::Pair;
use crate::pose;

const AXES: [JointAxis; 6] = [
    JointAxis::TranslationX,
    JointAxis::TranslationY,
    JointAxis::TranslationZ,
    JointAxis::RotationX,
    JointAxis::RotationY,
    JointAxis::RotationZ,
];

/// Holds a frame of the second body to one of the first. Both are in the space of their body. Jolt
/// can't limit axes and the distance with one joint, so that takes two. Motors have their targets
/// but are off until [`set_strength`].
pub(crate) fn connect(
    world: &mut World,
    bodies: [&BodyId; 2],
    frames: [Pose; 2],
    kind: &JointKind,
) -> Result<Vec<JointId>, jolt::Error> {
    let origin = [0.0; 3];
    let mut add = |joint| {
        let frames = frames.map(|Pose { position, rotation }| {
            JointFrame::new(pose::to_jolt(position), rotation.normalize())
        });
        world.add_joint_with_frames(bodies[0], Some(bodies[1]), frames, joint)
    };
    let rope = |limit: Limit| {
        let JointLimits { min, max } = limits(limit);
        Joint::distance(origin, origin, min.max(0.0), max)
    };
    Ok(vec![match *kind {
        JointKind::Fixed => add(Joint::Fixed)?,
        // Jolt's hinges and sliders need room to move.
        JointKind::Revolute { limit, .. } if limit.low == limit.high => add(held(3, limit.low))?,
        JointKind::Prismatic { limit, .. } if limit.low == limit.high => add(held(0, limit.low))?,
        JointKind::Revolute { limit, drive } => {
            let JointLimits { min, max } = angles(limit);
            let hinge = add(Joint::hinge(origin, Vec3::X, min, max))?;
            aim_axis(world, &hinge, drive)?;
            hinge
        }
        JointKind::Prismatic { limit, drive } => {
            let JointLimits { min, max } = limits(limit);
            let slider = add(Joint::slider(Vec3::X, min, max))?;
            aim_axis(world, &slider, drive)?;
            slider
        }
        JointKind::Spherical { cone } if cone == [f32::INFINITY; 2] => add(Joint::point(origin))?,
        JointKind::Spherical { cone: [y, z] } => {
            // The x axis swings toward y around z, and toward z around y.
            let swing = |most: f32| JointLimits::new(-most.min(PI), most.min(PI));
            let mut limits = [JointLimits::FIXED; 6];
            limits[3..].copy_from_slice(&[JointLimits::FREE, swing(z), swing(y)]);
            add(six_axis(limits, SwingShape::Cone))?
        }
        JointKind::Distance { limit } => add(rope(limit))?,
        JointKind::SixAxis {
            linear: [x, y, z],
            angular: [about_x, about_y, about_z],
            distance,
        } => {
            let axes = [x, y, z, about_x, about_y, about_z];
            let limits = std::array::from_fn(|i| match axes[i].limit {
                slide if i < 3 => limits(slide),
                turn => angles(turn),
            });
            let mut joints = vec![add(six_axis(limits, SwingShape::Pyramid))?];
            if distance != Limit::FREE {
                joints.push(add(rope(distance))?);
            }
            aim_axes(world, &joints[0], &axes)?;
            return Ok(joints);
        }
    }])
}

fn limits(limit: Limit) -> JointLimits {
    JointLimits::new(finite(limit.low), finite(limit.high))
}

/// Jolt knows an angle up to whole turns, so one with a single end also stops half a turn from
/// where the frames meet.
fn angles(limit: Limit) -> JointLimits {
    let Limit { low, high } = limit;
    match (low.is_finite(), high.is_finite()) {
        (false, true) => JointLimits::new(high.min(0.0) - PI, high),
        (true, false) => JointLimits::new(low, low.max(0.0) + PI),
        _ => limits(limit),
    }
}

fn finite(value: f32) -> f32 {
    value.clamp(-f32::MAX, f32::MAX)
}

/// A joint along and around the axes of the frames. Jolt's stops at half a turn to each side, unless
/// it turns freely.
fn six_axis(mut limits: [JointLimits; 6], swing: SwingShape) -> Joint {
    for JointLimits { min, max } in &mut limits[3..] {
        if *max - *min < TAU {
            let turns = f32::midpoint(*min, *max) / TAU;
            let whole = turns.round() * TAU;
            *min = (*min - whole).max(-PI);
            *max = (*max - whole).min(PI);
        }
    }
    Joint::SixDof {
        anchor: [0.0; 3].into(),
        x_axis: Vec3::X,
        y_axis: Vec3::Y,
        limits,
        swing,
    }
}

/// A joint that holds one axis at `value`, and the others at zero.
fn held(axis: usize, value: f32) -> Joint {
    let mut limits = [JointLimits::FIXED; 6];
    limits[axis] = JointLimits::new(value, value);
    six_axis(limits, SwingShape::Pyramid)
}

fn aim_axis(world: &mut World, id: &JointId, drive: Option<Drive>) -> Result<(), jolt::Error> {
    let Some(drive) = drive else { return Ok(()) };
    let position = finite(drive.target_position);
    world.set_joint_target(id, JointTarget::Position(position))?;
    let velocity = finite(drive.target_velocity);
    world.set_joint_target(id, JointTarget::Velocity(velocity))
}

fn aim_axes(world: &mut World, id: &JointId, axes: &[Axis; 6]) -> Result<(), jolt::Error> {
    let targets = |of: fn(&Drive) -> f32| {
        let [x, y, z, about @ ..] = axes.map(|axis| axis.drive.map_or(0.0, |d| finite(of(&d))));
        (Vec3::new(x, y, z), about)
    };
    let (position, [x, y, z]) = targets(|drive| drive.target_position);
    let (velocity, spin) = targets(|drive| drive.target_velocity);
    // How Jolt takes a turn apart: a twist around x, then a swing.
    let rotation = Quat::from_scaled_axis(Vec3::new(0.0, y, z)) * Quat::from_rotation_x(x);
    for target in [
        JointTarget::Translation(position),
        JointTarget::LinearVelocity(velocity),
        JointTarget::Rotation(rotation.normalize()),
        JointTarget::AngularVelocity(spin.into()),
    ] {
        world.set_joint_target(id, target)?;
    }
    Ok(())
}

/// Has the motors of a joint of this kind pull its second frame to `at`, which is in the
/// space of the first.
pub(crate) fn aim(
    world: &mut World,
    id: &JointId,
    kind: &JointKind,
    at: Pose,
) -> Result<(), jolt::Error> {
    let position = at.position.as_vec3();
    let mut target = |target| world.set_joint_target(id, target);
    match kind {
        JointKind::Revolute { limit, .. } => {
            let angle = 2.0 * at.rotation.x.atan2(at.rotation.w);
            // The turn that its limits allow, or the nearest to that.
            let turns = [0.0, TAU, -TAU].map(|turn| angle + turn);
            let beyond = |at: f32| (limit.low - at).max(at - limit.high).max(0.0);
            let nearest = |a: &f32, b: &f32| {
                let by_limit = beyond(*a).total_cmp(&beyond(*b));
                by_limit.then(a.abs().total_cmp(&b.abs()))
            };
            let angle = turns.into_iter().min_by(nearest).expect("three turns");
            target(JointTarget::Position(angle))
        }
        JointKind::Prismatic { .. } => target(JointTarget::Position(position.x)),
        _ => {
            target(JointTarget::Translation(position))?;
            target(JointTarget::Rotation(at.rotation))
        }
    }
}

/// Has the motors of a joint of this kind pull `strength` times as hard as the source says.
pub(crate) fn set_strength(
    world: &mut World,
    id: &JointId,
    kind: &JointKind,
    strength: f32,
) -> Result<(), jolt::Error> {
    motors(kind).try_for_each(|(axis, drive)| motor(world, id, axis, &drive, strength))
}

/// The axes of a joint of this kind that have motors.
pub(crate) fn motors(kind: &JointKind) -> impl Iterator<Item = (JointAxis, Drive)> {
    let (axes, of) = match *kind {
        JointKind::Revolute { limit, drive } | JointKind::Prismatic { limit, drive } => {
            let mut axes = [Axis::FREE; 6];
            axes[0] = Axis { limit, drive };
            (axes, [JointAxis::Main; 6])
        }
        JointKind::SixAxis {
            linear: [x, y, z],
            angular: [about_x, about_y, about_z],
            ..
        } => ([x, y, z, about_x, about_y, about_z], AXES),
        _ => ([Axis::FREE; 6], AXES),
    };
    let moving = of.into_iter().zip(axes);
    let moving = moving.filter(|(_, axis)| axis.limit.low < axis.limit.high);
    moving.filter_map(|(of, axis)| Some((of, axis.drive?)))
}

/// Jolt's springs pull with the formula of [`Drive`].
fn motor(
    world: &mut World,
    id: &JointId,
    axis: JointAxis,
    drive: &Drive,
    strength: f32,
) -> Result<(), jolt::Error> {
    let mode = match strength {
        0.0 => MotorMode::Off,
        _ => MotorMode::PositionAndVelocity,
    };
    let [stiffness, damping, most] =
        [drive.stiffness, drive.damping, drive.max_force].map(|of| finite(finite(of) * strength));
    let motor = Motor {
        spring: match drive.acceleration {
            true => Spring::Acceleration { stiffness, damping },
            false => Spring::Stiffness { stiffness, damping },
        },
        min_force: -most,
        max_force: most,
    };
    world.set_joint_motor(id, axis, mode, motor)
}

/// A joint that breaks when it holds more than its limits.
pub(crate) struct Breakable {
    /// What [`connect`] made of it.
    pub joints: Vec<JointId>,
    pub force: f32,
    pub torque: f32,
    /// The members of `filter` that pass through each other while it holds.
    pub apart: Vec<Pair>,
    /// Not there if everything collides.
    pub filter: Option<GroupFilter>,
    pub broken: bool,
}

/// All of a world's, by their first Jolt joint.
#[derive(Default)]
pub(crate) struct Breakables {
    joints: FxHashMap<JointId, Breakable>,
    /// Those that broke since the last [`Self::clear_broken`].
    broken: Vec<JointId>,
}

impl Breakables {
    pub(crate) fn add(&mut self, joint: Breakable) {
        self.joints.insert(joint.joints[0].clone(), joint);
    }

    pub(crate) fn remove(&mut self, id: &JointId) {
        self.joints.remove(id);
    }

    pub(crate) fn clear_broken(&mut self) {
        self.broken.clear();
    }

    pub(crate) fn broken(&self) -> &[JointId] {
        &self.broken
    }

    /// Those that hold an awake body and match `wanted`. Repeats one that holds two.
    fn awake(&self, world: &World, wanted: impl Fn(&Breakable) -> bool) -> Vec<JointId> {
        if self.joints.is_empty() {
            return Vec::new();
        }
        let joints = world
            .active_bodies()
            .flat_map(|body| world.body_joints(body));
        joints
            .filter(|&id| self.joints.get(id).is_some_and(&wanted))
            .cloned()
            .collect()
    }

    /// Finds the joints that the app enabled or disabled, which restoring a state does too. Both
    /// wake the bodies.
    pub(crate) fn follow_app(&mut self, world: &mut World) {
        let changed = self.awake(world, |joint| {
            world.joint_enabled(&joint.joints[0]) == Some(joint.broken)
        });
        for id in changed {
            let broken = world.joint_enabled(&id) == Some(false);
            self.set_broken(world, &id, broken);
        }
    }

    /// Breaks the joints that held too much in the last step, which took `seconds`.
    pub(crate) fn step(&mut self, world: &mut World, seconds: f32) {
        let too_much = self.awake(world, |joint| {
            let mut held = joint.joints.iter().filter_map(|id| world.joint_impulse(id));
            let (force, torque) = (joint.force * seconds, joint.torque * seconds);
            !joint.broken && held.any(|held| held.linear > force || held.angular > torque)
        });
        for id in too_much {
            if self.set_broken(world, &id, true) {
                self.broken.push(id);
            }
        }
    }

    /// Returns false if it was already.
    fn set_broken(&mut self, world: &mut World, id: &JointId, broken: bool) -> bool {
        let joint = self.joints.get_mut(id).expect("a joint that breaks");
        if joint.broken == broken {
            return false;
        }
        joint.broken = broken;
        for id in &joint.joints {
            world.set_joint_enabled(id, !broken);
        }
        let joint = &self.joints[id];
        let Some(filter) = &joint.filter else {
            return true;
        };
        // Another joint can still hold the same pieces.
        let (body, other) = world.joint_bodies(id).expect("a joint of the world");
        let others: Vec<_> = std::iter::once(body)
            .chain(other)
            .flat_map(|body| world.body_joints(body))
            .filter_map(|other| self.joints.get(other).filter(|other| !other.broken))
            .collect();
        for pair in &joint.apart {
            let held = others.iter().any(|other| other.apart.contains(pair));
            let set = filter.set_collides(pair.0, pair.1, !held);
            set.expect("the filter lists the pairs of joints that break");
        }
        true
    }
}
