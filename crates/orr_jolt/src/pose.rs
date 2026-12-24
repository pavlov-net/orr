//! Poses between orr's and Jolt's math types.

use jolt::{BodyId, Real, World};
use orr::math::{DAffine3, DVec3, Quat, Vec3};
use orr::pack::physics::Pose;

/// `inner`, which is in the space at `outer`, in the space that `outer` is in.
pub(crate) fn place(outer: Pose, inner: Pose) -> Pose {
    Pose {
        position: outer.position + outer.rotation.as_dquat() * inner.position,
        rotation: (outer.rotation * inner.rotation).normalize(),
    }
}

/// `inner`, which is in the space that `outer` is in, in the space at `outer`.
pub(crate) fn from(outer: Pose, inner: Pose) -> Pose {
    let back = outer.rotation.inverse();
    Pose {
        position: back.as_dquat() * (inner.position - outer.position),
        rotation: (back * inner.rotation).normalize(),
    }
}

/// The world from the space at `pose`.
pub(crate) fn to_affine(pose: Pose) -> DAffine3 {
    DAffine3::from_rotation_translation(pose.rotation.as_dquat(), pose.position)
}

/// `at`, which is in the space at `pose`, in the world.
pub(crate) fn to_world(pose: Pose, at: Vec3) -> DVec3 {
    pose.position + (pose.rotation * at).as_dvec3()
}

/// `at`, which is in the world, in the space at `pose`.
pub(crate) fn to_local(pose: Pose, at: DVec3) -> Vec3 {
    pose.rotation.inverse() * (at - pose.position).as_vec3()
}

pub(crate) fn from_jolt(position: jolt::Position) -> DVec3 {
    DVec3::from_array(<[Real; 3]>::from(position).map(f64::from))
}

pub(crate) fn to_jolt(position: DVec3) -> [Real; 3] {
    position.to_array().map(|x| x as Real)
}

/// Where `world` has `body`.
pub(crate) fn of(world: &World, body: &BodyId) -> Pose {
    let (position, rotation) = world.pose(body);
    Pose {
        position: from_jolt(position),
        rotation,
    }
}

/// Where `world` will have `body` in `seconds` if nothing stops it.
pub(crate) fn ahead(world: &World, body: &BodyId, seconds: f32) -> Pose {
    let pose = of(world, body);
    let center = from_jolt(world.center_of_mass_position(body));
    let turn = Quat::from_scaled_axis(world.angular_velocity(body) * seconds);
    let way = world.linear_velocity(body) * seconds;
    let origin = turn * (pose.position - center).as_vec3();
    Pose {
        position: center + (way + origin).as_dvec3(),
        rotation: (turn * pose.rotation).normalize(),
    }
}

/// The pose `t` of the way from `a` to `b`, for a body whose center of mass is `center` in its own
/// space. A free body turns around that point, so its origin moves on a curve.
pub(crate) fn blend(a: Pose, b: Pose, center: Vec3, t: f32) -> Pose {
    if a == b {
        return a;
    }
    let [from, to] = [a, b].map(|pose| to_world(pose, center));
    let rotation = a.rotation.slerp(b.rotation, t);
    Pose {
        position: from.lerp(to, f64::from(t)) - (rotation * center).as_dvec3(),
        rotation,
    }
}
