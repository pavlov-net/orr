//! Poses between orr's and Jolt's math types.

use jolt::{BodyId, Real, World};
use orr::math::{DVec3, Vec3};
use orr::pack::physics::Pose;

/// `inner`, which is in the space at `outer`, in the space that `outer` is in.
pub(crate) fn place(outer: Pose, inner: Pose) -> Pose {
    Pose {
        position: outer.position + outer.rotation.as_dquat() * inner.position,
        rotation: (outer.rotation * inner.rotation).normalize(),
    }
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

/// The pose `t` of the way from `a` to `b`, for a body whose center of mass is `center` in its own
/// space. A free body turns around that point, so its origin moves on a curve.
pub(crate) fn blend(a: Pose, b: Pose, center: Vec3, t: f32) -> Pose {
    if a == b {
        return a;
    }
    let at = |pose: Pose| pose.position + (pose.rotation * center).as_dvec3();
    let rotation = a.rotation.slerp(b.rotation, t);
    Pose {
        position: at(a).lerp(at(b), f64::from(t)) - (rotation * center).as_dvec3(),
        rotation,
    }
}
