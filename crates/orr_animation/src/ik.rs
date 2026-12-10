//! A two-bone solver and the rotation helpers limb placement needs. Everything works in one
//! space, which for a pose is model space.

use orr::math::{Quat, Vec3};

use crate::pose::PoseMut;
use crate::rig::Rig;

/// A solved two-bone chain: the rotations that take it from its pose to the solved one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoBone {
    /// Turns the root joint and everything below it, about the root joint.
    pub root: Quat,
    /// Then turns the middle joint and everything below it, about the middle joint where
    /// `root` left it.
    pub middle: Quat,
}

impl TwoBone {
    /// The rotation the end joint takes from both turns. Applying its inverse about the end
    /// joint gives the end joint back the orientation it had.
    pub fn end(&self) -> Quat {
        self.middle * self.root
    }
}

/// Solves the chain `root`, `middle`, `end` so that `end` reaches `target`, or comes as near
/// as the bone lengths allow, with the middle joint bending toward `pole`.
///
/// `pole` is a direction. Only its part across the line from `root` to `target` counts; where
/// it has none, the chain keeps the side it bends to now ([`bend_direction`]).
///
/// `soften` is the distance short of its straight reach from which the chain eases toward a
/// target instead of reaching it, so it never snaps straight; 0 for none, and no more than
/// the straight reach.
///
/// Returns `None` for a chain with a bone of no length and for a target at `root`, which
/// names no direction to reach in.
pub fn solve_two_bone(
    [root, middle, end]: [Vec3; 3],
    target: Vec3,
    pole: Vec3,
    soften: f32,
) -> Option<TwoBone> {
    let upper = middle.distance(root);
    let lower = end.distance(middle);
    let to_target = target - root;
    let wanted = to_target.length();
    if !(upper > 0.0 && lower > 0.0 && wanted > 0.0) {
        return None;
    }
    let aim = to_target / wanted;
    let straight = upper + lower;
    let soften = soften.min(straight);
    let soft_from = straight - soften;
    let eased = if soften > 0.0 && wanted > soft_from {
        soft_from + soften * (1.0 - (-(wanted - soft_from) / soften).exp())
    } else {
        wanted
    };
    let reach = eased.min(straight).max((upper - lower).abs());

    let bend = across(pole, aim)
        .or_else(|| across(bend_direction([root, middle, end])?, aim))
        .unwrap_or_else(|| aim.any_orthonormal_vector());
    let cos_root =
        ((upper * upper + reach * reach - lower * lower) / (2.0 * upper * reach)).clamp(-1.0, 1.0);
    let sin_root = (1.0 - cos_root * cos_root).sqrt();
    let new_middle = root + upper * (cos_root * aim + sin_root * bend);
    let new_end = root + aim * reach;

    let turn_root = Quat::from_rotation_arc((middle - root) / upper, (new_middle - root) / upper);
    let carried_end = root + turn_root * (end - root);
    let turn_middle = Quat::from_rotation_arc(
        (carried_end - new_middle).normalize(),
        (new_end - new_middle).normalize(),
    );
    Some(TwoBone {
        root: turn_root,
        middle: turn_middle,
    })
}

/// The sine of the angle off a line below which a direction names no side of it: its part
/// across the line is then rounding, not direction.
const ALONG: f32 = 1e-4;

/// The unit direction of the part of `v` across the unit `axis`, or `None` where `v` lies
/// along the axis.
fn across(v: Vec3, axis: Vec3) -> Option<Vec3> {
    let part = v.reject_from_normalized(axis);
    (part.length_squared() > ALONG * ALONG * v.length_squared()).then(|| part.normalize())
}

/// The side the chain `root`, `middle`, `end` bends to: the unit direction from the line
/// between its ends to its middle joint, or `None` for a chain whose joints lie on one line.
pub fn bend_direction([root, middle, end]: [Vec3; 3]) -> Option<Vec3> {
    across(middle - root, (end - root).try_normalize()?)
}

/// The shortest rotation that turns direction `from` toward direction `to`, by at most
/// `max_angle` radians. The identity when either has no length.
pub fn aim(from: Vec3, to: Vec3, max_angle: f32) -> Quat {
    match (from.try_normalize(), to.try_normalize()) {
        (Some(from), Some(to)) => {
            Quat::IDENTITY.rotate_towards(Quat::from_rotation_arc(from, to), max_angle)
        }
        _ => Quat::IDENTITY,
    }
}

impl PoseMut<'_> {
    /// Solves the chain of joints `chain` (root, middle, end) with [`solve_two_bone`] from
    /// their model-space positions and applies it: the end joint lands on `target`, a
    /// model-space point, and the joints below the chain follow. Returns the solution, or
    /// `None` with the pose unchanged where there is none.
    pub fn solve_two_bone(
        &mut self,
        rig: &Rig,
        chain: [usize; 3],
        target: Vec3,
        pole: Vec3,
        soften: f32,
    ) -> Option<TwoBone> {
        let solved = solve_two_bone(chain.map(|j| self.position(j)), target, pole, soften)?;
        self.rotate_joint(rig, chain[0], solved.root);
        self.rotate_joint(rig, chain[1], solved.middle);
        Some(solved)
    }
}

#[cfg(test)]
mod tests {
    use orr::math::Affine3;

    use super::*;
    use crate::pose::PoseArrays;
    use crate::rig::testing;

    const LEG: [Vec3; 3] = [
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.55, 0.05),
        Vec3::new(0.0, 0.1, 0.0),
    ];

    /// Where a solution puts the middle and end joints of `chain`.
    fn solved([root, middle, end]: [Vec3; 3], s: &TwoBone) -> (Vec3, Vec3) {
        let new_middle = root + s.root * (middle - root);
        (new_middle, new_middle + s.end() * (end - middle))
    }

    /// The end reaches a target in range with both bone lengths kept, and the middle joint
    /// bends to the pole's side, whichever side the chain bent to before.
    #[test]
    fn two_bone_reaches_and_bends_to_the_pole() {
        let [root, middle, end] = LEG;
        let target = Vec3::new(0.05, 0.3, 0.1);
        for pole in [Vec3::Z, Vec3::NEG_Z, Vec3::X] {
            let s = solve_two_bone(LEG, target, pole, 0.0).unwrap();
            let (new_middle, new_end) = solved(LEG, &s);
            assert!(new_end.distance(target) < 1e-5, "end at {new_end}");
            assert!((new_middle.distance(root) - middle.distance(root)).abs() < 1e-5);
            assert!((new_end.distance(new_middle) - end.distance(middle)).abs() < 1e-5);
            let off_line = (new_middle - root).reject_from(target - root);
            assert!(off_line.dot(pole) > 0.0, "bends {off_line} for pole {pole}");
        }

        // A pole along the reach names no side: the chain keeps the side it bends to.
        let s = solve_two_bone(LEG, target, target - root, 0.0).unwrap();
        let (new_middle, new_end) = solved(LEG, &s);
        assert!(new_end.distance(target) < 1e-5, "end at {new_end}");
        assert!((new_middle - root).reject_from(target - root).z > 0.0);

        let line = Vec3::new(0.3, -0.9, 0.2);
        assert_eq!(bend_direction([root, root + line, root + line * 1.7]), None);
        assert!(bend_direction(LEG).unwrap().abs_diff_eq(Vec3::Z, 1e-3));
    }

    /// A target out of reach straightens the chain toward it, and with easing a target near
    /// the straight reach is approached, not met.
    #[test]
    fn two_bone_stops_at_its_reach() {
        // Both bones of `LEG` are the root of 0.205 long: its straight reach.
        const STRAIGHT: f32 = 0.905_538_5;
        let root = LEG[0];
        // How far from the root the end lands, on the line to the target.
        let reach = |target: Vec3, soften: f32| {
            let s = solve_two_bone(LEG, target, Vec3::Z, soften).unwrap();
            let (to_end, to_target) = (solved(LEG, &s).1 - root, target - root);
            assert!(to_end.normalize().dot(to_target.normalize()) > 0.9999);
            to_end.length()
        };
        let far = Vec3::new(0.0, -2.0, 0.0);
        assert!((reach(far, 0.0) - STRAIGHT).abs() < 1e-5);

        // Eased over 0.03, a target at the straight reach is missed by 0.03 / e, and one
        // where the easing starts is met.
        let eased = reach(root + Vec3::NEG_Y * STRAIGHT, 0.03);
        assert!((eased - (STRAIGHT - 0.011_036_4)).abs() < 1e-5, "{eased}");
        let met = reach(root + Vec3::NEG_Y * (STRAIGHT - 0.03), 0.03);
        assert!((met - (STRAIGHT - 0.03)).abs() < 1e-5, "{met}");
    }

    /// Solving on a pose lands the end joint on the target, carries the joint below it
    /// along, and the inverse of the end's turn gives the end joint its orientation back.
    #[test]
    fn two_bone_applies_to_a_pose() {
        let rig = testing::rig(5, &[3]);
        let mut poses = PoseArrays::new(5, 1);
        poses.sample(&rig, 0, &[]);
        let mut pose = poses.pose_mut(0);
        pose.update_model(&rig);
        let chain = [1, 2, 3];
        let before = pose.model().to_vec();
        let upper = before[1].translation.distance(before[2].translation);
        let lower = before[2].translation.distance(before[3].translation);
        let reach = 0.5 * ((upper - lower).abs() + upper + lower);
        let target = before[1].translation + Vec3::new(0.3, -0.5, 0.2).normalize() * reach;

        let s = pose
            .solve_two_bone(&rig, chain, target, Vec3::X, 0.0)
            .unwrap();
        assert!(pose.position(3).distance(target) < 1e-5);
        assert_eq!(pose.model()[0], before[0]);
        let below = |m: &[Affine3]| m[4].translation.distance(m[3].translation);
        assert!((below(pose.model()) - below(&before)).abs() < 1e-5);

        pose.rotate_joint(&rig, 3, s.end().inverse());
        assert!(pose.position(3).distance(target) < 1e-5);
        assert!(pose.model()[3].matrix3.abs_diff_eq(before[3].matrix3, 1e-5));
        assert!(pose.model()[4].matrix3.abs_diff_eq(before[4].matrix3, 1e-5));
    }
}
