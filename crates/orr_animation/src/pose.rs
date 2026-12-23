//! Pose arrays: the joint transforms of many poses of one rig, back to back.

use orr::math::{Affine3, Quat, Vec3};
use orr::pack::skeleton::Trs;

use crate::rig::Rig;

/// The joint transforms of a number of poses of one rig.
///
/// The poses lie back to back in two arrays, so a pass over one pose, or over all of them,
/// reads memory in order: each joint's transform relative to its parent, as the cooked clips
/// hold them, and each joint's model-space transform. The model-space transforms follow the
/// local ones only when [`PoseMut::update_model`] is called, and the edits [`PoseMut`] makes
/// in model space leave the local ones as they were.
pub struct PoseArrays {
    joints: usize,
    poses: usize,
    local: Vec<Trs>,
    model: Vec<Affine3>,
    /// One pose of working room for sampling.
    scratch: Vec<Trs>,
}

impl PoseArrays {
    /// `poses` poses of `joints` joints, every transform the identity.
    pub fn new(joints: usize, poses: usize) -> Self {
        Self {
            joints,
            poses,
            local: vec![Trs::IDENTITY; joints * poses],
            model: vec![Affine3::IDENTITY; joints * poses],
            scratch: vec![Trs::IDENTITY; joints],
        }
    }

    /// Joints of each pose.
    pub fn joint_count(&self) -> usize {
        self.joints
    }

    /// The local transforms of pose `i` and a pose of working room.
    pub(crate) fn sampling(&mut self, i: usize) -> (&mut [Trs], &mut [Trs]) {
        assert!(i < self.poses, "pose {i} of {}", self.poses);
        let local = &mut self.local[i * self.joints..][..self.joints];
        (local, &mut self.scratch)
    }

    /// Pose `i`, to take to model space and edit.
    pub fn pose_mut(&mut self, i: usize) -> PoseMut<'_> {
        assert!(i < self.poses, "pose {i} of {}", self.poses);
        let joints = i * self.joints..(i + 1) * self.joints;
        PoseMut {
            local: &self.local[joints.clone()],
            model: &mut self.model[joints],
        }
    }
}

/// One pose of a [`PoseArrays`].
///
/// A pose is sampled into its local transforms ([`PoseArrays::sample`]), taken to model
/// space ([`Self::update_model`]) and then edited there by solvers and placement code. Model
/// space is the space of the rig's meshes, before the transform that places a copy in the
/// world.
pub struct PoseMut<'a> {
    local: &'a [Trs],
    model: &'a mut [Affine3],
}

impl PoseMut<'_> {
    /// Recomputes every model-space transform from the local ones, which discards the edits
    /// made in model space.
    pub fn update_model(&mut self, rig: &Rig) {
        rig.skeleton().model_pose(self.local, self.model);
    }

    /// The model-space transform of every joint: what a
    /// [`SkinnedPool`](crate::SkinnedPool) takes for a copy posed on the CPU.
    pub fn model(&self) -> &[Affine3] {
        self.model
    }

    /// Every joint's transform relative to its parent, as the last sample left it, and every
    /// model-space transform to write. For poses that come from elsewhere, such as from the bodies
    /// of a ragdoll.
    pub fn local_and_model_mut(&mut self) -> (&[Trs], &mut [Affine3]) {
        (self.local, self.model)
    }

    /// Joint `j`'s origin in model space.
    pub fn position(&self, j: usize) -> Vec3 {
        self.model[j].translation
    }

    /// Applies `by`, a model-space transform, to `joint` and every joint below it.
    pub fn transform_subtree(&mut self, rig: &Rig, joint: usize, by: &Affine3) {
        assert_eq!(
            self.model.len(),
            rig.joint_count(),
            "the pose is for another joint count than the rig's"
        );
        self.model[joint] = *by * self.model[joint];
        for &below in rig.below(joint) {
            let m = &mut self.model[usize::from(below)];
            *m = *by * *m;
        }
    }

    /// Turns `joint` and the joints below it by `rotation`, a model-space rotation, about the
    /// joint's origin.
    pub fn rotate_joint(&mut self, rig: &Rig, joint: usize, rotation: Quat) {
        let pivot = self.position(joint);
        let by = Affine3::from_rotation_translation(rotation, pivot - rotation * pivot);
        self.transform_subtree(rig, joint, &by);
    }

    /// Moves `joint` and the joints below it by `offset` in model space.
    pub fn translate_joint(&mut self, rig: &Rig, joint: usize, offset: Vec3) {
        self.transform_subtree(rig, joint, &Affine3::from_translation(offset));
    }
}
