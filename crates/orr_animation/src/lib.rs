//! Skeletal animation playback on orr: clips, crossfades, pose pools and the pose kernel.
//!
//! orr cooks skeletons and clips and skins meshes from a palette of joint matrices. This
//! crate plays the clips and fills the palettes. It never chooses a clip: the caller decides
//! what plays, and the crate moves time, blends, solves and writes.
//!
//! - A [`Rig`] is a skeleton with the clips that pose it.
//! - A [`Playback`] is one clip playing. An [`Animator`] is the playback state of one
//!   character: the clip it plays and the crossfades to it, which it lists as a blend of
//!   [`Sample`]s.
//! - On the CPU, [`PoseArrays::sample`] evaluates a blend into one of its poses, and
//!   [`PoseMut`] takes it to model space, where [`solve_two_bone`] and the other helpers
//!   place limbs.
//! - A [`SkinnedPool`] owns the skinned copies of one rig in a scene: slots with stable
//!   ids, each a character made of one or more skinned meshes. Each frame a slot is posed
//!   from a blend the pose kernel samples on the GPU ([`SkinnedPool::pose_gpu`]), or from a
//!   pose computed on the CPU ([`SkinnedPool::pose_cpu`]), and may change from one to the
//!   other at any frame.
//!
//! A frame with pools runs in this order:
//!
//! 1. The caller advances its animators, and poses and places the slots that changed.
//! 2. [`SkinnedPool::write`] for each pool, with the scene's writer, before
//!    [`orr::Frame::update_scenes`].
//! 3. [`SkinnedPool::record`] for each pool in the scene's turn of
//!    [`orr::Frame::update_scenes`], which orr follows with skinning.

mod animator;
mod blend;
mod ik;
mod playback;
mod pool;
mod pose;
mod rig;
mod slots;

/// Generated kernel modules and the Rust types of the crate's Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

pub use animator::Animator;
pub use blend::Sample;
pub use ik::{TwoBone, aim, bend_direction, solve_two_bone};
pub use playback::Playback;
pub use pool::{MAX_SLOTS, PieceDesc, PoolDesc, PoseKernels, SkinnedPool};
pub use pose::{PoseArrays, PoseMut};
pub use rig::{ClipId, ClipSource, Rig, UnmappedJoint, joint_remap};
pub use slots::{PoolCounts, SlotId};
