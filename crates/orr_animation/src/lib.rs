//! Skeletal animation playback on orr: clips, crossfades, IK, pose pools and the GPU pose kernel.
//!
//! `orr` cooks skeletons and clips and skins meshes from a palette of joint matrices. This crate
//! plays clips and fills those palettes. It never chooses a clip: your application decides what
//! plays, and `orr_animation` advances time, blends, solves IK and writes joint palettes.
//!
//! # Core types
//!
//! - [`Rig`] pairs a cooked skeleton ([`Rig::new`]) with the clips registered via
//!   [`Rig::add_clip`] ([`ClipId`], [`ClipSource`] holding a CPU clip, a resident GPU clip, or
//!   both).
//! - [`Playback`] tracks one playing clip; [`Animator`] manages a character's active clip and
//!   crossfades, outputting a blend of [`Sample`]s and the clips' events it passed
//!   ([`PassedEvent`]).
//! - On the CPU, [`PoseArrays::sample`] evaluates a blend into local joint transforms and
//!   [`PoseMut`] converts to model space, where [`solve_two_bone`] ([`TwoBone`]) and [`aim`]
//!   solve limb IK.
//! - [`SkinnedPool`] (configured via [`PoolDesc`], [`PieceDesc`] and [`PoseKernels`]) owns all
//!   skinned instances of one rig in a scene as stable [`SlotId`]s, each made of one or more
//!   skinned meshes. Each frame a slot can be posed on the GPU from a blend
//!   ([`SkinnedPool::pose_gpu`]) or from a CPU-computed pose ([`SkinnedPool::pose_cpu`]), and
//!   may switch between them on any frame.
//! - [`JointReads`] reads joints of a pool's characters back to the CPU, however they were posed.
//!
//! # Frame order
//!
//! 1. Advance your [`Animator`]s and update poses/transforms for any slots that changed.
//! 2. Call [`SkinnedPool::write`] for each pool with the scene's [`orr::SceneWriter`] before
//!    [`orr::Frame::update_scenes`].
//! 3. Call [`SkinnedPool::record`] for each pool inside the scene's compute callback in
//!    [`orr::Frame::update_scenes`], which `orr` follows with mesh skinning, and then
//!    [`JointReads::record`] for the joints to read back.

mod animator;
mod blend;
mod ik;
mod joints;
mod playback;
mod pool;
mod pose;
mod rig;
mod slots;

/// Generated kernel modules and the Rust types of the crate's Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

pub use animator::{Animator, PassedEvent};
pub use blend::Sample;
pub use ik::{TwoBone, aim, bend_direction, solve_two_bone};
pub use joints::{JointFrame, JointPose, JointReads};
pub use playback::Playback;
pub use pool::{MAX_SLOTS, PieceDesc, PoolDesc, PoseKernels, SkinnedPool};
pub use pose::{PoseArrays, PoseMut};
pub use rig::{ClipId, ClipSource, Rig, UnmappedJoint, joint_remap};
pub use slots::SlotId;
