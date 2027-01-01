//! Joints of a skinned pool's poses, read back for the CPU.

use orr::gpu::{Allocation, Device, Hazards, MemoryKind, Stages};
use orr::math::{Affine3, DVec3, Mat3};
use orr::pack::AffineRows;
use orr::{Result, scene::SceneCompute};

use crate::pool::{PoseKernels, SkinnedPool};
use crate::shaders::joints::{JointGpu, Root};
use crate::slots::SlotId;

/// One joint of a slot as a frame showed it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointPose {
    /// The slot.
    pub slot: SlotId,
    /// The joint's index in the rig's skeleton.
    pub joint: usize,
    /// The joint's model-space transform, as [`PoseMut::model`](crate::PoseMut::model) holds
    /// them.
    pub model: Affine3,
    /// Where the joint's origin stood in the world, with the slot where that frame placed it.
    pub position: DVec3,
}

/// The joints read from one frame.
#[derive(Clone, Debug)]
pub struct JointFrame {
    /// The frame that showed them.
    pub frame: u64,
    /// In the order they were asked for.
    pub joints: Vec<JointPose>,
}

/// A joint asked for, and what takes its slot's pose to the world ([`SkinnedPool::shown_at`]).
struct Asked {
    slot: SlotId,
    joint: usize,
    position: DVec3,
    linear: Mat3,
}

struct Pending {
    frame: u64,
    asked: Vec<Asked>,
    read: Allocation<JointGpu>,
}

/// Reads joints of the characters in [`SkinnedPool`]s back to the CPU, whichever way they were
/// posed: for dust under a foot or a label over a head.
///
/// The reads are recorded into a frame and can be taken once it completes, so they are a few
/// frames old by then. [`JointPose::model`] with the slot's transform of now follows a character
/// that moves fast. Where the joint must be exact in the frame it is used, pose the character on
/// the CPU ([`PoseArrays`](crate::PoseArrays)).
#[derive(Default)]
pub struct JointReads {
    /// Oldest first.
    pending: Vec<Pending>,
    free: Vec<Allocation<JointGpu>>,
}

impl JointReads {
    /// Reads of nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the read of `joints`, slots of `pool` with joints of its rig, into frame `frame`
    /// ([`orr::Frame::id`]), after the frame's [`SkinnedPool::record`] of the pool. A slot not
    /// yet posed and placed is left out. Several pools may record into one frame, and each gives
    /// a [`JointFrame`] of its own.
    ///
    /// Panics for a joint the rig doesn't have.
    pub fn record(
        &mut self,
        device: &Device,
        c: &mut SceneCompute<'_, '_>,
        pool: &SkinnedPool,
        kernels: &PoseKernels,
        frame: u64,
        joints: &[(SlotId, usize)],
    ) -> Result<()> {
        let asked: Vec<Asked> = joints
            .iter()
            .filter_map(|&(slot, joint)| {
                let (position, linear) = pool.shown_at(slot)?;
                Some(Asked {
                    slot,
                    joint,
                    position,
                    linear,
                })
            })
            .collect();
        if asked.is_empty() {
            return Ok(());
        }
        let count = asked.len() as u64;
        let entries: Vec<u32> = asked
            .iter()
            .map(|a| pool.model_entry(a.slot, a.joint))
            .collect();
        let fits = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, a)| a.len() >= count);
        let read = match fits.min_by_key(|(_, a)| a.len()) {
            Some((i, _)) => self.free.swap_remove(i),
            None => {
                let room = count.next_power_of_two();
                device.gpu_malloc::<JointGpu>(MemoryKind::Readback, room, "joint reads")?
            }
        };
        let root = c.put_root(&Root {
            model: pool.model().cast(),
            joints: c.put_slice(&entries)?,
            read: read.gpu(),
            frame,
            count: count as u32,
            _pad0: 0,
            _pad1: 0,
        })?;
        let groups = [(count as u32).div_ceil(64), 1, 1];
        c.cmd.dispatch(c.pipeline(kernels.joints), root, groups);
        // The next frame's poses overwrite what this reads.
        let after = Stages::HOST | Stages::TRANSFER | Stages::COMPUTE;
        c.cmd.barrier(Stages::COMPUTE, after, Hazards::empty());
        self.pending.push(Pending { frame, asked, read });
        Ok(())
    }

    /// Takes the reads of frames at or before `completed` ([`orr::Frame::completed`]), oldest
    /// first. A frame that failed after it was recorded gives none.
    pub fn take(&mut self, completed: u64) -> Vec<JointFrame> {
        let mut done = Vec::new();
        for p in self.pending.extract_if(.., |p| p.frame <= completed) {
            let read = &p.read.as_slice().expect("readback is mapped")[..p.asked.len()];
            if read.iter().all(|j| j.frame == p.frame) {
                let joints = p.asked.iter().zip(read).map(|(a, j)| {
                    let model = Affine3::from(AffineRows { rows: j.rows });
                    JointPose {
                        slot: a.slot,
                        joint: a.joint,
                        model,
                        position: a.position + (a.linear * model.translation).as_dvec3(),
                    }
                });
                done.push(JointFrame {
                    frame: p.frame,
                    joints: joints.collect(),
                });
            }
            self.free.push(p.read);
        }
        done
    }
}
