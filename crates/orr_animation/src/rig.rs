//! A rig: one skeleton and the clips that pose it.

use std::fmt;
use std::sync::Arc;

use orr::math::Vec3;
use orr::pack::AssetId;
use orr::pack::clip::{Clip, ClipEvent};
use orr::pack::skeleton::{NO_PARENT, SkeletonInfo};
use orr::scene::ClipRef;

/// A clip of a [`Rig`], from [`Rig::add_clip`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClipId(pub u32);

/// A clip to add to a [`Rig`], in the forms the rig's users need: at least one of
/// [`Self::cpu`] and [`Self::gpu`].
#[derive(Clone, Debug, Default)]
pub struct ClipSource {
    /// The decoded clip ([`orr::Renderer::decode_clip`]), for
    /// [`PoseArrays::sample`](crate::PoseArrays::sample).
    pub cpu: Option<Clip>,
    /// The resident clip, for the pose kernel of a [`SkinnedPool`](crate::SkinnedPool). It
    /// must stay resident while a pool made from the rig is recorded.
    pub gpu: Option<ClipRef>,
}

pub(crate) struct RigClip {
    pub(crate) cpu: Option<Clip>,
    pub(crate) gpu: Option<ClipRef>,
    pub(crate) duration: f32,
    /// In order of time.
    pub(crate) events: Vec<ClipEvent>,
}

/// A skeleton and the clips that pose it. Clips are only ever added, so their ids stay
/// valid.
pub struct Rig {
    pub(crate) skeleton: Arc<SkeletonInfo>,
    pub(crate) clips: Vec<RigClip>,
    /// The skeleton asset its clips were cooked for, once it has a clip.
    posed: Option<AssetId>,
    /// The joints below each joint, joint after joint.
    below: Vec<u16>,
    /// Per joint: where its run of `below` starts, then the total.
    below_first: Vec<u32>,
}

impl Rig {
    /// A rig over `skeleton` with no clips yet.
    pub fn new(skeleton: impl Into<Arc<SkeletonInfo>>) -> Self {
        let skeleton = skeleton.into();
        let parents = &skeleton.parents;
        let mut below_first = vec![0u32; parents.len() + 1];
        for k in 0..parents.len() {
            above(parents, k).for_each(|a| below_first[a + 1] += 1);
        }
        for j in 0..parents.len() {
            below_first[j + 1] += below_first[j];
        }
        let mut below = vec![0u16; below_first[parents.len()] as usize];
        let mut next = below_first.clone();
        for k in 0..parents.len() {
            for a in above(parents, k) {
                below[next[a] as usize] = k as u16;
                next[a] += 1;
            }
        }
        Self {
            skeleton,
            clips: Vec::new(),
            posed: None,
            below,
            below_first,
        }
    }

    /// The joints below `joint` in the skeleton, in joint order.
    pub(crate) fn below(&self, joint: usize) -> &[u16] {
        &self.below[self.below_first[joint] as usize..self.below_first[joint + 1] as usize]
    }

    /// The rig's skeleton: its joints' names, parents and rest pose.
    pub fn skeleton(&self) -> &SkeletonInfo {
        &self.skeleton
    }

    /// Where the rig's skeleton space stands in the space its model was cooked in. Poses
    /// are in skeleton space, whose origin lies within the rig: a point of a pose stands at
    /// that point plus this in the cooked model's space.
    pub fn origin(&self) -> Vec3 {
        self.skeleton.origin.as_vec3()
    }

    /// Joints of the skeleton, and of every pose of the rig.
    pub fn joint_count(&self) -> usize {
        self.skeleton.joint_count()
    }

    /// Adds a clip. Panics if the source holds neither form, if its two forms differ, or if
    /// it poses another joint count than the rig's or another skeleton than the rig's other
    /// clips.
    pub fn add_clip(&mut self, source: ClipSource) -> ClipId {
        let ClipSource { cpu, gpu } = source;
        let shape = |skeleton: AssetId, joints: u32, frames: u32, rate: f32, duration: f32| {
            assert_eq!(
                joints as usize,
                self.joint_count(),
                "the clip poses another joint count than the rig's"
            );
            (skeleton, frames, rate, duration)
        };
        let of_cpu = cpu.as_ref().map(|c| {
            let h = &c.header;
            let shape = shape(
                h.skeleton,
                h.joint_count,
                h.frame_count,
                h.sample_rate,
                h.duration,
            );
            (shape, &c.events[..])
        });
        let of_gpu = gpu.as_ref().map(|c| {
            let shape = shape(
                c.skeleton,
                c.joint_count,
                c.frame_count,
                c.sample_rate,
                c.duration,
            );
            (shape, &c.events[..])
        });
        let ((skeleton, _, _, duration), events) = match (of_cpu, of_gpu) {
            (Some(a), Some(b)) => {
                assert_eq!(a, b, "the clip's decoded and resident forms differ");
                a
            }
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => panic!("a clip source holds a decoded clip, a resident one or both"),
        };
        let events = events.to_vec();
        assert_eq!(
            *self.posed.get_or_insert(skeleton),
            skeleton,
            "the clip poses another skeleton than the rig's other clips"
        );
        self.clips.push(RigClip {
            cpu,
            gpu,
            duration,
            events,
        });
        ClipId(self.clips.len() as u32 - 1)
    }

    /// Seconds from the clip's first frame to its last; 0 for a one-frame clip.
    pub fn duration(&self, clip: ClipId) -> f32 {
        self.clip(clip).duration
    }

    pub(crate) fn clip(&self, clip: ClipId) -> &RigClip {
        self.clips
            .get(clip.0 as usize)
            .unwrap_or_else(|| panic!("{clip:?} is not a clip of the rig"))
    }
}

/// The joints above joint `k`, nearest first.
fn above(parents: &[u16], k: usize) -> impl Iterator<Item = usize> + '_ {
    let up = move |j: &usize| (parents[*j] != NO_PARENT).then(|| usize::from(parents[*j]));
    std::iter::successors(up(&k), up)
}

/// A joint of a piece with no joint of its name in the rig.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnmappedJoint {
    /// The joint's index in the piece's skeleton.
    pub joint: usize,
    /// The joint's name.
    pub name: String,
}

impl fmt::Display for UnmappedJoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the rig has no joint named {:?}, joint {} of the piece",
            self.name, self.joint
        )
    }
}

impl std::error::Error for UnmappedJoint {}

/// For each joint of `piece`, the joint of `rig` with its name: the remap of a piece whose
/// mesh is skinned to a skeleton of its own that names joints of the rig's.
pub fn joint_remap(rig: &SkeletonInfo, piece: &SkeletonInfo) -> Result<Vec<u16>, UnmappedJoint> {
    piece
        .names
        .iter()
        .enumerate()
        .map(|(joint, name)| {
            rig.find(name)
                .map(|j| j as u16)
                .ok_or_else(|| UnmappedJoint {
                    joint,
                    name: name.clone(),
                })
        })
        .collect()
}

/// Rigs and clips for tests.
#[cfg(test)]
pub(crate) mod testing {
    use orr::math::{Affine3, DVec3, Quat, Vec3};
    use orr::pack::AssetId;
    use orr::pack::clip::{Clip, ClipEvent, ClipHeader};
    use orr::pack::skeleton::{NO_PARENT, SkeletonInfo, Trs};

    use super::{ClipSource, Rig};

    /// A value from -1 to 1 that differs for every `n`.
    fn noise(n: u32) -> f32 {
        let h = (n ^ (n >> 15)).wrapping_mul(0x85eb_ca6b);
        let h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
        (h >> 8) as f32 / (1 << 23) as f32 - 1.0
    }

    /// A transform with every field off the identity, different for every `seed`.
    fn trs(seed: u32) -> Trs {
        let v = |k: u32| Vec3::from_array(std::array::from_fn(|i| noise(seed * 16 + k + i as u32)));
        Trs {
            rotation: Quat::from_scaled_axis(v(0) * 2.0).to_array(),
            translation: v(3).to_array(),
            scale: (Vec3::ONE + v(6) * 0.3).to_array(),
            shear: (v(9) * 0.1).to_array(),
        }
    }

    /// A chain of `joints` joints, each the child of the one before, whose rest pose and
    /// root transform are not the identity.
    fn chain(joints: usize) -> SkeletonInfo {
        SkeletonInfo {
            root: Affine3::from_scale_rotation_translation(
                Vec3::splat(0.5),
                Quat::from_rotation_x(0.3),
                Vec3::new(0.1, 0.2, 0.3),
            ),
            origin: DVec3::ZERO,
            parents: (0..joints)
                .map(|j| j.checked_sub(1).map_or(NO_PARENT, |p| p as u16))
                .collect(),
            rest: (0..joints as u32).map(|j| trs(1000 + j)).collect(),
            inverse_binds: vec![Affine3::IDENTITY; joints],
            names: (0..joints).map(|j| format!("joint{j}")).collect(),
        }
    }

    /// A rig over a chain with one decoded clip per entry of `clips`, a frame count each, at
    /// 4 frames a second.
    pub(crate) fn rig(joints: usize, clips: &[u32]) -> Rig {
        let clips: Vec<_> = clips.iter().map(|&frames| (frames, &[][..])).collect();
        rig_with_events(joints, &clips)
    }

    /// As [`rig`], each clip with its events' times and names.
    pub(crate) fn rig_with_events(joints: usize, clips: &[(u32, &[(f32, &str)])]) -> Rig {
        let mut rig = Rig::new(chain(joints));
        for (seed, &(frames, events)) in clips.iter().enumerate() {
            let clip = Clip {
                header: ClipHeader {
                    skeleton: AssetId::from_name("rig"),
                    joint_count: joints as u32,
                    frame_count: frames,
                    sample_rate: 4.0,
                    duration: (frames - 1) as f32 / 4.0,
                },
                samples: (0..frames * joints as u32)
                    .map(|i| trs((seed as u32 + 1) * 4096 + i))
                    .collect(),
                events: events
                    .iter()
                    .map(|&(time, name)| ClipEvent {
                        time,
                        name: name.into(),
                    })
                    .collect(),
            };
            rig.add_clip(ClipSource {
                cpu: Some(clip),
                gpu: None,
            });
        }
        rig
    }
}
