//! Blends of clip samples: the list a pose is made from and its evaluation on the CPU, which
//! `pose.slang` repeats on the GPU.

use orr::orr_pack::clip::Clip;

use crate::pose::PoseArrays;
use crate::rig::{ClipId, Rig};
use crate::shaders::pose::SampleGpu;

/// One clip at one time in a blend.
///
/// A blend is a list of samples, oldest first. The first is a whole pose, and each later one
/// fades in over the pose so far by its weight: a crossfade, or a crossfade started during
/// another. An empty blend is the rig's rest pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// The clip sampled.
    pub clip: ClipId,
    /// Seconds into the clip; times outside it take its nearest end.
    pub time: f32,
    /// How far the clip has faded in over the samples before it, 0 to 1. Not read on the
    /// first sample.
    pub weight: f32,
}

impl Sample {
    /// The sample as `pose.slang` reads it.
    pub(crate) fn gpu(&self) -> SampleGpu {
        SampleGpu {
            clip: self.clip.0,
            time: self.time,
            weight: self.weight,
            _pad: 0,
        }
    }
}

impl PoseArrays {
    /// Evaluates a blend of `rig`'s clips into the local transforms of pose `i`, with orr's
    /// reference sampler. Call [`PoseMut::update_model`](crate::PoseMut::update_model) for
    /// its model-space transforms.
    ///
    /// Panics if the blend names a clip the rig holds no decoded form of, or the poses are
    /// for another joint count than the rig's.
    pub fn sample(&mut self, rig: &Rig, i: usize, samples: &[Sample]) {
        let rest = &rig.skeleton.rest;
        assert_eq!(
            self.joint_count(),
            rest.len(),
            "the poses are for another joint count than the rig's"
        );
        let decoded = |s: &Sample| -> &Clip {
            let clip = rig.clip(s.clip).cpu.as_ref();
            clip.unwrap_or_else(|| panic!("{:?} has no decoded form", s.clip))
        };
        let (locals, over) = self.sampling(i);
        let Some((first, fades)) = samples.split_first() else {
            locals.copy_from_slice(rest);
            return;
        };
        decoded(first).sample(first.time, locals);
        for s in fades {
            decoded(s).sample(s.time, over);
            for (under, over) in locals.iter_mut().zip(&*over) {
                *under = under.interpolate(over, s.weight);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use orr::orr_pack::skeleton::Trs;

    use super::*;
    use crate::animator::Animator;
    use crate::playback::Playback;
    use crate::rig::testing;

    const JOINTS: usize = 4;

    /// orr's sampler at `t` seconds into clip `clip` of the rig.
    fn reference(rig: &Rig, clip: ClipId, t: f32) -> Vec<Trs> {
        let mut out = vec![Trs::IDENTITY; JOINTS];
        let clip = rig.clip(clip).cpu.as_ref().unwrap();
        clip.sample(t, &mut out);
        out
    }

    /// A clip started during a crossfade fades in over the fade in progress, a finished
    /// fade leaves its clip alone, and an animator that plays nothing gives the rest pose.
    #[test]
    fn crossfades_nest() {
        let rig = testing::rig(JOINTS, &[9, 9, 9]);
        let [a, b, c] = [0, 1, 2].map(ClipId);
        let mut poses = PoseArrays::new(JOINTS, 1);
        let mut animator = Animator::new();
        let mut samples = Vec::new();
        animator.samples(&mut samples);
        poses.sample(&rig, 0, &samples);
        assert_eq!(poses.sampling(0).0, &rig.skeleton().rest[..]);

        animator.play(Playback::looping(a), 0.0);
        animator.advance(&rig, 0.5);
        animator.play(Playback::looping(b), 0.5);
        animator.advance(&rig, 0.25);
        animator.play(Playback::looping(c), 0.5);
        animator.advance(&rig, 0.125);
        animator.samples(&mut samples);
        let sample = |clip, time, weight| Sample { clip, time, weight };
        let expected = [
            sample(a, 0.875, 1.0),
            sample(b, 0.375, 0.75),
            sample(c, 0.125, 0.25),
        ];
        assert_eq!(samples, expected);

        // Three quarters of b over a, then a quarter of c over both, leave each clip this
        // share of a translation.
        poses.sample(&rig, 0, &samples);
        let shares = [
            (reference(&rig, a, 0.875), 0.1875),
            (reference(&rig, b, 0.375), 0.5625),
            (reference(&rig, c, 0.125), 0.25),
        ];
        for (j, blended) in poses.sampling(0).0.iter().enumerate() {
            for axis in 0..3 {
                let expected: f32 = shares
                    .iter()
                    .map(|(pose, share)| pose[j].translation[axis] * share)
                    .sum();
                let got = blended.translation[axis];
                assert!((got - expected).abs() < 1e-5, "joint {j}: {got}");
            }
        }

        animator.advance(&rig, 0.375);
        animator.samples(&mut samples);
        assert_eq!(samples, [sample(c, 0.5, 1.0)]);
    }
}
