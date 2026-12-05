//! One clip playing: its time, rate and looping.

use crate::rig::{ClipId, Rig};

/// One clip playing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Playback {
    /// The clip playing.
    pub clip: ClipId,
    /// Seconds into the clip.
    pub time: f32,
    /// Clip seconds per second; 0 holds the pose.
    pub rate: f32,
    /// At the end of the clip, playback wraps to its start; without, it stays there.
    pub looping: bool,
}

impl Playback {
    /// The clip from its start at its own rate, looping.
    pub fn looping(clip: ClipId) -> Self {
        Self {
            clip,
            time: 0.0,
            rate: 1.0,
            looping: true,
        }
    }

    /// The clip from its start at its own rate, played once.
    pub fn once(clip: ClipId) -> Self {
        Self {
            looping: false,
            ..Self::looping(clip)
        }
    }

    /// Moves `dt` seconds on.
    pub fn advance(&mut self, rig: &Rig, dt: f32) {
        let duration = rig.duration(self.clip);
        let to = self.time + self.rate * dt;
        // A one-frame clip has no time to wrap through.
        self.time = if self.looping && duration > 0.0 {
            to.rem_euclid(duration)
        } else {
            to.clamp(0.0, duration)
        };
    }
}
