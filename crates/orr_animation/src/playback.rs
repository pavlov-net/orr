//! One clip playing: its time, rate and looping, and the events it passes.

use orr::pack::clip::ClipEvent;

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

    /// Moves `dt` seconds on. An [`Animator`](crate::Animator) also reports the events passed.
    pub fn advance(&mut self, rig: &Rig, dt: f32) {
        self.step(rig, dt, &mut None, |_, _| {});
    }

    /// Moves `dt` seconds on and calls `passed` for each event on the way, in the order they
    /// passed, with the seconds left of the step when it did.
    ///
    /// A step passes the events up to and at the time it ends at, and those at the time it starts
    /// at unless that is `reached`, the clip and time the last step ended at, which passed them
    /// whichever way it ran.
    pub(crate) fn step(
        &mut self,
        rig: &Rig,
        dt: f32,
        reached: &mut Option<(ClipId, f32)>,
        mut passed: impl FnMut(&ClipEvent, f32),
    ) {
        let clip = rig.clip(self.clip);
        let duration = clip.duration;
        let (from, to) = (self.time, self.time + self.rate * dt);
        // A one-frame clip has no time to wrap through.
        let wraps = self.looping && duration > 0.0;
        // Which loop a time falls in, and the time in it.
        let within = |t: f32| {
            if !wraps {
                return (0, t.clamp(0.0, duration));
            }
            // In f64 the quotient of two f32 rounds to no whole number it isn't, so the loop
            // agrees with the remainder but where that rounds up to a whole loop.
            let k = f64::from(t).div_euclid(f64::from(duration)) as i64;
            match t.rem_euclid(duration) {
                rest if rest < duration => (k, rest),
                _ => (k + 1, 0.0),
            }
        };
        self.time = within(to).1;
        if to == from {
            return;
        }
        let fresh = *reached != Some((self.clip, from));
        *reached = Some((self.clip, self.time));
        let forward = to > from;
        // Where one loop meets the next, a step is in the loop it moves into.
        let side = |t: f32| match within(t) {
            (k, 0.0) if wraps && !forward => (k - 1, duration),
            at => at,
        };
        let ((first, start), (last, end)) = (side(from), side(to));
        // Signed by the direction, times only grow along the step.
        let sign = if forward { 1.0 } else { -1.0 };
        let (enter, leave) = if forward {
            (0.0, duration)
        } else {
            (duration, 0.0)
        };
        let count = clip.events.len();
        for n in 0..=(last - first).abs() {
            let k = if forward { first + n } else { first - n };
            let low = sign * if k == first { start } else { enter };
            let high = sign * if k == last { end } else { leave };
            let at_low = k != first || fresh;
            for i in 0..count {
                let e = &clip.events[if forward { i } else { count - 1 - i }];
                let t = sign * e.time;
                if (low < t || at_low && low == t) && t <= high {
                    let at = f64::from(e.time) + k as f64 * f64::from(duration);
                    let left = (f64::from(to) - at) / f64::from(self.rate);
                    passed(e, (left as f32).clamp(dt.min(0.0), dt.max(0.0)));
                }
            }
        }
    }
}
