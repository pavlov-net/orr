//! The playback state of one character: the clip it plays and the crossfades to it.

use crate::blend::Sample;
use crate::playback::Playback;
use crate::rig::Rig;

/// A clip playing. The first has weight 1 and each later one fades in over those before it.
struct Fade {
    playback: Playback,
    weight: f32,
    /// Weight gained per second.
    rate: f32,
}

/// The playback state of one character.
///
/// [`Self::play`] starts a clip and fades it in over what was playing, and a clip started
/// during a fade fades in over that fade. The caller chooses the clips and when to change
/// them; the animator moves time and weights in [`Self::advance`] and lists the blend in
/// [`Self::samples`], for [`PoseArrays::sample`](crate::PoseArrays::sample) or
/// [`SkinnedPool::pose_gpu`](crate::SkinnedPool::pose_gpu).
#[derive(Default)]
pub struct Animator {
    /// Oldest first.
    fades: Vec<Fade>,
}

impl Animator {
    /// An animator playing nothing: its blend is the rest pose.
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts `playback`, fading in over `fade` seconds on top of what plays. With no fade,
    /// or with nothing playing, it replaces what plays at once.
    pub fn play(&mut self, playback: Playback, fade: f32) {
        if fade > 0.0 && !self.fades.is_empty() {
            self.fades.push(Fade {
                playback,
                weight: 0.0,
                rate: 1.0 / fade,
            });
        } else {
            self.fades.clear();
            self.fades.push(Fade {
                playback,
                weight: 1.0,
                rate: 0.0,
            });
        }
    }

    /// The clip started last: the one the fades end on.
    pub fn playing(&self) -> Option<&Playback> {
        self.fades.last().map(|f| &f.playback)
    }

    /// As [`Self::playing`], to change its rate or time.
    pub fn playing_mut(&mut self) -> Option<&mut Playback> {
        self.fades.last_mut().map(|f| &mut f.playback)
    }

    /// Moves every clip and fade `dt` seconds on. A step of 0 changes nothing. Panics for a
    /// step below 0: fades only run forward.
    pub fn advance(&mut self, rig: &Rig, dt: f32) {
        assert!(dt >= 0.0, "an animator steps forward, not {dt} s");
        for f in self.fades.iter_mut().skip(1) {
            f.weight = (f.weight + f.rate * dt).min(1.0);
        }
        // A clip at full weight covers the clips under it.
        if let Some(covering) = self.fades.iter().rposition(|f| f.weight >= 1.0) {
            self.fades.drain(..covering);
        }
        for f in &mut self.fades {
            f.playback.advance(rig, dt);
        }
    }

    /// Replaces the contents of `out` with the blend the animator plays now.
    pub fn samples(&self, out: &mut Vec<Sample>) {
        out.clear();
        let playing = self.fades.iter().enumerate();
        out.extend(
            playing
                .filter(|(i, f)| *i == 0 || f.weight > 0.0)
                .map(|(_, f)| Sample {
                    clip: f.playback.clip,
                    time: f.playback.time,
                    weight: f.weight,
                }),
        );
    }
}
