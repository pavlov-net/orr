//! Which sounds a frame traces when there are more than it can.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use orr::math::DVec3;
use orr::scene::SoundSource;

use crate::voice::Shared;

/// How much louder another sound has to be to be traced in place of one that is.
const LOUDER: f32 = 2.0;

/// How long a turn lasts at least, in seconds: a frame that is shorter needs no trace, unless it has a
/// new source. A block of 512 samples, which FMOD's clock goes by, is just longer.
const LEAST: f32 = 0.01;

pub(crate) struct Turns {
    /// How many sounds are traced at once.
    sources: usize,
    /// The ids of the sounds the last frame traced.
    traced: Vec<u64>,
    /// The newest frame whose trace the effects have. Frames count from 1.
    heard: u64,
    /// The frame that first traced the sounds whose turn it is.
    since: u64,
    /// The samples FMOD had mixed then, and those it mixes in [`LEAST`].
    mixed: u64,
    least: u64,
}

impl Turns {
    pub(crate) fn new(sources: usize, rate: f32) -> Self {
        Self {
            sources,
            traced: Vec::new(),
            heard: 0,
            since: 0,
            mixed: 0,
            least: (rate * LEAST) as u64,
        }
    }

    /// Takes in that what `frame` traced is known. Returns false if it was before.
    pub(crate) fn hear(&mut self, frame: u64) -> bool {
        std::mem::replace(&mut self.heard, frame) != frame
    }

    /// The sounds of `voices` for `frame` to trace from `ears`, where FMOD's coordinates start at
    /// `origin` and it has `mixed` so many samples.
    ///
    /// The loudest go first. Those that FMOD leaves out of the mix take turns with up to a quarter of the
    /// places, as it mixes one only once a trace says that it became loud enough. A turn lasts until
    /// its trace is known: another source has the scene trace at once, however short a frame is.
    pub(crate) fn choose(
        &mut self,
        voices: &[Arc<Shared>],
        (frame, mixed): (u64, u64),
        origin: DVec3,
        ears: DVec3,
    ) -> Vec<SoundSource> {
        let (mut loudest, mut left_out) = (Vec::new(), Vec::new());
        for voice in voices {
            let place = *voice.place.lock().unwrap();
            let position = origin + place.world.as_dvec3();
            let source = SoundSource {
                id: voice.id,
                position,
                radius: place.size,
            };
            let gain = place.reference / position.distance(ears).max(1e-3) as f32;
            if voice.plays() && !voice.traced.load(Ordering::Relaxed) {
                // It goes first, before the mixer has told how loud it is.
                loudest.push((1e6 * gain, source));
            } else if voice.left_out() {
                let waited = (frame - voice.heard.load(Ordering::Relaxed)) as f32;
                left_out.push((waited * gain, source));
            } else {
                let stays = self.traced.contains(&voice.id);
                let loud = voice.level() * gain * if stays { LOUDER } else { 1.0 };
                loudest.push((loud, source));
            }
        }
        loudest.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let share = left_out.len().min((self.sources / 4).max(1));
        loudest.truncate(self.sources.saturating_sub(share));
        // The nearer one is, the more often it has its turn.
        let next = self.heard >= self.since && mixed.abs_diff(self.mixed) >= self.least;
        let holds = |s: &SoundSource| !next && self.traced.contains(&s.id);
        left_out.sort_by(|a, b| {
            let by_wait = b.0.total_cmp(&a.0);
            holds(&b.1).cmp(&holds(&a.1)).then(by_wait)
        });
        left_out.truncate(self.sources - loudest.len());
        if next {
            (self.since, self.mixed) = (frame, mixed);
        }
        let sources: Vec<_> = loudest
            .into_iter()
            .chain(left_out)
            .map(|(_, s)| s)
            .collect();
        self.traced = sources.iter().map(|s| s.id).collect();
        sources
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use orr::math::Vec3;

    #[test]
    fn sounds_that_fmod_leaves_out_take_turns() {
        let voices: Vec<_> = (0..40).map(|id| Arc::new(Shared::new(id))).collect();
        for voice in &voices {
            voice.begins.store(false, Ordering::Relaxed);
            voice.traced.store(true, Ordering::Relaxed);
            voice.asked.store(1, Ordering::Relaxed);
            voice.place.lock().unwrap().world = Vec3::X * 10.0;
        }
        // More are mixed than can be traced.
        for voice in &voices[..20] {
            voice.sounds.store(true, Ordering::Relaxed);
            voice.fed.store(true, Ordering::Relaxed);
        }
        let mut turns = Turns::new(16, 48e3);
        let mut choose = |frame| {
            // What a frame traces is known two later.
            let chosen = turns.choose(&voices, (frame, frame * 1024), DVec3::ZERO, DVec3::ZERO);
            let ids: Vec<_> = chosen.iter().map(|s| s.id as usize).collect();
            assert_eq!(ids.iter().filter(|id| **id < 20).count(), 12);
            assert_eq!(ids.len(), 16);
            if turns.hear(frame.saturating_sub(1)) {
                let known = ids[12..].iter().filter(|_| frame > turns.since);
                known.for_each(|id| voices[*id].heard.store(frame - 1, Ordering::Relaxed));
            }
            ids[12..].to_vec()
        };
        let first = choose(1);
        assert_eq!(choose(2), first);
        for frame in 3..12 {
            choose(frame);
        }
        assert!((voices[20..].iter()).all(|v| v.heard.load(Ordering::Relaxed) > 0));
        // One that comes near is next.
        voices[30].place.lock().unwrap().world = Vec3::X;
        assert!((12..15).any(|frame| choose(frame).contains(&30)));
    }
}
