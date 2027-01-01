//! The playback state of one character: the clip it plays, the crossfades to it and the events
//! they pass.

use std::sync::Arc;

use crate::blend::Sample;
use crate::playback::Playback;
use crate::rig::{ClipId, Rig};

/// A clip playing. The first has weight 1 and each later one fades in over those before it.
struct Fade {
    playback: Playback,
    weight: f32,
    /// Weight gained per second.
    rate: f32,
    /// The clip and the time in it that the last step reached.
    reached: Option<(ClipId, f32)>,
}

impl Fade {
    /// Its weight `t` seconds on.
    fn weight_in(&self, t: f32) -> f32 {
        (self.weight + self.rate * t).min(1.0)
    }
}

/// An event of a clip that an [`Animator`] passed.
#[derive(Clone, Debug, PartialEq)]
pub struct PassedEvent {
    /// The event's name ([`ClipEvent::name`](orr::pack::clip::ClipEvent::name)).
    pub name: Arc<str>,
    /// The clip it is of.
    pub clip: ClipId,
    /// Seconds into the clip.
    pub time: f32,
    /// Seconds before the end of the step that passed it, for what should start partway, such
    /// as a particle that has already flown that long.
    pub ago: f32,
    /// The clip's share of the blend when the event passed, 0 to 1: low for a clip that has just
    /// begun to fade in or is nearly covered. During a crossfade between two walks both report
    /// their steps, and this tells which one shows.
    pub weight: f32,
}

/// The playback state of one character.
///
/// [`Self::play`] starts a clip and fades it in over what was playing, and a clip started
/// during a fade fades in over that fade. The caller chooses the clips and when to change
/// them; the animator moves time and weights in [`Self::advance`] and lists the blend in
/// [`Self::samples`], for [`PoseArrays::sample`](crate::PoseArrays::sample) or
/// [`SkinnedPool::pose_gpu`](crate::SkinnedPool::pose_gpu). [`Self::events`] lists the clips'
/// events that the last step passed.
#[derive(Default)]
pub struct Animator {
    /// Oldest first.
    fades: Vec<Fade>,
    events: Vec<PassedEvent>,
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
                reached: None,
            });
        } else {
            self.fades.clear();
            self.fades.push(Fade {
                playback,
                weight: 1.0,
                rate: 0.0,
                reached: None,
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

    /// Moves every clip and fade `dt` seconds on. A step of 0 passes no events and changes nothing
    /// else. Panics for a step below 0: fades only run forward.
    pub fn advance(&mut self, rig: &Rig, dt: f32) {
        assert!(dt >= 0.0, "an animator steps forward, not {dt} s");
        self.events.clear();
        for i in 0..self.fades.len() {
            let mut playback = self.fades[i].playback;
            let (clip, over) = (playback.clip, &self.fades[i + 1..]);
            let mut reached = self.fades[i].reached;
            playback.step(rig, dt, &mut reached, |e, ago| {
                let since = dt - ago;
                let above = over.iter().map(|f| 1.0 - f.weight_in(since));
                let shows: f32 = above.product();
                // A clip under one at full weight no longer plays.
                if shows > 0.0 {
                    self.events.push(PassedEvent {
                        name: Arc::clone(&e.name),
                        clip,
                        time: e.time,
                        ago,
                        weight: shows * self.fades[i].weight_in(since),
                    });
                }
            });
            self.fades[i].playback = playback;
            self.fades[i].reached = reached;
        }
        self.events.sort_by(|a, b| b.ago.total_cmp(&a.ago));
        for f in &mut self.fades {
            f.weight = f.weight_in(dt);
        }
        // A clip at full weight covers the clips under it.
        if let Some(covering) = self.fades.iter().rposition(|f| f.weight >= 1.0) {
            self.fades.drain(..covering);
        }
    }

    /// The events the last [`Self::advance`] passed, of every clip that showed, in the order they
    /// passed. Each passing counts once, whatever the steps: a clip that loops passes its events
    /// again in each loop, several times in a step longer than the clip, and one that plays
    /// backward passes them in reverse. The first step of a clip, or the first after its time is
    /// set, also passes the events at the time it starts from.
    pub fn events(&self) -> &[PassedEvent] {
        &self.events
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::testing;

    /// The names `animator` passes over `steps`.
    fn names(rig: &Rig, mut animator: Animator, steps: &[f32]) -> Vec<String> {
        let mut out = Vec::new();
        for &dt in steps {
            animator.advance(rig, dt);
            out.extend(animator.events().iter().map(|e| e.name.to_string()));
        }
        out
    }

    /// Each event passes once in each loop, in the order playback meets it, whether steps end on
    /// events, run over several loops or fall anywhere, forward and backward, and a clip that
    /// plays once passes those at its two ends.
    #[test]
    fn steps_of_any_size_pass_the_same_events() {
        let events = [(0.0, "start"), (0.5, "a"), (1.25, "b"), (2.0, "end")];
        let rig = testing::rig_with_events(1, &[(9, &events)]);
        let forward = [
            "start", "a", "b", "end", "start", "a", "b", "end", "start", "a",
        ];
        let backward = [
            "end", "b", "a", "start", "end", "b", "a", "start", "end", "b",
        ];
        let uneven: Vec<f32> = (0..51).map(|i| [0.013, 0.17, 0.117][i % 3]).collect();
        for steps in [&[5.0][..], &[0.25; 20], &[0.0, 1.25, 0.75, 3.0], &uneven] {
            for (rate, time, looping, want) in [
                (1.0, 0.0, true, &forward[..]),
                (-1.0, 0.0, true, &backward),
                (1.0, 0.0, false, &forward[..4]),
                (-1.0, 2.0, false, &backward[..4]),
            ] {
                let mut animator = Animator::new();
                let playback = Playback {
                    clip: ClipId(0),
                    time,
                    rate,
                    looping,
                };
                animator.play(playback, 0.0);
                let got = names(&rig, animator, steps);
                assert_eq!(got, want, "rate {rate}, looping {looping}, steps {steps:?}");
            }
        }
    }

    /// A clip turned around where it stopped passes what it stopped at once, and again when its
    /// time is set back.
    #[test]
    fn turning_back_passes_no_event_again() {
        let events = [(0.0, "open"), (0.5, "creak"), (1.0, "slam")];
        let rig = testing::rig_with_events(1, &[(5, &events)]);
        let passed = |a: &Animator| {
            let names: Vec<_> = a.events().iter().map(|e| &*e.name).collect();
            names.join(" ")
        };
        let mut door = Animator::new();
        door.play(Playback::once(ClipId(0)), 0.0);
        let mut heard = Vec::new();
        for (rate, set, dt) in [
            (1.0, None, 0.5),
            (-1.0, None, 0.25),
            (1.0, None, 1.0),
            (1.0, None, 1.0),
            (-1.0, None, 2.0),
            (1.0, Some(1.0), 0.25),
        ] {
            let playing = door.playing_mut().unwrap();
            playing.rate = rate;
            playing.time = set.unwrap_or(playing.time);
            door.advance(&rig, dt);
            heard.push(passed(&door));
        }
        let want = ["open creak", "", "creak slam", "", "creak open", "slam"];
        assert_eq!(heard, want);

        // A loop turned around where it wraps, both ways.
        let mut door = Animator::new();
        door.play(Playback::looping(ClipId(0)), 0.0);
        let mut heard = Vec::new();
        for (rate, dt) in [(1.0, 1.0), (-1.0, 0.25), (-1.0, 0.75), (1.0, 0.25)] {
            door.playing_mut().unwrap().rate = rate;
            door.advance(&rig, dt);
            heard.push(passed(&door));
        }
        assert_eq!(heard, ["open creak slam open", "", "creak open slam", ""]);
    }

    /// Events of a crossfade carry the share their clip had when they passed, and those of a clip
    /// that was covered by then are left out.
    #[test]
    fn crossfades_weigh_events() {
        let (under, over) = ([(0.75, "u"), (1.25, "covered")], [(0.0, "o"), (0.5, "p")]);
        let rig = testing::rig_with_events(1, &[(9, &under), (9, &over)]);
        let mut animator = Animator::new();
        animator.play(Playback::looping(ClipId(0)), 0.0);
        animator.advance(&rig, 0.5);
        let fast = Playback {
            rate: 2.0,
            ..Playback::looping(ClipId(1))
        };
        animator.play(fast, 0.5);
        animator.advance(&rig, 0.875);
        let event = |name: &str, clip, time, ago, weight| PassedEvent {
            name: name.into(),
            clip: ClipId(clip),
            time,
            ago,
            weight,
        };
        let want = [
            event("o", 1, 0.0, 0.875, 0.0),
            event("u", 0, 0.75, 0.625, 0.5),
            event("p", 1, 0.5, 0.625, 0.5),
        ];
        assert_eq!(animator.events(), want);
    }
}
