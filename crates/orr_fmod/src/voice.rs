//! One sound as it is heard: what the frame's thread says about it, and how the mixer plays it.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use orr::math::Vec3;
use orr::scene::Heard;

use crate::direct::{Filter, Filtering};
use crate::echo::{Delays, Known, LATEST, Rest, Tail, Weights};

/// How long a sound counts as loud after it was, in seconds.
const LINGER: f32 = 0.5;
/// How near a sound is, in m, that plays before it is traced: nothing stands between, and it echoes
/// much as one where the listener is.
const NEAR: f32 = 2.0;
/// How much later than what makes it is seen a sound may come unnoticed, in seconds (ITU-R BT.1359-1).
const UNNOTICED: f32 = 0.125;

/// The most channels a mix has.
pub(crate) const CHANNELS: usize = fmod::MAX_CHANNEL_WIDTH as usize;

/// Where a sound is.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    /// From the origin of FMOD's coordinates.
    pub(crate) world: Vec3,
    /// From the listener: x to the right, y up and z to the front.
    pub(crate) relative: Vec3,
    /// How far what sounds reaches from there, in m.
    pub(crate) size: f32,
    /// The distance the recording is as loud as, in m. Nearer, it gets no louder.
    pub(crate) reference: f32,
    /// The energy of what comes straight, and that of what bends around what stands between times
    /// the direction it comes from, as `relative` has it.
    pub(crate) straight: f32,
    pub(crate) bent: Vec3,
}

impl Default for Place {
    fn default() -> Self {
        Self {
            world: Vec3::ZERO,
            relative: Vec3::Z,
            size: 0.2,
            reference: 1.0,
            straight: 1.0,
            bent: Vec3::ZERO,
        }
    }
}

impl Place {
    /// What distance leaves of the amplitude.
    pub(crate) fn gain(&self) -> f32 {
        self.reference / self.relative.length().max(self.reference)
    }

    /// Where the sound seems to be: behind a corner, it is toward the corner.
    pub(crate) fn seems(&self) -> Self {
        let straight = self.relative.normalize_or_zero();
        let toward = straight * self.straight + self.bent;
        Self {
            relative: toward.normalize_or(straight) * self.relative.length(),
            ..*self
        }
    }
}

/// How sound carries from a voice to the listener.
#[derive(Clone, Debug)]
pub(crate) struct Carried {
    pub(crate) known: Known,
    /// What comes straight and what bends around what stands between.
    pub(crate) direct: Filter,
    pub(crate) echoes: Weights,
    /// The amplitude of the echoes beside that of the sound itself at 1 m.
    pub(crate) loudness: f32,
}

impl Default for Carried {
    /// A clear view in the open.
    fn default() -> Self {
        Self {
            known: Known::Nothing,
            direct: Filter::default(),
            echoes: Weights::default(),
            loudness: 0.0,
        }
    }
}

impl Carried {
    /// As in the open, for good.
    pub(crate) fn open() -> Self {
        Self {
            known: Known::Traced,
            ..Self::default()
        }
    }
}

/// What voices share with the effect that plays on what they leave when they are over.
#[derive(Default)]
pub(crate) struct Host {
    /// What it is yet to take in.
    pub(crate) takes: Mutex<Vec<Rest>>,
    /// Whether anything is left to play.
    pub(crate) sounds: AtomicBool,
}

/// What the frame's thread and the mixer share of a voice. The mixer never waits for it: what is
/// taken, it reads the next time.
pub(crate) struct Shared {
    /// Tells it apart from the others traced with it.
    pub(crate) id: u64,
    /// Whether it has been traced since it was last silent.
    pub(crate) traced: AtomicBool,
    pub(crate) place: Mutex<Place>,
    /// The newest trace's [`Place::straight`] and [`Place::bent`], in world axes.
    pub(crate) from: Mutex<(f32, Vec3)>,
    /// The newest trace, and whether the mixer has yet to take it.
    pub(crate) carried: Mutex<(Carried, bool)>,
    /// The recent loudest amplitude of the sound itself, as an `f32`.
    level: AtomicU32,
    /// By the newest trace, the most of the amplitude that a band of the sound itself keeps, and
    /// [`Carried::loudness`].
    pub(crate) left: Mutex<[f32; 2]>,
    /// Whether it is about to sound for the first time.
    pub(crate) begins: AtomicBool,
    /// Whether the sound or its echoes still play.
    pub(crate) sounds: AtomicBool,
    /// Not 0 if FMOD asked lately how loud it is, which it does also for one that it leaves out of the
    /// mix: [`Self::count_down`] does so from [`Self::LATELY`].
    pub(crate) asked: AtomicU8,
    /// Likewise, if the mixer came by it lately.
    pub(crate) mixed: AtomicU8,
    /// Whether it stopped with what it played still in the mixer's voice.
    pub(crate) stopped: AtomicBool,
    /// Whether FMOD gave it any sound in the mixer's last block.
    pub(crate) fed: AtomicBool,
    /// The newest frame whose trace of it is known, or 0.
    pub(crate) heard: AtomicU64,
    /// Who plays what it leaves, once it won't sound again.
    pub(crate) host: OnceLock<Arc<Host>>,
    /// Whether FMOD let go of it.
    pub(crate) gone: AtomicBool,
}

impl Shared {
    pub(crate) const LATELY: u8 = 2;

    pub(crate) fn new(id: u64) -> Self {
        Self {
            id,
            traced: AtomicBool::new(false),
            place: Mutex::default(),
            from: Mutex::new((1.0, Vec3::ZERO)),
            carried: Mutex::default(),
            level: AtomicU32::new(0),
            left: Mutex::new([1.0, 0.0]),
            begins: AtomicBool::new(true),
            sounds: AtomicBool::new(false),
            asked: AtomicU8::new(0),
            mixed: AtomicU8::new(0),
            stopped: AtomicBool::new(false),
            fed: AtomicBool::new(false),
            heard: AtomicU64::new(0),
            host: OnceLock::new(),
            gone: AtomicBool::new(false),
        }
    }

    pub(crate) fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
    }

    pub(crate) fn sounds(&self) -> bool {
        self.sounds.load(Ordering::Relaxed)
    }

    /// The amplitude the sound itself is left with at the listener, and that of its echoes, also
    /// while FMOD leaves it out.
    pub(crate) fn gains(&self) -> [f32; 2] {
        let place = *self.place.lock().unwrap();
        let [through, echoes] = *self.left.lock().unwrap();
        [place.gain() * through, place.reference * echoes]
    }

    /// Whether it sounds or is about to.
    pub(crate) fn plays(&self) -> bool {
        self.sounds() || self.begins.load(Ordering::Relaxed)
    }

    /// Whether FMOD leaves it out of the mix, or it is silent for now.
    pub(crate) fn left_out(&self) -> bool {
        self.asked.load(Ordering::Relaxed) > 0 && !self.fed.load(Ordering::Relaxed)
    }

    /// Forgets its trace, as who knows where its next sound will be.
    pub(crate) fn forget(&self) {
        self.traced.store(false, Ordering::Relaxed);
        self.heard.store(0, Ordering::Relaxed);
        self.carried.lock().unwrap().1 = false;
    }

    /// Counts down how lately FMOD dealt with it. An event of FMOD Studio that is stopped at once says
    /// no more; one that is paused or left out, FMOD still asks for.
    pub(crate) fn count_down(&self) {
        for count in [&self.asked, &self.mixed] {
            let left = count.load(Ordering::Relaxed).saturating_sub(1);
            count.store(left, Ordering::Relaxed);
        }
        let none = |count: &AtomicU8| count.load(Ordering::Relaxed) == 0;
        if self.sounds() && none(&self.asked) && none(&self.mixed) {
            self.stopped.store(true, Ordering::Relaxed);
            self.sounds.store(false, Ordering::Relaxed);
            self.fed.store(false, Ordering::Relaxed);
        }
    }

    /// Whether anyone needs to know how its sound carries: FMOD mixes one that it left out once it is
    /// loud enough.
    pub(crate) fn heeded(&self) -> bool {
        self.plays() || self.left_out()
    }
}

/// A voice in the mixer.
pub(crate) struct Voice {
    place: Place,
    carried: Carried,
    filter: Filtering,
    tail: Tail,
    /// The sound of the last blocks, which waits for the first trace.
    waiting: Vec<f32>,
    /// Whether the wait is over, how many blocks it took, and the newest's place in `waiting`.
    plays: bool,
    waited: usize,
    newest: usize,
    /// Blocks until the last sound has left `waiting`.
    held: usize,
    sound: Vec<f32>,
    /// How loud each channel played the end of the last block.
    pan: Option<[f32; CHANNELS]>,
    level: f32,
}

impl Voice {
    pub(crate) fn new(delays: &Delays) -> Self {
        let longest = (LATEST * delays.format.rate) as usize / delays.format.block;
        Self {
            place: Place::default(),
            carried: Carried::default(),
            filter: Filtering::default(),
            tail: Tail::new(delays),
            waiting: vec![0.0; (longest + 1) * delays.format.block],
            plays: false,
            waited: 0,
            newest: 0,
            held: 0,
            sound: vec![0.0; delays.format.block],
            pan: None,
            level: 0.0,
        }
    }

    /// Whether it has taken in any sound since it last started over.
    pub(crate) fn began(&self) -> bool {
        self.plays || self.waited > 0
    }

    /// Whether anything is left to play once its sound has stopped.
    pub(crate) fn lingers(&self) -> bool {
        self.held > 0 || self.tail.sounds()
    }

    /// Keeps what it can for the next sound that starts.
    pub(crate) fn give_back(&mut self, delays: &Delays) {
        self.tail.give_back(delays);
    }

    /// Leaves its echoes to `shared`'s host once nothing else of it is left.
    fn leave(&mut self, shared: &Shared, delays: &Delays) {
        if let Some(host) = shared.host.get()
            && self.held == 0
            && let Some(rest) = self.tail.leave(delays)
        {
            host.takes.lock().unwrap().push(rest);
        }
    }

    /// Starts over, for another sound.
    pub(crate) fn clear(&mut self) {
        self.carried = Carried::default();
        self.filter = Filtering::default();
        self.tail.clear();
        self.waiting.fill(0.0);
        (self.plays, self.waited, self.held) = (false, 0, 0);
        (self.pan, self.level) = (None, 0.0);
    }

    /// Plays a block of its sound into `out`, which has `channels` channels side by side. `input`
    /// writes the sound itself. `pan` gives how loud each channel plays what comes from a place.
    pub(crate) fn play(
        &mut self,
        shared: &Shared,
        delays: &Delays,
        input: impl FnOnce(&mut [f32]),
        out: &mut [f32],
        channels: usize,
        pan: impl FnOnce(&Place, &mut [f32; CHANNELS]),
    ) {
        out.fill(0.0);
        if let Ok(mut new) = shared.carried.try_lock()
            && new.1
        {
            new.1 = false;
            // What it had goes back, for the frame's thread to write the next trace to.
            std::mem::swap(&mut self.carried, &mut new.0);
        }
        // After the trace, as the frame's thread writes where the sound seems to be before it.
        if let Ok(place) = shared.place.try_lock() {
            self.place = *place;
        }
        let plays = self.hold(delays, input);
        // One that still waits is as loud, or it would lose its turn to be traced to others.
        let newest = &self.waiting[self.newest * delays.format.block..][..delays.format.block];
        let peak = newest.iter().fold(0.0f32, |p, v| p.max(v.abs()));
        let decay = (-(delays.format.block as f32) / (LINGER * delays.format.rate)).exp();
        self.level = (self.level * decay).max(peak);
        shared.level.store(self.level.to_bits(), Ordering::Relaxed);
        if !plays {
            return;
        }

        (self.tail).play(
            delays,
            (self.carried.known, &self.carried.echoes),
            &self.sound,
            self.place.reference,
            out,
            channels,
        );
        if self.sound.iter().all(|v| *v == 0.0) && self.filter.rests() {
            self.pan = None;
            self.leave(shared, delays);
            return;
        }
        (self.filter).run(&self.carried.direct, &mut self.sound);
        let mut to = [0.0; CHANNELS];
        pan(&self.place.seems(), &mut to);
        let gain = self.place.gain();
        to.iter_mut().for_each(|g| *g *= gain);
        let from = self.pan.replace(to).unwrap_or(to);
        for (i, (frame, v)) in out.chunks_exact_mut(channels).zip(&self.sound).enumerate() {
            let t = (i + 1) as f32 / delays.format.block as f32;
            for ((o, a), b) in frame.iter_mut().zip(&from).zip(&to) {
                *o += v * (a + (b - a) * t);
            }
        }
    }

    /// Writes the sound to play now to `self.sound`. Returns false while it waits.
    ///
    /// The first trace of a sound comes back a few frames after it starts, and until then nobody
    /// knows whether a wall is in the way. So it waits for the trace for as long as sound takes
    /// through the air, or as nobody notices, and keeps the delay it got. What starts next to the
    /// listener plays at once.
    fn hold(&mut self, delays: &Delays, input: impl FnOnce(&mut [f32])) -> bool {
        let block = delays.format.block;
        let slots = self.waiting.len() / block;
        self.newest = (self.newest + 1) % slots;
        let newest = &mut self.waiting[self.newest * block..][..block];
        input(newest);
        if newest.iter().any(|v| *v != 0.0) {
            self.held = slots;
        } else {
            self.held = self.held.saturating_sub(1);
        }
        if !self.plays {
            let distance = self.place.relative.length();
            let least = if distance < NEAR { 0.0 } else { UNNOTICED };
            let waits = (distance / Heard::SPEED).max(least);
            let waits = (waits * delays.format.rate) as usize / block;
            if self.carried.known < Known::Traced && self.waited < waits.min(slots - 1) {
                self.waited += 1;
                return false;
            }
            self.plays = true;
        }
        let slot = (self.newest + slots - self.waited) % slots;
        self.sound
            .copy_from_slice(&self.waiting[slot * block..][..block]);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::Design;
    use crate::echo::tests::{FORMAT, fading, stereo};

    /// Plays a second of a voice that clicks once at the start, traced from block `traced` on, with
    /// echoes guessed before. Returns the sample its click is in, how loud it is there, and the
    /// most of what plays after the first block and before the trace.
    fn click(delays: &Delays, distance: f32, traced: usize) -> (usize, f32, f32) {
        let shared = Shared::new(0);
        *shared.place.lock().unwrap() = Place {
            relative: Vec3::Z * distance,
            ..Place::default()
        };
        let mut voice = Voice::new(delays);
        let mut heard = Vec::new();
        for block in 0..48 {
            if block == 0 || block == traced {
                let mut carried = Carried::default();
                let echoes = fading(0.5, [1e-6; 8]).into_iter();
                delays.weigh(echoes, |d| d, &mut carried.echoes);
                carried.known = Known::Guessed;
                if block == traced {
                    carried.known = Known::Traced;
                    carried.direct = Filter::new([0.25; 8], &Design::new(FORMAT.rate));
                }
                *shared.carried.lock().unwrap() = (carried, true);
            }
            let mut out = [0.0; 2 * 1024];
            let input = |o: &mut [f32]| {
                o.fill(0.0);
                o[0] = f32::from(block == 0);
            };
            voice.play(&shared, delays, input, &mut out, 2, |_, g| {
                g[..2].fill(1.0);
            });
            heard.extend(out.as_chunks::<2>().0.iter().map(|f| f[0]));
        }
        let (at, loud) = (heard.iter().enumerate())
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let early = &heard[1024.min(traced * 1024)..traced * 1024];
        (at, *loud, early.iter().fold(0.0, |m, v| m.max(v.abs())))
    }

    #[test]
    fn a_sound_waits_until_it_is_traced() {
        let delays = stereo(FORMAT);
        let close = |a: f32, b: f32| (a / b - 1.0).abs() < 0.05;
        // Next to the listener it plays at once, as in a clear view, and echoes as it is guessed to.
        let (at, loud, early) = click(&delays, 1.5, 3);
        assert!(at == 0 && close(loud, 1.0 / 1.5), "{at}: {loud}");
        assert!(early > 0.0, "no echo before the trace");
        // Across a room a wall may be between, which the trace after 3 blocks tells.
        let (at, loud, early) = click(&delays, 5.0, 3);
        assert!(at == 3 * 1024 && close(loud, 0.25 / 5.0), "{at}: {loud}");
        assert!(early == 0.0, "{early} before the trace");
        let (at, loud, _) = click(&delays, 5.0, 40);
        assert!(at == 5 * 1024 && close(loud, 1.0 / 5.0), "{at}: {loud}");
        // 50 m away sound takes 146 ms, so the trace after 3 blocks is in time.
        let (at, loud, _) = click(&delays, 50.0, 3);
        assert!(at == 3 * 1024 && close(loud, 0.25 / 50.0), "{at}: {loud}");
        // It waits no longer than that.
        let (at, loud, _) = click(&delays, 50.0, 40);
        assert!(at == 6 * 1024 && close(loud, 1.0 / 50.0), "{at}: {loud}");
    }

    #[test]
    fn a_sound_behind_a_corner_seems_to_be_toward_it() {
        let mut place = Place {
            relative: Vec3::Z * 4.0,
            straight: 0.0,
            bent: Vec3::X * 2.0,
            ..Place::default()
        };
        assert_eq!(place.seems().relative, Vec3::X * 4.0);
        // As much comes through the wall.
        place.straight = 2.0;
        let halfway = Vec3::new(1.0, 0.0, 1.0).normalize() * 4.0;
        assert!(place.seems().relative.distance(halfway) < 1e-5);
    }
}
