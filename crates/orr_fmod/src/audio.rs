//! [`Audio`]: the sounds of a scene, from a frame to FMOD.

use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use fmod::sys::{FMOD_ChannelControl_SetMixMatrix, FMOD_DSP_DESCRIPTION, FMOD_RESULT};
use fmod::{
    Attributes3D, Channel, ChannelControl, ChannelGroup, Dsp, InitFlags, Mode, OutputType, Sound,
    Speaker, SpeakerMode, SystemBuilder, TimeUnit, Vector, studio,
};
use orr::math::{DVec3, Vec3};
use orr::pack::layout::PlacedSound;
use orr::pack::{Archive, AssetId};
use orr::scene::{Heard, ListenerDesc, ListenerId, SceneId, SoundSource};
use orr::{Frame, Renderer};

use crate::direct::{Design, Filter};
use crate::echo::{self, Delays, Format, Known, MAX_SPEAKERS};
use crate::effect::{self, Mix, Registry};
use crate::files::Files;
use crate::turns::Turns;
use crate::voice::{Carried, Host, Place, Shared};
use crate::{Error, Result};

/// How long before a sound starts it is traced, in seconds.
const SOON: f32 = 0.5;
/// How often [`Shared::count_down`] goes on, in seconds. FMOD Studio's own thread asks for what it plays
/// every 20 ms.
const ASKS: f32 = 0.05;
/// How much of a new trace the loudness of a left-out sound's echoes takes on. With a few traces a turn
/// each is rough, and FMOD would have sounds come and go by it.
const TAKES: f32 = 0.125;
/// The source where the listener is, which makes no sound.
const HERE: u64 = u64::MAX;

/// Where the sound of a scene is heard.
#[derive(Clone, Copy, Debug)]
pub struct Ears {
    /// World position, between the ears.
    pub position: DVec3,
    /// Where the face points. Of unit length.
    pub forward: Vec3,
    /// Where the top of the head points. Of unit length, and at a right angle to
    /// [`Self::forward`].
    pub up: Vec3,
    /// m/s. Zero for a camera that cuts to another place.
    pub velocity: Vec3,
    /// m: geometry nearer than this is the listener's own, such as a character's head, and doesn't
    /// muffle anything.
    pub radius: f32,
}

impl Default for Ears {
    fn default() -> Self {
        Self {
            position: DVec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
            velocity: Vec3::ZERO,
            radius: 0.2,
        }
    }
}

impl Ears {
    /// `v` as x to the right, y up and z to the front.
    fn turn(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            v.dot(self.forward.cross(self.up)),
            v.dot(self.up),
            v.dot(self.forward),
        )
    }
}

/// How [`Audio::play`] plays a sound.
#[derive(Clone, Copy, Debug)]
pub struct PlayDesc {
    /// World position.
    pub position: DVec3,
    /// m/s, for the Doppler effect.
    pub velocity: Vec3,
    /// m: how far what sounds reaches from [`Self::position`]. Geometry within it doesn't muffle
    /// the sound, and a large source sounds wide from nearby.
    pub radius: f32,
    /// How loud it plays, 1 being as loud as the recording.
    pub volume: f32,
    /// m: how far away it is as loud as that, such as 1 for a voice and more for an engine. What lies
    /// beyond gets quieter as in the open, without a maximum distance.
    pub min_distance: f32,
    /// The group its sound goes to; `None` for FMOD's master group.
    pub group: Option<ChannelGroup>,
    /// Whether it waits until you unpause its channel, such as to set its volume first.
    pub paused: bool,
}

impl Default for PlayDesc {
    fn default() -> Self {
        Self {
            position: DVec3::ZERO,
            velocity: Vec3::ZERO,
            radius: 0.2,
            volume: 1.0,
            min_distance: 1.0,
            group: None,
            paused: false,
        }
    }
}

/// A sound played through FMOD's Core API.
struct Playing {
    channel: Channel,
    /// Holds the channel and the effect, which so plays its echoes on once the channel has ended.
    group: ChannelGroup,
    effect: Dsp,
    shared: Arc<Shared>,
    radius: f32,
    /// When it starts, on its group's clock, if that is a while off.
    starts: Option<u64>,
    /// Who plays its last echoes on.
    host: Arc<Host>,
}

impl Playing {
    /// Tells the effect where the sound is. Returns false once the channel has ended, and its
    /// handle with it.
    fn follow(&self, origin: DVec3, ears: &Ears) -> bool {
        let place = (self.channel.get_3d_attributes())
            .and_then(|(at, _)| Ok((at, self.channel.get_3d_min_max_distance()?.0)));
        let Ok((at, reference)) = place else {
            return false;
        };
        let world = Vec3::new(at.x, at.y, at.z);
        let mut place = self.shared.place.lock().unwrap();
        *place = Place {
            world,
            relative: ears.turn((origin + world.as_dvec3() - ears.position).as_vec3()),
            size: self.radius,
            reference: reference.max(0.01),
            ..*place
        };
        true
    }

    /// Follows the sound for a frame, or lets go of it once it and its echoes have ended. A sound
    /// is traced from `soon` samples before it starts.
    fn goes_on(&mut self, origin: DVec3, ears: &Ears, soon: u64) -> bool {
        if self.follow(origin, ears) {
            if let Some(starts) = self.starts
                && let Ok((_, now)) = self.channel.get_dsp_clock()
                && now + soon >= starts
            {
                self.starts = None;
                self.shared.begins.store(true, Ordering::Relaxed);
            }
            if self.starts.is_some() {
                // FMOD asks for it all the same.
                self.shared.asked.store(0, Ordering::Relaxed);
            }
            return true;
        }
        let _ = self.shared.host.set(Arc::clone(&self.host));
        let echoes = self.shared.sounds();
        if !echoes {
            self.release();
        }
        echoes
    }

    fn release(&self) {
        // Nothing is left to do about any that fails, as when FMOD has ended.
        let _ = self.channel.stop();
        let _ = self.group.remove_dsp(self.effect);
        let _ = self.effect.release();
        // SAFETY: nothing else has the group.
        let _ = unsafe { self.group.release() };
    }
}

/// What sounds play into on their way to a group: it plays their last echoes on once they are over.
struct Bus {
    /// Where it goes; `None` for FMOD's master group.
    into: Option<ChannelGroup>,
    group: ChannelGroup,
    effect: Dsp,
    host: Arc<Host>,
}

impl Bus {
    /// Whether anything still plays, or can.
    fn goes_on(&self) -> bool {
        // The effect and this have it, and so has every sound that plays into it.
        let goes_on = Arc::strong_count(&self.host) > 2
            || self.host.sounds.load(Ordering::Relaxed)
            || !self.host.takes.lock().unwrap().is_empty();
        if !goes_on {
            self.release();
        }
        goes_on
    }

    fn release(&self) {
        let _ = self.group.remove_dsp(self.effect);
        let _ = self.effect.release();
        // SAFETY: nothing else has the group.
        let _ = unsafe { self.group.release() };
    }
}

/// Plays the sounds of a scene through FMOD as the scene carries them: see the
/// [crate's documentation](crate).
///
/// Drop it before you release an FMOD system that you made.
pub struct Audio {
    system: fmod::System,
    /// Whether it ends the system too.
    owns: bool,
    studio: Option<studio::System>,
    mix: Arc<Mix>,
    /// The effects made here, and those FMOD Studio makes for its events.
    registries: Vec<&'static Registry>,
    core: *mut FMOD_DSP_DESCRIPTION,
    lasting: (&'static Registry<Host>, *mut FMOD_DSP_DESCRIPTION),
    buses: Vec<Bus>,
    playing: Vec<Playing>,
    files: Files,
    listener: ListenerId,
    turns: Turns,
    /// The samples FMOD had mixed when [`Shared::count_down`] last went on.
    counted: u64,
    origin: DVec3,
    ears: Ears,
    /// For an FMOD that mixes only as it is updated, into a file: the seconds it has yet to mix, which
    /// its clock is behind the scene by.
    due: Option<f64>,
    /// How sound carries from where the listener is, for sounds that are yet to be traced.
    here: Option<Carried>,
}

// SAFETY: the description is only read, and FMOD's functions may be called from any thread.
unsafe impl Send for Audio {}

impl Audio {
    /// Starts FMOD, with its own choice of output and speakers. Up to `sources` sounds at once are
    /// traced, the loudest ones; the rest keep what they were last traced with.
    ///
    /// [`Self::system`] is FMOD's own, which ends with this: use nothing of it after.
    pub fn new(renderer: &mut Renderer, sources: u32) -> Result<Self> {
        let system = own(|fmod| fmod.build(CHANNELS, InitFlags::RIGHTHANDED_3D))?;
        Self::started(system, renderer, sources)
    }

    /// Writes the sound of a film to the WAV file `path`, in stereo, in place of playing it: see
    /// [`Self::mix`], which every frame of the film then needs. The file is whole once
    /// [`Self::destroy`] returns.
    pub fn film(path: &Path, renderer: &mut Renderer, sources: u32) -> Result<Self> {
        let path = path.to_str().and_then(|p| CString::new(p).ok());
        let path = path.ok_or_else(|| fmod::Error::from(FMOD_RESULT::FMOD_ERR_INVALID_STRING))?;
        let system = own(|mut fmod| {
            fmod.output(OutputType::WavWriterNRT)?
                .software_format(FILM_RATE, SpeakerMode::Stereo, 0)?
                .dsp_buffer_size(FILM_BLOCK, 4)?;
            let flags = InitFlags::RIGHTHANDED_3D | InitFlags::STREAM_FROM_UPDATE;
            // SAFETY: this output takes the name of its file, which it reads before it returns.
            unsafe {
                let path = path.as_ptr().cast_mut().cast();
                fmod.build_with_extra_driver_data(CHANNELS, flags, path)
            }
        })?;
        Self::started(system, renderer, sources)
    }

    /// Plays through the `system` you made, which must have been initialized with
    /// [`RIGHTHANDED_3D`](fmod::InitFlags::RIGHTHANDED_3D), and traces as [`Self::new`] does. It is
    /// yours to release, after this. If its output is a file, such as
    /// [`WavWriterNRT`](fmod::OutputType::WavWriterNRT)'s, every frame needs [`Self::mix`] too.
    pub fn with_system(
        system: fmod::System,
        renderer: &mut Renderer,
        sources: u32,
    ) -> Result<Self> {
        Self::start(system, None, renderer, sources)
    }

    /// Like [`Self::with_system`], for events of FMOD Studio too: those whose master track has the
    /// effect of [`studio_plugin`](crate::studio_plugin), "orr spatializer", in place of FMOD's own.
    /// Make this before you load their banks.
    pub fn with_studio(
        studio: studio::System,
        renderer: &mut Renderer,
        sources: u32,
    ) -> Result<Self> {
        Self::start(studio.get_core_system()?, Some(studio), renderer, sources)
    }

    /// For a `system` of its own.
    fn started(system: fmod::System, renderer: &mut Renderer, sources: u32) -> Result<Self> {
        let mut audio = Self::start(system, None, renderer, sources).inspect_err(|_| {
            release(system);
        })?;
        audio.owns = true;
        Ok(audio)
    }

    /// The FMOD system it plays through.
    pub fn system(&self) -> fmod::System {
        self.system
    }

    fn start(
        system: fmod::System,
        studio: Option<studio::System>,
        renderer: &mut Renderer,
        sources: u32,
    ) -> Result<Self> {
        let (rate, mode, _) = system.get_software_format()?;
        let (block, _) = system.get_dsp_buffer_size()?;
        let (speakers, channels) = speakers(system, mode)?;
        let offline = [OutputType::WavWriterNRT, OutputType::NoSoundNRT];
        let due = (offline.contains(&system.get_output_type()?)).then_some(0.0);
        let format = Format {
            rate: rate as f32,
            block: block as usize,
        };
        let mix = Arc::new(Mix {
            delays: Delays::new(format, Heard::ECHO_SECONDS, speakers),
            design: Design::new(format.rate),
            mode: mode.into(),
            channels,
            open: false,
        });
        let (registry, core) = effect::description(&mix);
        let mut registries = vec![registry];
        let lasting = effect::lasting(&mix);
        if let Some(studio) = &studio {
            let (registry, description) = effect::description(&mix);
            // SAFETY: the description is whole, and never freed.
            unsafe { studio.register_plugin(description)? };
            registries.push(registry);
        }
        let listener = renderer
            .create_listener()
            .inspect_err(|_| unregister(studio.as_ref()))?;
        Ok(Self {
            system,
            owns: false,
            studio,
            mix,
            registries,
            core,
            lasting,
            buses: Vec::new(),
            playing: Vec::new(),
            files: Files::default(),
            listener,
            turns: Turns::new(sources as usize, format.rate),
            counted: 0,
            origin: DVec3::ZERO,
            ears: Ears::default(),
            due,
            here: None,
        })
    }

    /// Ends all sounds, and frees what the scene was traced with. A renderer that goes away as well
    /// frees that itself.
    pub fn destroy(self, renderer: &mut Renderer) {
        let listener = self.listener;
        drop(self);
        renderer.destroy_listener(listener);
    }

    /// The effects that live.
    fn voices(&self) -> Vec<Arc<Shared>> {
        (self.registries.iter())
            .flat_map(|r| r.voices.lock().unwrap().clone())
            .collect()
    }

    /// Those of them that someone needs to know how they carry. The others forget how they did.
    fn heeded(&self) -> Vec<Arc<Shared>> {
        let (voices, others): (Vec<_>, _) = self.voices().into_iter().partition(|v| v.heeded());
        others.iter().for_each(|v: &Arc<Shared>| v.forget());
        voices
    }

    /// Has FMOD's own coordinates start at the world position `origin`, which is 0 at first. They
    /// are `f32`, so in a world of many kilometers, keep the origin near the listener. This takes
    /// what [`Self::play`] started along; move the events of FMOD Studio yourself.
    pub fn set_origin(&mut self, origin: DVec3) -> Result<()> {
        let by = (self.origin - origin).as_vec3();
        self.origin = origin;
        for p in &self.playing {
            // A channel that has ended has no place.
            if let Ok((at, velocity)) = p.channel.get_3d_attributes() {
                let at = vector(Vec3::new(at.x, at.y, at.z) + by);
                p.channel.set_3d_attributes(Some(at), Some(velocity))?;
            }
        }
        for voice in self.voices() {
            voice.place.lock().unwrap().world += by;
        }
        Ok(())
    }

    /// Plays `sound` in the scene.
    ///
    /// Move it with the channel's own
    /// [`set_3d_attributes`](fmod::ChannelControl::set_3d_attributes), in world space from
    /// [`Self::set_origin`]'s on.
    ///
    /// Where FMOD has more sounds than channels to mix, it plays those that are the loudest at the
    /// listener, of the ones with the best [priority](fmod::Channel::set_priority).
    ///
    /// Farther than 2 m from the listener, it starts once it is traced, which takes a few frames, as
    /// a wall may be in the way. It waits at most 125 ms, or as long as sound takes to travel that far
    /// if that is longer. In a [film](Self::film) it starts with its frame, where you play it before the
    /// frame's [`Self::update`].
    ///
    /// The echoes play on after the sound has ended.
    pub fn play(&mut self, sound: Sound, desc: &PlayDesc) -> Result<Channel> {
        let bus = self.bus(desc.group)?;
        let (into, host) = (bus.group, Arc::clone(&bus.host));
        let group = self.system.create_channel_group(effect::NAME)?;
        // SAFETY: the description is whole, and never freed.
        let made = unsafe { self.system.create_dsp(self.core) }.and_then(|effect| {
            match self.system.play_sound(sound, Some(group), true) {
                Ok(channel) => Ok((effect, channel)),
                Err(e) => {
                    let _ = effect.release();
                    Err(e)
                }
            }
        });
        let (effect, channel) = match made {
            Ok(made) => made,
            Err(e) => {
                // SAFETY: nothing else has the group.
                let _ = unsafe { group.release() };
                return Err(e.into());
            }
        };
        // No other thread makes effects of this kind, so the last is this one.
        let shared = {
            let voices = self.registries[0].voices.lock().unwrap();
            Arc::clone(voices.last().expect("just made"))
        };
        let playing = Playing {
            channel,
            group,
            effect,
            shared,
            // As the effect's own parameter has it.
            radius: desc.radius.max(0.01),
            starts: None,
            host,
        };
        match self.connect(&playing, into, sound, desc) {
            Ok(()) => {
                playing.follow(self.origin, &self.ears);
                self.guess(&playing.shared);
                self.playing.push(playing);
                channel.set_paused(desc.paused)?;
                Ok(channel)
            }
            Err(e) => {
                playing.release();
                Err(e)
            }
        }
    }

    /// The bus to `into`.
    fn bus(&mut self, into: Option<ChannelGroup>) -> Result<&Bus> {
        let goes_there = |b: &Bus| {
            // One that was released may have given its place to another.
            b.into == into && into.is_none_or(|into| b.group.get_parent_group() == Ok(into))
        };
        if let Some(i) = self.buses.iter().position(goes_there) {
            return Ok(&self.buses[i]);
        }
        let group = self.system.create_channel_group(fmod::c!("orr sounds"))?;
        let made = (|| {
            if let Some(into) = into {
                into.add_group(group, true)?;
            }
            // SAFETY: the description is whole, and never freed.
            let effect = unsafe { self.system.create_dsp(self.lasting.1) }?;
            group
                .add_dsp(ChannelControl::DSP_HEAD, effect)
                .inspect_err(|_| {
                    let _ = effect.release();
                })?;
            fmod::Result::Ok(effect)
        })();
        let effect = made.inspect_err(|_| {
            // SAFETY: nothing else has the group.
            let _ = unsafe { group.release() };
        })?;
        // No other thread makes effects of this kind, so it is the only one.
        let host = self.lasting.0.voices.lock().unwrap().pop();
        self.buses.push(Bus {
            into,
            group,
            effect,
            host: host.expect("just made"),
        });
        Ok(self.buses.last().expect("just pushed"))
    }

    fn connect(
        &self,
        playing: &Playing,
        into: ChannelGroup,
        sound: Sound,
        desc: &PlayDesc,
    ) -> Result<()> {
        let Playing {
            channel,
            group,
            effect,
            ..
        } = playing;
        into.add_group(*group, true)?;
        group.add_dsp(ChannelControl::DSP_HEAD, *effect)?;
        channel.set_mode(Mode::D3)?;
        // FMOD still works out the Doppler effect, and leaves distance and direction to the
        // effect.
        channel.set_3d_level(0.0)?;
        channel.set_3d_attributes(
            Some(vector((desc.position - self.origin).as_vec3())),
            Some(vector(desc.velocity)),
        )?;
        channel.set_3d_min_max_distance(desc.min_distance, 1e4)?;
        channel.set_volume(desc.volume)?;
        if self.due.is_some() {
            let (_, clock) = channel.get_dsp_clock()?;
            channel.set_delay(clock + self.samples(0.0), 0, false)?;
        }
        // Every channel gets all of the sound, for the effect to take the mean of.
        let (_, _, width, _) = sound.get_format()?;
        let width = width.max(1);
        let mut matrix = vec![1.0 / width as f32; self.mix.channels * width as usize];
        let control: &ChannelControl = channel;
        // SAFETY: the matrix has a row for each channel of the mix and a column for each of the
        // sound's.
        let result = unsafe {
            FMOD_ChannelControl_SetMixMatrix(
                (*control).into(),
                matrix.as_mut_ptr(),
                self.mix.channels as i32,
                width,
                width,
            )
        };
        if result != FMOD_RESULT::FMOD_OK {
            return Err(fmod::Error::from(result).into());
        }
        Ok(())
    }

    /// The samples until `seconds` from the frame on, on FMOD's clock.
    fn samples(&self, seconds: f64) -> u64 {
        ((seconds + self.due.unwrap_or(0.0)) * f64::from(self.mix.delays.format.rate)) as u64
    }

    /// Opens the sound file `id` of `archive`, which FMOD then reads as it plays. `mode` is as
    /// FMOD has it: [`CREATE_STREAM`](Mode::CREATE_STREAM) for a long file that plays once at a
    /// time, [`CREATE_COMPRESSED_SAMPLE`](Mode::CREATE_COMPRESSED_SAMPLE) or
    /// [`CREATE_SAMPLE`](Mode::CREATE_SAMPLE) for short ones.
    pub fn load(&mut self, archive: &Arc<Archive>, id: AssetId, mode: Mode) -> Result<Sound> {
        self.files.open(&self.system, archive, id, mode)
    }

    /// Plays `sound`, which a partition of a layout in `archive` places
    /// ([`orr::scene::Partition::sounds`]), as its source has it `time` seconds into the scene.
    /// Returns `None` for one that is over by then. Call it before the [`Self::update`] of the frame that
    /// shows that time.
    pub fn place(
        &mut self,
        archive: &Arc<Archive>,
        sound: &PlacedSound,
        time: f64,
    ) -> Result<Option<Channel>> {
        if sound.stop.is_some_and(|stop| stop <= time.max(sound.start)) {
            return Ok(None);
        }
        let mut mode = Mode::CREATE_STREAM;
        mode |= if sound.looped {
            Mode::LOOP_NORMAL
        } else {
            Mode::LOOP_OFF
        };
        if sound.skip > 0.0 || time > sound.start {
            // To start within an MP3 file, FMOD has to read all of it first.
            mode |= Mode::ACCURATE_TIME;
        }
        let file = self.load(archive, sound.sound, mode)?;
        let placed = self.place_file(file, sound, time);
        if !matches!(placed, Ok(Some(_))) {
            let _ = file.release();
        }
        placed
    }

    fn place_file(
        &mut self,
        file: Sound,
        sound: &PlacedSound,
        time: f64,
    ) -> Result<Option<Channel>> {
        let (rate, _) = file.get_defaults()?;
        let from = sound.skip + (time - sound.start).max(0.0);
        let mut from = (from * f64::from(rate)) as u64;
        if sound.looped {
            // Some files repeat only a part.
            let (first, last) = file.get_loop_points(TimeUnit::PCM, TimeUnit::PCM)?;
            if from > last.into() {
                let (first, last) = (u64::from(first), u64::from(last));
                from = first + (from - first) % (last + 1 - first);
            }
        } else if from >= file.get_length(TimeUnit::PCM)?.into() {
            return Ok(None);
        }
        let channel = if let Some(position) = sound.position {
            self.play(
                file,
                &PlayDesc {
                    position,
                    paused: true,
                    ..Default::default()
                },
            )?
        } else {
            self.system.play_sound(file, None, true)?
        };
        let ready = (|| {
            channel.set_volume(sound.gain)?;
            channel.set_position(from as u32, TimeUnit::PCM)?;
            let (_, now) = channel.get_dsp_clock()?;
            let at = |t: f64| now + self.samples((t - time).max(0.0));
            channel.set_delay(at(sound.start), sound.stop.map_or(0, at), true)?;
            channel.set_paused(false)?;
            fmod::Result::Ok(at(sound.start))
        })();
        let starts = match ready {
            Ok(starts) => starts,
            Err(e) => {
                let _ = channel.stop();
                return Err(e.into());
            }
        };
        if sound.position.is_some()
            && let Some(playing) = self.playing.last_mut()
        {
            playing.starts = Some(starts);
            playing.shared.begins.store(false, Ordering::Relaxed);
        }
        self.files.release_after(channel, file);
        Ok(Some(channel))
    }

    /// Hears `scene` from `ears`, once a frame, after everything that moved was written and the
    /// sounds that moved with it were told. Where you call [`Frame::update_scenes`] yourself, call this
    /// after it, as tracing applies the writes too. It gives FMOD what the GPU has traced since the last
    /// frame, traces this one and runs FMOD's own `update`.
    ///
    /// In a menu or while a scene loads there is none, and sounds play as in the open.
    ///
    /// For an FMOD that writes a [film](Self::film)'s sound, [`Self::mix`] does the rest.
    pub fn update(
        &mut self,
        f: &mut Frame<'_>,
        scene: impl Into<Option<SceneId>>,
        ears: &Ears,
    ) -> Result<()> {
        let attributes = Attributes3D {
            position: vector((ears.position - self.origin).as_vec3()),
            velocity: vector(ears.velocity),
            forward: vector(ears.forward),
            up: vector(ears.up),
        };
        if let Some(studio) = &self.studio {
            studio.set_listener_attributes(0, attributes, None)?;
        } else {
            self.system.set_3d_listener_attributes(
                0,
                Some(attributes.position),
                Some(attributes.velocity),
                Some(attributes.forward),
                Some(attributes.up),
            )?;
        }
        self.ears = *ears;
        let soon = (self.mix.delays.format.rate * SOON) as u64;
        self.playing
            .retain_mut(|p| p.goes_on(self.origin, ears, soon));
        self.buses.retain(Bus::goes_on);
        self.files.release_ended();
        for registry in &self.registries {
            registry
                .voices
                .lock()
                .unwrap()
                .retain(|v| !v.gone.load(Ordering::Relaxed));
        }
        self.mix.delays.trim();
        let voices = self.heeded();
        // A film waits for what this frame traces.
        if self.due.is_none()
            && let Some(heard) = f.heard(self.listener)
        {
            self.hand_over(&heard, &voices);
        }
        let scene = scene.into();
        if scene.is_none() {
            self.here = None;
        }
        for voice in &voices {
            if scene.is_none() {
                *voice.carried.lock().unwrap() = (Carried::open(), true);
                *voice.left.lock().unwrap() = [1.0, 0.0];
                *voice.from.lock().unwrap() = (1.0, Vec3::ZERO);
                // The next scene says anew how it carries.
                voice.traced.store(false, Ordering::Relaxed);
                voice.heard.store(0, Ordering::Relaxed);
            } else if !voice.traced.load(Ordering::Relaxed) {
                self.guess(voice);
            }
            let (straight, bent) = *voice.from.lock().unwrap();
            let mut place = voice.place.lock().unwrap();
            (place.straight, place.bent) = (straight, ears.turn(bent));
        }
        // A film's frames and live ones both go by the sound that FMOD mixed.
        let (mixed, _) = self.system.get_master_channel_group()?.get_dsp_clock()?;
        if let Some(scene) = scene {
            self.trace(f, scene, &voices, mixed)?;
        }
        if mixed.abs_diff(self.counted) >= (self.mix.delays.format.rate * ASKS) as u64 {
            self.counted = mixed;
            voices.iter().for_each(|v| v.count_down());
        }
        match &mut self.due {
            Some(due) => *due += f64::from(f.time().delta),
            None => self.run()?,
        }
        Ok(())
    }

    /// For a film, mixes as much sound as the frame lasts that you have just ended, by its
    /// [`FrameTime::delta`](orr::scene::FrameTime::delta) and however long it took to render. It waits
    /// for what the frame traced, so that a sound starts with the picture it belongs to. Without it a
    /// film has no sound. Live it does nothing.
    pub fn mix(&mut self, renderer: &mut Renderer) -> Result<()> {
        let Some(due) = &mut self.due else {
            return Ok(());
        };
        // Each update mixes a block.
        let Format { rate, block } = self.mix.delays.format;
        let block = block as f64 / f64::from(rate);
        let updates = (*due / block) as u32;
        if updates == 0 {
            return Ok(());
        }
        *due -= f64::from(updates) * block;
        if let Some(heard) = renderer.wait_heard(self.listener)? {
            self.hand_over(&heard, &self.heeded());
        }
        (0..updates).try_for_each(|_| self.run())
    }

    fn run(&self) -> Result<()> {
        match &self.studio {
            Some(studio) => studio.update()?,
            None => self.system.update()?,
        }
        Ok(())
    }

    /// Traces this frame's sounds. FMOD has `mixed` so many samples.
    fn trace(
        &mut self,
        f: &mut Frame<'_>,
        scene: SceneId,
        voices: &[Arc<Shared>],
        mixed: u64,
    ) -> Result<()> {
        let ears = self.ears;
        let mut sources = (self.turns).choose(voices, (f.id(), mixed), self.origin, ears.position);
        sources.push(SoundSource {
            id: HERE,
            position: ears.position,
            radius: ears.radius,
        });
        f.listen(
            self.listener,
            &ListenerDesc {
                scene,
                position: ears.position,
                radius: ears.radius,
                sources: &sources,
            },
        )?;
        Ok(())
    }

    /// Has `voice`, which is yet to be traced, echo as a sound from where the listener is: a room
    /// echoes much the same wherever in it a sound is. One that is left out waits for its trace.
    fn guess(&self, voice: &Shared) {
        if voice.plays() {
            *voice.from.lock().unwrap() = (1.0, Vec3::ZERO);
        }
        if voice.plays()
            && let Some(here) = self.here.clone()
        {
            *voice.left.lock().unwrap() = [1.0, here.loudness];
            *voice.carried.lock().unwrap() = (here, true);
        } else if !voice.sounds() {
            voice.carried.lock().unwrap().1 = false;
        }
    }

    /// Gives the effects of `voices` what `heard` has of their sounds.
    fn hand_over(&mut self, heard: &Heard<'_>, voices: &[Arc<Shared>]) {
        if !self.turns.hear(heard.frame) {
            return;
        }
        let ears = self.ears;
        let Mix { delays, design, .. } = &*self.mix;
        if let Some(heard) = heard.source(HERE) {
            let here = self.here.get_or_insert_default();
            here.loudness = delays.weigh(heard.echoes(), |d| ears.turn(d), &mut here.echoes);
            here.known = Known::Guessed;
        }
        for voice in voices {
            let frame = heard.frame;
            let Some(heard) = heard.source(voice.id) else {
                continue;
            };
            let first = voice.heard.swap(frame, Ordering::Relaxed) == 0;
            let mut carried = {
                let (carried, new) = &mut *voice.carried.lock().unwrap();
                if *new && carried.known == Known::Traced && voice.sounds() {
                    // The mixer takes one a block, which can be longer than a frame.
                    continue;
                }
                *new = false;
                std::mem::take(carried)
            };
            let itself: [f32; echo::BANDS] =
                std::array::from_fn(|b| (heard.direct[b] + heard.around.share[b]).sqrt());
            let through = itself.into_iter().fold(0.0, f32::max);
            let loudness = delays.weigh(heard.echoes(), |d| ears.turn(d), &mut carried.echoes);
            {
                let mut left = voice.left.lock().unwrap();
                let takes = if first || !voice.left_out() {
                    1.0
                } else {
                    TAKES
                };
                let echoes = left[1].powi(2) + (loudness.powi(2) - left[1].powi(2)) * takes;
                *left = [through, echoes.sqrt()];
            }
            let (straight, bent) = (heard.direct.iter().sum(), heard.around.arrival);
            *voice.from.lock().unwrap() = (straight, bent);
            {
                // Before the trace, which the sound may start with in the mixer's next block.
                let mut place = voice.place.lock().unwrap();
                (place.straight, place.bent) = (straight, ears.turn(bent));
            }
            *voice.carried.lock().unwrap() = (
                Carried {
                    known: Known::Traced,
                    direct: Filter::new(itself, design),
                    echoes: carried.echoes,
                    loudness,
                },
                true,
            );
            voice.traced.store(true, Ordering::Relaxed);
        }
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.playing.iter().for_each(Playing::release);
        self.buses.iter().for_each(Bus::release);
        for registry in &self.registries {
            registry.voices.lock().unwrap().clear();
        }
        unregister(self.studio.as_ref());
        if self.owns {
            // While what it has open is still there.
            self.files = Files::default();
            release(self.system);
        }
    }
}

/// How many sounds an FMOD system made here has at once, of which it mixes the loudest.
const CHANNELS: i32 = 1024;
/// The samples a second of a film's sound.
const FILM_RATE: i32 = 48_000;
/// The samples that a film's sound is mixed in at once. What a frame traces counts from the next on, so
/// they are fewer than a frame has.
const FILM_BLOCK: u32 = 256;
/// Held while this makes or ends an FMOD system, which no two threads may at once.
static ALONE: Mutex<()> = Mutex::new(());

/// An FMOD system that `build` starts.
fn own(
    build: impl FnOnce(SystemBuilder) -> fmod::Result<fmod::System>,
) -> fmod::Result<fmod::System> {
    let _alone = ALONE.lock().unwrap();
    // SAFETY: others that make or end one have to see to it that nobody else does.
    build(unsafe { SystemBuilder::new() }?)
}

fn release(system: fmod::System) {
    let _alone = ALONE.lock().unwrap();
    // SAFETY: as in `own`. Nothing is left to do about one that doesn't end.
    let _ = unsafe { system.release() };
}

fn unregister(studio: Option<&studio::System>) {
    if let Some(studio) = studio {
        // SAFETY: FMOD keeps the description of effects that still play, which is never freed.
        let _ = unsafe { studio.unregister_plugin(effect::NAME) };
    }
}

fn vector(v: Vec3) -> Vector {
    Vector {
        x: v.x,
        y: v.y,
        z: v.z,
    }
}

/// The speaker of each channel of `mode`; `None` for a mode that doesn't say.
pub(crate) fn speakers_of(mode: SpeakerMode) -> Option<&'static [Speaker]> {
    use Speaker::{
        BackLeft, BackRight, FrontCenter, FrontLeft, FrontRight, LowFrequency, SurroundLeft,
        SurroundRight, TopBackLeft, TopBackRight, TopFrontLeft, TopFrontRight,
    };
    const ALL: [Speaker; 12] = [
        FrontLeft,
        FrontRight,
        FrontCenter,
        LowFrequency,
        SurroundLeft,
        SurroundRight,
        BackLeft,
        BackRight,
        TopFrontLeft,
        TopFrontRight,
        TopBackLeft,
        TopBackRight,
    ];
    Some(match mode {
        SpeakerMode::Mono => &[FrontCenter],
        SpeakerMode::Stereo => &ALL[..2],
        SpeakerMode::Quad => &[FrontLeft, FrontRight, SurroundLeft, SurroundRight],
        SpeakerMode::Surround => &[
            FrontLeft,
            FrontRight,
            FrontCenter,
            SurroundLeft,
            SurroundRight,
        ],
        SpeakerMode::FivePointOne => &ALL[..6],
        SpeakerMode::SevenPointOne => &ALL[..8],
        SpeakerMode::SevenPointOneFour => &ALL,
        SpeakerMode::Default | SpeakerMode::Raw => return None,
    })
}

/// The speakers of `mode` that play echoes, and how many channels it has.
fn speakers(system: fmod::System, mode: SpeakerMode) -> Result<(Vec<echo::Speaker>, usize)> {
    use Speaker::{LowFrequency, TopBackLeft, TopBackRight, TopFrontLeft, TopFrontRight};
    let speakers = speakers_of(mode).ok_or(Error::NoSpeakers)?;
    assert!(speakers.len() <= MAX_SPEAKERS);
    let mut out = Vec::new();
    for (channel, &speaker) in speakers.iter().enumerate() {
        if speaker == LowFrequency {
            continue;
        }
        let (x, y) = match mode {
            SpeakerMode::Mono => (0.0, 1.0),
            _ => {
                let (x, y, _) = system.get_speaker_position(speaker)?;
                (x, y)
            }
        };
        let level = Vec3::new(x, 0.0, y).normalize_or(Vec3::Z);
        let top = matches!(
            speaker,
            TopFrontLeft | TopFrontRight | TopBackLeft | TopBackRight
        );
        // FMOD says where the speakers overhead are on a map alone. They hang halfway up.
        let direction = if top {
            (level + Vec3::Y).normalize()
        } else {
            level
        };
        out.push(echo::Speaker { channel, direction });
    }
    Ok((out, speakers.len()))
}
