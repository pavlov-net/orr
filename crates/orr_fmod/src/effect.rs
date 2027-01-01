//! The effect FMOD mixes a sound in space with, in place of its own spatializer.
//!
//! FMOD calls these functions from two sides: the mixer's thread plays, and the threads that
//! create, place and release sounds do the rest. Only the mixer touches an instance's [`Voice`],
//! and what both sides use is in its [`Shared`].

use std::cell::UnsafeCell;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr::null_mut;
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use fmod::sys::*;
use fmod::{SpeakerMode, Utf8CStr};
use orr::math::Vec3;
use orr::scene::Heard;

use crate::audio::speakers_of;
use crate::direct::Design;
use crate::echo::{Delays, Format, Left};
use crate::voice::{CHANNELS, Carried, Host, Place, Shared, Voice};

/// What the effect is called, in FMOD Studio too.
pub(crate) const NAME: &Utf8CStr = fmod::c!("orr spatializer");

/// Its parameters, by index: where the sound is and the distances it fades between, which FMOD
/// Studio sets, how loud the effect leaves it, which FMOD reads to tell which sounds to drop first,
/// and how far what sounds reaches from its position, in m.
const ATTRIBUTES: c_int = 0;
const ATTENUATION: c_int = 1;
const GAIN: c_int = 2;
const SIZE: c_int = 3;

/// The mix the effects of a system play into.
pub(crate) struct Mix {
    pub(crate) delays: Delays,
    pub(crate) design: Design,
    pub(crate) mode: FMOD_SPEAKERMODE,
    pub(crate) channels: usize,
    /// Whether nothing traces its sounds, which then play as in the open.
    pub(crate) open: bool,
}

/// Where the effects of a kind get their mix.
enum Source {
    /// An [`Audio`](crate::Audio) has it. None can be made once that is gone.
    Game(Weak<Mix>),
    /// FMOD Studio's own window, which has no scene. The first effect makes it.
    Studio(Mutex<Option<Arc<Mix>>>),
}

impl Source {
    /// # Safety
    ///
    /// `state` is that of an effect FMOD is making.
    unsafe fn mix(&self, state: *mut FMOD_DSP_STATE) -> Result<Arc<Mix>, FMOD_RESULT> {
        let made = match self {
            Self::Game(mix) => return mix.upgrade().ok_or(FMOD_RESULT::FMOD_ERR_UNINITIALIZED),
            Self::Studio(made) => made,
        };
        // SAFETY: as the caller says.
        let (format, mode) = unsafe { format(state) }?;
        let speakers = SpeakerMode::try_from(mode).ok().and_then(speakers_of);
        let channels = speakers.ok_or(FMOD_RESULT::FMOD_ERR_UNSUPPORTED)?.len();
        let mut made = made.lock().unwrap();
        let same = |m: &&Arc<Mix>| m.mode == mode && m.delays.format == format;
        if let Some(mix) = made.as_ref().filter(same) {
            return Ok(Arc::clone(mix));
        }
        let mix = Arc::new(Mix {
            delays: Delays::new(format, Heard::ECHO_SECONDS, Vec::new()),
            design: Design::new(format.rate),
            mode,
            channels,
            open: true,
        });
        Ok(Arc::clone(made.insert(mix)))
    }
}

/// How FMOD mixes, and for which speakers.
///
/// # Safety
///
/// `state` is that of an effect FMOD is making.
unsafe fn format(state: *mut FMOD_DSP_STATE) -> Result<(Format, FMOD_SPEAKERMODE), FMOD_RESULT> {
    const MISSING: FMOD_RESULT = FMOD_RESULT::FMOD_ERR_INTERNAL;
    let (mut rate, mut block) = (0, 0);
    let (mut mode, mut output) = (FMOD_SPEAKERMODE_DEFAULT, FMOD_SPEAKERMODE_DEFAULT);
    // SAFETY: FMOD fills the functions, which write to what they get.
    let results = unsafe {
        let functions = &*(*state).functions;
        [
            functions.getsamplerate.ok_or(MISSING)?(state, &raw mut rate),
            functions.getblocksize.ok_or(MISSING)?(state, &raw mut block),
            functions.getspeakermode.ok_or(MISSING)?(state, &raw mut mode, &raw mut output),
        ]
    };
    if let Some(failed) = results.into_iter().find(|r| *r != FMOD_RESULT::FMOD_OK) {
        return Err(failed);
    }
    let format = Format {
        rate: rate as f32,
        block: block as usize,
    };
    Ok((format, mode))
}

/// Where the effects of one kind enter what they share, a `T`.
pub(crate) struct Registry<T = Shared> {
    source: Source,
    pub(crate) voices: Mutex<Vec<Arc<T>>>,
}

impl<T> Registry<T> {
    /// It is never freed, as FMOD doesn't say when it last reads it.
    fn new(source: Source) -> &'static Self {
        Box::leak(Box::new(Self {
            source,
            voices: Mutex::default(),
        }))
    }
}

/// How many effects have been made.
static MADE: AtomicU64 = AtomicU64::new(0);

struct Instance {
    mix: Arc<Mix>,
    shared: Arc<Shared>,
    /// Whether to start over with the next block.
    restart: AtomicBool,
    /// An `FMOD_DSP_PARAMETER_OVERALLGAIN`, as `f32` bits.
    gain: [AtomicU32; 2],
    voice: UnsafeCell<Voice>,
}

fn text<const N: usize>(s: &CStr) -> [c_char; N] {
    let mut out = [0; N];
    for (o, c) in out[..N - 1].iter_mut().zip(s.to_bytes()) {
        *o = *c as c_char;
    }
    out
}

/// The effect's description, for FMOD to make effects that play into `mix`, and the registry they
/// enter themselves in. Neither is ever freed, as FMOD doesn't say when it last reads them.
pub(crate) fn description(mix: &Arc<Mix>) -> (&'static Registry, *mut FMOD_DSP_DESCRIPTION) {
    describe(Source::Game(Arc::downgrade(mix)))
}

/// The same effect's for a program without an [`Audio`](crate::Audio).
pub(crate) fn plugin() -> *mut FMOD_DSP_DESCRIPTION {
    describe(Source::Studio(Mutex::default())).1
}

fn describe(source: Source) -> (&'static Registry, *mut FMOD_DSP_DESCRIPTION) {
    let mut parameters = [FMOD_DSP_PARAMETER_DESC::default(); 4];
    let data = |name, about: &'static CStr, kind: c_int| FMOD_DSP_PARAMETER_DESC {
        type_: FMOD_DSP_PARAMETER_TYPE_DATA,
        name: text(name),
        label: text(c""),
        description: about.as_ptr(),
        __bindgen_anon_1: FMOD_DSP_PARAMETER_DESC__bindgen_ty_1 {
            datadesc: FMOD_DSP_PARAMETER_DESC_DATA { datatype: kind },
        },
    };
    parameters[ATTRIBUTES as usize] = data(
        c"3D Attributes",
        c"Where the sound is",
        FMOD_DSP_PARAMETER_DATA_TYPE_3DATTRIBUTES,
    );
    parameters[ATTENUATION as usize] = data(
        c"Attenuation",
        c"Up to what distance the sound gets louder",
        FMOD_DSP_PARAMETER_DATA_TYPE_ATTENUATION_RANGE,
    );
    parameters[GAIN as usize] = data(
        c"Overall Gain",
        c"How loud the effect leaves the sound",
        FMOD_DSP_PARAMETER_DATA_TYPE_OVERALLGAIN,
    );
    parameters[SIZE as usize] = FMOD_DSP_PARAMETER_DESC {
        type_: FMOD_DSP_PARAMETER_TYPE_FLOAT,
        name: text(c"Size"),
        label: text(c"m"),
        description: c"How far what sounds reaches from its position".as_ptr(),
        __bindgen_anon_1: FMOD_DSP_PARAMETER_DESC__bindgen_ty_1 {
            floatdesc: FMOD_DSP_PARAMETER_DESC_FLOAT {
                min: 0.01,
                max: 100.0,
                defaultval: 0.2,
                ..Default::default()
            },
        },
    };
    let parameters: Vec<_> = (parameters.into_iter())
        .map(|desc| std::ptr::from_mut(Box::leak(Box::new(desc))))
        .collect();
    let registry = Registry::new(source);
    let description = Box::leak(Box::new(FMOD_DSP_DESCRIPTION {
        pluginsdkversion: FMOD_PLUGIN_SDK_VERSION,
        name: text(NAME.as_ref()),
        version: 0x0001_0000,
        numinputbuffers: 1,
        numoutputbuffers: 1,
        create: Some(create),
        release: Some(release),
        reset: Some(reset),
        process: Some(process),
        numparameters: parameters.len() as c_int,
        paramdesc: parameters.leak().as_mut_ptr(),
        setparameterfloat: Some(set_float),
        setparameterdata: Some(set_data),
        getparameterfloat: Some(get_float),
        getparameterdata: Some(get_data),
        userdata: std::ptr::from_ref(registry).cast_mut().cast(),
        ..Default::default()
    }));
    (registry, description)
}

/// # Safety
///
/// `state` is one that [`create`] filled.
unsafe fn instance<'a>(state: *mut FMOD_DSP_STATE) -> &'a Instance {
    // SAFETY: as the caller says.
    unsafe { &*(*state).plugindata.cast::<Instance>() }
}

/// What the description of `state` has for it.
///
/// # Safety
///
/// `state` is that of an effect FMOD is making, whose user data is a `Registry<T>` for good.
unsafe fn registry<T>(
    state: *mut FMOD_DSP_STATE,
) -> Result<(&'static Registry<T>, Arc<Mix>), FMOD_RESULT> {
    let mut registry = null_mut();
    // SAFETY: FMOD fills the functions, and for the rest as the caller says.
    let registry: &'static Registry<T> = unsafe {
        let get = (*(*state).functions).getuserdata;
        let get = get.ok_or(FMOD_RESULT::FMOD_ERR_INTERNAL)?;
        match get(state, &raw mut registry) {
            FMOD_RESULT::FMOD_OK => &*registry.cast(),
            e => return Err(e),
        }
    };
    // SAFETY: as the caller says.
    Ok((registry, unsafe { registry.source.mix(state) }?))
}

unsafe extern "C" fn create(state: *mut FMOD_DSP_STATE) -> FMOD_RESULT {
    // SAFETY: `description` made what describes it.
    let (registry, mix) = match unsafe { registry::<Shared>(state) } {
        Ok(found) => found,
        Err(e) => return e,
    };
    let id = MADE.fetch_add(1, Ordering::Relaxed);
    let shared = Arc::new(Shared::new(id));
    // Nothing else would take them out.
    if let Source::Game(_) = registry.source {
        registry.voices.lock().unwrap().push(Arc::clone(&shared));
    }
    let voice = Voice::new(&mix.delays);
    let instance = Box::new(Instance {
        shared,
        restart: AtomicBool::new(mix.open),
        mix,
        gain: [AtomicU32::new(1f32.to_bits()), AtomicU32::new(0)],
        voice: UnsafeCell::new(voice),
    });
    // SAFETY: the state is this instance's own.
    unsafe { (*state).plugindata = Box::into_raw(instance).cast() };
    FMOD_RESULT::FMOD_OK
}

unsafe extern "C" fn release(state: *mut FMOD_DSP_STATE) -> FMOD_RESULT {
    // SAFETY: `create` made it, and FMOD releases it once, when nothing else uses it.
    let mut instance = unsafe { Box::from_raw((*state).plugindata.cast::<Instance>()) };
    instance.voice.get_mut().give_back(&instance.mix.delays);
    instance.shared.gone.store(true, Ordering::Relaxed);
    FMOD_RESULT::FMOD_OK
}

unsafe extern "C" fn reset(state: *mut FMOD_DSP_STATE) -> FMOD_RESULT {
    // SAFETY: as `instance` asks.
    unsafe { instance(state) }
        .restart
        .store(true, Ordering::Relaxed);
    FMOD_RESULT::FMOD_OK
}

unsafe extern "C" fn process(
    state: *mut FMOD_DSP_STATE,
    length: c_uint,
    input: *const FMOD_DSP_BUFFER_ARRAY,
    output: *mut FMOD_DSP_BUFFER_ARRAY,
    idle: FMOD_BOOL,
    operation: FMOD_DSP_PROCESS_OPERATION,
) -> FMOD_RESULT {
    // SAFETY: as `instance` asks.
    let instance = unsafe { instance(state) };
    // SAFETY: only this function takes the voice, and only the mixer calls it.
    let voice = unsafe { &mut *instance.voice.get() };
    let Mix {
        delays,
        mode,
        channels,
        open,
        ..
    } = &*instance.mix;
    let idle: bool = idle.into();
    if operation == FMOD_DSP_PROCESS_QUERY {
        let shared = &instance.shared;
        let restarts = instance.restart.swap(false, Ordering::Relaxed)
            | shared.stopped.swap(false, Ordering::Relaxed);
        // FMOD also resets an effect before its first sound, which may be traced by then.
        let again = restarts && voice.began();
        let sounds = !idle || (voice.lingers() && !again);
        shared.mixed.store(Shared::LATELY, Ordering::Relaxed);
        shared.fed.store(!idle, Ordering::Relaxed);
        let ended = shared.sounds.swap(sounds, Ordering::Relaxed) && !sounds;
        if ended || again {
            // Who knows where the next sound will be.
            shared.traced.store(false, Ordering::Relaxed);
            voice.clear();
        }
        if *open && (ended || restarts) {
            *shared.carried.lock().unwrap() = (Carried::open(), true);
        }
        // SAFETY: FMOD passes one buffer each way, as the description says.
        unsafe {
            (*output).speakermode = *mode;
            *(*output).buffernumchannels = *channels as c_int;
            *(*output).bufferchannelmask = 0;
        }
        if !sounds {
            return FMOD_RESULT::FMOD_ERR_DSP_SILENCE;
        }
        shared.begins.store(false, Ordering::Relaxed);
        return FMOD_RESULT::FMOD_OK;
    }
    let frames = length as usize;
    // SAFETY: the output has the channels that the query asked for, and the input those it says.
    let (input, width, output) = unsafe {
        let width = *(*input).buffernumchannels as usize;
        let samples = *(*input).buffers;
        let input = if idle || samples.is_null() {
            &[][..]
        } else {
            slice::from_raw_parts(samples, frames * width)
        };
        (
            input,
            width,
            slice::from_raw_parts_mut(*(*output).buffers, frames * channels),
        )
    };
    debug_assert_eq!(
        frames, delays.format.block,
        "FMOD mixes blocks of one length"
    );
    let mono = |out: &mut [f32]| {
        if input.is_empty() {
            out.fill(0.0);
        } else {
            for (o, frame) in out.iter_mut().zip(input.chunks_exact(width)) {
                *o = frame.iter().sum::<f32>() / width as f32;
            }
        }
    };
    voice.play(
        &instance.shared,
        delays,
        mono,
        output,
        *channels,
        |place, gains| {
            // SAFETY: FMOD fills its functions.
            let pan = unsafe { (*(*(*state).functions).pan).summonotosurroundmatrix };
            let Some(pan) = pan else { return };
            for (speakers, first, direction, extent, gain) in directions(place, *mode) {
                let mut some = [0.0; CHANNELS];
                // SAFETY: it writes one gain per channel.
                let result = unsafe {
                    pan(
                        state,
                        speakers,
                        direction,
                        extent,
                        0.0,
                        gain,
                        1,
                        some.as_mut_ptr(),
                    )
                };
                if result == FMOD_RESULT::FMOD_OK {
                    (gains[first..].iter_mut().zip(some)).for_each(|(g, s)| *g += s);
                }
            }
        },
    );
    FMOD_RESULT::FMOD_OK
}

/// An effect that plays what sounds that are over leave, after all that still sound.
struct Lasting {
    mix: Arc<Mix>,
    host: Arc<Host>,
    left: UnsafeCell<Left>,
}

/// The description of the effect for a group that other groups with [`description`]'s play into.
pub(crate) fn lasting(mix: &Arc<Mix>) -> (&'static Registry<Host>, *mut FMOD_DSP_DESCRIPTION) {
    let registry = Registry::new(Source::Game(Arc::downgrade(mix)));
    let description = Box::leak(Box::new(FMOD_DSP_DESCRIPTION {
        pluginsdkversion: FMOD_PLUGIN_SDK_VERSION,
        name: text(c"orr echoes"),
        version: 0x0001_0000,
        numinputbuffers: 1,
        numoutputbuffers: 1,
        create: Some(create_lasting),
        release: Some(release_lasting),
        process: Some(process_lasting),
        userdata: std::ptr::from_ref(registry).cast_mut().cast(),
        ..Default::default()
    }));
    (registry, description)
}

unsafe extern "C" fn create_lasting(state: *mut FMOD_DSP_STATE) -> FMOD_RESULT {
    // SAFETY: `lasting` made what describes it.
    let (registry, mix) = match unsafe { registry::<Host>(state) } {
        Ok(found) => found,
        Err(e) => return e,
    };
    let host = Arc::new(Host::default());
    registry.voices.lock().unwrap().push(Arc::clone(&host));
    let lasting = Box::new(Lasting {
        mix,
        host,
        left: UnsafeCell::default(),
    });
    // SAFETY: the state is this instance's own.
    unsafe { (*state).plugindata = Box::into_raw(lasting).cast() };
    FMOD_RESULT::FMOD_OK
}

unsafe extern "C" fn release_lasting(state: *mut FMOD_DSP_STATE) -> FMOD_RESULT {
    // SAFETY: `create_lasting` made it, and FMOD releases it once, when nothing else uses it.
    drop(unsafe { Box::from_raw((*state).plugindata.cast::<Lasting>()) });
    FMOD_RESULT::FMOD_OK
}

unsafe extern "C" fn process_lasting(
    state: *mut FMOD_DSP_STATE,
    length: c_uint,
    input: *const FMOD_DSP_BUFFER_ARRAY,
    output: *mut FMOD_DSP_BUFFER_ARRAY,
    idle: FMOD_BOOL,
    operation: FMOD_DSP_PROCESS_OPERATION,
) -> FMOD_RESULT {
    // SAFETY: `create_lasting` made it, and only the mixer takes what is left.
    let (lasting, left) = unsafe {
        let lasting = &*(*state).plugindata.cast::<Lasting>();
        (lasting, &mut *lasting.left.get())
    };
    let Lasting { mix, host, .. } = lasting;
    let idle: bool = idle.into();
    if operation == FMOD_DSP_PROCESS_QUERY {
        // SAFETY: FMOD passes one buffer each way, as the description says.
        unsafe {
            (*output).speakermode = mix.mode;
            *(*output).buffernumchannels = mix.channels as c_int;
            *(*output).bufferchannelmask = 0;
        }
        let sounds = left.sounds();
        host.sounds.store(sounds, Ordering::Relaxed);
        return if idle && !sounds {
            FMOD_RESULT::FMOD_ERR_DSP_SILENCE
        } else {
            FMOD_RESULT::FMOD_OK
        };
    }
    let samples = length as usize * mix.channels;
    // SAFETY: the output has the channels that the query asked for, and the input those it says.
    let (input, output) = unsafe {
        let (from, width) = (*(*input).buffers, *(*input).buffernumchannels as usize);
        let whole = !idle && !from.is_null() && width == mix.channels;
        (
            whole.then(|| slice::from_raw_parts(from, samples)),
            slice::from_raw_parts_mut(*(*output).buffers, samples),
        )
    };
    match input {
        Some(input) => output.copy_from_slice(input),
        None => output.fill(0.0),
    }
    left.play(&mix.delays, output, mix.channels);
    // FMOD plays the groups that play into this one first, so what they leave has played up to the end of
    // this block.
    for rest in host.takes.lock().unwrap().drain(..) {
        left.take(&mix.delays, rest);
    }
    FMOD_RESULT::FMOD_OK
}

/// The circles of speakers that play what comes from `place`, in a mix for `mode`: each circle's
/// own mode and first channel, the direction the sound has on it, clockwise from the front, the
/// angle it takes up, both in degrees, and how loud the circle plays.
fn directions(
    place: &Place,
    mode: FMOD_SPEAKERMODE,
) -> impl Iterator<Item = (FMOD_SPEAKERMODE, usize, f32, f32, f32)> {
    /// How high up the speakers overhead are.
    const TOP: f32 = std::f32::consts::FRAC_PI_4;
    let r = place.relative;
    let direction = r.x.atan2(r.z).to_degrees();
    let size = 2.0 * (place.size / r.length().max(1e-3)).atan();
    // What is above or below a circle comes from all around it, the more so the closer it is to
    // the middle. Sound that comes evenly from an angle `x` has a mean direction `sin(x / 2) /
    // (x / 2)` long. This gives the angle at which that is `out`, how far from the middle its
    // place is, to within 0.03.
    let extent = move |out: f32| {
        size.max(4.0 * out.clamp(0.0, 1.0).powf(0.75).acos())
            .to_degrees()
    };
    let height = r.y.atan2(r.x.hypot(r.z));
    let (ground, top) = if mode == FMOD_SPEAKERMODE_7POINT1POINT4 && height > 0.0 {
        let up = (height / TOP).min(1.0) * std::f32::consts::FRAC_PI_2;
        let out = height.cos() / TOP.cos();
        (
            (up < std::f32::consts::FRAC_PI_2).then(|| (extent(1.0), up.cos())),
            Some((FMOD_SPEAKERMODE_QUAD, 8, direction, extent(out), up.sin())),
        )
    } else {
        (Some((extent(height.cos()), 1.0)), None)
    };
    let ground = ground.map(|(extent, gain)| (mode, 0, direction, extent, gain));
    ground.into_iter().chain(top)
}

unsafe extern "C" fn set_data(
    state: *mut FMOD_DSP_STATE,
    index: c_int,
    data: *mut c_void,
    length: c_uint,
) -> FMOD_RESULT {
    // SAFETY: as `instance` asks.
    let instance = unsafe { instance(state) };
    let mut place = instance.shared.place.lock().unwrap();
    let length = length as usize;
    if index == ATTRIBUTES && length >= size_of::<FMOD_DSP_PARAMETER_3DATTRIBUTES>() {
        // SAFETY: a parameter of this type holds this.
        let at = unsafe {
            data.cast::<FMOD_DSP_PARAMETER_3DATTRIBUTES>()
                .read_unaligned()
        };
        let (relative, world) = (at.relative.position, at.absolute.position);
        place.relative = Vec3::new(relative.x, relative.y, relative.z);
        // FMOD turns what a right-handed system is given around for effects.
        place.world = Vec3::new(world.x, world.y, -world.z);
    } else if index == ATTENUATION && length >= size_of::<FMOD_DSP_PARAMETER_ATTENUATION_RANGE>() {
        // SAFETY: a parameter of this type holds this.
        let range = unsafe {
            data.cast::<FMOD_DSP_PARAMETER_ATTENUATION_RANGE>()
                .read_unaligned()
        };
        place.reference = range.min.max(0.01);
    } else {
        return FMOD_RESULT::FMOD_ERR_INVALID_PARAM;
    }
    FMOD_RESULT::FMOD_OK
}

unsafe extern "C" fn get_data(
    state: *mut FMOD_DSP_STATE,
    index: c_int,
    data: *mut *mut c_void,
    length: *mut c_uint,
    _: *mut c_char,
) -> FMOD_RESULT {
    if index != GAIN {
        return FMOD_RESULT::FMOD_ERR_INVALID_PARAM;
    }
    // SAFETY: as `instance` asks; an atomic has the layout of its value.
    unsafe {
        let Instance { shared, gain, .. } = instance(state);
        shared.asked.store(Shared::LATELY, Ordering::Relaxed);
        for (o, v) in gain.iter().zip(shared.gains()) {
            o.store(v.to_bits(), Ordering::Relaxed);
        }
        *data = gain.as_ptr().cast_mut().cast();
        *length = size_of::<FMOD_DSP_PARAMETER_OVERALLGAIN>() as c_uint;
    }
    FMOD_RESULT::FMOD_OK
}

unsafe extern "C" fn set_float(
    state: *mut FMOD_DSP_STATE,
    index: c_int,
    value: f32,
) -> FMOD_RESULT {
    if index != SIZE {
        return FMOD_RESULT::FMOD_ERR_INVALID_PARAM;
    }
    // SAFETY: as `instance` asks.
    unsafe { instance(state) }.shared.place.lock().unwrap().size = value;
    FMOD_RESULT::FMOD_OK
}

unsafe extern "C" fn get_float(
    state: *mut FMOD_DSP_STATE,
    index: c_int,
    value: *mut f32,
    _: *mut c_char,
) -> FMOD_RESULT {
    if index != SIZE {
        return FMOD_RESULT::FMOD_ERR_INVALID_PARAM;
    }
    // SAFETY: as `instance` asks.
    unsafe { *value = instance(state).shared.place.lock().unwrap().size };
    FMOD_RESULT::FMOD_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::echo::tests::{FORMAT, stereo};

    unsafe extern "C" fn userdata(
        state: *mut FMOD_DSP_STATE,
        out: *mut *mut c_void,
    ) -> FMOD_RESULT {
        // SAFETY: the test passes the description here, as FMOD keeps it behind its own pointer.
        unsafe { *out = (*(*state).instance.cast::<FMOD_DSP_DESCRIPTION>()).userdata };
        FMOD_RESULT::FMOD_OK
    }

    /// Plays all in the left channel for what is on the left, and the other way around.
    unsafe extern "C" fn pan(
        _: *mut FMOD_DSP_STATE,
        mode: FMOD_SPEAKERMODE,
        direction: f32,
        _: f32,
        _: f32,
        gain: f32,
        hop: c_int,
        out: *mut f32,
    ) -> FMOD_RESULT {
        assert_eq!((mode, hop), (FMOD_SPEAKERMODE_STEREO, 1));
        // SAFETY: stereo has two channels.
        unsafe {
            *out = if direction < 0.0 { gain } else { 0.0 };
            *out.add(1) = gain - *out;
        }
        FMOD_RESULT::FMOD_OK
    }

    /// A sound overhead comes from everywhere at once, and from the speakers there if the mix has
    /// any.
    #[test]
    fn sound_overhead_has_no_side() {
        let circles = |relative, mode| -> Vec<_> {
            let place = Place {
                relative,
                size: 0.01,
                ..Place::default()
            };
            directions(&place, mode).collect()
        };
        let close = |a: f32, b: f32| (a - b).abs() < 2.0;
        let (flat, tall) = (FMOD_SPEAKERMODE_STEREO, FMOD_SPEAKERMODE_7POINT1POINT4);
        for mode in [flat, tall] {
            let [(m, 0, to, extent, gain)] = circles(Vec3::X * 3.0, mode)[..1] else {
                panic!("no circle at ear height");
            };
            assert_eq!((m, to, gain), (mode, 90.0, 1.0));
            assert!(extent < 1.0);
        }
        for y in [-3.0, 3.0] {
            let over = circles(Vec3::new(1e-4, y, 0.0), flat);
            assert!(close(over[0].3, 360.0), "{over:?}");
        }
        let [(m, 8, to, extent, gain)] = circles(Vec3::new(2.0, 2.0, 0.0), tall)[..] else {
            panic!("halfway up, sound comes from the speakers there alone");
        };
        assert_eq!((m, to), (FMOD_SPEAKERMODE_QUAD, 90.0));
        assert!(close(extent, 0.0) && close(gain, 1.0));
    }

    /// What FMOD calls of the effect, in the order FMOD's manual gives, with FMOD played by this
    /// test.
    #[test]
    fn fmod_plays_a_sound_through_the_effect() {
        const OK: FMOD_RESULT = FMOD_RESULT::FMOD_OK;
        let mix = Arc::new(Mix {
            delays: stereo(FORMAT),
            design: Design::new(FORMAT.rate),
            mode: FMOD_SPEAKERMODE_STEREO,
            channels: 2,
            open: false,
        });
        let (registry, description) = description(&mix);
        let mut pans = FMOD_DSP_STATE_PAN_FUNCTIONS {
            summonomatrix: None,
            sumstereomatrix: None,
            sumsurroundmatrix: None,
            summonotosurroundmatrix: Some(pan),
            sumstereotosurroundmatrix: None,
            getrolloffgain: None,
        };
        let mut functions = FMOD_DSP_STATE_FUNCTIONS {
            getuserdata: Some(userdata),
            pan: &raw mut pans,
            ..Default::default()
        };
        let mut state = FMOD_DSP_STATE {
            instance: description.cast(),
            functions: &raw mut functions,
            ..Default::default()
        };
        let state = &raw mut state;
        // SAFETY: the calls are as FMOD makes them.
        unsafe {
            let effect = &*description;
            assert_eq!(effect.create.unwrap()(state), OK);
            let shared = Arc::clone(&registry.voices.lock().unwrap()[0]);

            // FMOD gives a right-handed system's positions turned around.
            let at = |x, z| FMOD_3D_ATTRIBUTES {
                position: FMOD_VECTOR { x, y: 0.0, z },
                ..Default::default()
            };
            let mut attributes = FMOD_DSP_PARAMETER_3DATTRIBUTES {
                relative: at(-1.0, 0.0),
                absolute: at(6.0, 7.0),
            };
            let size = size_of_val(&attributes) as c_uint;
            let set = effect.setparameterdata.unwrap();
            assert_eq!(set(state, 0, (&raw mut attributes).cast(), size), OK);
            let mut range = FMOD_DSP_PARAMETER_ATTENUATION_RANGE {
                min: 0.5,
                max: 50.0,
            };
            assert_eq!(set(state, 1, (&raw mut range).cast(), 8), OK);
            assert_eq!(effect.setparameterfloat.unwrap()(state, 3, 0.5), OK);
            let place = *shared.place.lock().unwrap();
            assert_eq!(place.world, Vec3::new(6.0, 0.0, -7.0));
            assert_eq!((place.reference, place.size), (0.5, 0.5));

            let (mut samples, mut heard) = ([0.5f32; 2048], [9.0f32; 2048]);
            let (mut wide, mut asked) = (2, 0);
            let (mut mask, mut asked_mask) = (0, 9);
            let (mut from, mut to) = (samples.as_mut_ptr(), heard.as_mut_ptr());
            let input = FMOD_DSP_BUFFER_ARRAY {
                numbuffers: 1,
                buffernumchannels: &raw mut wide,
                bufferchannelmask: &raw mut mask,
                buffers: &raw mut from,
                speakermode: FMOD_SPEAKERMODE_STEREO,
            };
            let mut output = FMOD_DSP_BUFFER_ARRAY {
                numbuffers: 1,
                buffernumchannels: &raw mut asked,
                bufferchannelmask: &raw mut asked_mask,
                buffers: &raw mut to,
                speakermode: FMOD_SPEAKERMODE_DEFAULT,
            };
            let output = &raw mut output;
            let run = |idle: bool, operation| {
                let process = effect.process.unwrap();
                process(
                    state,
                    1024,
                    &raw const input,
                    output,
                    idle.into(),
                    operation,
                )
            };
            let silence = FMOD_RESULT::FMOD_ERR_DSP_SILENCE;
            assert_eq!(run(true, FMOD_DSP_PROCESS_QUERY), silence);
            assert!(!shared.sounds());
            // A sound keeps the trace that came before it started.
            shared.traced.store(true, Ordering::Relaxed);
            assert_eq!(effect.reset.unwrap()(state), OK);
            assert_eq!(run(false, FMOD_DSP_PROCESS_QUERY), OK);
            assert!(shared.traced.load(Ordering::Relaxed));
            assert_eq!(run(false, FMOD_DSP_PROCESS_PERFORM), OK);
            assert_eq!(
                (asked, asked_mask, (*output).speakermode),
                (2, 0, FMOD_SPEAKERMODE_STEREO)
            );
            // So near it doesn't wait to be traced. Half as loud 1 m away as at the 0.5 m that FMOD
            // said, on the left.
            assert!(
                heard
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|f| f[0] == 0.25 && f[1] == 0.0)
            );
            assert!(shared.sounds());

            let (mut gain, mut length) = (null_mut(), 0);
            let get = effect.getparameterdata.unwrap();
            assert_eq!(
                get(state, 2, &raw mut gain, &raw mut length, null_mut()),
                OK
            );
            assert_eq!(length as usize, size_of::<FMOD_DSP_PARAMETER_OVERALLGAIN>());
            assert_eq!(
                (*gain.cast::<FMOD_DSP_PARAMETER_OVERALLGAIN>()).linear_gain,
                0.5
            );
            // FMOD asks for it also where it leaves the sound out of the mix.
            shared.place.lock().unwrap().reference /= 2.0;
            assert_eq!(
                get(state, 2, &raw mut gain, &raw mut length, null_mut()),
                OK
            );
            assert_eq!(
                (*gain.cast::<FMOD_DSP_PARAMETER_OVERALLGAIN>()).linear_gain,
                0.25
            );

            // It plays on for as long as echoes could, and then rests.
            let blocks = (0..1000).take_while(|_| {
                let plays = run(true, FMOD_DSP_PROCESS_QUERY) == OK;
                plays && run(true, FMOD_DSP_PROCESS_PERFORM) == OK
            });
            let seconds = blocks.count() as f32 * 1024.0 / 48e3;
            assert!((2.0..4.0).contains(&seconds), "{seconds}");
            assert!(!shared.sounds());

            // One that FMOD left out is traced for as long as FMOD asks how loud it is.
            shared.asked.store(0, Ordering::Relaxed);
            assert!(!shared.heeded());
            let asks = get(state, 2, &raw mut gain, &raw mut length, null_mut());
            assert!(asks == OK && shared.heeded());

            // FMOD says nothing of one that is stopped at once, and its echoes are gone when it plays
            // again.
            assert_eq!(run(false, FMOD_DSP_PROCESS_QUERY), OK);
            assert_eq!(run(false, FMOD_DSP_PROCESS_PERFORM), OK);
            (0..Shared::LATELY).for_each(|_| shared.count_down());
            assert!(!shared.heeded());
            assert_eq!(run(true, FMOD_DSP_PROCESS_QUERY), silence);
            assert_eq!(effect.release.unwrap()(state), OK);
            assert!(shared.gone.load(Ordering::Relaxed));
        }
    }
}
