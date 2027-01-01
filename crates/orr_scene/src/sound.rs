//! How the scene carries sound to a listener: what each source's sound loses in what stands
//! between, what bends around that, and its echoes. [`crate::Frame::listen`] traces them on the GPU
//! a little every frame, and [`crate::Scenes::heard`] gives the newest that has come back.

use std::collections::VecDeque;

use orr_gpu::{Allocation, Device, MemoryKind};
use orr_math::{DVec3, Vec3};
use orr_pack::sound::{BANDS, SoundMaterial};

use crate::shaders::sound::{
    BIN_SECONDS, BINS, BLOCKS, PATHS, SOURCE_VALUES, SPEED, STEPS, SoundHeardGpu, SoundSourceGpu,
    SoundValuesGpu, SoundVertex, SoundWay,
};
use crate::{PipelineId, Result, SceneId};

/// How long a frame's estimate takes to fade from what [`Heard`] gives, in seconds: long enough
/// that noise stays below what a listener notices, and short beside a step to another room.
const FADE_SECONDS: f32 = 0.2;
/// The same for what bends around: it has no noise, and only a change of way has to fade.
const WAY_FADE_SECONDS: f32 = 0.05;

/// A frame that comes sooner than this after the last trace, in seconds, traces nothing: what is
/// heard fades over many times as long, and gains nothing from a picture of more frames.
const LEAST_SECONDS: f32 = 0.011;

/// How many sources a listener has room for at first.
const ROOM: u32 = 16;

/// A point sound is heard at, with the sources heard there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ListenerId(pub u32);

/// What a listener hears in a frame.
#[derive(Clone, Copy, Debug)]
pub struct ListenerDesc<'a> {
    /// Must be listed in the frame.
    pub scene: SceneId,
    /// World position.
    pub position: DVec3,
    /// m: geometry nearer to [`Self::position`] than this is the listener's own, which sound
    /// passes.
    pub radius: f32,
    /// Each with an id of its own.
    pub sources: &'a [SoundSource],
}

/// Something that sounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundSource {
    /// Tells it apart from frame to frame.
    pub id: u64,
    /// World position.
    pub position: DVec3,
    /// m: how far what sounds reaches from [`Self::position`], above 0. Sound passes geometry
    /// within it, and a larger source goes behind a corner more gradually.
    pub radius: f32,
}

/// What a listener hears, as a completed frame left it.
#[derive(Clone, Copy, Debug)]
pub struct Heard<'a> {
    /// The frame.
    pub frame: u64,
    sources: &'a [u64],
    /// By source, which of `kept` is its own.
    slots: &'a [u32],
    kept: &'a [SoundHeardGpu],
}

impl<'a> Heard<'a> {
    /// How long each of [`HeardSource::echoes`] lasts, in seconds.
    pub const ECHO_SECONDS: f32 = BIN_SECONDS;
    /// How many of [`HeardSource::echoes`] a source has.
    pub const ECHOES: usize = BINS as usize;
    /// The speed of sound, in m/s.
    pub const SPEED: f32 = SPEED;

    /// What it hears of each source the frame traced.
    pub fn sources(&self) -> impl ExactSizeIterator<Item = HeardSource<'a>> {
        let heard = *self;
        (0..heard.sources.len()).map(move |i| heard.at(i))
    }

    /// What it hears of source `id`; `None` if the frame didn't trace it.
    pub fn source(&self, id: u64) -> Option<HeardSource<'a>> {
        Some(self.at(self.sources.iter().position(|s| *s == id)?))
    }

    fn at(&self, i: usize) -> HeardSource<'a> {
        let heard = &self.kept[self.slots[i] as usize];
        HeardSource {
            id: self.sources[i],
            direct: heard.direct,
            around: SoundAround {
                share: heard.around.share,
                arrival: heard.around.arrival.into(),
            },
            heard,
        }
    }
}

/// What a listener hears of a source.
#[derive(Clone, Copy, Debug)]
pub struct HeardSource<'a> {
    /// [`SoundSource::id`].
    pub id: u64,
    /// The share of the energy that comes straight to the listener through the walls and the air
    /// between, by band of [`BANDS`]. What the distance takes is not in it: 1 in a clear view nearby.
    pub direct: [f32; 8],
    /// What bends around what stands between, along the shortest way. The further it turns there, the
    /// less is left, of high bands most. It comes on top of [`Self::direct`], and is nothing in a
    /// clear view.
    pub around: SoundAround,
    heard: &'a SoundHeardGpu,
}

impl<'a> HeardSource<'a> {
    /// The echoes by how long after the sound itself they arrive, [`Heard::ECHO_SECONDS`] each. The
    /// sound itself counts as arriving after a straight way at 343 m/s, blocked or not.
    pub fn echoes(&self) -> impl ExactSizeIterator<Item = SoundEcho> + Clone + use<'a> {
        self.heard.echoes.iter().map(|e| SoundEcho {
            energy: e.energy,
            arrival: e.arrival.into(),
        })
    }
}

/// The sound of a source that reaches a listener around what stands between.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SoundAround {
    /// By band of [`BANDS`], the share of the energy that would arrive in a clear view.
    pub share: [f32; 8],
    /// The direction it comes from in world axes, times the shares of all bands added up.
    pub arrival: Vec3,
}

/// The echoes of a source that arrive at a listener in one stretch of time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SoundEcho {
    /// By band of [`BANDS`], the energy beside that of the source's own sound 1 m away in the open.
    pub energy: [f32; 8],
    /// The direction they come from in world axes, times the energy of all bands: shorter the more
    /// they come from all around.
    pub arrival: Vec3,
}

/// The pass's kernels and what it knows of materials.
pub(crate) struct SoundKernels {
    pub(crate) clear: PipelineId,
    pub(crate) direct: PipelineId,
    pub(crate) walk: PipelineId,
    pub(crate) connect: PipelineId,
    pub(crate) bend: PipelineId,
    pub(crate) resolve: PipelineId,
    pub(crate) values: Allocation<SoundValuesGpu>,
    /// What air takes by band.
    pub(crate) air: [[f32; 4]; 2],
}

/// What a frame heard, to read once it completes.
struct Pending {
    frame: u64,
    sources: Vec<u64>,
    slots: Vec<u32>,
    kept: Allocation<SoundHeardGpu>,
}

/// What carries a listener from one frame to the next.
#[derive(Default)]
struct Kept {
    scene: Option<SceneId>,
    /// The last frame it listened in.
    frame: u64,
    /// How often it was traced since it began to listen in every frame.
    times: u32,
    /// The seconds since the last time.
    seconds: f32,
    /// The world position of the render space the vertices are in.
    origin: DVec3,
    /// By slot of [`Room::kept`], a source and how often it has been traced.
    slots: Vec<Option<(u64, u32)>>,
}

/// A listener's GPU memory and its results on their way back.
pub(crate) struct Listener {
    pub(crate) vertices: [Allocation<SoundVertex>; 2],
    pub(crate) room: Room,
    now: Kept,
    pending: VecDeque<Pending>,
    latest: Option<Pending>,
    spare: Vec<Allocation<SoundHeardGpu>>,
}

/// What a listener has on the GPU for each slot of [`Kept::slots`].
pub(crate) struct Room {
    /// Of the trace under way.
    pub(crate) bins: Allocation<f32>,
    pub(crate) found: Allocation<u32>,
    /// From one trace to the next.
    pub(crate) kept: Allocation<SoundHeardGpu>,
    pub(crate) ways: Allocation<SoundWay>,
}

impl Room {
    fn new(device: &Device, sources: u32) -> Result<Self> {
        let sources = u64::from(sources);
        let local = MemoryKind::DeviceLocal;
        Ok(Self {
            bins: device.gpu_malloc(local, sources * u64::from(SOURCE_VALUES), "sound sums")?,
            found: device.gpu_malloc(local, sources, "sound ways found")?,
            kept: device.gpu_malloc(local, sources, "sound heard")?,
            ways: device.gpu_malloc(local, sources, "sound ways")?,
        })
    }
}

/// A frame of a listener, as its root states it.
pub(crate) struct Turn {
    /// How often it was traced before.
    pub(crate) times: u32,
    pub(crate) blocks: u32,
    pub(crate) shift: [f32; 4],
    pub(crate) sources: Vec<SoundSourceGpu>,
}

impl Listener {
    pub(crate) fn new(device: &Device) -> Result<Self> {
        let vertices =
            |name| device.gpu_malloc(MemoryKind::DeviceLocal, u64::from(PATHS * STEPS), name);
        Ok(Self {
            vertices: [vertices("sound paths")?, vertices("sound paths before")?],
            room: Room::new(device, ROOM)?,
            now: Kept::default(),
            pending: VecDeque::new(),
            latest: None,
            spare: Vec::new(),
        })
    }

    /// Makes room for `sources`. What [`Self::room`] kept before is to be copied into it.
    pub(crate) fn reserve(&mut self, device: &Device, sources: u32) -> Result<Option<Room>> {
        if u64::from(sources) <= self.room.kept.len() {
            return Ok(None);
        }
        let new = Room::new(device, sources.next_power_of_two())?;
        Ok(Some(std::mem::replace(&mut self.room, new)))
    }

    /// Takes `desc` as frame `frame`, `seconds` after the one before, whose render space has its
    /// origin at the world position `origin`. `None` where it needs no trace.
    pub(crate) fn turn(
        &mut self,
        frame: u64,
        seconds: f32,
        desc: &ListenerDesc<'_>,
        origin: DVec3,
    ) -> Option<Turn> {
        let now = &mut self.now;
        assert!(
            now.scene.is_none() || now.frame != frame,
            "a listener listens once a frame"
        );
        if now.scene != Some(desc.scene) || now.frame + 1 != frame {
            *now = Kept {
                scene: Some(desc.scene),
                ..Kept::default()
            };
        }
        now.slots.resize(self.room.kept.len() as usize, None);
        now.frame = frame;
        now.seconds += seconds;
        let known = |s: &SoundSource| now.slots.iter().flatten().any(|(id, _)| *id == s.id);
        let soon = now.times > 0 && now.seconds > 0.0 && now.seconds < LEAST_SECONDS;
        if soon && desc.sources.iter().all(known) {
            return None;
        }
        let seconds = std::mem::take(&mut now.seconds);
        let times = now.times;
        now.times = times.saturating_add(1);
        let shift = (now.origin - origin).as_vec3().extend(0.0).to_array();
        now.origin = origin;
        for slot in &mut now.slots {
            slot.take_if(|(id, _)| desc.sources.iter().all(|s| s.id != *id));
        }
        let fade = |over: f32| 1.0 - (-seconds / over).exp();
        let sources = desc.sources.iter().map(|s| {
            let held = now
                .slots
                .iter()
                .position(|k| k.is_some_and(|(id, _)| id == s.id));
            let slot = held
                .or_else(|| now.slots.iter().position(Option::is_none))
                .expect("no more sources than slots");
            let times = now.slots[slot].map_or(1, |(_, n)| n.saturating_add(1));
            now.slots[slot] = Some((s.id, times));
            SoundSourceGpu {
                position: (s.position - origin).as_vec3().to_array(),
                radius: s.radius,
                alpha: fade(FADE_SECONDS).max(1.0 / times as f32),
                way_alpha: fade(WAY_FADE_SECONDS).max(1.0 / times as f32),
                slot: slot as u32,
                _pad: 0,
            }
        });
        Some(Turn {
            times,
            blocks: now.times.min(BLOCKS),
            shift,
            sources: sources.collect(),
        })
    }

    /// Where frame `frame` copies [`Room::kept`] to, what it hears of `sources` at their slots in
    /// `turn`.
    pub(crate) fn readback(
        &mut self,
        device: &Device,
        frame: u64,
        sources: &[SoundSource],
        turn: &Turn,
    ) -> Result<orr_gpu::GpuPtr<SoundHeardGpu>> {
        // One from before the room grew is too short.
        let fits = |a: &_| Allocation::len(a) == self.room.kept.len();
        let kept = match self.spare.pop().filter(fits) {
            Some(a) => a,
            None => {
                device.gpu_malloc(MemoryKind::Readback, self.room.kept.len(), "sound readback")?
            }
        };
        let at = kept.gpu();
        self.pending.push_back(Pending {
            frame,
            sources: sources.iter().map(|s| s.id).collect(),
            slots: turn.sources.iter().map(|s| s.slot).collect(),
            kept,
        });
        Ok(at)
    }

    /// Takes back frame `frame`, which did not trace it whole.
    pub(crate) fn lost(&mut self, frame: u64) {
        if self.now.frame == frame {
            self.now = Kept::default();
        }
        self.pending.pop_back_if(|p| p.frame == frame);
    }

    /// Takes back every frame in flight, one of which the GPU did not run whole.
    pub(crate) fn remake(&mut self) {
        self.now = Kept::default();
        self.pending.clear();
    }

    /// Starts over where it last heard scene `id`, which is going.
    pub(crate) fn forget(&mut self, id: SceneId) {
        if self.now.scene == Some(id) {
            self.now = Kept::default();
        }
    }

    /// Takes what the frames up to `completed` heard, for [`Self::heard`] to give the newest.
    pub(crate) fn completed(&mut self, completed: u64) {
        while let Some(p) = self.pending.pop_front_if(|p| p.frame <= completed) {
            self.spare.extend(self.latest.replace(p).map(|p| p.kept));
        }
    }

    /// The last frame in flight that traced for it.
    pub(crate) fn pending(&self) -> Option<u64> {
        self.pending.back().map(|p| p.frame)
    }

    pub(crate) fn heard(&self) -> Option<Heard<'_>> {
        let p = self.latest.as_ref()?;
        Some(Heard {
            frame: p.frame,
            sources: &p.sources,
            slots: &p.slots,
            kept: p.kept.as_slice().expect("readback memory"),
        })
    }
}

/// What each [`SoundMaterial`] does to sound, by its value.
pub(crate) fn sound_values() -> [SoundValuesGpu; SoundMaterial::ALL.len()] {
    SoundMaterial::ALL.map(|m| {
        let v = m.values();
        SoundValuesGpu {
            absorption: v.absorption,
            scattering: v.scattering,
            density: v.density,
            thickness: v.thickness,
            _pad: 0.0,
        }
    })
}

/// What air takes of the energy of sound of `f` Hz, per meter, at `celsius` and a relative humidity
/// of `humidity`, at sea level (ISO 9613-1:1993, equations 3 to 5 and B.3).
fn air_loss(f: f64, celsius: f64, humidity: f64) -> f64 {
    let t = celsius + 273.15;
    let t20 = t / 293.15;
    let saturation = 10f64.powf(-6.8346 * (273.16 / t).powf(1.261) + 4.6151);
    let h = 100.0 * humidity * saturation;
    let oxygen = 24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h);
    let nitrogen =
        t20.powf(-0.5) * (9.0 + 280.0 * h * (-4.170 * (t20.powf(-1.0 / 3.0) - 1.0)).exp());
    let relaxed = 0.01275 * (-2239.1 / t).exp() / (oxygen + f * f / oxygen)
        + 0.1068 * (-3352.0 / t).exp() / (nitrogen + f * f / nitrogen);
    let amplitude = f * f * (1.84e-11 * t20.sqrt() + t20.powf(-2.5) * relaxed);
    2.0 * amplitude
}

/// [`air_loss`] by band, in a mild room.
pub(crate) fn room_air() -> [[f32; 4]; 2] {
    bytemuck::cast(BANDS.map(|f| air_loss(f64::from(f), 20.0, 0.5) as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ISO 9613-2:1996, table 2, three digits at the exact midbands: $10^{0.3 k}$ kHz.
    #[test]
    fn air_takes_what_the_standard_lists() {
        for (celsius, humidity, listed) in [
            (20.0, 0.7, [0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6]),
            (10.0, 0.7, [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0]),
            (15.0, 0.2, [0.3, 0.6, 1.2, 2.7, 8.2, 28.2, 88.8, 202.0]),
        ] {
            for (k, listed) in (-4..).zip(listed) {
                let f = 1000.0 * 10f64.powf(0.3 * f64::from(k));
                let db = 1000.0 * 10.0 * air_loss(f, celsius, humidity) / 10f64.ln();
                let step: f64 = if listed < 100.0 { 0.1 } else { 1.0 };
                assert!(
                    (db - listed).abs() <= 0.501 * step,
                    "{f} Hz at {celsius} °C: {db} dB/km, listed {listed}"
                );
            }
        }
    }
}
