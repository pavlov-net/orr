//! How the scene carries sound to a listener: what each source's sound loses in what stands
//! between, and its echoes. [`crate::Frame::listen`] traces them on the GPU a little every frame,
//! and [`crate::Scenes::heard`] gives the newest that has come back.

use std::collections::VecDeque;

use orr_gpu::{Allocation, Device, MemoryKind};
use orr_math::DVec3;
use orr_pack::sound::{BANDS, SoundMaterial};

use crate::shaders::sound::{
    BIN_SECONDS, BLOCKS, PATHS, SOURCE_VALUES, STEPS, SoundHeardGpu, SoundSourceGpu,
    SoundValuesGpu, SoundVertex,
};
use crate::{PipelineId, Result, SceneId, SoundEcho};

/// How long a frame's estimate takes to fade from what [`Heard`] gives, in seconds: long enough
/// that noise stays below what a listener notices, and short beside a step to another room.
const FADE_SECONDS: f32 = 0.2;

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
    /// At most as many as the listener was made for, each with an id of its own.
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

    /// What it hears of each source the frame traced.
    pub fn sources(&self) -> impl ExactSizeIterator<Item = HeardSource<'a>> {
        let Self { kept, .. } = *self;
        (self.sources.iter().zip(self.slots)).map(|(id, slot)| {
            let SoundHeardGpu { direct, echoes, .. } = &kept[*slot as usize];
            HeardSource {
                id: *id,
                direct: *direct,
                echoes,
            }
        })
    }

    /// What it hears of source `id`; `None` if the frame didn't trace it.
    pub fn source(&self, id: u64) -> Option<HeardSource<'a>> {
        self.sources().find(|s| s.id == id)
    }
}

/// What a listener hears of a source.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct HeardSource<'a> {
    /// [`SoundSource::id`].
    pub id: u64,
    /// The share of the energy that comes straight to the listener through the walls and the air
    /// between, by band of [`BANDS`]. What the distance takes is not in it: 1 in a clear view nearby.
    pub direct: [f32; 8],
    /// The echoes by when they arrive after the source sounds, [`Heard::ECHO_SECONDS`] each.
    pub echoes: &'a [SoundEcho],
}

/// The pass's kernels and what it knows of materials.
pub(crate) struct SoundKernels {
    pub(crate) clear: PipelineId,
    pub(crate) direct: PipelineId,
    pub(crate) walk: PipelineId,
    pub(crate) connect: PipelineId,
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
    /// The last frame that traced it.
    frame: u64,
    /// The frames in a row it was traced in.
    frames: u32,
    /// The world position of the render space the vertices are in.
    origin: DVec3,
    /// By slot, a source and the frames it has been traced in.
    slots: Vec<Option<(u64, u32)>>,
}

/// A listener's GPU memory and its results on their way back.
pub(crate) struct Listener {
    capacity: u32,
    pub(crate) vertices: [Allocation<SoundVertex>; 2],
    pub(crate) bins: Allocation<f32>,
    pub(crate) kept: Allocation<SoundHeardGpu>,
    now: Kept,
    pending: VecDeque<Pending>,
    latest: Option<Pending>,
    spare: Vec<Allocation<SoundHeardGpu>>,
}

/// A frame of a listener, as its root states it.
pub(crate) struct Turn {
    pub(crate) blocks: u32,
    pub(crate) shift: [f32; 4],
    pub(crate) sources: Vec<SoundSourceGpu>,
}

impl Listener {
    pub(crate) fn new(device: &Device, capacity: u32) -> Result<Self> {
        let vertices =
            |name| device.gpu_malloc(MemoryKind::DeviceLocal, u64::from(PATHS * STEPS), name);
        let slots = u64::from(capacity.max(1));
        Ok(Self {
            capacity,
            vertices: [vertices("sound paths")?, vertices("sound paths before")?],
            bins: device.gpu_malloc(
                MemoryKind::DeviceLocal,
                slots * u64::from(SOURCE_VALUES),
                "sound sums",
            )?,
            kept: device.gpu_malloc(MemoryKind::DeviceLocal, slots, "sound heard")?,
            now: Kept::default(),
            pending: VecDeque::new(),
            latest: None,
            spare: Vec::new(),
        })
    }

    /// Takes `desc` as frame `frame`, `seconds` after the one before, whose render space has its
    /// origin at the world position `origin`.
    pub(crate) fn turn(
        &mut self,
        frame: u64,
        seconds: f32,
        desc: &ListenerDesc<'_>,
        origin: DVec3,
    ) -> Result<Turn> {
        if desc.sources.len() > self.capacity as usize {
            return Err(crate::Error::Capacity {
                what: "sources of a listener",
                capacity: self.capacity,
            });
        }
        assert!(
            self.pending.back().is_none_or(|p| p.frame != frame),
            "a listener listens once a frame"
        );
        let now = &mut self.now;
        if now.scene != Some(desc.scene) || now.frame + 1 != frame {
            *now = Kept {
                scene: Some(desc.scene),
                slots: vec![None; self.capacity as usize],
                ..Kept::default()
            };
        }
        now.frame = frame;
        now.frames = now.frames.saturating_add(1);
        let shift = (now.origin - origin).as_vec3().extend(0.0).to_array();
        now.origin = origin;
        for slot in &mut now.slots {
            slot.take_if(|(id, _)| desc.sources.iter().all(|s| s.id != *id));
        }
        let fade = 1.0 - (-seconds / FADE_SECONDS).exp();
        let sources = desc.sources.iter().map(|s| {
            let held = now
                .slots
                .iter()
                .position(|k| k.is_some_and(|(id, _)| id == s.id));
            let slot = held
                .or_else(|| now.slots.iter().position(Option::is_none))
                .expect("no more sources than slots");
            let frames = now.slots[slot].map_or(1, |(_, n)| n.saturating_add(1));
            now.slots[slot] = Some((s.id, frames));
            SoundSourceGpu {
                position: (s.position - origin).as_vec3().to_array(),
                radius: s.radius,
                alpha: fade.max(1.0 / frames as f32),
                slot: slot as u32,
                _pad: [0; 2],
            }
        });
        Ok(Turn {
            blocks: now.frames.min(BLOCKS),
            shift,
            sources: sources.collect(),
        })
    }

    /// Where frame `frame` copies [`Self::kept`] to, what it hears of `sources` at their slots in
    /// `turn`.
    pub(crate) fn readback(
        &mut self,
        device: &Device,
        frame: u64,
        sources: &[SoundSource],
        turn: &Turn,
    ) -> Result<orr_gpu::GpuPtr<SoundHeardGpu>> {
        let kept = match self.spare.pop() {
            Some(a) => a,
            None => device.gpu_malloc(
                MemoryKind::Readback,
                u64::from(self.capacity.max(1)),
                "sound readback",
            )?,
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
