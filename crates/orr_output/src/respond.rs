//! Experiment: tells ray reconstruction to follow its input faster after lights changed
//! (`respond.slang`).

use std::sync::atomic::{AtomicU32, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, Format, Hazards, MemoryKind, ShaderStage,
    SpecData, Stages, StorageImageIndex, Texture, TextureDesc, TextureMemory, TextureUsage,
    ViewDesc,
};
use orr_scene::LIGHTS_CHANGED;

use crate::Result;
use crate::shaders::respond;

/// The mask's value in percent, as an `i32`'s bits, 0 for no mask; the frames after a change of
/// lights that it is on for, 0 for always; and whether the history drops at a change instead.
pub static RESPOND_TRIAL: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];

/// Whether the history drops in `frame`.
pub fn drops_history(frame: u64) -> bool {
    RESPOND_TRIAL[2].load(Ordering::Relaxed) != 0
        && LIGHTS_CHANGED.load(Ordering::Relaxed) == frame + 1
}

/// One view's mask.
pub struct Respond {
    pipeline: ComputePipeline,
    roots: Allocation<respond::Root>,
    slots: u64,
    texture: Texture,
    store: StorageImageIndex,
}

impl Respond {
    /// A mask at the traced image's size, for a view rendered with `frames_in_flight`.
    pub fn new(device: &Device, render: [u32; 2], frames_in_flight: u32) -> Result<Self> {
        let stage = ShaderStage::new(device, &respond::MODULE, "main", SpecData::default())?;
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let texture = device.create_texture(
            &TextureDesc::d2(Format::R16Float, render[0], render[1], usage),
            TextureMemory::Dedicated,
            "responsivity",
        )?;
        let store =
            device.write_storage(device.alloc_image_slot()?, &texture, &ViewDesc::default());
        let slots = u64::from(frames_in_flight.max(1));
        Ok(Self {
            pipeline: device.create_compute_pipeline(&stage, "respond")?,
            roots: device.gpu_malloc(MemoryKind::Upload, slots, "respond roots")?,
            slots,
            texture,
            store,
        })
    }

    /// The mask's size.
    pub fn render(&self) -> [u32; 2] {
        let [w, h, _] = self.texture.desc().extent;
        [w, h]
    }

    /// Fills the mask for `frame`, or gives none where the trial is off.
    pub fn record(&mut self, list: &mut CommandList<'_>, frame: u64) -> Option<&Texture> {
        let [percent, frames] = [0, 1].map(|k| RESPOND_TRIAL[k].load(Ordering::Relaxed));
        if percent == 0 {
            return None;
        }
        let changed = LIGHTS_CHANGED.load(Ordering::Relaxed);
        let since = (frame + 1).saturating_sub(changed);
        let on = frames == 0 || changed != 0 && since < u64::from(frames);
        let [width, height] = self.render();
        let slot = frame % self.slots;
        self.roots.as_mut_slice().expect("respond roots")[slot as usize] = respond::Root {
            mask: self.store,
            value: if on {
                percent.cast_signed() as f32 / 100.0
            } else {
                0.0
            },
            width,
            height,
        };
        list.begin_pass("respond", false);
        list.dispatch(
            &self.pipeline,
            self.roots.gpu().offset(slot),
            [width.div_ceil(8), height.div_ceil(8), 1],
        );
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        Some(&self.texture)
    }
}
