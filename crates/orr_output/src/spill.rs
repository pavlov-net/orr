//! Experiment: hands what rare bright pixels have to those around them before a denoiser reads the
//! image (`spill.slang`).

use std::sync::atomic::{AtomicU32, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, Hazards, MemoryKind, ShaderStage, SpecData,
    Stages, StorageImageIndex, TextureIndex,
};

use crate::Result;
use crate::shaders::spill;

/// Pixels that light moves at most, 0 for no pass, and how many hundredths of the mean around it a
/// pixel keeps at most; and how many hundredths of pre-exposed luminance it keeps over that mean at
/// most, 0 for no such limit. A denoiser that averages in a bounded scale darkens noise more the
/// brighter it is.
pub static SPILL_TRIAL: [AtomicU32; 3] =
    [AtomicU32::new(0), AtomicU32::new(200), AtomicU32::new(0)];

/// The images of one frame, all of one size.
pub struct SpillPass {
    /// The radiance the denoiser reads.
    pub traced: StorageImageIndex,
    /// Its diffuse albedo, sampled.
    pub diffuse: TextureIndex,
    /// Its specular albedo, sampled.
    pub specular: TextureIndex,
    /// Its normals and roughness, sampled.
    pub normals: TextureIndex,
    /// Its depth, sampled.
    pub depth: TextureIndex,
    /// Their size.
    pub size: [u32; 2],
}

/// The pass of one view.
pub struct Spill {
    device: Device,
    take: ComputePipeline,
    give: ComputePipeline,
    roots: Allocation<spill::Root>,
    slots: u64,
    frame: u64,
    taken: Option<(Allocation<[f32; 4]>, [u32; 2])>,
}

impl Spill {
    /// The pass for a view rendered with `frames_in_flight`.
    pub fn new(device: &Device, frames_in_flight: u32) -> Result<Self> {
        let pipeline = |entry: &'static str| -> Result<ComputePipeline> {
            let stage = ShaderStage::new(device, &spill::MODULE, entry, SpecData::default())?;
            Ok(device.create_compute_pipeline(&stage, entry)?)
        };
        let slots = u64::from(frames_in_flight.max(1));
        Ok(Self {
            device: device.clone(),
            take: pipeline("take")?,
            give: pipeline("give")?,
            roots: device.gpu_malloc(MemoryKind::Upload, slots, "spill roots")?,
            slots,
            frame: 0,
            taken: None,
        })
    }

    /// Records the pass, unless [`SPILL_TRIAL`] leaves it out.
    pub fn record(&mut self, list: &mut CommandList<'_>, pass: &SpillPass) -> Result<()> {
        let [radius, most, over] = SPILL_TRIAL.each_ref().map(|t| t.load(Ordering::Relaxed));
        if radius == 0 {
            return Ok(());
        }
        let size = pass.size;
        if self.taken.as_ref().is_none_or(|(_, s)| *s != size) {
            let count = u64::from(size[0]) * u64::from(size[1]);
            let memory = self
                .device
                .gpu_malloc(MemoryKind::DeviceLocal, count, "spill taken")?;
            self.taken = Some((memory, size));
        }
        let (taken, _) = self.taken.as_ref().expect("made above");
        self.frame += 1;
        let at = self.frame % self.slots;
        self.roots.as_mut_slice().expect("spill roots")[at as usize] = spill::Root {
            taken: taken.gpu().cast(),
            size: [size[0], size[1], 0, 0],
            image: pass.traced,
            diffuse: pass.diffuse,
            specular: pass.specular,
            normals: pass.normals,
            depth: pass.depth,
            radius: radius as i32,
            most: most as f32 / 100.0,
            over: over as f32 / 100.0,
            _pad1: 0,
            _pad2: 0,
        };
        let root = self.roots.gpu().offset(at);
        let groups = [size[0].div_ceil(8), size[1].div_ceil(8), 1];
        list.begin_pass("spill", false);
        list.dispatch(&self.take, root, groups);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&self.give, root, groups);
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        Ok(())
    }
}
