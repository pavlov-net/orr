//! Gives back the light a denoiser takes away, per tile and over the last frames
//! (`regain.slang`).

use std::sync::atomic::{AtomicU32, Ordering};

use orr_gpu::{
    AddressMode, Allocation, CommandList, ComputePipeline, Device, Filter, Hazards, MemoryKind,
    SamplerDesc, ShaderStage, SpecData, Stages, StorageImageIndex, TextureIndex,
};

use crate::Result;
use crate::shaders::regain;

/// Whether [`Regain`] runs, set per variant by the recorder.
pub static REGAIN_TRIAL: AtomicU32 = AtomicU32::new(0);

/// Pixels of the traced image per side of a tile.
const TILE: u32 = 16;

/// Frames a tile remembers: more flicker less and follow a change of light later.
const FRAMES: f32 = 32.0;

/// Frames of no change that a full tile's ratio is held back by.
const PRIOR: f32 = 4.0;

/// The most a pixel is multiplied by, and the inverse of the least.
const MOST: f32 = 2.0;

/// The ranges of luminance a tile holds apart (`RANGES` in `regain.slang`).
const RANGES: u64 = 8;

/// What one frame's pass reads and writes.
pub struct RegainPass {
    /// The pre-exposed radiance the denoiser read.
    pub traced: TextureIndex,
    /// The premultiplied layer it drew over its result, at the traced image's size.
    pub transparency: Option<TextureIndex>,
    /// What it wrote, sampled and to write.
    pub denoised: TextureIndex,
    /// The storage view of [`Self::denoised`].
    pub image: StorageImageIndex,
    /// Previous UV minus current UV, at the traced image's size.
    pub motion: TextureIndex,
    /// The traced image's size.
    pub render: [u32; 2],
    /// The denoised image's size.
    pub output: [u32; 2],
    /// Drops what the tiles remember.
    pub reset: bool,
}

/// The pass and what it remembers of one view.
pub struct Regain {
    device: Device,
    gather: ComputePipeline,
    smooth: ComputePipeline,
    apply: ComputePipeline,
    roots: Allocation<regain::Root>,
    slots: u64,
    /// Both frames' tiles, the blended ones, and what they were made for.
    tiles: Option<([Allocation<[f32; 2]>; 3], [u32; 2])>,
    frame: u64,
}

impl Regain {
    /// A pass for a view rendered with `frames_in_flight`.
    pub fn new(device: &Device, frames_in_flight: u32) -> Result<Self> {
        let pipeline = |entry: &'static str| -> Result<ComputePipeline> {
            let stage = ShaderStage::new(device, &regain::MODULE, entry, SpecData::default())?;
            Ok(device.create_compute_pipeline(&stage, entry)?)
        };
        let slots = u64::from(frames_in_flight.max(1));
        Ok(Self {
            device: device.clone(),
            gather: pipeline("gather")?,
            smooth: pipeline("smooth")?,
            apply: pipeline("apply")?,
            roots: device.gpu_malloc(MemoryKind::Upload, slots, "regain roots")?,
            slots,
            tiles: None,
            frame: 0,
        })
    }

    /// Records the pass, unless [`REGAIN_TRIAL`] leaves it out.
    pub fn record(&mut self, list: &mut CommandList<'_>, pass: &RegainPass) -> Result<()> {
        if REGAIN_TRIAL.load(Ordering::Relaxed) == 0 {
            return Ok(());
        }
        let tile = TILE;
        let grid = pass.render.map(|e| e.div_ceil(tile));
        let key = grid;
        let mut reset = pass.reset;
        if self.tiles.as_ref().is_none_or(|(_, k)| *k != key) {
            let count = u64::from(grid[0]) * u64::from(grid[1]) * RANGES;
            let make = || {
                self.device
                    .gpu_malloc(MemoryKind::DeviceLocal, count, "regain tiles")
            };
            self.tiles = Some(([make()?, make()?, make()?], key));
            reset = true;
        }
        let tiles = &self.tiles.as_ref().expect("made above").0;
        let now = (self.frame % 2) as usize;
        let slot = self.frame % self.slots;
        self.frame += 1;
        self.roots.as_mut_slice().expect("regain roots")[slot as usize] = regain::Root {
            before: tiles[1 - now].gpu(),
            after: tiles[now].gpu(),
            traced: pass.traced,
            denoised: pass.denoised,
            motion: pass.motion,
            linear: self.device.sampler(&SamplerDesc {
                mag: Filter::Linear,
                min: Filter::Linear,
                mip: Filter::Nearest,
                address: [AddressMode::ClampToEdge; 3],
                ..SamplerDesc::default()
            })?,
            image: pass.image,
            sizes: [
                pass.render[0],
                pass.render[1],
                pass.output[0],
                pass.output[1],
            ],
            columns: grid[0],
            rows: grid[1],
            tile,
            frames: FRAMES,
            prior: PRIOR,
            most: MOST,
            shown: tiles[2].gpu(),
            transparency: pass.transparency.unwrap_or(TextureIndex::NONE),
            _pad0: 0,
            reset: u32::from(reset),
        };
        let root = self.roots.gpu().offset(slot);
        list.begin_pass("regain", false);
        list.dispatch(
            &self.gather,
            root,
            [grid[0].div_ceil(4), grid[1].div_ceil(4), 1],
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(
            &self.smooth,
            root,
            [grid[0].div_ceil(4), grid[1].div_ceil(4), 1],
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(
            &self.apply,
            root,
            [pass.output[0].div_ceil(8), pass.output[1].div_ceil(8), 1],
        );
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        Ok(())
    }
}
