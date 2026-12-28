//! Experiment: gives back the light a denoiser takes away, per tile and over the last frames
//! (`regain.slang`).

use std::sync::atomic::{AtomicU32, Ordering};

use orr_gpu::{
    AddressMode, Allocation, CommandList, ComputePipeline, Device, Filter, Hazards, MemoryKind,
    SamplerDesc, ShaderStage, SpecData, Stages, StorageImageIndex, TextureIndex,
};

use crate::Result;
use crate::shaders::regain;

/// Experiment: stops the pre-exposure may be off a view's exposure before it steps, 0 to follow the
/// exposure every frame, as it did.
pub static HOLD_TRIAL: AtomicU32 = AtomicU32::new(0);
/// Experiment: the bits of what the pre-exposure is of the exposure, in stops.
pub static SHIFT_TRIAL: AtomicU32 = AtomicU32::new(0);

pub(crate) fn hold_trial() -> f32 {
    HOLD_TRIAL.load(Ordering::Relaxed) as f32
}

pub(crate) fn pre_scale_trial() -> f32 {
    f32::from_bits(SHIFT_TRIAL.load(Ordering::Relaxed)).exp2()
}

/// Frames a tile remembers, 0 for no pass; pixels per side of a tile; frames of no change that its
/// ratio is held back by; the most it multiplies by, in percent; and whether tiles blend with those
/// around them; and the change of light after which a tile forgets, in hundredths of a stop;
/// the most a traced pixel counts, in times the light around it; and the most one frame's ratio
/// counts, in percent, 0 for no limit; and the pixels per side over which the luminance is averaged
/// that chooses a pixel's range, 4 or 8, or 0 for its own;
/// and the frames of light that a tile compares its own with to see a change, 0 for all it remembers;
/// and whether the cheap version runs, which works on blocks of pixels.
pub static REGAIN_TRIAL: [AtomicU32; 11] = [
    AtomicU32::new(0),
    AtomicU32::new(16),
    AtomicU32::new(4),
    AtomicU32::new(200),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
];

/// What a tile holds (`SLOTS` in `regain.slang`).
const SLOTS: u64 = 9;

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
    soften: ComputePipeline,
    gather: ComputePipeline,
    remember: ComputePipeline,
    smooth: ComputePipeline,
    apply: ComputePipeline,
    gather_blocks: ComputePipeline,
    gather_tiles: ComputePipeline,
    gain_blocks: ComputePipeline,
    apply_blocks: ComputePipeline,
    roots: Allocation<regain::Root>,
    slots: u64,
    /// Both frames' tiles, the blended ones, this frame's sums, the blocks, and what they were made for.
    tiles: Option<(
        [Allocation<[f32; 2]>; 4],
        Allocation<f32>,
        Allocation<[f32; 4]>,
        [u32; 3],
    )>,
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
            soften: pipeline("soften")?,
            gather: pipeline("gather")?,
            remember: pipeline("remember")?,
            smooth: pipeline("smooth")?,
            apply: pipeline("apply")?,
            gather_blocks: pipeline("gather_blocks")?,
            gather_tiles: pipeline("gather_tiles")?,
            gain_blocks: pipeline("gain_blocks")?,
            apply_blocks: pipeline("apply_blocks")?,
            roots: device.gpu_malloc(MemoryKind::Upload, slots, "regain roots")?,
            slots,
            tiles: None,
            frame: 0,
        })
    }

    /// Records the pass, unless [`REGAIN_TRIAL`] leaves it out.
    pub fn record(&mut self, list: &mut CommandList<'_>, pass: &RegainPass) -> Result<()> {
        let [
            frames,
            tile,
            prior,
            most,
            wide,
            change,
            pixel,
            frame,
            block,
            level,
            fast,
        ] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|k| REGAIN_TRIAL[k].load(Ordering::Relaxed));
        if frames == 0 {
            // What a later frame would find is old.
            self.tiles = None;
            return Ok(());
        }
        let grid = pass.render.map(|e| e.div_ceil(tile));
        let key = [grid[0], grid[1], tile];
        let mut reset = pass.reset;
        if self.tiles.as_ref().is_none_or(|(_, _, _, k)| *k != key) {
            let count = u64::from(grid[0]) * u64::from(grid[1]) * SLOTS;
            let make = || {
                self.device
                    .gpu_malloc(MemoryKind::DeviceLocal, count, "regain tiles")
            };
            // As for blocks of 4 pixels, the smallest.
            let blocks = u64::from(grid[0] * tile / 4) * u64::from(grid[1] * tile / 4);
            let soft =
                self.device
                    .gpu_malloc(MemoryKind::DeviceLocal, blocks, "regain luminance")?;
            let means = self
                .device
                .gpu_malloc(MemoryKind::DeviceLocal, blocks, "regain blocks")?;
            self.tiles = Some(([make()?, make()?, make()?, make()?], soft, means, key));
            reset = true;
        }
        let (tiles, soft, means, _) = self.tiles.as_ref().expect("made above");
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
            frames: frames as f32,
            prior: prior as f32,
            most: most as f32 / 100.0,
            shown: tiles[if wide != 0 { 2 } else { now }].gpu(),
            // Hundredths of a stop; 10000 more for a change to darker alone.
            change: match change {
                10000.. => -((change - 10000) as f32) / 100.0,
                _ => change as f32 / 100.0,
            },
            pixel: pixel as f32,
            frame: frame as f32 / 100.0,
            block,
            transparency: pass.transparency.unwrap_or(TextureIndex::NONE),
            fresh: tiles[3].gpu(),
            soft: soft.gpu(),
            blocks: means.gpu(),
            gains: soft.gpu(),
            level_frames: if level == 0 { frames } else { level } as f32,
            reset: u32::from(reset),
        };
        let root = self.roots.gpu().offset(slot);
        list.begin_pass("regain", false);
        let fast = fast != 0 && block != 0;
        let blocks = pass.render.map(|e| e.div_ceil(block.max(1)).div_ceil(8));
        if fast {
            list.dispatch(&self.gather_blocks, root, [blocks[0], blocks[1], 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        } else if block != 0 {
            list.dispatch(&self.soften, root, [blocks[0], blocks[1], 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        list.dispatch(
            if fast {
                &self.gather_tiles
            } else {
                &self.gather
            },
            root,
            [grid[0].div_ceil(4), grid[1].div_ceil(4), 1],
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(
            &self.remember,
            root,
            [grid[0].div_ceil(4), grid[1].div_ceil(4), 1],
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        if wide != 0 {
            list.dispatch(
                &self.smooth,
                root,
                [grid[0].div_ceil(4), grid[1].div_ceil(4), 1],
            );
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        if fast {
            list.dispatch(&self.gain_blocks, root, [blocks[0], blocks[1], 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        list.dispatch(
            if fast {
                &self.apply_blocks
            } else {
                &self.apply
            },
            root,
            [pass.output[0].div_ceil(8), pass.output[1].div_ceil(8), 1],
        );
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        Ok(())
    }
}
