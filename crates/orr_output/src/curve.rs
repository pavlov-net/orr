//! Experiment: an exposure per region for a denoiser that takes one per image (`curve.slang`).

use std::sync::atomic::{AtomicU32, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, Hazards, MemoryKind, ShaderStage, SpecData,
    Stages, StorageImageIndex, TextureIndex,
};

use crate::Result;
use crate::shaders::curve;

/// What the light of a tile with no fine geometry is divided by while the denoiser reads it, 0 or 1
/// for no pass; frames a tile takes to follow a new factor; frames of the denoiser's history; and
/// hundredths of a pixel a frame from which a pixel counts as fine geometry, 0 for never.
pub static CURVE_TRIAL: [AtomicU32; 4] = [
    AtomicU32::new(0),
    AtomicU32::new(1),
    AtomicU32::new(1),
    AtomicU32::new(0),
];

/// Frames after a reset that [`MEAN_TRIAL`] leaves as they are.
const SETTLE: u32 = 32;

/// Frames of a still camera whose mean the denoiser gets in place of each, 0 for none.
pub static MEAN_TRIAL: AtomicU32 = AtomicU32::new(0);

/// Pixels per side of a tile (`TILE` in `curve.slang`).
const TILE: u32 = 16;

/// The images of one frame.
pub struct CurvePass {
    /// The denoiser's world-space normals, sampled.
    pub normals: TextureIndex,
    /// Its motion, sampled.
    pub motion: TextureIndex,
    /// The radiance the denoiser reads.
    pub traced: StorageImageIndex,
    /// What it writes.
    pub denoised: StorageImageIndex,
    /// The traced image's size.
    pub render: [u32; 2],
    /// The denoised image's size.
    pub output: [u32; 2],
    /// Whether the denoiser starts anew.
    pub reset: bool,
}

/// The passes around one view's denoiser.
pub struct Curve {
    device: Device,
    detail: ComputePipeline,
    spread: ComputePipeline,
    scale: ComputePipeline,
    mean: ComputePipeline,
    /// The mean so far, its image's size and its frames.
    sum: Option<(Allocation<[f32; 4]>, [u32; 2], u32)>,
    roots: Allocation<curve::Root>,
    mean_roots: Allocation<curve::Root>,
    mean_frame: u64,
    slots: u64,
    frame: u64,
    /// The tiles' detail, their factors in this frame and the last, and how many tiles there are
    /// across and down.
    tiles: Option<(Allocation<f32>, [Allocation<[f32; 2]>; 2], [u32; 2])>,
    /// Whether [`Self::before`] scaled this frame's radiance.
    scaled: bool,
}

/// Roots of a frame: the radiance scaled, and it and the denoised image scaled back.
const ROOTS: u64 = 3;

impl Curve {
    /// Passes for a view rendered with `frames_in_flight`.
    pub fn new(device: &Device, frames_in_flight: u32) -> Result<Self> {
        let pipeline = |entry: &'static str| -> Result<ComputePipeline> {
            let stage = ShaderStage::new(device, &curve::MODULE, entry, SpecData::default())?;
            Ok(device.create_compute_pipeline(&stage, entry)?)
        };
        let slots = u64::from(frames_in_flight.max(1));
        Ok(Self {
            device: device.clone(),
            detail: pipeline("detail")?,
            spread: pipeline("spread")?,
            scale: pipeline("scale")?,
            mean: pipeline("mean")?,
            sum: None,
            roots: device.gpu_malloc(MemoryKind::Upload, slots * ROOTS, "curve roots")?,
            mean_roots: device.gpu_malloc(MemoryKind::Upload, slots, "mean roots")?,
            mean_frame: 0,
            slots,
            frame: 0,
            tiles: None,
            scaled: false,
        })
    }

    /// Records what comes before the denoiser, unless [`CURVE_TRIAL`] leaves it out.
    pub fn before(&mut self, list: &mut CommandList<'_>, pass: &CurvePass) -> Result<()> {
        self.average(list, pass)?;
        let [most, follow, held, fast] = CURVE_TRIAL.each_ref().map(|t| t.load(Ordering::Relaxed));
        let ran = self.scaled;
        self.scaled = most > 1;
        if !self.scaled {
            return Ok(());
        }
        let grid = pass.render.map(|e| e.div_ceil(TILE));
        let fresh = self.tiles.as_ref().is_none_or(|(_, _, g)| *g != grid);
        if fresh {
            let count = u64::from(grid[0]) * u64::from(grid[1]);
            let device = &self.device;
            let factors = || device.gpu_malloc(MemoryKind::DeviceLocal, count, "curve factors");
            let detail = device.gpu_malloc(MemoryKind::DeviceLocal, count, "curve detail")?;
            self.tiles = Some((detail, [factors()?, factors()?], grid));
        }
        let (detail, factors, _) = self.tiles.as_ref().expect("made above");
        self.frame += 1;
        let first = self.frame % self.slots * ROOTS;
        let turn = (self.frame % 2) as usize;
        let root = |image, size: [u32; 2], step| curve::Root {
            detail: detail.gpu(),
            factors: factors[turn].gpu().cast(),
            last: factors[1 - turn].gpu().cast(),
            sizes: [size[0], size[1], pass.render[0], pass.render[1]],
            columns: grid[0],
            rows: grid[1],
            normals: pass.normals,
            image,
            least: -(most as f32).log2(),
            step,
            motion: pass.motion,
            reset: u32::from(pass.reset || fresh || !ran),
            follow: 1.0 / follow.max(1) as f32,
            held: 1.0 / held.max(1) as f32,
            fast: if fast == 0 {
                f32::INFINITY
            } else {
                fast as f32 / 100.0
            },
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let roots = [
            root(pass.traced, pass.render, 0),
            root(pass.traced, pass.render, 1),
            root(pass.denoised, pass.output, 2),
        ];
        let at = first as usize;
        self.roots.as_mut_slice().expect("curve roots")[at..at + ROOTS as usize]
            .copy_from_slice(&roots);
        let root = self.roots.gpu().offset(first);
        let tiles = [grid[0].div_ceil(4), grid[1].div_ceil(4), 1];
        list.begin_pass("curve before", false);
        list.dispatch(&self.detail, root, tiles);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&self.spread, root, tiles);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&self.scale, root, groups(pass.render));
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        Ok(())
    }

    /// Replaces the traced image by the mean of up to [`MEAN_TRIAL`] frames.
    fn average(&mut self, list: &mut CommandList<'_>, pass: &CurvePass) -> Result<()> {
        let most = MEAN_TRIAL.load(Ordering::Relaxed);
        if most == 0 {
            self.sum = None;
            return Ok(());
        }
        let size = pass.render;
        if pass.reset || self.sum.as_ref().is_none_or(|(_, s, _)| *s != size) {
            let count = u64::from(size[0]) * u64::from(size[1]);
            let memory =
                self.device
                    .gpu_malloc(MemoryKind::DeviceLocal, count, "mean of frames")?;
            self.sum = Some((memory, size, 0));
        }
        let (memory, _, frames) = self.sum.as_mut().expect("made above");
        // The first frames may be lit for another exposure, which would stay in the mean.
        *frames = (*frames + 1).min(SETTLE + most);
        if *frames <= SETTLE {
            return Ok(());
        }
        let frames = &(*frames - SETTLE);
        let root = curve::Root {
            detail: memory.gpu().cast(),
            factors: memory.gpu().cast(),
            last: memory.gpu().cast(),
            sizes: [size[0], size[1], size[0], size[1]],
            columns: 0,
            rows: 0,
            normals: pass.normals,
            image: pass.traced,
            least: 1.0 / *frames as f32,
            step: 0,
            motion: pass.motion,
            reset: u32::from(*frames == 1),
            follow: 0.0,
            held: 0.0,
            fast: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.mean_frame += 1;
        let at = self.mean_frame % self.slots;
        self.mean_roots.as_mut_slice().expect("mean roots")[at as usize] = root;
        list.begin_pass("mean of frames", false);
        list.dispatch(&self.mean, self.mean_roots.gpu().offset(at), groups(size));
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        Ok(())
    }

    /// Records what comes after the denoiser in the frame of the last [`Self::before`].
    pub fn after(&mut self, list: &mut CommandList<'_>, pass: &CurvePass) {
        if !self.scaled {
            return;
        }
        let root = self.roots.gpu().offset(self.frame % self.slots * ROOTS);
        list.begin_pass("curve after", false);
        list.dispatch(&self.scale, root.offset(1), groups(pass.render));
        list.dispatch(&self.scale, root.offset(2), groups(pass.output));
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
    }
}

/// Workgroups over an image of `size`.
fn groups(size: [u32; 2]) -> [u32; 3] {
    [size[0].div_ceil(8), size[1].div_ceil(8), 1]
}
