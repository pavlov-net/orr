//! Experiment: an exposure per region for a denoiser that takes one per image (`curve.slang`).

use std::sync::atomic::{AtomicU32, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, Hazards, MemoryKind, ShaderStage, SpecData,
    Stages, StorageImageIndex, TextureIndex,
};

use crate::Result;
use crate::shaders::curve;

/// What the light of a tile with no fine geometry is divided by while the denoiser reads it; 0 or 1
/// for no pass.
pub static CURVE_TRIAL: AtomicU32 = AtomicU32::new(0);

/// Pixels per side of a tile (`TILE` in `curve.slang`).
const TILE: u32 = 16;

/// The images of one frame.
pub struct CurvePass {
    /// The denoiser's world-space normals, sampled.
    pub normals: TextureIndex,
    /// The radiance the denoiser reads.
    pub traced: StorageImageIndex,
    /// What it writes.
    pub denoised: StorageImageIndex,
    /// The traced image's size.
    pub render: [u32; 2],
    /// The denoised image's size.
    pub output: [u32; 2],
}

/// The passes around one view's denoiser.
pub struct Curve {
    device: Device,
    detail: ComputePipeline,
    spread: ComputePipeline,
    scale: ComputePipeline,
    roots: Allocation<curve::Root>,
    slots: u64,
    frame: u64,
    /// The tiles' detail and factors, and how many there are across and down.
    tiles: Option<(Allocation<f32>, Allocation<f32>, [u32; 2])>,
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
            roots: device.gpu_malloc(MemoryKind::Upload, slots * ROOTS, "curve roots")?,
            slots,
            frame: 0,
            tiles: None,
            scaled: false,
        })
    }

    /// Records what comes before the denoiser, unless [`CURVE_TRIAL`] leaves it out.
    pub fn before(&mut self, list: &mut CommandList<'_>, pass: &CurvePass) -> Result<()> {
        let most = CURVE_TRIAL.load(Ordering::Relaxed);
        self.scaled = most > 1;
        if !self.scaled {
            return Ok(());
        }
        let grid = pass.render.map(|e| e.div_ceil(TILE));
        if self.tiles.as_ref().is_none_or(|(_, _, g)| *g != grid) {
            let count = u64::from(grid[0]) * u64::from(grid[1]);
            let make = || {
                self.device
                    .gpu_malloc(MemoryKind::DeviceLocal, count, "curve tiles")
            };
            self.tiles = Some((make()?, make()?, grid));
        }
        let (detail, factors, _) = self.tiles.as_ref().expect("made above");
        self.frame += 1;
        let first = self.frame % self.slots * ROOTS;
        let root = |image, size: [u32; 2], sign| curve::Root {
            detail: detail.gpu(),
            factors: factors.gpu(),
            sizes: [size[0], size[1], pass.render[0], pass.render[1]],
            columns: grid[0],
            rows: grid[1],
            normals: pass.normals,
            image,
            least: -(most as f32).log2(),
            sign,
            _pad0: 0,
            _pad1: 0,
        };
        let roots = [
            root(pass.traced, pass.render, 1.0),
            root(pass.traced, pass.render, -1.0),
            root(pass.denoised, pass.output, -1.0),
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
