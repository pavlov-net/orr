//! Fills the pixels a view traced no path for (`pixel_fill.slang`).

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, ShaderStage, SpecData,
    Stages, StorageImageIndex, TextureIndex,
};
use orr_scene::ViewConstants;

use crate::Error;
use crate::nn::{Learner, Network};
use crate::scene::device_local;
use crate::shaders::pixel_fill::{
    FILL_DENOISE, FILL_GUIDED, FILL_H, FILL_I, FILL_L, FILL_LEVELS, FILL_NETWORK, FILL_O,
    FILL_SPATIAL, FILL_WIDE, WIDE_I, WIDE_O, fill,
};
use crate::shaders::types::{FillRoot, FillSample, WidePixel};

/// The samples a step of the fill's network learns from, at most.
const SAMPLES: u32 = 32_768;

/// The bit of a fill's mode that turns `widen` on, with 2 and 4.
const WIDE: u32 = 64;

/// What a view's fill keeps between frames.
pub(crate) struct PixelFill {
    side: u32,
    mode: u32,
    samples: Allocation<FillSample>,
    /// The last frame's pixels and this one's, which take turns.
    pixels: [Allocation<FillSample>; 2],
    current: usize,
    /// `pixels` holds the last frame's.
    kept: bool,
    learner: Learner,
    wide: Option<Wide>,
    gather: ComputePipeline,
    learn: ComputePipeline,
    fill: ComputePipeline,
    count: u32,
    stride: u32,
    steps: u32,
}

/// The passes that mix pixels farther apart.
struct Wide {
    /// Turned to and fro within a frame.
    pixels: [Allocation<WidePixel>; 2],
    /// What the last frame showed and this one, which take turns.
    shown: [Allocation<u32>; 2],
    learner: Learner,
    learn: ComputePipeline,
    widen: ComputePipeline,
}

/// The view's images a fill reads and writes, and the frame it is for.
pub(crate) struct FillFrame {
    pub(crate) view: GpuPtr<ViewConstants>,
    pub(crate) radiance: TextureIndex,
    pub(crate) radiance_store: StorageImageIndex,
    pub(crate) diffuse_albedo: TextureIndex,
    pub(crate) specular_albedo: TextureIndex,
    pub(crate) normal_roughness: TextureIndex,
    pub(crate) depth: TextureIndex,
    pub(crate) motion: TextureIndex,
    pub(crate) frame: u32,
    pub(crate) seed: u32,
    pub(crate) reset: bool,
}

/// The pixels on a side of the blocks of which one pixel runs its path at `fraction`.
pub(crate) fn fill_side(fraction: f32) -> u32 {
    if fraction < 0.125 { 4 } else { 2 }
}

impl PixelFill {
    pub(crate) fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        extent: [u32; 2],
        side: u32,
        mode: u32,
    ) -> Result<Self, Error> {
        let pipeline = |entry| -> Result<_, Error> {
            let stage = ShaderStage::new(device, &fill::MODULE, entry, SpecData::default())?;
            Ok(device.create_compute_pipeline(&stage, entry)?)
        };
        let [columns, rows] = extent.map(|e| e.div_ceil(side));
        let count = columns * rows;
        let stride = count.div_ceil(SAMPLES);
        let pixels = u64::from(extent[0]) * u64::from(extent[1]);
        // Starts as the fill of fixed weights: its last layer gives 0.
        let mut learner = |inputs, outputs, seed| {
            let mut sizes = vec![inputs as usize];
            sizes.extend(vec![FILL_H as usize; FILL_L as usize]);
            sizes.push(outputs as usize);
            let mut network = Network::new(&sizes, seed);
            let last = (FILL_H + 1) as usize * outputs as usize;
            let start = network.weights.len() - last;
            network.weights[start..].iter_mut().for_each(|w| *w *= 0.01);
            Learner::new(device, list, &network, count.div_ceil(stride))
        };
        let wide = if mode & WIDE != 0 {
            Some(Wide {
                pixels: [
                    device_local(device, pixels, "wide pixels")?,
                    device_local(device, pixels, "wide pixels")?,
                ],
                shown: [
                    device_local(device, pixels, "shown pixels")?,
                    device_local(device, pixels, "shown pixels")?,
                ],
                learner: learner(WIDE_I, WIDE_O, 12)?,
                learn: pipeline("learn_wide")?,
                widen: pipeline("widen")?,
            })
        } else {
            None
        };
        Ok(Self {
            side,
            mode,
            samples: device_local(device, u64::from(count), "fill samples")?,
            pixels: [
                device_local(device, pixels, "filled pixels")?,
                device_local(device, pixels, "filled pixels")?,
            ],
            current: 0,
            kept: false,
            learner: learner(FILL_I, FILL_O, 11)?,
            wide,
            gather: pipeline("gather")?,
            learn: pipeline("learn")?,
            fill: pipeline("fill")?,
            count,
            stride,
            steps: 0,
        })
    }

    /// Whether it fills blocks of `side` pixels in the way of `mode`. Its network fits one way alone.
    pub(crate) fn is_for(&self, side: u32, mode: u32) -> bool {
        self.side == side && self.mode == mode
    }

    /// Records the fill in the way of `mode`: 1 at fixed weights, 2 with the network; and with 4
    /// a denoiser for every pixel, with 8 nothing of the last frame, and with 32 a network that goes
    /// by the last frame's light, not by the samples'. Waits for compute and
    /// ray tracing work, and orders compute after it.
    pub(crate) fn record(
        &mut self,
        list: &mut CommandList<'_>,
        extent: [u32; 2],
        frame: &FillFrame,
        stages: bool,
    ) {
        let mode = self.mode;
        let network = mode & 2 != 0;
        let root = FillRoot {
            view: frame.view,
            samples: self.samples.gpu(),
            before: if self.kept && !frame.reset {
                self.pixels[1 - self.current].gpu()
            } else {
                GpuPtr::NULL
            },
            after: self.pixels[self.current].gpu(),
            net: self.learner.network().gpu(),
            learner: self.learner.gpu(),
            shown_before: match &self.wide {
                Some(w) if self.kept && !frame.reset => w.shown[1 - self.current].gpu(),
                _ => GpuPtr::NULL,
            },
            shown: match &self.wide {
                Some(w) => w.shown[self.current].gpu(),
                None => GpuPtr::NULL,
            },
            wide: self
                .wide
                .as_ref()
                .map_or(GpuPtr::NULL, |w| w.pixels[0].gpu()),
            wider: self
                .wide
                .as_ref()
                .map_or(GpuPtr::NULL, |w| w.pixels[1].gpu()),
            radiance: frame.radiance,
            radiance_store: frame.radiance_store,
            diffuse_albedo: frame.diffuse_albedo,
            specular_albedo: frame.specular_albedo,
            normal_roughness: frame.normal_roughness,
            depth: frame.depth,
            motion: frame.motion,
            frame: frame.frame,
            seed: frame.seed,
            side: self.side,
            mode: if network { FILL_NETWORK } else { 0 }
                | if mode & 4 != 0 { FILL_DENOISE } else { 0 }
                | if mode & 8 != 0 { FILL_SPATIAL } else { 0 }
                | if mode & 32 != 0 { FILL_GUIDED } else { 0 }
                | if mode & WIDE != 0 { FILL_WIDE } else { 0 },
            stride: self.stride,
            level: 0,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
        };
        let wait = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let next = |list: &mut CommandList<'_>, name| {
            if stages {
                list.end_pass();
                list.begin_pass(name, false);
            }
        };
        list.begin_pass(if stages { "fill gather" } else { "pixel fill" }, false);
        let [w, h] = extent;
        let [columns, rows] = extent.map(|e| e.div_ceil(self.side));
        list.dispatch_inline(
            &self.gather,
            &root,
            [columns.div_ceil(8), rows.div_ceil(8), 1],
        );
        wait(list);
        if network {
            next(list, "fill learn");
            let samples = self.count.div_ceil(self.stride);
            list.dispatch_inline(&self.learn, &root, [samples.div_ceil(32), 1, 1]);
            self.steps += 1;
            let rate = if self.steps < 200 { 3e-3 } else { 1e-3 };
            self.learner.step(list, rate, 0.98, true);
        }
        next(list, "fill pixels");
        list.dispatch_inline(&self.fill, &root, [w.div_ceil(8), h.div_ceil(4), 1]);
        if let Some(wide) = &mut self.wide {
            let rate = if self.steps < 200 { 3e-3 } else { 1e-3 };
            for level in 0..FILL_LEVELS {
                wait(list);
                let from = (level % 2) as usize;
                let root = FillRoot {
                    net: wide.learner.network().gpu(),
                    learner: wide.learner.gpu(),
                    wide: wide.pixels[from].gpu(),
                    wider: wide.pixels[1 - from].gpu(),
                    level,
                    ..root
                };
                // Its network learns from one pass a frame.
                if network && self.steps % FILL_LEVELS == level {
                    next(list, "fill learn wide");
                    let samples = self.count.div_ceil(self.stride);
                    list.dispatch_inline(&wide.learn, &root, [samples.div_ceil(32), 1, 1]);
                    wide.learner.step(list, rate, 0.98, true);
                }
                next(list, "fill widen");
                list.dispatch_inline(&wide.widen, &root, [w.div_ceil(8), h.div_ceil(4), 1]);
            }
        }
        list.end_pass();
        wait(list);
        self.current = 1 - self.current;
        self.kept = true;
    }
}
