//! One view's denoiser: its memory and the passes of a frame.

use std::sync::Arc;

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, GpuPtr, Hazards, ImageSlots, MemoryKind, Stages,
    Texture, TextureIndex, ViewDesc,
};

use crate::model::{EMBEDDED_CHANNELS, PLACES};
use crate::network::submit;
use crate::shaders::types::{BlockRoot, Buffers, EmbedRoot, FrameRoot};
use crate::{Error, Network, Result};

/// The largest output over render size on either axis.
pub const MAX_SCALE: f32 = 3.0;

/// What the network's resolution must divide by: it halves five times.
const GRANULARITY: u32 = 32;
/// The narrowest image the network takes.
const MIN_WIDTH: u32 = 64;
/// The widest and highest bin the exposure is metered over, in render pixels.
const BIN: u32 = 16;

/// A frame's inputs at the render size and its output at the output size. Every texture is 2D and
/// has sampled usage, the output storage usage.
#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    /// Noisy HDR color.
    pub color: &'a Texture,
    /// Reverse-Z device depth, 0 at infinity.
    pub depth: &'a Texture,
    /// The linear depth in m that what a pixel shows had in the last frame's view, less the depth it
    /// has now.
    pub depth_change: &'a Texture,
    /// Unjittered motion, previous UV minus current UV.
    pub motion: &'a Texture,
    /// Diffuse albedo.
    pub diffuse_albedo: &'a Texture,
    /// Specular albedo.
    pub specular_albedo: &'a Texture,
    /// World-space normal in RGB, linear roughness in A.
    pub normal_roughness: &'a Texture,
    /// Premultiplied color with coverage in alpha, laid over the denoised color.
    pub transparency: Option<&'a Texture>,
    /// The denoised color, in the units of [`Self::color`].
    pub output: &'a Texture,
    /// The near plane's distance in m.
    pub near: f32,
    /// The jitter in render pixels: a pixel's sample is at its center minus this, with y down.
    pub jitter: [f32; 2],
    /// Drops the history, as a frame must whose color is in other units than the last one's.
    pub reset: bool,
}

/// A view's denoiser at a fixed render and output size, with its history.
pub struct Denoiser {
    network: Arc<Network>,
    render: [u32; 2],
    output: [u32; 2],
    padded: [u32; 2],
    bins: [u32; 2],
    _memory: Allocation<u8>,
    buffers: Allocation<Buffers>,
    blocks: Allocation<BlockRoot>,
    /// Linear depth of this frame and the last one, which take turns.
    depth: [GpuPtr<f32>; 2],
    embed: GpuPtr<EmbedRoot>,
    /// The last frame's, unless there is none.
    previous_jitter: Option<[f32; 2]>,
}

/// Hands out parts of an allocation to come, each at a multiple of 256 bytes.
#[derive(Default)]
struct Plan(u64);

impl Plan {
    fn take(&mut self, bytes: u64) -> u64 {
        let at = self.0;
        self.0 = (self.0 + bytes).next_multiple_of(256);
        at
    }
}

impl Denoiser {
    /// A denoiser that takes `render` to `output`, 1 to [`MAX_SCALE`] times as wide and high.
    pub fn new(network: &Arc<Network>, render: [u32; 2], output: [u32; 2]) -> Result<Self> {
        let fits = |i: usize| {
            render[i] > 0 && (1.0..=MAX_SCALE).contains(&(output[i] as f32 / render[i] as f32))
        };
        if !fits(0) || !fits(1) {
            return Err(Error::Scale { render, output });
        }
        let padded = [
            output[0].next_multiple_of(GRANULARITY).max(MIN_WIDTH),
            output[1].next_multiple_of(GRANULARITY),
        ];
        let bins = render.map(|e| e.div_ceil(BIN));
        let area = |[w, h]: [u32; 2]| u64::from(w) * u64::from(h);
        let at_level = |level: u32| area(padded.map(|e| e >> level));

        let mut plan = Plan::default();
        let exposure = plan.take(size_of::<f32>() as u64);
        let frame = plan.take(size_of::<FrameRoot>() as u64);
        let embed = plan.take(size_of::<EmbedRoot>() as u64);
        let bin_means = plan.take(8 * area(bins));
        let guide = plan.take(8 * area(render));
        let depth = [(); 2].map(|()| plan.take(4 * area(render)));
        let [history, hidden, warped, warped_hidden] =
            [(); 4].map(|()| plan.take(8 * area(output)));
        let activations = plan.take(EMBEDDED_CHANNELS as u64 * at_level(0));
        // The finest level has 30 features to a pixel, the others at most 14.
        let features: [u64; 5] =
            std::array::from_fn(|l| plan.take(if l == 0 { 32 } else { 16 } * at_level(l as u32)));
        // The filter runs after the last block, when nothing reads the activations any more.
        let mut after = Plan(activations);
        let [color, filtered] = [(); 2].map(|()| -> [u64; 4] {
            std::array::from_fn(|l| after.take(8 * at_level(l as u32 + 1)))
        });
        let codes: Vec<u64> = PLACES
            .iter()
            .zip(&network.outputs)
            .map(|(place, outputs)| {
                let level = place.level + u32::from(place.pools);
                // The last block passes nothing on but features.
                match place.features {
                    Some((0, _)) => activations,
                    _ => plan.take(*outputs as u64 * at_level(level)),
                }
            })
            .collect();

        let gpu = &network.device;
        let memory = gpu.gpu_malloc::<u8>(MemoryKind::DeviceLocal, plan.0, "oidn denoiser")?;
        let base = memory.gpu();
        let mut buffers = gpu.gpu_malloc::<Buffers>(MemoryKind::Upload, 1, "oidn buffers")?;
        buffers.as_mut_slice().expect("upload memory is mapped")[0] = Buffers {
            exposure: base.offset(exposure).cast(),
            bins: base.offset(bin_means).cast(),
            guide: base.offset(guide).cast(),
            history: base.offset(history).cast(),
            hidden: base.offset(hidden).cast(),
            warped: base.offset(warped).cast(),
            warped_hidden: base.offset(warped_hidden).cast(),
            activations: base.offset(activations).cast(),
            frame: base.offset(frame).cast(),
            features: features.map(|f| base.offset(f).cast()),
            color: color.map(|c| base.offset(c).cast()),
            filtered: filtered.map(|f| base.offset(f).cast()),
            input: render,
            output,
            padded,
            bin_count: bins,
            accumulation: network.accumulation,
            disocclusion: network.disocclusion,
            downscale: [0, 1].map(|i| render[i] as f32 / output[i] as f32),
        };

        let mut embed_upload = gpu.gpu_malloc::<EmbedRoot>(MemoryKind::Upload, 1, "oidn embed")?;
        embed_upload
            .as_mut_slice()
            .expect("upload memory is mapped")[0] = EmbedRoot {
            frame: base.offset(frame).cast(),
            ..*network.embed
        };
        submit(gpu, |list| {
            let to = base.offset(embed).cast();
            list.copy(to, embed_upload.gpu().cast(), embed_upload.size());
        })?;

        let count = PLACES.len();
        let mut blocks =
            gpu.gpu_malloc::<BlockRoot>(MemoryKind::Upload, count as u64, "oidn blocks")?;
        let roots = blocks.as_mut_slice().expect("upload memory is mapped");
        for (i, place) in PLACES.iter().enumerate() {
            let codes_of = |block: Option<usize>| block.map_or(activations, |b| codes[b]);
            roots[i] = BlockRoot {
                source: base.offset(codes_of(i.checked_sub(1))).cast(),
                skip: place
                    .skip
                    .map_or(GpuPtr::NULL, |s| base.offset(codes_of(s)).cast()),
                output: base.offset(codes[i]).cast(),
                features: place.features.map_or(GpuPtr::NULL, |(level, _)| {
                    base.offset(features[level]).cast()
                }),
                layers: network.layers.gpu().offset(i as u64),
                width: padded[0] >> place.level,
                height: padded[1] >> place.level,
            };
        }
        Ok(Self {
            network: Arc::clone(network),
            render,
            output,
            padded,
            bins,
            depth: depth.map(|d| base.offset(d).cast()),
            embed: base.offset(embed).cast(),
            _memory: memory,
            buffers,
            blocks,
            previous_jitter: None,
        })
    }

    /// The render size.
    pub fn render_size(&self) -> [u32; 2] {
        self.render
    }

    /// The output size.
    pub fn output_size(&self) -> [u32; 2] {
        self.output
    }

    /// Records a frame into `list`. The inputs must be ready for compute shaders to read, and the
    /// output is written by the time compute work after it runs.
    pub fn record(&mut self, list: &mut CommandList<'_>, inputs: &Inputs<'_>) -> Result<()> {
        // Dropping the views at the end frees their slots once this list has run.
        let mut slots = ImageSlots::new(&self.network.device);
        let view = ViewDesc::default();
        let transparency = match inputs.transparency {
            Some(t) => slots.sampled(t, &view)?,
            None => TextureIndex::NONE,
        };
        let previous_jitter = self.previous_jitter.filter(|_| !inputs.reset);
        let mut root = FrameRoot {
            buffers: self.buffers.gpu(),
            depth: self.depth[0],
            previous_depth: self.depth[1],
            color: slots.sampled(inputs.color, &view)?,
            device_depth: slots.sampled(inputs.depth, &view)?,
            depth_change: slots.sampled(inputs.depth_change, &view)?,
            motion: slots.sampled(inputs.motion, &view)?,
            diffuse_albedo: slots.sampled(inputs.diffuse_albedo, &view)?,
            specular_albedo: slots.sampled(inputs.specular_albedo, &view)?,
            normal_roughness: slots.sampled(inputs.normal_roughness, &view)?,
            transparency,
            target: slots.storage(inputs.output, &view)?,
            first: u32::from(previous_jitter.is_none()),
            jitter: {
                let [x, y] = inputs.jitter;
                let [last_x, last_y] = previous_jitter.unwrap_or_default();
                [x, y, last_x, last_y]
            },
            near: inputs.near,
            level: 0,
            _pad: 0,
        };
        self.depth.swap(0, 1);
        self.previous_jitter = Some(inputs.jitter);

        let p = &self.network.pipelines;
        // `size` is the pixels a workgroup takes.
        let groups = |extent: [u32; 2], size: [u32; 2]| {
            [extent[0].div_ceil(size[0]), extent[1].div_ceil(size[1]), 1]
        };
        let wait = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let frame =
            |list: &mut CommandList<'_>, pipeline: &ComputePipeline, root: &FrameRoot, extent| {
                let [x, y, _] = pipeline.workgroup();
                list.dispatch_inline(pipeline, root, groups(extent, [x, y]));
            };
        list.dispatch_inline(&p.bins, &root, [self.bins[0], self.bins[1], 1]);
        frame(list, &p.guide, &root, self.render);
        wait(list);
        list.dispatch_inline(&p.adapt, &root, [1, 1, 1]);
        wait(list);
        let [x, y, _] = p.embed.workgroup();
        list.dispatch(&p.embed, self.embed, groups(self.padded, [x, y]));
        for (i, place) in PLACES.iter().enumerate() {
            wait(list);
            let extent = self.padded.map(|e| e >> place.level);
            list.dispatch(
                &p.blocks[i],
                self.blocks.gpu().offset(i as u64),
                groups(extent, p.tiles[i]),
            );
        }
        wait(list);
        frame(list, &p.resample, &root, self.output);
        wait(list);
        // A thread halves 2 x 2 pixels.
        let [x, y, _] = p.reduce.workgroup();
        list.dispatch_inline(&p.reduce, &root, groups(self.padded, [2 * x, 2 * y]));
        for level in (0..5).rev() {
            wait(list);
            root.level = level;
            let extent = if level == 0 {
                self.output
            } else {
                self.padded.map(|e| e >> level)
            };
            frame(list, &p.filter, &root, extent);
        }
        Ok(())
    }
}
