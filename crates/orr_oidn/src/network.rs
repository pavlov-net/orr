//! A model on a device: its weights as the kernels read them, and its pipelines.

use std::time::Duration;

use bytemuck::Zeroable;
use orr_gpu::{
    Allocation, CommandList, ComponentType, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind,
    QueueKind, ShaderModule, ShaderStage, SpecData, Stages,
};

use crate::Result;
use crate::model::{Block, Convolution, DOT_TILE, Embedding, Model, PLACES};
use crate::shaders::types::{self as layers, EmbedRoot, Layers};
use crate::shaders::{block_dot, embed, exposure, filter, guide};
use crate::shaders::{matrix_8x8x8, matrix_8x16x32, matrix_16x16x16, matrix_16x16x32};
use crate::shaders::{matrix_16x16x32_held, matrix_16x16x32_held_tall, matrix_layout};

/// Input channels a weight block holds (`layers.slang`).
const CHUNK: usize = 32;

/// A kernel of `matrix.h`.
struct Kernel {
    module: &'static ShaderModule,
    /// The pixels a workgroup takes.
    tile: [usize; 2],
    /// The same with higher tiles, for the blocks whose tiles fit into shared memory.
    tall: Option<(&'static ShaderModule, [usize; 2])>,
    /// Rows of pixels, output channels and input channels of its matrices.
    size: [u32; 3],
    /// The fewest and most threads of a subgroup.
    subgroup: [u32; 2],
    /// Shared memory for its sums.
    sum_bytes: u32,
    /// Its threads finish the sums they hold.
    held: bool,
}

const HELD: Kernel = Kernel {
    module: &matrix_16x16x32_held::MODULE,
    tile: [16, matrix_16x16x32_held::HEIGHT as usize],
    tall: Some((
        &matrix_16x16x32_held_tall::MODULE,
        [16, matrix_16x16x32_held_tall::HEIGHT as usize],
    )),
    size: [16, 16, 32],
    subgroup: [32, 32],
    sum_bytes: 0,
    held: true,
};

/// The best first. All but [`HELD`] pass their sums through shared memory (`matrix_shared.h`).
const KERNELS: [Kernel; 5] = {
    const THREADS: u32 = 64;
    const fn shared(module: &'static ShaderModule, size: [u32; 3], least_subgroup: u32) -> Kernel {
        Kernel {
            module,
            tile: [16, 2],
            tall: None,
            size,
            subgroup: [least_subgroup, THREADS],
            sum_bytes: size[0] * size[1] * 4 * (THREADS / least_subgroup),
            held: false,
        }
    }
    [
        HELD,
        shared(&matrix_16x16x32::MODULE, [16, 16, 32], 32),
        shared(&matrix_16x16x16::MODULE, [16, 16, 16], 32),
        shared(&matrix_8x16x32::MODULE, [8, 16, 32], 8),
        shared(&matrix_8x8x8::MODULE, [8, 8, 8], 8),
    ]
};

impl Kernel {
    fn runs_on(&self, device: &Device, model: &Model) -> Result<bool> {
        let caps = device.caps();
        let limits = &caps.limits;
        let multiplies = caps.cooperative_matrix.iter().any(|c| {
            [c.rows, c.columns, c.inner] == self.size
                && [c.a, c.b, c.c, c.result]
                    == [
                        ComponentType::I8,
                        ComponentType::I8,
                        ComponentType::I32,
                        ComponentType::I32,
                    ]
                && !c.saturating
        });
        Ok(multiplies
            && self.subgroup[0] <= limits.min_subgroup_size
            && limits.max_subgroup_size <= self.subgroup[1]
            && model
                .blocks
                .iter()
                .all(|b| self.module(b, limits.max_shared_bytes).is_some())
            && (!self.held || holds_known_sums(device)?))
    }

    /// The module that runs `block` and its tile.
    fn module(
        &self,
        block: &Block,
        max_shared_bytes: u32,
    ) -> Option<(&'static ShaderModule, [usize; 2])> {
        self.tall
            .into_iter()
            .chain([(self.module, self.tile)])
            .find(|(_, tile)| {
                4 * block.shared_words(*tile) as u32 + self.sum_bytes <= max_shared_bytes
            })
    }

    /// The output channel in a column of its matrices of weights. A thread of [`HELD`] holds columns
    /// 0, 1, 8 and 9 of a row, or those 2, 4 or 6 on, and finishes them as neighbors.
    fn channel(&self, column: usize) -> usize {
        if self.held {
            column % 8 / 2 * 4 + column / 8 * 2 + column % 2
        } else {
            column
        }
    }
}

/// Whether the threads of a subgroup hold the sums that [`HELD`] takes them to.
fn holds_known_sums(device: &Device) -> Result<bool> {
    const THREADS: usize = 32;
    let mut matrix = device.gpu_malloc::<i32>(MemoryKind::Upload, 256, "oidn matrix")?;
    for (value, to) in (1..).zip(matrix.as_mut_slice().expect("upload memory is mapped")) {
        *to = value;
    }
    let held = device.gpu_malloc::<i32>(MemoryKind::Readback, 8 * THREADS as u64, "oidn layout")?;
    let root = matrix_layout::LayoutRoot {
        matrix: matrix.gpu(),
        held: held.gpu(),
    };
    let kernel = pipeline(
        device,
        &matrix_layout::MODULE,
        "read_layout",
        SpecData::default(),
        "oidn matrix layout",
    )?;
    submit(device, |list| {
        list.dispatch_inline(&kernel, &root, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    })?;
    let expected = (0..THREADS).flat_map(|thread| {
        (0..8).map(move |i| {
            let row = thread / 4 + i / 4 * 8;
            let column = thread % 4 * 2 + i % 2 + i % 4 / 2 * 8;
            (row * 16 + column + 1) as i32
        })
    });
    let held = held.as_slice().expect("readback memory is mapped");
    Ok(held.iter().copied().eq(expected))
}

/// Runs what `record` records on the Render queue, and waits for it.
pub(crate) fn submit(device: &Device, record: impl FnOnce(&mut CommandList<'_>)) -> Result<()> {
    let queue = device
        .queue(QueueKind::Render)
        .expect("every device has a Render queue");
    let mut list = queue.command_list()?;
    record(&mut list);
    let done = queue.submit(vec![list], &[])?;
    // It waits behind the frames in flight, which take a CPU device minutes.
    let patience = if device.caps().cpu { 3600 } else { 10 };
    queue.wait(done, Duration::from_secs(patience))?;
    Ok(())
}

/// A [`Model`] on one device, which any number of [`Denoiser`](crate::Denoiser)s run.
pub struct Network {
    pub(crate) device: Device,
    pub(crate) accumulation: f32,
    pub(crate) disocclusion: f32,
    /// The embedding's weights, in a root without a frame.
    pub(crate) embed: Box<EmbedRoot>,
    /// By [`PLACES`].
    pub(crate) layers: Allocation<Layers>,
    /// Channels of the codes each block passes on.
    pub(crate) outputs: Vec<usize>,
    pub(crate) pipelines: Pipelines,
    _weights: Allocation<u8>,
}

pub(crate) struct Pipelines {
    pub(crate) bins: ComputePipeline,
    pub(crate) adapt: ComputePipeline,
    pub(crate) guide: ComputePipeline,
    pub(crate) embed: ComputePipeline,
    /// By [`PLACES`].
    pub(crate) blocks: Vec<ComputePipeline>,
    /// The pixels a workgroup of each takes.
    pub(crate) tiles: Vec<[u32; 2]>,
    pub(crate) resample: ComputePipeline,
    pub(crate) reduce: ComputePipeline,
    pub(crate) filter: ComputePipeline,
}

impl Network {
    /// Uploads `model` to `device` and makes its pipelines. Waits for the upload on the Render
    /// queue, so call it on that queue's owner thread.
    pub fn new(device: &Device, model: &Model) -> Result<Self> {
        // Matrices are several times as fast as dot products.
        let mut kernel = None;
        for k in &KERNELS {
            if kernel.is_none() && k.runs_on(device, model)? {
                kernel = Some(k);
            }
        }
        let mut data = Packed::default();
        let blocks: Vec<_> = model
            .blocks
            .iter()
            .map(|b| {
                [
                    Some(&b.spatial),
                    b.expand.as_ref(),
                    b.project.as_ref(),
                    b.features.as_ref(),
                ]
                .map(|c| c.map(|c| data.convolution(c, kernel)))
            })
            .collect();
        let weights = data.upload(device)?;
        let base = weights.gpu();
        let mut layers = device.gpu_malloc::<Layers>(
            MemoryKind::Upload,
            model.blocks.len() as u64,
            "oidn layers",
        )?;
        for ((to, parts), b) in layers
            .as_mut_slice()
            .expect("upload memory is mapped")
            .iter_mut()
            .zip(&blocks)
            .zip(&model.blocks)
        {
            let [spatial, expand, project, feature] = parts
                .each_ref()
                .map(|p| p.as_ref().map_or_else(Zeroable::zeroed, |p| p.at(base)));
            *to = Layers {
                spatial,
                expand,
                project,
                feature,
                residual: b.residual,
                _pad: 0,
            };
        }
        Ok(Self {
            device: device.clone(),
            accumulation: model.accumulation,
            disocclusion: model.disocclusion,
            embed: embed_root(&model.embed),
            outputs: model.blocks.iter().map(Block::outputs).collect(),
            layers,
            pipelines: Pipelines::new(device, model, kernel)?,
            _weights: weights,
        })
    }
}

impl Pipelines {
    fn new(device: &Device, model: &Model, kernel: Option<&Kernel>) -> Result<Self> {
        let max_shared_bytes = device.caps().limits.max_shared_bytes;
        let forms: Vec<_> = model
            .blocks
            .iter()
            .map(|b| {
                kernel
                    .and_then(|k| k.module(b, max_shared_bytes))
                    .unwrap_or((&block_dot::MODULE, DOT_TILE))
            })
            .collect();
        let blocks = PLACES
            .iter()
            .zip(&model.blocks)
            .zip(&forms)
            .map(|((place, b), (module, tile))| {
                let words = |c: Option<&Convolution>| c.map_or(0, |c| c.outputs / 4) as u32;
                let spec = block_dot::Spec {
                    input: (b.spatial.inputs / CHUNK) as u32,
                    spatial: words(Some(&b.spatial)),
                    expanded: words(b.expand.as_ref()),
                    projected: words(b.project.as_ref()),
                    features: words(b.features.as_ref()),
                    decodes: u32::from(place.skip.is_some()),
                    pools: u32::from(place.pools),
                    shared_words: b.shared_words(*tile) as u32,
                };
                let bytes = spec.bytes();
                let spec = SpecData {
                    // `tile.h` declares the constants of every module of a block.
                    entries: block_dot::Spec::ENTRIES,
                    bytes: &bytes,
                };
                pipeline(
                    device,
                    module,
                    "block",
                    spec,
                    &format!("oidn {}", place.name),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let middle = embed::Spec {
            middle: (model.embed[0].outputs / 4) as u32,
        }
        .bytes();
        let middle = SpecData {
            entries: embed::Spec::ENTRIES,
            bytes: &middle,
        };
        let none = SpecData::default();
        Ok(Self {
            bins: pipeline(device, &exposure::MODULE, "bins", none, "oidn bins")?,
            adapt: pipeline(device, &exposure::MODULE, "adapt", none, "oidn exposure")?,
            guide: pipeline(device, &guide::MODULE, "guide", none, "oidn guide")?,
            embed: pipeline(device, &embed::MODULE, "embed", middle, "oidn embed")?,
            blocks,
            tiles: forms.iter().map(|f| f.1.map(|t| t as u32)).collect(),
            resample: pipeline(device, &filter::MODULE, "resample", none, "oidn resample")?,
            reduce: pipeline(device, &filter::MODULE, "reduce", none, "oidn reduce")?,
            filter: pipeline(device, &filter::MODULE, "filter", none, "oidn filter")?,
        })
    }
}

fn pipeline(
    device: &Device,
    module: &'static ShaderModule,
    entry: &str,
    spec: SpecData<'_>,
    name: &str,
) -> Result<ComputePipeline> {
    let stage = ShaderStage::new(device, module, entry, spec)?;
    Ok(device.create_compute_pipeline(&stage, name)?)
}

fn embed_root([first, second]: &[Embedding; 2]) -> Box<EmbedRoot> {
    let mut w = Box::new(EmbedRoot::zeroed());
    let fill = |weights: &mut [[f32; 4]], bias: &mut [[f32; 4]], e: &Embedding| {
        let inputs = weights.len() / bias.len();
        for (o, row) in e.weights.chunks_exact(e.inputs).enumerate() {
            for (i, v) in row.iter().enumerate() {
                weights[o / 4 * inputs + i][o % 4] = *v;
            }
            bias[o / 4][o % 4] = e.bias[o];
        }
    };
    fill(&mut w.first, &mut w.first_bias, first);
    fill(&mut w.second, &mut w.second_bias, second);
    w
}

/// The model's data in one buffer, each part at a multiple of 16 bytes.
#[derive(Default)]
struct Packed(Vec<u8>);

/// Where a convolution's parts are in it.
struct Layer {
    weights: u64,
    finish: u64,
    terms: u64,
    term_count: u32,
    tall_count: u32,
}

impl Layer {
    fn at(&self, base: GpuPtr<u8>) -> layers::Convolution {
        layers::Convolution {
            weights: base.offset(self.weights).cast(),
            finish: base.offset(self.finish).cast(),
            terms: base.offset(self.terms).cast(),
            term_count: self.term_count,
            tall_count: self.tall_count,
        }
    }
}

impl Packed {
    fn push<T: bytemuck::NoUninit>(&mut self, values: &[T]) -> u64 {
        let at = self.0.len() as u64;
        self.0.extend_from_slice(bytemuck::cast_slice(values));
        self.0.resize(self.0.len().next_multiple_of(16), 0);
        at
    }

    /// The weights as `layers.slang` has them. A term is 32 input channels at a pixel of the kernel,
    /// or for matrices at three below each other. One whose weights are all 0 is left out.
    fn convolution(&mut self, c: &Convolution, kernel: Option<&Kernel>) -> Layer {
        let stored = c.outputs.next_multiple_of(CHUNK);
        let weight = |o: usize, i: usize, tap: usize| {
            if o < c.outputs {
                c.weights[(o * c.inputs + i) * c.size * c.size + tap]
            } else {
                0
            }
        };
        let used = |chunk: usize, tap: usize| {
            (0..c.outputs).any(|o| (0..CHUNK).any(|i| weight(o, chunk * CHUNK + i, tap) != 0))
        };
        let (mut tall, mut flat) = (Vec::new(), Vec::new());
        for chunk in 0..c.inputs / CHUNK {
            for x in 0..c.size {
                let rows: Vec<usize> = (0..c.size)
                    .filter(|y| used(chunk, y * c.size + x))
                    .collect();
                if rows.len() > 1 && kernel.is_some() {
                    tall.push((chunk, x, 0));
                } else {
                    flat.extend(rows.into_iter().map(|y| (chunk, x, y)));
                }
            }
        }
        // Output and input channels in the order a matrix, or a thread, takes them.
        let [columns, inner] =
            kernel.map_or([CHUNK; 2], |k| [k.size[1] as usize, k.size[2] as usize]);
        let mut weights: Vec<i8> = Vec::new();
        let rows = |tall: bool| if tall { c.size } else { 1 };
        let of_rows = tall.iter().map(|t| (t, true));
        for (&(chunk, x, y), is_tall) in of_rows.chain(flat.iter().map(|t| (t, false))) {
            for tap in (0..rows(is_tall)).map(|row| (y + row) * c.size + x) {
                for first in (0..stored).step_by(columns) {
                    for k in (0..CHUNK).step_by(inner) {
                        for o in 0..columns {
                            let o = first + kernel.map_or(o, |k| k.channel(o));
                            let i = chunk * CHUNK + k;
                            weights.extend((i..i + inner).map(|i| weight(o, i, tap)));
                        }
                    }
                }
            }
        }
        let terms: Vec<u32> = tall
            .iter()
            .chain(&flat)
            .map(|&(chunk, x, y)| (x | (y << 2) | (chunk << 4)) as u32)
            .collect();
        let taps = c.size * c.size;
        let corrections: Vec<i32> = c
            .weights
            .chunks_exact(c.inputs * taps)
            .map(|of| 128 * of.iter().map(|w| i32::from(*w)).sum::<i32>())
            .collect();
        let finish: Vec<layers::Finish> = (0..stored)
            .step_by(4)
            .map(|o| layers::Finish {
                scale: std::array::from_fn(|k| c.scale.get(o + k).copied().unwrap_or(0.0)),
                bias: std::array::from_fn(|k| c.bias.get(o + k).copied().unwrap_or(0.0)),
                correction: std::array::from_fn(|k| corrections.get(o + k).copied().unwrap_or(0)),
            })
            .collect();
        Layer {
            weights: self.push(&weights),
            finish: self.push(&finish),
            terms: self.push(&terms),
            term_count: terms.len() as u32,
            tall_count: tall.len() as u32,
        }
    }

    /// Copies it to memory of the GPU's own: the kernels read all of it for every tile.
    fn upload(&self, device: &Device) -> Result<Allocation<u8>> {
        let size = self.0.len() as u64;
        let mut staging = device.gpu_malloc::<u8>(MemoryKind::Upload, size, "oidn upload")?;
        staging
            .as_mut_slice()
            .expect("upload memory is mapped")
            .copy_from_slice(&self.0);
        let weights = device.gpu_malloc::<u8>(MemoryKind::DeviceLocal, size, "oidn weights")?;
        submit(device, |list| {
            list.copy(weights.gpu(), staging.gpu(), size);
            list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
        })?;
        Ok(weights)
    }
}
