//! Small fully connected networks that kernels evaluate with `orr_lighting.nn`'s `net_eval`:
//! [`Network`] holds one, [`NetworkBuffer`] uploads it, [`Trainer`] fits it on the GPU to batches
//! the caller's own kernels write, and [`Learner`] fits it while frames render, to the samples
//! that kernels give `orr_lighting.nn_learn`'s `net_learn`.

use half::f16;
use orr_gpu::{
    Allocation, CommandList, ComponentType, ComputePipeline, Device, GpuPtr, Hazards,
    MatrixConversion, MatrixFormat, MatrixLayout, MemoryKind, ShaderStage, SpecData, Stages,
};

use crate::Error;
use crate::shaders::nn::NN_LAYERS;
use crate::shaders::nn_learn_step;
use crate::shaders::nn_train::{self, Root};
use crate::shaders::types::{NetGpu, NetLearnGpu};

const MAGIC: [u8; 4] = *b"ORNN";

/// A network's sizes and weights.
#[derive(Clone, PartialEq, Debug)]
pub struct Network {
    /// Inputs, each hidden layer's width, and outputs: what `net_eval` takes as `I`, `H` (`L`
    /// times) and `O`.
    pub sizes: Vec<usize>,
    /// Per layer, per output, a weight for each input and then the bias.
    pub weights: Vec<f32>,
}

impl Network {
    /// A network of random weights to fit, of `sizes` in multiples of 4.
    pub fn new(sizes: &[usize], seed: u32) -> Self {
        assert!(
            (2..=NN_LAYERS as usize + 1).contains(&sizes.len())
                && sizes.iter().all(|s| *s > 0 && s % 4 == 0),
            "network sizes {sizes:?}"
        );
        let mut s = seed.wrapping_mul(2) | 1;
        let mut random = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut weights = Vec::new();
        for w in sizes.windows(2) {
            // He et al.'s uniform range for layers of max(x, 0).
            let reach = (6.0 / w[0] as f32).sqrt();
            for _ in 0..w[1] {
                weights.extend((0..w[0]).map(|_| (random() * 2.0 - 1.0) * reach));
                weights.push(0.0);
            }
        }
        Self {
            sizes: sizes.to_vec(),
            weights,
        }
    }

    /// Where each layer's weights start.
    fn layers(&self) -> impl Iterator<Item = (usize, usize, usize)> {
        let mut at = 0;
        self.sizes.windows(2).map(move |w| {
            let start = at;
            at += (w[0] + 1) * w[1];
            (start, w[0], w[1])
        })
    }

    /// The outputs at `x`, on the CPU.
    pub fn eval(&self, x: &[f32]) -> Vec<f32> {
        let mut v = x.to_vec();
        let last = self.sizes.len() - 2;
        for (l, (at, k, r)) in self.layers().enumerate() {
            v = self.weights[at..at + (k + 1) * r]
                .chunks_exact(k + 1)
                .map(|w| {
                    let s = w[k] + w.iter().zip(&v).map(|(a, b)| a * b).sum::<f32>();
                    if l == last { s } else { s.max(0.0) }
                })
                .collect();
        }
        v
    }

    /// The network as a file.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        b.extend((self.sizes.len() as u32).to_le_bytes());
        b.extend(self.sizes.iter().flat_map(|s| (*s as u32).to_le_bytes()));
        b.extend(self.weights.iter().flat_map(|w| w.to_le_bytes()));
        b
    }

    /// The network of a file [`Self::to_bytes`] wrote.
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let words = b.strip_prefix(&MAGIC)?.as_chunks::<4>().0;
        let (count, words) = words.split_first()?;
        let count = u32::from_le_bytes(*count) as usize;
        if !(2..=NN_LAYERS as usize + 1).contains(&count) || words.len() < count {
            return None;
        }
        let (sizes, weights) = words.split_at(count);
        let sizes: Vec<_> = sizes
            .iter()
            .map(|w| u32::from_le_bytes(*w) as usize)
            .collect();
        let expected: usize = sizes.windows(2).map(|w| (w[0] + 1) * w[1]).sum();
        (weights.len() == expected).then(|| Self {
            sizes,
            weights: weights.iter().map(|w| f32::from_le_bytes(*w)).collect(),
        })
    }
}

/// A network on the GPU, for `net_eval`.
pub struct NetworkBuffer {
    header: Allocation<NetGpu>,
    layout: NetGpu,
    bytes: Allocation<u8>,
}

impl NetworkBuffer {
    /// Records the upload of `network` into `list`, with a barrier for all that reads it after.
    pub fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        network: &Network,
    ) -> Result<Self, Error> {
        let f16s = |v: &[f32]| v.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>();
        let mut bytes = Vec::new();
        for (at, k, r) in network.layers() {
            let w = f16s(&network.weights[at..at + (k + 1) * r]);
            for row in (0..r).step_by(4) {
                for c in 0..=k {
                    for i in 0..4 {
                        bytes.extend(w[(row + i) * (k + 1) + c].to_le_bytes());
                    }
                }
            }
        }
        let mut header = NetGpu {
            fast: 0,
            plain: GpuPtr::NULL,
            matrices: [[0; 4]; 2],
            biases: [[0; 4]; 2],
        };
        let coop = !device.caps().cooperative_vector.is_empty();
        if coop {
            let fast = MatrixFormat::new(ComponentType::F16, MatrixLayout::InferencingOptimal);
            for (l, (at, k, r)) in network.layers().enumerate() {
                let w = &network.weights[at..at + (k + 1) * r];
                let matrix: Vec<f16> = w
                    .chunks_exact(k + 1)
                    .flat_map(|row| f16s(&row[..k]))
                    .collect();
                let bias: Vec<f32> = w.chunks_exact(k + 1).map(|row| row[k]).collect();
                bytes.resize(bytes.len().next_multiple_of(64), 0);
                header.matrices[l / 4][l % 4] = bytes.len() as u32;
                bytes.extend_from_slice(bytemuck::cast_slice(&converted(
                    device, &matrix, r, k, fast,
                )?));
                bytes.resize(bytes.len().next_multiple_of(64), 0);
                header.biases[l / 4][l % 4] = bytes.len() as u32;
                bytes.extend(f16s(&bias).iter().flat_map(|b| b.to_le_bytes()));
            }
        }
        let matrix_unit = cfg!(target_vendor = "apple");
        if matrix_unit {
            for (l, (at, k, r)) in network.layers().enumerate() {
                let (matrix, bias) = padded(&network.weights[at..at + (k + 1) * r], k, r);
                bytes.resize(bytes.len().next_multiple_of(64), 0);
                header.matrices[l / 4][l % 4] = bytes.len() as u32;
                bytes.extend(matrix.iter().flat_map(|w| w.to_le_bytes()));
                header.biases[l / 4][l % 4] = bytes.len() as u32;
                bytes.extend(bias.iter().flat_map(|b| b.to_le_bytes()));
            }
        }
        let buffer = place(device, list, &bytes, "network")?;
        header.plain = buffer.gpu().cast();
        if coop || matrix_unit {
            header.fast = buffer.gpu().address().0;
        }
        let layout = header;
        let header = place(device, list, &[header], "network header")?;
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        Ok(Self {
            header,
            layout,
            bytes: buffer,
        })
    }

    /// What `net_eval` takes.
    pub fn gpu(&self) -> GpuPtr<NetGpu> {
        self.header.gpu()
    }
}

/// A layer as Metal's matrix unit takes it: inputs x outputs, both padded to 16 with zeros, and the
/// biases as padded.
fn padded(weights: &[f32], inputs: usize, outputs: usize) -> (Vec<f16>, Vec<f16>) {
    let columns = outputs.next_multiple_of(16);
    let mut matrix = vec![f16::ZERO; inputs.next_multiple_of(16) * columns];
    let mut bias = vec![f16::ZERO; columns];
    for (o, w) in weights.chunks_exact(inputs + 1).enumerate() {
        for (i, w) in w[..inputs].iter().enumerate() {
            matrix[i * columns + o] = f16::from_f32(*w);
        }
        bias[o] = f16::from_f32(w[inputs]);
    }
    (matrix, bias)
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(64))]
struct MatrixBlock([u8; 64]);

/// The row-major `matrix` in `format`, padded to whole blocks.
fn converted(
    device: &Device,
    matrix: &[f16],
    rows: usize,
    columns: usize,
    format: MatrixFormat,
) -> Result<Vec<MatrixBlock>, Error> {
    let size = device.matrix_bytes(rows as u32, columns as u32, format)? as usize;
    let mut blocks = vec![MatrixBlock([0; 64]); size.div_ceil(size_of::<MatrixBlock>())];
    device.convert_matrix(
        &MatrixConversion {
            rows: rows as u32,
            columns: columns as u32,
            src_format: halves(MatrixLayout::RowMajor),
            dst_format: format,
        },
        bytemuck::cast_slice(matrix),
        bytemuck::cast_slice_mut(&mut blocks),
    )?;
    Ok(blocks)
}

/// Device memory of `values`, which `list` copies there.
fn place<T: bytemuck::Pod>(
    device: &Device,
    list: &mut CommandList<'_>,
    values: &[T],
    name: &str,
) -> Result<Allocation<T>, Error> {
    let mut host = device.gpu_malloc::<T>(MemoryKind::Upload, values.len() as u64, name)?;
    host.as_mut_slice()
        .expect("upload memory is mapped")
        .copy_from_slice(values);
    let local = device.gpu_malloc::<T>(MemoryKind::DeviceLocal, values.len() as u64, name)?;
    list.copy(
        local.gpu().cast::<u8>(),
        host.gpu().cast::<u8>(),
        size_of_val(values) as u64,
    );
    Ok(local)
}

/// What a fit minimizes: `nn_train.slang`'s `LOSS_*`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Loss {
    /// The squared error.
    Squares,
    /// The cross entropy of the outputs' softmax against targets that sum to 1.
    Choice,
    /// The squared error over the network's own value, which fits the mean of noisy targets of a
    /// high range.
    Relative,
}

/// Fits a network on the GPU. Per step the caller's kernel writes a batch into [`Self::inputs`]
/// and [`Self::targets`], then [`Self::step`] records the rest.
pub struct Trainer {
    device: Device,
    sizes: Vec<usize>,
    count: usize,
    weights: Allocation<f32>,
    moments: Allocation<f32>,
    values: Allocation<f32>,
    slopes: Allocation<f32>,
    targets: Allocation<f32>,
    losses: Allocation<f32>,
    forward: ComputePipeline,
    loss: ComputePipeline,
    backward: ComputePipeline,
    update: ComputePipeline,
    matrix_unit: Option<MatrixUnit>,
    steps: u32,
}

/// The multiplies of a step on Metal's matrix unit.
struct MatrixUnit {
    forward: ComputePipeline,
    backward: ComputePipeline,
    gradient: ComputePipeline,
    /// Per `chunk` samples, each weight's derivative over them.
    gradients: Allocation<f32>,
    chunk: usize,
}

impl Trainer {
    /// A fit of batches of `count` samples that starts from `network`. Records its upload into
    /// `list`.
    pub fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        network: &Network,
        count: usize,
    ) -> Result<Self, Error> {
        let pipeline = |entry| -> Result<_, Error> {
            let stage = ShaderStage::new(device, &nn_train::MODULE, entry, SpecData::default())?;
            Ok(device.create_compute_pipeline(&stage, entry)?)
        };
        let local = |rows: usize, name| {
            device.gpu_malloc::<f32>(MemoryKind::DeviceLocal, (rows * count) as u64, name)
        };
        let units = network.sizes.iter().map(|s| s + 1).sum();
        let matrix_unit = if cfg!(target_vendor = "apple") {
            // Enough chunks to fill the GPU, few enough that summing them is cheap.
            let chunk = (count / 8).clamp(1024, 4096);
            Some(MatrixUnit {
                forward: pipeline("matrix_forward")?,
                backward: pipeline("matrix_backward")?,
                gradient: pipeline("matrix_gradient")?,
                gradients: device.gpu_malloc::<f32>(
                    MemoryKind::DeviceLocal,
                    (network.weights.len() * count.div_ceil(chunk)) as u64,
                    "weight gradients",
                )?,
                chunk,
            })
        } else {
            None
        };
        let trainer = Self {
            device: device.clone(),
            weights: place(device, list, &network.weights, "weights")?,
            moments: place(
                device,
                list,
                &vec![0.0; 2 * network.weights.len()],
                "moments",
            )?,
            values: local(units, "layer values")?,
            slopes: local(units, "layer slopes")?,
            targets: local(network.sizes[network.sizes.len() - 1], "targets")?,
            losses: local(1, "losses")?,
            sizes: network.sizes.clone(),
            count,
            forward: pipeline("forward")?,
            loss: pipeline("loss")?,
            backward: pipeline("backward")?,
            update: pipeline("step")?,
            matrix_unit,
            steps: 0,
        };
        // Each layer's input to its biases.
        let ones = place(device, list, &vec![1.0f32; count], "ones")?;
        list.barrier(Stages::TRANSFER, Stages::TRANSFER, Hazards::empty());
        let mut row = 0;
        for width in &trainer.sizes[..trainer.sizes.len() - 1] {
            row += width;
            list.copy(
                trainer
                    .values
                    .gpu()
                    .offset((row * count) as u64)
                    .cast::<u8>(),
                ones.gpu().cast::<u8>(),
                (count * 4) as u64,
            );
            row += 1;
        }
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        Ok(trainer)
    }

    /// Where a kernel writes input `k` of sample `i`: at `k * count + i`.
    pub fn inputs(&self) -> GpuPtr<f32> {
        self.values.gpu()
    }

    /// Where a kernel writes the target of output `k` of sample `i`: at `k * count + i`.
    pub fn targets(&self) -> GpuPtr<f32> {
        self.targets.gpu()
    }

    /// Each sample's loss as of the last step.
    pub fn losses(&self) -> GpuPtr<f32> {
        self.losses.gpu()
    }

    /// Records one step of Adam at `rate` on the batch written before, compute shader writes to
    /// which it waits for. `weights` holds a weight per sample, or is null.
    pub fn step(
        &mut self,
        list: &mut CommandList<'_>,
        rate: f32,
        loss: Loss,
        weights: GpuPtr<f32>,
    ) {
        self.steps += 1;
        let n = self.count as u32;
        let layers = self.sizes.len() - 1;
        let chunk = self.matrix_unit.as_ref().map_or(self.count, |m| m.chunk);
        let chunks = self.count.div_ceil(chunk);
        let mut roots = Vec::with_capacity(layers);
        let (mut row, mut at) = (0u64, 0u64);
        for l in 0..layers {
            let (k, r) = (self.sizes[l], self.sizes[l + 1]);
            let next = row + ((k + 1) * self.count) as u64;
            roots.push(Root {
                weights: self.weights.gpu().offset(at),
                moments: self.moments.gpu().offset(2 * at),
                inputs: self.values.gpu().offset(row),
                outputs: self.values.gpu().offset(next),
                input_slopes: self.slopes.gpu().offset(row),
                slopes: self.slopes.gpu().offset(next),
                targets: self.targets.gpu(),
                sample_weights: weights,
                losses: self.losses.gpu(),
                net: GpuPtr::NULL,
                count: n,
                width: k as u32,
                height: r as u32,
                last: u32::from(l + 1 == layers),
                loss: match loss {
                    Loss::Squares => nn_train::LOSS_SQUARES,
                    Loss::Choice => nn_train::LOSS_CHOICE,
                    Loss::Relative => nn_train::LOSS_RELATIVE,
                },
                step: self.steps,
                rate,
                block: (at / 4) as u32,
                gradients: self.matrix_unit.as_ref().map_or(GpuPtr::NULL, |m| {
                    m.gradients.gpu().offset(at * chunks as u64)
                }),
                chunk: chunk as u32,
                chunks: chunks as u32,
            });
            row = next;
            at += ((k + 1) * r) as u64;
        }
        let groups = n.div_ceil(32);
        let tiles = |rows: u32| rows.div_ceil(nn_train::MATRIX_TILE);
        let wait = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        wait(list);
        for r in &roots {
            match &self.matrix_unit {
                Some(m) => list.dispatch_inline(&m.forward, r, [groups, tiles(r.height), 1]),
                None => list.dispatch_inline(&self.forward, r, [groups, r.height, 1]),
            }
            wait(list);
        }
        let last = roots.last().expect("a layer");
        list.dispatch_inline(&self.loss, last, [groups, 1, 1]);
        wait(list);
        for r in roots[1..].iter().rev() {
            match &self.matrix_unit {
                Some(m) => list.dispatch_inline(&m.backward, r, [groups, tiles(r.width), 1]),
                None => list.dispatch_inline(&self.backward, r, [groups, r.width, 1]),
            }
            wait(list);
        }
        if let Some(m) = &self.matrix_unit {
            for r in &roots {
                let extent = [tiles(r.width + 1), tiles(r.height), r.chunks];
                list.dispatch_inline(&m.gradient, r, extent);
            }
            wait(list);
        }
        for r in &roots {
            let weights = (r.width + 1) * r.height;
            list.dispatch_inline(&self.update, r, [weights.div_ceil(32), 1, 1]);
        }
        wait(list);
    }

    /// The network as of the steps submitted so far, once `wait` has waited for a list.
    pub fn network(
        &self,
        mut list: CommandList<'_>,
        wait: impl FnOnce(CommandList<'_>),
    ) -> Result<Network, Error> {
        let count = self.weights.len();
        let host = self
            .device
            .gpu_malloc::<f32>(MemoryKind::Readback, count, "fitted weights")?;
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        list.copy(
            host.gpu().cast::<u8>(),
            self.weights.gpu().cast::<u8>(),
            count * 4,
        );
        list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        wait(list);
        Ok(Network {
            sizes: self.sizes.clone(),
            weights: host.as_slice().expect("readback memory is mapped").to_vec(),
        })
    }
}

fn halves(layout: MatrixLayout) -> MatrixFormat {
    MatrixFormat::new(ComponentType::F16, layout)
}

/// Fits a network while frames render: kernels of any stage give `net_learn` samples at
/// [`Self::gpu`], and [`Self::step`] takes a step on them, whose weights `net_eval` reads at
/// [`Self::network`] from then on.
pub struct Learner {
    sizes: Vec<usize>,
    net: NetworkBuffer,
    header: Allocation<NetLearnGpu>,
    layout: NetLearnGpu,
    /// The training copy.
    weights: Allocation<f16>,
    means: Allocation<f32>,
    /// The means in the training layout, with cooperative vectors.
    mean_weights: Option<Allocation<f16>>,
    /// And their matrices row by row, on the way to `NetGpu::plain`.
    unpacked: Option<(Allocation<u8>, ComputePipeline)>,
    masters: Allocation<f32>,
    moments: Allocation<f32>,
    /// Without `rows`.
    _slopes: Option<Allocation<u32>>,
    rows: Option<Rows>,
    update: ComputePipeline,
    steps: u32,
}

/// Where layer `l` of a network of `sizes` starts among a [`Learner`]'s rows, in bytes; past the last
/// one, the size of them all.
fn unpacked_at(sizes: &[usize], l: usize) -> u64 {
    let layer = |s: &[usize]| (2 * s[0] * s[1]).next_multiple_of(64) as u64;
    sizes.windows(2).take(l).map(layer).sum()
}

/// Where a [`Learner`] keeps its weights.
pub(crate) struct LearnerState {
    pub weights: GpuPtr<f16>,
    pub masters: GpuPtr<f32>,
    pub moments: GpuPtr<f32>,
    pub means: GpuPtr<f32>,
    pub outputs: std::ops::Range<u32>,
}

/// What `net_learn` keeps of the samples of a step on Metal, whose matrix unit multiplies them into
/// the weights' slopes.
struct Rows {
    _samples: Allocation<u8>,
    _taken: Allocation<u32>,
    /// Per `chunk` samples, each weight's slope over them.
    gradients: Allocation<f32>,
    chunk: u32,
    chunks: u32,
    gradient: ComputePipeline,
    publish: ComputePipeline,
}

impl Learner {
    /// Learns from `network` on, `samples` a step. Records the upload into `list`.
    pub fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        network: &Network,
        samples: u32,
    ) -> Result<Self, Error> {
        let pipeline = |entry| -> Result<_, Error> {
            let stage =
                ShaderStage::new(device, &nn_learn_step::MODULE, entry, SpecData::default())?;
            Ok(device.create_compute_pipeline(&stage, entry)?)
        };
        let net = NetworkBuffer::new(device, list, network)?;
        let coop = !device.caps().cooperative_vector.is_empty();
        let mut layout = NetLearnGpu {
            weights: 0,
            slopes: 0,
            net: net.gpu(),
            share: 1.0 / samples as f32,
            fixed: u32::from(!coop),
            matrices: [[0; 4]; 2],
            biases: [[0; 4]; 2],
            rows: 0,
            taken: GpuPtr::NULL,
            capacity: samples,
            reserved0: 0,
            inputs: [[0; 4]; 2],
            outputs: [[0; 4]; 2],
        };
        let by_rows = cfg!(target_vendor = "apple");
        let training = halves(MatrixLayout::TrainingOptimal);
        let mut values: Vec<f16> = Vec::new();
        let mut kept = 0u64;
        for (l, (at, k, r)) in network.layers().enumerate() {
            let w = &network.weights[at..at + (k + 1) * r];
            if coop {
                let matrix: Vec<f16> = w
                    .chunks_exact(k + 1)
                    .flat_map(|row| row[..k].iter().map(|v| f16::from_f32(*v)))
                    .collect();
                values.resize(values.len().next_multiple_of(32), f16::ZERO);
                layout.matrices[l / 4][l % 4] = 2 * values.len() as u32;
                values.extend_from_slice(bytemuck::cast_slice(&converted(
                    device, &matrix, r, k, training,
                )?));
                layout.biases[l / 4][l % 4] = 2 * values.len() as u32;
                values.extend(w.chunks_exact(k + 1).map(|row| f16::from_f32(row[k])));
            } else if by_rows {
                let (matrix, bias) = padded(w, k, r);
                layout.matrices[l / 4][l % 4] = 2 * values.len() as u32;
                values.extend(matrix);
                layout.biases[l / 4][l % 4] = 2 * values.len() as u32;
                values.extend(&bias);
                let mut place = |bytes: usize| {
                    let at = u32::try_from(kept).expect("a step's samples under 4 GB");
                    kept += (bytes as u64 * u64::from(samples)).next_multiple_of(64);
                    at
                };
                layout.inputs[l / 4][l % 4] = place(2 * (k.next_multiple_of(16) + 1));
                layout.outputs[l / 4][l % 4] = place(4 * bias.len());
            } else {
                for row in (0..r).step_by(4) {
                    for c in 0..=k {
                        values.extend((0..4).map(|i| f16::from_f32(w[(row + i) * (k + 1) + c])));
                    }
                }
            }
        }
        let weights = place(device, list, &values, "learning weights")?;
        let mean_weights = coop
            .then(|| place(device, list, &values, "mean weights"))
            .transpose()?;
        let unpacked = coop
            .then(|| -> Result<_, Error> {
                let bytes = unpacked_at(&network.sizes, network.sizes.len() - 1);
                let rows = device.gpu_malloc::<u8>(MemoryKind::DeviceLocal, bytes, "mean rows")?;
                Ok((rows, pipeline("unpack")?))
            })
            .transpose()?;
        let masters: Vec<f32> = values.iter().map(|v| v.to_f32()).collect();
        let (mut slopes, mut rows) = (None, None);
        if by_rows {
            let device_local = MemoryKind::DeviceLocal;
            let chunk = (samples / 8).clamp(1024, 4096);
            let chunks = samples.div_ceil(chunk);
            let rows = rows.insert(Rows {
                _samples: device.gpu_malloc::<u8>(device_local, kept, "learning samples")?,
                _taken: place(device, list, &[0], "learning sample count")?,
                gradients: device.gpu_malloc::<f32>(
                    device_local,
                    values.len() as u64 * u64::from(chunks),
                    "weight gradients",
                )?,
                chunk,
                chunks,
                gradient: pipeline("row_gradient")?,
                publish: pipeline("publish")?,
            });
            layout.rows = rows._samples.gpu().address().0;
            layout.taken = rows._taken.gpu();
        } else {
            let sums = slopes.insert(place(
                device,
                list,
                &vec![0u32; values.len()],
                "slope sums",
            )?);
            layout.slopes = sums.gpu().address().0;
        }
        layout.weights = weights.gpu().address().0;
        let learner = Self {
            sizes: network.sizes.clone(),
            net,
            header: place(device, list, &[layout], "learner")?,
            layout,
            weights,
            means: place(device, list, &masters, "mean weights")?,
            mean_weights,
            unpacked,
            moments: place(device, list, &vec![0.0; 2 * masters.len()], "moments")?,
            masters: place(device, list, &masters, "master weights")?,
            _slopes: slopes,
            rows,
            update: pipeline("learn_step")?,
            steps: 0,
        };
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        Ok(learner)
    }

    /// What `net_learn` takes.
    pub fn gpu(&self) -> GpuPtr<NetLearnGpu> {
        self.header.gpu()
    }

    /// The training copy, the masters it rounds, their two moments and running means, all in one
    /// order, the output layer's part of which starts at the first index and ends at the second.
    pub(crate) fn state(&self) -> LearnerState {
        let count = self.masters.len() as u32;
        let last = self.sizes.len() - 2;
        let start = if self.layout.fixed == 0 || self.rows.is_some() {
            self.layout.matrices[last / 4][last % 4] / 2
        } else {
            count - ((self.sizes[last] + 1) * self.sizes[last + 1]) as u32
        };
        LearnerState {
            weights: self.weights.gpu().cast(),
            masters: self.masters.gpu(),
            moments: self.moments.gpu(),
            means: self.means.gpu(),
            outputs: start..count,
        }
    }

    /// The network as `net_eval` reads it.
    pub fn network(&self) -> &NetworkBuffer {
        &self.net
    }

    /// Records a copy of the network to memory that [`Self::copied`] reads once the list has run.
    pub fn copy(
        &self,
        device: &Device,
        list: &mut CommandList<'_>,
    ) -> Result<Allocation<f16>, Error> {
        let (from, count) = match &self.mean_weights {
            Some(w) => (w.gpu().cast::<u8>(), w.len()),
            None => {
                let weights: usize = self.sizes.windows(2).map(|s| (s[0] + 1) * s[1]).sum();
                (self.net.layout.plain.cast(), weights as u64)
            }
        };
        let host = device.gpu_malloc::<f16>(MemoryKind::Readback, count, "network copy")?;
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        list.copy(host.gpu().cast(), from, count * 2);
        list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        Ok(host)
    }

    /// The network of a [`Self::copy`].
    pub fn copied(&self, device: &Device, copy: &Allocation<f16>) -> Result<Network, Error> {
        let from = copy.as_slice().expect("readback memory is mapped");
        let mut weights = Vec::new();
        let mut at = 0;
        for (l, s) in self.sizes.windows(2).enumerate() {
            let (k, r) = (s[0], s[1]);
            if self.mean_weights.is_some() {
                let of = |offsets: &[[u32; 4]; 2]| offsets[l / 4][l % 4] as usize / 2;
                let training = halves(MatrixLayout::TrainingOptimal);
                let start = of(&self.layout.matrices);
                let size = device.matrix_bytes(r as u32, k as u32, training)? as usize;
                let mut rows = vec![MatrixBlock([0; 64]); (k * r * 2).div_ceil(64)];
                device.convert_matrix(
                    &MatrixConversion {
                        rows: r as u32,
                        columns: k as u32,
                        src_format: training,
                        dst_format: halves(MatrixLayout::RowMajor),
                    },
                    bytemuck::cast_slice(&from[start..start + size / 2]),
                    bytemuck::cast_slice_mut(&mut rows),
                )?;
                let rows: &[f16] = bytemuck::cast_slice(&rows);
                let bias = &from[of(&self.layout.biases)..];
                for (row, bias) in rows.chunks_exact(k).zip(&bias[..r]) {
                    weights.extend(row.iter().map(|w| w.to_f32()));
                    weights.push(bias.to_f32());
                }
            } else {
                // Four outputs side by side, an input after the other.
                for row in 0..r {
                    let group = at + row / 4 * 4 * (k + 1);
                    weights.extend((0..=k).map(|c| from[group + 4 * c + row % 4].to_f32()));
                }
                at += r * (k + 1);
            }
        }
        Ok(Network {
            sizes: self.sizes.clone(),
            weights,
        })
    }

    /// Records a step of Adam at `rate` on the samples that compute and ray tracing work recorded
    /// before gave, and with `publish` the copy of the weights to [`Self::network`], as a running
    /// mean of which a step keeps the share `keep`: 0 for the weights themselves, 0.99 for noisy
    /// samples. `net_eval` must not run on other queues meanwhile.
    pub fn step(&mut self, list: &mut CommandList<'_>, rate: f32, keep: f32, publish: bool) {
        let shaders = Stages::COMPUTE | Stages::RAY;
        self.steps += 1;
        let count = self.masters.len() as u32;
        let plain = self.net.layout.plain;
        let root = nn_learn_step::Root {
            learner: self.header.gpu(),
            weights: self.weights.gpu().cast(),
            means: self.means.gpu(),
            mean_weights: match (&self.mean_weights, &self.rows) {
                (Some(w), _) => w.gpu().cast(),
                (None, Some(_)) => GpuPtr::NULL,
                (None, None) => plain.cast(),
            },
            masters: self.masters.gpu(),
            moments: self.moments.gpu(),
            plain,
            matrix: GpuPtr::NULL,
            bias: GpuPtr::NULL,
            count,
            step: self.steps,
            rate,
            width: 0,
            height: 0,
            keep,
            gradients: (self.rows.as_ref()).map_or(GpuPtr::NULL, |r| r.gradients.gpu()),
            chunk: self.rows.as_ref().map_or(0, |r| r.chunk),
            chunks: self.rows.as_ref().map_or(0, |r| r.chunks),
            layer: 0,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
        };
        list.barrier(shaders, Stages::COMPUTE, Hazards::empty());
        if let Some(rows) = &self.rows {
            for (l, s) in self.sizes.windows(2).enumerate() {
                let root = nn_learn_step::Root {
                    width: s[0].next_multiple_of(16) as u32,
                    height: s[1].next_multiple_of(16) as u32,
                    layer: l as u32,
                    ..root
                };
                let tile = nn_learn_step::GRADIENT_TILE;
                let tiles = [(root.width + 1).div_ceil(tile), root.height.div_ceil(tile)];
                list.dispatch_inline(&rows.gradient, &root, [tiles[0], tiles[1], rows.chunks]);
            }
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        list.dispatch_inline(&self.update, &root, [count.div_ceil(64), 1, 1]);
        list.barrier(
            Stages::COMPUTE,
            shaders | Stages::TRANSFER,
            Hazards::empty(),
        );
        if !publish || self.net.layout.fast == 0 {
            return;
        }
        let mut block = 0;
        for (l, s) in self.sizes.windows(2).enumerate() {
            let (k, r) = (s[0] as u32, s[1] as u32);
            let of = |offsets: &[[u32; 4]; 2]| u64::from(offsets[l / 4][l % 4]);
            let bytes = self.net.bytes.gpu();
            let (matrix, bias) = (of(&self.net.layout.matrices), of(&self.net.layout.biases));
            if let Some(w) = &self.mean_weights {
                let w = w.gpu().cast::<u8>();
                list.convert_matrix(
                    &MatrixConversion {
                        rows: r,
                        columns: k,
                        src_format: halves(MatrixLayout::TrainingOptimal),
                        dst_format: halves(MatrixLayout::InferencingOptimal),
                    },
                    w.offset(of(&self.layout.matrices)).address(),
                    bytes.offset(matrix).address(),
                );
                list.copy(
                    bytes.offset(bias),
                    w.offset(of(&self.layout.biases)),
                    u64::from(r) * 2,
                );
                if let Some((rows, _)) = &self.unpacked {
                    list.convert_matrix(
                        &MatrixConversion {
                            rows: r,
                            columns: k,
                            src_format: halves(MatrixLayout::TrainingOptimal),
                            dst_format: halves(MatrixLayout::RowMajor),
                        },
                        w.offset(of(&self.layout.matrices)).address(),
                        rows.gpu().offset(unpacked_at(&self.sizes, l)).address(),
                    );
                }
            } else if let Some(rows) = &self.rows {
                let root = nn_learn_step::Root {
                    means: (self.means.gpu()).offset(of(&self.layout.matrices) / 2),
                    plain: plain.offset(block),
                    matrix: bytes.offset(matrix).cast(),
                    bias: bytes.offset(bias).cast(),
                    width: k,
                    height: r,
                    ..root
                };
                list.dispatch_inline(
                    &rows.publish,
                    &root,
                    [(k + 1).div_ceil(8), r.div_ceil(8), 1],
                );
            }
            block += u64::from(r / 4 * (k + 1));
        }
        if let (Some(w), Some((rows, unpack))) = (&self.mean_weights, &self.unpacked) {
            list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
            let mut block = 0;
            for (l, s) in self.sizes.windows(2).enumerate() {
                let (k, r) = (s[0] as u32, s[1] as u32);
                let bias = u64::from(self.layout.biases[l / 4][l % 4]);
                let root = nn_learn_step::Root {
                    plain: plain.offset(block),
                    matrix: rows.gpu().offset(unpacked_at(&self.sizes, l)).cast(),
                    bias: w.gpu().cast::<u8>().offset(bias).cast(),
                    width: k,
                    height: r,
                    ..root
                };
                list.dispatch_inline(unpack, &root, [(k + 1).div_ceil(8), r.div_ceil(8), 1]);
                block += u64::from(r / 4 * (k + 1));
            }
        }
        list.barrier(
            Stages::COMPUTE | Stages::TRANSFER,
            shaders,
            Hazards::empty(),
        );
    }
}
