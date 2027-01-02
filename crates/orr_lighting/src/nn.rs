//! Small fully connected networks that learn while frames render: kernels ask them with `nn.slang`'s
//! `net_eval` and teach them with `nn/learn.slang`'s `net_learn`, and [`Learner`] takes the steps
//! between.

use half::f16;
use orr_gpu::{
    Allocation, CommandList, ComponentType, Device, GpuPtr, Hazards, MATRIX_ALIGN,
    MatrixConversion, MatrixFormat, MatrixLayout, MemoryKind, Stages,
};

use crate::Error;
use crate::scene::device_local;
use crate::shaders::nn::NN_LAYERS;
use crate::shaders::nn::step;
use crate::shaders::types::{NetGpu, NetLearnGpu};
use crate::support::{Masked, SupportSet};

/// Whether kernels of the matrices [`padded`] makes multiply them on Metal's matrix unit.
pub(crate) const MATRIX_UNIT: bool = cfg!(target_vendor = "apple");

/// A layer's weights, per output one for each input and then the bias.
struct Layer {
    weights: Vec<f32>,
    inputs: usize,
    outputs: usize,
}

/// Random weights to learn from for a network of `sizes`: its inputs, each hidden layer's width and
/// its outputs, all multiples of 4.
fn random_layers(sizes: &[usize]) -> Vec<Layer> {
    assert!(
        (2..=NN_LAYERS as usize + 1).contains(&sizes.len())
            && sizes.iter().all(|s| *s > 0 && s % 4 == 0),
        "network sizes {sizes:?}"
    );
    let mut s = 3u32;
    let mut random = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s >> 8) as f32 / (1u32 << 24) as f32
    };
    let layer = |w: &[usize]| {
        // He et al.'s uniform range for layers of max(x, 0).
        let reach = (6.0 / w[0] as f32).sqrt();
        let mut weights = Vec::with_capacity((w[0] + 1) * w[1]);
        for _ in 0..w[1] {
            weights.extend((0..w[0]).map(|_| (random() * 2.0 - 1.0) * reach));
            weights.push(0.0);
        }
        Layer {
            weights,
            inputs: w[0],
            outputs: w[1],
        }
    };
    sizes.windows(2).map(layer).collect()
}

impl Layer {
    /// Per four outputs, four halves for each input, then for the bias (`NetGpu.plain`).
    fn blocks(&self) -> impl Iterator<Item = f16> {
        let row = self.inputs + 1;
        (0..self.outputs).step_by(4).flat_map(move |block| {
            (0..row).flat_map(move |c| {
                (0..4).map(move |i| f16::from_f32(self.weights[(block + i) * row + c]))
            })
        })
    }

    /// The row-major matrix without the biases, and those.
    fn split(&self) -> (Vec<f16>, Vec<f16>) {
        let rows = self.weights.chunks_exact(self.inputs + 1);
        let matrix = rows
            .clone()
            .flat_map(|row| row[..self.inputs].iter().map(|w| f16::from_f32(*w)));
        (
            matrix.collect(),
            rows.map(|row| f16::from_f32(row[self.inputs])).collect(),
        )
    }

    /// As Metal's matrix unit takes it: inputs x outputs, both padded to 16 with zeros, and the
    /// biases as padded.
    fn padded(&self) -> (Vec<f16>, Vec<f16>) {
        let columns = self.outputs.next_multiple_of(16);
        let mut matrix = vec![f16::ZERO; self.inputs.next_multiple_of(16) * columns];
        let mut bias = vec![f16::ZERO; columns];
        for (o, w) in self.weights.chunks_exact(self.inputs + 1).enumerate() {
            for (i, w) in w[..self.inputs].iter().enumerate() {
                matrix[i * columns + o] = f16::from_f32(*w);
            }
            bias[o] = f16::from_f32(w[self.inputs]);
        }
        (matrix, bias)
    }
}

/// A network on the GPU, for `net_eval`.
struct NetworkBuffer {
    header: Allocation<NetGpu>,
    layout: NetGpu,
    bytes: Allocation<u8>,
}

impl NetworkBuffer {
    /// Records the upload of the network of `layers` into `list`, for kernels that train cooperative
    /// vectors where `vectors`.
    fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        layers: &[Layer],
        vectors: bool,
    ) -> Result<Self, Error> {
        let mut bytes: Vec<u8> = Vec::new();
        for layer in layers {
            bytes.extend(layer.blocks().flat_map(f16::to_le_bytes));
        }
        let mut layout = NetGpu {
            fast: 0,
            plain: GpuPtr::NULL,
            matrices: [0; 4],
            biases: [0; 4],
        };
        for (l, layer) in layers.iter().enumerate() {
            let (matrix, bias) = if vectors {
                let (matrix, bias) = layer.split();
                let format = halves(MatrixLayout::InferencingOptimal);
                (converted(device, &matrix, layer, format)?, bias)
            } else if MATRIX_UNIT {
                let (matrix, bias) = layer.padded();
                (bytemuck::cast_slice(&matrix).to_vec(), bias)
            } else {
                break;
            };
            bytes.resize(bytes.len().next_multiple_of(MATRIX_ALIGN as usize), 0);
            layout.matrices[l] = bytes.len() as u32;
            bytes.extend(matrix);
            bytes.resize(bytes.len().next_multiple_of(MATRIX_ALIGN as usize), 0);
            layout.biases[l] = bytes.len() as u32;
            bytes.extend_from_slice(bytemuck::cast_slice(&bias));
        }
        let bytes = place(device, list, &bytes, "network")?;
        layout.plain = bytes.gpu().cast();
        if vectors || MATRIX_UNIT {
            layout.fast = bytes.gpu().address().0;
        }
        Ok(Self {
            header: place(device, list, &[layout], "network header")?,
            layout,
            bytes,
        })
    }
}

/// `layer`'s row-major `matrix` in `format`.
fn converted(
    device: &Device,
    matrix: &[f16],
    layer: &Layer,
    format: MatrixFormat,
) -> Result<Vec<u8>, Error> {
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C, align(64))]
    struct Block([u8; 64]);
    let (rows, columns) = (layer.outputs as u32, layer.inputs as u32);
    let size = device.matrix_bytes(rows, columns, format)? as usize;
    let mut blocks = vec![Block([0; 64]); size.div_ceil(size_of::<Block>())];
    device.convert_matrix(
        &MatrixConversion {
            rows,
            columns,
            src_format: halves(MatrixLayout::RowMajor),
            dst_format: format,
        },
        bytemuck::cast_slice(matrix),
        bytemuck::cast_slice_mut(&mut blocks),
    )?;
    Ok(bytemuck::cast_slice(&blocks).to_vec())
}

fn halves(layout: MatrixLayout) -> MatrixFormat {
    MatrixFormat::new(ComponentType::F16, layout)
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

/// How a step moves a [`Learner`]'s weights.
#[derive(Clone, Copy)]
pub(crate) struct Step {
    /// Where the GPU keeps the step's samples, of which none leaves the network as it is, and the steps
    /// before it that had any.
    pub(crate) batch: GpuPtr<[u32; 2]>,
    /// Adam's rate.
    pub(crate) rate: f32,
    /// The share of the weights' running means, which `net_eval` reads, that the step keeps.
    pub(crate) keep: f32,
    /// The share of the slopes' mean squares that the step keeps: `NET_KEEP_SQUARES`, less while
    /// what the network learns changes fast.
    pub(crate) keep_squares: f32,
    /// Whether `net_eval` reads the means as of this step.
    pub(crate) publish: bool,
}

/// Fits a network while frames render: compute kernels give `net_learn` samples at [`Self::gpu`],
/// and [`Self::step`] takes a step on them, whose weights `net_eval` reads at [`Self::network`] from
/// then on.
pub(crate) struct Learner {
    sizes: Vec<usize>,
    net: NetworkBuffer,
    header: Allocation<NetLearnGpu>,
    layout: NetLearnGpu,
    /// What `layout` names beside `mean_weights` and `rows`.
    _weights: Allocation<f16>,
    _masters: Allocation<f32>,
    _moments: Allocation<f32>,
    _means: Allocation<f32>,
    /// The means in the training layout, with cooperative vectors.
    mean_weights: Option<Allocation<f16>>,
    /// Without `rows`.
    _slopes: Option<Allocation<u32>>,
    _rows: Option<Rows>,
}

/// What `net_learn` keeps of the samples of a step on Metal, whose matrix unit multiplies them into
/// the weights' slopes.
struct Rows {
    _samples: Allocation<u8>,
    _taken: Allocation<u32>,
    /// Per chunk of the samples, each weight's slope over them.
    _gradients: Allocation<f32>,
}

impl Learner {
    /// Learns a network of `sizes` ([`random_layers`]) from random weights on, from at most `samples`
    /// samples a step. Records the upload into `list`.
    pub(crate) fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        sizes: &[usize],
        samples: u32,
    ) -> Result<Self, Error> {
        let vectors = device.caps().kernels.cooperative_vector_training;
        let layers = random_layers(sizes);
        let net = NetworkBuffer::new(device, list, &layers, vectors)?;
        let mut layout = NetLearnGpu {
            weights: 0,
            slopes: 0,
            masters: GpuPtr::NULL,
            moments: GpuPtr::NULL,
            means: GpuPtr::NULL,
            mean_weights: GpuPtr::NULL,
            rows: 0,
            taken: GpuPtr::NULL,
            gradients: GpuPtr::NULL,
            share: 1.0 / samples as f32,
            capacity: samples,
            matrices: [0; 4],
            biases: [0; 4],
            inputs: [0; 4],
            outputs: [0; 4],
            count: 0,
            last: 0,
            chunk: 0,
            chunks: 0,
        };
        let mut values: Vec<f16> = Vec::new();
        let mut kept = 0u64;
        for (l, layer) in layers.iter().enumerate() {
            if vectors {
                let align = MATRIX_ALIGN as usize / size_of::<f16>();
                values.resize(values.len().next_multiple_of(align), f16::ZERO);
            }
            layout.matrices[l] = size_of_val(&*values) as u32;
            layout.last = values.len() as u32;
            if vectors {
                let (matrix, bias) = layer.split();
                let training = halves(MatrixLayout::TrainingOptimal);
                let matrix = converted(device, &matrix, layer, training)?;
                values.extend(bytemuck::pod_collect_to_vec::<u8, f16>(&matrix));
                layout.biases[l] = size_of_val(&*values) as u32;
                values.extend(bias);
            } else if MATRIX_UNIT {
                let (matrix, bias) = layer.padded();
                values.extend(matrix);
                values.extend(&bias);
                let mut room = |bytes: usize| {
                    let at = u32::try_from(kept).expect("a step's samples under 4 GB");
                    kept += (bytes as u64 * u64::from(samples)).next_multiple_of(64);
                    at
                };
                let inputs = layer.inputs.next_multiple_of(16) + 1;
                layout.inputs[l] = room(size_of::<f16>() * inputs);
                layout.outputs[l] = room(size_of::<f32>() * bias.len());
            } else {
                values.extend(layer.blocks());
            }
        }
        let weights = place(device, list, &values, "learning weights")?;
        let mean_weights = vectors
            .then(|| place(device, list, &values, "mean weights"))
            .transpose()?;
        let floats: Vec<f32> = values.iter().map(|v| v.to_f32()).collect();
        let masters = place(device, list, &floats, "master weights")?;
        let means = place(device, list, &floats, "running means")?;
        let moments = place(device, list, &vec![0.0; 2 * floats.len()], "moments")?;
        layout.weights = weights.gpu().address().0;
        layout.masters = masters.gpu();
        layout.moments = moments.gpu();
        layout.means = means.gpu();
        layout.mean_weights = match &mean_weights {
            Some(w) => w.gpu().cast(),
            None if MATRIX_UNIT => GpuPtr::NULL,
            // Those that `net_eval`'s plain math reads.
            None => net.layout.plain.cast(),
        };
        layout.count = floats.len() as u32;
        let (mut slopes, mut rows) = (None, None);
        if MATRIX_UNIT {
            // Enough chunks to fill the GPU, few enough that summing them is cheap.
            layout.chunk = (samples / 8).clamp(1024, 4096);
            layout.chunks = samples.div_ceil(layout.chunk);
            let gradients = u64::from(layout.count) * u64::from(layout.chunks);
            let rows = rows.insert(Rows {
                _samples: device_local(device, kept, "learning samples")?,
                _taken: place(device, list, &[0], "learning sample count")?,
                _gradients: device_local(device, gradients, "weight gradients")?,
            });
            layout.rows = rows._samples.gpu().address().0;
            layout.taken = rows._taken.gpu();
            layout.gradients = rows._gradients.gpu();
        } else {
            let sums = vec![0u32; values.len()];
            let sums = slopes.insert(place(device, list, &sums, "slope sums")?);
            layout.slopes = sums.gpu().address().0;
        }
        Ok(Self {
            sizes: sizes.to_vec(),
            net,
            header: place(device, list, &[layout], "learner")?,
            layout,
            _weights: weights,
            _masters: masters,
            _moments: moments,
            _means: means,
            mean_weights,
            _slopes: slopes,
            _rows: rows,
        })
    }

    /// What `net_learn` takes.
    pub(crate) fn gpu(&self) -> GpuPtr<NetLearnGpu> {
        self.header.gpu()
    }

    /// What `net_eval` takes.
    pub(crate) fn network(&self) -> GpuPtr<NetGpu> {
        self.net.header.gpu()
    }

    /// Records `step`, by the kernels of `set`, on the samples that compute work recorded before
    /// gave.
    pub(crate) fn step(&self, list: &mut CommandList<'_>, set: &SupportSet, step: Step) {
        let kernel = |k| set.get(k).expect("a set with a network's kernels");
        let root = step::Root {
            learner: self.header.gpu(),
            batch: step.batch,
            plain: self.net.layout.plain,
            matrix: GpuPtr::NULL,
            bias: GpuPtr::NULL,
            layer: 0,
            width: 0,
            height: 0,
            rate: step.rate,
            keep: step.keep,
            keep_squares: step.keep_squares,
        };
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        if MATRIX_UNIT {
            let gradient = kernel(Masked::LearnRowGradient);
            for (l, s) in self.sizes.windows(2).enumerate() {
                let root = step::Root {
                    layer: l as u32,
                    width: s[0] as u32,
                    height: s[1] as u32,
                    ..root
                };
                let wide = s[0].next_multiple_of(16) as u32 + 1;
                let [x, y] = [wide, root.height].map(|n| n.div_ceil(step::GRADIENT_TILE));
                list.dispatch_inline(gradient, &root, [x, y, self.layout.chunks]);
            }
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        let groups = [self.layout.count.div_ceil(64), 1, 1];
        list.dispatch_inline(kernel(Masked::LearnStep), &root, groups);
        list.barrier(
            Stages::COMPUTE,
            Stages::COMPUTE | Stages::TRANSFER,
            Hazards::empty(),
        );
        if !step.publish || self.net.layout.fast == 0 {
            return;
        }
        let bytes = self.net.bytes.gpu();
        let mut block = 0;
        for (l, s) in self.sizes.windows(2).enumerate() {
            let (k, r) = (s[0] as u32, s[1] as u32);
            let matrix = bytes.offset(u64::from(self.net.layout.matrices[l]));
            let bias = bytes.offset(u64::from(self.net.layout.biases[l]));
            if let Some(w) = &self.mean_weights {
                let w = w.gpu().cast::<u8>();
                let from = u64::from(self.layout.matrices[l]);
                list.convert_matrix(
                    &MatrixConversion {
                        rows: r,
                        columns: k,
                        src_format: halves(MatrixLayout::TrainingOptimal),
                        dst_format: halves(MatrixLayout::InferencingOptimal),
                    },
                    w.offset(from).address(),
                    matrix.address(),
                );
                let from = u64::from(self.layout.biases[l]);
                list.copy(bias, w.offset(from), u64::from(r) * size_of::<f16>() as u64);
            } else {
                let root = step::Root {
                    plain: root.plain.offset(block),
                    matrix: matrix.cast(),
                    bias: bias.cast(),
                    layer: l as u32,
                    width: k,
                    height: r,
                    ..root
                };
                let groups = [(k + 1).div_ceil(8), r.div_ceil(8), 1];
                list.dispatch_inline(kernel(Masked::LearnPublish), &root, groups);
            }
            block += u64::from(r / 4 * (k + 1));
        }
        list.barrier(
            Stages::COMPUTE | Stages::TRANSFER,
            Stages::COMPUTE,
            Hazards::empty(),
        );
    }
}
