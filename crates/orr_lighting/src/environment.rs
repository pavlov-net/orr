//! The baked environment: each frame the linked environment is evaluated at the scene's first focus
//! into an equal-area octahedral map, then reduced to its mean and an importance pyramid for
//! sampling.

use std::sync::Arc;

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, Format, GpuPtr, Hazards, ImageSlots,
    MemoryKind, PipelineJobs, Stages, StorageImageIndex, Texture, TextureDesc, TextureMemory,
    TextureUsage, ViewDesc,
};
use orr_scene::SceneRoot;

use crate::scene::{Roots, SceneKernels};
use crate::shaders::environment::{bake, pyramid};
use crate::shaders::types::EnvironmentGpu;
use crate::{Error, KernelSet, job};

/// Texels per side of the baked map.
pub const ENVIRONMENT_SIZE: u32 = 256;

const LEVELS: u32 = ENVIRONMENT_SIZE.trailing_zeros();
const GROUPS: u32 = ENVIRONMENT_SIZE / 8;
const PYRAMID_ROOTS: usize = LEVELS as usize + 1;

/// Floats in the importance pyramid: every level from `ENVIRONMENT_SIZE`$^2$ down to 1.
const PYRAMID_LEN: u64 = (4 * ENVIRONMENT_SIZE as u64 * ENVIRONMENT_SIZE as u64 - 1) / 3;

pub(crate) struct BakePipelines {
    bake: ComputePipeline,
    mean: ComputePipeline,
    build: ComputePipeline,
}

impl BakePipelines {
    pub(crate) fn new(jobs: &PipelineJobs, kernels: &KernelSet) -> Result<Self, Error> {
        Ok(Self {
            bake: job(jobs, kernels, &bake::MODULE, "main")?,
            mean: job(jobs, kernels, &pyramid::MODULE, "mean")?,
            build: job(jobs, kernels, &pyramid::MODULE, "build")?,
        })
    }
}

pub(crate) struct EnvironmentBake {
    kernels: Arc<SceneKernels>,
    map: Texture,
    _slots: ImageSlots,
    storage: StorageImageIndex,
    pyramid: Allocation<f32>,
    partials: Allocation<[f32; 4]>,
    record: Allocation<EnvironmentGpu>,
    /// Index 0 is `mean`'s root, index `l` the root building level `l`.
    pyramid_roots: Roots<pyramid::Root, PYRAMID_ROOTS>,
    initialized: bool,
}

impl EnvironmentBake {
    pub(crate) fn new(device: &Device, kernels: &Arc<SceneKernels>) -> Result<Self, Error> {
        let desc = TextureDesc::d2(
            Format::Rgba16Float,
            ENVIRONMENT_SIZE,
            ENVIRONMENT_SIZE,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        );
        let map = device.create_texture(&desc, TextureMemory::Dedicated, "environment map")?;
        let mut slots = ImageSlots::new(device);
        let storage = slots.storage(&map, &ViewDesc::default())?;
        let sampled = slots.sampled(&map, &ViewDesc::default())?;
        let pyramid = device.gpu_malloc::<f32>(
            MemoryKind::DeviceLocal,
            PYRAMID_LEN,
            "environment pyramid",
        )?;
        let partials = device.gpu_malloc::<[f32; 4]>(
            MemoryKind::DeviceLocal,
            u64::from(GROUPS * GROUPS),
            "environment partials",
        )?;
        let mut record =
            device.gpu_malloc::<EnvironmentGpu>(MemoryKind::Upload, 1, "environment record")?;
        record.as_mut_slice().unwrap()[0] = EnvironmentGpu {
            mean: [0.0; 4],
            pyramid: pyramid.gpu(),
            map: sampled,
            size: ENVIRONMENT_SIZE,
        };
        let mut pyramid_roots = Roots::new(device, "environment pyramid roots")?;
        for level in 0..PYRAMID_ROOTS {
            pyramid_roots.write(
                level,
                pyramid::Root {
                    partials: partials.gpu(),
                    pyramid: pyramid.gpu(),
                    environment: record.gpu(),
                    partial_count: GROUPS * GROUPS,
                    size: ENVIRONMENT_SIZE,
                    level: level as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            );
        }
        Ok(Self {
            kernels: Arc::clone(kernels),
            map,
            _slots: slots,
            storage,
            pyramid,
            partials,
            record,
            pyramid_roots,
            initialized: false,
        })
    }

    /// The bake root for one frame.
    pub(crate) fn root(&self, scene: GpuPtr<SceneRoot>, focus: [f32; 3]) -> bake::Root {
        bake::Root {
            scene,
            partials: self.partials.gpu(),
            luminance: self.pyramid.gpu(),
            map: self.storage,
            size: ENVIRONMENT_SIZE,
            focus: [focus[0], focus[1], focus[2], 0.0],
        }
    }

    pub(crate) fn record_bake(&mut self, list: &mut CommandList<'_>, root: GpuPtr<bake::Root>) {
        if !self.initialized {
            list.discard(&self.map);
            self.initialized = true;
        }
        list.dispatch(&self.kernels.bake.bake, root, [GROUPS, GROUPS, 1]);
    }

    /// The mean and pyramid; after the bake's writes are visible.
    pub(crate) fn record_reduce(&self, list: &mut CommandList<'_>) {
        let p = &self.kernels.bake;
        list.dispatch(&p.mean, self.pyramid_roots.at(0), [1, 1, 1]);
        for level in 1..=LEVELS {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            let side = ENVIRONMENT_SIZE >> level;
            list.dispatch(
                &p.build,
                self.pyramid_roots.at(level as usize),
                [side.div_ceil(8), side.div_ceil(8), 1],
            );
        }
    }

    pub(crate) fn environment(&self) -> GpuPtr<EnvironmentGpu> {
        self.record.gpu()
    }
}
