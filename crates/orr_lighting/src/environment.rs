//! The baked environment: each frame the linked environment is evaluated at the scene focus
//! into an equal-area octahedral map, then reduced to its mean and an importance pyramid for
//! sampling.

use bytemuck::{Pod, Zeroable};
use orr_math::Affine3;
use orr_scene::orr_gpu::{
    Allocation, CommandList, ComputePipeline, DEFAULT_ENVIRONMENT, Device, Format, GpuPtr, Hazards,
    MemoryKind, SamplerIndex, Stages, StorageImageIndex, Texture, TextureDesc, TextureIndex,
    TextureMemory, TextureUsage, ViewDesc,
};
use orr_scene::{AffineRows, EnvironmentData, LayoutEnvironment, SceneRoot};

use crate::scene::Roots;
use crate::shaders::environment::{bake, pyramid};
use crate::shaders::types::EnvironmentGpu;
use crate::{Error, KernelSet, pipeline};

/// Texels per side of the baked map.
pub const ENVIRONMENT_SIZE: u32 = 256;

const LEVELS: u32 = ENVIRONMENT_SIZE.trailing_zeros();
const GROUPS: u32 = ENVIRONMENT_SIZE / 8;
const PYRAMID_ROOTS: usize = LEVELS as usize + 1;

/// Floats in the importance pyramid: every level from `ENVIRONMENT_SIZE`^2 down to 1.
const PYRAMID_LEN: u64 = (4 * ENVIRONMENT_SIZE as u64 * ENVIRONMENT_SIZE as u64 - 1) / 3;

/// Data of the default environment, a cooked equal-area octahedral HDR map: what
/// `SceneWriter::set_environment` points at when nothing else is linked.
///
/// Its vectors, its matrix and each record of an array of them start on a 16-byte boundary, as
/// Metal lays them out; `environment.slang`'s struct has these offsets.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Pod, Zeroable)]
pub struct EnvironmentMapGpu {
    /// [`TextureIndex::NONE`] for `color` from every direction.
    pub map: TextureIndex,
    pub sampler: SamplerIndex,
    pub _pad: [u32; 2],
    /// Rotates world directions into map space, rows `[R | 0]`.
    pub from_world: AffineRows,
    /// Multiplies the map's texels into nits, linear Rec.2020.
    pub color: [f32; 3],
    /// The cooked map's `TextureHeader::primaries`; texels convert to Rec.2020 at sampling.
    pub primaries: u32,
    /// The next environment, whose light adds to this one's, or `NULL` for none.
    pub next: GpuPtr<EnvironmentMapGpu>,
    pub _pad_end: u64,
}

const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(EnvironmentMapGpu, from_world) == 16);
    assert!(offset_of!(EnvironmentMapGpu, color) == 64);
    assert!(offset_of!(EnvironmentMapGpu, primaries) == 76);
    assert!(offset_of!(EnvironmentMapGpu, next) == 80);
    assert!(size_of::<EnvironmentMapGpu>() == 96);
};

impl EnvironmentMapGpu {
    /// The environment of a layout's partition, its map read through `sampler`, alone.
    pub fn of_layout(e: &LayoutEnvironment, sampler: SamplerIndex) -> Self {
        Self {
            map: e.map,
            sampler,
            from_world: Affine3::from_quat(e.rotation).into(),
            color: e.color.to_array(),
            primaries: e.primaries.into(),
            next: GpuPtr::NULL,
            ..Self::zeroed()
        }
    }

    /// Links `environments`, to be stored in that order from `at`, into one whose light is
    /// theirs added: `at` is then the environment to set.
    pub fn link(environments: &mut [Self], at: GpuPtr<Self>) {
        let n = environments.len() as u64;
        for (k, e) in (1..).zip(environments) {
            e.next = match k < n {
                true => at.offset(k),
                false => GpuPtr::NULL,
            };
        }
    }
}

impl EnvironmentData for EnvironmentMapGpu {
    const TYPE: &'static str = DEFAULT_ENVIRONMENT;
    const NULL_SAFE: bool = true;
}

pub(crate) struct EnvironmentBake {
    device: Device,
    bake: ComputePipeline,
    mean: ComputePipeline,
    build: ComputePipeline,
    map: Texture,
    map_slots: [u32; 2],
    storage: StorageImageIndex,
    pyramid: Allocation<f32>,
    partials: Allocation<[f32; 4]>,
    record: Allocation<EnvironmentGpu>,
    /// Index 0 is `mean`'s root, index `l` the root building level `l`.
    pyramid_roots: Roots<pyramid::Root, PYRAMID_ROOTS>,
    initialized: bool,
}

impl EnvironmentBake {
    pub(crate) fn new(device: &Device, kernels: &KernelSet) -> Result<Self, Error> {
        let desc = TextureDesc::d2(
            Format::Rgba16Float,
            ENVIRONMENT_SIZE,
            ENVIRONMENT_SIZE,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        );
        let map = device.create_texture(&desc, TextureMemory::Dedicated, "environment map")?;
        let map_slots = [device.alloc_image_slot()?, device.alloc_image_slot()?];
        let storage = device.write_storage(map_slots[0], &map, &ViewDesc::default());
        let sampled = device.write_sampled(map_slots[1], &map, &ViewDesc::default());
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
            device: device.clone(),
            bake: pipeline(device, kernels, &bake::MODULE, "main")?,
            mean: pipeline(device, kernels, &pyramid::MODULE, "mean")?,
            build: pipeline(device, kernels, &pyramid::MODULE, "build")?,
            map,
            map_slots,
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
        list.dispatch(&self.bake, root, [GROUPS, GROUPS, 1]);
    }

    /// The mean and pyramid; after the bake's writes are visible.
    pub(crate) fn record_reduce(&self, list: &mut CommandList<'_>) {
        list.dispatch(&self.mean, self.pyramid_roots.at(0), [1, 1, 1]);
        for level in 1..=LEVELS {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            let side = ENVIRONMENT_SIZE >> level;
            list.dispatch(
                &self.build,
                self.pyramid_roots.at(level as usize),
                [side.div_ceil(8), side.div_ceil(8), 1],
            );
        }
    }

    pub(crate) fn environment(&self) -> GpuPtr<EnvironmentGpu> {
        self.record.gpu()
    }
}

impl Drop for EnvironmentBake {
    fn drop(&mut self) {
        for slot in self.map_slots {
            self.device.free_image_slot_after_submitted(slot);
        }
    }
}
