//! Fields of Gaussian splats: the memory and the acceleration structure of one field, which any
//! number of producer entries place in scenes, those of a placed partition among them.
//!
//! A field's splats share one BLAS of a box each. A box holds its splat down to the opacity that
//! rays cut it off at (`splats.slang`).

use std::sync::Arc;
use std::time::Duration;

use bytemuck::Zeroable;
use orr_gpu::{
    Allocation, ClassicAs, ClassicBuild, ClassicDesc, ClassicGeometry, ClassicKind, CommandList,
    Device, GpuAddress, Hazards, MemoryKind, MemoryPriority, Queue, QueueKind, RtasFlags, Stages,
};
use orr_pack::Aabb;
use orr_pack::splats::{CUTOFF, SplatGpu, Splats, SplatsHeader, harmonic_words};

use crate::memory::Block;
use crate::producer::{Built, scratch_align};
use crate::scene::{InstanceFlags, TransformGroupId};
use crate::shaders::orr_shaders::trace::CLASS_SPLAT;
use crate::shaders::splats::{HARMONIC_WORDS_2, HARMONIC_WORDS_3, SPLAT_CUTOFF};
use crate::shaders::types::ProducerStateGpu;
use crate::{Result, SceneFeatures};

const _: () = assert!(
    SPLAT_CUTOFF == CUTOFF as u32
        && HARMONIC_WORDS_2 == harmonic_words(2)
        && HARMONIC_WORDS_3 == harmonic_words(3)
);

/// Bytes a field uploads at a time.
const STAGING: usize = 64 << 20;
/// How long an upload or a build may take.
const WAIT: Duration = Duration::from_secs(60);

/// A field of Gaussian splats in GPU memory, which
/// [`SceneWriter::set_splats`](crate::SceneWriter::set_splats) and
/// [`SceneWriter::add_partition`](crate::SceneWriter::add_partition) place in scenes.
pub struct SplatField {
    header: SplatsHeader,
    splats: Allocation<u8>,
    harmonics: Allocation<u8>,
    /// None without splats.
    blas: Option<Blas>,
}

impl std::fmt::Debug for SplatField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SplatField").field(&self.header).finish()
    }
}

/// A BLAS and its memory, held while the structure lives.
type Blas = (ClassicAs, Allocation<u8>);

/// A [`SplatField`]'s place in a scene.
#[derive(Clone, Copy)]
pub struct SplatsDesc<'a> {
    /// The field.
    pub field: &'a Arc<SplatField>,
    /// Group and index of its transform.
    pub transform: (TransformGroupId, u32),
    /// What the field's white emits, in nits. A splat's light is the light it was captured with:
    /// the scene's lights add none to it.
    pub white_nits: f32,
}

impl SplatField {
    /// Uploads `splats` and builds their acceleration structure. This submits to the render queue,
    /// so call it on that queue's owner thread, and blocks until the work has completed.
    pub fn new(device: &Device, splats: &Splats) -> Result<Arc<Self>> {
        let queue = device.queue(QueueKind::Render).expect("render queue");
        let placing = PlacingSplats::new(device, splats.header(), MemoryKind::DeviceLocal)?;
        placing.blocks().write_boxes(0, splats.records());
        let (records, harmonics) = (splats.records(), splats.harmonics());
        upload(
            device,
            queue,
            &placing.field.splats,
            bytemuck::cast_slice(records),
        )?;
        upload(
            device,
            queue,
            &placing.field.harmonics,
            bytemuck::cast_slice(harmonics),
        )?;
        let mut list = queue.command_list()?;
        let built = placing.build(device, &mut list)?;
        queue.wait(queue.submit(vec![list], &[])?, WAIT)?;
        let mut list = queue.command_list()?;
        let (field, full) = built.compact(device, &mut list)?;
        queue.wait(queue.submit(vec![list], &[])?, WAIT)?;
        drop(full);
        Ok(field)
    }

    /// Makes `built`, an entry of nothing, the entry that shows this field, its white of `white_nits`.
    pub(crate) fn fill(self: &Arc<Self>, white_nits: f32, built: &mut Built) {
        built.batch.splats = self.splats.gpu().cast();
        built.batch.harmonics = self.harmonics.gpu().cast();
        built.batch.harmonic_words = self.header.harmonic_words() as u32;
        built.batch.splat_linear = self.header.linear;
        built.batch.splat_nits = white_nits;
        built.record.class_id = CLASS_SPLAT;
        built.record.flags = u32::from((InstanceFlags::RASTER | InstanceFlags::RAY).0);
        built.producer.features |= SceneFeatures::SPLATS;
        built.producer.splats = Some(Arc::clone(self));
        // `producer.slang`'s `ordered`.
        let ordered = |v: [f32; 3]| {
            v.map(|f| match f.to_bits() {
                u if u >> 31 != 0 => !u,
                u => u | 1 << 31,
            })
        };
        built.state = ProducerStateGpu {
            lo: ordered(self.header.bounds.min),
            clusters: self.header.count,
            hi: ordered(self.header.bounds.max),
            blas: self.blas.as_ref().map_or(0, |(blas, _)| blas.address().0),
            ..Zeroable::zeroed()
        };
    }
}

/// A field on its way to the GPU: its memory, which its pages fill in any order
/// ([`SplatBlocks`]).
pub(crate) struct PlacingSplats {
    /// Without its BLAS yet.
    field: SplatField,
    /// The box of each splat, which its build reads.
    boxes: Allocation<u8>,
}

/// Where the splats of a [`PlacingSplats`] go.
#[derive(Clone, Copy)]
pub(crate) struct SplatBlocks {
    pub(crate) splats: Block,
    pub(crate) harmonics: Block,
    boxes: Block,
}

impl SplatBlocks {
    /// Writes the boxes of `records`, the field's splats from `first`.
    pub(crate) fn write_boxes(&self, first: usize, records: &[SplatGpu]) {
        let boxes: Vec<Aabb> = records.iter().map(SplatGpu::bounds).collect();
        let at = (first * size_of::<Aabb>()) as u64;
        let mapped = self.boxes.write_mapped(at, bytemuck::cast_slice(&boxes));
        assert!(mapped, "upload memory is mapped");
    }
}

impl PlacingSplats {
    /// The memory of a field of `header`, its splats in memory of `kind`.
    pub(crate) fn new(device: &Device, header: SplatsHeader, kind: MemoryKind) -> Result<Self> {
        let count = u64::from(header.count);
        let bytes = |each: usize| (count * each as u64).max(16);
        let harmonics = bytes(4 * header.harmonic_words());
        let boxes = bytes(size_of::<Aabb>());
        Ok(Self {
            field: SplatField {
                header,
                splats: device.gpu_malloc(kind, bytes(size_of::<SplatGpu>()), "splats")?,
                harmonics: device.gpu_malloc(kind, harmonics, "splat harmonics")?,
                blas: None,
            },
            boxes: device.gpu_malloc(MemoryKind::Upload, boxes, "splat boxes")?,
        })
    }

    pub(crate) fn blocks(&self) -> SplatBlocks {
        SplatBlocks {
            splats: Block::of(&self.field.splats),
            harmonics: Block::of(&self.field.harmonics),
            boxes: Block::of(&self.boxes),
        }
    }

    /// Records into `list` the build of its BLAS, once its pages are placed.
    pub(crate) fn build(self, device: &Device, list: &mut CommandList<'_>) -> Result<BuiltSplats> {
        let Self { field, boxes } = self;
        if field.header.count == 0 {
            return Ok(BuiltSplats { field, full: None });
        }
        let desc = ClassicDesc {
            kind: ClassicKind::Blas,
            flags: RtasFlags::FAST_TRACE,
            geometry: ClassicGeometry::Aabbs {
                boxes: boxes.gpu().cast(),
                count: field.header.count,
                opaque: false,
            },
        };
        let sizes = device.classic_sizes(&desc);
        let blas = blas_of(device, sizes.result_max)?;
        let align = scratch_align(device);
        let room = sizes.scratch + align;
        let scratch = device.gpu_malloc(MemoryKind::DeviceLocal, room, "splat BLAS scratch")?;
        let size = device.gpu_malloc(MemoryKind::Readback, 1, "splat BLAS size")?;
        list.label("splat BLAS");
        list.build_classic(&ClassicBuild {
            desc: &desc,
            dst: &blas.0,
            scratch: GpuAddress(scratch.gpu().address().0.next_multiple_of(align)),
        });
        list.classic_compacted_size(&blas.0, size.gpu());
        list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        let full = Full {
            blas,
            size,
            reads: [boxes, scratch],
        };
        Ok(BuiltSplats {
            field,
            full: Some(full),
        })
    }
}

/// A field whose BLAS is built and not yet compacted.
pub(crate) struct BuiltSplats {
    field: SplatField,
    /// None without splats.
    full: Option<Full>,
}

struct Full {
    blas: Blas,
    /// The bytes it compacts to.
    size: Allocation<u64>,
    /// What only its build reads and writes.
    reads: [Allocation<u8>; 2],
}

impl BuiltSplats {
    /// Records into `list` the compaction of its BLAS, once the build has run. Returns the field, and
    /// what to hold until `list` is submitted.
    pub(crate) fn compact(
        mut self,
        device: &Device,
        list: &mut CommandList<'_>,
    ) -> Result<(Arc<SplatField>, Option<Blas>)> {
        let full = match self.full {
            Some(full) => {
                // A large field's boxes and scratch go before its second structure comes.
                drop(full.reads);
                device.collect_garbage();
                let size = full.size.as_slice().expect("readback memory is mapped")[0];
                let small = blas_of(device, size)?;
                list.label("compact splat BLAS");
                list.compact_classic(&small.0, &full.blas.0);
                self.field.blas = Some(small);
                Some(full.blas)
            }
            None => None,
        };
        Ok((Arc::new(self.field), full))
    }
}

/// A BLAS of `bytes` and its memory.
fn blas_of(device: &Device, bytes: u64) -> Result<Blas> {
    let memory = device.gpu_malloc_with_priority(
        MemoryKind::DeviceLocal,
        MemoryPriority::High,
        bytes,
        "splat BLAS",
    )?;
    let blas = device.create_classic_as(ClassicKind::Blas, bytes, &memory, 0)?;
    Ok((blas, memory))
}

/// Copies `bytes` to the start of `to`, there when this returns.
fn upload(device: &Device, queue: &Queue, to: &Allocation<u8>, bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    let room = bytes.len().min(STAGING);
    let mut staging = device.gpu_malloc::<u8>(MemoryKind::Upload, room as u64, "splat upload")?;
    for (i, chunk) in bytes.chunks(room).enumerate() {
        staging.as_mut_slice().expect("upload memory is mapped")[..chunk.len()]
            .copy_from_slice(chunk);
        let mut list = queue.command_list()?;
        let at = to.gpu().offset((i * room) as u64);
        list.label("splats");
        list.copy(at, staging.gpu(), chunk.len() as u64);
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        queue.wait(queue.submit(vec![list], &[])?, WAIT)?;
    }
    Ok(())
}
