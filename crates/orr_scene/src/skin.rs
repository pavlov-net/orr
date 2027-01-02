//! Skinned copies: a skinned mesh's skin table at mount, and each frame the skinning of every
//! skinned copy of a scene into its own vertex arrays, the instantiation of its cut's cluster
//! templates and one cluster BLAS per traced copy, on the frame's list after scene compute.
//!
//! A copy takes one cut a frame by its distance from the scene's foci, the same for raster and ray
//! tracing, at [`RendererDesc::culled_error_scale`](crate::RendererDesc::culled_error_scale) times
//! the error where no view's last render saw it. Its vertex arrays hold every vertex of its mesh,
//! by mesh cluster, so a cut change needs nothing moved; previous positions come from the palette
//! group's previous transforms and, on an edit's copies, last frame's rest positions, so motion
//! follows both. The frame's instantiated CLAS and BLAS land in blocks sized for the clusters the
//! copies ask for, from `SceneDesc::skinned_clusters` up: past the room, the copies of least
//! detail distance from the foci (`focus_distances`) take it and the farthest are refused until
//! the room has grown to what they would ask with every copy in view, as the counters of the
//! frames that skinned them read back. Frames run in order on the render queue, so a frame's
//! builds never overlap the traces of the frame before.

use orr_gpu::{
    Allocation, BlasLimits, ClusterLimits, ClusterVertexFormat, CommandList, Device, DispatchArgs,
    GpuAddress, GpuPtr, Hazards, MemoryKind, MemoryPriority, RtasFlags, RtasIo, RtasLimits,
    RtasMode, RtasOp, RtasOpDesc, Stages,
};

use crate::accel::{self, MeshInput};
use crate::memory::{SlotFrames, UploadWindow};
use crate::pipelines::{PipelineId, Pipelines};
use crate::raster::thread_grid;
use crate::scene::{InstanceFlags, ModelId, TransformGroupId};
use crate::shaders::skin::{self, SkinFrameGpu, SkinRoot};
use crate::shares::scene_malloc;
use crate::traverse::CutInputs;
use crate::{Result, SkinMeshGpu};

/// `skin.slang` `SKIN_*`.
const SKIN_WORK: u64 = 0;
const SKIN_JOBS: u64 = 1;
const SKIN_REFUSED: u64 = 2;
const SKIN_ARGS: u64 = 4;
const SKIN_ASKED: u64 = 7;
const SKIN_RESTING: u64 = 11;
const SKIN_UNSEEN: u64 = 12;
const SKIN_COUNTERS: u64 = 13;
const SKIN_BUCKETS: u64 = 64;

/// [`copies`](SkinnedDesc::copies) skinned copies of [`model`](SkinnedDesc::model), one instance
/// slot each. Copy `i` is placed by transform `first + i` of
/// [`transforms`](SkinnedDesc::transforms) and posed by palette entries
/// `palette_first + i * joints..` of [`palette`](SkinnedDesc::palette), one skinning matrix per
/// skeleton joint ([`orr_pack::skeleton`]), which a consumer's pose kernel or the CPU writes. The
/// palettes and the mesh stand in the skeleton's space, which the transform places: a copy at `T`
/// stands where $T \times \mathit{translation}(\mathit{origin})$ would put the model as it was
/// cooked ([`SkeletonRef::origin`](crate::SkeletonRef::origin)).
///
/// A copy that no view has shown and no ray has hit for a while is skinned, drawn and traced only
/// now and then, until something sees it. A copy that emits light always is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinnedDesc {
    /// The skinned model to place.
    pub model: ModelId,
    /// Copies to place.
    pub copies: u32,
    /// The group of the copies' transforms.
    pub transforms: TransformGroupId,
    /// The first of the copies' transforms in [`Self::transforms`].
    pub first: u32,
    /// The group of the copies' skinning palettes.
    pub palette: TransformGroupId,
    /// The palette entry of the first copy's first joint.
    pub palette_first: u32,
    /// Base in the scene's material-set table; None: the model's own materials.
    pub material_set: Option<u32>,
    /// The flags of every copy.
    pub flags: InstanceFlags,
    /// m from the nearest focus within which rays meet the copies: past it they are in no
    /// reflection and cast no shadow, and a view that traces its camera rays does not show them.
    pub rt_range: f32,
    /// Never read by orr.
    pub user_tag: u32,
}

/// Appends `values` at the next 16-byte boundary; returns their offset.
fn put<T: bytemuck::Pod>(bytes: &mut Vec<u8>, values: &[T]) -> u64 {
    bytes.resize(bytes.len().next_multiple_of(16), 0);
    let at = bytes.len() as u64;
    bytes.extend_from_slice(bytemuck::cast_slice(values));
    at
}

/// The skin table of a skinned mesh: [`SkinMeshGpu`] and its arrays, in one block, and the
/// record it starts with.
pub(crate) fn mesh_table(
    device: &Device,
    m: &MeshInput<'_>,
    templates: &[u64],
) -> Result<(Allocation<u8>, SkinMeshGpu)> {
    let mut first = Vec::with_capacity(m.clusters.len() + 1);
    let mut total = 0u32;
    for c in m.clusters {
        first.push(total);
        total += c.vertex_count;
    }
    first.push(total);
    let cuts = accel::cuts(m);
    let mut clusters = Vec::new();
    let mut cut_first = Vec::with_capacity(cuts.len() + 1);
    for c in &cuts {
        cut_first.push(clusters.len() as u32);
        clusters.extend_from_slice(&c.clusters);
    }
    cut_first.push(clusters.len() as u32);
    let errors: Vec<f32> = cuts.iter().map(|c| c.error).collect();
    let rows: Vec<u32> = cuts.iter().map(|c| c.row).collect();
    let mut templates = templates.to_vec();
    templates.resize(m.clusters.len(), 0);

    let mut bytes = vec![0u8; size_of::<SkinMeshGpu>()];
    let at = [
        put(&mut bytes, &first),
        put(&mut bytes, &templates),
        put(&mut bytes, &clusters),
        put(&mut bytes, &cut_first),
        put(&mut bytes, &errors),
        put(&mut bytes, &rows),
    ];
    let mut block =
        device.gpu_malloc::<u8>(MemoryKind::Upload, bytes.len() as u64, "skin table")?;
    let base = block.gpu();
    let record = SkinMeshGpu {
        vertex_first: base.offset(at[0]).cast(),
        templates: base.offset(at[1]).cast(),
        cut_clusters: base.offset(at[2]).cast(),
        cut_first: base.offset(at[3]).cast(),
        cut_error: base.offset(at[4]).cast(),
        cut_row: base.offset(at[5]).cast(),
        cut_count: cuts.len() as u32,
        bound: m
            .clusters
            .iter()
            .map(|c| c.deformation_bound)
            .fold(0.0, f32::max),
    };
    bytes[..size_of::<SkinMeshGpu>()].copy_from_slice(bytemuck::bytes_of(&record));
    block.as_mut_slice().expect("upload is mapped")[..bytes.len()].copy_from_slice(&bytes);
    Ok((block, record))
}

/// The vertex arrays of `copies` skinned copies of a mesh of `vertices` vertices in
/// `clusters` clusters: per copy, positions, previous positions, normals, tangents and
/// cluster boxes.
pub(crate) struct CopyArrays {
    memory: Allocation<u8>,
    stride: u64,
    vertices: u64,
}

impl CopyArrays {
    pub(crate) fn new(device: &Device, copies: u32, vertices: u32, clusters: u32) -> Result<Self> {
        let v = u64::from(vertices.max(1));
        let stride = (32 * v + 24 * u64::from(clusters.max(1))).next_multiple_of(256);
        let memory = scene_malloc::<u8>(
            device,
            MemoryPriority::Normal,
            stride * u64::from(copies.max(1)),
            "skinned vertices",
        )?;
        Ok(Self {
            memory,
            stride,
            vertices: v,
        })
    }

    /// Copy `i`'s positions, previous positions, normals, tangents and boxes.
    pub(crate) fn of(&self, i: u32) -> [GpuPtr<u8>; 5] {
        let base = self.memory.gpu().offset(self.stride * u64::from(i));
        let v = self.vertices;
        [
            base,
            base.offset(12 * v),
            base.offset(24 * v),
            base.offset(28 * v),
            base.offset(32 * v),
        ]
    }
}

/// The skinning pipelines.
pub(crate) struct SkinKernels {
    begin: PipelineId,
    select: PipelineId,
    cutoff: PipelineId,
    admit: PipelineId,
    args: PipelineId,
    skin: PipelineId,
    finish: PipelineId,
}

impl SkinKernels {
    pub(crate) fn new(
        device: &Device,
        kernels: &orr_gpu::KernelSet,
        p: &mut Pipelines,
    ) -> Result<Self> {
        let m = &skin::MODULE;
        let mut c = |entry| p.create(device, kernels, m, entry, Default::default());
        Ok(Self {
            begin: c("begin")?,
            select: c("select")?,
            cutoff: c("cutoff")?,
            admit: c("admit")?,
            args: c("args")?,
            skin: c("skin")?,
            finish: c("finish")?,
        })
    }
}

/// One implicit build of the frame: its desc and result block.
struct Op {
    desc: RtasOpDesc,
    results: Allocation<u8>,
}

impl Op {
    fn new(device: &Device, desc: RtasOpDesc, name: &str) -> Result<Self> {
        let sizes = device.rtas_sizes(&desc);
        Ok(Self {
            desc,
            results: scene_malloc(
                device,
                MemoryPriority::Normal,
                sizes.result_max.max(256),
                name,
            )?,
        })
    }
}

/// What the skinning of a frame reports, read back once it completes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkinStats {
    /// Clusters skinned.
    pub clusters: u32,
    /// Copies traced: cluster BLAS built.
    pub traced: u32,
    /// Clusters the copies would ask for if views saw them all: the room grows to it.
    pub asked: u32,
    /// Copies the room had no space left for, the farthest by detail distance from the foci;
    /// they are neither
    /// drawn nor traced that frame.
    pub refused: u32,
    /// Copies left out of the frame since no view showed them and no ray hit them lately.
    pub resting: u32,
}

impl SkinStats {
    pub(crate) fn add(&mut self, o: &Self) {
        self.clusters += o.clusters;
        self.traced += o.traced;
        self.asked += o.asked;
        self.refused += o.refused;
        self.resting += o.resting;
    }
}

/// A scene's skinning memory, made the first frame it has skinned copies.
pub(crate) struct SkinFrame {
    record: Allocation<SkinFrameGpu>,
    pub(crate) work: GpuPtr<[u32; 2]>,
    counters: GpuPtr<u32>,
    instantiate: Option<Op>,
    blas: Option<Op>,
    scratch: Option<Allocation<u8>>,
    clas: GpuPtr<u64>,
    blas_addresses: GpuPtr<u64>,
    instantiate_records: GpuAddress,
    blas_records: GpuAddress,
    readback: Allocation<u32>,
    /// The frame whose counters each slot of `readback` holds.
    written: SlotFrames,
    _memory: Allocation<u8>,
    /// The clusters and copies a frame skins at most, the most sections a skinned mesh has, and
    /// the frames in flight.
    clusters: u32,
    /// The largest [`SkinStats::asked`] of the frames read back.
    asked: u32,
    /// Copies that nothing saw, in the last frame read back.
    pub(crate) unseen: u32,
    copies: u32,
    sections: u32,
    fif: u32,
}

impl SkinFrame {
    /// Gives the frame's skinning room for `copies` skinned copies, before the frame records
    /// anything that reads it; every frame builds its CLAS and BLAS anew. The counters of the
    /// frames in flight stay where they read them. Fails without device memory, changing
    /// nothing.
    pub(crate) fn follow_copies(&mut self, device: &Device, copies: u32) -> Result<()> {
        self.follow(device, copies, self.sections, self.clusters)
    }

    /// As [`Self::follow_copies`], for skinned meshes of up to `sections` sections: a cluster's
    /// section is its geometry index, which the instantiation bounds.
    pub(crate) fn follow_sections(&mut self, device: &Device, sections: u32) -> Result<()> {
        self.follow(device, self.copies, sections, self.clusters)
    }

    /// As [`Self::follow_copies`], for as many clusters as the frames read back asked for.
    pub(crate) fn follow_asked(&mut self, device: &Device) -> Result<()> {
        let clusters = if self.asked > self.clusters {
            self.asked.next_power_of_two()
        } else {
            self.clusters
        };
        self.follow(device, self.copies, self.sections, clusters)
    }

    fn follow(&mut self, device: &Device, copies: u32, sections: u32, clusters: u32) -> Result<()> {
        if copies <= self.copies && sections <= self.sections && clusters <= self.clusters {
            return Ok(());
        }
        let copies = copies.max(self.copies);
        let sections = sections.max(self.sections);
        let clusters = clusters.max(self.clusters);
        let mut next = Self::new(device, clusters, copies, sections, self.fif)?;
        std::mem::swap(&mut next.readback, &mut self.readback);
        std::mem::swap(&mut next.written, &mut self.written);
        next.asked = self.asked;
        next.unseen = self.unseen;
        *self = next;
        Ok(())
    }

    pub(crate) fn new(
        device: &Device,
        clusters: u32,
        copies: u32,
        sections: u32,
        fif: u32,
    ) -> Result<Self> {
        let caps = device.caps();
        let traced = caps.cluster.max_tris > 0 && caps.cluster.max_partitions > 0;
        let n = u64::from(clusters.max(1));
        let jobs = u64::from(copies.max(1));
        let stride = |op| u64::from(device.rtas_args_stride(op));
        let mut end = 0u64;
        let mut take = |bytes: u64| {
            let start = end;
            end = (end + bytes).next_multiple_of(256);
            start
        };
        let work_at = take(8 * n);
        let counters_at = take(4 * SKIN_COUNTERS);
        let buckets_at = take(4 * SKIN_BUCKETS);
        let instantiate_at = take(stride(RtasOp::InstantiateTemplates) * n);
        let blas_records_at = take(stride(RtasOp::BuildClusterBlas) * jobs);
        let clas_at = take(8 * n);
        let blas_at = take(8 * jobs);
        let memory = device.gpu_malloc::<u8>(MemoryKind::DeviceLocal, end, "skinning")?;
        let at = |o: u64| memory.gpu().offset(o);
        let mut record = device.gpu_malloc::<SkinFrameGpu>(MemoryKind::Upload, 1, "skin frame")?;
        record.as_mut_slice().expect("upload is mapped")[0] = SkinFrameGpu {
            instantiate: at(instantiate_at),
            blas_records: at(blas_records_at),
            clas: at(clas_at).cast(),
            blas: at(blas_at).cast(),
            counters: at(counters_at).cast(),
            buckets: at(buckets_at).cast(),
            work_capacity: clusters,
            traced: u32::from(traced),
        };
        let (instantiate, blas, scratch) = if traced {
            let instantiate = Op::new(
                device,
                RtasOpDesc {
                    op: RtasOp::InstantiateTemplates,
                    mode: RtasMode::Implicit,
                    flags: RtasFlags::FAST_TRACE | RtasFlags::ALLOW_DATA_ACCESS,
                    vertex_format: ClusterVertexFormat::F32x3,
                    limits: RtasLimits::Cluster(ClusterLimits {
                        max_args: clusters.max(1),
                        max_tris_per_cluster: 128,
                        max_verts_per_cluster: 256,
                        max_total_tris: clusters.max(1) * 128,
                        max_total_verts: clusters.max(1) * 256,
                        max_geometry_index: sections.max(1) - 1,
                        max_geometries_per_cluster: 1,
                        min_truncate_bits: 0,
                    }),
                },
                "skinned CLAS",
            )?;
            let blas = Op::new(
                device,
                RtasOpDesc {
                    op: RtasOp::BuildClusterBlas,
                    mode: RtasMode::Implicit,
                    flags: RtasFlags::FAST_TRACE | RtasFlags::TRANSIENT,
                    vertex_format: ClusterVertexFormat::F32x3,
                    limits: RtasLimits::Blas(BlasLimits {
                        max_args: copies.max(1),
                        max_clas_per_blas: clusters.max(1),
                        max_total_clas: clusters.max(1),
                    }),
                },
                "skinned BLAS",
            )?;
            let bytes = device
                .rtas_sizes(&instantiate.desc)
                .scratch
                .max(device.rtas_sizes(&blas.desc).scratch);
            let scratch = device.gpu_malloc::<u8>(
                MemoryKind::DeviceLocal,
                bytes.max(256),
                "skinning scratch",
            )?;
            (Some(instantiate), Some(blas), Some(scratch))
        } else {
            (None, None, None)
        };
        Ok(Self {
            work: at(work_at).cast(),
            counters: at(counters_at).cast(),
            clas: at(clas_at).cast(),
            blas_addresses: at(blas_at).cast(),
            instantiate_records: at(instantiate_at).address(),
            blas_records: at(blas_records_at).address(),
            readback: device.gpu_malloc(
                MemoryKind::Readback,
                SKIN_COUNTERS * u64::from(fif),
                "skin counts readback",
            )?,
            written: SlotFrames::new(fif),
            record,
            instantiate,
            blas,
            scratch,
            _memory: memory,
            clusters,
            asked: 0,
            unseen: 0,
            copies,
            sections,
            fif,
        })
    }

    /// Records the skinning of `entries` skinned copies of the scene and frame of `inputs`,
    /// and the copy of its counters into its readback slot. With `all` none rests.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        device: &Device,
        window: &UploadWindow,
        list: &mut CommandList<'_>,
        p: &Pipelines,
        k: &SkinKernels,
        inputs: &CutInputs,
        entries: u32,
        all: bool,
    ) -> Result<()> {
        let root = window.put_root(
            device,
            &SkinRoot {
                scene: inputs.scene,
                frame: self.record.gpu(),
                views: inputs.views,
                error_pixels: inputs.raster_pixels,
                culled_scale: inputs.culled_scale,
                entries,
                view_count: inputs.view_count,
                all: all.into(),
                _pad: 0,
            },
        )?;
        let groups = thread_grid(entries);
        list.begin_pass("skin", false);
        list.dispatch(p.get(k.begin), root, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(p.get(k.select), root, groups);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(p.get(k.cutoff), root, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(p.get(k.admit), root, groups);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(p.get(k.args), root, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        let args: GpuPtr<DispatchArgs> = self.counters.offset(SKIN_ARGS).cast();
        list.dispatch_indirect(p.get(k.skin), root, args);
        if let (Some(inst), Some(blas), Some(scratch)) =
            (&self.instantiate, &self.blas, &self.scratch)
        {
            let scratch = scratch.gpu().address();
            list.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
            list.rtas_execute(
                &inst.desc,
                &RtasIo {
                    args: self.instantiate_records,
                    count: self.counters.offset(SKIN_WORK),
                    dst_implicit: inst.results.gpu().address(),
                    dst_addresses: self.clas,
                    dst_sizes: GpuPtr::NULL,
                    scratch,
                    src: GpuAddress(0),
                },
            );
            list.barrier(Stages::AS_BUILD, Stages::AS_BUILD, Hazards::ACCEL_STRUCT);
            list.rtas_execute(
                &blas.desc,
                &RtasIo {
                    args: self.blas_records,
                    count: self.counters.offset(SKIN_JOBS),
                    dst_implicit: blas.results.gpu().address(),
                    dst_addresses: self.blas_addresses,
                    dst_sizes: GpuPtr::NULL,
                    scratch,
                    src: GpuAddress(0),
                },
            );
            list.barrier(
                Stages::AS_BUILD,
                Stages::COMPUTE | Stages::AS_BUILD,
                Hazards::ACCEL_STRUCT,
            );
        } else {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        list.dispatch(p.get(k.finish), root, groups);
        list.barrier(
            Stages::COMPUTE,
            Stages::COMPUTE | Stages::TRANSFER,
            Hazards::empty(),
        );
        list.copy(
            self.readback
                .gpu()
                .offset(SKIN_COUNTERS * self.written.slot(inputs.frame) as u64)
                .cast(),
            self.counters.cast(),
            4 * SKIN_COUNTERS,
        );
        self.written.set(inputs.frame);
        list.end_pass();
        list.barrier(
            Stages::COMPUTE | Stages::TRANSFER,
            Stages::ALL,
            Hazards::empty(),
        );
        Ok(())
    }

    /// The figures of `frame`, which has completed, and takes what its copies asked for, which
    /// [`Self::follow_asked`] grows the room to; None when it skinned nothing here.
    pub(crate) fn figures(&mut self, frame: u64) -> Option<SkinStats> {
        let slot = self.written.get(frame)?;
        let c = self.readback.as_slice().expect("readback is mapped");
        let c = &c[slot * SKIN_COUNTERS as usize..];
        let figures = SkinStats {
            clusters: c[SKIN_WORK as usize],
            traced: c[SKIN_JOBS as usize],
            asked: c[SKIN_ASKED as usize],
            refused: c[SKIN_REFUSED as usize],
            resting: c[SKIN_RESTING as usize],
        };
        self.asked = self.asked.max(figures.asked);
        self.unseen = c[SKIN_UNSEEN as usize];
        Some(figures)
    }
}
