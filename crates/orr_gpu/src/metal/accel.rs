//! Classic BLAS and TLAS over caller memory.
//!
//! A classic acceleration structure lives in a DeviceLocal block's placement heap, and a
//! BLAS's address is its resource ID, tagged ([`CLASSIC_TAG`]); a TLAS's, as a cluster BLAS's or
//! a PTLAS's, is memory whose header holds the ID ([`TlasMemory`]). `abi.slang`'s `Tlas.get()`
//! and the conversion of instances take either. TLAS builds first rewrite the instance records,
//! laid out as the Vulkan backend's, into Metal's indirect instance descriptors, which the TLAS
//! keeps for ray tracing pipelines: `orr_shaders.pipeline`'s compute form finds them through the
//! header and reads an instance's transform and hit group contribution from them.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{
    MTL4AccelerationStructureBoundingBoxGeometryDescriptor,
    MTL4AccelerationStructureCurveGeometryDescriptor, MTL4AccelerationStructureDescriptor,
    MTL4AccelerationStructureGeometryDescriptor,
    MTL4AccelerationStructureTriangleGeometryDescriptor, MTL4BufferRange,
    MTL4ComputeCommandEncoder, MTL4IndirectInstanceAccelerationStructureDescriptor,
    MTL4InstanceAccelerationStructureDescriptor, MTL4LibraryFunctionDescriptor,
    MTL4PrimitiveAccelerationStructureDescriptor, MTLAccelerationStructure,
    MTLAccelerationStructureDescriptor, MTLAccelerationStructureInstanceDescriptorType,
    MTLAccelerationStructureRefitOptions, MTLAccelerationStructureUsage, MTLAttributeFormat,
    MTLComputePipelineState, MTLCurveBasis, MTLCurveEndCaps, MTLCurveType, MTLDevice, MTLHeap,
    MTLIndexType, MTLIndirectAccelerationStructureInstanceDescriptor, MTLResource,
};

use orr_shaders::abi::{METAL_CORNER_WORDS, METAL_TRIANGLE_WORDS, metal_defines};

use super::Obj;
use super::command::CommandList;
use super::device::{Device, Shared};
use super::memory::{Allocation, malloc};
use crate::clusters::{BlasBuild, CLASSIC_TAG, Geometry, TlasBuild, TlasMemory, Triangles};
use crate::{
    ClassicBuild, ClassicDesc, ClassicGeometry, ClassicKind, Error, GpuAddress, GpuPtr, Hazards,
    LssEndCaps, MemoryKind, RtasFlags, RtasSizes, Stages, Tlas,
};

/// Words of the primitive data of a triangle outside clusters.
const CLASSIC_WORDS: u32 = METAL_TRIANGLE_WORDS + METAL_CORNER_WORDS;
/// Bytes of a Metal indirect instance descriptor.
const INSTANCE_BYTES: u64 = size_of::<MTLIndirectAccelerationStructureInstanceDescriptor>() as u64;
/// Threads of a group of the kernels here.
pub(super) const GROUP: u32 = 64;

/// The kernels of `accel.msl`.
pub(super) struct Kernels {
    triangle_data: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) micromap: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Kernels {
    /// The device's, compiled on first use.
    pub(super) fn get(shared: &Shared) -> &Kernels {
        shared.accel_kernels.get_or_init(|| {
            Kernels::new(shared)
                .unwrap_or_else(|e| panic!("compiling the acceleration structure kernels: {e}"))
        })
    }

    fn new(shared: &Shared) -> Result<Kernels, Error> {
        let source = format!("{}{}", metal_defines(), include_str!("accel.msl"));
        let library = super::source_library(&shared.device, &source)?;
        let state = |name: &str| {
            let f = MTL4LibraryFunctionDescriptor::new();
            f.setName(Some(&NSString::from_str(name)));
            f.setLibrary(Some(&library));
            shared.compute_state(&f, [GROUP, 1, 1], name)
        };
        Ok(Kernels {
            triangle_data: state("triangle_data")?,
            micromap: state("micromap")?,
        })
    }
}

/// The arguments of `accel.msl`'s `triangle_data`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DataArgs {
    positions: u64,
    indices: u64,
    out: u64,
    count: u32,
    pad: u32,
}

/// A classic acceleration structure in caller memory. Dropping it releases it once the GPU
/// is done with the work submitted before the drop and with the command lists open at it;
/// its memory stays the caller's.
pub struct ClassicAs {
    raw: Obj<ProtocolObject<dyn MTLAccelerationStructure>>,
    /// The resource ID.
    id: u64,
    /// A TLAS's, but one's that stands in for a PTLAS, which has its own.
    tlas: Option<TlasMemory>,
    shared: Arc<Shared>,
}

impl ClassicAs {
    /// The address instances name it by: its resource ID, tagged.
    pub fn address(&self) -> GpuAddress {
        GpuAddress(self.id | CLASSIC_TAG)
    }

    /// The TLAS kernels trace: the address of its header.
    pub fn tlas(&self) -> Tlas {
        let t = self.tlas.as_ref().expect("tlas() of a BLAS");
        Tlas(t.address().0)
    }

    /// The resource ID.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
}

impl Drop for ClassicAs {
    fn drop(&mut self) {
        let raw = self.raw.clone();
        self.shared.defer(Box::new(move |_| drop(raw)));
    }
}

impl Device {
    /// The result and scratch sizes of building `d`. The result size covers the heap
    /// alignment, so a block of it holds the structure at offset 0.
    pub fn classic_sizes(&self, d: &ClassicDesc) -> RtasSizes {
        self.shared.build_sizes(&descriptor(d, 0, 0))
    }

    /// A classic acceleration structure of `size` bytes at `offset` of `block`, a
    /// DeviceLocal allocation.
    pub fn create_classic_as(
        &self,
        kind: ClassicKind,
        size: u64,
        block: &Allocation<u8>,
        offset: u64,
    ) -> Result<ClassicAs, Error> {
        let mut accel = self.shared.create_accel(kind, size, block, offset)?;
        if kind == ClassicKind::Tlas {
            accel.tlas = Some(TlasMemory::new(&self.shared)?);
        }
        Ok(accel)
    }
}

impl Shared {
    /// An acceleration structure in `size` bytes at `offset` of `block`, without
    /// [`ClassicAs::tlas`]'s memory.
    pub(crate) fn create_accel(
        self: &Arc<Self>,
        kind: ClassicKind,
        size: u64,
        block: &Allocation<u8>,
        offset: u64,
    ) -> Result<ClassicAs, Error> {
        let (heap, start) = block.raw().placement().ok_or_else(|| {
            Error::Invalid("acceleration structures go in DeviceLocal blocks".to_owned())
        })?;
        let (bytes, align) = self.accel_place(size);
        let at = start + offset;
        if !at.is_multiple_of(align) || offset + bytes > block.size() {
            return Err(Error::Invalid(format!(
                "{bytes} bytes at offset {offset} of a {}-byte block, which starts at {start} of its \
                 heap (alignment {align})",
                block.size()
            )));
        }
        // SAFETY: the structure lies within the block's range of the heap (checked above),
        // and the block outlives it.
        let raw =
            unsafe { heap.newAccelerationStructureWithSize_offset(size as usize, at as usize) }
                .ok_or_else(|| Error::Metal {
                    call: "newAccelerationStructureWithSize",
                    message: format!("{size} bytes at {offset}"),
                })?;
        raw.setLabel(Some(&NSString::from_str(match kind {
            ClassicKind::Blas => "classic blas",
            ClassicKind::Tlas => "classic tlas",
        })));
        let id = super::heap::id_bits(raw.gpuResourceID());
        Ok(ClassicAs {
            raw: Obj(raw),
            id,
            tlas: None,
            shared: Arc::clone(self),
        })
    }

    /// The sizes of a build of `desc`. The result's covers the heap alignment, so a block of it
    /// holds the structure at offset 0.
    fn build_sizes(&self, desc: &MTL4AccelerationStructureDescriptor) -> RtasSizes {
        let base: &MTLAccelerationStructureDescriptor = desc;
        let sizes = self.device.accelerationStructureSizesWithDescriptor(base);
        RtasSizes {
            result_max: self.accel_place(sizes.accelerationStructureSize as u64).0,
            scratch: sizes
                .buildScratchBufferSize
                .max(sizes.refitScratchBufferSize) as u64,
        }
    }

    /// Bytes a structure of `size` takes in a block, and their alignment.
    pub(crate) fn accel_place(&self, size: u64) -> (u64, u64) {
        // SAFETY: any size is valid to ask about.
        let placed = unsafe {
            self.device
                .heapAccelerationStructureSizeAndAlignWithSize(size as usize)
        };
        (placed.size as u64, placed.align as u64)
    }

    /// Sizes of what stands in for a cluster BLAS.
    pub(crate) fn blas_sizes(&self, geometries: &[Geometry], flags: RtasFlags) -> RtasSizes {
        let at = Triangles {
            corners: 0,
            data: 0,
        };
        self.build_sizes(&cluster_descriptor(geometries, at, flags))
    }

    /// Sizes of what stands in for a PTLAS of `instances` instances, built by `build`.
    pub(crate) fn tlas_sizes(&self, instances: u32, build: TlasBuild) -> RtasSizes {
        self.build_sizes(&ptlas_descriptor(0, instances, build))
    }

    /// Whether the stand-in of a PTLAS of `instances` instances is updated in place, which takes
    /// more kernels than a build of few instances takes time.
    #[expect(clippy::unused_self, reason = "Vulkan's backend asks the device")]
    pub(crate) fn updates_tlas(&self, instances: u32) -> bool {
        instances >= 1 << 14
    }
}

impl CommandList<'_> {
    /// Builds `b.desc` into `b.dst`, then makes it visible to traces, builds and kernels.
    pub fn build_classic(&mut self, b: &ClassicBuild<'_>) {
        self.record_classic(b, false);
    }

    /// Moves `b.dst` to the positions, boxes or instance transforms that the memory of `b.desc`
    /// holds now, which costs less than a build, then makes it visible to traces, builds and
    /// kernels. It was built from the same `b.desc` with [`RtasFlags::ALLOW_UPDATE`], and since
    /// then no index has changed and nothing has become active or inactive. Traces slow down the
    /// further its parts move from their neighbors at the build.
    pub fn update_classic(&mut self, b: &ClassicBuild<'_>) {
        assert!(
            b.desc.flags.contains(RtasFlags::ALLOW_UPDATE),
            "an update needs RtasFlags::ALLOW_UPDATE"
        );
        self.record_classic(b, true);
    }

    fn record_classic(&mut self, b: &ClassicBuild<'_>, update: bool) {
        let shared = &self.queue.shared;
        let sizes = shared.build_sizes(&descriptor(b.desc, 0, 0));
        shared.locate_classic(b, sizes.scratch);
        let mut instances = 0;
        let mut data = 0;
        match b.desc.geometry {
            ClassicGeometry::Instances { records, capacity } => {
                let tlas = b.dst.tlas.as_ref().expect("an instance build of a TLAS");
                instances = match tlas.convert(self, b.dst.id, records, capacity) {
                    Ok(converted) => converted.0,
                    Err(e) => return self.fail(e),
                };
            }
            ClassicGeometry::Triangles {
                positions,
                indices,
                triangle_count,
                ..
            } => {
                data =
                    self.triangle_data(positions.address().0, indices.address().0, triangle_count);
            }
            _ => {}
        }
        self.build_accel(
            b.dst,
            descriptor(b.desc, instances, data),
            update,
            b.scratch,
        );
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
    }

    /// Records a build of `dst` from `desc`, or with `update` its move to what `desc` holds.
    fn build_accel(
        &mut self,
        dst: &ClassicAs,
        desc: Retained<MTL4AccelerationStructureDescriptor>,
        update: bool,
        scratch: GpuAddress,
    ) {
        let raw = dst.raw.clone();
        self.build(move |e| {
            let scratch = range(scratch.0, u64::MAX);
            // SAFETY: the inputs, destination and scratch are live device memory, as on every
            // backend.
            unsafe {
                if update {
                    // Without a destination it refits in place.
                    e.refitAccelerationStructure_descriptor_destination_scratchBuffer_options(
                        &raw,
                        &desc,
                        None,
                        scratch,
                        MTLAccelerationStructureRefitOptions::VertexData
                            | MTLAccelerationStructureRefitOptions::PerPrimitiveData,
                    );
                } else {
                    e.buildAccelerationStructure_descriptor_scratchBuffer(&raw, &desc, scratch);
                }
            }
        });
        self.keep.push(Box::new(dst.raw.clone()));
    }

    /// Records the builds of what stands in for cluster BLAS, with scratch memory of their own.
    pub(crate) fn build_blas(&mut self, builds: &[BlasBuild<'_>]) {
        for b in builds {
            let desc = cluster_descriptor(b.geometries, b.triangles, b.flags);
            self.build_accel(b.dst, desc, false, b.scratch);
        }
    }

    /// Records the build of what stands in for a PTLAS from its `count` instances, or as many of them
    /// as `build` counts by then.
    pub(crate) fn build_tlas(
        &mut self,
        dst: &ClassicAs,
        instances: GpuAddress,
        count: u32,
        build: TlasBuild,
        scratch: GpuAddress,
    ) {
        let updates = matches!(build, TlasBuild::Update(_));
        self.build_accel(
            dst,
            ptlas_descriptor(instances.0, count, build),
            updates,
            scratch,
        );
    }

    /// Writes the per-triangle data of a classic triangle BLAS, in memory the list keeps;
    /// returns its address. Hits fetch their corners from it, since Metal cannot.
    fn triangle_data(&mut self, positions: u64, indices: u64, count: u32) -> u64 {
        let shared = Arc::clone(&self.queue.shared);
        let dst = malloc::<u8>(
            &shared,
            MemoryKind::DeviceLocal,
            4 * u64::from(CLASSIC_WORDS) * u64::from(count.max(1)),
            "triangle data",
            false,
        )
        .expect("triangle data");
        let address = dst.gpu().address().0;
        let state = Kernels::get(&shared).triangle_data.clone();
        let args = DataArgs {
            positions,
            indices,
            out: address,
            count,
            pad: 0,
        };
        self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.dispatch_state(
            &state,
            bytemuck::bytes_of(&args),
            [count.div_ceil(GROUP).max(1), 1, 1],
            [GROUP, 1, 1],
        );
        self.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        self.keep.push(Box::new(dst));
        address
    }

    /// Writes the bytes `a` compacts into to `dst`, once its build has completed on the GPU.
    pub fn classic_compacted_size(&mut self, a: &ClassicAs, dst: GpuPtr<u64>) {
        self.queue.shared.locate(dst.address(), 8);
        self.compacted_sizes(&[a], dst);
    }

    /// Writes the bytes each of `from` compacts into to `dst`, once they are built on the GPU.
    pub(crate) fn compacted_sizes(&mut self, from: &[&ClassicAs], dst: GpuPtr<u64>) {
        self.barrier(Stages::AS_BUILD, Stages::AS_BUILD, Hazards::empty());
        for (i, a) in from.iter().enumerate() {
            let (raw, dst) = (a.raw.clone(), dst.offset(i as u64).address().0);
            self.compute(move |e, _| {
                // SAFETY: the structure is live, and `dst` lies within a live buffer.
                unsafe {
                    e.writeCompactedAccelerationStructureSize_toBuffer(&raw, range(dst, 8));
                }
            });
            self.keep.push(Box::new(a.raw.clone()));
        }
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::empty());
    }

    /// Copies `src` into `dst`, created with at least its compacted size.
    pub fn compact_classic(&mut self, dst: &ClassicAs, src: &ClassicAs) {
        self.compact(&[(dst, src)]);
        if let (Some(to), Some(from)) = (&dst.tlas, &src.tlas) {
            to.follow(self, dst.id, from);
        }
    }

    /// Copies the second of each of `pairs` into the first, created with at least its compacted
    /// size.
    pub(crate) fn compact(&mut self, pairs: &[(&ClassicAs, &ClassicAs)]) {
        self.barrier(Stages::AS_BUILD, Stages::AS_BUILD, Hazards::empty());
        for (dst, src) in pairs {
            let (s, d) = (src.raw.clone(), dst.raw.clone());
            self.compute(move |e, _| {
                // SAFETY: both structures are live until the submit completes.
                unsafe { e.copyAndCompactAccelerationStructure_toAccelerationStructure(&s, &d) };
            });
            self.keep.push(Box::new(src.raw.clone()));
            self.keep.push(Box::new(dst.raw.clone()));
        }
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
    }
}

fn range(address: u64, length: u64) -> MTL4BufferRange {
    MTL4BufferRange {
        bufferAddress: address,
        length,
    }
}

/// The Metal build descriptor of `d`, whose instances are the Metal ones at `instances`, or whose
/// triangles have their data at `data`.
fn descriptor(
    d: &ClassicDesc,
    instances: u64,
    data: u64,
) -> Retained<MTL4AccelerationStructureDescriptor> {
    let desc: Retained<MTL4AccelerationStructureDescriptor> = match d.geometry {
        ClassicGeometry::Triangles {
            positions,
            vertex_count,
            indices,
            triangle_count,
            opaque,
        } => {
            let g = triangles_geometry(
                positions.address().0,
                vertex_count,
                indices.address().0,
                data,
                CLASSIC_WORDS,
                triangle_count,
            );
            g.setOpaque(opaque);
            g.setAllowDuplicateIntersectionFunctionInvocation(opaque);
            primitive(&[Retained::into_super(g)])
        }
        ClassicGeometry::Aabbs {
            boxes,
            count,
            opaque,
        } => {
            let g = MTL4AccelerationStructureBoundingBoxGeometryDescriptor::new();
            g.setBoundingBoxBuffer(range(boxes.address().0, 24 * u64::from(count)));
            // SAFETY: as above.
            unsafe {
                g.setBoundingBoxStride(24);
                g.setBoundingBoxCount(count as usize);
            }
            g.setOpaque(opaque);
            g.setAllowDuplicateIntersectionFunctionInvocation(opaque);
            primitive(&[Retained::into_super(g)])
        }
        // A round curve of the linear basis, which starts each segment at an index's vertex and
        // ends it at the next.
        ClassicGeometry::Lss {
            positions,
            radii,
            vertex_count,
            indices,
            segment_count,
            end_caps,
            opaque,
        } => {
            assert!(indices != GpuPtr::NULL, "LSS geometry needs indices");
            let g = MTL4AccelerationStructureCurveGeometryDescriptor::new();
            g.setControlPointBuffer(range(positions.address().0, 12 * u64::from(vertex_count)));
            g.setRadiusBuffer(range(radii.address().0, 4 * u64::from(vertex_count)));
            // SAFETY: as above.
            unsafe {
                g.setControlPointCount(vertex_count as usize);
                g.setControlPointStride(12);
                g.setRadiusStride(4);
                g.setIndexBuffer(range(indices.address().0, 4 * u64::from(segment_count)));
                g.setSegmentCount(segment_count as usize);
                g.setSegmentControlPointCount(2);
            }
            g.setControlPointFormat(MTLAttributeFormat::Float3);
            g.setRadiusFormat(MTLAttributeFormat::Float);
            g.setIndexType(MTLIndexType::UInt32);
            g.setCurveType(MTLCurveType::Round);
            g.setCurveBasis(MTLCurveBasis::Linear);
            g.setCurveEndCaps(match end_caps {
                LssEndCaps::None => MTLCurveEndCaps::None,
                LssEndCaps::Chained => MTLCurveEndCaps::Sphere,
            });
            g.setOpaque(opaque);
            g.setAllowDuplicateIntersectionFunctionInvocation(opaque);
            primitive(&[Retained::into_super(g)])
        }
        ClassicGeometry::Instances { capacity, .. } => instances_descriptor(instances, capacity),
    };
    desc.setUsage(usage(d.flags));
    desc
}

/// What builds a cluster BLAS's stand-in from the triangles at `t`: a Metal geometry for each of
/// `geometries`.
fn cluster_descriptor(
    geometries: &[Geometry],
    t: Triangles,
    flags: RtasFlags,
) -> Retained<MTL4AccelerationStructureDescriptor> {
    let mut data = t.data;
    let geometries: Vec<_> = geometries
        .iter()
        .map(|g| {
            let first = u64::from(g.first);
            let d = triangles_geometry(
                t.corners + 36 * first,
                3 * g.triangles,
                0,
                data,
                g.data_words,
                g.triangles,
            );
            data += g.data_bytes();
            // SAFETY: an offset, which picks the record a hit runs.
            unsafe { d.setIntersectionFunctionTableOffset(g.index as usize) };
            d.setOpaque(g.opaque);
            // Rays and instances can force opaque triangles non-opaque too.
            d.setAllowDuplicateIntersectionFunctionInvocation(false);
            Retained::into_super(d)
        })
        .collect();
    let d = primitive(&geometries);
    d.setUsage(if flags.contains(RtasFlags::TRANSIENT) {
        MTLAccelerationStructureUsage::PreferFastBuild
    } else {
        usage(flags)
    });
    d
}

/// What builds a PTLAS's stand-in from its `count` Metal instances at `instances`, or as many of them
/// as `build` counts.
fn ptlas_descriptor(
    instances: u64,
    count: u32,
    build: TlasBuild,
) -> Retained<MTL4AccelerationStructureDescriptor> {
    match build {
        TlasBuild::Fast => {
            let d = instances_descriptor(instances, count);
            d.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
            d
        }
        TlasBuild::Updatable(counted) | TlasBuild::Update(counted) => {
            let t = MTL4IndirectInstanceAccelerationStructureDescriptor::new();
            // SAFETY: kernels write the count, at most `count`, and as many descriptors before
            // the build.
            unsafe {
                let bytes = INSTANCE_BYTES * u64::from(count);
                t.setInstanceDescriptorBuffer(range(instances, bytes));
                t.setInstanceDescriptorStride(INSTANCE_BYTES as usize);
                t.setMaxInstanceCount(count as usize);
                t.setInstanceCountBuffer(range(counted.address().0, 4));
            }
            t.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Indirect);
            t.setUsage(MTLAccelerationStructureUsage::Refit);
            Retained::into_super(t)
        }
    }
}

/// Triangles of the indices at `indices`, or where 0 of each three positions, with `data_words` words of
/// data each.
fn triangles_geometry(
    positions: u64,
    vertex_count: u32,
    indices: u64,
    data: u64,
    data_words: u32,
    count: u32,
) -> Retained<MTL4AccelerationStructureTriangleGeometryDescriptor> {
    let data_bytes = 4 * u64::from(data_words);
    let g = MTL4AccelerationStructureTriangleGeometryDescriptor::new();
    // SAFETY: addresses and counts are the caller's, as on every backend; Metal reads them only
    // when the build runs.
    unsafe {
        g.setVertexBuffer(range(positions, 12 * u64::from(vertex_count)));
        g.setVertexStride(12);
        g.setTriangleCount(count as usize);
        if indices != 0 {
            g.setIndexBuffer(range(indices, 12 * u64::from(count)));
        }
        g.setPrimitiveDataBuffer(range(data, data_bytes * u64::from(count)));
        g.setPrimitiveDataElementSize(data_bytes as usize);
        g.setPrimitiveDataStride(data_bytes as usize);
    }
    g.setVertexFormat(MTLAttributeFormat::Float3);
    g.setIndexType(MTLIndexType::UInt32);
    g
}

fn instances_descriptor(
    instances: u64,
    count: u32,
) -> Retained<MTL4AccelerationStructureDescriptor> {
    let t = MTL4InstanceAccelerationStructureDescriptor::new();
    // SAFETY: a kernel writes `count` descriptors at `instances` before the build.
    unsafe {
        t.setInstanceDescriptorBuffer(range(instances, INSTANCE_BYTES * u64::from(count)));
        t.setInstanceDescriptorStride(INSTANCE_BYTES as usize);
        t.setInstanceCount(count as usize);
    }
    t.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Indirect);
    Retained::into_super(t)
}

/// The Metal usage `flags` ask a build for.
fn usage(flags: RtasFlags) -> MTLAccelerationStructureUsage {
    let mut u = MTLAccelerationStructureUsage::None;
    if flags.contains(RtasFlags::FAST_TRACE) {
        u |= MTLAccelerationStructureUsage::PreferFastIntersection;
    }
    if flags.contains(RtasFlags::FAST_BUILD) {
        u |= MTLAccelerationStructureUsage::PreferFastBuild;
    }
    if flags.contains(RtasFlags::ALLOW_UPDATE) {
        u |= MTLAccelerationStructureUsage::Refit;
    }
    u
}

fn primitive(
    geometries: &[Retained<MTL4AccelerationStructureGeometryDescriptor>],
) -> Retained<MTL4AccelerationStructureDescriptor> {
    let p = MTL4PrimitiveAccelerationStructureDescriptor::new();
    p.setGeometryDescriptors(Some(&NSArray::from_retained_slice(geometries)));
    Retained::into_super(p)
}
