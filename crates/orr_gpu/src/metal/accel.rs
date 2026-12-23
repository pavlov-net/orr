//! Classic BLAS and TLAS over caller memory.
//!
//! A classic acceleration structure lives in a DeviceLocal block's placement heap, and a
//! BLAS's address is its resource ID tagged in bit 63 ([`CLASSIC_TAG`]); a TLAS's, as a cluster
//! BLAS's or a PTLAS's, is memory whose header holds the ID (`cluster.rs`). `abi.slang`'s
//! `Tlas.get()` and the instance conversion below take either. TLAS builds first rewrite the
//! instance records, laid out as the Vulkan backend's, into Metal's indirect instance
//! descriptors, which the TLAS keeps for ray tracing pipelines: its header holds their address
//! and stride at bytes 48 and 56 (`orr_shaders.pipeline`'s compute form reads an instance's
//! transform and hit group contribution from them).

use std::sync::{Arc, Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{
    MTL4AccelerationStructureBoundingBoxGeometryDescriptor,
    MTL4AccelerationStructureCurveGeometryDescriptor, MTL4AccelerationStructureDescriptor,
    MTL4AccelerationStructureGeometryDescriptor,
    MTL4AccelerationStructureTriangleGeometryDescriptor, MTL4ComputeCommandEncoder,
    MTL4InstanceAccelerationStructureDescriptor, MTL4LibraryFunctionDescriptor,
    MTL4PrimitiveAccelerationStructureDescriptor, MTLAccelerationStructure,
    MTLAccelerationStructureDescriptor, MTLAccelerationStructureInstanceDescriptorType,
    MTLAccelerationStructureRefitOptions, MTLAccelerationStructureUsage, MTLAttributeFormat,
    MTLComputePipelineState, MTLCurveBasis, MTLCurveEndCaps, MTLCurveType, MTLDevice, MTLHeap,
    MTLIndexType, MTLResource,
};

use super::cluster::{self, DATA_BYTES, HEADER, INSTANCE_BYTES, Kind, range};
use super::command::CommandList;
use super::device::{Device, Shared};
use super::memory::{Allocation, malloc};
use super::{Obj, lock};
use crate::{
    ClassicBuild, ClassicDesc, ClassicGeometry, ClassicInstance, ClassicKind, Error, GpuAddress,
    GpuPtr, Hazards, LssEndCaps, MemoryKind, RtasFlags, RtasSizes, Stages, Tlas,
};

/// Rewrites [`ClassicInstance`] records into Metal's indirect instance descriptors, after
/// `instance.msl`.
const INSTANCE_CONVERT: &str = r#"
struct Orr { float t[12]; uint custom_mask; uint sbt_flags; ulong blas; };
struct Args { device const Orr* src; device Instance* dst; uint count; uint pad; };
kernel void convert(constant Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.count) return;
    Orr v = a.src[i];
    Instance o;
    for (int c = 0; c < 3; c++) o.m[c] = packed_float3(v.t[c], v.t[4 + c], v.t[8 + c]);
    o.m[3] = packed_float3(v.t[3], v.t[7], v.t[11]);
    place(o, v.blas, v.custom_mask & 0xffffff, v.custom_mask >> 24, v.sbt_flags & 0xffffff, (v.sbt_flags >> 24) & 0xf);
    a.dst[i] = o;
}
// The per-triangle data of a classic triangle BLAS, as cluster BLAS give theirs (cluster.msl):
// no cluster, geometry 0, the triangle, its corners for hits to fetch, then no micromap.
struct DataArgs { device const float* positions; device const uint* indices; device uint* out; uint count; uint pad; };
kernel void classic_data(constant DataArgs& a [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    if (t >= a.count) return;
    device uint* o = a.out + t * ORR_TRIANGLE_WORDS;
    o[0] = 0xffffffffu;
    o[1] = 0;
    o[2] = t;
    o[ORR_MICROMAP_WORD] = 0;
    o[ORR_MICROMAP_WORD + 1] = 0;
    for (uint c = 0; c < 3; c++) {
        uint v = a.indices ? a.indices[t * 3 + c] : t * 3 + c;
        for (uint k = 0; k < 3; k++) o[3 + c * 3 + k] = as_type<uint>(a.positions[v * 3 + k]);
    }
}
"#;

/// The arguments of `classic_data`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DataArgs {
    positions: u64,
    indices: u64,
    out: u64,
    count: u32,
    pad: u32,
}

/// The arguments of [`INSTANCE_CONVERT`].
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvertArgs {
    src: u64,
    dst: u64,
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
    /// A TLAS's own memory.
    tlas: Option<TlasMemory>,
    shared: Arc<Shared>,
}

/// A classic TLAS's header, which [`ClassicAs::tlas`] names, and its instance descriptors as
/// the last build wrote them.
struct TlasMemory {
    header: Allocation<u8>,
    instances: Mutex<Option<Allocation<u8>>>,
}

/// Bit 63 of a classic acceleration structure's address, which is its resource ID: no
/// device address sets it.
pub(super) const CLASSIC_TAG: u64 = 1 << 63;

impl ClassicAs {
    /// The address instances name it by: its resource ID, tagged.
    pub fn address(&self) -> GpuAddress {
        GpuAddress(self.id | CLASSIC_TAG)
    }

    /// The TLAS kernels trace: the address of its header.
    pub fn tlas(&self) -> Tlas {
        let t = self.tlas.as_ref().expect("tlas() of a BLAS");
        Tlas(t.header.gpu().address().0)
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
        let desc = descriptor(d, None, Some(0));
        let base: &MTLAccelerationStructureDescriptor = &desc;
        let sizes = self
            .shared
            .device
            .accelerationStructureSizesWithDescriptor(base);
        // SAFETY: a size Metal just reported.
        let placed = unsafe {
            self.shared
                .device
                .heapAccelerationStructureSizeAndAlignWithSize(sizes.accelerationStructureSize)
        };
        RtasSizes {
            result_max: placed.size as u64,
            scratch: sizes
                .buildScratchBufferSize
                .max(sizes.refitScratchBufferSize) as u64,
        }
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
        let (heap, start) = block.raw().placement().ok_or_else(|| {
            Error::Invalid("acceleration structures go in DeviceLocal blocks".to_owned())
        })?;
        // SAFETY: any size is valid to ask about.
        let sa = unsafe {
            self.shared
                .device
                .heapAccelerationStructureSizeAndAlignWithSize(size as usize)
        };
        let at = start + offset;
        if !at.is_multiple_of(sa.align as u64) || offset + sa.size as u64 > block.size() {
            return Err(Error::Invalid(format!(
                "{} bytes at offset {offset} of a {}-byte block, which starts at {start} of its \
                 heap (alignment {})",
                sa.size,
                block.size(),
                sa.align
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
        let tlas = match kind {
            ClassicKind::Tlas => {
                let header = malloc::<u8>(
                    &self.shared,
                    MemoryKind::DeviceLocal,
                    HEADER,
                    "tlas header",
                    false,
                )?;
                Some(TlasMemory {
                    header,
                    instances: Mutex::new(None),
                })
            }
            ClassicKind::Blas => None,
        };
        Ok(ClassicAs {
            raw: Obj(raw),
            id,
            tlas,
            shared: Arc::clone(&self.shared),
        })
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
        let instances = match b.desc.geometry {
            ClassicGeometry::Instances { records, capacity } => {
                Some(self.convert_instances(b.dst, records, capacity))
            }
            _ => None,
        };
        let data = match b.desc.geometry {
            ClassicGeometry::Triangles {
                positions,
                indices,
                triangle_count,
                ..
            } => {
                Some(self.triangle_data(positions.address().0, indices.address().0, triangle_count))
            }
            _ => None,
        };
        let desc = descriptor(b.desc, instances, data);
        let (dst, scratch) = (b.dst.raw.clone(), b.scratch.0);
        self.build(1, move |e| {
            let scratch = range(scratch, u64::MAX);
            // SAFETY: the inputs, destination and scratch are live device memory, as on every
            // backend.
            unsafe {
                if update {
                    // Without a destination it refits in place.
                    e.refitAccelerationStructure_descriptor_destination_scratchBuffer_options(
                        &dst,
                        &desc,
                        None,
                        scratch,
                        MTLAccelerationStructureRefitOptions::VertexData
                            | MTLAccelerationStructureRefitOptions::PerPrimitiveData,
                    );
                } else {
                    e.buildAccelerationStructure_descriptor_scratchBuffer(&dst, &desc, scratch);
                }
            }
        });
        self.keep.push(Box::new(b.dst.raw.clone()));
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
    }

    /// Writes the per-triangle data of a classic triangle BLAS, in memory the list keeps;
    /// returns its address. Hits fetch their corners from it, since Metal cannot.
    fn triangle_data(&mut self, positions: u64, indices: u64, count: u32) -> u64 {
        let shared = Arc::clone(&self.queue.shared);
        let dst = malloc::<u8>(
            &shared,
            MemoryKind::DeviceLocal,
            DATA_BYTES * u64::from(count.max(1)),
            "triangle data",
            false,
        )
        .expect("triangle data");
        let address = dst.gpu().address().0;
        let state = shared
            .accel_kernel("classic_data")
            .expect("the triangle data kernel");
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
            [count.div_ceil(64).max(1), 1, 1],
            [64, 1, 1],
        );
        self.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        self.keep.push(Box::new(dst));
        address
    }

    /// Rewrites `capacity` instance records at `records` into Metal's descriptors in memory
    /// the TLAS `tlas` keeps, and writes its header; returns their address.
    fn convert_instances(&mut self, tlas: &ClassicAs, records: GpuAddress, capacity: u32) -> u64 {
        let shared = Arc::clone(&self.queue.shared);
        let TlasMemory { header, instances } =
            tlas.tlas.as_ref().expect("an instance build of a TLAS");
        let bytes = INSTANCE_BYTES * u64::from(capacity.max(1));
        let address = {
            let mut kept = lock(instances);
            // A larger build replaces the memory; what traced the old descriptors keeps them
            // until it completes.
            if kept.as_ref().is_none_or(|d| d.size() < bytes) {
                let d = malloc::<u8>(
                    &shared,
                    MemoryKind::DeviceLocal,
                    bytes,
                    "metal instances",
                    false,
                )
                .expect("instance descriptors");
                *kept = Some(d);
            }
            kept.as_ref().unwrap().gpu().address().0
        };
        // `cluster.rs`'s header words, then at byte 48 the address of the instance descriptors
        // and at 56 their stride.
        let mut words = cluster::header(Kind::Tlas, HEADER, tlas.id, &[]);
        words[12] = address as u32;
        words[13] = (address >> 32) as u32;
        words[14] = INSTANCE_BYTES as u32;
        let src = self.inline_bytes(bytemuck::cast_slice(&words));
        self.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        // SAFETY: the header is the TLAS's own; the words are in the list's inline memory.
        unsafe {
            self.copy(header.gpu(), GpuPtr::from_address(GpuAddress(src)), HEADER);
        }
        let state = shared
            .instance_convert()
            .expect("the instance conversion kernel");
        let args = ConvertArgs {
            src: records.0,
            dst: address,
            count: capacity,
            pad: 0,
        };
        self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.dispatch_state(
            &state,
            bytemuck::bytes_of(&args),
            [capacity.div_ceil(64).max(1), 1, 1],
            [64, 1, 1],
        );
        self.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
        address
    }

    /// Writes the bytes `a` compacts into to `dst`, once its build has completed on the GPU.
    pub fn classic_compacted_size(&mut self, a: &ClassicAs, dst: GpuPtr<u64>) {
        self.barrier(Stages::AS_BUILD, Stages::AS_BUILD, Hazards::empty());
        let (raw, dst) = (a.raw.clone(), dst.address().0);
        self.compute(move |e, _| {
            // SAFETY: the structure is live and `dst` is eight bytes of the caller's memory.
            unsafe {
                e.writeCompactedAccelerationStructureSize_toBuffer(&raw, range(dst, 8));
            }
        });
        self.keep.push(Box::new(a.raw.clone()));
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::empty());
    }

    /// Copies `src` into `dst`, created with at least its compacted size.
    pub fn compact_classic(&mut self, dst: &ClassicAs, src: &ClassicAs) {
        self.barrier(Stages::AS_BUILD, Stages::AS_BUILD, Hazards::empty());
        let (s, d) = (src.raw.clone(), dst.raw.clone());
        self.compute(move |e, _| {
            // SAFETY: both structures are live until the submit completes.
            unsafe { e.copyAndCompactAccelerationStructure_toAccelerationStructure(&s, &d) };
        });
        self.keep.push(Box::new(src.raw.clone()));
        self.keep.push(Box::new(dst.raw.clone()));
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
    }
}

impl Shared {
    /// The compute pipeline of [`INSTANCE_CONVERT`], compiled once.
    fn instance_convert(&self) -> Result<Obj<ProtocolObject<dyn MTLComputePipelineState>>, Error> {
        self.accel_kernel("convert")
    }

    /// The compute pipeline of kernel `name` of [`INSTANCE_CONVERT`], compiled once.
    fn accel_kernel(
        &self,
        name: &'static str,
    ) -> Result<Obj<ProtocolObject<dyn MTLComputePipelineState>>, Error> {
        type States = Mutex<
            Vec<(
                &'static str,
                Obj<ProtocolObject<dyn MTLComputePipelineState>>,
            )>,
        >;
        static STATES: OnceLock<States> = OnceLock::new();
        let states = STATES.get_or_init(Mutex::default);
        if let Some((_, s)) = lock(states).iter().find(|(n, _)| *n == name) {
            return Ok(s.clone());
        }
        let source = cluster::source(INSTANCE_CONVERT);
        let library = super::source_library(&self.device, &source)?;
        let f = MTL4LibraryFunctionDescriptor::new();
        f.setName(Some(&NSString::from_str(name)));
        f.setLibrary(Some(&library));
        let state = self.compute_state(&f, [64, 1, 1], name)?;
        lock(states).push((name, state.clone()));
        Ok(state)
    }
}

/// The Metal build descriptor of `d`; `instances` is the address of the converted instance
/// descriptors of a TLAS build, `None` when only sizing.
fn descriptor(
    d: &ClassicDesc,
    instances: Option<u64>,
    data: Option<u64>,
) -> Retained<MTL4AccelerationStructureDescriptor> {
    let desc: Retained<MTL4AccelerationStructureDescriptor> = match d.geometry {
        ClassicGeometry::Triangles {
            positions,
            vertex_count,
            indices,
            triangle_count,
            opaque,
        } => {
            let g = MTL4AccelerationStructureTriangleGeometryDescriptor::new();
            // SAFETY: addresses and counts are the caller's, as on every backend; Metal reads
            // them only when the build runs.
            unsafe {
                g.setVertexBuffer(range(positions.address().0, 12 * u64::from(vertex_count)));
                g.setVertexStride(12);
                g.setTriangleCount(triangle_count as usize);
                if indices != GpuPtr::NULL {
                    g.setIndexBuffer(range(indices.address().0, 12 * u64::from(triangle_count)));
                }
            }
            if let Some(data) = data {
                // SAFETY: `data` holds a record per triangle once its kernel has run.
                unsafe {
                    g.setPrimitiveDataBuffer(range(data, DATA_BYTES * u64::from(triangle_count)));
                    g.setPrimitiveDataElementSize(DATA_BYTES as usize);
                    g.setPrimitiveDataStride(DATA_BYTES as usize);
                }
            }
            g.setVertexFormat(MTLAttributeFormat::Float3);
            g.setIndexType(MTLIndexType::UInt32);
            g.setOpaque(opaque);
            g.setAllowDuplicateIntersectionFunctionInvocation(opaque);
            primitive(Retained::into_super(g))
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
            primitive(Retained::into_super(g))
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
            primitive(Retained::into_super(g))
        }
        ClassicGeometry::Instances { capacity, .. } => {
            let t = MTL4InstanceAccelerationStructureDescriptor::new();
            // SAFETY: the converted descriptors hold `capacity` records.
            unsafe {
                t.setInstanceDescriptorBuffer(range(
                    instances.unwrap_or(0),
                    INSTANCE_BYTES * u64::from(capacity),
                ));
                t.setInstanceDescriptorStride(INSTANCE_BYTES as usize);
                t.setInstanceCount(capacity as usize);
            }
            t.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Indirect);
            Retained::into_super(t)
        }
    };
    desc.setUsage(usage(d.flags));
    desc
}

/// The Metal usage `flags` ask a build for.
pub(super) fn usage(flags: RtasFlags) -> MTLAccelerationStructureUsage {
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
    g: Retained<MTL4AccelerationStructureGeometryDescriptor>,
) -> Retained<MTL4AccelerationStructureDescriptor> {
    let p = MTL4PrimitiveAccelerationStructureDescriptor::new();
    p.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[g])));
    Retained::into_super(p)
}

/// [`Device::empty_tlas`]'s TLAS and its memory.
pub(super) struct EmptyTlas {
    pub(super) tlas: ClassicAs,
    _storage: Allocation<u8>,
}

/// Builds a TLAS with one inactive instance on the render queue and waits for it.
pub(super) fn build_empty_tlas(device: &Device) -> Result<EmptyTlas, Error> {
    let mut instances =
        device.gpu_malloc::<ClassicInstance>(MemoryKind::Upload, 1, "orr empty TLAS instance")?;
    instances.as_mut_slice().unwrap()[0] = ClassicInstance::zeroed();
    let desc = ClassicDesc {
        kind: ClassicKind::Tlas,
        flags: RtasFlags::FAST_TRACE,
        geometry: ClassicGeometry::Instances {
            records: instances.gpu().address(),
            capacity: 1,
        },
    };
    let sizes = device.classic_sizes(&desc);
    let storage =
        device.gpu_malloc::<u8>(MemoryKind::DeviceLocal, sizes.result_max, "orr empty TLAS")?;
    let scratch = device.gpu_malloc::<u8>(
        MemoryKind::DeviceLocal,
        sizes.scratch.max(1),
        "orr empty TLAS scratch",
    )?;
    let tlas = device.create_classic_as(ClassicKind::Tlas, sizes.result_max, &storage, 0)?;
    let queue = device
        .queue(crate::QueueKind::Render)
        .expect("the render queue always exists");
    let mut list = queue.command_list()?;
    list.build_classic(&ClassicBuild {
        desc: &desc,
        dst: &tlas,
        scratch: scratch.gpu().address(),
    });
    let point = queue.submit(vec![list], &[])?;
    queue.wait(point, std::time::Duration::from_secs(10))?;
    Ok(EmptyTlas {
        tlas,
        _storage: storage,
    })
}
