//! Classic BLAS and TLAS over caller memory, and the device's empty TLAS.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytemuck::Zeroable;
use lye::vk;

use super::command::{ADDRESS_FLAGS, CommandList, address_range};
use super::debug::name_object;
use super::device::{Device, Shared};
use super::garbage::Item;
use super::memory::Allocation;
use crate::accel::check_as_range;
use crate::clusters::{CLASSIC_TAG, Geometry, TlasMemory, Triangles};
use crate::{
    Caps, ClassicBuild, ClassicDesc, ClassicGeometry, ClassicInstance, ClassicKind, Error,
    GpuAddress, GpuPtr, Hazards, LssEndCaps, MemoryKind, MicromapDesc, MicromapTriangle, OmmFormat,
    QueueKind, RtasFlags, RtasSizes, Stages, Tlas,
};

/// A classic acceleration structure in caller memory. Dropping it destroys it once the GPU
/// is done with the work submitted before the drop and with the command lists open at it;
/// its memory stays the caller's.
pub struct ClassicAs {
    raw: vk::AccelerationStructureKHR,
    address: u64,
    kind: ClassicKind,
    /// A TLAS's, on a device without cluster acceleration structures.
    tlas: Option<TlasMemory>,
    shared: Arc<Shared>,
}

impl ClassicAs {
    /// The structure's address: a TLAS's is what traces take ([`Tlas`]), a BLAS's what
    /// instances name.
    pub fn address(&self) -> GpuAddress {
        match (&self.tlas, self.kind) {
            (Some(t), _) => t.address(),
            (None, ClassicKind::Blas) if self.shared.native_clusters.is_none() => {
                GpuAddress(self.address | CLASSIC_TAG)
            }
            _ => GpuAddress(self.address),
        }
    }

    /// The address as a [`Tlas`]; only for a TLAS.
    pub fn tlas(&self) -> Tlas {
        assert_eq!(self.kind, ClassicKind::Tlas, "a BLAS is not a Tlas");
        Tlas(self.address().0)
    }

    /// What names the structure to Vulkan.
    pub(crate) fn id(&self) -> u64 {
        self.address
    }
}

impl Drop for ClassicAs {
    fn drop(&mut self) {
        self.shared.defer_after_submitted(Item::Accel(self.raw));
    }
}

fn vk_type(kind: ClassicKind) -> vk::AccelerationStructureTypeKHR {
    match kind {
        ClassicKind::Blas => vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        ClassicKind::Tlas => vk::AccelerationStructureTypeKHR::TOP_LEVEL,
    }
}

pub(super) fn vk_build_flags(flags: RtasFlags) -> vk::BuildAccelerationStructureFlagsKHR {
    use vk::BuildAccelerationStructureFlagsKHR as F;
    let mut out = F::empty();
    for (flag, vk_flag) in [
        (RtasFlags::FAST_TRACE, F::PREFER_FAST_TRACE),
        (RtasFlags::FAST_BUILD, F::PREFER_FAST_BUILD),
        (RtasFlags::ALLOW_DATA_ACCESS, F::ALLOW_DATA_ACCESS),
        (RtasFlags::ALLOW_OMM, F::ALLOW_CLUSTER_OPACITY_MICROMAPS_NV),
    ] {
        if flags.contains(flag) {
            out |= vk_flag;
        }
    }
    out
}

/// Classic builds always allow compaction; `ALLOW_OMM` applies to clusters only. The portable form
/// of ray tracing pipelines takes the corners of every triangle hit.
fn classic_flags(flags: RtasFlags, caps: &Caps) -> vk::BuildAccelerationStructureFlagsKHR {
    use vk::BuildAccelerationStructureFlagsKHR as F;
    let access = if caps.kernels.cluster_structures {
        F::empty()
    } else {
        F::ALLOW_DATA_ACCESS
    };
    let update = if flags.contains(RtasFlags::ALLOW_UPDATE) {
        F::ALLOW_UPDATE
    } else {
        F::empty()
    };
    vk_build_flags(flags - RtasFlags::ALLOW_OMM) | F::ALLOW_COMPACTION | access | update
}

/// The flags of what stands in for a cluster BLAS built with `flags`.
fn cluster_flags(flags: RtasFlags) -> vk::BuildAccelerationStructureFlagsKHR {
    let flags = if flags.contains(RtasFlags::TRANSIENT) {
        (flags - RtasFlags::FAST_TRACE) | RtasFlags::FAST_BUILD
    } else {
        flags
    };
    vk_build_flags((flags - RtasFlags::ALLOW_OMM) | RtasFlags::ALLOW_DATA_ACCESS)
}

/// The flags of what stands in for a PTLAS, which every build rebuilds whole.
const PTLAS_FLAGS: vk::BuildAccelerationStructureFlagsKHR =
    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;

fn geometry_flags(opaque: bool) -> vk::GeometryFlagsKHR {
    if opaque {
        vk::GeometryFlagsKHR::OPAQUE
    } else {
        vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
    }
}

fn address(a: GpuAddress) -> vk::DeviceOrHostAddressConstKHR {
    vk::DeviceOrHostAddressConstKHR {
        device_address: a.0,
    }
}

/// Triangles of `indices`, or where null of each three positions.
fn triangles_geometry(
    positions: GpuPtr<[f32; 3]>,
    vertex_count: u32,
    indices: GpuPtr<[u32; 3]>,
    opaque: bool,
) -> vk::AccelerationStructureGeometryKHR<'static> {
    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(address(positions.address()))
        .vertex_stride(12)
        .max_vertex(vertex_count.saturating_sub(1))
        .index_type(if indices == GpuPtr::NULL {
            vk::IndexType::NONE_KHR
        } else {
            vk::IndexType::UINT32
        })
        .index_data(address(indices.address()));
    vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
        .flags(geometry_flags(opaque))
}

/// Instances from `records`.
fn instances_geometry(records: GpuAddress) -> vk::AccelerationStructureGeometryKHR<'static> {
    let instances =
        vk::AccelerationStructureGeometryInstancesDataKHR::default().data(address(records));
    vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { instances })
}

/// The geometries of a cluster BLAS's stand-in over the positions at `corners`, and how many
/// triangles each has.
fn cluster_geometries(
    geometries: &[Geometry],
    corners: u64,
) -> (Vec<vk::AccelerationStructureGeometryKHR<'static>>, Vec<u32>) {
    geometries
        .iter()
        .map(|g| {
            // SAFETY: nine floats a triangle.
            let positions: GpuPtr<[f32; 3]> = unsafe { GpuPtr::from_address(GpuAddress(corners)) };
            let geometry = triangles_geometry(
                positions.offset(3 * u64::from(g.first)),
                3 * g.triangles,
                GpuPtr::NULL,
                g.opaque,
            );
            (geometry, g.triangles)
        })
        .unzip()
}

/// Calls `f` with the geometry and primitive count of `desc` on `caps`' device.
fn with_geometry<R>(
    desc: &ClassicDesc,
    caps: &Caps,
    f: impl FnOnce(&[vk::AccelerationStructureGeometryKHR<'_>], u32) -> R,
) -> R {
    match desc.geometry {
        ClassicGeometry::Triangles {
            positions,
            vertex_count,
            indices,
            triangle_count,
            opaque,
        } => f(
            &[triangles_geometry(positions, vertex_count, indices, opaque)],
            triangle_count,
        ),
        ClassicGeometry::Lss {
            positions,
            radii,
            indices,
            segment_count,
            end_caps,
            opaque,
            ..
        } => {
            assert!(caps.lss, "linear swept spheres need Caps::lss");
            assert!(indices != GpuPtr::NULL, "LSS geometry needs indices");
            let lss = vk::AccelerationStructureGeometryLinearSweptSpheresDataNV::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(address(positions.address()))
                .vertex_stride(12)
                .radius_format(vk::Format::R32_SFLOAT)
                .radius_data(address(radii.address()))
                .radius_stride(4)
                .index_type(vk::IndexType::UINT32)
                .index_data(address(indices.address()))
                .index_stride(4)
                .indexing_mode(vk::RayTracingLssIndexingModeNV::SUCCESSIVE)
                .end_caps_mode(match end_caps {
                    LssEndCaps::None => vk::RayTracingLssPrimitiveEndCapsModeNV::NONE,
                    LssEndCaps::Chained => vk::RayTracingLssPrimitiveEndCapsModeNV::CHAINED,
                });
            // The sphere data rides in the geometry's pNext; the geometry union is unused.
            let g = vk::AccelerationStructureGeometryKHR {
                p_next: (&raw const lss).cast(),
                geometry_type: vk::GeometryTypeKHR::LINEAR_SWEPT_SPHERES_NV,
                flags: geometry_flags(opaque),
                ..Default::default()
            };
            f(&[g], segment_count)
        }
        ClassicGeometry::Aabbs {
            boxes,
            count,
            opaque,
        } => {
            let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                .data(address(boxes.address()))
                .stride(24);
            let g = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::AABBS)
                .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs })
                .flags(geometry_flags(opaque));
            f(&[g], count)
        }
        ClassicGeometry::Instances { records, capacity } => {
            f(&[instances_geometry(records)], capacity)
        }
    }
}

impl Device {
    /// Sizes for building `d`.
    pub fn classic_sizes(&self, d: &ClassicDesc) -> RtasSizes {
        with_geometry(d, &self.shared.caps, |geometries, count| {
            self.shared.build_sizes(
                d.kind,
                classic_flags(d.flags, &self.shared.caps),
                geometries,
                &[count],
            )
        })
    }

    /// Creates an acceleration structure of `size` bytes at `offset` (a multiple of 256) in
    /// `block`, which must outlive it.
    pub fn create_classic_as(
        &self,
        kind: ClassicKind,
        size: u64,
        block: &Allocation<u8>,
        offset: u64,
    ) -> Result<ClassicAs, Error> {
        check_as_range(size, block, offset)?;
        let shared = &self.shared;
        let mut accel = shared.create_accel(kind, size, block, offset)?;
        if kind == ClassicKind::Tlas && shared.native_clusters.is_none() {
            accel.tlas = Some(TlasMemory::new(shared)?);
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
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(block.raw().buffer)
            .offset(offset)
            .size(size)
            .ty(vk_type(kind));
        // SAFETY: the range lies inside a buffer with acceleration-structure storage usage.
        let raw = unsafe { self.accel_fn.create_acceleration_structure(&info, None) }
            .map_err(Error::vk("vkCreateAccelerationStructureKHR"))?;
        let info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(raw);
        // SAFETY: `raw` is live.
        let address = unsafe {
            self.accel_fn
                .get_acceleration_structure_device_address(&info)
        };
        Ok(ClassicAs {
            raw,
            address,
            kind,
            tlas: None,
            shared: Arc::clone(self),
        })
    }

    /// Sizes of a build of `kind` from `geometries` of `counts` primitives.
    fn build_sizes(
        &self,
        kind: ClassicKind,
        flags: vk::BuildAccelerationStructureFlagsKHR,
        geometries: &[vk::AccelerationStructureGeometryKHR<'_>],
        counts: &[u32],
    ) -> RtasSizes {
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        let build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk_type(kind))
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(geometries);
        // SAFETY: valid build info; device builds.
        unsafe {
            self.accel_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build,
                Some(counts),
                &mut sizes,
            );
        }
        RtasSizes {
            result_max: sizes.acceleration_structure_size,
            // An update's is 0 of a structure that can't take one.
            scratch: sizes.build_scratch_size.max(sizes.update_scratch_size),
        }
    }

    /// Sizes of what stands in for a cluster BLAS.
    pub(crate) fn blas_sizes(&self, geometries: &[Geometry], flags: RtasFlags) -> RtasSizes {
        let (geometries, counts) = cluster_geometries(geometries, 0);
        let flags = cluster_flags(flags);
        self.build_sizes(ClassicKind::Blas, flags, &geometries, &counts)
    }

    /// Sizes of what stands in for a PTLAS of `instances` instances.
    pub(crate) fn tlas_sizes(&self, instances: u32) -> RtasSizes {
        let geometry = instances_geometry(GpuAddress(0));
        self.build_sizes(ClassicKind::Tlas, PTLAS_FLAGS, &[geometry], &[instances])
    }
}

impl CommandList<'_> {
    /// Builds `b.desc` into `b.dst`, then makes the result visible to traces and builds.
    pub fn build_classic(&mut self, b: &ClassicBuild<'_>) {
        self.record_classic(b, vk::BuildAccelerationStructureModeKHR::BUILD);
    }

    /// Moves `b.dst` to the positions, radii, boxes or instance transforms that the memory of
    /// `b.desc` holds now, which costs less than a build, then makes it visible to traces and
    /// builds. It was built from the same `b.desc` with [`RtasFlags::ALLOW_UPDATE`], and since
    /// then no index has changed and nothing has become active or inactive. Traces slow down the
    /// further its parts move from their neighbors at the build.
    pub fn update_classic(&mut self, b: &ClassicBuild<'_>) {
        assert!(
            b.desc.flags.contains(RtasFlags::ALLOW_UPDATE),
            "an update needs RtasFlags::ALLOW_UPDATE"
        );
        self.record_classic(b, vk::BuildAccelerationStructureModeKHR::UPDATE);
    }

    fn record_classic(
        &mut self,
        b: &ClassicBuild<'_>,
        mode: vk::BuildAccelerationStructureModeKHR,
    ) {
        let shared = &self.queue().shared;
        let align = u64::from(shared.as_scratch_align);
        assert!(
            b.scratch.0.is_multiple_of(align),
            "scratch address {:#x} is not aligned to {align}",
            b.scratch.0
        );
        let mut desc = *b.desc;
        if let ClassicGeometry::Instances { records, capacity } = &mut desc.geometry
            && let Some(tlas) = &b.dst.tlas
        {
            *records = tlas.convert(self, b.dst.id(), *records, *capacity);
        }
        with_geometry(&desc, &shared.caps, |geometries, count| {
            self.build_accel(
                b.dst,
                mode,
                classic_flags(desc.flags, &shared.caps),
                geometries,
                &[count],
                b.scratch,
            );
        });
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
    }

    /// Records a build of `dst` from `geometries` of `counts` primitives.
    fn build_accel(
        &mut self,
        dst: &ClassicAs,
        mode: vk::BuildAccelerationStructureModeKHR,
        flags: vk::BuildAccelerationStructureFlagsKHR,
        geometries: &[vk::AccelerationStructureGeometryKHR<'_>],
        counts: &[u32],
        scratch: GpuAddress,
    ) {
        let build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk_type(dst.kind))
            .flags(flags)
            .mode(mode)
            // A build reads no source.
            .src_acceleration_structure(dst.raw)
            .dst_acceleration_structure(dst.raw)
            .geometries(geometries)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch.0,
            });
        let ranges: Vec<_> = counts
            .iter()
            .map(|&n| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n))
            .collect();
        // SAFETY: recording; inputs, destination and scratch are live device memory.
        unsafe {
            self.queue()
                .shared
                .accel_fn
                .cmd_build_acceleration_structures(self.cmd(), &[build], &[Some(&ranges)]);
        };
    }

    /// Records the build of what stands in for a cluster BLAS.
    pub(crate) fn build_blas(
        &mut self,
        dst: &ClassicAs,
        geometries: &[Geometry],
        triangles: Triangles,
        flags: RtasFlags,
        scratch: GpuAddress,
    ) {
        let (geometries, counts) = cluster_geometries(geometries, triangles.corners);
        let mode = vk::BuildAccelerationStructureModeKHR::BUILD;
        self.build_accel(
            dst,
            mode,
            cluster_flags(flags),
            &geometries,
            &counts,
            scratch,
        );
    }

    /// Records the build of what stands in for a PTLAS from its `count` instances.
    pub(crate) fn build_tlas(
        &mut self,
        dst: &ClassicAs,
        instances: GpuAddress,
        count: u32,
        scratch: GpuAddress,
    ) {
        let geometry = instances_geometry(instances);
        let mode = vk::BuildAccelerationStructureModeKHR::BUILD;
        self.build_accel(dst, mode, PTLAS_FLAGS, &[geometry], &[count], scratch);
    }

    /// Writes the size `a` compacts to as a u64 at `dst`, by a transfer write. `a` must be
    /// built and visible ([`CommandList::build_classic`] makes it so).
    pub fn classic_compacted_size(&mut self, a: &ClassicAs, dst: GpuPtr<u64>) {
        let index = self.compact_queries;
        self.compact_queries += 1;
        let queue = self.queue();
        let (pool, index) = self
            .res_mut()
            .compacted
            .as_mut()
            .expect("compaction queries need a graphics or compute queue")
            .slot(&queue.shared.device, index);
        let shared = &queue.shared;
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: recording; the query is reset and `a` is built.
        unsafe {
            shared
                .accel_fn
                .cmd_write_acceleration_structures_properties(
                    self.cmd(),
                    &[a.raw],
                    vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    pool,
                    index,
                );
        }
        if let Some(dac) = &shared.dac_fn {
            let range = vk::StridedDeviceAddressRangeKHR {
                address: dst.address().0,
                size: 8,
                stride: 8,
            };
            // SAFETY: recording; `dst` is the caller's live allocation.
            unsafe {
                dac.cmd_copy_query_pool_results_to_memory(
                    self.cmd(),
                    pool,
                    index,
                    1,
                    &range,
                    ADDRESS_FLAGS,
                    flags,
                );
            }
            return;
        }
        let (buffer, offset) = shared.locate(dst.address(), 8);
        // SAFETY: recording; the query was written above.
        unsafe {
            shared.device.cmd_copy_query_pool_results(
                self.cmd(),
                pool,
                index,
                1,
                buffer,
                offset,
                8,
                flags,
            );
        }
    }

    /// Copies `src` into `dst` compacted, then makes `dst` visible to traces and builds.
    /// `dst` needs the size [`CommandList::classic_compacted_size`] reported.
    pub fn compact_classic(&mut self, dst: &ClassicAs, src: &ClassicAs) {
        assert_eq!(dst.kind, src.kind, "compaction keeps the kind");
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(src.raw)
            .dst(dst.raw)
            .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
        // SAFETY: recording; both structures are live and `src` is built.
        unsafe {
            self.queue()
                .shared
                .accel_fn
                .cmd_copy_acceleration_structure(self.cmd(), &info);
        }
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
        if let (Some(to), Some(from)) = (&dst.tlas, &src.tlas) {
            to.follow(self, dst.id(), from);
        }
    }

    /// Builds `d` into `dst`, then makes the micromap visible to CLAS builds.
    pub fn build_micromap(&mut self, d: &MicromapDesc<'_>, dst: &Micromap, scratch: GpuAddress) {
        let shared = &self.queue().shared;
        let align = u64::from(shared.as_scratch_align);
        assert!(
            scratch.0.is_multiple_of(align),
            "scratch address {:#x} is not aligned to {align}",
            scratch.0
        );
        with_micromap_build(d, |build| {
            let build = build.dst_acceleration_structure(dst.raw).scratch_data(
                vk::DeviceOrHostAddressKHR {
                    device_address: scratch.0,
                },
            );
            // SAFETY: recording; inputs, destination and scratch are live device memory. A
            // micromap build takes no range infos.
            unsafe {
                shared.accel_fn.cmd_build_acceleration_structures(
                    self.cmd(),
                    std::slice::from_ref(&build),
                    &[None],
                );
            }
        });
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
    }
}

impl OmmFormat {
    fn vk(self) -> vk::OpacityMicromapFormatKHR {
        match self {
            OmmFormat::TwoState => vk::OpacityMicromapFormatKHR::TYPE_2_STATE,
            OmmFormat::FourState => vk::OpacityMicromapFormatKHR::TYPE_4_STATE,
        }
    }
}

/// An opacity micromap in caller memory; CLAS reference it by [`Micromap::address`].
/// Dropping it destroys it once the GPU is done with the work submitted before the drop and
/// with the command lists open at it; its memory stays the caller's.
pub struct Micromap {
    raw: vk::AccelerationStructureKHR,
    address: GpuAddress,
    shared: Arc<Shared>,
}

impl Micromap {
    /// The micromap's device address, which CLAS builds name
    /// ([`ClasBuild::omm_array`](crate::rtas::ClasBuild::omm_array)).
    pub fn address(&self) -> GpuAddress {
        self.address
    }
}

impl Drop for Micromap {
    fn drop(&mut self) {
        self.shared.defer_after_submitted(Item::Accel(self.raw));
    }
}

/// Calls `f` with the build info of `d` (no destination or scratch).
fn with_micromap_build<R>(
    d: &MicromapDesc<'_>,
    f: impl FnOnce(vk::AccelerationStructureBuildGeometryInfoKHR<'_>) -> R,
) -> R {
    let usage: Vec<vk::MicromapUsageKHR> = d
        .usage
        .iter()
        .map(|u| vk::MicromapUsageKHR {
            count: u.count,
            subdivision_level: u.level,
            format: u.format.vk(),
        })
        .collect();
    let data = vk::AccelerationStructureGeometryMicromapDataKHR {
        usage_counts_count: usage.len() as u32,
        p_usage_counts: usage.as_ptr(),
        data: d.data.0,
        triangle_array: d.triangles.address().0,
        triangle_array_stride: size_of::<MicromapTriangle>() as u64,
        ..Default::default()
    };
    // The micromap data rides in the geometry's pNext; the geometry union is unused.
    let geometry = [vk::AccelerationStructureGeometryKHR {
        p_next: (&raw const data).cast(),
        geometry_type: vk::GeometryTypeKHR::MICROMAP,
        ..Default::default()
    }];
    f(vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::OPACITY_MICROMAP)
        .flags(vk_build_flags(
            d.flags & (RtasFlags::FAST_TRACE | RtasFlags::FAST_BUILD),
        ))
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometry))
}

impl Device {
    /// Sizes for building the micromap `d`. Needs [`Caps::omm`].
    pub fn micromap_sizes(&self, d: &MicromapDesc<'_>) -> RtasSizes {
        assert!(self.shared.caps.omm, "micromaps need Caps::omm");
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        with_micromap_build(d, |build| {
            // SAFETY: valid build info; micromaps take no max primitive counts.
            unsafe {
                self.shared.accel_fn.get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &build,
                    None,
                    &mut sizes,
                );
            }
        });
        RtasSizes {
            result_max: sizes.acceleration_structure_size,
            scratch: sizes.build_scratch_size,
        }
    }

    /// Creates a micromap of `size` bytes at `offset` (a multiple of 256) in `block`, which
    /// must outlive it. Needs [`Caps::omm`].
    pub fn create_micromap(
        &self,
        size: u64,
        block: &Allocation<u8>,
        offset: u64,
    ) -> Result<Micromap, Error> {
        let shared = &self.shared;
        let dac = shared
            .dac_fn
            .as_ref()
            .filter(|_| shared.caps.omm)
            .ok_or_else(|| Error::Invalid("micromaps need Caps::omm".into()))?;
        check_as_range(size, block, offset)?;
        let address = block.gpu().address().0 + offset;
        let info = vk::AccelerationStructureCreateInfo2KHR {
            address_range: address_range(GpuAddress(address), size),
            address_flags: ADDRESS_FLAGS,
            ty: vk::AccelerationStructureTypeKHR::OPACITY_MICROMAP,
            ..Default::default()
        };
        // SAFETY: the range lies inside a buffer with acceleration-structure storage usage.
        let raw = unsafe { dac.create_acceleration_structure2(&info, None) }
            .map_err(Error::vk("vkCreateAccelerationStructure2KHR"))?;
        Ok(Micromap {
            raw,
            address: GpuAddress(address),
            shared: Arc::clone(shared),
        })
    }
}

/// [`Device::empty_tlas`]'s TLAS and its memory.
pub(super) struct EmptyTlas {
    pub(super) tlas: ClassicAs,
    _storage: Allocation<u8>,
}

/// Builds a TLAS with one inactive instance on the render queue and waits for it.
pub(super) fn build_empty_tlas(device: &Device) -> Result<EmptyTlas, Error> {
    let start = Instant::now();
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
    name_object(&device.shared.debug_fn, tlas.raw, "orr empty TLAS");
    let queue = device
        .queue(QueueKind::Render)
        .expect("the render queue always exists");
    let shared = &device.shared;
    let query_info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
        .query_count(1);
    // SAFETY: valid create info.
    let query = unsafe { shared.device.create_query_pool(&query_info, None) }
        .map_err(Error::vk("vkCreateQueryPool"))?;
    // SAFETY: the pool is new and idle.
    unsafe { shared.device.reset_query_pool(query, 0, 1) };
    let mut compacted = [0u64];
    let built: Result<_, Error> = (|| {
        let mut list = queue.command_list()?;
        list.begin_pass("orr empty TLAS", false);
        list.build_classic(&ClassicBuild {
            desc: &desc,
            dst: &tlas,
            scratch: scratch.gpu().address(),
        });
        list.end_pass();
        // SAFETY: recording; the TLAS was built and made visible above.
        unsafe {
            shared
                .accel_fn
                .cmd_write_acceleration_structures_properties(
                    list.cmd(),
                    &[tlas.raw],
                    vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    query,
                    0,
                );
        }
        let point = queue.submit(vec![list], &[])?;
        queue.wait(point, Duration::from_secs(10))?;
        // SAFETY: the query was written by the completed submit.
        unsafe {
            shared.device.get_query_pool_results(
                query,
                0,
                &mut compacted,
                vk::QueryResultFlags::TYPE_64,
            )
        }
        .map_err(Error::vk("vkGetQueryPoolResults"))?;
        Ok(point)
    })();
    // SAFETY: after a failure the device is idled first, so the pool is no longer in use.
    unsafe {
        if built.is_err() {
            let _ = shared.device.device_wait_idle();
        }
        shared.device.destroy_query_pool(query, None);
    }
    let point = built?;
    let gpu_ms = device
        .pass_results(point)
        .and_then(|r| r.first().map(|p| p.gpu_ms))
        .unwrap_or(f64::NAN);
    log::info!(
        "empty TLAS: {} B built ({} B reserved, {} B scratch), {gpu_ms:.4} ms GPU, {:.2} ms including the wait",
        compacted[0],
        sizes.result_max,
        sizes.scratch,
        start.elapsed().as_secs_f64() * 1e3
    );
    device.gpu_free(instances, point);
    device.gpu_free(scratch, point);
    Ok(EmptyTlas {
        tlas,
        _storage: storage,
    })
}
