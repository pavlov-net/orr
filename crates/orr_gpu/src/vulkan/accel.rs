//! Classic BLAS and TLAS over caller memory, and the device's empty TLAS.

use std::sync::Arc;

use lye::vk;

use super::command::{ADDRESS_FLAGS, CommandList, address_range};
use super::device::{Device, Shared};
use super::garbage::Item;
use super::memory::Allocation;
use crate::accel::check_as_range;
use crate::clusters::{BlasBuild, CLASSIC_TAG, Geometry, TlasBuild, TlasMemory};
use crate::{
    Caps, ClassicBuild, ClassicDesc, ClassicGeometry, ClassicKind, Error, GpuAddress, GpuPtr,
    Hazards, LssEndCaps, MicromapDesc, MicromapTriangle, OmmFormat, RtasFlags, RtasSizes, Stages,
    Tlas,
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
    let compaction = if flags.contains(RtasFlags::TRANSIENT) {
        vk::BuildAccelerationStructureFlagsKHR::empty()
    } else {
        vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION
    };
    vk_build_flags((flags - RtasFlags::ALLOW_OMM) | RtasFlags::ALLOW_DATA_ACCESS) | compaction
}

/// The flags of what stands in for a PTLAS.
fn ptlas_flags(build: TlasBuild) -> vk::BuildAccelerationStructureFlagsKHR {
    match build {
        TlasBuild::Fast => vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD,
        TlasBuild::Updatable(_) | TlasBuild::Update(_) => {
            vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE
        }
    }
}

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
        self.shared.classic_sizes(d)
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
    fn classic_sizes(&self, d: &ClassicDesc) -> RtasSizes {
        with_geometry(d, &self.caps, |geometries, count| {
            let flags = classic_flags(d.flags, &self.caps);
            self.build_sizes(d.kind, flags, geometries, &[count])
        })
    }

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

    /// Bytes a structure of `size` takes in a block, and their alignment.
    #[expect(clippy::unused_self, reason = "Metal's backend asks the device")]
    pub(crate) fn accel_place(&self, size: u64) -> (u64, u64) {
        (size, 256)
    }

    /// Sizes of what stands in for a cluster BLAS.
    pub(crate) fn blas_sizes(&self, geometries: &[Geometry], flags: RtasFlags) -> RtasSizes {
        let (geometries, counts) = cluster_geometries(geometries, 0);
        let flags = cluster_flags(flags);
        self.build_sizes(ClassicKind::Blas, flags, &geometries, &counts)
    }

    /// Sizes of what stands in for a PTLAS of `instances` instances, built by `build`.
    pub(crate) fn tlas_sizes(&self, instances: u32, build: TlasBuild) -> RtasSizes {
        let geometry = instances_geometry(GpuAddress(0));
        let flags = ptlas_flags(build);
        self.build_sizes(ClassicKind::Tlas, flags, &[geometry], &[instances])
    }

    /// Whether the stand-in of a PTLAS of `instances` instances is updated in place. A build here
    /// takes its count from the CPU, so the one an update may need can't be left out where it
    /// doesn't, and costs more than the update saves: only lavapipe does it, so that tests there
    /// cover it, and from so few instances that scenes' tests do.
    pub(crate) fn updates_tlas(&self, instances: u32) -> bool {
        self.reads_untaken && instances >= 1 << 11
    }
}

/// A build of `dst` from `geometries`.
fn build_info<'a>(
    dst: &ClassicAs,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    geometries: &'a [vk::AccelerationStructureGeometryKHR<'a>],
    scratch: GpuAddress,
) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
    vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk_type(dst.kind))
        .flags(flags)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        // A build reads no source.
        .src_acceleration_structure(dst.raw)
        .dst_acceleration_structure(dst.raw)
        .geometries(geometries)
        .scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: scratch.0,
        })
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
        shared.locate_classic(b, shared.classic_sizes(b.desc).scratch);
        let mut desc = *b.desc;
        if let ClassicGeometry::Instances { records, capacity } = &mut desc.geometry
            && let Some(tlas) = &b.dst.tlas
        {
            match tlas.convert(self, b.dst.id(), *records, *capacity) {
                Ok(converted) => *records = converted,
                Err(e) => return self.fail(e),
            }
        }
        with_geometry(&desc, &shared.caps, |geometries, count| {
            let flags = classic_flags(desc.flags, &shared.caps);
            let info = build_info(b.dst, flags, geometries, b.scratch).mode(mode);
            self.record_builds(&[info], &[&[count]]);
        });
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
    }

    /// Records `builds`, each geometry of which has as many primitives as `counts` says.
    fn record_builds(
        &mut self,
        builds: &[vk::AccelerationStructureBuildGeometryInfoKHR<'_>],
        counts: &[&[u32]],
    ) {
        let range =
            |&n: &u32| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n);
        let ranges: Vec<Vec<_>> = counts
            .iter()
            .map(|c| c.iter().map(range).collect())
            .collect();
        let ranges: Vec<_> = ranges.iter().map(|r| Some(r.as_slice())).collect();
        // SAFETY: recording; inputs, destinations and scratch are live device memory.
        unsafe {
            self.queue()
                .shared
                .accel_fn
                .cmd_build_acceleration_structures(self.cmd(), builds, &ranges);
        };
    }

    /// Records the builds of what stands in for cluster BLAS, with scratch memory of their own.
    pub(crate) fn build_blas(&mut self, builds: &[BlasBuild<'_>]) {
        let geometries: Vec<_> = builds
            .iter()
            .map(|b| cluster_geometries(b.geometries, b.triangles.corners))
            .collect();
        let infos: Vec<_> = builds
            .iter()
            .zip(&geometries)
            .map(|(b, (g, _))| build_info(b.dst, cluster_flags(b.flags), g, b.scratch))
            .collect();
        let counts: Vec<_> = geometries.iter().map(|(_, c)| c.as_slice()).collect();
        self.record_builds(&infos, &counts);
    }

    /// Records the build of what stands in for a PTLAS from its `count` instances.
    pub(crate) fn build_tlas(
        &mut self,
        dst: &ClassicAs,
        instances: GpuAddress,
        count: u32,
        build: TlasBuild,
        scratch: GpuAddress,
    ) {
        let geometries = [instances_geometry(instances)];
        let flags = ptlas_flags(build);
        let mut info = build_info(dst, flags, &geometries, scratch);
        if matches!(build, TlasBuild::Update(_)) {
            info = info.mode(vk::BuildAccelerationStructureModeKHR::UPDATE);
        }
        self.record_builds(&[info], &[&[count]]);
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
        let (buffer, offset) = shared.locate(dst.address(), 8);
        if let Some(dac) = &shared.dac_fn {
            let range = vk::StridedDeviceAddressRangeKHR {
                address: dst.address().0,
                size: 8,
                stride: 8,
            };
            // SAFETY: recording; `dst` lies in one buffer.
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
        self.compact(&[(dst, src)]);
        if let (Some(to), Some(from)) = (&dst.tlas, &src.tlas) {
            to.follow(self, dst.id(), from);
        }
    }

    /// Writes the size each of `from` compacts to at `dst`, as
    /// [`CommandList::classic_compacted_size`] does.
    pub(crate) fn compacted_sizes(&mut self, from: &[&ClassicAs], dst: GpuPtr<u64>) {
        for (i, a) in from.iter().enumerate() {
            self.classic_compacted_size(a, dst.offset(i as u64));
        }
    }

    /// Copies the second of each of `pairs` into the first compacted, then makes them visible to
    /// traces and builds.
    pub(crate) fn compact(&mut self, pairs: &[(&ClassicAs, &ClassicAs)]) {
        for (dst, src) in pairs {
            self.copy_compacted(dst, src);
        }
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
    }

    fn copy_compacted(&mut self, dst: &ClassicAs, src: &ClassicAs) {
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
        let need = micromap_sizes(shared, d);
        shared.locate(scratch, need.scratch);
        shared.locate_micromap(d);
        with_micromap_build(d, |build| {
            let build = build.dst_acceleration_structure(dst.raw).scratch_data(
                vk::DeviceOrHostAddressKHR {
                    device_address: scratch.0,
                },
            );
            // SAFETY: recording; inputs, destination and scratch are in live memory. A micromap
            // build takes no range infos.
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

fn micromap_sizes(shared: &Shared, d: &MicromapDesc<'_>) -> RtasSizes {
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    with_micromap_build(d, |build| {
        // SAFETY: valid build info; micromaps take no max primitive counts.
        unsafe {
            shared.accel_fn.get_acceleration_structure_build_sizes(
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

impl Device {
    /// Sizes for building the micromap `d`. Needs [`Caps::omm`].
    pub fn micromap_sizes(&self, d: &MicromapDesc<'_>) -> RtasSizes {
        assert!(self.shared.caps.omm, "micromaps need Caps::omm");
        micromap_sizes(&self.shared, d)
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
