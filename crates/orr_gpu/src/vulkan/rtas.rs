//! Cluster acceleration structures (CLAS, templates, cluster BLAS, moves) and partitioned
//! TLAS builds on `VK_NV_cluster_acceleration_structure` and
//! `VK_NV_partitioned_acceleration_structure`.

use lye::vk;
use lye::vk::TaggedStructure as _;

use super::accel::vk_build_flags;
use super::command::CommandList;
use super::device::Shared;
use crate::{
    ClusterCaps, ClusterVertexFormat, Hazards, MoveKind, RtasIo, RtasLimits, RtasMode, RtasOp,
    RtasOpDesc, RtasSizes, Stages,
};

/// Scratch bytes a move takes per object at least: 621.01 reports none but writes 24 per
/// moved object plus 16, past the end of a smaller block into whatever follows it.
const MOVE_SCRATCH_PER_OBJECT: u64 = 32;

pub(super) fn cluster_caps(
    p: &vk::PhysicalDeviceClusterAccelerationStructurePropertiesNV<'_>,
    pt: &vk::PhysicalDevicePartitionedAccelerationStructurePropertiesNV<'_>,
    omm: bool,
    max_partitions: Option<u32>,
) -> ClusterCaps {
    ClusterCaps {
        formats: &[ClusterVertexFormat::F32x3],
        max_tris: p.max_triangles_per_cluster,
        max_verts: p.max_vertices_per_cluster,
        align_clas: p.cluster_byte_alignment,
        align_template: p.cluster_template_byte_alignment,
        align_blas: p.cluster_bottom_level_byte_alignment,
        align_scratch: p.cluster_scratch_byte_alignment,
        align_bounds: p.cluster_template_bounds_byte_alignment,
        max_geometry_index: p.max_cluster_geometry_index,
        omm_in_clusters: omm,
        max_partitions: max_partitions.map_or(pt.max_partition_count, |max| {
            max.min(pt.max_partition_count)
        }),
        // The extension limits partitions and the global one's instances alone.
        max_instances: u32::MAX,
    }
}

fn vk_format(f: ClusterVertexFormat) -> vk::Format {
    match f {
        ClusterVertexFormat::F32x3 => vk::Format::R32G32B32_SFLOAT,
    }
}

fn vk_mode(m: RtasMode) -> vk::ClusterAccelerationStructureOpModeNV {
    match m {
        RtasMode::Implicit => vk::ClusterAccelerationStructureOpModeNV::IMPLICIT_DESTINATIONS,
        RtasMode::Explicit => vk::ClusterAccelerationStructureOpModeNV::EXPLICIT_DESTINATIONS,
        RtasMode::GetSizes => vk::ClusterAccelerationStructureOpModeNV::COMPUTE_SIZES,
    }
}

fn vk_op(op: RtasOp) -> vk::ClusterAccelerationStructureOpTypeNV {
    use vk::ClusterAccelerationStructureOpTypeNV as T;
    match op {
        RtasOp::BuildClas => T::BUILD_TRIANGLE_CLUSTER,
        RtasOp::BuildTemplates => T::BUILD_TRIANGLE_CLUSTER_TEMPLATE,
        RtasOp::InstantiateTemplates => T::INSTANTIATE_TRIANGLE_CLUSTER,
        RtasOp::BuildClusterBlas => T::BUILD_CLUSTERS_BOTTOM_LEVEL,
        RtasOp::Move => T::MOVE_OBJECTS,
        RtasOp::Ptlas => unreachable!("a PTLAS build is not a cluster op"),
    }
}

/// The most times its declared widest BLAS that a cluster BLAS build's total CLAS may be. Past
/// some multiple, which falls as the widest BLAS grows but stays above this one, NVIDIA's driver
/// (621.47) stops adding scratch for the total, and the build can fault the device.
const MAX_TOTAL_PER_WIDEST_BLAS: u32 = 64;

/// Calls `f` with the Vulkan input of a cluster op.
fn with_cluster_input<R>(
    d: &RtasOpDesc,
    f: impl FnOnce(&vk::ClusterAccelerationStructureInputInfoNV<'_>) -> R,
) -> R {
    let mut triangles;
    let mut blas;
    let mut moves;
    let input = match d.limits {
        RtasLimits::Cluster(l) => {
            triangles = vk::ClusterAccelerationStructureTriangleClusterInputNV::default()
                .vertex_format(vk_format(d.vertex_format))
                .max_geometry_index_value(l.max_geometry_index)
                .max_cluster_unique_geometry_count(l.max_geometries_per_cluster)
                .max_cluster_triangle_count(l.max_tris_per_cluster)
                .max_cluster_vertex_count(l.max_verts_per_cluster)
                .max_total_triangle_count(l.max_total_tris)
                .max_total_vertex_count(l.max_total_verts)
                .min_position_truncate_bit_count(l.min_truncate_bits);
            vk::ClusterAccelerationStructureOpInputNV {
                p_triangle_clusters: &raw mut triangles,
            }
        }
        RtasLimits::Blas(l) => {
            blas = vk::ClusterAccelerationStructureClustersBottomLevelInputNV::default()
                .max_total_cluster_count(l.max_total_clas)
                .max_cluster_count_per_acceleration_structure(
                    l.max_clas_per_blas
                        .max(l.max_total_clas.div_ceil(MAX_TOTAL_PER_WIDEST_BLAS)),
                );
            vk::ClusterAccelerationStructureOpInputNV {
                p_clusters_bottom_level: &raw mut blas,
            }
        }
        RtasLimits::Move(l) => {
            moves = vk::ClusterAccelerationStructureMoveObjectsInputNV::default()
                .ty(match l.kind {
                    MoveKind::Clas => vk::ClusterAccelerationStructureTypeNV::TRIANGLE_CLUSTER,
                    MoveKind::Template => {
                        vk::ClusterAccelerationStructureTypeNV::TRIANGLE_CLUSTER_TEMPLATE
                    }
                    MoveKind::ClusterBlas => {
                        vk::ClusterAccelerationStructureTypeNV::CLUSTERS_BOTTOM_LEVEL
                    }
                })
                .no_move_overlap(l.no_overlap)
                .max_moved_bytes(l.max_bytes);
            vk::ClusterAccelerationStructureOpInputNV {
                p_move_objects: &raw mut moves,
            }
        }
        RtasLimits::Ptlas(_) => unreachable!("a PTLAS build is not a cluster op"),
    };
    let info = vk::ClusterAccelerationStructureInputInfoNV::default()
        .max_acceleration_structure_count(d.max_args())
        .flags(vk_build_flags(d.flags))
        .op_type(vk_op(d.op))
        .op_mode(vk_mode(d.mode))
        .op_input(input);
    f(&info)
}

/// Calls `f` with the Vulkan input of a PTLAS build.
fn with_ptlas_input<R>(
    d: &RtasOpDesc,
    f: impl FnOnce(&vk::PartitionedAccelerationStructureInstancesInputNV<'_>) -> R,
) -> R {
    let RtasLimits::Ptlas(l) = d.limits else {
        panic!("{:?} takes other limits than {:?}", d.op, d.limits);
    };
    let mut translation =
        vk::PartitionedAccelerationStructureFlagsNV::default().enable_partition_translation(true);
    let mut input = vk::PartitionedAccelerationStructureInstancesInputNV::default()
        .flags(vk_build_flags(d.flags))
        .instance_count(l.instances)
        .max_instance_per_partition_count(l.max_per_partition)
        .partition_count(l.partitions)
        .max_instance_in_global_partition_count(l.global_instances);
    if l.translation {
        input = input.push(&mut translation);
    }
    f(&input)
}

/// The entry points of the device's own cluster and partitioned acceleration structures.
pub(crate) struct NativeClusters {
    cluster: lye::nv::cluster_acceleration_structure::Device,
    ptlas: lye::nv::partitioned_acceleration_structure::Device,
}

impl NativeClusters {
    pub(super) fn load(instance: &lye::Instance, device: &lye::Device) -> Self {
        Self {
            cluster: lye::nv::cluster_acceleration_structure::Device::load(instance, device),
            ptlas: lye::nv::partitioned_acceleration_structure::Device::load(instance, device),
        }
    }
}

impl Shared {
    /// The sizes of `d` where the device has cluster acceleration structures of its own.
    pub(crate) fn native_rtas_sizes(&self, d: &RtasOpDesc) -> Option<RtasSizes> {
        let native = self.native_clusters.as_ref()?;
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: valid inputs; both extensions are enabled.
        unsafe {
            if d.op == RtasOp::Ptlas {
                with_ptlas_input(d, |input| {
                    native
                        .ptlas
                        .get_partitioned_acceleration_structures_build_sizes(input, &mut sizes);
                });
            } else {
                with_cluster_input(d, |input| {
                    native
                        .cluster
                        .get_cluster_acceleration_structure_build_sizes(input, &mut sizes);
                });
            }
        }
        let mut scratch = sizes.build_scratch_size;
        if let RtasLimits::Move(l) = d.limits {
            scratch = scratch.max(MOVE_SCRATCH_PER_OBJECT * u64::from(l.max_args) + 256);
        }
        Some(RtasSizes {
            result_max: sizes.acceleration_structure_size,
            scratch,
        })
    }
}

impl CommandList<'_> {
    pub(crate) fn cluster_caps(&self) -> ClusterCaps {
        self.queue().shared.caps.cluster
    }

    /// [`Self::rtas_execute_all`] where the device has cluster acceleration structures of its own;
    /// returns whether it does.
    pub(crate) fn native_rtas_execute(&mut self, ops: &[(RtasOpDesc, RtasIo)]) -> bool {
        let shared = &self.queue().shared;
        let Some(native) = &shared.native_clusters else {
            return false;
        };
        for (d, io) in ops {
            if d.op == RtasOp::Ptlas {
                with_ptlas_input(d, |input| {
                    let info = vk::BuildPartitionedAccelerationStructureInfoNV {
                        input: *input,
                        src_acceleration_structure_data: io.src.0,
                        dst_acceleration_structure_data: io.dst_implicit.0,
                        scratch_data: io.scratch.0,
                        src_infos: io.args.0,
                        src_infos_count: io.count.address().0,
                        ..Default::default()
                    };
                    // SAFETY: recording; every address is in live memory, and those the records hold
                    // are the caller's.
                    unsafe {
                        native
                            .ptlas
                            .cmd_build_partitioned_acceleration_structures(self.cmd(), &info);
                    }
                });
            } else {
                let n = u64::from(d.max_args());
                let stride = u64::from(d.op.args_stride());
                let region = |address: u64, stride: u64| {
                    if address == 0 {
                        vk::StridedDeviceAddressRegionKHR::default()
                    } else {
                        vk::StridedDeviceAddressRegionKHR {
                            device_address: address,
                            stride,
                            size: stride * n,
                        }
                    }
                };
                with_cluster_input(d, |input| {
                    let commands = vk::ClusterAccelerationStructureCommandsInfoNV::default()
                        .input(*input)
                        .dst_implicit_data(if d.mode == RtasMode::Implicit {
                            io.dst_implicit.0
                        } else {
                            0
                        })
                        .scratch_data(io.scratch.0)
                        .dst_addresses_array(region(io.dst_addresses.address().0, 8))
                        .dst_sizes_array(region(io.dst_sizes.address().0, 4))
                        .src_infos_array(region(io.args.0, stride))
                        .src_infos_count(io.count.address().0);
                    // SAFETY: recording; every address is in live memory, and those the records hold
                    // are the caller's.
                    unsafe {
                        native
                            .cluster
                            .cmd_build_cluster_acceleration_structure_indirect(
                                self.cmd(),
                                &commands,
                            );
                    }
                });
            }
        }
        self.barrier(Stages::AS_BUILD, Stages::ALL, Hazards::ACCEL_STRUCT);
        true
    }
}

/// `rtas.slang` writes the records as the extensions lay them out.
const _: () = {
    use crate::shaders::rtas::*;
    use vk::{
        BuildPartitionedAccelerationStructureIndirectCommandNV as PtlasCommand,
        ClusterAccelerationStructureBuildClustersBottomLevelInfoNV as ClusterBlas,
        ClusterAccelerationStructureBuildTriangleClusterInfoNV as ClasBuild,
        ClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV as TemplateBuild,
        ClusterAccelerationStructureInstantiateClusterInfoNV as Instantiate,
        ClusterAccelerationStructureMoveObjectsInfoNV as Move,
        PartitionedAccelerationStructureUpdateInstanceDataNV as PtlasUpdate,
        PartitionedAccelerationStructureWriteInstanceDataNV as PtlasWrite,
        PartitionedAccelerationStructureWritePartitionTranslationDataNV as PtlasTranslate,
    };
    assert!(CLAS_BUILD_STRIDE as usize == size_of::<ClasBuild>());
    assert!(TEMPLATE_BUILD_STRIDE as usize == size_of::<TemplateBuild>());
    assert!(INSTANTIATE_STRIDE as usize == size_of::<Instantiate>());
    assert!(CLUSTER_BLAS_STRIDE as usize == size_of::<ClusterBlas>());
    assert!(MOVE_STRIDE as usize == size_of::<Move>());
    assert!(PTLAS_COMMAND_STRIDE as usize == size_of::<PtlasCommand>());
    assert!(PTLAS_WRITE_STRIDE as usize == size_of::<PtlasWrite>());
    assert!(PTLAS_UPDATE_STRIDE as usize == size_of::<PtlasUpdate>());
    assert!(PTLAS_TRANSLATE_STRIDE as usize == size_of::<PtlasTranslate>());
};
