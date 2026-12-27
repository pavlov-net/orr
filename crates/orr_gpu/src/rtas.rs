//! Rust mirrors of the `rtas` Slang library's records and constants, for kernels' roots and
//! records the CPU writes. Kernels fill these records and write them with the library's `store`,
//! which packs each in the layout the backend reads, together with a count;
//! [`CommandList::rtas_execute`](crate::CommandList::rtas_execute) records the operation over
//! them. Addresses are device addresses.

use bytemuck::{Pod, Zeroable};

/// One cluster (CLAS) build.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ClasBuild {
    /// The ID hits on the cluster report.
    pub cluster_id: u32,
    /// [`consts::CLUSTER_ALLOW_DISABLE_OMM`] or 0.
    pub flags: u32,
    /// Triangles in the cluster.
    pub tri_count: u32,
    /// Vertices in the cluster.
    pub vertex_count: u32,
    /// Low mantissa bits dropped from every position.
    pub truncate_bits: u32,
    /// Bytes per index: 1, 2 or 4.
    pub index_format: u32,
    /// The geometry index and flags of every triangle, from [`geometry_index_and_flags`].
    pub base_geometry_and_flags: u32,
    /// Bytes per micromap index: 1, 2 or 4.
    pub omm_index_format: u32,
    /// The positions.
    pub vertices: u64,
    /// Three indices per triangle.
    pub indices: u64,
    /// A [`geometry_index_and_flags`] word per triangle, whose index adds to the base's and
    /// whose flags OR with the base's; 0 for none.
    pub triangle_flags: u64,
    /// The opacity micromap's address; 0 for none.
    pub omm_array: u64,
    /// The address of a micromap index per triangle, each an index into the micromap or one of
    /// the `OMM_INDEX_*` values of [`consts`]; 0 for none.
    pub omm_indices: u64,
}

/// One cluster template build: a cluster whose positions come at instantiation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TemplateBuild {
    /// The cluster. Its [`ClasBuild::vertices`] only shape the template.
    pub cluster: ClasBuild,
    /// Two corners of three f32 (min, max) bounding every instantiation, aligned to
    /// [`ClusterCaps::align_bounds`](crate::ClusterCaps::align_bounds); 0 for none.
    pub bounds: u64,
}

/// One template instantiation into a CLAS.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Instantiate {
    /// Added to the template's [`ClasBuild::cluster_id`].
    pub cluster_id_offset: u32,
    /// Added to the geometry index of every triangle of the template.
    pub geometry_index_offset: u32,
    /// The template.
    pub template_address: u64,
    /// The positions, one per template vertex. Required: 0 loses the device.
    pub vertices: u64,
}

/// One cluster BLAS over [`Self::clas_count`] CLAS addresses (u64 each) at
/// [`Self::clas_addresses`]. NVIDIA's driver tells clusters apart by place only coarsely for the
/// size of the BLAS, and builds from neighbors in the list where it can't. In a BLAS much wider
/// than its clusters, list them so that neighbors in the list are neighbors in space, or rays
/// trace it many times slower.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ClusterBlas {
    /// The CLAS addresses.
    pub clas_addresses: u64,
    /// How many CLAS addresses there are.
    pub clas_count: u32,
    /// Padding the Slang layout has here.
    pub pad: u32,
}

/// One object move. The destination is per record in
/// [`RtasIo::dst_addresses`](crate::RtasIo::dst_addresses).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Move {
    /// The object moved.
    pub src: u64,
}

/// Writes an instance into a PTLAS partition, replacing whatever the index held. A BLAS
/// address of 0 disables the instance; it comes back only by another write.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PtlasWrite {
    /// Row-major object-to-partition transform.
    pub transform: [[f32; 4]; 3],
    /// The world-space minimum corner of the instance (the transform applied, the partition
    /// translation not), read with [`consts::INSTANCE_EXPLICIT_AABB`].
    pub aabb_min: [f32; 3],
    /// The maximum corner to [`Self::aabb_min`].
    pub aabb_max: [f32; 3],
    /// The BLAS the instance traces.
    pub blas: u64,
    /// The instance's custom index, 24 bits.
    pub custom_index: u32,
    /// The instance's visibility mask, 8 bits.
    pub mask: u32,
    /// `INSTANCE_*` bits of [`consts`].
    pub flags: u32,
    /// Which instance this writes, below [`PtlasLimits::instances`](crate::PtlasLimits::instances).
    pub instance_index: u32,
    /// The partition, or [`consts::PTLAS_GLOBAL_PARTITION`].
    pub partition: u32,
    /// The instance's contribution to its hit record index, 24 bits.
    pub hit_group: u32,
}

/// Points an instance at another BLAS without rebuilding its partition.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PtlasUpdate {
    /// The BLAS the instance traces from now on.
    pub blas: u64,
    /// The instance, as [`PtlasWrite::instance_index`] wrote it.
    pub instance_index: u32,
    /// Restates the instance's contribution to its hit record index.
    pub hit_group: u32,
}

/// Sets a partition's translation, added to the transform of every instance in it. Replaces
/// the previous translation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PtlasTranslate {
    /// The translation, as [`partition_translation`] gives it.
    pub translation: [f32; 3],
    /// The partition.
    pub partition: u32,
}

/// One argument array of a PTLAS build: [`Self::count`] records of the [`Self::op`]'s type at
/// [`Self::args`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PtlasCommand {
    /// The records, at the stride [`Device::ptlas_args_stride`](crate::Device::ptlas_args_stride)
    /// gives.
    pub args: u64,
    /// [`consts::PTLAS_WRITE`], [`consts::PTLAS_UPDATE`] or [`consts::PTLAS_TRANSLATE`]. One build
    /// takes at most one command of each.
    pub op: u32,
    /// How many records [`Self::args`] holds.
    pub count: u32,
}

/// `rtas` constants with the same values as the Slang library's.
pub mod consts {
    /// [`ClasBuild::flags`](super::ClasBuild::flags): a triangle's micromap index may be
    /// [`OMM_INDEX_DISABLE`].
    pub const CLUSTER_ALLOW_DISABLE_OMM: u32 = 1;
    /// Geometry flag: the triangle is never culled by facing. Without the device's own cluster
    /// structures ([`Variant::cluster_structures`](crate::Variant::cluster_structures)) it does
    /// nothing, and an instance's cull flag is the only one that keeps triangles from it.
    pub const GEOMETRY_CULL_DISABLE: u32 = 1;
    /// Geometry flag: the any-hit runs at most once per triangle and ray.
    pub const GEOMETRY_NO_DUPLICATE_ANY_HIT: u32 = 2;
    /// Geometry flag: the triangle is opaque and runs no any-hit.
    pub const GEOMETRY_OPAQUE: u32 = 4;
    /// Micromap index: the triangle is fully transparent.
    pub const OMM_INDEX_TRANSPARENT: i32 = -1;
    /// Micromap index: the triangle is fully opaque.
    pub const OMM_INDEX_OPAQUE: i32 = -2;
    /// Micromap index: the triangle is unknown, so its any-hit decides; transparent where a ray
    /// forces two-state micromaps.
    pub const OMM_INDEX_UNKNOWN_TRANSPARENT: i32 = -3;
    /// Micromap index: the triangle is unknown, so its any-hit decides; opaque where a ray forces
    /// two-state micromaps.
    pub const OMM_INDEX_UNKNOWN_OPAQUE: i32 = -4;
    /// Micromap index: the triangle ignores the micromap and follows its geometry flags.
    pub const OMM_INDEX_DISABLE: i32 = -5;
    /// Instance flag: no triangle of the instance is culled by facing.
    pub const INSTANCE_CULL_DISABLE: u32 = 1;
    /// Instance flag: the instance's triangles face the other way.
    pub const INSTANCE_FLIP_FACING: u32 = 2;
    /// Instance flag: every triangle of the instance is opaque.
    pub const INSTANCE_FORCE_OPAQUE: u32 = 4;
    /// Instance flag: no triangle of the instance is opaque.
    pub const INSTANCE_FORCE_NO_OPAQUE: u32 = 8;
    /// Instance flag: [`PtlasWrite::aabb_min`](super::PtlasWrite::aabb_min) and
    /// [`PtlasWrite::aabb_max`](super::PtlasWrite::aabb_max) bound the instance.
    pub const INSTANCE_EXPLICIT_AABB: u32 = 16;
    /// [`PtlasWrite::partition`](super::PtlasWrite::partition) of an instance in the global
    /// partition.
    pub const PTLAS_GLOBAL_PARTITION: u32 = u32::MAX;
    /// [`PtlasCommand::op`](super::PtlasCommand::op) of [`PtlasWrite`](super::PtlasWrite)
    /// records.
    pub const PTLAS_WRITE: u32 = 0;
    /// [`PtlasCommand::op`](super::PtlasCommand::op) of [`PtlasUpdate`](super::PtlasUpdate)
    /// records.
    pub const PTLAS_UPDATE: u32 = 1;
    /// [`PtlasCommand::op`](super::PtlasCommand::op) of
    /// [`PtlasTranslate`](super::PtlasTranslate) records.
    pub const PTLAS_TRANSLATE: u32 = 2;
}

/// A geometry index (24 bits) with `GEOMETRY_*` flags of [`consts`] (such as
/// [`consts::GEOMETRY_CULL_DISABLE`]), for [`ClasBuild::base_geometry_and_flags`] and
/// [`ClasBuild::triangle_flags`]; `rtas` `geometry_index_and_flags` on the GPU.
pub fn geometry_index_and_flags(index: u32, flags: u32) -> u32 {
    (index & 0xff_ffff) | flags << 29
}

/// The translation of a partition whose cell is `cell` while the origin sits in
/// `origin_cell`, for cells of $2^{\mathit{cell\_log2}}$ meters, as
/// [`PtlasTranslate::translation`] takes it; `rtas`
/// `partition_translation` on the GPU. Exact in f32 while the offset stays within $2^{24}$ meters.
pub fn partition_translation(cell: [i32; 3], origin_cell: [i32; 3], cell_log2: u32) -> [f32; 3] {
    std::array::from_fn(|i| ((cell[i] - origin_cell[i]) << cell_log2) as f32)
}

#[cfg(test)]
mod tests {
    use super::partition_translation;

    /// `(cell - origin_cell) << cell_log2` is exact in f32 for every cell and origin of a 32 km
    /// world, at every cell size from 1 m to 4 km.
    #[test]
    fn partition_translation_is_exact_over_32_km() {
        const HALF_RANGE_M: i64 = 16_384;
        for log2 in 0..=12u32 {
            let limit = (HALF_RANGE_M >> log2) as i32;
            let origins = [-limit, -limit / 3, 0, 1, limit / 2, limit];
            for cell in -limit..=limit {
                for &origin in &origins {
                    let got = partition_translation([cell, origin, -cell], [origin, cell, 0], log2);
                    let want = |d: i64| (d * (1i64 << log2)) as f64;
                    let diffs = [
                        i64::from(cell) - i64::from(origin),
                        i64::from(origin) - i64::from(cell),
                        -i64::from(cell),
                    ];
                    for k in 0..3 {
                        assert_eq!(
                            f64::from(got[k]),
                            want(diffs[k]),
                            "cell {cell} origin {origin} log2 {log2}"
                        );
                    }
                }
            }
        }
    }
}
