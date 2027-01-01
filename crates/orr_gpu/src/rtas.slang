// Argument records of cluster and partitioned acceleration-structure operations. Kernels fill
// the logical structs below and write them with `store`, which packs each record in the
// layout the backend reads; `CommandList::rtas_execute` consumes the arrays. Addresses are
// device addresses; vertex positions are f32x3 with a 12-byte stride.
module rtas;

import orr_shaders.abi;
import orr_shaders.debug;

// `ClasBuild.flags`: the micromap index may name `OMM_INDEX_DISABLE` per triangle.
static const uint CLUSTER_ALLOW_DISABLE_OMM = 1;

// Geometry flags in `geometry_index_and_flags`. Without CLUSTER_STRUCTURES the first does nothing.
static const uint GEOMETRY_CULL_DISABLE = 1;
public static const uint GEOMETRY_NO_DUPLICATE_ANY_HIT = 2;
public static const uint GEOMETRY_OPAQUE = 4;

// Special micromap indices of a triangle in a cluster.
public static const int OMM_INDEX_TRANSPARENT = -1;
public static const int OMM_INDEX_OPAQUE = -2;
public static const int OMM_INDEX_UNKNOWN_TRANSPARENT = -3;
public static const int OMM_INDEX_UNKNOWN_OPAQUE = -4;
// The triangle ignores the micromap and follows its geometry flags.
public static const int OMM_INDEX_DISABLE = -5;

// Instance flags of `PtlasWrite` and `ClassicInstance`.
static const uint INSTANCE_CULL_DISABLE = 1;
static const uint INSTANCE_FLIP_FACING = 2;
public static const uint INSTANCE_FORCE_OPAQUE = 4;
public static const uint INSTANCE_FORCE_NO_OPAQUE = 8;
// `PtlasWrite.aabb_min` and `aabb_max` bound the instance in world space (the transform
// applied, the partition translation not).
public static const uint INSTANCE_EXPLICIT_AABB = 16;

// `PtlasWrite.partition` of an instance in the global partition.
public static const uint PTLAS_GLOBAL_PARTITION = 0xffffffff;

// `PtlasCommand.op`. One build takes at most one command of each.
[Host] public static const uint PTLAS_WRITE = 0;
[Host] public static const uint PTLAS_UPDATE = 1;
[Host] public static const uint PTLAS_TRANSLATE = 2;

// A geometry index (24 bits) with `GEOMETRY_*` flags, for `ClasBuild.base_geometry_and_flags`
// and per-triangle flag words. A triangle's word adds its index to the base and ORs its
// flags with the base flags.
public uint geometry_index_and_flags(uint index, uint flags)
{
    return (index & 0xffffff) | (flags << 29);
}

// One cluster (CLAS) build.
public struct ClasBuild
{
    uint cluster_id;
    uint flags;         // CLUSTER_* bits
    uint tri_count;
    uint vertex_count;
    uint truncate_bits; // low mantissa bits dropped from every position
    uint index_format;  // bytes per index: 1, 2 or 4
    uint base_geometry_and_flags;
    uint omm_index_format; // bytes per micromap index: 1, 2 or 4
    uint64_t vertices;
    uint64_t indices;   // three per triangle
    uint64_t triangle_flags; // a geometry_index_and_flags word per triangle; 0: none
    uint64_t omm_array; // the micromap's address; 0: none
    uint64_t omm_indices; // a micromap index per triangle
}

// One cluster template build: a cluster whose positions come at instantiation.
public struct TemplateBuild
{
    ClasBuild cluster;
    // Two float3 corners (min, max) bounding every instantiation, aligned to the device's
    // template bounds alignment; 0: none.
    uint64_t bounds;
}

// One template instantiation into a CLAS.
public struct Instantiate
{
    uint cluster_id_offset;
    uint geometry_index_offset;
    uint64_t template_address;
    // The positions, one per template vertex. Required: 0 loses the device.
    uint64_t vertices;
}

// One cluster BLAS over `clas_count` CLAS addresses (u64 each) at `clas_addresses`, whose
// order the speed of its rays depends on (`rtas.rs`).
public struct ClusterBlas
{
    uint64_t clas_addresses;
    uint clas_count;
    uint pad;
}

// One object move.
public struct Move
{
    uint64_t src;
}

// Writes an instance into a PTLAS partition, replacing whatever the index held. A BLAS
// address of 0 disables the instance; it comes back only by another write.
public struct PtlasWrite
{
    float3x4 transform; // object to partition space, row-major
    float3 aabb_min;    // with INSTANCE_EXPLICIT_AABB
    float3 aabb_max;
    uint64_t blas;
    uint custom_index;  // 24 bits
    uint mask;
    uint flags;         // INSTANCE_* bits
    uint instance_index;
    uint partition;     // or PTLAS_GLOBAL_PARTITION
    uint hit_group;     // 24 bits: the instance's contribution to its hit record index
}

// Points an instance at another BLAS without rebuilding its partition.
public struct PtlasUpdate
{
    uint64_t blas;
    uint instance_index;
    uint hit_group;     // restates the instance's contribution to its hit record index
}

// Sets a partition's translation, added to the transform of every instance in it. Replaces
// the previous translation.
public struct PtlasTranslate
{
    float3 translation;
    uint partition;
}

// One argument array of a PTLAS build: `count` records of the `op`'s type at `args`.
public struct PtlasCommand
{
    uint64_t args;
    uint op;
    uint count;
}

// One classic TLAS instance in the Vulkan layout (`VkAccelerationStructureInstanceKHR`),
// as `classic_instance` packs it. A BLAS address of 0 makes it inactive.
public struct ClassicInstance
{
    float3x4 transform; // object to world, row-major
    uint custom_index_and_mask;
    uint sbt_offset_and_flags;
    uint64_t blas;
}

// A classic instance: a 24-bit custom index, a visibility mask and INSTANCE_* flags except
// INSTANCE_EXPLICIT_AABB.
ClassicInstance classic_instance(float3x4 transform, uint custom_index, uint mask, uint flags, uint64_t blas)
{
    return classic_instance(transform, custom_index, mask, flags, blas, 0);
}

// As above, with `hit_group` (24 bits) the instance's contribution to its hit record index.
public ClassicInstance classic_instance(float3x4 transform, uint custom_index, uint mask, uint flags, uint64_t blas, uint hit_group)
{
    if (ASSERTS && custom_index >= (1u << 24))
        abort("rtas: an instance custom index above 24 bits");
    if (ASSERTS && hit_group >= (1u << 24))
        abort("rtas: an instance hit group contribution above 24 bits");
    ClassicInstance v;
    v.transform = transform;
    v.custom_index_and_mask = (custom_index & 0xffffff) | (mask << 24);
    v.sbt_offset_and_flags = (hit_group & 0xffffff) | (flags << 24);
    v.blas = blas;
    return v;
}

// The translation of a partition whose cell is `cell` while the origin sits in
// `origin_cell`, for cells of 2^cell_log2 meters. Exact in f32.
public float3 partition_translation(int3 cell, int3 origin_cell, uint cell_log2)
{
    return float3((cell - origin_cell) << cell_log2);
}

// Record sizes in the backend's layout.
[Host] static const uint CLAS_BUILD_STRIDE = 64;
[Host] static const uint TEMPLATE_BUILD_STRIDE = 72;
[Host] static const uint INSTANTIATE_STRIDE = 32;
[Host] static const uint CLUSTER_BLAS_STRIDE = 16;
[Host] static const uint MOVE_STRIDE = 8;
[Host] public static const uint PTLAS_WRITE_STRIDE = 104;
[Host] public static const uint PTLAS_UPDATE_STRIDE = 16;
[Host] static const uint PTLAS_TRANSLATE_STRIDE = 16;
[Host] public static const uint PTLAS_COMMAND_STRIDE = 24;
/// Bytes of a record that names an instance written in place.
[Host] public static const uint PTLAS_NAMED_STRIDE = 4;
/// Marks such a record whose write has a custom index above 24 bits.
public static const uint PTLAS_BAD_NAME = 1u << 31;
/// Words a PTLAS that builds without the device's own cluster structures keeps of each instance:
/// the transform, the custom index and mask in a word, the hit record and flags in one, the
/// partition and the BLAS.
[Host] public static const uint PTLAS_KEPT_WORDS = 17;
public static const uint CLASSIC_INSTANCE_STRIDE = 64;

void put_transform(uint* p, float3x4 m)
{
    for (uint r = 0; r < 3; r++)
        for (uint c = 0; c < 4; c++)
            p[r * 4 + c] = asuint(m[r][c]);
}

void put_cluster(uint* p, ClasBuild v)
{
    bool omm = v.omm_indices != 0;
    p[0] = v.cluster_id;
    p[1] = v.flags;
    p[2] = v.tri_count | (v.vertex_count << 9) | (v.truncate_bits << 18) | (v.index_format << 24)
        | ((omm ? v.omm_index_format : 1) << 28);
    p[3] = v.base_geometry_and_flags;
    p[4] = v.index_format | (12 << 16);
    p[5] = (v.triangle_flags != 0 ? 4 : 0) | ((omm ? v.omm_index_format : 0) << 16);
    put64(p, 6, v.indices);
    put64(p, 8, v.vertices);
    put64(p, 10, v.triangle_flags);
    put64(p, 12, v.omm_array);
    put64(p, 14, v.omm_indices);
}

public void store(uint64_t args, uint index, ClasBuild v)
{
    put_cluster(record(args, index, CLAS_BUILD_STRIDE), v);
}

public void store(uint64_t args, uint index, TemplateBuild v)
{
    uint* p = record(args, index, TEMPLATE_BUILD_STRIDE);
    put_cluster(p, v.cluster);
    put64(p, 16, v.bounds);
}

public void store(uint64_t args, uint index, Instantiate v)
{
    __target_switch
    {
    case metal:
        break;
    default:
        if (ASSERTS && v.vertices == 0)
            abort("rtas: a template instantiation without vertices");
    }
    uint* p = record(args, index, INSTANTIATE_STRIDE);
    p[0] = v.cluster_id_offset;
    p[1] = v.geometry_index_offset & 0xffffff;
    put64(p, 2, v.template_address);
    put64(p, 4, v.vertices);
    put64(p, 6, 12);
}

public void store(uint64_t args, uint index, ClusterBlas v)
{
    uint* p = record(args, index, CLUSTER_BLAS_STRIDE);
    p[0] = v.clas_count;
    p[1] = 8;
    put64(p, 2, v.clas_addresses);
}

public void store(uint64_t args, uint index, Move v)
{
    put64(record(args, index, MOVE_STRIDE), 0, v.src);
}

public void store(uint64_t args, uint index, PtlasWrite v)
{
    // Metal has no `abort`; its debug PTLAS check rejects such a write instead.
    __target_switch
    {
    case metal:
        break;
    default:
        if (ASSERTS && v.custom_index >= (1u << 24))
            abort("rtas: an instance custom index above 24 bits");
    }
    uint* p = record(args, index, PTLAS_WRITE_STRIDE);
    put_transform(p, v.transform);
    p[12] = asuint(v.aabb_min.x);
    p[13] = asuint(v.aabb_min.y);
    p[14] = asuint(v.aabb_min.z);
    p[15] = asuint(v.aabb_max.x);
    p[16] = asuint(v.aabb_max.y);
    p[17] = asuint(v.aabb_max.z);
    p[18] = v.custom_index;
    p[19] = v.mask;
    p[20] = v.hit_group;
    p[21] = v.flags;
    p[22] = v.instance_index;
    p[23] = v.partition;
    put64(p, 24, v.blas);
}

public void store(uint64_t args, uint index, PtlasUpdate v)
{
    uint* p = record(args, index, PTLAS_UPDATE_STRIDE);
    p[0] = v.instance_index;
    p[1] = v.hit_group;
    put64(p, 2, v.blas);
}

/// Keeps `v` in the `PTLAS_KEPT_WORDS` words at `kept`.
public void keep(uint* kept, PtlasWrite v)
{
    put_transform(kept, v.transform);
    kept[12] = (v.custom_index & 0xffffff) | (v.mask << 24);
    kept[13] = (v.hit_group & 0xffffff) | (v.flags << 24);
    kept[14] = v.partition;
    put64(kept, 15, v.blas);
}

/// Keeps `v` in the `PTLAS_KEPT_WORDS` words at `kept`.
public void keep(uint* kept, PtlasUpdate v)
{
    kept[13] = (kept[13] & 0xff000000) | (v.hit_group & 0xffffff);
    put64(kept, 15, v.blas);
}

/// Writes `v` into the PTLAS whose own instances are at `instances` (`Device::ptlas_instances`),
/// and its name as record `index` at `args`; the whole record where `instances` is null.
public void store(uint64_t args, uint index, PtlasWrite v, uint* instances)
{
    if (instances == nullptr)
    {
        store(args, index, v);
        return;
    }
    keep(instances + v.instance_index * PTLAS_KEPT_WORDS, v);
    ((uint*)args)[index] = v.instance_index | (v.custom_index >= (1u << 24) ? PTLAS_BAD_NAME : 0);
}

/// As `store` of a `PtlasWrite`.
public void store(uint64_t args, uint index, PtlasUpdate v, uint* instances)
{
    if (instances == nullptr)
    {
        store(args, index, v);
        return;
    }
    keep(instances + v.instance_index * PTLAS_KEPT_WORDS, v);
    ((uint*)args)[index] = v.instance_index;
}

/// Bytes per record of the writes or updates stored with `instances`.
public uint ptlas_stride(uint op, uint* instances)
{
    if (op == PTLAS_TRANSLATE)
        return PTLAS_TRANSLATE_STRIDE;
    if (instances != nullptr)
        return PTLAS_NAMED_STRIDE;
    return op == PTLAS_WRITE ? PTLAS_WRITE_STRIDE : PTLAS_UPDATE_STRIDE;
}

public void store(uint64_t args, uint index, PtlasTranslate v)
{
    uint* p = record(args, index, PTLAS_TRANSLATE_STRIDE);
    p[0] = v.partition;
    p[1] = asuint(v.translation.x);
    p[2] = asuint(v.translation.y);
    p[3] = asuint(v.translation.z);
}

/// The writes and updates `v` counts were stored with `instances`.
public void store(uint64_t args, uint index, PtlasCommand v, uint* instances = nullptr)
{
    uint* p = record(args, index, PTLAS_COMMAND_STRIDE);
    p[0] = v.op;
    p[1] = v.count;
    put64(p, 2, v.args);
    put64(p, 4, ptlas_stride(v.op, instances));
}

public void store(uint64_t args, uint index, ClassicInstance v)
{
    uint* p = record(args, index, CLASSIC_INSTANCE_STRIDE);
    put_transform(p, v.transform);
    p[12] = v.custom_index_and_mask;
    p[13] = v.sbt_offset_and_flags;
    put64(p, 14, v.blas);
}
