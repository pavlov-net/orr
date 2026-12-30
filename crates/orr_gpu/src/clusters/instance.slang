// Instances in the layout the backend builds TLAS from, with what a trace needs beside them.
module instance;

import orr_shaders.abi;
import orr_gpu.rtas;
import orr_gpu.clusters.object;

// Bytes of an instance.
[Host] static const uint VULKAN_INSTANCE_BYTES = CLASSIC_INSTANCE_STRIDE;
[Host] static const uint METAL_INSTANCE_BYTES = METAL_INSTANCE_STRIDE;
// What a Metal instance's user ID holds beside its custom index (orr_shaders::abi's
// METAL_INSTANCE_BITS).
[Host] static const uint METAL_CLUSTER = 1u << 31;
[Host] static const uint METAL_NON_OPAQUE = 1u << 30;
[Host] static const uint METAL_OPAQUE = 1u << 29;

public struct Instance
{
    float3x4 transform; // row-major
    uint custom;
    uint mask;
    uint record; // its contribution to hit record indices
    uint flags;  // INSTANCE_* of `orr_gpu.rtas`, the first four
    uint64_t blas; // 0: inactive
}

// The row-major transform at `r`.
public float3x4 get_transform(uint* r)
{
    float3x4 m;
    for (uint row = 0; row < 3; row++)
        for (uint c = 0; c < 4; c++)
            m[row][c] = asfloat(r[4 * row + c]);
    return m;
}

// Words a PTLAS's stand-in keeps of each instance: the transform of its last PtlasWrite, the custom
// index and mask in a word, the hit record and flags in one, the partition and the BLAS.
[Host] public static const uint KEPT_WORDS = 17;

// Keeps PtlasWrite `r` at `kept`.
public void keep_write(uint* kept, uint* r)
{
    for (uint w = 0; w < 12; w++)
        kept[w] = r[w];
    kept[12] = (r[18] & 0xffffff) | (r[19] << 24);
    kept[13] = (r[20] & 0xffffff) | (r[21] << 24);
    kept[14] = r[23];
    kept[15] = r[24];
    kept[16] = r[25];
}

// Keeps PtlasUpdate `r` at `kept`.
public void keep_update(uint* kept, uint* r)
{
    kept[13] = (kept[13] & 0xff000000) | (r[1] & 0xffffff);
    kept[15] = r[2];
    kept[16] = r[3];
}

public uint kept_partition(uint* kept)
{
    return kept[14];
}

public uint64_t kept_blas(uint* kept)
{
    return get64(kept, 15);
}

// The instance kept at `kept`, in a partition with translation `translation`.
public Instance placed(uint* kept, float3 translation)
{
    Instance v;
    v.transform = get_transform(kept);
    for (uint row = 0; row < 3; row++)
        v.transform[row][3] += translation[row];
    v.custom = kept[12] & 0xffffff;
    v.mask = kept[12] >> 24;
    v.record = kept[13] & 0xffffff;
    v.flags = (kept[13] >> 24) & 0xf;
    v.blas = kept_blas(kept);
    return v;
}

// Writes the header at `header` of the TLAS of structure `structure` over the instances at
// `instances`, whose table is at `table` and whose numbers, where they are not their places, at
// `numbers`.
public void put_tlas_header(uint* header, uint64_t structure, uint64_t instances, uint64_t* table, uint* numbers = nullptr)
{
    put64(header, 2, structure);
    put64(header, 10, instances);
    put64(header, 12, (uint64_t)table);
    put64(header, 14, (uint64_t)numbers);
}

// Writes `v` as instance `i` of `instances` and, off Metal, of `table`, where
// `Tlas.cluster_triangle` reads it.
public void put_instance(uint64_t instances, uint64_t* table, uint i, Instance v)
{
    // What names the BLAS to the backend: a classic one's address holds it, a cluster BLAS's
    // points at a header.
    uint* header = nullptr;
    uint64_t structure = v.blas & ~CLASSIC_TAG;
    if (v.blas != 0 && (v.blas & CLASSIC_TAG) == 0)
    {
        header = (uint*)v.blas;
        structure = get64(header, 2);
    }
    __target_switch
    {
    case metal:
    {
        uint* o = record(instances, i, METAL_INSTANCE_BYTES);
        // Column by column; an inactive instance's transform can hold anything, which a build
        // reads all the same.
        for (uint c = 0; c < 4; c++)
            for (uint r = 0; r < 3; r++)
                o[3 * c + r] = structure != 0 ? asuint(v.transform[r][c]) : 0;
        // The bits of `flags` mean the same to Metal. A trace forces a cluster's triangles opaque
        // past their micromaps.
        o[12] = header != nullptr ? v.flags & ~INSTANCE_FORCE_OPAQUE : v.flags;
        o[13] = structure != 0 ? v.mask : 0;
        o[14] = v.record;
        o[15] = v.custom | (header != nullptr ? METAL_CLUSTER : 0)
            | ((v.flags & INSTANCE_FORCE_OPAQUE) != 0 ? METAL_OPAQUE : 0)
            | ((v.flags & INSTANCE_FORCE_NO_OPAQUE) != 0 ? METAL_NON_OPAQUE : 0);
        put64(o, 16, structure);
    }
    default:
    {
        store(instances, i, classic_instance(v.transform, v.custom, v.mask, v.flags, structure, v.record));
        uint64_t words = header != nullptr ? get64(header, 12) : 0;
        table[i] = words | (uint64_t(v.flags) << CLUSTER_TABLE_FLAGS_SHIFT);
    }
    }
}
