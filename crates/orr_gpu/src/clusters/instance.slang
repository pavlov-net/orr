// Instances in the layout the backend builds TLAS from, with what a trace needs beside them.
module instance;

import orr_shaders.abi;
import orr_gpu.clusters.object;

// Bytes of an instance.
[Host] public static const uint VULKAN_INSTANCE_BYTES = 64;
[Host] public static const uint METAL_INSTANCE_BYTES = 72;
// What a Metal instance's user ID holds beside its custom index (orr_shaders::abi's
// METAL_INSTANCE_BITS).
[Host] static const uint METAL_CLUSTER = 1u << 31;
[Host] static const uint METAL_NON_OPAQUE = 1u << 30;
[Host] static const uint METAL_OPAQUE = 1u << 29;

static const uint FORCE_OPAQUE = 4;
static const uint FORCE_NO_OPAQUE = 8;

public struct Instance
{
    float3x4 transform; // row-major
    uint custom;
    uint mask;
    uint record; // its contribution to hit record indices
    uint flags;  // INSTANCE_* of `orr_gpu.rtas`, the first four
    uint64_t blas; // 0: inactive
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
        o[12] = header != nullptr ? v.flags & ~FORCE_OPAQUE : v.flags;
        o[13] = structure != 0 ? v.mask : 0;
        o[14] = v.record;
        o[15] = v.custom | (header != nullptr ? METAL_CLUSTER : 0)
            | ((v.flags & FORCE_OPAQUE) != 0 ? METAL_OPAQUE : 0)
            | ((v.flags & FORCE_NO_OPAQUE) != 0 ? METAL_NON_OPAQUE : 0);
        put64(o, 16, structure);
    }
    default:
    {
        uint* o = record(instances, i, VULKAN_INSTANCE_BYTES);
        for (uint r = 0; r < 3; r++)
            for (uint c = 0; c < 4; c++)
                o[4 * r + c] = asuint(v.transform[r][c]);
        o[12] = v.custom | (v.mask << 24);
        o[13] = v.record | (v.flags << 24);
        put64(o, 14, structure);
        uint64_t words = header != nullptr ? get64(header, 12) : 0;
        table[i] = words | (uint64_t(v.flags) << CLUSTER_TABLE_FLAGS_SHIFT);
    }
    }
}
