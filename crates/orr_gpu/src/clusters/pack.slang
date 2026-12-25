// Packs a CLAS or template from each ClasBuild or TemplateBuild record, or a CLAS from each
// Instantiate record (`orr_gpu.rtas`), one group a record.
#include "orr_root.h"

import orr_shaders.abi;
import orr_gpu.rtas;
import orr_gpu.clusters.object;
import orr_gpu.clusters.batch;

struct Root
{
    uint* records;
    Batch* batch;
    uint stride_words;
    uint vertices;    // whether the objects keep their vertices, as a CLAS does
    uint instantiate; // whether the records are Instantiate
    uint pad;
}
ORR_ROOT_INLINE(Root);

static const uint THREADS = 64;

groupshared uint64_t destination;
groupshared uint keys[MAX_TRIANGLES];
groupshared uint least;
groupshared uint most;
groupshared uint met;

uint load_index(uint64_t indices, uint i, uint bytes)
{
    if (bytes == 1)
        return ((uint8_t*)indices)[i];
    if (bytes == 2)
        return ((uint16_t*)indices)[i];
    return ((uint*)indices)[i];
}

// Triangle `t`'s entry in the micromap of ClasBuild record `r`, or an OMM_INDEX_*:
// OMM_INDEX_DISABLE without one.
int micromap_index(uint* r, uint t)
{
    uint64_t indices = get64(r, 14);
    if (indices == 0)
        return OMM_INDEX_DISABLE;
    uint64_t at = indices + uint64_t(t) * (r[5] >> 16);
    uint bytes = r[2] >> 28;
    if (bytes == 1)
        return *(int8_t*)at;
    if (bytes == 2)
        return *(int16_t*)at;
    return *(int*)at;
}

uint add_geometry(uint base, uint w)
{
    return ((base + w) & 0xffffff) | ((base | w) & ~0xffffffu);
}

// The geometry word of triangle `t` of ClasBuild record `r`. A micromap has the say over whether
// it is opaque.
uint geometry_of(uint* r, uint t)
{
    uint* words = (uint*)get64(r, 10);
    uint w = add_geometry(r[3], words != nullptr ? words[t] : 0);
    switch (micromap_index(r, t))
    {
    case OMM_INDEX_DISABLE:
        return w;
    case OMM_INDEX_OPAQUE:
        return w | OPAQUE;
    case OMM_INDEX_TRANSPARENT:
        return (w & ~OPAQUE) | TRANSPARENT;
    default:
        return w & ~OPAQUE;
    }
}

// The words that name the micromap of triangle `t` of ClasBuild record `r`: the address of its
// states, with its level from bit 24 and its format from bit 28 of the high word.
uint2 micromap_of(uint* r, uint t)
{
    int i = micromap_index(r, t);
    if (i == OMM_INDEX_UNKNOWN_TRANSPARENT)
        return uint2(0, (3u << 28) | (2u << 24));
    if (i == OMM_INDEX_UNKNOWN_OPAQUE)
        return uint2(0, (3u << 28) | (3u << 24));
    if (i < 0)
        return uint2(0);
    uint* map = (uint*)get64(r, 12);
    uint offset = map[2 * i];
    uint form = map[2 * i + 1];
    uint64_t states = (uint64_t)map + offset;
    return uint2(uint(states), uint(states >> 32) | ((form & 0xffff) << 24) | ((form >> 16) << 28));
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = record_of(group);
    if (i >= root.batch.count)
        return;
    uint* r = root.records + uint64_t(i) * root.stride_words;
    uint* from = (uint*)(root.instantiate != 0 ? get64(r, 2) : 0);
    uint tris, verts, words;
    if (root.instantiate != 0)
    {
        tris = from[4];
        verts = from[5];
        words = from[7];
    }
    else
    {
        tris = r[2] & 0x1ff;
        verts = (r[2] >> 9) & 0x1ff;
        words = get64(r, 14) != 0 ? 4 : 2;
    }
    uint stored = root.vertices != 0 ? verts : 0;
    if (thread == 0)
    {
        destination = place(root.batch, i, object_bytes(tris, stored, words));
        least = 0xffffffff;
        most = 0;
        met = 0;
    }
    if (root.batch.mode == PLACE_NONE)
        return;
    GroupMemoryBarrierWithGroupSync();

    uint* o = (uint*)destination;
    uint* triangles = o + HEADER_BYTES / 4 + 3 * stored;
    if (stored != 0)
    {
        uint64_t vertices = get64(r, root.instantiate != 0 ? 4 : 8);
        uint stride = root.instantiate != 0 ? r[6] : r[4] >> 16;
        uint kept = root.instantiate != 0 ? ~0u : ~0u << ((r[2] >> 18) & 0x3f);
        uint* to = o + HEADER_BYTES / 4;
        for (uint v = thread; v < verts; v += THREADS)
        {
            uint* position = (uint*)(vertices + uint64_t(v) * stride);
            for (uint c = 0; c < 3; c++)
                to[3 * v + c] = position[c] & kept;
        }
    }
    if (root.instantiate != 0)
    {
        // An offset to every geometry index keeps the runs.
        uint* source = from + HEADER_BYTES / 4;
        for (uint t = thread; t < tris; t += THREADS)
        {
            uint at = t * words;
            triangles[at] = source[at];
            triangles[at + 1] = add_geometry(r[1] & 0xffffff, source[at + 1]);
            for (uint w = 2; w < words; w++)
                triangles[at + w] = source[at + w];
        }
        if (thread == 0)
            put_header(o, tris, verts, words, from[6] + r[0], from[8], from[9]);
        return;
    }

    for (uint t = thread; t < tris; t += THREADS)
    {
        uint geometry = geometry_of(r, t);
        uint key = sort_key(geometry);
        keys[t] = key;
        InterlockedMin(least, key);
        InterlockedMax(most, key);
        if ((geometry & TRANSPARENT) == 0)
            InterlockedAdd(met, 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    uint64_t indices = get64(r, 6);
    uint index_bytes = (r[2] >> 24) & 0xf;
    for (uint t = thread; t < tris; t += THREADS)
    {
        uint slot = t;
        if (least != most)
        {
            slot = 0;
            for (uint u = 0; u < tris; u++)
                slot += uint(keys[u] < keys[t] || (keys[u] == keys[t] && u < t));
        }
        uint3 corners = uint3(load_index(indices, 3 * t, index_bytes), load_index(indices, 3 * t + 1, index_bytes),
                              load_index(indices, 3 * t + 2, index_bytes));
        uint at = slot * words;
        triangles[at] = corners_word(corners, t);
        triangles[at + 1] = geometry_of(r, t);
        if (words > 2)
        {
            uint2 map = micromap_of(r, t);
            triangles[at + 2] = map.x;
            triangles[at + 3] = map.y;
        }
    }
    if (thread == 0)
        put_header(o, tris, verts, words, r[0], met, uint(least == most));
}

void put_header(uint* o, uint tris, uint verts, uint words, uint cluster, uint met, uint one_run)
{
    o[0] = 0;
    o[1] = object_bytes(tris, root.vertices != 0 ? verts : 0, words);
    o[2] = 0;
    o[3] = 0;
    o[4] = tris;
    o[5] = verts;
    o[6] = cluster;
    o[7] = words;
    o[8] = met;
    o[9] = one_run;
}
