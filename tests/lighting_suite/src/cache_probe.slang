// orr_lighting's world cache cell by cell: keys of points, samples added in order by one
// thread, and every cell's slot and change share as the resolve left them.
#include "orr_root.h"
import orr_lighting.world_cache;

struct KeyCase
{
    int4 origin_cell;       // w = cell_log2
    float3 position;        // render space
    int k;                  // voxel edge 2^k m
    float3 normal;
    uint level;
}

struct KeyOut
{
    uint2 key;              // low, high word
    uint hash;
    uint check;
}

struct CacheSample
{
    uint2 key;
    uint _pad0;
    uint _pad1;
    float4 value;
}

struct Root
{
    WorldCacheGpu* cache;
    KeyCase* cases;
    KeyOut* keys;
    CacheSample* samples;
    uint4* cells;           // check, resolved rgb9e5, resolved state, samples this frame
    float* changes;         // `slot_change` per slot
    uint count;
    uint capacity;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void keys(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    KeyCase c = root.cases[id.x];
    uint2 key = cache_key(c.origin_cell, c.position, c.k, c.level, normal_bucket(c.normal));
    KeyOut o;
    o.key = key;
    o.hash = cache_hash(key);
    o.check = cache_check(key);
    root.keys[id.x] = o;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void add()
{
    for (uint i = 0; i < root.count; i++)
        cache_add(root.cache, root.samples[i].key, root.samples[i].value.xyz);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cells(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= root.capacity)
        return;
    WorldCacheGpu* c = root.cache;
    root.cells[i] = uint4(c.checks[i], c.resolved[i], c.accumulated[i].w);
    root.changes[i] = slot_change(c, i);
}
