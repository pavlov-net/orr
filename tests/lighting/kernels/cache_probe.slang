// orr_lighting's world cache cell by cell: keys of points, samples added in order by one
// thread, and every cell's slot as the resolve left it.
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
    uint2 up1;              // cache_key_up of the key, one level and two
    uint2 up2;
    // What cache_key_over says of the key itself (bit 0), those one and two levels above it (1 and
    // 2), the next voxel along x (3), and of the key as a cell above the one above it (4).
    uint over;
}

struct CacheSample
{
    uint2 key;
    uint fills;             // 1: of a path's first vertex
    uint _pad0;
    float4 value;
}

struct Root
{
    WorldCacheGpu* cache;
    KeyCase* cases;
    KeyOut* keys;
    CacheSample* samples;
    uint4* cells;           // check, resolved rgb9e5, resolved state, 1 where it has settled
    uint count;
    uint capacity;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void keys(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    KeyCase c = root.cases[id.x];
    uint carry;
    uint2 key = cache_key(c.origin_cell, c.position, c.k, c.level, normal_bucket(c.normal), carry);
    KeyOut o;
    o.key = key;
    o.hash = cache_hash(key);
    o.check = cache_check(key);
    o.up1 = cache_key_up(key, carry, 1);
    o.up2 = cache_key_up(key, carry, 2);
    uint2 beside = uint2(key.x ^ 1, key.y);
    o.over = (cache_key_over(key, uint3(key, carry)) ? 1 : 0) | (cache_key_over(o.up1, uint3(key, carry)) ? 2 : 0)
        | (cache_key_over(o.up2, uint3(key, carry)) ? 4 : 0) | (cache_key_over(beside, uint3(key, carry)) ? 8 : 0)
        | (cache_key_over(key, uint3(o.up1, 0)) ? 16 : 0);
    root.keys[id.x] = o;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void add()
{
    for (uint i = 0; i < root.count; i++)
        cache_add(root.cache, root.samples[i].key, root.samples[i].value.xyz, float3(1.0), CACHE_SAMPLE_PARTS, true, root.samples[i].fills != 0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cells(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= root.capacity)
        return;
    WorldCacheGpu* c = root.cache;
    uint2 r = c.resolved[i];
    root.cells[i] = uint4(c.checks[i], r, cache_settled(c, cache_history(r)) ? 1 : 0);
}
