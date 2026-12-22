// The mip chains of a cascade's textures: each level is the mean of the 2 x 2 texels above it.
//
// One dispatch writes up to five levels below `source`: each 16 x 16 group averages a 32 x 32
// tile into its 16 x 16 texels of the first level, then halves that in shared memory four more
// times, so a 1024 texel cascade takes two dispatches.
#include "orr_root.h"
import orr_shaders.abi;

static const uint SIDE = 16;
static const uint STEPS = 5;

// One level of the cascade's textures.
struct MipLevel
{
    WImage2D<float4> displacement;
    WImage2D<float4> gradient;
    WImage2D<float2> moments;
}

struct Root
{
    // The cascade's textures, every level.
    TextureIndex displacement;
    TextureIndex gradient;
    TextureIndex moments;
    // The level read.
    uint source;
    // The `count` levels from `source + 1` on.
    MipLevel* outputs;
    uint count;
    // Texels across level `source + 1`.
    uint size;
}
ORR_ROOT(Root);

struct Texel
{
    float4 displacement;
    float4 gradient;
    float2 moments;
}

static groupshared float4 tile_displacement[SIDE * SIDE];
static groupshared float4 tile_gradient[SIDE * SIDE];
static groupshared float2 tile_moments[SIDE * SIDE];

Texel load(uint2 p)
{
    int3 at = int3(int2(p), int(root.source));
    Texel t;
    t.displacement = root.displacement.get<Texture2D<float4>>().Load(at);
    t.gradient = root.gradient.get<Texture2D<float4>>().Load(at);
    t.moments = root.moments.get<Texture2D<float4>>().Load(at).xy;
    return t;
}

void store(uint step, uint2 p, Texel t)
{
    MipLevel level = root.outputs[step];
    level.displacement.store(p, t.displacement);
    level.gradient.store(p, t.gradient);
    level.moments.store(p, t.moments);
}

void keep(uint2 lid, Texel t)
{
    uint i = lid.y * SIDE + lid.x;
    tile_displacement[i] = t.displacement;
    tile_gradient[i] = t.gradient;
    tile_moments[i] = t.moments;
}

// The mean of the 2 x 2 tile texels under texel `lid` of the next level.
Texel mean(uint2 lid)
{
    uint i = 2 * lid.y * SIDE + 2 * lid.x;
    Texel t;
    t.displacement = 0.25 * (tile_displacement[i] + tile_displacement[i + 1] + tile_displacement[i + SIDE] + tile_displacement[i + SIDE + 1]);
    t.gradient = 0.25 * (tile_gradient[i] + tile_gradient[i + 1] + tile_gradient[i + SIDE] + tile_gradient[i + SIDE + 1]);
    t.moments = 0.25 * (tile_moments[i] + tile_moments[i + 1] + tile_moments[i + SIDE] + tile_moments[i + SIDE + 1]);
    return t;
}

[shader("compute")]
[numthreads(SIDE, SIDE, 1)]
void main(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
    uint2 lid = thread.xy;
    uint2 p = group.xy * SIDE + lid;
    // Threads past the level read texels past its source, which wrap; nothing reads theirs.
    uint2 s = (2 * p) & (2 * root.size - 1);
    Texel a = load(s);
    Texel b = load(s + uint2(1, 0));
    Texel c = load(s + uint2(0, 1));
    Texel d = load(s + uint2(1, 1));
    Texel t;
    t.displacement = 0.25 * (a.displacement + b.displacement + c.displacement + d.displacement);
    t.gradient = 0.25 * (a.gradient + b.gradient + c.gradient + d.gradient);
    t.moments = 0.25 * (a.moments + b.moments + c.moments + d.moments);
    if (all(p < root.size))
        store(0, p, t);
    keep(lid, t);
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 1; step < STEPS; step++)
    {
        uint side = SIDE >> step;
        uint size = root.size >> step;
        bool inside = all(lid < side);
        if (inside)
            t = mean(lid);
        GroupMemoryBarrierWithGroupSync();
        uint2 q = group.xy * side + lid;
        if (inside)
        {
            keep(lid, t);
            if (step < root.count && all(q < size))
                store(step, q, t);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
