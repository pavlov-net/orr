// Samples of `nn_targets` for `orr_lighting::nn::Trainer`, and the fitted networks and the functions
// they stand for over a frame's worth of draws. Also the world cache's look-up.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.random;
import orr_shaders.packing;
import orr_scene.tables;
import orr_scene.view;
import orr_lighting.nn;
import orr_lighting.subsurface;
import orr_lighting.world_cache;
import nn_targets;

struct Root
{
    SubsurfaceTableGpu* subsurface;
    NetGpu* net;
    // The trainer's rows of samples.
    float* inputs;
    float* targets;
    float4* out;
    WorldCacheGpu* cache;
    SceneRoot* scene;
    uint count;
    uint seed;
    uint width;
    uint height;
    // Whether neighboring look-ups read neighboring cells.
    uint coherent;
    uint _pad0;
}
ORR_ROOT_INLINE(Root);

// Sample `i` of a batch of `target`'s, for the trainer.
[ForceInline]
void fill<let I : int, T : ITarget<I>>(uint i)
{
    uint n = root.count;
    if (i >= n)
        return;
    T.Raw raw = T.draw(pcg(i ^ pcg(root.seed)));
    float3 want = T.encode(raw, T.exact({ root.subsurface }, raw));
    float x[I];
    T.features(raw, x);
    for (int k = 0; k < I; k++)
        root.inputs[k * n + i] = x[k];
    for (int k = 0; k < 4; k++)
        root.targets[k * n + i] = k < 3 ? want[k] : 0.0;
}

// A draw per pixel of the frame.
uint draw_of(uint2 p)
{
    return pcg((p.y * root.width + p.x) ^ pcg(root.seed));
}

[ForceInline]
void exact<let I : int, T : ITarget<I>>(uint2 p)
{
    if (any(p >= uint2(root.width, root.height)))
        return;
    root.out[p.y * root.width + p.x] = float4(T.exact({ root.subsurface }, T.draw(draw_of(p))), 0.0);
}

[ForceInline]
void net<let I : int, T : ITarget<I>, let H : int, let L : int>(uint2 p)
{
    if (any(p >= uint2(root.width, root.height)))
        return;
    T.Raw raw = T.draw(draw_of(p));
    float x[I];
    T.features(raw, x);
    half u[I];
    [ForceUnroll]
    for (int k = 0; k < I; k++)
        u[k] = half(x[k]);
    half y[4];
    net_eval<I, H, L, 4>(root.net, u, y);
    root.out[p.y * root.width + p.x] = float4(T.decode(raw, float3(y[0], y[1], y[2])), 0.0);
}

#define TARGET(NAME, T, I)                                                                          \
    [shader("compute")]                                                                             \
    [numthreads(32, 1, 1)]                                                                          \
    void NAME##_fill(uint3 id: SV_DispatchThreadID)                                                 \
    {                                                                                               \
        fill<I, T>(id.x);                                                                           \
    }                                                                                               \
    [shader("compute")]                                                                             \
    [numthreads(8, 4, 1)]                                                                           \
    void NAME##_exact(uint3 id: SV_DispatchThreadID)                                                \
    {                                                                                               \
        exact<I, T>(id.xy);                                                                         \
    }

#define NET(NAME, T, I, H, L)                                                                       \
    [shader("compute")]                                                                             \
    [numthreads(8, 4, 1)]                                                                           \
    void NAME(uint3 id: SV_DispatchThreadID)                                                        \
    {                                                                                               \
        net<I, T, H, L>(id.xy);                                                                     \
    }

TARGET(energy, Energy, 4)
TARGET(film, Film, 16)
TARGET(walk_albedo, WalkAlbedo, 8)
TARGET(walk_share, WalkShare, 12)
TARGET(eval, Eval, 24)
TARGET(albedo, Albedo, 12)
NET(energy_16x2, Energy, 4, 16, 2)
NET(energy_32x2, Energy, 4, 32, 2)
NET(film_32x2, Film, 16, 32, 2)
NET(film_64x2, Film, 16, 64, 2)
NET(walk_albedo_32x2, WalkAlbedo, 8, 32, 2)
NET(walk_albedo_64x2, WalkAlbedo, 8, 64, 2)
NET(walk_share_32x2, WalkShare, 12, 32, 2)
NET(walk_share_64x2, WalkShare, 12, 64, 2)
NET(eval_64x2, Eval, 24, 64, 2)
NET(eval_64x3, Eval, 24, 64, 3)
NET(eval_128x3, Eval, 24, 128, 3)
NET(albedo_32x2, Albedo, 12, 32, 2)
NET(albedo_64x2, Albedo, 12, 64, 2)

// A point of a room of 30 x 12 x 14 m about the origin.
void room_point(uint2 p, uint h, out float3 at, out float3 n)
{
    float3 size = float3(30.0, 12.0, 14.0);
    float2 u = float2(unit(h), unit(h));
    uint side = next(h) % 6;
    if (root.coherent != 0)
    {
        // Tiles of 480 x 360 pixels, each a wall.
        side = (p.x / 480 + 4 * (p.y / 360)) % 6;
        u = frac(float2(p) / float2(480.0, 360.0));
    }
    uint axis = side >> 1;
    float sign = (side & 1) != 0 ? 1.0 : -1.0;
    at = 0.0;
    n = 0.0;
    at[axis] = 0.5 * sign * size[axis];
    n[axis] = -sign;
    uint a = (axis + 1) % 3, b = (axis + 2) % 3;
    at[a] = (u.x - 0.5) * size[a];
    at[b] = (u.y - 0.5) * size[b];
}

// Settled cells wherever `room_point` lands, and those above them.
[shader("compute")]
[numthreads(8, 4, 1)]
void cache_fill(uint3 id: SV_DispatchThreadID)
{
    uint h = draw_of(id.xy);
    float3 at, n;
    room_point(id.xy, h, at, n);
    float3 u = float3(unit(h), unit(h), unit(h));
    CacheCell cell = cache_cell(root.cache, root.scene, at, n, u, true);
    uint slot;
    if (slot_insert(root.cache.checks, root.cache.capacity_mask, cell.key, slot))
        root.cache.resolved[slot] = uint2(pack_rgb9e5(float3(u.x, u.y, 1.0) * 10.0 * CACHE_STORE_SCALE), cache_history_bits(32.0));
}

[shader("compute")]
[numthreads(8, 4, 1)]
void cache_look(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    uint h = draw_of(id.xy);
    float3 at, n;
    room_point(id.xy, h, at, n);
    Sampler rng = Sampler(id.xy, root.seed);
    CacheCell cell = cache_cell(root.cache, root.scene, at, n, rng.next4().xyz, true);
    float3 light;
    bool found = cache_lookup(root.cache, root.scene, cell, at, n, rng, light);
    root.out[id.y * root.width + id.x] = float4(light, found ? 1.0 : 0.0);
}

// The point alone, to take off `cache_look`'s time.
[shader("compute")]
[numthreads(8, 4, 1)]
void cache_none(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    uint h = draw_of(id.xy);
    float3 at, n;
    room_point(id.xy, h, at, n);
    root.out[id.y * root.width + id.x] = float4(at + n, 0.0);
}
