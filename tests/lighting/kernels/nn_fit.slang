// Fits small networks to `nn_targets` in plain float math, and runs the fitted networks and the
// functions they stand for over a frame's worth of draws. Also the world cache's look-up.
//
// A step has two passes. `*_pass` draws `count` samples and keeps each layer's inputs and the loss's
// derivative by each layer's outputs, one row of samples per unit. `*_step` runs a thread per
// parameter, which sums its derivative over the samples and takes an Adam step. No atomics, so a
// seed gives the same network again.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.random;
import orr_shaders.packing;
import orr_scene.tables;
import orr_scene.view;
import orr_lighting.subsurface;
import orr_lighting.world_cache;
import nn_targets;

struct Root
{
    SubsurfaceTableGpu* subsurface;
    // Per layer, a row per output: a weight per input, then the bias.
    float* weights;
    float* moments;
    float* inputs;
    float* slopes;
    float* losses;
    float4* out;
    // `weights` as `soft` reads them.
    half4* soft;
    WorldCacheGpu* cache;
    SceneRoot* scene;
    uint count;
    uint seed;
    uint step;
    float rate;
    uint width;
    uint height;
    // Whether neighboring look-ups read neighboring cells.
    uint coherent;
    uint _pad0;
}
ORR_ROOT_INLINE(Root);

[ForceInline]
void pass<let I : int, T : ITarget<I>, let H : int, let L : int>(uint i)
{
    uint n = root.count;
    if (i >= n)
        return;
    T.Raw raw = T.draw(pcg(i ^ pcg(root.seed)));
    float3 want = T.encode(raw, T.exact({ root.subsurface }, raw));
    float x[I];
    T.features(raw, x);
    float a[H];
    float b[H];
    for (int k = 0; k < I; k++)
        root.inputs[k * n + i] = x[k];
    root.inputs[I * n + i] = 1.0;
    float* w = root.weights;
    int at = 0;
    for (int r = 0; r < H; r++)
    {
        float s = w[at + r * (I + 1) + I];
        for (int k = 0; k < I; k++)
            s += w[at + r * (I + 1) + k] * x[k];
        a[r] = max(s, 0.0);
    }
    at += H * (I + 1);
    uint unit = I + 1;
    for (int l = 1; l < L; l++)
    {
        for (int k = 0; k < H; k++)
            root.inputs[(unit + k) * n + i] = a[k];
        root.inputs[(unit + H) * n + i] = 1.0;
        unit += H + 1;
        for (int r = 0; r < H; r++)
        {
            float s = w[at + r * (H + 1) + H];
            for (int k = 0; k < H; k++)
                s += w[at + r * (H + 1) + k] * a[k];
            b[r] = max(s, 0.0);
        }
        for (int r = 0; r < H; r++)
            a[r] = b[r];
        at += H * (H + 1);
    }
    for (int k = 0; k < H; k++)
        root.inputs[(unit + k) * n + i] = a[k];
    root.inputs[(unit + H) * n + i] = 1.0;
    float slope[4];
    float loss = 0.0;
    for (int r = 0; r < 4; r++)
    {
        float s = w[at + r * (H + 1) + H];
        for (int k = 0; k < H; k++)
            s += w[at + r * (H + 1) + k] * a[k];
        float e = r < 3 ? s - want[r] : 0.0;
        loss += e * e;
        slope[r] = 2.0 * e / float(n);
        root.slopes[(H * L + r) * n + i] = slope[r];
    }
    root.losses[i] = loss;
    // Back: `b` is the derivative by the outputs of layer l.
    for (int k = 0; k < H; k++)
    {
        float s = 0.0;
        for (int r = 0; r < 4; r++)
            s += w[at + r * (H + 1) + k] * slope[r];
        b[k] = a[k] > 0.0 ? s : 0.0;
    }
    for (int l = L - 1; l >= 0; l--)
    {
        for (int k = 0; k < H; k++)
            root.slopes[(H * l + k) * n + i] = b[k];
        if (l == 0)
            break;
        at -= H * (H + 1);
        unit -= H + 1;
        for (int k = 0; k < H; k++)
        {
            float s = 0.0;
            for (int r = 0; r < H; r++)
                s += w[at + r * (H + 1) + k] * b[r];
            a[k] = root.inputs[(unit + k) * n + i] > 0.0 ? s : 0.0;
        }
        for (int k = 0; k < H; k++)
            b[k] = a[k];
    }
}

[ForceInline]
void step<let I : int, let H : int, let L : int>(uint p)
{
    uint first = H * (I + 1), mid = H * (H + 1);
    if (p >= first + (L - 1) * mid + 4 * (H + 1))
        return;
    uint in, out;
    if (p < first)
    {
        in = p % (I + 1);
        out = p / (I + 1);
    }
    else
    {
        uint l = min((p - first) / mid, uint(L - 1));
        uint q = p - first - l * mid;
        in = (I + 1) + l * (H + 1) + q % (H + 1);
        out = H * (l + 1) + q / (H + 1);
    }
    uint n = root.count;
    float* a = root.inputs + in * n;
    float* d = root.slopes + out * n;
    float g = 0.0;
    for (uint i = 0; i < n; i++)
        g += a[i] * d[i];
    float m = lerp(g, root.moments[2 * p], 0.9);
    float v = lerp(g * g, root.moments[2 * p + 1], 0.999);
    root.moments[2 * p] = m;
    root.moments[2 * p + 1] = v;
    float t = float(root.step);
    float scale = sqrt(1.0 - pow(0.999, t)) / (1.0 - pow(0.9, t));
    root.weights[p] -= root.rate * scale * m / (sqrt(v) + 1e-10);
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

// The network in float math.
[ForceInline]
void plain<let I : int, T : ITarget<I>, let H : int, let L : int>(uint2 p)
{
    if (any(p >= uint2(root.width, root.height)))
        return;
    T.Raw raw = T.draw(draw_of(p));
    float x[I];
    T.features(raw, x);
    float a[H];
    float b[H];
    float* w = root.weights;
    for (int r = 0; r < H; r++)
    {
        float s = w[r * (I + 1) + I];
        for (int k = 0; k < I; k++)
            s += w[r * (I + 1) + k] * x[k];
        a[r] = max(s, 0.0);
    }
    w = w + H * (I + 1);
    for (int l = 1; l < L; l++)
    {
        for (int r = 0; r < H; r++)
        {
            float s = w[r * (H + 1) + H];
            for (int k = 0; k < H; k++)
                s += w[r * (H + 1) + k] * a[k];
            b[r] = max(s, 0.0);
        }
        for (int r = 0; r < H; r++)
            a[r] = b[r];
        w = w + H * (H + 1);
    }
    float3 o;
    for (int r = 0; r < 3; r++)
    {
        o[r] = w[r * (H + 1) + H];
        for (int k = 0; k < H; k++)
            o[r] += w[r * (H + 1) + k] * a[k];
    }
    root.out[p.y * root.width + p.x] = float4(T.decode(raw, o), 0.0);
}

// Half math on vectors: per four outputs, four `half4` columns per four inputs, then the bias.
[ForceInline]
half4* soft_layer<let M : int, let K : int>(half4 v[K], out half4 r[M], half4* m)
{
    [ForceUnroll]
    for (int i = 0; i < M; i++)
    {
        half4 s = m[i * (4 * K + 1) + 4 * K];
        [ForceUnroll]
        for (int k = 0; k < K; k++)
        {
            int at = i * (4 * K + 1) + 4 * k;
            s += m[at] * v[k].x;
            s += m[at + 1] * v[k].y;
            s += m[at + 2] * v[k].z;
            s += m[at + 3] * v[k].w;
        }
        r[i] = s;
    }
    return m + M * (4 * K + 1);
}

[ForceInline]
void soft<let I : int, T : ITarget<I>, let H : int, let L : int>(uint2 p)
{
    if (any(p >= uint2(root.width, root.height)))
        return;
    T.Raw raw = T.draw(draw_of(p));
    float x[I];
    T.features(raw, x);
    half4 u[I / 4];
    [ForceUnroll]
    for (int k = 0; k < I / 4; k++)
        u[k] = half4(half(x[4 * k]), half(x[4 * k + 1]), half(x[4 * k + 2]), half(x[4 * k + 3]));
    half4 v[H / 4];
    half4 t[H / 4];
    half4* m = soft_layer<H / 4, I / 4>(u, t, root.soft);
    [ForceUnroll]
    for (int l = 1; l < L; l++)
    {
        [ForceUnroll]
        for (int k = 0; k < H / 4; k++)
            v[k] = max(t[k], half4(0));
        m = soft_layer<H / 4, H / 4>(v, t, m);
    }
    [ForceUnroll]
    for (int k = 0; k < H / 4; k++)
        v[k] = max(t[k], half4(0));
    half4 o[1];
    soft_layer<1, H / 4>(v, o, m);
    root.out[p.y * root.width + p.x] = float4(T.decode(raw, float3(o[0].xyz)), 0.0);
}

#define EXACT(NAME, T, I)                                                                            \
    [shader("compute")]                                                                             \
    [numthreads(8, 4, 1)]                                                                           \
    void NAME##_exact(uint3 id: SV_DispatchThreadID)                                                \
    {                                                                                               \
        exact<I, T>(id.xy);                                                                         \
    }

#define FIT(NAME, T, I, H, L)                                                                        \
    [shader("compute")]                                                                             \
    [numthreads(32, 1, 1)]                                                                          \
    void NAME##_pass(uint3 id: SV_DispatchThreadID)                                                 \
    {                                                                                               \
        pass<I, T, H, L>(id.x);                                                                     \
    }                                                                                               \
    [shader("compute")]                                                                             \
    [numthreads(32, 1, 1)]                                                                          \
    void NAME##_step(uint3 id: SV_DispatchThreadID)                                                 \
    {                                                                                               \
        step<I, H, L>(id.x);                                                                        \
    }                                                                                               \
    [shader("compute")]                                                                             \
    [numthreads(8, 4, 1)]                                                                           \
    void NAME##_plain(uint3 id: SV_DispatchThreadID)                                                \
    {                                                                                               \
        plain<I, T, H, L>(id.xy);                                                                   \
    }                                                                                               \
    [shader("compute")]                                                                             \
    [numthreads(8, 4, 1)]                                                                           \
    void NAME##_soft(uint3 id: SV_DispatchThreadID)                                                 \
    {                                                                                               \
        soft<I, T, H, L>(id.xy);                                                                    \
    }

EXACT(energy, Energy, 4)
EXACT(film, Film, 16)
EXACT(walk_albedo, WalkAlbedo, 8)
EXACT(walk_share, WalkShare, 12)
EXACT(eval, Eval, 24)
EXACT(albedo, Albedo, 12)
FIT(energy_16x2, Energy, 4, 16, 2)
FIT(film_32x2, Film, 16, 32, 2)
FIT(film_64x2, Film, 16, 64, 2)
FIT(walk_albedo_32x2, WalkAlbedo, 8, 32, 2)
FIT(walk_share_32x2, WalkShare, 12, 32, 2)
FIT(walk_share_64x2, WalkShare, 12, 64, 2)
FIT(eval_64x2, Eval, 24, 64, 2)
FIT(eval_64x3, Eval, 24, 64, 3)
FIT(albedo_32x2, Albedo, 12, 32, 2)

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
