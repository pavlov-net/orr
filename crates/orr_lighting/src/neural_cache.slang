// The neural radiance cache: a small network over a hash grid of features, trained each frame on
// what the update paths gather, that answers with the light a surface sends toward a path, over its
// albedo. It takes the view and mirror directions and the roughness, so unlike the world cache it
// can answer at surfaces that scatter through narrow lobes.
//
// A point takes NEURAL_FEATURES features from each of NEURAL_LEVELS voxel sizes, one twice the last.
// Which voxel corner a level reads, and whether the finest level or the one above the coarsest fills
// its slot, is drawn at random in proportion to their weights, so a lookup reads one entry a level
// and its mean is the trilinear blend.
module neural_cache;

import orr_color.luminance;
import orr_shaders.abi;
import orr_shaders.coopvec;
import orr_shaders.features;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_scene.tables;
import orr_lighting.neural_tables;
import orr_lighting.world_cache;

// A surface the network answers for.
public struct NeuralQuery
{
    uint entry[NEURAL_LEVELS];
    float3 normal;
    float3 view;
    float3 albedo;
    float roughness;
    float specular;              // the specular share of the albedo
}

// The entries of render-space `p`, drawn from `u`.
public void neural_entries(NeuralCacheGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float4 u, out uint entry[NEURAL_LEVELS], bool incoming = false)
{
    float level = log2(max(nearest_focus(s, p, cache.focus) / c.lod_scale, 1.0));
    int finest = c.base_log2 + int(floor(level + u.w));
    [ForceUnroll]
    for (uint l = 0; l < NEURAL_LEVELS; l++)
    {
        int k = finest + int(l);
        uint slot = uint(k + 60) % NEURAL_LEVELS;
        float3 corner = frac(u.xyz + float(l) * float3(0.8191725, 0.6710436, 0.5497005));
        uint3 v = voxel_coordinates(s.origin_cell, p + corner * exp2(float(k)), k);
        entry[slot] = pcg(v.x ^ pcg(v.y ^ pcg(v.z ^ pcg(uint(k + 64) + (incoming ? 256 : 0))))) & c.entry_mask;
    }
}

public void neural_inputs(NeuralQuery q, out float4 x[NEURAL_INPUTS / 4 - NEURAL_LEVELS])
{
    float cosine = dot(q.normal, q.view);
    float3 mirror = 2.0 * cosine * q.normal - q.view;
    x[0] = float4(q.normal, q.roughness);
    x[1] = float4(q.specular * mirror, q.specular);
    x[2] = float4(q.specular * q.view, q.specular * cosine);
    x[3] = float4(q.albedo, 1.0);
}

[ForceInline]
void neural_layer<let I : int, let O : int>(half4* w, half4 x[I], out half4 y[O])
{
    [ForceUnroll]
    for (int o = 0; o < O; o++)
    {
        half4 sum = half4(0.0h);
        [ForceUnroll]
        for (int i = 0; i < I; i++)
        {
            int at = (o * I + i) * 4;
            sum += w[at] * x[i].x;
            sum += w[at + 1] * x[i].y;
            sum += w[at + 2] * x[i].z;
            sum += w[at + 3] * x[i].w;
        }
        y[o] = sum;
    }
}

// The light surface `q` sends along `q.view`, nits, over its albedo.
public float3 neural_light(NeuralCacheGpu* c, NeuralQuery q)
{
    static const int I = int(NEURAL_INPUTS) / 4;
    static const int W = int(NEURAL_WIDTH) / 4;
    half4 x[I];
    [ForceUnroll]
    for (uint l = 0; l < NEURAL_LEVELS; l++)
        x[l] = c.features[q.entry[l]];
    float4 rest[NEURAL_INPUTS / 4 - NEURAL_LEVELS];
    neural_inputs(q, rest);
    [ForceUnroll]
    for (uint i = 0; i < NEURAL_INPUTS / 4 - NEURAL_LEVELS; i++)
        x[NEURAL_LEVELS + i] = half4(rest[i]);
    float3 found;
    if (COOPERATIVE_VECTORS)
    {
        uint64_t m = c.fast;
        uint at[3] = c.matrices;
        Vector<4 * I> u;
        [ForceUnroll]
        for (int i = 0; i < 4 * I; i++)
            u[i] = x[i >> 2][i & 3];
        Vector<4 * W> zero = Vector<4 * W>(0.0h);
        Vector<4 * W> v = max(matmul<4 * W, 4 * I>(u, m, at[0], Weights.F16), zero);
        v = max(matmul<4 * W, 4 * W>(v, m, at[1], Weights.F16), zero);
        Vector<4> y = matmul<4, 4 * W>(v, m, at[2], Weights.F16);
        found = float3(y[0], y[1], y[2]);
    }
    else
    {
        half4 a[W];
        half4 b[W];
        half4 y[1];
        neural_layer<I, W>(c.weights, x, a);
        [ForceUnroll]
        for (int i = 0; i < W; i++)
            a[i] = max(a[i], half4(0.0h));
        neural_layer<W, W>(c.weights + NEURAL_AT_1, a, b);
        [ForceUnroll]
        for (int i = 0; i < W; i++)
            b[i] = max(b[i], half4(0.0h));
        neural_layer<W, 1>(c.weights + NEURAL_AT_2, b, y);
        found = float3(y[0].xyz);
    }
    float3 light = neural_output(c.mode, found);
    return select(isfinite(light), light, float3(0.0)) / c.state.scale;
}

public float3 neural_output(uint mode, float3 y)
{
    return (mode & NEURAL_LOG) != 0 ? exp(min(y, 11.0)) : max(y, 0.0);
}

// Whether a path that may end at a surface ends in the network rather than the world cache, which
// `broad` says takes it.
public bool neural_answers(WorldCacheGpu* cache, bool update, bool broad, float roughness)
{
    NeuralCacheGpu* c = cache.neural;
    if (c == nullptr)
        return false;
    uint mode = c.mode;
    if (update && (mode & NEURAL_UPDATES) == 0)
        return false;
    return broad ? (mode & NEURAL_BROAD) != 0 : (mode & NEURAL_NARROW) != 0 && roughness >= c.smoothest;
}

public float neural_specular_share(float3 specular, float3 all)
{
    return saturate(luminance_rec2020(specular) / max(luminance_rec2020(all), 1e-6));
}

// Keeps a vertex for training with the frame's chance, by draw `u`: its slot, or 0xffffffff.
public uint neural_keep(WorldCacheGpu* cache, SceneRoot* s, float3 p, uint normal, uint view, uint albedo, uint lobe, uint seed)
{
    NeuralCacheGpu* c = cache.neural;
    if (c == nullptr || (c.mode & (NEURAL_NARROW | NEURAL_BROAD | NEURAL_UPDATES)) == 0)
        return 0xffffffff;
    return neural_offer(c, cache, s, p, normal, view, albedo, lobe, seed, false);
}

uint neural_offer(NeuralCacheGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, uint normal, uint view, uint albedo, uint lobe, uint seed, bool incoming)
{
    InterlockedAdd(c.state.offered, 1);
    uint3 h = pcg3d(uint3(seed, normal, view));
    if (unit_float(h.x) >= c.state.accept)
        return 0xffffffff;
    uint slot;
    InterlockedAdd(c.state.taken, 1, slot);
    if (slot >= c.capacity)
        return 0xffffffff;
    uint3 g = pcg3d(h);
    NeuralSample sample = {};
    neural_entries(c, cache, s, p, float4(unit_float(h.y), unit_float(h.z), unit_float(g.x), unit_float(g.y)), sample.entry, incoming);
    sample.view = view;
    sample.normal = normal;
    sample.albedo = albedo;
    sample.lobe = lobe;
    c.samples[slot] = sample;
    return slot;
}

public void neural_teach(WorldCacheGpu* cache, uint slot, float3 light)
{
    if (slot == 0xffffffff)
        return;
    NeuralSample* s = cache.neural.samples + slot;
    if (!all(isfinite(light)))
        return;
    s.light = light;
    s.set = 1;
}

public bool neural_bounces(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & NEURAL_BOUNCE) != 0;
}

// The light a diffuse lobe's ray brings the surface at `p` on average, nits.
public float3 neural_incoming(WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 normal, float4 u)
{
    NeuralQuery q;
    neural_entries(cache.neural, cache, s, p, u, q.entry, true);
    q.normal = normal;
    q.view = float3(0.0);
    q.albedo = float3(1.0);
    q.roughness = NEURAL_INCOMING;
    q.specular = 0.0;
    return neural_light(cache.neural, q);
}

// Whether `pixel`'s bounce is its block's to train on, and the block's word.
bool neural_bounce_block(uint2 pixel, uint frame, out uint at)
{
    uint2 block = pixel / NEURAL_BOUNCE_BLOCK;
    at = block.y * NEURAL_BOUNCE_COLUMNS + block.x;
    uint h = pcg3d(uint3(block, frame)).x;
    return all(pixel % NEURAL_BOUNCE_BLOCK == uint2(h >> 30, (h >> 28) & 3)) && all(block < NEURAL_BOUNCE_COLUMNS);
}

// Leaves a view's first vertex for training, whose diffuse lobe's ray goes on at `throughput`.
public void neural_bounce_start(WorldCacheGpu* cache, SceneRoot* s, uint2 pixel, uint frame, float3 p, float3 normal, float3 throughput)
{
    uint at;
    if (!neural_bounce_block(pixel, frame, at) || any(throughput < 1e-4))
        return;
    NeuralCacheGpu* c = cache.neural;
    uint slot = neural_offer(c, cache, s, p, oct_encode_snorm16(normal), 0, pack_rgb9e5(float3(1.0)), pack_half2x16(float2(NEURAL_INCOMING, 0.0)), pcg3d(uint3(pixel, frame)).z, true);
    if (slot == 0xffffffff)
        return;
    c.samples[slot].light = throughput;
    c.bounces[at] = slot + 1;
}

// `pixel`'s path ended with `gathered` past its first vertex's own light.
public void neural_bounce_end(WorldCacheGpu* cache, uint2 pixel, uint frame, float3 gathered)
{
    uint at;
    if (!neural_bounce_block(pixel, frame, at))
        return;
    NeuralCacheGpu* c = cache.neural;
    uint kept;
    InterlockedExchange(c.bounces[at], 0u, kept);
    if (kept != 0 && kept <= c.capacity)
        neural_teach(cache, kept - 1, max(gathered, 0.0) / c.samples[kept - 1].light);
}
