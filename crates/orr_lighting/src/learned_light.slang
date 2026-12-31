// Light at a view's first surfaces from a small network that learns while the view renders
// (`ViewLighting::learned_light`). One pixel of each block of LEARNED_BLOCK on a side runs its whole
// path (`full_at`). The others' paths end past the shadow rays of their first surface, and
// `path/first_surfaces.slang` adds what the network answers for the light those leave out: all that
// the whole paths gather past the same rays, which teach it (`learned_light/train.slang`).
//
// The network is asked for that light over the surface's albedo, by the surface's place, normal,
// roughness and mirror direction. Its place goes in as features of a hash grid: LEARNED_LEVELS voxel
// sizes, each twice the last, of 4 learned numbers a voxel corner. Which corner a level reads, and
// whether the finest level or the one past the coarsest fills its slot, is drawn at random in
// proportion to their weights, so a lookup reads one entry a level and its mean is the trilinear
// blend.
module learned_light;

import orr_color.luminance;
import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.packing;
import orr_shaders.random;
import orr_scene.tables;
import orr_lighting.nn;
import orr_lighting.nn.learn;
import orr_lighting.world_cache;

/// Pixels per side of the blocks that run one whole path each, a power of two.
[Host] public static const uint LEARNED_BLOCK = 4;

// The network.
public static const uint LEARNED_LEVELS = 6;
/// Its inputs: 4 features a level, then `learned_inputs`' 12.
[Host] public static const uint LEARNED_INPUTS = 4 * LEARNED_LEVELS + 12;
[Host] public static const uint LEARNED_WIDTH = 32;
/// Its hidden layers.
[Host] public static const uint LEARNED_LAYERS = 2;
/// Its outputs (`learned_blend`).
[Host] public static const uint LEARNED_OUTPUTS = 8;

/// Entries of the hash grid, a power of two.
[Host] public static const uint LEARNED_ENTRIES = 1 << 20;
// The finest voxels' edge, 2^LEARNED_FINEST m, up to LEARNED_NEAR m from the eye; it grows in
// proportion to the distance past that.
static const int LEARNED_FINEST = -5;
static const float LEARNED_NEAR = 3.75;

/// The most samples a step takes, and frames keep of it for its count to wander.
[Host] public static const uint LEARNED_BATCH = 16384;
/// Entries a step's samples read at most.
[Host] public static const uint LEARNED_READS = LEARNED_BATCH * LEARNED_LEVELS;

/// Pixels per side of the tiles that whole paths correct the answers by (`LearnedTile`).
[Host] public static const uint LEARNED_TILE = 16;

// `LearnedLightGpu.flags`.
/// The network started a moment ago: every pixel's path runs whole, and one of each block teaches.
[Host] public static const uint LEARNED_WARMS = 1 << 0;
/// The lights changed a moment ago.
[Host] public static const uint LEARNED_BUSY = 1 << 1;

/// A pixel's first surface and the light its path left to the network, in nits.
public struct LearnedSurface
{
    float3 position;     ///< in render space
    uint normal;         ///< its shading normal, as `oct_encode_snorm16`
    // The light that settles at the surface: its emission, the light its shadow rays bring and what
    // the next ray finds of an emitter those rays are drawn toward. Once the path ended, what it
    // gathered past that.
    float3 light;
    uint view;           ///< the direction to the eye, as `normal`
    uint through;        ///< what of the light it sends reaches the eye, RGB9E5
    uint diffuse;        ///< the albedo of all lobes but the specular ones, RGB9E5
    // The specular lobes' albedo, RGB9E5; with LEARNED_SHINES what of the path's light past the
    // surface came by the others.
    uint specular;
    uint state;          ///< its roughness as a half, and above it LEARNED_* bits
}

// `LearnedSurface.state`; 0 for no surface.
/// The network answers for the surface.
public static const uint LEARNED_KEPT = 1 << 16;
/// `light` holds what settles there.
public static const uint LEARNED_SETTLED = 1 << 17;
/// The path ran whole, and `light` holds what it gathered past that.
public static const uint LEARNED_LIT = 1 << 18;
/// The path traces the surface's reflections, and the network answers for its other lobes alone.
public static const uint LEARNED_SHINES = 1 << 19;

// The roughness below which a surface's reflections are traced (LEARNED_SHINES).
public static const float LEARNED_SMOOTH = 0.3;

/// What a whole path teaches: the light its first surface sent past what settles there, in nits over
/// its albedo.
public struct LearnedSample
{
    uint entry[LEARNED_LEVELS];
    uint normal;
    uint view;
    float3 light;
    uint albedo;         ///< RGB9E5
    uint lobes;          ///< halves of the roughness and of the specular lobes' share of the albedo
    uint reserved;       ///< zero
}

/// Sums over the whole paths of a tile, each over its surface's albedo: the luminances the path found
/// and the network answered, the square of their difference, and 1. `now`
/// adds up the frame's, `late` those of the last few and `slow` those of many.
public struct LearnedTile
{
    float4 now;
    float4 late;
    float4 slow;
}

public struct LearnedState
{
    // `LearnedTile`'s sums over all of a view's whole paths, in nits, after a change of the lights.
    float4 whole;
    // Of the samples since `scale` was last weighed: the logarithms of the luminances above 0, their
    // count, and that of all.
    float log_sum;
    float log_count;
    float log_seen;
    uint offered;        ///< the frame's samples, before and after the draw of `accept`
    uint taken;
    float accept;        ///< the share of the samples that is kept
    float scale;         ///< the network's units over nits
    uint jumped;         ///< whether the frame moved the answers to other light at once
    uint batch;          ///< samples of a step
    uint step;           ///< steps taken that had any
    float sky;           ///< the scene's `global_light`
    uint touched;        ///< entries the step's samples read
}

/// What a view's paths and the passes after them read and write of its learned light.
public struct LearnedLightGpu
{
    SceneRoot* scene;
    NetGpu* net;
    NetLearnGpu* learner;
    LearnedSurface* surfaces;    ///< a pixel at the G-buffer's extent, and more up to whole tiles
    LearnedTile* tiles;          ///< `columns` a row
    LearnedState* state;
    LearnedSample* samples;      ///< `learned_capacity`
    half4* features;             ///< an entry's, as lookups read them: running means
    float4* trained;             ///< LEARNED_ENTRIES of each part of an entry (`train.slang`)
    uint* stamps;                ///< the last step each entry was read in, then how many it was
    uint* list;                  ///< the entries the step's samples read
    uint columns;
    uint rows;
    uint steps;                  ///< the frame's
    uint flags;                  ///< LEARNED_*
}

// The samples a frame keeps: more than its steps take, since the count wanders.
public uint learned_capacity(LearnedLightGpu* c)
{
    return c.steps * LEARNED_BATCH / 4 * 5;
}

public bool learned_warms(LearnedLightGpu* c)
{
    return (c.flags & LEARNED_WARMS) != 0;
}

// The surface of a pixel as the network takes it.
public struct LearnedQuery
{
    float3 normal;
    float3 view;
    float3 albedo;
    float roughness;
    float specular;      // the specular lobes' share of the albedo
}

// The entries of render-space `p`, `far` m from the eye, drawn from `u`.
void learned_entries(SceneRoot* s, float3 p, float far, float4 u, out uint entry[LEARNED_LEVELS])
{
    int finest = LEARNED_FINEST + int(floor(log2(max(far / LEARNED_NEAR, 1.0)) + u.w));
    [ForceUnroll]
    for (uint l = 0; l < LEARNED_LEVELS; l++)
    {
        int k = finest + int(l);
        // Each size keeps its inputs of the network as the finest level moves on.
        uint slot = uint(k + 60) % LEARNED_LEVELS;
        float3 corner = frac(u.xyz + float(l) * float3(0.8191725, 0.6710436, 0.5497005));
        float3 t;
        uint3 v = cache_voxel(s.origin_cell, p + corner * exp2(float(k)), k, t);
        entry[slot] = pcg(v.x ^ pcg(v.y ^ pcg(v.z ^ pcg(uint(k + 64))))) & (LEARNED_ENTRIES - 1);
    }
}

// The network's inputs at `q`, whose entries in the hash grid hold `features`.
public void learned_inputs(LearnedQuery q, float4 features[LEARNED_LEVELS], out half x[LEARNED_INPUTS])
{
    float cosine = dot(q.normal, q.view);
    float4 rest[3];
    rest[0] = float4(q.normal, q.roughness);
    rest[1] = float4(2.0 * cosine * q.normal - q.view, cosine);
    rest[2] = float4(q.albedo, q.specular);
    [ForceUnroll]
    for (uint i = 0; i < LEARNED_INPUTS; i++)
        x[i] = half(i < 4 * LEARNED_LEVELS ? features[i >> 2][i & 3] : rest[(i >> 2) - LEARNED_LEVELS][i & 3]);
}

// The light the network's outputs `y` stand for: that of the diffuse lobes, then that of the specular
// ones, which have the share `specular` of the albedo. That share alone climbs steeply toward grazing
// angles, where a network that had to learn it would blur it.
public float3 learned_blend(float y[LEARNED_OUTPUTS], float specular)
{
    return lerp(float3(y[0], y[1], y[2]), float3(y[4], y[5], y[6]), specular);
}

float learned_specular_share(float3 specular, float3 albedo)
{
    return saturate(luminance_rec2020(specular) / max(luminance_rec2020(albedo), 1e-6));
}

LearnedTile* learned_tile(LearnedLightGpu* c, int2 tile)
{
    uint2 at = uint2(clamp(tile, int2(0), int2(int(c.columns), int(c.rows)) - 1));
    return c.tiles + at.y * c.columns + at.x;
}

// Tells the tile of `pixel` that its whole path took `light` where the network answers `answer`, both
// luminances in nits, for a surface that reflects the share `albedo` of its light to the eye.
public void learned_weigh(LearnedLightGpu* c, uint2 pixel, float light, float answer, float albedo)
{
    // Surfaces of light and dark colors count alike. The answer itself can't weigh them: it is drawn at
    // random from the voxels around, and the mean of ratios to it lies above the ratio of the means.
    float even = 1.0 / max(albedo, 1e-4);
    float apart = (light - answer) * (light - answer);
    float* now = (float*)learned_tile(c, int2(pixel / LEARNED_TILE));
    atomic_add_f32(now, light * even);
    atomic_add_f32(now + 1, answer * even);
    atomic_add_f32(now + 2, apart * even * even);
    atomic_add_f32(now + 3, 1.0);
    if ((c.flags & LEARNED_BUSY) != 0)
    {
        float* whole = (float*)c.state;
        atomic_add_f32(whole, light);
        atomic_add_f32(whole + 1, answer);
        atomic_add_f32(whole + 2, apart);
        atomic_add_f32(whole + 3, 1.0);
    }
}

// `gain` moved toward how much more light the whole paths of `sum` (as `LearnedTile`) found than the
// answers, less `sure` deviations of their noise.
float gain_toward(float gain, float4 sum, float sure, float noisiest)
{
    float answers = max(sum.y, 1e-30);
    float variance = sum.z / (answers * answers);
    float apart = sum.x / answers - gain;
    return gain + apart * max(1.0 - sure * sure * variance / max(apart * apart, 1e-30), 0.0) * min(noisiest / max(variance, 1e-30), 1.0);
}

// What the answers at `pixel` are multiplied by, for the whole paths around it to find as much light: by
// those of many frames, and by those of the last few as far as they surely differ, after a change.
public float learned_gain(LearnedLightGpu* c, uint2 pixel)
{
    float2 at = (float2(pixel) + 0.5) / float(LEARNED_TILE) - 0.5;
    int2 corner = int2(floor(at));
    float2 f = at - float2(corner);
    float4 slow = float4(0.0);
    float4 late = float4(0.0);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        int2 o = int2(i & 1, i >> 1);
        float w = (o.x != 0 ? f.x : 1.0 - f.x) * (o.y != 0 ? f.y : 1.0 - f.y);
        LearnedTile* t = learned_tile(c, corner + o);
        slow += w * t.slow;
        late += w * t.late;
    }
    if (late.w < 4.0)
        return 1.0;
    float gain = gain_toward(1.0, slow, 1.5, 1e30);
    return clamp(gain_toward(gain, late, 3.0, 0.05), 0.25, 4.0);
}

/// The albedo that the network's light at `hit` is over.
public float3 learned_albedo(LearnedSurface hit)
{
    return unpack_rgb9e5(hit.diffuse) + ((hit.state & LEARNED_SHINES) != 0 ? float3(0.0) : unpack_rgb9e5(hit.specular));
}

// What the network answers for the first surface `hit` of `pixel` in `frame`, `far` m from the eye: the
// light the surface sends to the eye past what settles there, in nits. Where `teaches`, it learns that
// the surface sent `light`. Every lane of a SIMD-group calls it, or none (`net_eval`).
public float3 learned_answer(LearnedLightGpu* c, SceneRoot* s, LearnedSurface hit, float far, uint2 pixel, uint frame, bool teaches, float3 light)
{
    bool shines = (hit.state & LEARNED_SHINES) != 0;
    float3 albedo = learned_albedo(hit);
    LearnedQuery q;
    q.normal = oct_decode_snorm16(hit.normal);
    q.view = oct_decode_snorm16(hit.view);
    q.albedo = albedo;
    q.roughness = shines ? 1.0 : unpack_half(hit.state & 0xffff);
    q.specular = shines ? 0.0 : learned_specular_share(unpack_rgb9e5(hit.specular), albedo);
    uint4 h = pcg4d(uint4(pixel, frame, 0x51F15E));
    uint entry[LEARNED_LEVELS];
    learned_entries(s, hit.position, far, unit_floats(h), entry);
    if (teaches)
    {
        // Another corner of its voxels than the answer's, so that no pixel is asked what it taught.
        h = pcg4d(h);
        InterlockedAdd(c.state.offered, 1);
        uint slot = 0xffffffff;
        if (pcg_float(h.x ^ h.w) < c.state.accept)
            InterlockedAdd(c.state.taken, 1, slot);
        if (slot < learned_capacity(c))
        {
            LearnedSample sample;
            learned_entries(s, hit.position, far, unit_floats(h), sample.entry);
            sample.normal = hit.normal;
            sample.view = hit.view;
            sample.light = select(albedo > 1e-4, light / max(albedo, 1e-4), 0.0);
            sample.albedo = pack_rgb9e5(albedo);
            sample.lobes = pack_half2x16(float2(q.roughness, q.specular));
            sample.reserved = 0;
            c.samples[slot] = sample;
        }
    }
    float4 features[LEARNED_LEVELS];
    [ForceUnroll]
    for (uint l = 0; l < LEARNED_LEVELS; l++)
        features[l] = float4(c.features[entry[l]]);
    half x[LEARNED_INPUTS];
    learned_inputs(q, features, x);
    half y[LEARNED_OUTPUTS];
    net_eval<int(LEARNED_INPUTS), int(LEARNED_WIDTH), int(LEARNED_LAYERS), int(LEARNED_OUTPUTS)>(c.net, x, y);
    float o[LEARNED_OUTPUTS];
    [ForceUnroll]
    for (uint k = 0; k < LEARNED_OUTPUTS; k++)
        o[k] = float(y[k]);
    float3 answer = max(learned_blend(o, q.specular), 0.0) / c.state.scale;
    return albedo * select(isfinite(answer), answer, float3(0.0));
}
