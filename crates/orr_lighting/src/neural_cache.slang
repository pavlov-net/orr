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
import orr_shaders.atomic;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.pipeline;
import orr_shaders.random;
import orr_scene.tables;
import orr_lighting.bsdf;
import orr_lighting.neural_tables;
import orr_lighting.nn;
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
    uint2 fix;                   // cells of its correction; past FIX_CELLS for none
}

// The entries of render-space `p`, drawn from `u`.
public void neural_entries(NeuralCacheGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float4 u, out uint entry[NEURAL_LEVELS], uint kind = 0)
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
        entry[slot] = pcg(v.x ^ pcg(v.y ^ pcg(v.z ^ pcg(uint(k + 64) + 256 * kind)))) & c.entry_mask;
    }
}

// The cells of the correction at `p`, by the `u` its entries are drawn from.
public uint2 neural_fix_cells(NeuralCacheGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 normal, float4 u, uint kind = 0)
{
    if (c.fix_need <= 0.0)
        return uint2(0xffffffff);
    float level = log2(max(nearest_focus(s, p, cache.focus) / c.lod_scale, 1.0));
    int finest = c.base_log2 + int(floor(level + u.w));
    uint side = normal_side(normal) + 4096 * kind;
    return uint2(fix_cell(s, p, u.xyz, finest + FIX_FINE, side), fix_cell(s, p, u.xyz, finest + FIX_COARSE, side));
}

uint normal_side(float3 normal)
{
    float3 a = abs(normal);
    uint axis = a.x > max(a.y, a.z) ? 0 : a.y > a.z ? 1 : 2;
    return 2 * axis + (normal[axis] < 0.0 ? 1 : 0);
}

uint fix_cell(SceneRoot* s, float3 p, float3 u, int k, uint side)
{
    uint3 v = voxel_coordinates(s.origin_cell, p + (u - 0.5) * exp2(float(k)), k);
    return pcg(v.x ^ pcg(v.y ^ pcg(v.z ^ pcg(8 * uint(k + 64) + side)))) % FIX_CELLS;
}

public void neural_inputs(NeuralQuery q, out float4 x[NEURAL_INPUTS / 4 - NEURAL_LEVELS])
{
    float cosine = dot(q.normal, q.view);
    float3 mirror = 2.0 * cosine * q.normal - q.view;
    x[0] = float4(q.normal, q.roughness);
    x[1] = float4(q.specular * mirror, q.specular);
    x[2] = float4(q.specular * q.view, q.specular * cosine);
    x[3] = float4(q.albedo, 1.0);
    if (q.roughness == NEURAL_TOWARD)
    {
        x[1] = float4(0.0);
        x[2] = float4(q.view, cosine);
    }
}

// The network's inputs at `q`, in mode `mode`.
public void neural_vector(uint mode, NeuralQuery q, float4 features[NEURAL_LEVELS], out half x[NEURAL_INPUTS])
{
    if ((mode & NEURAL_RAW) != 0 && q.roughness >= 0.0)
    {
        q.roughness = 0.0;
        q.specular = 1.0;
        q.albedo = float3(0.0);
    }
    float4 rest[NEURAL_INPUTS / 4 - NEURAL_LEVELS];
    neural_inputs(q, rest);
    [ForceUnroll]
    for (uint i = 0; i < NEURAL_INPUTS; i++)
        x[i] = half(i < 4 * NEURAL_LEVELS ? features[i >> 2][i & 3] : rest[(i >> 2) - NEURAL_LEVELS][i & 3]);
}

// The light surface `q` sends along `q.view` over its albedo, times `NeuralState.scale`, for a ray
// tracing `stage` or a compute kernel. In ray tracing stages NVIDIA's driver reads through bad
// addresses where cooperative vectors evaluate it.
[ForceInline]
public float3 neural_answer(NeuralCacheGpu* c, NeuralQuery q, constexpr bool stage)
{
    float4 features[NEURAL_LEVELS];
    [ForceUnroll]
    for (uint l = 0; l < NEURAL_LEVELS; l++)
        features[l] = float4(c.features[q.entry[l]]);
    half x[NEURAL_INPUTS];
    half y[NEURAL_OUTPUTS];
    neural_vector(c.mode, q, features, x);
    if (stage)
        net_eval_plain<int(NEURAL_INPUTS), int(NEURAL_WIDTH), int(NEURAL_LAYERS), int(NEURAL_OUTPUTS)>(c.net, x, y);
    else
        net_eval<int(NEURAL_INPUTS), int(NEURAL_WIDTH), int(NEURAL_LAYERS), int(NEURAL_OUTPUTS)>(c.net, x, y);
    float3 light = max(float3(y[0], y[1], y[2]), 0.0);
    return select(isfinite(light), light, float3(0.0));
}

// The light surface `q` sends along `q.view`, nits, over its albedo but under NEURAL_RAW.
public float3 neural_light(NeuralCacheGpu* c, NeuralQuery q)
{
    return neural_light_by(c, q, true);
}

// That, for a ray tracing `stage` or a compute kernel.
[ForceInline]
float3 neural_light_by(NeuralCacheGpu* c, NeuralQuery q, constexpr bool stage)
{
    float3 light = neural_answer(c, q, stage) / c.state.scale;
    if (q.fix.x < FIX_CELLS)
    {
        half4 fix = c.fixes[q.fix.x];
        if (fix.w == 0.0h)
            fix = c.fixes[q.fix.y];
        if (fix.w != 0.0h)
            light *= float3(fix.xyz);
    }
    return light;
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

// Whether the network only fills in for the world cache's cells.
public bool neural_fills(NeuralCacheGpu* c)
{
    return (c.mode & NEURAL_FILL) != 0;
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
    return neural_offer(c, cache, s, p, normal, view, albedo, lobe, seed, 0);
}

uint neural_offer(NeuralCacheGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, uint normal, uint view, uint albedo, uint lobe, uint seed, uint kind)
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
    float4 u = float4(unit_float(h.y), unit_float(h.z), unit_float(g.x), unit_float(g.y));
    neural_entries(c, cache, s, p, u, sample.entry, kind);
    sample.fix = kind == 0 || kind == 3 ? neural_fix_cells(c, cache, s, p, oct_decode_snorm16(normal), u, kind) : uint2(0xffffffff);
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

FirstTile* neural_first_tile(NeuralCacheGpu* c, int2 tile)
{
    uint2 at = uint2(clamp(tile, int2(0), int2(FIRST_TILE_COLUMNS, FIRST_TILE_ROWS) - 1));
    return c.first_tiles + at.y * FIRST_TILE_COLUMNS + at.x;
}

// Tells the tile of `pixel` that its whole path took `light` where the network answers `answer`, both
// luminances.
public void neural_first_weigh(WorldCacheGpu* cache, uint2 pixel, float light, float answer)
{
    if (!isfinite(light) || cache.neural.first_sure <= 0.0)
        return;
    float* at = (float*)neural_first_tile(cache.neural, int2(pixel / FIRST_TILE));
    // Bright and dark surfaces of a tile count alike.
    float even = 1.0 / max(answer, 1e-3 / cache.neural.state.scale);
    atomic_add_f32(at, light * even);
    atomic_add_f32(at + 1, answer * even);
    atomic_add_f32(at + 2, (light - answer) * (light - answer) * even * even);
    atomic_add_f32(at + 3, 1.0);
}

// `gain` moved toward how much more light the whole paths of `sum` (as `FirstTile`) found than the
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
public float neural_first_gain(WorldCacheGpu* cache, uint2 pixel)
{
    NeuralCacheGpu* c = cache.neural;
    if (c.first_sure <= 0.0)
        return 1.0;
    float2 at = (float2(pixel) + 0.5) / float(FIRST_TILE) - 0.5;
    int2 corner = int2(floor(at));
    float2 f = at - float2(corner);
    float4 slow = float4(0.0);
    float4 late = float4(0.0);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        int2 o = int2(i & 1, i >> 1);
        float w = (o.x != 0 ? f.x : 1.0 - f.x) * (o.y != 0 ? f.y : 1.0 - f.y);
        FirstTile* t = neural_first_tile(c, corner + o);
        slow += w * t.slow;
        late += w * t.late;
    }
    if (late.w < 4.0)
        return 1.0;
    float gain = gain_toward(1.0, slow, 0.75 * c.first_sure, 1e30);
    return clamp(gain_toward(gain, late, 1.5 * c.first_sure, 0.05), 0.25, 4.0);
}

// The share of its surroundings' light that the first surface `hit` of `pixel` gets where it lies under the
// surface that the pixels on both its sides share, `width` m a pixel there: engravings and seams are
// narrower than the voxels of the network's features. A room's corner has another surface on each side.
public float neural_first_open(WorldCacheGpu* cache, FirstHit hit, uint2 pixel, uint2 extent, float width)
{
    NeuralCacheGpu* c = cache.neural;
    if (c.first_groove <= 0.0)
        return 1.0;
    int away = max(int(extent.y / GROOVE_ROWS), 2);
    float under = 0.0;
    float met = 0.0;
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        int2 step = away * (i < 2 ? int2(1 - i, i) : int2(1, 2 * i - 5));
        int2 a = int2(pixel) + step;
        int2 b = int2(pixel) - step;
        if (any(min(a, b) < 0) || any(max(a, b) >= int2(extent)))
            continue;
        FirstHit* one = c.first_hits + a.y * extent.x + a.x;
        FirstHit* other = c.first_hits + b.y * extent.x + b.x;
        if (one.frame != hit.frame || other.frame != hit.frame || ((one.kind ^ hit.kind) & 0xff) != 0 || ((other.kind ^ hit.kind) & 0xff) != 0)
            continue;
        float3 facing = oct_decode_snorm16(one.geometric);
        float3 turned = oct_decode_snorm16(other.geometric);
        float3 apart = one.position - other.position;
        float3 normal = normalize(facing + turned + 1e-6);
        float rise = dot(apart, normal);
        float depth = dot(0.5 * (one.position + other.position) - hit.position, normal);
        if (dot(facing, turned) < 0.95 || rise * rise > 0.0225 * dot(apart, apart) || depth > float(away) * width)
            continue;
        under += max(depth, 0.0);
        met += 1.0;
    }
    return 1.0 - c.first_groove * saturate(under / (max(met, 1.0) * GROOVE_DEPTH * width));
}

// What the network answers for the first surface `hit`, over `through`, where it gets `open` of the light
// around it; with `teaches`, it learns that the surface sent `light` over the same. By draws `seed`.
public float3 neural_first_light(WorldCacheGpu* cache, SceneRoot* s, FirstHit hit, float open, uint seed, bool teaches, float3 light)
{
    NeuralCacheGpu* c = cache.neural;
    float3 specular = unpack_rgb9e5(hit.specular);
    float3 albedo = unpack_rgb9e5(hit.diffuse) + specular;
    float2 lobe = float2(unpack_half(hit.roughness & 0xffff), neural_specular_share(specular, albedo));
    if (teaches)
    {
        float3 sent = select(albedo > 1e-4, light / (open * max(albedo, 1e-4)), 0.0);
        neural_teach(cache, neural_offer(c, cache, s, hit.position, hit.normal, hit.view, pack_rgb9e5(albedo), pack_half2x16(lobe), seed, 0), sent);
    }
    uint4 h = pcg4d(uint4(seed, hit.normal, hit.view, 0x51F15E));
    float4 u = float4(unit_float(h.x), unit_float(h.y), unit_float(h.z), unit_float(h.w));
    NeuralQuery q;
    neural_entries(c, cache, s, hit.position, u, q.entry);
    q.normal = oct_decode_snorm16(hit.normal);
    q.fix = neural_fix_cells(c, cache, s, hit.position, q.normal, u);
    q.view = oct_decode_snorm16(hit.view);
    q.albedo = albedo;
    q.roughness = lobe.x;
    q.specular = lobe.y;
    return open * albedo * neural_light_by(c, q, false);
}

// Whether the network takes hits' light from their geometry alone.
public bool neural_raw(NeuralCacheGpu* c)
{
    return c != nullptr && (c.mode & NEURAL_RAW) != 0;
}

// The light of the hit at render-space `p`, whose geometric normal facing the ray is `normal`, along
// `view`, under NEURAL_RAW.
public float3 neural_hit_light(WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 normal, float3 view, float4 u)
{
    NeuralQuery q = {};
    neural_entries(cache.neural, cache, s, p, u, q.entry);
    q.fix = neural_fix_cells(cache.neural, cache, s, p, normal, u);
    q.normal = normal;
    q.view = view;
    return neural_light(cache.neural, q);
}

public bool neural_bounces(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & (NEURAL_BOUNCE | NEURAL_TABLE)) != 0;
}

public bool neural_learns_bounces(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & (NEURAL_BOUNCE | NEURAL_GUIDE | NEURAL_TABLE | NEURAL_GLOSS)) != 0;
}

// The cell that holds the voxel with hash `h` among the two at `at`, TABLE_NONE for none. `claim`: a
// bounce starts there, which keeps the voxel its cell, or takes one from a voxel long unused.
uint table_find(NeuralCacheGpu* c, uint at, uint h, bool claim)
{
    uint key = (h | 0x100) & ~0xffu;
    [ForceUnroll]
    for (uint i = 0; i < 2; i++)
    {
        uint held = c.keys[at + i];
        if ((held & ~0xffu) != key)
            continue;
        if (claim && held != (key | c.now))
        {
            uint old;
            InterlockedCompareExchange(c.keys[at + i], held, key | c.now, old);
        }
        return at + i;
    }
    if (!claim)
        return TABLE_NONE;
    [ForceUnroll]
    for (uint i = 0; i < 2; i++)
    {
        uint held = c.keys[at + i];
        if (held != 0 && ((c.now - held) & 0xff) <= TABLE_LIFE)
            continue;
        uint old;
        InterlockedCompareExchange(c.keys[at + i], held, key | c.now, old);
        if (old == held)
        {
            c.table[at + i] = float4(0.0);
            return at + i;
        }
        if ((old & ~0xffu) == key)
            return at + i;
    }
    return TABLE_NONE;
}

public bool neural_learns_diffuse(WorldCacheGpu* cache)
{
    return neural_bounces(cache) || neural_guides(cache);
}

// Whether the network answers for the rays of a view's first vertex along a lobe of `roughness`.
public bool neural_glosses(WorldCacheGpu* cache, float roughness)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & NEURAL_GLOSS) != 0 && roughness >= cache.neural.gloss;
}

// The light a reflection's ray brings the surface at `p` on average, nits.
public float3 neural_gloss_light(WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 normal, float3 view, float roughness, float4 u)
{
    NeuralQuery q;
    neural_entries(cache.neural, cache, s, p, u, q.entry, 3);
    q.fix = neural_fix_cells(cache.neural, cache, s, p, normal, u, 3);
    q.normal = normal;
    q.view = view;
    q.albedo = float3(1.0);
    q.roughness = roughness;
    q.specular = 1.0;
    return neural_light(cache.neural, q);
}

// Leaves a view's first vertex for training, whose reflection's ray goes on at `throughput`: whether
// it was taken.
public bool neural_gloss_start(WorldCacheGpu* cache, SceneRoot* s, uint2 pixel, uint frame, float3 p, float3 normal, float3 view, float roughness, float3 throughput, bool hidden, bool teaches)
{
    uint at;
    if (any(throughput < 1e-4) || (hidden && !teaches) || !neural_bounce_word(pixel, at))
        return false;
    NeuralCacheGpu* c = cache.neural;
    uint slot = neural_offer(c, cache, s, p, oct_encode_snorm16(normal), oct_encode_snorm16(view), pack_rgb9e5(float3(1.0)), pack_half2x16(float2(roughness, 1.0)), pcg3d(uint3(pixel, frame)).y, 3);
    if (slot == 0xffffffff)
        return false;
    c.samples[slot].light = throughput;
    uint old;
    InterlockedExchange(c.bounces[at], (hidden ? NEURAL_HIDDEN : 0) | (slot + 1), old);
    return true;
}

uint table_hash(SceneRoot* s, float3 p, int k, uint side)
{
    uint3 v = voxel_coordinates(s.origin_cell, p, k);
    return pcg(v.x ^ pcg(v.y ^ pcg(v.z ^ pcg(8 * uint(k + 64) + side))));
}

// The size of the table's finest voxel at `p`, as a power of two, for draw `u`.
int table_finest(NeuralCacheGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float u)
{
    float level = log2(max(nearest_focus(s, p, cache.focus) / c.lod_scale, 1.0));
    return c.base_log2 + int(floor(level + u));
}

// The table's cells for a surface at `p`, whose voxel corners `u` draws, and in `wide` the first of
// the two of the voxel for light above `NeuralCacheGpu.brightest`. A surface `inside` an interior, as
// under water, has cells of its own. `claim` as `table_find` takes it.
uint4 table_cells(NeuralCacheGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 normal, bool inside, float4 u, bool claim, out uint wide)
{
    int finest = table_finest(c, cache, s, p, u.w);
    uint side = normal_side(normal) + (inside ? 4096 : 0);
    uint4 cells;
    [ForceUnroll]
    for (uint l = 0; l < TABLE_LEVELS; l++)
    {
        int k = finest + int(l);
        uint h = table_hash(s, p + (u.xyz - 0.5) * exp2(float(k)), k, side);
        cells[l] = table_find(c, 2 * (h % (TABLE_CELLS / 2)), pcg(h ^ 0x9e3779b9u), claim);
    }
    wide = TABLE_NONE;
    if ((c.mode & NEURAL_TABLE_SPREAD) != 0)
    {
        int k = finest + int(c.wide);
        uint h = table_hash(s, p + (u.xyz - 0.5) * exp2(float(k)), k, side);
        wide = table_wide(c, TABLE_CELLS + 2 * (h % TABLE_WIDE_PAIRS), pcg(h ^ 0x9e3779b9u), claim);
    }
    return cells;
}

// `table_find` for a pair of cells at `at`, which one voxel holds under the first one's key.
uint table_wide(NeuralCacheGpu* c, uint at, uint h, bool claim)
{
    uint key = (h | 0x100) & ~0xffu;
    uint held = c.keys[at];
    if ((held & ~0xffu) == key)
    {
        if (claim && held != (key | c.now))
        {
            uint was;
            InterlockedCompareExchange(c.keys[at], held, key | c.now, was);
        }
        return at;
    }
    if (!claim || (held != 0 && ((c.now - held) & 0xff) <= TABLE_LIFE))
        return TABLE_NONE;
    uint old;
    InterlockedCompareExchange(c.keys[at], held, key | c.now, old);
    if (old == held)
    {
        c.table[at] = float4(0.0);
        c.table[at + 1] = float4(0.0);
        return at;
    }
    return (old & ~0xffu) == key ? at : TABLE_NONE;
}

float4 table_cell(NeuralCacheGpu* c, uint at)
{
    return at == TABLE_NONE ? float4(0.0) : c.table[at];
}

float3 table_light(NeuralCacheGpu* c, uint4 cells)
{
    if ((c.mode & NEURAL_TABLE_BLEND) != 0)
    {
        // Each size's mean as if it held `NeuralCacheGpu.need` bounces more of the next larger one's.
        float3 mean = float3(0.0);
        float held = 0.0;
        for (int l = int(TABLE_LEVELS) - 1; l >= 0; l--)
        {
            float4 v = table_cell(c, cells[l]);
            if (!(v.w > 0.0))
                continue;
            mean = (v.xyz + held * mean) / (v.w + held);
            held = c.need;
        }
        return max(mean, 0.0);
    }
    float4 best = float4(0.0);
    for (uint l = 0; l < TABLE_LEVELS && best.w < TABLE_NEED; l++)
    {
        float4 v = table_cell(c, cells[l]);
        if (v.w > best.w)
            best = v;
    }
    return best.w > 0.0 ? max(best.xyz / best.w, 0.0) : float3(0.0);
}

// The wider voxel's cells that a pixel's second word of `NeuralCacheGpu.starts` keeps.
uint start_wide(uint4 past)
{
    return past.z < 2 ? TABLE_NONE : past.z - 2;
}

uint4* table_start(NeuralCacheGpu* c, uint2 pixel)
{
    return c.starts + 2 * (pixel.y * TABLE_COLUMNS + pixel.x);
}

bool table_takes(NeuralCacheGpu* c, uint2 pixel)
{
    return (c.mode & NEURAL_TABLE) != 0 && pixel.x < TABLE_COLUMNS && pixel.y < TABLE_ROWS;
}

// A voxel's hash for `packed_find`, `level` doublings larger than the finest. The voxels of a block of
// four on a side share all but the low bits, so that they lie side by side.
uint packed_hash(NeuralCacheGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 normal, bool inside, float4 u, uint level)
{
    int k = table_finest(c, cache, s, p, u.w) + int(level);
    uint3 v = voxel_coordinates(s.origin_cell, p + (u.xyz - 0.5) * exp2(float(k)), k);
    uint3 low = v & 3;
    uint3 high = v >> 2;
    uint block = pcg(high.x ^ pcg(high.y ^ pcg(high.z ^ pcg(8 * uint(k + 64) + normal_side(normal) + (inside ? 4096 : 0)))));
    return (block << 6) | (low.z << 4) | (low.y << 2) | low.x;
}

uint packed_key(uint h)
{
    return (pcg(h ^ 0x9e3779b9u) | 0x100) & ~0xffu;
}

// The first of the two cells that a voxel of hash `h` may have. In each are its key as in
// `NeuralCacheGpu.keys`, its mean's luminance, red and blue over that as halves, and its count.
uint4* packed_cells(NeuralCacheGpu* c, uint h)
{
    return (uint4*)c.table + 2 * (h % (TABLE_CELLS / 2));
}

// The two cells of a wider voxel of hash `h`: the light its bounces add everywhere, and the rest.
uint4* packed_wide(NeuralCacheGpu* c, uint h)
{
    return (uint4*)c.table + TABLE_CELLS + 2 * (h % TABLE_WIDE_PAIRS);
}

bool packed_holds(uint4 v, uint h)
{
    return (v.x & ~0xffu) == packed_key(h);
}

bool packed_free(NeuralCacheGpu* c, uint4 v)
{
    return v.x == 0 || ((packed_time(c) - v.x) & 0xff) > PACKED_LIFE;
}

float3 packed_mean(uint4 v)
{
    float2 rb = unpack_half2x16(v.z);
    return asfloat(v.y) * float3(rb.x, (1.0 - 0.2627 * rb.x - 0.0593 * rb.y) / 0.678, rb.y);
}

// The voxel's cell, all 0 for none.
uint4 packed_find(NeuralCacheGpu* c, uint h)
{
    uint4* at = packed_cells(c, h);
    uint4 v = at[0];
    if (packed_holds(v, h))
        return v;
    v = at[1];
    return packed_holds(v, h) ? v : uint4(0);
}

// `neural_incoming` of NEURAL_TABLE_PACKED, its sizes blended from the finest up as far as the larger
// ones still matter. `known`: whether that rests on enough bounces to answer for a path.
public float3 packed_light(WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 normal, bool inside, float4 u, out bool known)
{
    NeuralCacheGpu* c = cache.neural;
    known = true;
    if ((c.mode & NEURAL_TABLE_UNREAD) != 0)
        return float3(0.0);
    bool spread = (c.mode & NEURAL_TABLE_SPREAD) != 0;
    float3 light = float3(0.0);
    float left = 1.0;
    float n = 0.0;
    for (uint l = 0; l < (spread ? TABLE_LEVELS - 1 : TABLE_LEVELS) && left > 0.1; l++)
    {
        uint4 v = packed_find(c, packed_hash(c, cache, s, p, normal, inside, u, l));
        n = asfloat(v.w);
        if (l == 0)
            known = n > 0.0;
        float a = left * n / (n + c.need);
        light += a * packed_mean(v);
        left -= a;
    }
    float3 alone = left < 1.0 ? max(light / (1.0 - left), 0.0) : float3(0.0);
    if (!spread)
    {
        known = known && (left <= 0.1 || n >= c.known);
        return alone;
    }
    uint h = packed_hash(c, cache, s, p, normal, inside, u, c.wide);
    uint4* at = packed_wide(c, h);
    uint4 held = at[0];
    bool holds = packed_holds(held, h);
    known = known && (left <= 0.1 || (holds ? asfloat(held.w) : 0.0) >= c.known);
    if (!holds)
        return alone;
    light = max(light + left * packed_mean(held), 0.0);
    uint4 rest = at[1];
    float mean = max(asfloat(held.y), 1e-9);
    light += clamp(luminance_rec2020(light) / mean, 0.0, TABLE_SHARE) * max(packed_mean(rest), 0.0);
    if (!(c.drift > 0.0))
        return light;
    TableRegion* region = packed_region(c, h);
    return light * region.ratio + region.more / mean * max(packed_mean(held), 0.0);
}

// The region of a wide voxel of hash `h`: its block of four on a side.
TableRegion* packed_region(NeuralCacheGpu* c, uint h)
{
    return c.regions + (h >> 6) % TABLE_REGIONS;
}

// Times of 4 frames, in 8 bits.
uint packed_time(NeuralCacheGpu* c)
{
    return (c.frame >> 2) & 0xff;
}

// `v` with one bounce's `light` more, for a voxel of hash `h` that holds at most `most`. Where the
// light `fades`, what it held counts half after every 4 frames, and with a `drift` below 0 everywhere
// after every -`drift`.
uint4 packed_more(NeuralCacheGpu* c, uint4 v, uint h, float3 light, float most, bool fades)
{
    uint past = (packed_time(c) - v.x) & 0xff;
    float kept = c.drift < 0.0 ? exp2(4.0 * float(past) / c.drift) : fades && past != 0 ? 0.5 : 1.0;
    float n = min(kept * asfloat(v.w) + 1.0, most);
    float held = asfloat(v.y);
    float l = luminance_rec2020(light);
    // A half can't hold smaller steps of the color.
    float a = max(1.0 / n, 1.0 / 1024.0);
    float all = lerp(held, l, a);
    float2 rb = all > 0.0 ? lerp(held * unpack_half2x16(v.z), light.rb, a) / all : float2(1.0);
    return uint4(packed_key(h) | packed_time(c), asuint(lerp(held, l, 1.0 / n)), pack_half2x16(rb), asuint(n));
}

// Adds one bounce's `light` to a voxel of hash `h`. A bounce that another thread adds to it at the same
// time is lost.
void packed_put(NeuralCacheGpu* c, uint h, float3 light, uint level, bool fades)
{
    uint4* at = packed_cells(c, h);
    uint4 v = at[0];
    if (!packed_holds(v, h))
    {
        uint4 second = at[1];
        if (packed_holds(second, h) || !packed_free(c, v))
        {
            at++;
            v = second;
        }
        if (!packed_holds(v, h))
        {
            if (!packed_free(c, v))
                return;
            v = uint4(0);
        }
    }
    *at = packed_more(c, v, h, light, c.most * float(1u << (2 * level)), fades);
}

static const uint PACKED_TEACHES = 1u << 30;
static const uint PACKED_HIDDEN = 1u << 31;

// A throughput of 2^-14 to 2^6 in each channel to within 0.7%, under PACKED_TEACHES.
uint pack_scale(float3 c)
{
    uint3 v = uint3(clamp((log2(c) + 14.0) * (1023.0 / 20.0) + 0.5, 0.0, 1023.0));
    return PACKED_TEACHES | (v.z << 20) | (v.y << 10) | v.x;
}

float3 packed_scale(uint w)
{
    return exp2(float3(uint3(w, w >> 10, w >> 20) & 0x3ff) * (20.0 / 1023.0) - 14.0);
}

// The size past the finest that the bounce of `start` adds to, 0 for the wider voxel alone.
uint packed_level(NeuralCacheGpu* c, uint4 start)
{
    uint level = 1 + pcg(start.x ^ pcg(start.w)) % (TABLE_LEVELS - 1);
    return (c.mode & NEURAL_TABLE_SPREAD) != 0 && level == TABLE_LEVELS - 1 ? 0 : level;
}

// A pixel's bounce: the hashes of its finest voxel, of that of `packed_level` and of the wider one,
// and its throughput, below marks.
uint4* packed_start(NeuralCacheGpu* c, uint2 pixel)
{
    return c.starts + pixel.y * TABLE_COLUMNS + pixel.x;
}

// Bounces a voxel holds before those after it tell of changes.
static const float REGION_NEED = 16.0;

// `table_add` for NEURAL_TABLE_PACKED.
bool packed_add(NeuralCacheGpu* c, uint2 pixel, float3 gathered)
{
    uint4* start = packed_start(c, pixel);
    uint4 past = load_coherent(start);
    if (past.w == 0)
        return false;
    store_coherent(start, uint4(0));
    bool hidden = (past.w & PACKED_HIDDEN) != 0;
    float3 light = max(gathered, 0.0) / packed_scale(past.w);
    if ((past.w & PACKED_TEACHES) == 0 || !all(isfinite(light)))
        return hidden;
    uint level = packed_level(c, past);
    bool fades = false;
    if ((c.mode & NEURAL_TABLE_SPREAD) != 0)
    {
        float3 all = light;
        uint4* at = packed_wide(c, past.z);
        uint4 v = at[0];
        bool holds = packed_holds(v, past.z);
        if (holds && asfloat(v.w) >= TABLE_NEED)
        {
            TableRegion* region = packed_region(c, past.z);
            uint4 fine = packed_find(c, past.x);
            float a = asfloat(fine.w) / (asfloat(fine.w) + c.need);
            float held = lerp(asfloat(v.y), asfloat(fine.y), a);
            float most = c.brightest * (region.ratio * max(asfloat(v.y), held) + region.more);
            light *= min(1.0, most / max(luminance_rec2020(light), 1e-9));
            // Only the finest voxel's own mean is what these places brought before: where a camera moves
            // on to brighter ones, a wider voxel's differs from their light without any change of it.
            if (c.drift > 0.0 && asfloat(fine.w) >= REGION_NEED)
            {
                float l = luminance_rec2020(light);
                float before = asfloat(fine.y);
                float* now = (float*)region;
                atomic_add_f32(now, l);
                atomic_add_f32(now + 1, before);
                atomic_add_f32(now + 2, (l - before) * (l - before));
                atomic_add_f32(now + 3, 1.0);
            }
            fades = c.drift > 0.0 && region.fades != 0;
        }
        if (level == 0 && (holds || packed_free(c, v)))
        {
            float most = c.most * float(1u << (2 * c.wide));
            uint4 rest = holds ? at[1] : uint4(0);
            at[0] = packed_more(c, holds ? v : uint4(0), past.z, light, most, fades);
            at[1] = packed_more(c, rest, past.z, all - light, most, fades);
        }
    }
    packed_put(c, past.x, light, 0, fades);
    if (level != 0)
        packed_put(c, past.y, light, level, fades);
    return hidden;
}

// Whether the light was for the table alone.
bool table_add(NeuralCacheGpu* c, uint2 pixel, float3 gathered)
{
    if ((c.mode & NEURAL_TABLE_PACKED) != 0)
        return packed_add(c, pixel, gathered);
    uint4* at = table_start(c, pixel);
    uint4 past = load_coherent(at + 1);
    if (past.z == 0)
        return false;
    store_coherent(at + 1, uint4(0));
    uint4 cells = load_coherent(at);
    float3 light = max(gathered, 0.0) / float3(unpack_half2x16(past.x), unpack_half2x16(past.y).x);
    if (!all(isfinite(light)) || (past.w & NEURAL_SILENT) != 0)
        return (past.w & NEURAL_HIDDEN) != 0;
    if ((c.mode & NEURAL_TABLE_SPREAD) != 0)
    {
        float3 all = light;
        uint wide = start_wide(past);
        if (wide != TABLE_NONE && table_cell(c, cells[TABLE_LEVELS - 1]).w >= TABLE_NEED)
        {
            float most = c.brightest * luminance_rec2020(table_light(c, cells));
            light *= min(1.0, most / max(luminance_rec2020(light), 1e-9));
        }
        if (wide != TABLE_NONE)
        {
            table_put(c, wide, light, c.wide);
            table_put(c, wide + 1, all - light, c.wide);
        }
    }
    [ForceUnroll]
    for (uint l = 0; l < TABLE_LEVELS; l++)
    {
        if (cells[l] != TABLE_NONE)
            table_put(c, cells[l], light, l);
    }
    return (past.w & NEURAL_HIDDEN) != 0;
}

// Adds one bounce's `light` to a voxel `level` doublings larger than the finest.
void table_put(NeuralCacheGpu* c, uint at, float3 light, uint level)
{
    float* cell = (float*)(c.table + at);
    float4 v = c.table[at];
    // A full cell gives up one bounce's worth of its light for each that comes in.
    float most = c.most * float(1u << (2 * level));
    float4 more = float4(light, 1.0) - (v.w >= most ? v / most : float4(0.0));
    atomic_add_f32(cell, more.x);
    atomic_add_f32(cell + 1, more.y);
    atomic_add_f32(cell + 2, more.z);
    atomic_add_f32(cell + 3, more.w);
}

// Whether a view's paths, or the world cache's `update` paths, spare shadow rays by it.
public bool neural_shadows(WorldCacheGpu* cache, bool update)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & (update ? NEURAL_SHADOWS_UPDATES : NEURAL_SHADOWS)) != 0;
}

// Whether light candidates count less where their light reached none of the tile's vertices.
public bool neural_hints(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & NEURAL_HINTS) != 0;
}

// Whether the second of two launches a frame leaves its first vertices' light to the first.
public bool neural_once(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & NEURAL_ONCE) != 0;
}

// Whether the pixels of a view share their samples' sequence (`Sampler.share`).
public bool neural_shares(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & NEURAL_SHARE) != 0;
}

// Whether views' first vertices take two lights.
public bool neural_seconds(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & NEURAL_SECOND) != 0;
}

// Whether each is drawn from half of the candidates.
public bool neural_halves(WorldCacheGpu* cache)
{
    return (cache.neural.mode & NEURAL_HALVES) != 0;
}

// The words of `pixel`'s second shadow job (`NeuralCacheGpu.seconds`).
public uint4* neural_second(WorldCacheGpu* cache, uint2 pixel)
{
    return cache.neural.seconds + 3 * ((pixel.y % TABLE_ROWS) * TABLE_COLUMNS + pixel.x % TABLE_COLUMNS);
}

// Whether vertices resample their light candidates by it.
public bool neural_shadows_pick(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & NEURAL_SHADOWS_PICK) != 0;
}

// The place of a surface at `p` for `shadow_cell`.
public uint shadow_place(WorldCacheGpu* cache, SceneRoot* s, float3 p)
{
    NeuralCacheGpu* c = cache.neural;
    float level = log2(max(nearest_focus(s, p, cache.focus) / c.lod_scale, 1.0));
    int k = c.base_log2 + int(floor(level)) + c.shadow_size;
    uint3 v = voxel_coordinates(s.origin_cell, p, k);
    return pcg(v.x ^ pcg(v.y ^ pcg(v.z ^ pcg(uint(k + 64)))));
}

// The word that counts the shadow rays from `place` toward `light`, and in the top bits what tells
// it from the others that may take that word.
public uint2 shadow_cell(uint place, uint light)
{
    uint h = pcg(place ^ pcg(light));
    return uint2(h % SHADOW_CELLS, pcg(h ^ 0x9e3779b9u) & SHADOW_KEY);
}

// What a shadow ray of `cell` finds, where nearly all did: 0 or 1, else -1.
public int shadow_known(WorldCacheGpu* cache, uint2 cell)
{
    uint word = cache.neural.shadows[cell.x];
    uint rays = (word >> 10) & 0x3ff;
    uint lit = word & 0x3ff;
    if ((word & SHADOW_KEY) != cell.y || rays < SHADOW_NEED)
        return -1;
    return lit * 100 <= rays ? 0 : lit * 100 >= rays * 99 ? 1 : -1;
}

// The share of `cell`'s light that comes through, never far from 0 so that a light's return is seen:
// 1 where too few rays say.
public float shadow_share(WorldCacheGpu* cache, uint2 cell)
{
    uint word = cache.neural.shadows[cell.x];
    uint rays = (word >> 10) & 0x3ff;
    if ((word & SHADOW_KEY) != cell.y || rays < SHADOW_NEED / 4)
        return 1.0;
    return max(float(word & 0x3ff) / float(rays), 0.05);
}

// Whether a view's jobs look for light through solid glass by it.
public bool neural_walks(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & NEURAL_WALKS) != 0;
}

// How often a job of `cell` looks for light through solid glass: 1 where too few have. The light
// such a search brings varies least for its rays where the chance goes with the root of how often
// one finds any.
public float walk_chance(WorldCacheGpu* cache, uint2 cell)
{
    uint word = cache.neural.shadows[cell.x];
    uint searches = (word >> 10) & 0x3ff;
    if ((word & SHADOW_KEY) != cell.y || searches < SHADOW_NEED)
        return 1.0;
    return clamp(cache.neural.walk_gain * sqrt(float(word & 0x3ff) / float(searches)), cache.neural.walk_least, 1.0);
}

// Counts a ray that found `lit`. Another place's word gives way as it halves to nothing. A count that
// another thread changes at the same time is lost.
public void shadow_teach(WorldCacheGpu* cache, uint2 cell, bool lit)
{
    uint* word = cache.neural.shadows + cell.x;
    uint old = *word;
    uint key = old & SHADOW_KEY;
    uint rays = (old >> 10) & 0x3ff;
    uint hits = old & 0x3ff;
    if (key != cell.y)
    {
        rays /= 2;
        hits /= 2;
        if (rays == 0)
        {
            key = cell.y;
            hits = 0;
        }
    }
    if (key == cell.y)
    {
        rays++;
        hits += uint(lit);
        if (rays >= SHADOW_MOST)
        {
            rays /= 2;
            hits /= 2;
        }
    }
    uint was;
    InterlockedCompareExchange(*word, old, key | (rays << 10) | hits, was);
}

float3 table_answer(NeuralCacheGpu* c, uint4 cells, uint wide)
{
    float3 light = table_light(c, cells);
    if (wide != TABLE_NONE)
    {
        float4 held = c.table[wide];
        float4 rest = c.table[wide + 1];
        if (held.w > 0.0 && rest.w > 0.0)
        {
            float share = luminance_rec2020(light) * held.w / max(luminance_rec2020(held.xyz), 1e-9);
            light += clamp(share, 0.0, TABLE_SHARE) * max(rest.xyz / rest.w, 0.0);
        }
    }
    return light;
}

// Whether the table answers for bounces only once their rays are traced.
public bool neural_answers_late(WorldCacheGpu* cache)
{
    return (cache.neural.mode & (NEURAL_TABLE | NEURAL_TABLE_FAR)) == (NEURAL_TABLE | NEURAL_TABLE_FAR);
}

// Whether the table answers for the path of `pixel`, whose ray from the vertex it left for training
// went `t`: `light` is what the path gathers for it, and `on` whether it goes on for training alone.
public bool neural_far(WorldCacheGpu* cache, uint2 pixel, float t, out float3 light, out bool on)
{
    light = float3(0.0);
    on = true;
    NeuralCacheGpu* c = cache.neural;
    if (!neural_answers_late(cache) || !table_takes(c, pixel))
        return false;
    uint4* at = table_start(c, pixel);
    uint4 past = load_coherent(at + 1);
    if (past.z == 0)
        return false;
    float2 rest = unpack_half2x16(past.y);
    // What a ray meets near by is none of the table's.
    if (t < rest.y)
    {
        store_coherent(at + 1, uint4(0));
        return false;
    }
    if ((past.w & NEURAL_ASKED) == 0)
        return false;
    light = float3(unpack_half2x16(past.x), rest.x) * table_answer(c, load_coherent(at), start_wide(past));
    on = (past.w & NEURAL_HIDDEN) != 0;
    if (!on)
        store_coherent(at + 1, uint4(0));
    return true;
}

// The table's cells for a bounce.
public struct NeuralPlace
{
    uint4 cells;
    uint wide;
}

// The table's cells at `p`, whose voxel corners `u` draws.
public NeuralPlace neural_place(WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 normal, bool inside, float4 u)
{
    NeuralPlace place = { uint4(TABLE_NONE), TABLE_NONE };
    if ((cache.neural.mode & NEURAL_TABLE) != 0 && !neural_packed(cache))
        place.cells = table_cells(cache.neural, cache, s, p, normal, inside, u, false, place.wide);
    return place;
}

// The light a diffuse lobe's ray brings the surface at `p` on average, nits.
// `place`: `neural_place` there.
public float3 neural_incoming(WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 normal, float4 u, NeuralPlace place)
{
    if ((cache.neural.mode & NEURAL_TABLE) != 0)
        return table_answer(cache.neural, place.cells, place.wide);
    NeuralQuery q;
    neural_entries(cache.neural, cache, s, p, u, q.entry, 1);
    q.normal = normal;
    q.view = float3(0.0);
    q.albedo = float3(1.0);
    q.roughness = NEURAL_INCOMING;
    q.specular = 0.0;
    q.fix = uint2(0xffffffff);
    return neural_light(cache.neural, q);
}

// The least share of the bounces to trace at `place`: all where the table holds none there or fewer
// than `NeuralCacheGpu.known` in its largest voxel, and none from `NeuralCacheGpu.trust` bounces on.
public float neural_least_share(WorldCacheGpu* cache, NeuralPlace place)
{
    NeuralCacheGpu* c = cache.neural;
    if ((c.mode & NEURAL_TABLE) == 0 || c.trust <= 0.0)
        return 0.0;
    float held = table_cell(c, place.cells[0]).w;
    if (table_cell(c, place.wide != TABLE_NONE ? place.wide : place.cells[TABLE_LEVELS - 1]).w < c.known)
        return 1.0;
    return saturate(1.0 - held / c.trust);
}

// `pixel`'s word in `NeuralCacheGpu.bounces`; false for none.
bool neural_bounce_word(uint2 pixel, out uint at)
{
    at = pixel.y * NEURAL_BOUNCE_COLUMNS + pixel.x;
    return pixel.x < NEURAL_BOUNCE_COLUMNS && pixel.y < NEURAL_BOUNCE_ROWS;
}

// Whether a path of `pixel` that the network answers for goes on for training alone: one in 16.
public bool neural_hidden_pixel(uint2 pixel, uint frame)
{
    uint h = pcg3d(uint3(pixel / 4, frame)).x;
    return all(pixel % 4 == uint2(h >> 30, (h >> 28) & 3));
}

// As `neural_hidden_pixel`, of paths that each stand for a block of two pixels on a side: one in 4.
public bool neural_hidden_block(uint2 pixel, uint frame)
{
    uint h = pcg3d(uint3(pixel / 4, frame)).x;
    return all((pixel / 2) % 2 == uint2(h >> 31, (h >> 30) & 1));
}

// Leaves a view's first vertex for training, whose diffuse lobe's ray goes on toward `wi` at
// `throughput`, `guided` times what it would be without `neural_guide`: whether it was taken.
// `hidden`: its light is for training alone, where it `teaches`, or where the table answers late, the
// table answers. `full`: it goes on past world cache cells that hold its light.
public bool neural_bounce_start(WorldCacheGpu* cache, SceneRoot* s, uint2 pixel, uint frame, float3 p, float3 normal, bool inside, float3 wi, float3 throughput, float guided, bool hidden, bool teaches, bool full)
{
    NeuralCacheGpu* c = cache.neural;
    bool late = hidden && neural_answers_late(cache);
    bool trains = !hidden || teaches;
    if (any(throughput < 1e-4) || (!trains && !late))
        return false;
    bool taken = false;
    uint mark = (hidden && trains ? NEURAL_HIDDEN : 0) | (late ? NEURAL_ASKED : 0);
    if (hidden && full && (c.mode & NEURAL_FULL_TEACHES) == 0)
        mark |= NEURAL_SILENT;
    if (table_takes(c, pixel))
    {
        uint4 h = pcg4d(uint4(pixel, frame, 0x7461626cu));
        float3 past = throughput / guided;
        float4 u = float4(unit_float(h.x), unit_float(h.y), unit_float(h.z), unit_float(h.w));
        if ((c.mode & NEURAL_TABLE_PACKED) != 0)
        {
            uint4 start = uint4(0, 0, 0, hidden ? PACKED_HIDDEN : 0);
            if ((mark & NEURAL_SILENT) == 0)
            {
                start.w |= pack_scale(past);
                start.x = packed_hash(c, cache, s, p, normal, inside, u, 0);
                uint level = packed_level(c, start);
                if (level != 0)
                    start.y = packed_hash(c, cache, s, p, normal, inside, u, level);
                if ((c.mode & NEURAL_TABLE_SPREAD) != 0)
                    start.z = packed_hash(c, cache, s, p, normal, inside, u, c.wide);
            }
            if ((c.mode & NEURAL_TABLE_UNTAUGHT) != 0)
                return false;
            store_coherent(packed_start(c, pixel), start);
            return true;
        }
        uint wide;
        store_coherent(table_start(c, pixel), table_cells(c, cache, s, p, normal, inside, u, true, wide));
        float near = neural_answers_late(cache) ? c.near * exp2(float(table_finest(c, cache, s, p, u.w))) : 0.0;
        store_coherent(table_start(c, pixel) + 1, uint4(pack_half2x16(past.xy), pack_half2x16(float2(past.z, near)), wide == TABLE_NONE ? 1 : wide + 2, mark));
        taken = true;
    }
    uint at;
    if ((c.mode & (NEURAL_BOUNCE | NEURAL_GUIDE)) == 0 || !neural_bounce_word(pixel, at))
        return taken;
    uint n = oct_encode_snorm16(normal);
    uint white = pack_rgb9e5(float3(1.0));
    uint3 seeds = pcg3d(uint3(pixel, frame));
    if ((c.mode & NEURAL_BOUNCE) != 0)
    {
        uint slot = neural_offer(c, cache, s, p, n, 0, white, pack_half2x16(float2(NEURAL_INCOMING, 0.0)), seeds.y, 1);
        if (slot != 0xffffffff)
        {
            c.samples[slot].light = throughput / guided;
            uint old;
            InterlockedExchange(c.bounces[at], mark | (slot + 1), old);
            taken = true;
        }
    }
    if ((c.mode & NEURAL_GUIDE) != 0)
    {
        uint slot = neural_offer(c, cache, s, p, n, oct_encode_snorm16(wi), white, pack_half2x16(float2(NEURAL_TOWARD, 0.0)), seeds.z, 2);
        if (slot != 0xffffffff)
        {
            c.samples[slot].light = throughput;
            uint old;
            InterlockedExchange(c.bounces[at + NEURAL_BOUNCE_GUIDES], mark | (slot + 1), old);
            taken = true;
        }
    }
    return taken;
}

// Whether the path's light was for training alone.
bool neural_bounce_teach(WorldCacheGpu* cache, uint at, float3 gathered)
{
    NeuralCacheGpu* c = cache.neural;
    uint kept;
    InterlockedExchange(c.bounces[at], 0u, kept);
    bool hidden = (kept & NEURAL_HIDDEN) != 0;
    kept &= ~NEURAL_HIDDEN;
    if (kept != 0 && kept <= c.capacity)
        neural_teach(cache, kept - 1, max(gathered, 0.0) / c.samples[kept - 1].light);
    return hidden;
}

// Whether the light `pixel`'s path gathers from the vertex it left on is for training alone.
public bool neural_bounce_hidden(WorldCacheGpu* cache, uint2 pixel)
{
    if (table_takes(cache.neural, pixel) && (load_coherent(table_start(cache.neural, pixel) + 1).w & NEURAL_HIDDEN) != 0)
        return true;
    uint at;
    if (!neural_bounce_word(pixel, at))
        return false;
    uint kept = 0;
    uint guide = 0;
    InterlockedOr(cache.neural.bounces[at], 0u, kept);
    InterlockedOr(cache.neural.bounces[at + NEURAL_BOUNCE_GUIDES], 0u, guide);
    return ((kept | guide) & NEURAL_HIDDEN) != 0;
}

// Whether `pixel`'s path left a vertex for training that waits for its light.
public bool neural_bounce_waits(WorldCacheGpu* cache, uint2 pixel)
{
    if ((cache.neural.mode & NEURAL_TABLE_PACKED) != 0)
        return table_takes(cache.neural, pixel) && load_coherent(packed_start(cache.neural, pixel)).w != 0;
    if (table_takes(cache.neural, pixel) && load_coherent(table_start(cache.neural, pixel) + 1).z != 0)
        return true;
    uint at;
    if (!neural_bounce_word(pixel, at))
        return false;
    uint kept = 0;
    uint guide = 0;
    InterlockedOr(cache.neural.bounces[at], 0u, kept);
    InterlockedOr(cache.neural.bounces[at + NEURAL_BOUNCE_GUIDES], 0u, guide);
    return (kept | guide) != 0;
}

// `pixel`'s path ended with `gathered` past the own light of the vertex it left: whether that light
// was for training alone.
public bool neural_bounce_end(WorldCacheGpu* cache, uint2 pixel, float3 gathered)
{
    bool hidden = table_takes(cache.neural, pixel) && table_add(cache.neural, pixel, gathered);
    uint at;
    if (!neural_bounce_word(pixel, at))
        return hidden;
    if ((cache.neural.mode & (NEURAL_BOUNCE | NEURAL_GLOSS)) != 0)
        hidden = neural_bounce_teach(cache, at, gathered) || hidden;
    if ((cache.neural.mode & NEURAL_GUIDE) != 0)
        hidden = neural_bounce_teach(cache, at + NEURAL_BOUNCE_GUIDES, gathered) || hidden;
    return hidden;
}

// Whether each pixel's first surface is kept.
public bool neural_keeps_first(WorldCacheGpu* cache)
{
    return cache.neural != nullptr && (cache.neural.mode & (NEURAL_KEEPS_FIRST | NEURAL_FIRST)) != 0;
}

// Whether the network lights the first surfaces of pixels whose whole paths don't run.
public bool neural_lights_first(WorldCacheGpu* cache)
{
    return cache.neural != nullptr && (cache.neural.mode & NEURAL_FIRST) != 0;
}

// Whether it leaves those of specular roughness `roughness` their shadow rays (NEURAL_FIRST_PAST).
public bool neural_first_past(WorldCacheGpu* cache, float roughness)
{
    return neural_lights_first(cache) && (cache.neural.mode & NEURAL_FIRST_PAST) != 0 && roughness < cache.neural.first_past;
}

// Keeps `hit`, the `opaque`th opaque surface of pixel `index`'s path, where the ones before were mirrors:
// whether the path shows it as it is, and no surface past it.
public bool neural_keep_first(WorldCacheGpu* cache, uint index, uint opaque, FirstHit hit)
{
    FirstHit* kept = cache.neural.first_hits + index;
    if (opaque > 1 && (kept.frame != hit.frame || (kept.kind & ~FIRST_PAST) != ((opaque - 1) | FIRST_MIRROR)))
        return false;
    float roughness = unpack_half(hit.roughness & 0xffff);
    float3 diffuse = unpack_rgb9e5(hit.diffuse);
    float3 specular = unpack_rgb9e5(hit.specular);
    bool mirror = roughness < cache.neural.mirror && luminance_rec2020(diffuse) < 0.1 * luminance_rec2020(specular);
    hit.kind |= opaque | (mirror ? FIRST_MIRROR : 0);
    *kept = hit;
    return !mirror;
}

// Pixel `index`'s path came to `light`, and to `settled` after its first vertex's shadow ray.
public void neural_first_ends(WorldCacheGpu* cache, uint index, uint frame, float3 light, float3 settled)
{
    FirstHit* kept = cache.neural.first_hits + index;
    if (kept.frame != frame + 1)
        return;
    kept.light = light;
    kept.settled = settled;
    kept.kind |= FIRST_LIT;
}

// Whether `packed_light` answers for bounces.
public bool neural_packed(WorldCacheGpu* cache)
{
    return (cache.neural.mode & NEURAL_TABLE_PACKED) != 0;
}

public bool neural_guides(WorldCacheGpu* cache)
{
    return cache != nullptr && cache.neural != nullptr && (cache.neural.mode & NEURAL_GUIDE) != 0;
}

// Takes the place of a diffuse lobe's draw `d` by one of several, each as likely as the light the
// network expects from its direction: what the pick is to be weighed by.
public float neural_guide<B : IBsdf>(WorldCacheGpu* cache, SceneRoot* s, B b, float3 p, float3 normal, uint4 seed, inout BsdfDraw d)
{
    NeuralCacheGpu* c = cache.neural;
    uint4 h = pcg4d(seed);
    NeuralQuery q;
    neural_entries(c, cache, s, p, float4(unit_float(h.x), unit_float(h.y), unit_float(h.z), unit_float(h.w)), q.entry, 2);
    q.normal = normal;
    q.albedo = float3(1.0);
    q.roughness = NEURAL_TOWARD;
    q.specular = 0.0;
    q.fix = uint2(0xffffffff);
    BsdfDraw drawn = d;
    float sum = 0.0;
    float taken = 0.0;
    uint valid = 0;
    for (uint i = 0; i < c.guide; i++)
    {
        h = pcg4d(h);
        BsdfDraw other = drawn;
        if (i > 0)
            other = b.redraw(drawn, float2(unit_float(h.x), unit_float(h.y)));
        if (!other.drawn)
            continue;
        valid++;
        q.view = other.wi;
        // Directions the network takes for dark keep a chance.
        float target = luminance_rec2020(neural_light(c, q)) * c.state.scale + 0.1;
        sum += target;
        if (unit_float(h.z) * sum < target)
        {
            d = other;
            taken = target;
        }
    }
    return taken > 0.0 ? sum / (float(valid) * taken) : 1.0;
}
