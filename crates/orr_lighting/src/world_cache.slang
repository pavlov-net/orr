// The world cache: one hash grid of radiance cells per scene. A cell holds the incident
// radiance over the hemisphere of its normal bucket, as E / pi: the light a surface of
// albedo 1 there scatters, so surfaces of every material in a cell share it. Update paths
// add samples to cells; the scene pass blends each frame's samples into the resolved value
// and evicts cells left without samples; path vertices read resolved cells to end paths.
//
// Cells sit on absolute voxel coordinates: per level j the voxel edge is
// 2^(base_cell_log2 + j) m, and a coordinate is the render origin's cell scaled to voxels
// (an integer) plus the floor of the render-space position over the edge, so keys do not
// change when the render origin moves. The level grows with log2 of the distance to the
// nearest focus of the scene's set over `lod_scale`, blended stochastically between levels.
//
// A key's slot is found from two hashes of it: its home slot, and a 32-bit check the slot
// holds (0 marks an empty slot), claimed with a 32-bit compare-exchange. Two keys with the
// same home and check share a cell; for any lookup that is about one chance in 2^29. A key
// lies past its home slot only where every slot between holds another key or a tombstone,
// which an evicted cell leaves, so a lookup stops at the first empty slot; the resolve's sweep
// empties the tombstones no key lies past.

module world_cache;

import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_color.luminance;
import orr_shaders.packing;
import orr_shaders.random;
import orr_scene.tables;
import orr_scene.view;
import orr_lighting.bsdf;

// Slots a key may occupy from its home slot on.
static const uint CACHE_PROBE = 8;

// The check of a slot whose cell was evicted, which no key's check equals.
public static const uint CACHE_TOMBSTONE = 0xffffffff;

// Key bits: 19 per voxel axis (coordinates wrap at 2^19 voxels), the level, then the
// normal bucket.
static const uint CACHE_AXIS_BITS = 19;
static const uint CACHE_LEVEL_SHIFT = 57;
static const uint CACHE_BUCKET_SHIFT = 61;
public static const uint CACHE_MAX_LEVEL = 15;

// Resolved radiance is stored as rgb9e5 of E / pi x 2^-8: 1.5e-5 to 1.7e7 nits.
public static const float CACHE_STORE_SCALE = 1.0 / 256.0;

// A sample brighter than this times its cell's resolved luminance is scaled down to it, in
// cells that are not responsive, with at least `CACHE_RESPONSIVE_SAMPLES` of history and some
// light. Light reached only by BSDF rays (emitters that light sampling does not pick) arrives
// as rare samples tens of times the mean, so the ratio stays well above that.
static const float CACHE_FIREFLY_RATIO = 256.0;

// Samples of history a responsive cell keeps, and the least any cell keeps.
public static const float CACHE_RESPONSIVE_SAMPLES = 8.0;

// How a cell's light moves, which decides how much history its resolve keeps (`LightChange`):
// running means of each frame's luminance at `LIGHT_FAST_RATE` and of its squared distance from
// that mean at `LIGHT_SIGMA_RATE`. The light has changed where the fast mean stands off the
// resolved luminance by more than `LIGHT_CHANGE_SHARE` of it and by more than its noise, whose
// variance `LIGHT_CHANGE_NOISE` scales. Decided on earlier frames alone, it rarely fires while a
// cell's light holds, however skewed its samples, so such a cell keeps its whole history and its
// mean stays unbiased. A limit that a frame's own estimate sets, or that an estimate's change
// relative to the mean moves, fires on skewed noise and biases the cell.
static const float LIGHT_FAST_RATE = 0.25;
static const float LIGHT_SIGMA_RATE = 0.06;
static const float LIGHT_CHANGE_SHARE = 0.15;
static const float LIGHT_CHANGE_NOISE = 1.25;

// Set in `resolved.y` where the cell's light has changed (`light_changed`) as its last resolve
// left it.
public static const uint CACHE_FLAG_RESPONSIVE = 1u << 24;

// A voxel's diagonal in cell edges: a ray longer than this many reaches a voxel other than its
// start's.
public static const float CACHE_MIN_RAY_CELLS = 1.7320508;

// `WorldCacheGpu.counters`, by index. The views of a frame count cache lookups that may end
// a path, those that found a resolved cell, update samples and update samples that found no
// slot; the resolve counts occupied and evicted cells, and keeps the scene's global light
// estimate it last saw and the scale it applied (f32 bits).
public static const uint COUNT_QUERIES = 0;
public static const uint COUNT_HITS = 1;
public static const uint COUNT_UPDATES = 2;
public static const uint COUNT_OVERFLOWS = 3;
public static const uint COUNT_OCCUPIED = 4;
public static const uint COUNT_EVICTED = 5;
public static const uint COUNT_LIGHT_ESTIMATE = 6;
public static const uint COUNT_RESCALE = 7;
public static const uint COUNTERS = 8;

public struct WorldCacheStatsGpu
{
    uint occupied;
    uint evicted;
    uint queries;
    uint hits;
    uint updates;
    uint overflows;
    float rescale;
    float light_estimate;
}

// One scene's cache for one frame. Cell i is `checks[i]`, `accumulated[i]`, `resolved[i]`,
// `change[i]` and `slow[i]`: 36 B.
public struct WorldCacheGpu
{
    uint* checks;                // the check of the cell's key; 0 = empty
    // f32 bits of the frame's summed samples, and how many arrived; cleared by the resolve.
    uint4* accumulated;
    // x: rgb9e5 of E / pi x CACHE_STORE_SCALE. y: frames since the last sample (bits 0-7),
    // samples of history in 1/256ths (8-23, `cache_history`), CACHE_FLAG_RESPONSIVE, the change
    // share as unorm7 (25-31, `slot_change`).
    uint2* resolved;
    // The cell's `LightChange` (`pack_light_change`); read and written by the resolve.
    uint* change;
    // The cell's `SlowLight` (`pack_slow_light`); read and written by the resolve.
    uint* slow;
    uint* counters;              // COUNT_*
    float3 focus;                // render space: the levels' focus before the scene has one
    float lod_scale;
    uint capacity_mask;
    int base_cell_log2;
}

// A cell of the cache: its key, level and voxel edge.
public struct CacheCell
{
    uint2 key;
    uint level;
    float size;                  // m
}

// The normal bucket of `n`: its dominant axis and sign, 1 to 6. Axis-aligned surfaces whose
// normals wobble around a zero component stay in one bucket.
public uint normal_bucket(float3 n)
{
    float3 a = abs(n);
    uint axis = a.x >= a.y && a.x >= a.z ? 0 : a.y >= a.z ? 1 : 2;
    return 1 + axis * 2 + (n[axis] < 0.0 ? 1 : 0);
}

// The voxel coordinate along one axis of render-space `p` for a render origin at cell
// `origin` of edge 2^cell_log2 m and voxels of edge 2^k m, modulo 2^32, of which keys keep
// CACHE_AXIS_BITS: exact while the voxel is no larger than the cell.
uint voxel_coordinate(int origin, uint cell_log2, float p, int k)
{
    int shift = int(cell_log2) - k;
    if (shift >= 0)
        return (uint(origin) << uint(shift)) + uint(int(floor(p * exp2(float(-k)))));
    uint m = uint(-shift);
    int q = origin >> m;
    int r = origin - (q << m);
    return uint(q) + uint(int(floor((float(r) * exp2(float(cell_log2)) + p) * exp2(float(-k)))));
}

// The key of the voxel of edge 2^k m at level `level` holding render-space `p`, with normal
// bucket `bucket`, under render origin `origin_cell` (w = cell_log2), as its low and high
// words.
public uint2 cache_key(int4 origin_cell, float3 p, int k, uint level, uint bucket)
{
    uint cell_log2 = uint(origin_cell.w);
    uint mask = (1u << CACHE_AXIS_BITS) - 1;
    uint x = voxel_coordinate(origin_cell.x, cell_log2, p.x, k) & mask;
    uint y = voxel_coordinate(origin_cell.y, cell_log2, p.y, k) & mask;
    uint z = voxel_coordinate(origin_cell.z, cell_log2, p.z, k) & mask;
    uint low = x | (y << CACHE_AXIS_BITS);
    uint high = (y >> (32 - CACHE_AXIS_BITS)) | (z << (2 * CACHE_AXIS_BITS - 32))
        | (level << (CACHE_LEVEL_SHIFT - 32)) | (bucket << (CACHE_BUCKET_SHIFT - 32));
    return uint2(low, high);
}

// Levels above 0 a scene's cache uses: voxels grow to the cell edge.
uint cache_max_level(WorldCacheGpu* c, SceneRoot* s)
{
    return uint(clamp(s.origin_cell.w - c.base_cell_log2, 0, int(CACHE_MAX_LEVEL)));
}

// The unclamped level of a point `distance` m from the nearest focus, between whose floor and
// the level above `cache_level`'s blend draw picks.
float cache_blend_level(WorldCacheGpu* c, float distance)
{
    return log2(max(distance, 1e-6) / c.lod_scale);
}

// The level a point `distance` m from the nearest focus reads for blend draw `u`.
uint cache_level(WorldCacheGpu* c, SceneRoot* s, float distance, float u)
{
    return uint(clamp(floor(cache_blend_level(c, distance) + u), 0.0, float(cache_max_level(c, s))));
}

// The cell of the surface at render-space `p` with normal `n`. `u.z` blends levels; `u.xy`
// jitter the point across one voxel in the tangent plane when `jitter` is set.
public CacheCell cache_cell(WorldCacheGpu* c, SceneRoot* s, float3 p, float3 n, float3 u, bool jitter)
{
    CacheCell cell;
    cell.level = cache_level(c, s, nearest_focus(s, p, c.focus), u.z);
    int k = c.base_cell_log2 + int(cell.level);
    cell.size = exp2(float(k));
    float3 q = p;
    if (jitter)
    {
        float3 t, b;
        orthonormal_basis(n, t, b);
        q += (t * (u.x - 0.5) + b * (u.y - 0.5)) * cell.size;
    }
    cell.key = cache_key(s.origin_cell, q, k, cell.level, normal_bucket(n));
    return cell;
}

// The first slot `key` may occupy, before masking to the capacity.
public uint cache_hash(uint2 key)
{
    return pcg(key.x ^ pcg(key.y));
}

// The check a slot holding `key` holds: neither 0 nor CACHE_TOMBSTONE.
public uint cache_check(uint2 key)
{
    return clamp(pcg(key.y ^ pcg(key.x ^ 0x68E31DA4)), 1u, CACHE_TOMBSTONE - 1);
}

// The slot of a table of `mask` + 1 slots whose checks are `checks` that holds `key`.
public bool slot_find(uint* checks, uint mask, uint2 key, out uint slot)
{
    uint home = cache_hash(key) & mask;
    uint check = cache_check(key);
    for (uint i = 0; i < CACHE_PROBE; i++)
    {
        slot = (home + i) & mask;
        uint held = checks[slot];
        if (held == check)
            return true;
        if (held == 0)
            break;
    }
    slot = 0;
    return false;
}

// The slot holding `key`, claiming the first empty or tombstone slot of its probe when none
// does; false when every slot of the probe holds another key. Inserts of one key claim slots
// in one order, so they meet in one slot.
public bool slot_insert(uint* checks, uint mask, uint2 key, out uint slot)
{
    if (slot_find(checks, mask, key, slot))
        return true;
    uint home = cache_hash(key) & mask;
    uint check = cache_check(key);
    for (uint i = 0; i < CACHE_PROBE; i++)
    {
        slot = (home + i) & mask;
        uint held = checks[slot];
        if (held == check)
            return true;
        if (held != 0 && held != CACHE_TOMBSTONE)
            continue;
        uint previous;
        InterlockedCompareExchange(checks[slot], held, check, previous);
        if (previous == held || previous == check)
            return true;
    }
    slot = 0;
    return false;
}

// Whether slot `slot`, a tombstone, may be emptied: no key lies past it within a probe, before
// an empty slot. Tombstones others empty at once only empty it sooner.
public bool sweeps(uint* checks, uint mask, uint slot)
{
    for (uint i = 1; i < CACHE_PROBE; i++)
    {
        uint held = checks[(slot + i) & mask];
        if (held == 0)
            return true;
        if (held != CACHE_TOMBSTONE)
            return false;
    }
    return true;
}

bool cache_find(WorldCacheGpu* c, uint2 key, out uint slot)
{
    return slot_find(c.checks, c.capacity_mask, key, slot);
}

bool cache_insert(WorldCacheGpu* c, uint2 key, out uint slot)
{
    return slot_insert(c.checks, c.capacity_mask, key, slot);
}

// Samples of history, to 1/256 of one: a share of a sample where a global light drop scaled it
// down, which the next samples outweigh.
public float cache_history(uint2 r)
{
    return float((r.y >> 8) & 0xFFFF) / 256.0;
}

// `history` as `cache_history` reads it back, rounded up so a cell with any history keeps some.
public uint cache_history_bits(float history)
{
    return min(uint(ceil(history * 256.0)), 0xFFFFu) << 8;
}

public bool cache_responsive_flag(uint2 r)
{
    return (r.y & CACHE_FLAG_RESPONSIVE) != 0;
}

// A cell's recent light (`LIGHT_FAST_RATE`): the fast mean of its frames' luminance and the RMS
// of their distance from it.
public struct LightChange
{
    float fast;
    float sigma;
}

// `x` >= 0 as a 16-bit code of its log2 in steps of 1/1024 octave from 2^-32 nits, 0 for 0: a
// step of 0.07% of the value, as fine for the dimmest light a cell holds as for the brightest,
// which saturates at 2^32 nits. Running means at `LIGHT_SIGMA_RATE` move by less than a half
// float's or a bfloat16's step near their target and would stall there.
uint light_code(float x)
{
    return x > 0.0 ? uint(clamp(round((log2(x) + 32.0) * 1024.0), 1.0, 65535.0)) : 0;
}

float from_light_code(uint c)
{
    return c == 0 ? 0.0 : exp2(float(c) / 1024.0 - 32.0);
}

// The change a cell held, as `pack_light_change` packs it.
public LightChange unpack_light_change(uint w)
{
    LightChange c = { from_light_code(w & 0xffff), from_light_code(w >> 16) };
    return c;
}

public uint pack_light_change(LightChange c)
{
    return light_code(c.fast) | (light_code(c.sigma) << 16);
}

// Whether luminance `now` stands off a cell's resolved `before` by more than
// `LIGHT_CHANGE_SHARE` of it and by more than noise of variance `noise2`.
bool departs(float now, float before, float noise2)
{
    float d = now - before;
    return abs(d) > LIGHT_CHANGE_SHARE * before && d * d > noise2;
}

// Whether the light of a cell whose resolved luminance is `before` has changed.
public bool light_changed(LightChange c, float before)
{
    return departs(c.fast, before, LIGHT_CHANGE_NOISE * c.sigma * c.sigma);
}

// `c` after a frame of luminance `now` that moved the resolved estimate by `moved` of the way to
// it: the fast mean moves at least as far, so a frame that sways the estimate more than the fast
// mean (many samples against little history) can't trip `light_changed` on its own.
public LightChange light_change_after(LightChange c, float now, float moved)
{
    float e = now - c.fast;
    c.sigma = sqrt(lerp(c.sigma * c.sigma, e * e, LIGHT_SIGMA_RATE));
    c.fast = lerp(c.fast, now, max(LIGHT_FAST_RATE, moved));
    return c;
}

// How a reconstruction's history holds a cell's light (`SlowLight`): a running mean of the cell's
// frames' luminance at rate 1 / (`LIGHT_SLOW_FRAMES` + 1), taken as how fast such a history follows
// the light, the mean of all its frames before it has that many, and unscaled by the global
// light's falls. `spread` is the RMS of the cell's recent light (`LightChange.fast`) about it, a
// running mean in the same way. Once `LIGHT_DEPART_FRAMES` frames have set the spread, the recent
// light departs from the slow light where it stands off by more than `LIGHT_CHANGE_SHARE` of it
// and by more than `LIGHT_DEPART_SPREADS` spreads: the frame's change share is their difference
// over the larger, which tells the reconstruction to take that much of the frame over its
// history, so the slow light moves that far toward the recent light too. A departing frame counts
// toward the spread as one `LIGHT_HELD_SPREADS` spreads off, so rare bright samples widen it
// while a change barely does, and the spread then scales with the slow light, as noise scales
// with the light.
static const uint LIGHT_SLOW_FRAMES = 15;
static const float LIGHT_DEPART_SPREADS = 3.0;
static const float LIGHT_HELD_SPREADS = 2.0;
static const uint LIGHT_DEPART_FRAMES = 8;

public struct SlowLight
{
    float slow;
    float spread;               // RMS
    uint frames;                // since the cell's first, saturating at `LIGHT_SLOW_FRAMES`
}

// Bits 0-15: `light_code` of `slow`; 16-27: its code of `spread` over 16, rounded; 28-31: `frames`.
public SlowLight unpack_slow_light(uint w)
{
    SlowLight l = { from_light_code(w & 0xffff), from_light_code(((w >> 16) & 0xfff) << 4), w >> 28 };
    return l;
}

public uint pack_slow_light(SlowLight l)
{
    return light_code(l.slow) | (min((light_code(l.spread) + 8) >> 4, 0xfffu) << 16) | (l.frames << 28);
}

// The slow light of a new cell of luminance `now`.
public SlowLight new_slow_light(float now)
{
    SlowLight l = { now, 0.0, 0 };
    return l;
}

// `l` after a frame of luminance `now` that left the cell's recent light at `fast`, and the
// frame's change share.
public float slow_light_after(inout SlowLight l, float now, float fast)
{
    l.frames = min(l.frames + 1, LIGHT_SLOW_FRAMES);
    l.slow = lerp(l.slow, now, 1.0 / float(l.frames + 1));
    float d = fast - l.slow;
    if (l.frames < LIGHT_DEPART_FRAMES || !departs(fast, l.slow, LIGHT_DEPART_SPREADS * LIGHT_DEPART_SPREADS * l.spread * l.spread))
    {
        l.spread = sqrt(lerp(l.spread * l.spread, d * d, 1.0 / float(l.frames)));
        return 0.0;
    }
    float share = abs(d) / max(fast, l.slow);
    float held = LIGHT_HELD_SPREADS * l.spread;
    l.spread = sqrt(lerp(l.spread * l.spread, held * held, 1.0 / float(l.frames)));
    float before = l.slow;
    l.slow = lerp(l.slow, fast, share);
    // A cell dark until now has no spread to scale.
    if (before > 0.0)
        l.spread *= l.slow / before;
    return share;
}

// The bits of `resolved.y` that hold change share `share`.
public uint cache_change_bits(float share)
{
    return uint(round(share * 127.0)) << 25;
}

// The change share of slot `slot` as the frame's resolve left it.
public float slot_change(WorldCacheGpu* c, uint slot)
{
    return float(c.resolved[slot].y >> 25) * (1.0 / 127.0);
}

// `slot_change` of cell `key`'s slot; 0 for no cell.
float cache_change(WorldCacheGpu* c, uint2 key)
{
    uint slot;
    return cache_find(c, key, slot) ? slot_change(c, slot) : 0.0;
}

// The change share of the surface at render-space `p` with geometric normal `n` (`SlowLight`), as
// the cells an update path's vertex there adds to measure it: those of the two levels its level
// draw blends, by the share of draws each takes. It lags the frame by one: the resolve measures
// the frame before's samples, whole.
public float cache_surface_change(WorldCacheGpu* c, SceneRoot* s, float3 p, float3 n)
{
    float level = cache_blend_level(c, nearest_focus(s, p, c.focus));
    float top = float(cache_max_level(c, s));
    uint lower = uint(clamp(floor(level), 0.0, top));
    uint upper = uint(clamp(floor(level) + 1.0, 0.0, top));
    uint bucket = normal_bucket(n);
    float below = cache_change(c, cache_key(s.origin_cell, p, c.base_cell_log2 + int(lower), lower, bucket));
    if (upper == lower)
        return below;
    float above = cache_change(c, cache_key(s.origin_cell, p, c.base_cell_log2 + int(upper), upper, bucket));
    return lerp(below, above, frac(level));
}

public float3 cache_radiance(uint2 r)
{
    return unpack_rgb9e5(r.x) * (1.0 / CACHE_STORE_SCALE);
}

// Adds 1 to `*p` where `count`, one atomic per lane: on 621.01 a wave-summed add after a
// raygen's reorder loses the device.
public void count_add(uint* p, bool count)
{
    if (count)
        InterlockedAdd(*p, 1u);
}

// Adds one sample of E / pi to cell `key`, claiming the cell when it is new. Samples that are
// not finite are dropped, negative channels taken as 0, and samples brighter than
// `CACHE_FIREFLY_RATIO` times a settled cell's luminance scaled down to it.
public void cache_add(WorldCacheGpu* c, uint2 key, float3 sample)
{
    bool valid = all(isfinite(sample));
    sample = max(sample, float3(0.0));
    uint slot = 0;
    bool stored = valid && cache_insert(c, key, slot);
    count_add(c.counters + COUNT_UPDATES, valid);
    count_add(c.counters + COUNT_OVERFLOWS, valid && !stored);
    if (!stored)
        return;
    uint2 r = c.resolved[slot];
    float cap = CACHE_FIREFLY_RATIO * luminance_rec2020(cache_radiance(r));
    bool settled = cache_history(r) >= CACHE_RESPONSIVE_SAMPLES && !cache_responsive_flag(r);
    if (settled && cap > 0.0)
    {
        float y = luminance_rec2020(sample);
        if (y > cap)
            sample *= cap / y;
    }
    uint* a = (uint*)(c.accumulated + slot);
    float* f = (float*)a;
    atomic_add_f32(f, sample.r);
    atomic_add_f32(f + 1, sample.g);
    atomic_add_f32(f + 2, sample.b);
    InterlockedAdd(a[3], 1u);
}

// The resolved E / pi of `key`'s cell; false when the cell is absent or has no history yet.
bool cache_read(WorldCacheGpu* c, uint2 key, out float3 radiance)
{
    radiance = float3(0.0);
    uint slot;
    bool found = cache_find(c, key, slot);
    uint2 r = found ? c.resolved[slot] : uint2(0);
    found = found && cache_history(r) > 0;
    if (found)
        radiance = cache_radiance(r);
    return found;
}

// `cache_read` by a path that may end there, counted as one query.
public bool cache_lookup(WorldCacheGpu* c, uint2 key, out float3 radiance)
{
    bool found = cache_read(c, key, radiance);
    count_add(c.counters + COUNT_QUERIES, true);
    count_add(c.counters + COUNT_HITS, found);
    return found;
}

// A cell holds light by albedo alone, as a Lambertian surface scatters it, which a surface that
// scatters through narrow lobes does not: what it sends on follows the light around its mirror
// direction. Paths end in the cache only at surfaces that draw less than `CACHE_NARROW_SHARE` of
// their directions from lobes narrower than `CACHE_BROAD_SPREAD` (`Bsdf.narrow_share`), but at
// their last bounce, which ends in the cache whatever it meets. The draws favor glossy lobes by
// up to twice their albedo, less the rougher they are, so half the draws is a third to nearly half
// of the albedo: an isotropic metal smoother than roughness 0.71 is narrow (an anisotropic one by
// its narrower axis, after the coat and fuzz widen it), and so is a dielectric whose diffuse
// albedo is below about twice its specular one, as a light paint or plastic's is at grazing views.
// A lobe as wide as `CACHE_BROAD_SPREAD` (alpha 0.5) mixes enough of the hemisphere's light that
// the cell's mean stands in for it.
static const float CACHE_BROAD_SPREAD = 1.0;
static const float CACHE_NARROW_SHARE = 0.5;

// Whether a path may end in the cache at a surface prepared as `b`: one that scatters mostly
// through broad lobes.
public bool cache_takes(Bsdf b)
{
    return b.narrow_share(CACHE_BROAD_SPREAD) < CACHE_NARROW_SHARE;
}

// The albedo a cell's E / pi scales by for a surface of lobe albedos `a` and parameters `p`:
// every reflection lobe, the subsurface share taken as diffuse reflection of its color.
public float3 cache_albedo(LobeAlbedo a, BsdfParams p)
{
    return a.diffuse + a.specular + a.subsurface * p.subsurface_color;
}

// Irradiance at a surface at render-space `position` with normal `normal`, from the cache:
// 0 where no resolved cell covers it. Draws one sampler dimension.
float3 world_cache_irradiance(WorldCacheGpu* c, SceneRoot* s, float3 position, float3 normal, inout Sampler rng)
{
    CacheCell cell = cache_cell(c, s, position, normal, rng.next4().xyz, true);
    float3 radiance;
    cache_read(c, cell.key, radiance);
    return radiance * PI;
}

// Irradiance on both faces of a plane at render-space `position` with normal `axis`, from
// the cache: what a two-sided particle or a point in a medium facing `axis` receives. A face
// no resolved cell covers adds 0. Draws two sampler dimensions.
public float3 particle_irradiance(WorldCacheGpu* c, SceneRoot* s, float3 position, float3 axis, inout Sampler rng)
{
    return world_cache_irradiance(c, s, position, axis, rng) + world_cache_irradiance(c, s, position, -axis, rng);
}

// The scene's global light: directional illuminance at the first focus plus the dome's
// irradiance on a plane facing it, lux.
public float global_light(SkyStats sky)
{
    return luminance_rec2020(sky.directional.rgb) + PI * sky.dome_luminance;
}
