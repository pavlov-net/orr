// The world cache: one hash grid of radiance cells per scene. A cell holds the incident
// radiance over the hemisphere of its normal bucket, as E / pi: the light a surface of
// albedo 1 there scatters, so surfaces of every material in a cell share it. Update paths
// add samples to cells; the scene pass blends each frame's samples into the resolved value
// and evicts cells left without samples; path vertices read resolved cells to end paths. Each
// sample also reaches the two cells above its own, twice and four times as large, which stand in
// for a cell that has too few samples yet.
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
import orr_scene.scene_may;
import orr_scene.tables;
import orr_scene.view;
import orr_lighting.bsdf;
import orr_lighting.specialize;

// Slots a key may occupy from its home slot on.
static const uint CACHE_PROBE = 8;

// The check of a slot whose cell was evicted, which no key's check equals.
public static const uint CACHE_TOMBSTONE = 0xffffffff;

// Key bits: 19 per voxel axis (coordinates wrap at 2^19 voxels), the level, then the
// normal bucket. Buckets of parts (`cache_split_bucket`) keep 18 per axis, under one of their part's
// three.
static const uint CACHE_AXIS_BITS = 19;
static const uint CACHE_LEVEL_SHIFT = 57;
static const uint CACHE_BUCKET_SHIFT = 61;
public static const uint CACHE_MAX_LEVEL = 15;

// Resolved radiance is stored as rgb9e5 of E / pi x 2^-8: 1.5e-5 to 1.7e7 nits.
public static const float CACHE_STORE_SCALE = 1.0 / 256.0;

// Samples of history a responsive cell keeps, and the least any cell keeps but for a while after the
// global light fell (`CACHE_FALL_SHARE`) and as lights change (`CACHE_FORGOTTEN_SAMPLES`). A cell
// that holds as many has settled (`WorldCacheGpu.settles`).
[Host] public static const float CACHE_RESPONSIVE_SAMPLES = 8.0;
// How many cells above its own a sample also adds to (`cache_add_up`). They stand in for a cell that
// has yet to settle (`cache_read_up`), as ORCA reads the smallest of its multi-scale voxels that
// holds light.
public static const uint CACHE_UP_LEVELS = 2;
static const uint CACHE_UP_STREAM = 0x5F356495;

// Points in the medium of a dielectric's interior have cells of their own, whose light comes from
// every side: the mean radiance there, which a medium of albedo 1 scatters. Bucket 7 holds all of
// it, and its parts of bit 0, which no normal has, what readers that walk to the lights themselves
// don't find (`cache_medium_indirect`, `CacheUpdate`). A part's other two bits are the lowest of the
// interior's material: light keeps to its side of a wall between two media in one voxel but where
// their materials share them. Light in a medium varies over its mean free path rather than over a
// surface's detail, so these cells are this many levels above a surface's there.
static const uint CACHE_MEDIUM_LEVELS = 3;
static const uint CACHE_BUCKET_ALL = 7;
// The parts of one sample that a cell's count adds up (`cache_add`).
public static const uint CACHE_SAMPLE_PARTS = 256;
// A steady cell's samples reach each cell above it in one of this many frames (`cache_add_up`).
static const uint CACHE_UP_FRAMES = 4;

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
public static const float LIGHT_CHANGE_SHARE = 0.15;
static const float LIGHT_CHANGE_NOISE = 1.25;

// A fall of the global light dims every cell, which is wrong for those lit by other light. They
// feed on each other's light, so each takes in the others' recovery only as its own old samples
// go. While the falls of late took more than LIGHT_CHANGE_SHARE of the light, cells keep
// CACHE_FALL_SHARE of the samples that settle one, so paths that can go on past them do. A frame
// keeps CACHE_FALL_KEEP of that share: a sunset's holds for about 60 frames after it, and the slow
// fall of an afternoon's light never reaches it.
public static const float CACHE_FALL_SHARE = 0.5;
public static const float CACHE_FALL_KEEP = 31.0 / 32.0;
// Samples of history every cell keeps in the frame that lights of the scene change: their share of a
// cell's light is unknown, and a cell sees the change late in its own samples, since the change also
// raises their noise. So paths go on past every cell until its new samples settle it, and only those
// that must end there take its old light, which its next sample outweighs. For the
// CACHE_ANEW_FRAMES after such a frame CACHE_ANEW_SAMPLES settle a cell, since paths that go on past
// every cell cost more. So few must outweigh its old light even where that was tens of times
// brighter. A cache emptied since the change has no old light, and its cells settle as usual.
public static const float CACHE_FORGOTTEN_SAMPLES = 1.0 / 32.0;
[Host] public static const float CACHE_ANEW_SAMPLES = 2.0;
[Host] public static const uint CACHE_ANEW_FRAMES = 60;

// Set in `resolved.y` where the cell's light has changed (`light_changed`) as its last resolve
// left it.
public static const uint CACHE_FLAG_RESPONSIVE = 1u << 24;

// How many of a cell's edges a ray must be longer than for its path to end there. Within them the
// light its start takes depends on where in the cell the ray lands, which the cell's mean hides: a
// lit floor's light would reach a wall past the shadow at its foot. Longer than a voxel's diagonal,
// so the ray reaches a voxel other than its start's.
public static const float CACHE_MIN_RAY_CELLS = 3.0;

// `WorldCacheGpu.counters`, by index. The views of a frame count the cache lookups that may end a
// path and found no resolved cell, those that found one, update samples, and samples that found no
// slot, in their own cells or those above; the resolve counts occupied and evicted cells, and keeps
// the scene's global light estimate it last saw, the scale it applied and the share of the light its
// falls took lately (`CACHE_FALL_KEEP`), as f32 bits. Under sparse paths the views count the bounce
// hits that may end in the cache and those that did.
public static const uint COUNT_MISSES = 0;
public static const uint COUNT_HITS = 1;
public static const uint COUNT_UPDATES = 2;
public static const uint COUNT_OVERFLOWS = 3;
public static const uint COUNT_OCCUPIED = 4;
public static const uint COUNT_EVICTED = 5;
public static const uint COUNT_LIGHT_ESTIMATE = 6;
public static const uint COUNT_RESCALE = 7;
public static const uint COUNT_SPARSE_CANDIDATES = 8;
public static const uint COUNT_SPARSE_ENDS = 9;
public static const uint COUNT_FALL = 10;
[Host] public static const uint COUNTERS = 11;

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
    uint sparse_candidates;
    uint sparse_ends;
}

// How many of the views' walks through solid glass from one place toward one light found it.
public struct WalkCount
{
    // Which of the places and lights that share it it is of (WALK_KEY), then how many walked and how
    // many of those found their light, 10 bits each.
    uint total;
    // The frame's walks, which the scene pass adds to `total` (`fold_walks`): the greatest key of
    // those that walked, how many did and how many found their light.
    uint key;
    uint walks;
    uint found;
}

[Host] public static const uint CELLS_PER_WALK_COUNT = 4;

// One scene's cache for one frame. Cell i is `checks[i]`, `accumulated[i]`, `resolved[i]`,
// `change[i]` and a quarter of a `WalkCount`: 36 B, and `premultiplied_accumulated[i]` and
// `premultiplied[i]` where the cache keeps premultiplied light: 24 B more.
public struct WorldCacheGpu
{
    uint* checks;                // the check of the cell's key; 0 = empty
    // f32 bits of the frame's summed samples, and how many arrived, in parts of one
    // (CACHE_SAMPLE_PARTS); cleared by the resolve.
    uint4* accumulated;
    // x: rgb9e5 of E / pi x CACHE_STORE_SCALE. y: frames since the last sample (bits 0-7),
    // samples of history in 1/256ths (8-23, `cache_history`), CACHE_FLAG_RESPONSIVE.
    uint2* resolved;
    // The cell's `LightChange` (`pack_light_change`); read and written by the resolve.
    uint* change;
    // Null, or the same light premultiplied by the albedo of the surfaces that sent it, which a
    // view's sparse paths read at a hit they do not shade: the frame's summed samples (f32 bits,
    // their count in `accumulated`), and rgb9e5 of the light x CACHE_STORE_SCALE in y, blended and
    // evicted with the cell's E / pi. x: `checks[i]` as the last resolve left it, but
    // CACHE_TOMBSTONE for a cell yet to settle.
    uint4* premultiplied_accumulated;
    uint2* premultiplied;
    uint* counters;              // COUNT_*
    WalkCount* walks;            // one for every CELLS_PER_WALK_COUNT cells
    float3 focus;                // render space: the levels' focus before the scene has one
    float lod_scale;
    uint capacity_mask;
    int base_cell_log2;
    // The samples of history a cell settles with: CACHE_RESPONSIVE_SAMPLES, or CACHE_ANEW_SAMPLES for a
    // while after lights changed, unless the cache was emptied since.
    float settles;
    // Frames without a sample from which a path's first vertex adds to any cell (`cache_add`).
    uint idle;
}

// A cell of the cache: its key, level and voxel edge.
public struct CacheCell
{
    uint2 key;
    uint carry;                  // the bits of its coordinates the key leaves out (`cache_key`)
    uint level;
    float size;                  // m
}

// What stands for the normal of the first strand of hair that a path meets straight off another, along
// `dir`: a vector of components CACHE_DEEP long with the signs of `dir`. View paths end in the cells
// it picks, which hold only the light that update paths found from such a strand on. Light falls off so
// fast into fur that the mean over all of a cell's strands is wrong for the ones paths reach, but the
// mean over the strands they reach at the same step is right. Each octant of `dir` has cells of its
// own, since hair scatters forward: a path on its way out to the light finds more of it than one that
// goes in at the same place, and the two come from different parts of the picture.
public float3 cache_deep_normal(float3 dir)
{
    return select(dir < 0.0, float3(-CACHE_DEEP), float3(CACHE_DEEP));
}
static const float CACHE_DEEP = 2.0;

// How many levels below the base cell those cells start: strands lie so close that a base cell
// holds a whole coat of fur seen from near by.
static const int CACHE_DEEP_LEVELS = 5;

// Whether `n` is of `cache_deep_normal`.
public bool cache_deep(float3 n)
{
    return may2(MAY2_HAIR) && abs(n.x) == CACHE_DEEP;
}

// The normal bucket of `n`: its dominant axis and sign, 1 to 6, 7 where `n` is 0, of a strand of
// hair, which takes light from every side, and 0 where it is of `cache_deep_normal`, with its octant
// from CACHE_OCTANT_SHIFT on. Axis-aligned surfaces whose normals wobble around a zero component stay
// in one bucket.
public uint normal_bucket(float3 n)
{
    if (cache_deep(n))
        return cache_octant(n) << CACHE_OCTANT_SHIFT;
    float3 a = abs(n);
    uint axis = a.x >= a.y && a.x >= a.z ? 0 : a.y >= a.z ? 1 : 2;
    if (n[axis] == 0.0)
        return 7;
    return 1 + axis * 2 + (n[axis] < 0.0 ? 1 : 0);
}

static const uint CACHE_OCTANT_SHIFT = 3;

// The octant `n` lies in: bit k is set where axis k is below 0.
uint cache_octant(float3 n)
{
    return (n.x < 0.0 ? 1 : 0) | (n.y < 0.0 ? 2 : 0) | (n.z < 0.0 ? 4 : 0);
}

// A bit of octant `octant` per axis.
uint3 octant_axes(uint octant)
{
    return (uint3(octant) >> uint3(0, 1, 2)) & 1;
}

// Whether normal bucket `bucket` is of `cache_deep_normal`.
bool cache_deep_bucket(uint bucket)
{
    return may2(MAY2_HAIR) && (bucket & 7) == 0;
}

// Whether normal bucket `bucket` has 8 parts, whose number it holds from CACHE_OCTANT_SHIFT on: the
// octants of `cache_deep_normal`, and the parts of a medium's light.
bool cache_split_bucket(uint bucket)
{
    return (may2(MAY2_HAIR) || may(MAY_SCATTERING)) && ((bucket + 1) & 7) <= 1;
}

// The bits of each voxel coordinate that keys of normal bucket `bucket` keep.
uint cache_axis_bits(uint bucket)
{
    return cache_split_bucket(bucket) ? CACHE_AXIS_BITS - 1 : CACHE_AXIS_BITS;
}

// The voxel coordinate along one axis of render-space `p` for a render origin at cell
// `origin` of edge 2^cell_log2 m and voxels of edge 2^k m, modulo 2^32, of which keys keep
// CACHE_AXIS_BITS, exact while the voxel is no larger than the cell, and in `t` how far through its
// voxel the point lies.
uint voxel_coordinate(int origin, uint cell_log2, float p, int k, out float t)
{
    int shift = int(cell_log2) - k;
    if (shift >= 0)
    {
        float q = p * exp2(float(-k));
        t = q - floor(q);
        return (uint(origin) << uint(shift)) + uint(int(floor(q)));
    }
    uint m = uint(-shift);
    int q = origin >> m;
    int r = origin - (q << m);
    float s = (float(r) * exp2(float(cell_log2)) + p) * exp2(float(-k));
    t = s - floor(s);
    return uint(q) + uint(int(floor(s)));
}

// The key of the voxel of edge 2^k m at level `level` holding render-space `p`, with normal
// bucket `bucket`, under render origin `origin_cell` (w = cell_log2), as its low and high
// words.
public uint2 cache_key(int4 origin_cell, float3 p, int k, uint level, uint bucket)
{
    uint carry;
    return cache_key(origin_cell, p, k, level, bucket, carry);
}

// `voxel_coordinate` along each axis for the render origin at `origin_cell`.
uint3 cache_voxel(int4 origin_cell, float3 p, int k, out float3 t)
{
    uint cell_log2 = uint(origin_cell.w);
    uint3 v;
    v.x = voxel_coordinate(origin_cell.x, cell_log2, p.x, k, t.x);
    v.y = voxel_coordinate(origin_cell.y, cell_log2, p.y, k, t.y);
    v.z = voxel_coordinate(origin_cell.z, cell_log2, p.z, k, t.z);
    return v;
}

// `cache_key`, and in `carry` the two bits of each voxel coordinate past the `cache_axis_bits` the
// key keeps (x in bits 0-1, y 2-3, z 4-5), which `cache_key_up` needs.
public uint2 cache_key(int4 origin_cell, float3 p, int k, uint level, uint bucket, out uint carry)
{
    float3 t;
    return pack_cache_key(cache_voxel(origin_cell, p, k, t), level, bucket, carry);
}

// `cache_key` of voxel coordinates `v`.
uint2 pack_cache_key(uint3 v, uint level, uint bucket, out uint carry)
{
    uint3 past = (v >> cache_axis_bits(bucket)) & 3;
    carry = past.x | (past.y << 2) | (past.z << 4);
    return pack_cache_key(v, level, bucket);
}

// The key of voxel coordinates `v`, of which it keeps `cache_axis_bits`, at level `level` with
// normal bucket `bucket`.
uint2 pack_cache_key(uint3 v, uint level, uint bucket)
{
    uint bits = cache_axis_bits(bucket);
    v &= (1u << bits) - 1;
    if (cache_split_bucket(bucket))
        v |= octant_axes(bucket >> CACHE_OCTANT_SHIFT) << bits;
    uint low = v.x | (v.y << CACHE_AXIS_BITS);
    uint high = (v.y >> (32 - CACHE_AXIS_BITS)) | (v.z << (2 * CACHE_AXIS_BITS - 32))
        | (level << (CACHE_LEVEL_SHIFT - 32)) | ((bucket & 7) << (CACHE_BUCKET_SHIFT - 32));
    return uint2(low, high);
}

// The key of the voxel `up` (at most 2) levels above `key`'s that holds it, as ORCA's downrez
// finds a voxel's parent: each coordinate halved per level, rounding down, since a level's
// coordinates are a point's floor at its voxel size. `carry` holds the bits of the coordinates the
// key left out (`cache_key`), so the key is the one `cache_key` gives the parent, anywhere.
public uint2 cache_key_up(uint2 key, uint carry, uint up)
{
    uint mask = (1u << CACHE_AXIS_BITS) - 1;
    uint3 v;
    v.x = key.x & mask;
    v.y = ((key.x >> CACHE_AXIS_BITS) | (key.y << (32 - CACHE_AXIS_BITS))) & mask;
    v.z = (key.y >> (2 * CACHE_AXIS_BITS - 32)) & mask;
    uint level = (key.y >> (CACHE_LEVEL_SHIFT - 32)) & CACHE_MAX_LEVEL;
    uint bucket = key.y >> (CACHE_BUCKET_SHIFT - 32);
    uint bits = cache_axis_bits(bucket);
    if (cache_split_bucket(bucket))
    {
        uint3 octant = v >> bits;
        bucket |= (octant.x | (octant.y << 1) | (octant.z << 2)) << CACHE_OCTANT_SHIFT;
        v &= (1u << bits) - 1;
    }
    v |= (uint3(carry, carry >> 2, carry >> 4) & 3) << bits;
    return pack_cache_key(v >> up, level + up, bucket);
}

// Whether `key` names the cell whose key is `fed.xy` and whose key left out the bits `fed.z`, or one
// of the CACHE_UP_LEVELS cells above it: those `cache_add_up` adds to. False where `fed` is 0.
public bool cache_key_over(uint2 key, uint3 fed)
{
    uint level = (key.y >> (CACHE_LEVEL_SHIFT - 32)) & CACHE_MAX_LEVEL;
    uint levels = level - ((fed.y >> (CACHE_LEVEL_SHIFT - 32)) & CACHE_MAX_LEVEL);
    return levels <= CACHE_UP_LEVELS && all(key == cache_key_up(fed.xy, fed.z, levels));
}

// Whether `key` is of a cell of `cache_deep_normal`.
public bool cache_deep_key(uint2 key)
{
    return cache_deep_bucket(key.y >> (CACHE_BUCKET_SHIFT - 32));
}

// Log2 of the voxel edge in m at level 0 of the cells of normal bucket `bucket`.
int cache_base_log2(WorldCacheGpu* c, uint bucket)
{
    return c.base_cell_log2 - (cache_deep_bucket(bucket) ? CACHE_DEEP_LEVELS : 0);
}

// Levels above 0 a scene's cache uses for cells of edge 2^base m at level 0: voxels grow to the cell
// edge.
uint cache_max_level(SceneRoot* s, int base)
{
    return uint(clamp(s.origin_cell.w - base, 0, int(CACHE_MAX_LEVEL)));
}

// The level a point `distance` m from the nearest focus reads in cells of edge 2^base m at level 0 for
// blend draw `u`.
uint cache_level(WorldCacheGpu* c, SceneRoot* s, int base, float distance, float u)
{
    return uint(clamp(floor(cache_level_between(c, base, distance) + u), 0.0, float(cache_max_level(s, base))));
}

// The level at which that point lies between two, before their bounds.
float cache_level_between(WorldCacheGpu* c, int base, float distance)
{
    return log2(max(distance, 1e-6) / c.lod_scale) + float(c.base_cell_log2 - base);
}

// The codes of a normal of 0 and, under its octant, of `cache_deep_normal`: no direction's holds
// snorm16's second -1.
static const uint CACHE_NO_NORMAL = 0x80008000;
static const uint CACHE_DEEP_CODE = 0x80000000;

// The normal `n` of a cell's surface, 0 or of `cache_deep_normal` where it is a strand of hair, as a
// path's words hold it.
public uint cache_normal_encode(float3 n)
{
    if (cache_deep(n))
        return CACHE_DEEP_CODE | cache_octant(n);
    return may2(MAY2_HAIR) && all(n == 0.0) ? CACHE_NO_NORMAL : oct_encode_snorm16(n);
}

public float3 cache_normal_decode(uint e)
{
    if (may2(MAY2_HAIR) && (e & ~7u) == CACHE_DEEP_CODE)
        return cache_deep_normal(select(octant_axes(e) != 0, float3(-1.0), float3(1.0)));
    return may2(MAY2_HAIR) && e == CACHE_NO_NORMAL ? float3(0.0) : oct_decode_snorm16(e);
}

// Where `u` jitters a point across a voxel of edge 1 in the tangent plane of normal `n`, for a strand
// of hair the plane of x and y.
float3 cache_jitter(float3 n, float2 u)
{
    float3 t, b;
    orthonormal_basis(cache_deep(n) ? float3(0.0) : n, t, b);
    return t * (u.x - 0.5) + b * (u.y - 0.5);
}

// The cell of the surface at render-space `p` with normal `n`. `u.z` blends levels; `u.xy`
// jitter the point across one voxel in the tangent plane when `jitter` is set.
public CacheCell cache_cell(WorldCacheGpu* c, SceneRoot* s, float3 p, float3 n, float3 u, bool jitter)
{
    CacheCell cell;
    uint bucket = normal_bucket(n);
    int base = cache_base_log2(c, bucket);
    cell.level = cache_level(c, s, base, nearest_focus(s, p, c.focus), u.z);
    int k = base + int(cell.level);
    cell.size = exp2(float(k));
    float3 q = p;
    if (jitter)
    {
        q += cache_jitter(n, u.xy) * cell.size;
    }
    cell.key = cache_key(s.origin_cell, q, k, cell.level, bucket, cell.carry);
    return cell;
}

// The cell `up` levels above `cell`'s at render-space `p` with normal `n`, with `u` jittering the
// point across one of its voxels in the tangent plane as `cache_cell` does (0.5 for none); false
// where that lies past the top level.
public bool cache_cell_up(WorldCacheGpu* c, SceneRoot* s, CacheCell cell, float3 p, float3 n, uint up, float2 u, out CacheCell coarse)
{
    coarse = cell;
    uint bucket = normal_bucket(n);
    uint level = cell.level + up;
    int base = cache_base_log2(c, bucket);
    if (level > cache_max_level(s, base))
        return false;
    int k = base + int(level);
    coarse.level = level;
    coarse.size = exp2(float(k));
    float3 q = p + cache_jitter(n, u) * coarse.size;
    coarse.key = cache_key(s.origin_cell, q, k, level, bucket, coarse.carry);
    return true;
}

// The level of the cell of a point in a medium `distance` m from the nearest focus, `u` blending
// levels.
uint cache_medium_level(WorldCacheGpu* c, SceneRoot* s, float distance, float u)
{
    uint level = cache_level(c, s, c.base_cell_log2, distance, u);
    return min(level + CACHE_MEDIUM_LEVELS, cache_max_level(s, c.base_cell_log2));
}

// The normal bucket of the cells of all the light in the interior of material `medium`.
uint cache_medium_bucket(uint medium)
{
    return CACHE_BUCKET_ALL | ((medium & 3) << (CACHE_OCTANT_SHIFT + 1));
}

// The cell of all the light at render-space `p` in the interior of material `medium`. `u.w` blends
// levels, and `u.xyz` jitter the point across one voxel when `jitter` is set.
public CacheCell cache_medium_cell(WorldCacheGpu* c, SceneRoot* s, float3 p, uint medium, float4 u, bool jitter)
{
    CacheCell cell;
    cell.level = cache_medium_level(c, s, nearest_focus(s, p, c.focus), u.w);
    int k = c.base_cell_log2 + int(cell.level);
    cell.size = exp2(float(k));
    float3 q = jitter ? p + (u.xyz - 0.5) * cell.size : p;
    cell.key = cache_key(s.origin_cell, q, k, cell.level, cache_medium_bucket(medium), cell.carry);
    return cell;
}

// Whether an interior's medium of extinction `sigma_t` scatters light at render-space `p` in cells
// that resolve it: no wider than its mean free path.
public bool cache_medium_resolves(WorldCacheGpu* c, SceneRoot* s, float3 p, float3 sigma_t)
{
    uint level = cache_medium_level(c, s, nearest_focus(s, p, c.focus), 0.5);
    return max_component(sigma_t) * exp2(float(c.base_cell_log2 + int(level))) <= 1.0;
}

// The key of the cell of the indirect part of the light of `key`'s, a cell of all the light at a
// point in a medium.
public uint2 cache_medium_indirect_key(uint2 key)
{
    return uint2(key.x | (1u << (CACHE_AXIS_BITS - 1)), key.y);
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

// Whether a cell of `history` samples has settled, so that paths may end in it.
public bool cache_settled(WorldCacheGpu* c, float history)
{
    return history >= c.settles;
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

// Whether the light of a cell whose resolved luminance is `before` has changed.
public bool light_changed(LightChange c, float before)
{
    float d = abs(c.fast - before);
    return d > LIGHT_CHANGE_SHARE * before && d * d > LIGHT_CHANGE_NOISE * c.sigma * c.sigma;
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

// Adds one sample of E / pi to cell `key` from a surface of albedo `albedo` (as `IBsdf.mean_albedo`
// gives it), claiming the cell when it is new. Samples that are not finite are dropped, and negative
// channels taken as 0. None is cut for its brightness: in deep shade most of the light arrives in
// rare samples hundreds of times a cell's mean. Where the cache keeps premultiplied light, the
// sample times `albedo` adds to that, from every pipeline whether or not it runs sparse paths, as
// the resolve divides it by the cell's whole count. The sample weighs `parts` of CACHE_SAMPLE_PARTS
// of one, and adds to COUNT_UPDATES where it `counts`. One that `fills` is left out of a cell with
// CACHE_RESPONSIVE_SAMPLES of history that had a sample in the last `idle` frames: a path's first
// vertex is seen from the camera, often at a flat angle where a floor shows little of the light it
// sends up, while the paths that end in its cell come as the bounces that feed it do, from every
// side. Says whether the cell is steady: it has as much history, and its light isn't changing.
public bool cache_add(WorldCacheGpu* c, uint2 key, float3 sample, float3 albedo, uint parts = CACHE_SAMPLE_PARTS, bool counts = true, bool fills = false)
{
    bool valid = all(isfinite(sample));
    sample = max(sample, float3(0.0));
    uint slot = 0;
    bool stored = valid && cache_insert(c, key, slot);
    count_add(c.counters + COUNT_UPDATES, valid && counts);
    count_add(c.counters + COUNT_OVERFLOWS, valid && !stored);
    if (!stored)
        return false;
    uint2 r = c.resolved[slot];
    bool filled = cache_history(r) >= CACHE_RESPONSIVE_SAMPLES;
    bool steady = filled && !cache_responsive_flag(r);
    if (fills && filled && (r.y & 0xFF) < c.idle)
        return steady;
    sample *= float(parts) / float(CACHE_SAMPLE_PARTS);
    uint* a = (uint*)(c.accumulated + slot);
    float* f = (float*)a;
    atomic_add_f32(f, sample.r);
    atomic_add_f32(f + 1, sample.g);
    atomic_add_f32(f + 2, sample.b);
    InterlockedAdd(a[3], parts);
    if (c.premultiplied_accumulated != nullptr)
    {
        float* p = (float*)(c.premultiplied_accumulated + slot);
        float3 scattered = sample * albedo;
        atomic_add_f32(p, scattered.r);
        atomic_add_f32(p + 1, scattered.g);
        atomic_add_f32(p + 2, scattered.b);
    }
    return steady;
}

// `cache_add` to `key`'s cell and the CACHE_UP_LEVELS cells above it (`cache_key_up`, with the
// key's `carry`) that lie within the scene's top level, the sample weighing `parts` of
// CACHE_SAMPLE_PARTS. Lookups read those above only where a cell has yet to settle, so a steady
// cell's samples reach each of them in one of CACHE_UP_FRAMES frames, whole. Those of a new cell, or
// of one whose light changes, always do, at 1 / CACHE_UP_FRAMES of their weight, so neither kind of
// cell counts for more above. The cell's turn is drawn anew each time around, since
// full and update paths take their blocks' pixels in turn too. Three sites, written out: one site in
// a loop slowed Metal's view paths by 2.6 ms of 152 on the lakeshore bench, though the code is
// smaller.
public void cache_add_up(WorldCacheGpu* c, SceneRoot* s, uint2 key, uint carry, uint frame, float3 sample, float3 albedo, bool fills, uint parts = CACHE_SAMPLE_PARTS)
{
    static_assert(CACHE_UP_LEVELS == 2, "cache_add_up writes one site out per level");
    uint level = (key.y >> (CACHE_LEVEL_SHIFT - 32)) & CACHE_MAX_LEVEL;
    uint most = cache_max_level(s, cache_base_log2(c, key.y >> (CACHE_BUCKET_SHIFT - 32)));
    uint levels = min(CACHE_UP_LEVELS, most - min(level, most));
    bool steady = cache_add(c, key, sample, albedo, parts, true, fills);
    if (steady && (pcg(key.x ^ pcg(key.y ^ pcg(frame / CACHE_UP_FRAMES))) ^ frame) % CACHE_UP_FRAMES != 0)
        levels = 0;
    if (!steady)
        parts = max(parts / CACHE_UP_FRAMES, 1);
    if (levels >= 1)
        cache_add(c, cache_key_up(key, carry, 1), sample, albedo, parts, false, fills);
    if (levels >= 2)
        cache_add(c, cache_key_up(key, carry, 2), sample, albedo, parts, false, fills);
}

// The resolved E / pi of `key`'s cell, 0 when the cell is absent or has no history yet. Returns its
// history.
float cache_read(WorldCacheGpu* c, uint2 key, out float3 radiance)
{
    // Most keys sit in their home slot, whose light loads beside its check: one wait on memory.
    uint home = cache_hash(key) & c.capacity_mask;
    uint held = c.checks[home];
    uint2 r = c.resolved[home];
    uint slot;
    if (held != cache_check(key))
        r = cache_find(c, key, slot) ? c.resolved[slot] : uint2(0);
    float history = cache_history(r);
    radiance = history > 0.0 ? cache_radiance(r) : float3(0.0);
    return history;
}

// The resolved E / pi at render-space `p` with normal `n`, whose cell is `cell`: the cell's where it
// has settled (`cache_settled`). A small cell takes few samples, and its mean of too few
// is noise that every path ending there shares. The finest of the CACHE_UP_LEVELS cells above it that
// has settled stands in for it, where its edges are no longer than `widest`, and `cell` becomes the
// cell read. A path that finds none goes on (false). The `last` to ask, for whom the light is lost
// otherwise, takes a cell of any size, or whichever of them all holds the most history, false when
// none holds any. Only a cell's count of samples picks it, never its light, so the choice doesn't bias
// the light. No cell above is read that `fed`, the cell a path last added to (`cache_key_over`),
// adds to.
bool cache_read_up(WorldCacheGpu* c, SceneRoot* s, inout CacheCell cell, float3 p, float3 n, Sampler rng, out float3 radiance, bool last = true, float widest = 0.0, uint3 fed = uint3(0))
{
    // Each lookup above jitters across its own voxel, with draws that take none of the caller's.
    Sampler jitter = rng;
    jitter.seed ^= CACHE_UP_STREAM;
    CacheCell own = cell;
    float history = cache_read(c, own.key, radiance);
    for (uint k = 1; k <= CACHE_UP_LEVELS && !cache_settled(c, history); k++)
    {
        CacheCell above;
        if (!last && own.size * float(1u << k) > widest)
            break;
        if (!cache_cell_up(c, s, own, p, n, k, jitter.next2(), above) || cache_key_over(above.key, fed))
            break;
        float3 wider;
        float samples = cache_read(c, above.key, wider);
        if (samples > history)
        {
            history = samples;
            radiance = wider;
            cell = above;
        }
    }
    return last ? history > 0.0 : cache_settled(c, history);
}

// A place that counts walks is this many doublings larger than the cache's cell there.
static const int WALK_PLACE_DOUBLINGS = 2;
static const uint WALK_KEY = 0xfff00000u;
static const uint WALK_COUNT_NEEDED = 32;
// At this many walks a count halves them and those that found light, so that it follows lights and
// glass that move.
static const uint WALK_COUNT_MOST = 512;
// The least chance of a walk, where none has found light.
static const float WALK_CHANCE_LEAST = 1.0 / 16.0;

// The index of the count of the walks from about render-space `p` toward `light`, 0 for every
// directional light, and its key.
public uint2 walk_count(WorldCacheGpu* c, SceneRoot* s, float3 p, uint light)
{
    uint level = cache_level(c, s, c.base_cell_log2, nearest_focus(s, p, c.focus), 0.0);
    uint2 key = cache_key(s.origin_cell, p, c.base_cell_log2 + int(level) + WALK_PLACE_DOUBLINGS, level, 0);
    uint h = cache_hash(uint2(key.x, key.y ^ pcg(light)));
    return uint2(h & (c.capacity_mask / CELLS_PER_WALK_COUNT), pcg(h ^ 0x9e3779b9u) & WALK_KEY);
}

// The chance at which a job whose walks `count` counts walks: 1 until enough have. It goes with the
// root of the share that found light, which for the rays they take leaves their light the least
// noise, and twice that, since a walk that finds light brings much of it.
public float walk_chance(WorldCacheGpu* c, uint2 count)
{
    uint total = c.walks[count.x].total;
    uint walks = (total >> 10) & 0x3ff;
    if ((total & WALK_KEY) != count.y || walks < WALK_COUNT_NEEDED)
        return 1.0;
    return clamp(2.0 * sqrt(float(total & 0x3ff) / float(walks)), WALK_CHANCE_LEAST, 1.0);
}

// Counts a walk, `lit` where it found its light, from the next frame on.
public void count_walk(WorldCacheGpu* c, uint2 count, bool lit)
{
    WalkCount* w = c.walks + count.x;
    InterlockedMax(w.key, count.y);
    InterlockedAdd(w.walks, 1);
    if (lit)
        InterlockedAdd(w.found, 1);
}

// Adds the last frame's walks to the total of `w`. Another place's count gives way once walks
// that are not its own have halved it to nothing.
public void fold_walks(WalkCount* w)
{
    WalkCount last = *w;
    if (last.walks == 0)
        return;
    uint old = last.total;
    uint key = old & WALK_KEY;
    uint walks = (old >> 10) & 0x3ff;
    uint found = old & 0x3ff;
    if (key != last.key)
    {
        walks /= 2;
        found /= 2;
        if (walks == 0)
            key = last.key;
    }
    if (key == last.key)
    {
        walks += last.walks;
        found += last.found;
        while (walks >= WALK_COUNT_MOST)
        {
            walks /= 2;
            found /= 2;
        }
    }
    *w = { key | (walks << 10) | found, 0, 0, 0 };
}

// The resolved premultiplied light of `key`'s cell; false when the cache keeps none, or the cell is
// absent or has yet to settle. The words the probe reads hold the light beside the check, so a
// lookup waits on memory once where `cache_read` waits twice. Sparse paths count their own lookups
// (COUNT_SPARSE_CANDIDATES and COUNT_SPARSE_ENDS), which COUNT_MISSES and COUNT_HITS leave out.
public bool cache_read_premultiplied(WorldCacheGpu* c, uint2 key, out float3 radiance)
{
    radiance = float3(0.0);
    if (c.premultiplied == nullptr)
        return false;
    uint home = cache_hash(key) & c.capacity_mask;
    uint check = cache_check(key);
    for (uint i = 0; i < CACHE_PROBE; i++)
    {
        uint2 held = c.premultiplied[(home + i) & c.capacity_mask];
        if (held.x == check)
        {
            radiance = unpack_rgb9e5(held.y) * (1.0 / CACHE_STORE_SCALE);
            return true;
        }
        if (held.x == 0)
            break;
    }
    return false;
}

// The resolved light of the cell of a point in a medium whose key is `key` and which left out the
// bits `carry`, or of the finest cell above it that has settled where it has not, else of
// whichever holds the most history; false where none holds any, or where none has settled unless
// it is the `last` to ask.
public bool cache_read_medium(WorldCacheGpu* c, SceneRoot* s, uint2 key, uint carry, bool last, out float3 radiance)
{
    float history = cache_read_medium(c, s, key, carry, radiance);
    return last ? history > 0.0 : cache_settled(c, history);
}

// `cache_read_medium`'s light, and the samples of history it has, 0 where no cell holds any.
public float cache_read_medium(WorldCacheGpu* c, SceneRoot* s, uint2 key, uint carry, out float3 radiance)
{
    float history = cache_read(c, key, radiance);
    uint level = (key.y >> (CACHE_LEVEL_SHIFT - 32)) & CACHE_MAX_LEVEL;
    for (uint k = 1; k <= CACHE_UP_LEVELS && !cache_settled(c, history) && level + k <= cache_max_level(s, c.base_cell_log2); k++)
    {
        float3 wider;
        float samples = cache_read(c, cache_key_up(key, carry, k), wider);
        if (samples > history)
        {
            history = samples;
            radiance = wider;
        }
    }
    return history;
}

// The part of the mean radiance at render-space `p` in the interior of material `medium` that a
// froxel's own walks don't find, 0 where the cache holds none: the mean of the cells that a draw of
// `cache_medium_cell` could take there, each by its chance. A froxel keeps what it reads for many
// frames and no denoiser evens it out, so a draw would show as a blotch.
public float3 cache_medium_indirect(WorldCacheGpu* c, SceneRoot* s, float3 p, uint medium)
{
    uint bucket = cache_medium_bucket(medium);
    float distance = nearest_focus(s, p, c.focus);
    uint fine = cache_medium_level(c, s, distance, 0.0);
    uint coarse = cache_medium_level(c, s, distance, 1.0);
    float between = fine == coarse ? 0.0 : frac(cache_level_between(c, c.base_cell_log2, distance));
    float4 sum = float4(0.0);
    for (uint level = fine; level <= coarse; level++)
    {
        int k = c.base_cell_log2 + int(level);
        float3 t;
        uint3 v = cache_voxel(s.origin_cell, p - 0.5 * exp2(float(k)), k, t);
        for (uint i = 0; i < 8; i++)
        {
            uint3 o = octant_axes(i);
            float3 w = select(o == 1, t, 1.0 - t);
            uint carry;
            uint2 key = cache_medium_indirect_key(pack_cache_key(v + o, level, bucket, carry));
            float3 radiance;
            float history = cache_read_medium(c, s, key, carry, radiance);
            // A cell that has yet to settle weighs by its share of the samples that settle one.
            float share = w.x * w.y * w.z * (level == fine ? 1.0 - between : between);
            sum += float4(radiance, 1.0) * (share * min(history / c.settles, 1.0));
        }
    }
    return sum.w > 0.0 ? sum.xyz / sum.w : float3(0.0);
}

// `cache_read_up` by a path that may end there, counted as a hit or a miss.
public bool cache_lookup(WorldCacheGpu* c, SceneRoot* s, inout CacheCell cell, float3 p, float3 n, Sampler rng, out float3 radiance, bool last = true, float widest = 0.0, uint3 fed = uint3(0))
{
    bool found = cache_read_up(c, s, cell, p, n, rng, radiance, last, widest, fed);
    count_add(c.counters + (found ? COUNT_HITS : COUNT_MISSES), true);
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
public bool cache_takes<B : IBsdf>(B b)
{
    return b.narrow_share(CACHE_BROAD_SPREAD) < CACHE_NARROW_SHARE;
}

// Irradiance at a surface at render-space `position` with normal `normal`, from the cache:
// 0 where no resolved cell covers it. Draws one sampler dimension.
float3 world_cache_irradiance(WorldCacheGpu* c, SceneRoot* s, float3 position, float3 normal, inout Sampler rng)
{
    CacheCell cell = cache_cell(c, s, position, normal, rng.next4().xyz, true);
    float3 radiance;
    cache_read_up(c, s, cell, position, normal, rng, radiance);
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
