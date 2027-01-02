// Caustics: light from the scene's lights reaching a surface's diffuse lobes through smooth
// or slightly rough glass and metal, which next-event estimation's straight shadow rays
// never find and BSDF rays find rarely. Photons leave the lights toward caster surfaces
// (sections the cook ranks as casters, smoother than CHAIN_ROUGHNESS where the photon meets
// them), cross them by their non-diffuse lobes and deposit where they next meet a surface
// with a diffuse lobe; path vertices gather what was deposited around them by their diffuse
// albedo.
//
// Real time keeps one grid per scene: cells on the world cache's absolute voxel keys, finer
// (levels of 2^(base_cell_log2 + j) m by distance to the nearest focus, from a finest level that grows
// coarser while the grid runs full), each normal bucket its own cell. A bucket's cell is the
// voxel column across its axis together with the voxel of where the receiver's tangent plane,
// moved a third of the voxel along its normal, crosses the column's center line, so a flat
// receiver's whole piece in a column, the column's face area over the cosine of its normal to
// the axis, is one cell. A cell sums the frame's photon flux in signed 64-bit fixed point, two
// words per channel that InterlockedAdd and its carry fill, in quanta of `counters[CAUSTIC_QUANTUM]`
// times that cosine: a photon that carries one wavelength has a negative channel wherever the
// Rec.2020 color matching functions dip below 0 there. The resolve turns the frame's sum into irradiance and blends it into a
// running mean of the frames' estimates, zero included where a frame deposited none.
// A point reads the levels `caustic_level` puts it between, by the blend between them and,
// for the finer, by the coarser cell's photons (`grid_irradiance`), two probes jittered across
// a share of the cell; near a boundary between normal buckets it draws one of the two by how
// close the normal lies to it, and a photon there deposits in each. A cell's irradiance holds
// only where every photon inside it deposited there, and a cell spans points whose levels differ
// by one, so a photon deposits in the four levels from one finer than its point's to two
// coarser, none below the finest level.
// Only Lambertian receivers take the grid's irradiance exactly.
//
// The reference keeps a map per view instead: each frame's photons in lists on a hash of
// cells two gather radii wide, offset at random, and a gather sums the photons within the
// radius, each by the receiver's diffuse BSDF along the photon's direction. The radius shrinks
// each frame as progressive photon mapping's.
module caustics;

import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_color.luminance;
import orr_scene.tables;
import orr_lighting.bsdf;
import orr_lighting.interiors;
import orr_lighting.light_sampling;
import orr_lighting.world_cache;

// `CausticsGpu.mode`.
static const uint CAUSTICS_GRID = 0;
public static const uint CAUSTICS_MAP = 1;

// Resolved irradiance is stored as signed9e5 of E x 2^-11: 4.9e-4 to 2.7e8 lux either way. A
// cell lit by a narrow band of wavelengths has a negative channel there.
public static const float CAUSTIC_STORE_SCALE = 1.0 / 2048.0;

// A grid cell's luminance delta is a running mean, at this rate, of each frame's change of
// luminance over the resolved luminance, clamped to [-1, `CAUSTIC_CHANGE_MAX`]; a cell whose
// delta exceeds `CAUSTIC_RESPONSIVE_DELTA` either way keeps at most `CAUSTIC_RESPONSIVE_SAMPLES` of
// history.
// Both take the luminance of the channels' magnitudes: a cell lit by a narrow band of wavelengths
// can have its own near 0 or below.
public static const float CAUSTIC_DELTA_RATE = 0.25;
public static const float CAUSTIC_RESPONSIVE_DELTA = 0.3;
public static const float CAUSTIC_RESPONSIVE_SAMPLES = 8.0;
public static const float CAUSTIC_CHANGE_MAX = 64.0;

// Frames of history in a grid cell's resolved word.
public uint caustic_history(uint2 r)
{
    return (r.y >> 8) & 0xFF;
}

// The luminance delta of a grid cell's resolved word.
public float caustic_delta(uint2 r)
{
    return unpack_half(r.y >> 16);
}

// A mean photon's flux in fixed-point quanta: the resolve sets the next frame's quantum from
// this frame's deposits.
public static const float CAUSTIC_QUANTA = 65536.0;
// The square of a mean photon's flux in the fixed point that a cell sums squares in, and the most
// that one photon adds.
public static const float CAUSTIC_SQUARES = 1024.0;
static const float SQUARE_MAX = 1048576.0;

// Photons a level's cell takes per frame, as its running mean, before a read prefers it over
// the next coarser level, which takes about four times its photons and decides it.
static const float CAUSTIC_MIN_PHOTONS = 4.0;

// Shares of the grid's cells occupied above which the finest level grows coarser, and below which
// it grows finer again.
public static const float CAUSTIC_LOAD_HIGH = 0.5;
public static const float CAUSTIC_LOAD_LOW = 0.08;
// The shares of the grid occupied above which rarely lit cells give up their long histories, well
// before the finest level grows coarser, and below which they get them back.
public static const float CAUSTIC_LOAD_TIGHT = 0.42;
public static const float CAUSTIC_LOAD_ROOMY = 0.35;

// Where the second normal bucket starts to share a read: the ratio of the normal's second
// largest axis component to its largest.
static const float CAUSTIC_BUCKET_BLEND = 0.5;

// A reference photon lights a receiver whose normal is within this cosine of its own.
static const float CAUSTIC_NORMAL_COS = 0.5;

// The frames a read of a grid cell keeps the photons that deposit there seen: about as many as
// its mean holds a deposit for. Reads jitter across a cell's edge and draw one of two levels, so
// a cell narrower than a pixel is read in some frames only.
public static const uint CAUSTIC_READ_FRAMES = 16;

// Frames for which rarely lit cells keep a short history after a light or a copy changed.
public static const uint CAUSTIC_RESTLESS = 32;
// Frames from one shot of the photons to the next while nothing changes and the cells the view reads
// have settled.
public static const uint CAUSTIC_PAUSE = 8;
// Frames from one shot to the next at most: a shot that falls on a frame that is to rest waits for the
// next that isn't, at most 3 frames later (`world_cache.rs`'s MAX_UPDATE_FRAMES).
public static const uint CAUSTIC_PAUSE_MOST = CAUSTIC_PAUSE + 3;
// Cells that find a change of their own, at least and of those the view reads, past which every
// rarely lit cell keeps a short history: whatever changed, the lights and copies do not show it.
public static const uint CAUSTIC_CHANGED_LEAST = 16;
public static const float CAUSTIC_CHANGED_SHARE = 0.01;
// Meetings of a frame's photons with surfaces that move past which the light they carry counts as
// moving with them.
public static const uint CAUSTIC_MOVED_LEAST = 8;
// The way the focus goes in a frame, in m, past which the view starts over elsewhere.
public static const float CAUSTIC_CUT = 0.5;

// Photons a cell takes per frame, as its running mean, below which its light shows as single
// cells: a read there takes a cell drawn from those within CAUSTIC_WIDE edges, near ones more
// often. One that no photon reaches is among them where the other takes under CAUSTIC_LONE_PHOTONS:
// more than one photon in the shortest history gives, whose cell has only such cells around it.
static const float CAUSTIC_FEW_PHOTONS = 4.0;
static const float CAUSTIC_LONE_PHOTONS = 0.2;
static const float CAUSTIC_WIDE = 8.0;

// `PhotonGpu.next` of a list's last photon and `CausticsGpu.heads` of an empty cell.
public static const uint PHOTON_END = 0xffffffff;

// `CausticsGpu.counters`, by index: the quantum of this frame's deposits (f32 bits); this
// frame's deposits and their summed quanta as two words of a signed 64-bit sum, for the next
// quantum;
// photons started; deposits whose cell's probe was full; cells occupied and evicted by the
// resolve; photons that deposited in a cell the view read in the last CAUSTIC_READ_FRAMES
// frames; occupied cells the view read in those frames.
public static const uint CAUSTIC_QUANTUM = 0;
public static const uint CAUSTIC_DEPOSITS = 1;
public static const uint CAUSTIC_SUM_LOW = 2;
public static const uint CAUSTIC_SUM_HIGH = 3;
public static const uint CAUSTIC_STARTED = 4;
public static const uint CAUSTIC_OVERFLOWS = 5;
public static const uint CAUSTIC_OCCUPIED = 6;
public static const uint CAUSTIC_EVICTED = 7;
public static const uint CAUSTIC_SEEN = 8;
public static const uint CAUSTIC_READ = 9;
public static const uint CAUSTIC_FRESH = 10;
// Cells the view read in those frames whose light left their long mean, and those that hold too little
// history to rest on.
public static const uint CAUSTIC_CHANGED = 11;
public static const uint CAUSTIC_UNSETTLED = 12;
// Surfaces that move, which photons met.
public static const uint CAUSTIC_MOVED = 13;
public static const uint CAUSTIC_COUNTERS = 14;

public struct CausticStatsGpu
{
    uint started;
    uint deposits;
    uint overflows;
    uint occupied;
    uint evicted;
    float quantum;
    uint finest;
    uint seen;
    uint read;
    uint fresh;
    uint list_wanted;
    uint _pad2;
}

// Weight of the history of the photons' yield against a frame's.
public static const float SOURCE_YIELD_HISTORY = 0.5;

// `PhotonSourceGpu.aim`'s cells, and a cluster's cell where it found none in them, which a
// photon's record holds below PHOTON_SEEN.
[Host] public static const uint AIM_CELLS = 1 << 16;
public static const uint AIM_NONE = 0x7fffffff;

// `PhotonSourceGpu.firsts` of an entry whose list holds no pool positions this frame: a copy's
// cooked CDF draws its clusters, and none has an aim cell.
public static const uint AIM_NO_LIST = 0xffffffff;

// What photons start from each frame: the caster entries of the scene's emissive list, by
// weight, and the interiors holding each light.
public struct PhotonSourceGpu
{
    LightSetGpu* set;
    // Per entry of `SceneRoot.emissive`: its casters as a list with a fixed-point CDF, empty
    // for an entry that holds none.
    EmissiveSelection* entries;
    // Inclusive sums of the entries' weights.
    float* cdf;
    // Per entry: its list's first position among `cells`. Per position: its cluster's aim cell,
    // or AIM_NONE.
    uint* firsts;
    uint* cells;
    // Per feedback id: the interiors that hold the light.
    EyeInterior* interiors;
    // AIM_CELLS cells over caster clusters, by the voxel of a cluster's center, whose edge is a
    // share of its distance from the focus: this frame's photons started from the cell's
    // clusters, the light they brought where the view read the frame before (f32 bits,
    // `count_seen`), that light per photon as a running mean (f32 bits), and the frames since a
    // caster list last held it.
    uint4* aim;
    uint entry_count;
    float total;             // the last value of `cdf`
    // The grid's finest level this frame, the frames resolved at it before this one, the level
    // the next frame takes, which the resolve's `finish` sets after this frame's reads, and the
    // coarsest level this frame, which the origin's cell allows.
    uint finest;
    uint held;
    uint next_finest;
    uint top;
    // The photons the grid's frame starts, of those it launches; the share of the photons the
    // frames before started that deposited where the view read, as a running mean; the
    // occupied cells the view read in the last frames, as the last resolve found them; and
    // those of them a read first found fewer than CAUSTIC_READ_FRAMES frames ago.
    uint count;
    float yield;
    uint read;
    uint fresh;
    // The caster clusters' mean yield by their area and focus falloff, as the last frame weighed
    // them; 1 where none was above 0. A cluster whose aim cell has measured nothing takes it as
    // its yield.
    float aimed;
    // The frames the grid's absent cells count since its level last changed (`resolve`), each
    // over its photons' flux, and those before any photon deposited, which count as the first
    // frame that has a flux; and the mean luminance a photon of the last resolved frame carried.
    float absent;
    float empty;
    float flux;
    // The frames resolved since the grid last emptied, up to CAUSTIC_READ_FRAMES.
    uint measured;
    // The pool positions the copies' caster lists asked for this frame (`casters`' `pool`).
    uint list_wanted;
    // What the scene's lights and the copies of its emissive list add up to (`casters`' `print_of`),
    // the frames for which rarely lit cells still keep a short history after it changed, and the
    // frames since then or since the focus last jumped.
    uint print;
    uint restless;
    uint still;
    float room;              // 0 to 1: the share of its long history a rarely lit cell may keep
    float3 focus;            // the last frame's, render space
    // Whether this frame's photons run, the frames since the last whose did, and the cells the view
    // read that the last resolve found unsettled.
    uint shoots;
    uint since;
    uint unsettled;
    // What the producers' caster clusters add up to this frame and the last, and the frames for which
    // surfaces still count as moving after that changed or photons met one that moves.
    uint surfaces;
    uint surfaces_before;
    uint flows;
    uint3 resolves;          // the resolve's workgroups, 0 in a frame whose photons do not run
    // The frames since a clear whose photons ran, which number their samples.
    uint shots;
    uint _pad0;
}

// A reference photon: where it deposited, the receiver's geometric normal on its side, its flux
// and the unit direction toward where it came from (oct 2x16 snorm).
public struct PhotonGpu
{
    float3 position;
    uint normal;
    float3 flux;
    uint direction;
    uint next;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}

// One scene's caustics for one frame: its grid, or a reference view's map.
public struct CausticsGpu
{
    PhotonSourceGpu* source;
    uint* checks;                // grid: the check of a cell's key; 0 = empty
    // Grid: two per cell, this frame's quanta per channel: the low words and in w the deposits,
    // then the high words and in w the level + 1.
    uint4* accumulated;
    // Grid: x: signed9e5 of E x CAUSTIC_STORE_SCALE. y: frames since a deposit (bits 0-7), frames
    // of history (8-15), the luminance delta as f16 (16-31).
    uint2* resolved;
    float* photons;              // grid: per cell, its deposits per frame as a running mean
    // Grid: per cell, its frames of history, in frames at the last resolved frame's photons'
    // flux (`resolve`).
    float* history;
    // Grid: per cell, x: a mean of its last CAUSTIC_RESPONSIVE_SAMPLES frames, as `resolved`'s x. y: the
    // mean square of how far a frame's luminance lies from `resolved`'s (f32 bits).
    uint2* recent;
    // Grid: per cell, x: this frame's sum of the squares of its deposits' luminance, in
    // CAUSTIC_SQUARES of the square of a mean photon's. y: that sum's running mean as the square of
    // the irradiance's luminance, which is how far chance alone spreads the frames (f32 bits).
    uint2* noise;
    // Grid: per cell, the `frame` + 1 of the last frame a read of the view found it, and of the
    // first since the cell was made; 0 for none.
    uint* reads;
    uint* first_reads;
    uint* counters;              // CAUSTIC_*
    PhotonGpu* map;              // map: this frame's photons
    uint* heads;                 // map: per hashed cell, its first photon
    float3 focus;                // render space: the levels' focus before the scene has one
    float lod_scale;
    uint capacity_mask;          // grid cells or map heads, less 1
    int base_cell_log2;
    uint mode;                   // CAUSTICS_*
    uint map_capacity;
    float3 offset;               // map: this frame's offset of its cells, m
    float radius;                // map: this frame's gather radius, m
    uint photon_count;           // photons the frame launches (`photons_started`)
    float jitter;                // grid: the share of a cell's edge its reads jitter across
    uint frame;                  // grid: the frame's number, which stamps `reads`
    uint _pad1;
}

// The grid levels a point `distance` m from the nearest focus reads: the first and, in `blend`, the
// share of the next coarser, which its reads take with that probability. None is finer than
// the frame's finest level.
uint caustic_level(CausticsGpu* g, float distance, out float blend)
{
    float level = clamp(log2(max(distance, 1e-6) / g.lod_scale), float(g.source.finest), float(g.source.top));
    float first = floor(level);
    blend = level - first;
    return uint(first);
}

public uint caustic_max_level(SceneRoot* s, int base_cell_log2)
{
    return uint(clamp(s.origin_cell.w - base_cell_log2, 0, int(CACHE_MAX_LEVEL)));
}

// The normal bucket a read of normal `n` takes for draw `u`: its dominant axis's, or near
// the boundary with the second axis that one's in a share that grows to a half on it.
uint read_bucket(float3 n, float u)
{
    float3 a = abs(n);
    uint first = a.x >= a.y && a.x >= a.z ? 0 : a.y >= a.z ? 1 : 2;
    uint second = first == 0 ? (a.y >= a.z ? 1 : 2) : first == 1 ? (a.x >= a.z ? 0 : 2) : (a.x >= a.y ? 0 : 1);
    float ratio = a[second] / max(a[first], 1e-30);
    float share = 0.5 * saturate((ratio - CAUSTIC_BUCKET_BLEND) / (1.0 - CAUSTIC_BUCKET_BLEND));
    uint axis = u < share ? second : first;
    return 1 + axis * 2 + (n[axis] < 0.0 ? 1 : 0);
}

// Render-space `p` moved along `axis` to where the plane through it with normal `n` crosses
// the center line of the column of edge `size` holding it across `axis`. Columns lie on
// multiples of `size` because caustic levels keep voxels no larger than the origin's cell.
float3 plane_point(float3 p, float3 n, uint axis, float size)
{
    uint j1 = axis == 0 ? 1 : 0;
    uint j2 = axis == 2 ? 1 : 2;
    float c1 = (floor(p[j1] / size) + 0.5) * size;
    float c2 = (floor(p[j2] / size) + 0.5) * size;
    float3 q = p;
    q[axis] = p[axis] + (n[j1] * (p[j1] - c1) + n[j2] * (p[j2] - c2)) / n[axis];
    return q;
}

// The point whose voxel is the cell, of edge `size` in the normal bucket of `axis`, of a receiver
// at render-space `p` with geometric normal `n` on the side its light comes from or is read on:
// where the plane moved a third of the edge along `n` crosses the column's center line. A plane
// on a voxel boundary, as a floor at height 0 lies on one at every level, would leave its photons'
// crossings and its reads' either side of it by rounding; moved off it, both take one voxel.
float3 crossing_point(float3 p, float3 n, uint axis, float size)
{
    return plane_point(p + n * (size / 3.0), n, axis, size);
}

// Adds `v` quanta, rounded at random by `u`, to the signed 64-bit sum whose words are `*low` and
// `*high`, in two's complement: a negative `v` adds its magnitude's complement.
void add_wide(uint* low, uint* high, float v, float u)
{
    float m = abs(v);
    float h = floor(m / 4294967296.0);
    float l = floor(m - h * 4294967296.0 + u);
    if (l >= 4294967296.0)
    {
        h += 1.0;
        l -= 4294967296.0;
    }
    uint ql = uint(l);
    uint qh = uint(h);
    if (v < 0.0)
    {
        ql = ~ql + 1u;
        qh = ~qh + (ql == 0u ? 1u : 0u);
    }
    if (ql != 0)
    {
        uint before;
        InterlockedAdd(*low, ql, before);
        if (before > 0xffffffffu - ql)
            qh++;
    }
    if (qh != 0)
        InterlockedAdd(*high, qh);
}

// The signed 64-bit sum whose words `add_wide` fills.
// Converted whole: a small negative sum's high word is -1, which summing the words as floats
// would cancel against a low word near 2^32.
public float wide_sum(uint low, uint high)
{
    return float(int64_t((uint64_t(high) << 32) | uint64_t(low)));
}

public float3 wide_sum(uint3 low, uint3 high)
{
    return float3(wide_sum(low.x, high.x), wide_sum(low.y, high.y), wide_sum(low.z, high.z));
}

// Deposits a photon of flux `flux` on the receiver at render-space `p` whose geometric normal
// on the photon's side is `n`, in the grid: in its dominant axis's normal bucket and in every
// other axis's whose component exceeds CAUSTIC_BUCKET_BLEND of the dominant one, where reads
// of this normal draw that bucket, each by the cosine of `n` to its own axis, so that every
// bucket a read draws holds the receiver's whole irradiance. `u` rounds its quanta. Returns
// whether a cell it deposited in was read in the last CAUSTIC_READ_FRAMES frames.
public bool grid_deposit(CausticsGpu* g, SceneRoot* s, float3 p, float3 n, float3 flux, float4 u)
{
    float blend;
    uint level = caustic_level(g, nearest_focus(s, p, g.focus), blend);
    uint top = g.source.top;
    float3 a = abs(n);
    uint first = a.x >= a.y && a.x >= a.z ? 0 : a.y >= a.z ? 1 : 2;
    float3 per_cosine = flux / asfloat(g.counters[CAUSTIC_QUANTUM]);
    uint stored = 0;
    bool seen = false;
    for (uint axis = 0; axis < 3; axis++)
    {
        if (axis != first && !(a[axis] > CAUSTIC_BUCKET_BLEND * a[first]))
            continue;
        uint bucket = 1 + axis * 2 + (n[axis] < 0.0 ? 1 : 0);
        float3 v = per_cosine * a[axis];
        float share = luminance_rec2020(abs(v)) * (1.0 / CAUSTIC_QUANTA);
        uint square = uint(min(CAUSTIC_SQUARES * share * share, SQUARE_MAX) + u.x);
        for (uint l = level > g.source.finest ? level - 1 : level; l <= min(level + 2, top); l++)
        {
            int e = g.base_cell_log2 + int(l);
            uint2 key = cache_key(s.origin_cell, crossing_point(p, n, axis, exp2(float(e))), e, l, bucket);
            uint slot;
            if (!slot_insert(g.checks, g.capacity_mask, key, slot))
            {
                InterlockedAdd(g.counters[CAUSTIC_OVERFLOWS], 1u);
                continue;
            }
            uint* low = (uint*)(g.accumulated + 2 * slot);
            uint* high = (uint*)(g.accumulated + 2 * slot + 1);
            add_wide(low, high, v.r, u.y);
            add_wide(low + 1, high + 1, v.g, u.z);
            add_wide(low + 2, high + 2, v.b, u.w);
            InterlockedAdd(low[3], 1u);
            InterlockedOr(high[3], l + 1);
            InterlockedAdd(g.noise[slot].x, square);
            stored++;
            uint read = g.reads[slot];
            seen = seen || (read != 0 && g.frame + 1 - read <= CAUSTIC_READ_FRAMES);
        }
    }
    if (stored == 0)
        return false;
    grid_arrival(g, n, flux, u);
    return seen;
}

// Counts a photon arriving at a receiver of geometric normal `n` on its side with `flux` toward
// the frame's mean flux per deposit (`frame_flux`), which weighs the frame in every cell's mean
// and sets the next quantum: an estimate that owns its light there takes it from the grid, but
// the frame's photons are the same. `u` rounds its quanta. A photon of one wavelength counts the
// luminance of its channels' magnitudes, which its own luminance, below 0 at some, would not.
public void grid_arrival(CausticsGpu* g, float3 n, float3 flux, float4 u)
{
    float3 a = abs(n);
    float cosine = max(a.x, max(a.y, a.z));
    InterlockedAdd(g.counters[CAUSTIC_DEPOSITS], 1u);
    add_wide(g.counters + CAUSTIC_SUM_LOW, g.counters + CAUSTIC_SUM_HIGH, luminance_rec2020(abs(flux) / asfloat(g.counters[CAUSTIC_QUANTUM]) * cosine), u.y);
}

// The resolved irradiance of the cell of level `level` and bucket `bucket` (of axis `axis`) at
// render-space `p` with normal `n`, jittered by `u` across `CausticsGpu.jitter` of its edge in
// the tangent plane `t`, `b`, and in `photons` its deposits per frame; both 0 for a cell that is
// absent or has no history yet, which no photon has lit for as long as a cell outlives its last
// deposit. Marks the cell read: the photons of the next CAUSTIC_READ_FRAMES frames that deposit
// there count toward their casters' yields.
float3 grid_cell(CausticsGpu* g, SceneRoot* s, float3 p, float3 n, float3 t, float3 b, uint axis, uint bucket, uint level, float2 u, out float photons)
{
    photons = 0.0;
    int e = g.base_cell_log2 + int(level);
    float size = exp2(float(e));
    float3 q = p + (t * (u.x - 0.5) + b * (u.y - 0.5)) * (size * g.jitter);
    uint slot;
    if (!slot_find(g.checks, g.capacity_mask, cache_key(s.origin_cell, crossing_point(q, n, axis, size), e, level, bucket), slot))
        return float3(0.0);
    g.reads[slot] = g.frame + 1;
    uint2 r = g.resolved[slot];
    if (caustic_history(r) == 0)
        return float3(0.0);
    photons = g.photons[slot];
    return unpack_signed9e5(r.x) * (1.0 / CAUSTIC_STORE_SCALE);
}

// The grid's irradiance at a receiver at render-space `p` with geometric normal `n` on the
// reading side, its footprint `width` m wide, from the two levels `caustic_level` gives it:
// the coarser where the blend draws it with `u.x`, else the finer where it is no narrower than
// the footprint and the coarser cell took 4 x CAUSTIC_MIN_PHOTONS, the coarser elsewhere.
// `u.y` draws the bucket and `u.zw` jitter the point.
//
// The level must not follow the photons of the cell it reads: a finer cell's count and its
// estimate rise and fall together, so a read that took it where its own count ran high would
// lean high. The coarser cell's count instead leaves the finer cell's estimate unbiased: given
// it, each of its photons lands in the finer cell by where the light falls, as any other does,
// so the read is an exact mix of the two levels' light by a share that depends on the coarser
// count alone. A cell absent from the grid reads 0, its true light, rather than the other
// level's. Where the blend does not draw the coarser cell, the finer one is probed even when
// the coarser one is read for want of photons, so that the view's reads keep it marked.
float3 grid_irradiance(CausticsGpu* g, SceneRoot* s, float3 p, float3 n, float width, float4 u)
{
    GridRead read;
    return grid_irradiance(g, s, p, n, width, u, read);
}

// Where a read of the grid lies (`grid_irradiance`): the point its probe jittered to, with the
// normal on its reading side, the axis of its bucket's columns and the edge of the cell it took,
// 0 for no read.
public struct GridRead
{
    float3 at;
    float size;
    float3 normal;
    uint axis;
}

// As above, with where the read lies in `read`.
float3 grid_irradiance(CausticsGpu* g, SceneRoot* s, float3 p, float3 n, float width, float4 u, out GridRead read)
{
    float blend;
    uint level = caustic_level(g, nearest_focus(s, p, g.focus), blend);
    uint top = g.source.top;
    uint bucket = read_bucket(n, u.y);
    uint axis = (bucket - 1) / 2;
    float3 t, b;
    orthonormal_basis(n, t, b);
    float photons;
    uint coarser = level >= top ? level : level + 1;
    float3 coarse = grid_cell(g, s, p, n, t, b, axis, bucket, coarser, u.zw, photons);
    bool finer = false;
    float3 fine = float3(0.0);
    if (!(level >= top || u.x < blend))
    {
        finer = photons >= 4.0 * CAUSTIC_MIN_PHOTONS && exp2(float(g.base_cell_log2 + int(level))) >= width;
        float unused;
        fine = grid_cell(g, s, p, n, t, b, axis, bucket, level, u.zw, unused);
    }
    // Where the drawn cell has few photons as well, each such cell gives the others what it takes
    // from them, so the light they hold together stays. A cell that no photon reaches shares a lone
    // photon's light and none of more, which keeps the edges of shadows and of what the estimates
    // own. `read` keeps the first cell, since the light an estimate owns there is exact and would
    // only blur.
    if (photons < CAUSTIC_FEW_PHOTONS)
    {
        // Digits of `u.zw` that its place in the cell does not follow, two draws an axis: their sum
        // falls off evenly on both sides, so a lone photon's light ends without an edge.
        float2 v = 0.5 + (frac(u.zw * 61.0) + frac(u.zw * 3721.0) - 1.0) * CAUSTIC_WIDE;
        float around;
        float3 other = grid_cell(g, s, p, n, t, b, axis, bucket, coarser, v, around);
        if (around < CAUSTIC_FEW_PHOTONS && (min(photons, around) > 0.0 || max(photons, around) < CAUSTIC_LONE_PHOTONS))
            coarse = other;
    }
    // The point a cell's probe takes, as `grid_cell` jitters it.
    read.size = exp2(float(g.base_cell_log2 + int(finer ? level : coarser)));
    read.at = p + (t * (u.z - 0.5) + b * (u.w - 0.5)) * (read.size * g.jitter);
    read.normal = n;
    read.axis = axis;
    return finer ? fine : coarse;
}

// The radiance a receiver at `p` with geometric normal `n` on the reading side gathers of the
// grid through its Lambertian lobes: `front` albedo on that side, read with `u`, and `back`
// albedo through it, read with `u_back`; a lobe of zero albedo reads nothing.
public float3 grid_gather(CausticsGpu* g, SceneRoot* s, float3 p, float3 n, float3 front, float3 back, float width, float4 u, float4 u_back)
{
    GridRead read;
    return grid_gather(g, s, p, n, front, back, width, u, u_back, 0, read);
}

// As above, with where the read of side `side` (0 the reading side, 1 through it) lies in `read`,
// of size 0 for a lobe that reads nothing.
public float3 grid_gather(CausticsGpu* g, SceneRoot* s, float3 p, float3 n, float3 front, float3 back, float width, float4 u, float4 u_back, uint side, out GridRead read)
{
    float3 e = float3(0.0);
    read = GridRead();
    // One read in a loop, not one per side: each read inlines its cells' probes.
    [loop]
    for (uint k = 0; k < 2; k++)
    {
        float3 albedo = k == 0 ? front : back;
        if (any(albedo > 0.0))
        {
            GridRead r;
            e += albedo * grid_irradiance(g, s, p, k == 0 ? n : -n, width, k == 0 ? u : u_back, r);
            if (k == side)
                read = r;
        }
    }
    return e * INV_PI;
}

// A point drawn uniformly, by `v`, over the part of the plane of `read`'s receiver that its cell
// holds across its bucket's axis: where the photons that deposit in that cell may land on a
// receiver of that plane, as `crossing_point` bins them.
public float3 cell_point(GridRead read, float2 v)
{
    float3 n = read.normal;
    uint axis = read.axis;
    uint j1 = axis == 0 ? 1 : 0;
    uint j2 = axis == 2 ? 1 : 2;
    float size = read.size;
    float3 m = read.at + n * (size / 3.0);
    float3 d = m;
    d[j1] = (floor(m[j1] / size) + v.x) * size;
    d[j2] = (floor(m[j2] / size) + v.y) * size;
    d[axis] = m[axis] + (n[j1] * (m[j1] - d[j1]) + n[j2] * (m[j2] - d[j2])) / n[axis];
    return d - n * (size / 3.0);
}

// How far from a receiver at render-space `p` the point `cell_point` draws for a read there may
// lie: the coarser of the two levels' cells (`caustic_level`), its probe's jitter, the column's
// edge across its axis and, along the axis, the plane's rise over that edge, which the bucket's
// blend (`read_bucket`) bounds.
public float cell_reach(CausticsGpu* g, SceneRoot* s, float3 p)
{
    float blend;
    uint level = caustic_level(g, nearest_focus(s, p, g.focus), blend);
    uint coarser = level >= g.source.top ? level : level + 1;
    float size = exp2(float(g.base_cell_log2 + int(coarser)));
    // Across the axis 4/3 of the edge each way, so under 1.5 x 4/3 in the plane across it; along
    // it, the plane's normal no more than 1 / CAUSTIC_BUCKET_BLEND as steep on either other axis.
    return size * (g.jitter + 4.0 / 3.0 * (1.5 + 2.0 / CAUSTIC_BUCKET_BLEND));
}

// The map's cell of render-space `p`: two radii wide, offset by `offset`.
int3 map_cell(CausticsGpu* g, float3 p)
{
    return int3(floor((p + g.offset) / (2.0 * g.radius)));
}

uint map_hash(CausticsGpu* g, int3 c)
{
    return pcg3d(asuint(c)).x & g.capacity_mask;
}

// Deposits a photon of flux `flux` arriving from `from` (unit, toward where it came from) on
// the receiver at render-space `p` whose geometric normal on its side is `n`, in the map.
public void map_deposit(CausticsGpu* g, float3 p, float3 n, float3 flux, float3 from)
{
    uint i;
    InterlockedAdd(g.counters[CAUSTIC_DEPOSITS], 1u, i);
    if (i >= g.map_capacity)
    {
        InterlockedAdd(g.source.set.reference_counts[1], 1u);
        return;
    }
    PhotonGpu* ph = g.map + i;
    ph.position = p;
    ph.normal = oct_encode_snorm16(n);
    ph.flux = flux;
    ph.direction = oct_encode_snorm16(from);
    uint previous;
    InterlockedExchange(g.heads[map_hash(g, map_cell(g, p))], i, previous);
    ph.next = previous;
}

// What a map gather sees of a receiver: its BSDF and whether it shades as a thin wall, whose
// photons from behind light its diffuse transmission.
public interface IPhotonReceiver
{
    // The BSDF's diffuse lobes toward `wi` (unit), without the cosine.
    float3 diffuse(float3 wi);
}

// Radiance the map's photons within the radius of render-space `p` give a receiver with
// geometric normal `n` on the reading side, `thin` for a thin wall: each photon's flux by
// the receiver's diffuse BSDF toward it, over the radius's disc.
public float3 map_radiance<R : IPhotonReceiver>(CausticsGpu* g, float3 p, float3 n, bool thin, R receiver)
{
    float r = g.radius;
    float r2 = r * r;
    int3 base = int3(floor((p + g.offset) / (2.0 * r) - 0.5));
    float3 sum = float3(0.0);
    for (uint k = 0; k < 8; k++)
    {
        int3 c = base + int3(k & 1, (k >> 1) & 1, k >> 2);
        uint i = g.heads[map_hash(g, c)];
        while (i != PHOTON_END)
        {
            PhotonGpu ph = g.map[i];
            i = ph.next;
            float3 d = ph.position - p;
            if (dot(d, d) >= r2 || any(map_cell(g, ph.position) != c))
                continue;
            float facing = dot(oct_decode_snorm16(ph.normal), n);
            if (!(thin ? abs(facing) > CAUSTIC_NORMAL_COS : facing > CAUSTIC_NORMAL_COS))
                continue;
            sum += receiver.diffuse(oct_decode_snorm16(ph.direction)) * ph.flux;
        }
    }
    return sum / (PI * r2);
}

// Whether the caustics hold any light to gather once the frame's photons and resolve are done:
// a grid's occupied cells, a map's deposits.
public bool caustics_hold_light(CausticsGpu* g)
{
    return g.counters[g.mode == CAUSTICS_MAP ? CAUSTIC_DEPOSITS : CAUSTIC_OCCUPIED] > 0;
}

// The photons a frame starts, over which each carries its flux: a map's frame all it launches,
// the grid's as many as the source's yield needs.
public uint photons_started(CausticsGpu* g)
{
    return g.mode == CAUSTICS_MAP ? g.photon_count : g.source.count;
}

// Counts a photon started.
public void count_started(CausticsGpu* g)
{
    InterlockedAdd(g.counters[CAUSTIC_STARTED], 1u);
}

// Counts a photon's meeting with a surface that moves, until enough have.
public void count_moved(CausticsGpu* g)
{
    if (g.counters[CAUSTIC_MOVED] < CAUSTIC_MOVED_LEAST)
        InterlockedAdd(g.counters[CAUSTIC_MOVED], 1u);
}

// Counts a photon started from a cluster of aim cell `cell`.
public void count_aimed(PhotonSourceGpu* source, uint cell)
{
    if (cell != AIM_NONE)
        InterlockedAdd(((uint*)(source.aim + cell))[0], 1u);
}

// A photon an estimate owns at its receiver arrived there, but its light is the estimate's: it
// counts toward neither its cell's yield nor its photons started, and marks the cell
// (`PhotonSourceGpu.aim`'s last lane), whose frame of owned photons alone yields nothing.
public static const uint AIM_OWNED = 1u << 31;

// Takes a photon started from aim cell `cell` back out of its photons started, as one an
// estimate owns at its receiver.
public void count_owned(PhotonSourceGpu* source, uint cell)
{
    if (cell == AIM_NONE)
        return;
    uint* c = (uint*)(source.aim + cell);
    InterlockedAdd(c[0], 0xffffffffu);
    InterlockedOr(c[3], AIM_OWNED);
}

// Counts a photon started from aim cell `cell` that deposited where the view reads, `light` the
// luminance of the flux it brought there from each m^2 of caster.
public void count_seen(CausticsGpu* g, uint cell, float light)
{
    InterlockedAdd(g.counters[CAUSTIC_SEEN], 1u);
    if (cell != AIM_NONE)
        atomic_add_f32((float*)(g.source.aim + cell) + 1, light);
}
