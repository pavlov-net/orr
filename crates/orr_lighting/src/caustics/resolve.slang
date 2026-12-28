// The caustic grid's frame: `clear` empties every cell, `begin` starts the frame's counts
// before its photons, `resolve` blends each cell's photons into its running mean after them and
// evicts cells that have long had none, leaving tombstones, `sweep` empties the tombstones no
// key lies past, and `finish` writes the frame's statistics and sets the next frame's quantum,
// the photons' yield and the grid's finest level.
//
// A frame's estimate weighs in a cell's mean by the photons it aimed: over the mean luminance
// its photons carried, which falls as the casters' aim finds where they deposit and as the
// frame starts more of them. A frame that aimed its photons blind, as one does before the aim
// has measured anything, gives the few that deposit a large flux, and its estimates count for
// little once frames that aimed follow. The weight is the whole frame's, which no one cell's
// photons sway, so it does not lean toward a cell's bright frames or dim ones. A cell's
// history is kept in frames at the last frame's photons' flux.
//
// A reference view's map takes `heads` before its photons, which empties its lists.
#include "orr_root.h"
import orr_color.luminance;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_lighting.caustics;
import orr_lighting.world_cache;

struct Root
{
    CausticsGpu* caustics;
    CausticStatsGpu* stats;         // the frame slot's readback; null for a map
    uint capacity;                  // grid cells or map heads
    uint cell_lifetime;             // frames without a deposit before eviction
    float max_temporal_samples;
    uint clear;                     // 1: start the quantum over
    float steady_samples;           // frames of history a cell keeps while nothing changes
    float settled_samples;          // and those from which it can rest
    float change_sigmas;            // how far a cell's short mean leaves its long one before it takes over
    uint hold;                      // 1: photons run only in frames that need them
    float faint_samples;            // frames of history that few photons light a cell for; 0: as any other
    uint _pad0;
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

// The quantum before any deposit: small, so a frame's first photons keep their precision, which
// the cells' signed 64-bit sums allow.
static const float FIRST_QUANTUM = 2e-10;

// Frames over which a cell measures how far its frames spread.
static const float CAUSTIC_SPREAD_SAMPLES = 32.0;

// Photons over the history of a faint cell: one that has more keeps a shorter history.
static const float CAUSTIC_FAINT_PHOTONS = 64.0;

// Shots of history that a resting cell keeps at least, all it keeps where photons are rare, and
// the photons over such a history from which on it keeps the longest.
static const float CAUSTIC_RARE_SAMPLES = 64.0;
static const float CAUSTIC_RARE_PHOTONS = 16.0;
// Histories that a cell outlives its last deposit by, so that nearly all of its light has shown.
static const float CAUSTIC_RARE_LIVES = 4.0;

static const uint RESOLVE_GROUP = 256;
static const uint RESOLVE_ROW = 4096;   // workgroups per row of the dispatch

// The mean luminance of this frame's deposits per photon; with none, the last frame's that had
// some, which set this frame's quantum.
float frame_flux(CausticsGpu* g)
{
    uint* n = g.counters;
    float quantum = asfloat(n[CAUSTIC_QUANTUM]);
    if (n[CAUSTIC_DEPOSITS] == 0)
        return quantum * CAUSTIC_QUANTA;
    float sum = wide_sum(n[CAUSTIC_SUM_LOW], n[CAUSTIC_SUM_HIGH]);
    return sum / float(n[CAUSTIC_DEPOSITS]) * quantum;
}

uint dispatch_index(uint lane, uint3 group)
{
    return (group.y * RESOLVE_ROW + group.x) * RESOLVE_GROUP + lane;
}

// Empties layer `at` of a cell, counted over cells of two.
void drop_layer(CausticsGpu* g, uint at)
{
    g.resolved[at] = uint2(0);
    g.photons[at] = 0.0;
    g.history[at] = 0.0;
    g.fast[at] = uint2(0);
}

[shader("compute")]
[numthreads(RESOLVE_GROUP, 1, 1)]
void clear(uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    uint i = dispatch_index(lane, group);
    CausticsGpu* g = root.caustics;
    if (i >= root.capacity)
        return;
    g.checks[i] = 0;
    for (uint k = 0; k < 4; k++)
        g.accumulated[4 * i + k] = uint4(0);
    drop_layer(g, 2 * i);
    drop_layer(g, 2 * i + 1);
    g.reads[i] = 0;
    g.first_reads[i] = 0;
}

[shader("compute")]
[numthreads(RESOLVE_GROUP, 1, 1)]
void heads(uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    uint i = dispatch_index(lane, group);
    CausticsGpu* g = root.caustics;
    if (i == 0)
        g.counters[CAUSTIC_DEPOSITS] = 0;
    if (i < root.capacity)
        g.heads[i] = PHOTON_END;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void begin()
{
    uint* n = root.caustics.counters;
    if (root.caustics.source.layers == 0)
        return;
    float quantum = root.clear != 0 ? FIRST_QUANTUM : asfloat(n[CAUSTIC_QUANTUM]);
    for (uint k = 0; k < CAUSTIC_COUNTERS; k++)
        n[k] = 0;
    n[CAUSTIC_QUANTUM] = asuint(quantum);
}

// What a cell's resolve finds of its layers.
struct CellState
{
    bool changed;
    bool unsettled;
}

// Resolves layer `k` of cell `i`, the resting (0) or the moving one (1), from its quanta of this
// frame, and empties those. A layer that no photon has lit for as long as it outlives its last
// deposit ends.
void resolve_layer(CausticsGpu* g, uint i, uint k, inout CellState cell)
{
    PhotonSourceGpu* source = g.source;
    uint at = 2 * i + k;
    uint sums = 4 * i + 2 * k;
    uint4 low = g.accumulated[sums];
    uint4 high = g.accumulated[sums + 1];
    uint deposits = low.w;
    uint level = high.w;
    uint2 r = g.resolved[at];
    bool fresh = caustic_history(r) == 0;
    if (fresh && deposits == 0)
        return;
    float3 frame = float3(0.0);
    if (deposits > 0)
    {
        g.accumulated[sums] = uint4(0);
        g.accumulated[sums + 1] = uint4(0);
        float size = exp2(float(g.base_cell_log2 + int(level) - 1));
        float quantum = asfloat(g.counters[CAUSTIC_QUANTUM]);
        frame = wide_sum(low.xyz, high.xyz) * (quantum / (size * size));
    }
    uint life = r.y & 0xFF;
    float delta = caustic_delta(r);
    float3 irradiance = unpack_signed9e5(r.x) * (1.0 / CAUSTIC_STORE_SCALE);
    float limit = max(root.max_temporal_samples, CACHE_RESPONSIVE_SAMPLES);
    float flux = frame_flux(g) * (k == 0 ? source.rest_flux : source.move_flux);
    // While nothing changes a resting layer keeps a long history, and its own short mean tells it
    // when its light has: photons that find a change no signal told of.
    bool steady = root.hold != 0 && k == 0 && source.restless == 0;
    // A cell that a photon reaches only now and then holds single photons unless its history is
    // long, which light that passes on with a copy, or goes out, would trail in. Water stays
    // where it is.
    bool faint = root.faint_samples > 0.0 && (root.hold == 0 || k == 1) && source.moving_copies == 0 && source.restless == 0;
    bool longer = steady || faint;
    // The history of a cell that few photons reach, and how often a frame without a deposit ages
    // it: `life` has 8 bits.
    float least = float(root.cell_lifetime) / CAUSTIC_RARE_LIVES;
    float rare = steady ? lerp(least, CAUSTIC_RARE_SAMPLES, source.room) / source.rest_share : lerp(least, root.faint_samples, source.room);
    uint lifetime = longer ? clamp(uint(ceil(CAUSTIC_RARE_LIVES * rare)), root.cell_lifetime, 255) : root.cell_lifetime;
    float ages = longer ? min(255.0 / (CAUSTIC_RARE_LIVES * rare), 1.0) : 1.0;
    // A frame without deposits estimates no light: it blends in as 0. A cell is made only
    // by a deposit, so its absence says the frames before saw none in it: as many as a cell
    // outlives its last deposit by, since the grid last changed its finest level or emptied,
    // each weighed as this frame's photons' flux over its own, and those before any photon
    // deposited as this frame. A held cell's history moves to this frame's flux. Cells forgot
    // the frames before the last change, so a long history starts after it, and is short where
    // more photons land at once than chance brings to a cell that gets few.
    float history;
    if (k == 1)
        history = fresh ? source.mover_absent
            : g.history[at] * (source.layers == source.layers_before ? flux / source.flux_before : 1.0);
    else if (fresh)
        history = min(source.absent * flux + source.empty, longer ? CACHE_RESPONSIVE_SAMPLES / source.rest_share + float(source.still) : float(lifetime + 1));
    else
        history = g.history[at] * (flux / source.flux);
    float held_photons = fresh ? float(deposits) : g.photons[at];
    if (fresh && longer)
        history = min(history, max(rare / (float(deposits) * float(deposits)), CACHE_RESPONSIVE_SAMPLES / (steady ? source.rest_share : 1.0)));
    // How much history a cell keeps follows its light's change before this frame, which this
    // frame's estimate does not sway: a limit set by the frame itself would let a bright frame
    // count for more than a dim one. A new cell's light has just changed.
    if (steady)
        limit = max(root.steady_samples / source.rest_share * saturate(g.photons[at] * rare / CAUSTIC_RARE_PHOTONS), rare);
    else if (faint && rare > limit && source.settling == 0 && CAUSTIC_FAINT_PHOTONS / max(held_photons, 1e-3) > limit)
        limit = clamp(CAUSTIC_FAINT_PHOTONS / max(held_photons, 1e-3), limit, rare);
    else if (fresh || source.settling > 0 || abs(delta) > CAUSTIC_RESPONSIVE_DELTA)
        limit = CACHE_RESPONSIVE_SAMPLES;
    // As many frames of history where frames pass between the shots of a light that moves.
    if (!steady && root.hold != 0)
        limit = max(limit / float(source.interval), 2.0);
    uint2 kept = fresh ? uint2(0) : g.fast[at];
    float3 fast = unpack_signed9e5(kept.x) * (1.0 / CAUSTIC_STORE_SCALE);
    // A frame of fewer photons, which carry more flux each, spreads by as much more.
    float thinner = k == 0 && !fresh ? flux / source.flux : 1.0;
    float spread = asfloat(kept.y) * thinner;
    float before_photons = g.photons[at] / thinner;
    fast = lerp(fast, frame, 1.0 / min(history + 1.0, CACHE_RESPONSIVE_SAMPLES));
    if (history == 0.0)
    {
        irradiance = frame;
        delta = 0.0;
    }
    else
    {
        float before = luminance_rec2020(abs(irradiance));
        float now = luminance_rec2020(abs(frame));
        float change = clamp((now - before) / max(before, 1e-30), -1.0, CAUSTIC_CHANGE_MAX);
        delta = lerp(delta, change, CAUSTIC_DELTA_RATE);
        history = min(history, limit);
        irradiance = (irradiance * history + frame) / (history + 1.0);
        float off = now - before;
        spread = lerp(spread, off * off, 1.0 / min(history + 1.0, CAUSTIC_SPREAD_SAMPLES));
        // The short mean holds about 2 / rate - 1 frames, and its variance is a frame's over
        // those: as measured, and at least that of photons of the cell's mean flux.
        if ((steady || faint) && history >= 2.0 * CACHE_RESPONSIVE_SAMPLES)
        {
            float quick = luminance_rec2020(abs(fast));
            float held = 2.0 * CACHE_RESPONSIVE_SAMPLES - 1.0;
            float variance = max(spread, before * max(before, quick) / max(before_photons, 1e-3)) / held;
            float d = quick - before;
            bool changed = d * d > root.change_sigmas * root.change_sigmas * variance;
            cell.changed = cell.changed || (changed && steady);
            if (changed)
            {
                irradiance = fast;
                history = CACHE_RESPONSIVE_SAMPLES - 1.0;
            }
        }
    }
    history = min(history + 1.0, limit);
    float photons = lerp(before_photons, float(deposits), 1.0 / history);
    life = deposits > 0 ? 0 : life + (unit_float(hash_combine(hash_combine(g.frame, i), k + 1)) < ages ? 1 : 0);
    if (life > lifetime)
    {
        drop_layer(g, at);
        return;
    }
    uint state = life | (min(uint(ceil(history)), 255u) << 8) | (pack_half(delta) << 16);
    // Rounded at random, so a dim cell's mean keeps creeping toward its frames.
    float u = unit_float(hash_combine(g.frame, i));
    g.resolved[at] = uint2(pack_signed9e5(irradiance * CAUSTIC_STORE_SCALE, u), state);
    g.photons[at] = photons;
    g.history[at] = history;
    g.fast[at] = uint2(pack_signed9e5(fast * CAUSTIC_STORE_SCALE, u), asuint(spread));
}

[shader("compute")]
[numthreads(RESOLVE_GROUP, 1, 1)]
void resolve(uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    uint i = dispatch_index(lane, group);
    CausticsGpu* g = root.caustics;
    bool occupied = false;
    bool evicted = false;
    bool read = false;
    bool newly_read = false;
    CellState cell = {};
    if (i < root.capacity && g.checks[i] != 0 && g.checks[i] != CACHE_TOMBSTONE)
    {
        for (uint k = 0; k < 2; k++)
        {
            if ((g.source.layers & (1u << k)) != 0)
                resolve_layer(g, i, k, cell);
        }
        // Where nothing moves any more all light has gone to the resting layer.
        if (g.source.movers == 0 && g.source.settling == 0)
            drop_layer(g, 2 * i + 1);
        float resting = g.history[2 * i];
        occupied = resting > 0.0 || g.history[2 * i + 1] > 0.0;
        evicted = !occupied;
        if (evicted)
        {
            g.checks[i] = CACHE_TOMBSTONE;
            g.reads[i] = 0;
            g.first_reads[i] = 0;
        }
        else
        {
            uint stamp = g.reads[i];
            read = stamp != 0 && g.frame + 1 - stamp <= CAUSTIC_READ_FRAMES;
            // A cell that has held light since a read first found it has been measured, however
            // often the view's jittered reads find it since.
            uint first = g.first_reads[i];
            if (read && first == 0)
                first = stamp;
            g.first_reads[i] = first;
            newly_read = read && g.frame + 1 - first < CAUSTIC_READ_FRAMES;
            cell.changed = cell.changed && read;
            cell.unsettled = read && (g.source.layers & CAUSTIC_RESTS) != 0 && resting > 0.0 && resting * g.source.rest_share < min(root.settled_samples, lerp(float(root.cell_lifetime) / CAUSTIC_RARE_LIVES, CAUSTIC_RARE_SAMPLES, g.source.room));
        }
    }
    count_add(g.counters + CAUSTIC_OCCUPIED, occupied);
    count_add(g.counters + CAUSTIC_READ, read);
    count_add(g.counters + CAUSTIC_FRESH, newly_read);
    count_add(g.counters + CAUSTIC_EVICTED, evicted);
    count_add(g.counters + CAUSTIC_CHANGED, cell.changed);
    count_add(g.counters + CAUSTIC_UNSETTLED, cell.unsettled);
}

// One thread per slot, after the resolve.
[shader("compute")]
[numthreads(RESOLVE_GROUP, 1, 1)]
void sweep(uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    uint i = dispatch_index(lane, group);
    CausticsGpu* g = root.caustics;
    if (i < root.capacity && g.checks[i] == CACHE_TOMBSTONE && sweeps(g.checks, g.capacity_mask, i))
        g.checks[i] = 0;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void finish()
{
    uint* n = root.caustics.counters;
    float quantum = asfloat(n[CAUSTIC_QUANTUM]);
    uint deposits = n[CAUSTIC_DEPOSITS];
    CausticStatsGpu s;
    s.started = n[CAUSTIC_STARTED];
    s.deposits = deposits;
    s.overflows = n[CAUSTIC_OVERFLOWS];
    s.occupied = n[CAUSTIC_OCCUPIED];
    s.evicted = n[CAUSTIC_EVICTED];
    s.quantum = quantum;
    PhotonSourceGpu* p = root.caustics.source;
    s.finest = p.finest;
    s.seen = n[CAUSTIC_SEEN];
    s.read = n[CAUSTIC_READ];
    s.fresh = n[CAUSTIC_FRESH];
    s.list_wanted = p.list_wanted;
    s.frame = root.caustics.frame;
    s.changed = n[CAUSTIC_CHANGED];
    s.unsettled = n[CAUSTIC_UNSETTLED];
    s.restless = p.restless;
    s.interval = p.rest_interval;
    s.layers = p.layers;
    s.movers = p.movers;
    s.still = p.still;
    *root.stats = s;
    float flux = frame_flux(root.caustics);
    bool rests = (p.layers & CAUSTIC_RESTS) != 0;
    if ((p.layers & CAUSTIC_MOVES) != 0)
    {
        p.mover_since = 0;
        p.mover_absent = min(p.mover_absent + 1.0, 255.0);
    }
    p.layers_before = p.layers;
    p.flux_before = flux * p.move_flux;
    flux *= p.rest_flux;
    // Only the frames of the resting casters' photons measure what is left to settle.
    if (rests)
        p.unsettled = s.unsettled;
    // Too many cells found their light gone for chance: whatever changed, all follow it.
    if (root.hold != 0 && s.changed > max(CAUSTIC_CHANGED_LEAST, uint(CAUSTIC_CHANGED_SHARE * float(s.read))))
        p.restless = CAUSTIC_RESTLESS;

    if (s.started > 0 && rests)
        p.yield = lerp(p.yield, float(s.seen) / float(s.started), (1.0 - SOURCE_YIELD_HISTORY) * p.started_share);
    p.read = s.read;
    p.fresh = s.fresh;
    p.measured = min(p.measured + 1, CAUSTIC_READ_FRAMES);

    // The grid's finest level: one coarser while the resolve leaves more than CAUSTIC_LOAD_HIGH
    // of the grid occupied, one finer below CAUSTIC_LOAD_LOW, so that casters too wide for the
    // grid give up their finest cells rather than overflow it. A level changes the load by about
    // 4, which the band spans with room to spare; cells of the level left stay occupied until
    // they are evicted, so a level holds for longer than a cell lives before it moves again.
    // Only a resolved frame counts toward the frames a level has held: one whose photons did not
    // run measured nothing, and the resolve takes each counted frame a cell was absent as 0. The
    // move waits for the next frame's `weigh`, since this frame's gathers read at this level.
    float load = float(n[CAUSTIC_OCCUPIED]) / float(root.capacity);
    uint top = p.top;
    uint finest = p.finest;
    uint held = p.held + 1;
    // Frames before any photon deposited have no flux of their own: they wait to be weighed as
    // the first frame that has one.
    float empty = p.empty;
    float absent = p.absent;
    // The frames of the resting casters' photons alone tell what an absent cell of theirs lacks.
    if (!rests)
        flux = p.flux;
    else if (n[CAUSTIC_DEPOSITS] == 0 && absent == 0.0)
        empty += 1.0;
    else
    {
        absent += (empty + 1.0) / flux;
        empty = 0.0;
    }
    // Long histories leave the grid before a level does.
    bool spare = (root.hold != 0 || root.faint_samples > 0.0) && (p.room > 0.0 || !rests);
    if (held > root.cell_lifetime && ((load > CAUSTIC_LOAD_HIGH && finest < top && !spare) || (load < CAUSTIC_LOAD_LOW && finest > 0)))
    {
        finest = load > CAUSTIC_LOAD_HIGH ? finest + 1 : finest - 1;
        held = 0;
        absent = 0.0;
        empty = 0.0;
        // What the level left holds goes before the next move: every frame's photons light the
        // new one until then, and one more, since `choose_layers` counts first.
        p.room = 0.0;
        if (root.hold != 0)
            p.restless = max(p.restless, root.cell_lifetime + 2);
    }
    else
        p.room = saturate(p.room + (load > CAUSTIC_LOAD_TIGHT ? -1.0 / 8.0 : load < CAUSTIC_LOAD_ROOMY ? 1.0 / 64.0 : 0.0));
    if (rests)
    {
        p.since = 0;
        p.still = min(p.still + 1, 255u);
    }
    p.next_finest = finest;
    p.held = held;
    p.absent = absent;
    p.empty = empty;
    p.flux = flux;
    if (deposits > 0)
    {
        float sum = wide_sum(n[CAUSTIC_SUM_LOW], n[CAUSTIC_SUM_HIGH]);
        float next = sum / float(deposits) * quantum / CAUSTIC_QUANTA;
        // Every flux divides by the quantum, which a denormal has no precision for: the one
        // held stays, and `grid_deposit`'s random rounding keeps smaller fluxes unbiased.
        if (next >= F32_MIN_NORMAL && isfinite(next))
            n[CAUSTIC_QUANTUM] = asuint(next);
    }
}
