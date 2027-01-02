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
// A cell that a photon reaches only now and then shows single photons unless its history is long, in
// which light that moves on or goes out would trail. So such a cell keeps a long history only while
// the lights and copies of the scene stay as they are (`PhotonSourceGpu.restless`), and lets go of it
// once its last frames leave it by more than chance (`CHANGE_SIGMAS`), as under a producer's surface.
// Cells of long histories stay in the grid for longer, so the histories shorten as it fills.
//
// Where light moves, as under water, a cell keeps the history that a Kalman filter of its light would:
// how far frames leave the mean is the noise of their photons, which the sum of their squared fluxes
// gives, and the light's own change, and the more of it is change, the fewer frames tell of the light
// now. A few photons always count (`MOVING_PHOTONS`), so that cells of little light don't flicker.
//
// While nothing changes at all photons run in some frames only (`casters`' `choose_shot`), and the grid
// stays as it is in the others: a frame here is one whose photons ran. The view then sees the same
// noise for frames on end, which its denoiser takes for detail, so every cell keeps a long history.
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
}
ORR_ROOT(Root);

// The quantum before any deposit: small, so a frame's first photons keep their precision, which
// the cells' signed 64-bit sums allow.
static const float FIRST_QUANTUM = 2e-10;

// Frames of history a cell keeps that photons reach rarely, and the photons over its history past
// which a cell keeps less.
static const float RARE_SAMPLES = 128.0;
static const float RARE_PHOTONS = 64.0;
// Frames of history a cell keeps while nothing changes, the photons over a rarely lit cell's history
// from which on it keeps them all, and the frames from which on it has settled.
static const float STEADY_SAMPLES = 240.0;
static const float STEADY_PHOTONS = 16.0;
static const float SETTLED_SAMPLES = 64.0;
// Histories a cell outlives its last deposit by, so that nearly all of its light has shown.
static const float RARE_LIVES = 4.0;

// The photons at least that the history of a cell holds whose light moves, and the noise up to which
// a cell's spread is chance, which neither of the two measures exactly.
static const float MOVING_PHOTONS = 4.0;
static const float CHANCE = 1.5;

// How far the mean of a cell's last frames leaves its long one before it takes over, in standard
// deviations, and the frames over which a cell measures how far its frames spread, at least and at
// most.
static const float CHANGE_SIGMAS = 4.0;
static const float SPREAD_SAMPLES_MIN = 16.0;
static const float SPREAD_SAMPLES_MAX = 32.0;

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

[shader("compute")]
[numthreads(RESOLVE_GROUP, 1, 1)]
void clear(uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    uint i = dispatch_index(lane, group);
    CausticsGpu* g = root.caustics;
    if (i >= root.capacity)
        return;
    g.checks[i] = 0;
    g.accumulated[2 * i] = uint4(0);
    g.accumulated[2 * i + 1] = uint4(0);
    g.resolved[i] = uint2(0);
    g.photons[i] = 0.0;
    g.history[i] = 0.0;
    g.recent[i] = uint2(0);
    g.noise[i] = uint2(0);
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
    root.stats.started = 0;
    if (root.caustics.source.shoots == 0)
        return;
    float quantum = root.clear != 0 ? FIRST_QUANTUM : asfloat(n[CAUSTIC_QUANTUM]);
    for (uint k = 0; k < CAUSTIC_COUNTERS; k++)
        n[k] = 0;
    n[CAUSTIC_QUANTUM] = asuint(quantum);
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
    bool changed = false;
    bool unsettled = false;
    if (i < root.capacity && g.checks[i] != 0 && g.checks[i] != CACHE_TOMBSTONE)
    {
        uint4 low = g.accumulated[2 * i];
        uint4 high = g.accumulated[2 * i + 1];
        uint deposits = low.w;
        uint level = high.w;
        float3 frame = float3(0.0);
        float frame_noise = 0.0;
        if (deposits > 0)
        {
            float size = exp2(float(g.base_cell_log2 + int(level) - 1));
            float quantum = asfloat(g.counters[CAUSTIC_QUANTUM]);
            frame = wide_sum(low.xyz, high.xyz) * (quantum / (size * size));
            float photon = quantum * CAUSTIC_QUANTA / (size * size);
            // At least that of photons of one flux each: the sum holds less where the frame's quantum is
            // far too small for its photons.
            float mean = luminance_rec2020(abs(frame));
            frame_noise = max(float(g.noise[i].x) / CAUSTIC_SQUARES * photon * photon, mean * mean / float(deposits));
        }
        uint2 r = g.resolved[i];
        uint life = r.y & 0xFF;
        float delta = caustic_delta(r);
        float3 irradiance = unpack_signed9e5(r.x) * (1.0 / CAUSTIC_STORE_SCALE);
        float limit = max(root.max_temporal_samples, CAUSTIC_RESPONSIVE_SAMPLES);
        float flux = frame_flux(g);
        // A frame without deposits estimates no light: it blends in as 0. A cell is made only
        // by a deposit, so its absence says the frames before saw none in it: as many as a cell
        // outlives its last deposit by, since the grid last changed its finest level or emptied,
        // each weighed as this frame's photons' flux over its own, and those before any photon
        // deposited as this frame. A held cell's history moves to this frame's flux.
        PhotonSourceGpu* source = root.caustics.source;
        bool fresh = caustic_history(r) == 0;
        // The history of a rarely lit cell, and the frames without a deposit it lives.
        bool settled = source.restless == 0;
        float lives = lerp(float(root.cell_lifetime), RARE_LIVES * RARE_SAMPLES, source.room);
        float rare = lives / RARE_LIVES;
        if (!settled)
            lives = float(root.cell_lifetime);
        // This frame's flux over the last resolved frame's: that of its photons, and so how much
        // rarer they are, unless a light changed.
        float thinner = fresh ? 1.0 : flux / source.flux;
        bool relit = source.restless == CAUSTIC_RESTLESS;
        float photons = fresh ? float(deposits) : g.photons[i] / (relit ? 1.0 : thinner);
        float history;
        if (fresh)
        {
            history = source.absent * flux + source.empty;
            // The frames before the last change say nothing of the light now, and more photons at
            // once than chance brings to a rarely lit cell show that it is not one.
            history = settled
                ? min(history, min(CAUSTIC_RESPONSIVE_SAMPLES + float(source.still), max(rare / (photons * photons), CAUSTIC_RESPONSIVE_SAMPLES)))
                : min(history, float(root.cell_lifetime + 1));
        }
        else
            history = g.history[i] * thinner;
        // How much history a cell keeps follows its light's change before this frame, which this
        // frame's estimate does not sway: a limit set by the frame itself would let a bright frame
        // count for more than a dim one. A new cell's light has just changed.
        float rare_limit = min(RARE_PHOTONS / max(photons, 1e-3), rare);
        bool steady = settled && source.flows == 0;
        if (steady)
            limit = max(limit, max(STEADY_SAMPLES * saturate(photons * rare / STEADY_PHOTONS), rare));
        else if (settled && rare_limit > limit)
            limit = rare_limit;
        else if (fresh || abs(delta) > CAUSTIC_RESPONSIVE_DELTA)
            limit = CAUSTIC_RESPONSIVE_SAMPLES;
        uint2 kept = g.recent[i];
        float3 recent = unpack_signed9e5(kept.x) * (1.0 / CAUSTIC_STORE_SCALE);
        recent = lerp(recent, frame, 1.0 / min(history + 1.0, CAUSTIC_RESPONSIVE_SAMPLES));
        // `recent` still holds frames of the photons before, so more of them narrow the spread only as
        // it measures them, and so does the noise, which the spread is held against.
        float spread = asfloat(kept.y) * max(thinner, 1.0);
        float noise = asfloat(g.noise[i].y) * max(thinner, 1.0);
        if (!steady && !fresh)
        {
            float moved = spread - CHANCE * noise;
            if (moved > 0.0)
                limit = min(limit, max(max(noise / moved, MOVING_PHOTONS / max(photons, 1e-3)), 1.0));
        }
        if (history == 0.0)
        {
            irradiance = frame;
            delta = 0.0;
            spread = frame_noise;
            noise = frame_noise;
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
            float rate = 1.0 / clamp(history + 1.0, fresh ? 1.0 : SPREAD_SAMPLES_MIN, SPREAD_SAMPLES_MAX);
            spread = lerp(spread, off * off, rate);
            noise = lerp(noise, frame_noise, rate);
            // A running mean of n frames varies as one of 2 n - 1 frames that weigh alike, each by
            // the spread measured, and at least by that of photons of the cell's mean flux.
            if (settled && history >= 2.0 * CAUSTIC_RESPONSIVE_SAMPLES)
            {
                float quick = luminance_rec2020(abs(recent));
                float variance = max(spread, before * max(before, quick) / max(photons, 1e-3)) / (2.0 * CAUSTIC_RESPONSIVE_SAMPLES - 1.0);
                if ((quick - before) * (quick - before) > CHANGE_SIGMAS * CHANGE_SIGMAS * variance)
                {
                    irradiance = recent;
                    history = CAUSTIC_RESPONSIVE_SAMPLES - 1.0;
                    changed = steady;
                }
            }
        }
        history = min(history + 1.0, limit);
        // The frames before a new cell's first deposit count toward its photons as toward its light.
        photons = lerp(fresh ? 0.0 : photons, float(deposits), 1.0 / history);
        // `life` is the share of its life a cell has spent since its last deposit, 255 for all of it,
        // so that one which ages faster from this frame on still lets go of its light first.
        float ages = 255.0 / (lives + 1.0) + unit_float(hash_combine(hash_combine(g.frame, i), 1));
        life = deposits > 0 ? 0 : min(life + uint(ages), 255);
        evicted = life == 255;
        if (evicted)
        {
            g.checks[i] = CACHE_TOMBSTONE;
            g.resolved[i] = uint2(0);
            g.photons[i] = 0.0;
            g.history[i] = 0.0;
            g.recent[i] = uint2(0);
            g.noise[i] = uint2(0);
            g.reads[i] = 0;
            g.first_reads[i] = 0;
        }
        else
        {
            uint state = life | (min(uint(ceil(history)), 255u) << 8) | (pack_half(delta) << 16);
            // Rounded at random, so a dim cell's mean keeps creeping toward its frames.
            float u = unit_float(hash_combine(g.frame, i));
            g.resolved[i] = uint2(pack_signed9e5(irradiance * CAUSTIC_STORE_SCALE, u), state);
            g.photons[i] = photons;
            g.history[i] = history;
            g.recent[i] = uint2(pack_signed9e5(recent * CAUSTIC_STORE_SCALE, u), asuint(spread));
            g.noise[i] = uint2(0, asuint(noise));
            occupied = true;
            uint stamp = g.reads[i];
            read = stamp != 0 && g.frame + 1 - stamp <= CAUSTIC_READ_FRAMES;
            // A cell that has held light since a read first found it has been measured, however
            // often the view's jittered reads find it since.
            uint first = g.first_reads[i];
            if (read && first == 0)
                first = stamp;
            g.first_reads[i] = first;
            newly_read = read && g.frame + 1 - first < CAUSTIC_READ_FRAMES;
            changed = changed && read;
            unsettled = read && history < min(SETTLED_SAMPLES, rare);
        }
        if (deposits > 0)
        {
            g.accumulated[2 * i] = uint4(0);
            g.accumulated[2 * i + 1] = uint4(0);
        }
    }
    count_add(g.counters + CAUSTIC_OCCUPIED, occupied);
    count_add(g.counters + CAUSTIC_READ, read);
    count_add(g.counters + CAUSTIC_FRESH, newly_read);
    count_add(g.counters + CAUSTIC_EVICTED, evicted);
    count_add(g.counters + CAUSTIC_CHANGED, changed);
    count_add(g.counters + CAUSTIC_UNSETTLED, unsettled);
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
    if (root.caustics.source.shoots == 0)
        return;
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
    s._pad2 = 0;
    *root.stats = s;

    if (s.started > 0)
        p.yield = lerp(float(s.seen) / float(s.started), p.yield, SOURCE_YIELD_HISTORY);
    p.read = s.read;
    p.fresh = s.fresh;
    p.measured = min(p.measured + 1, CAUSTIC_READ_FRAMES);
    p.unsettled = n[CAUSTIC_UNSETTLED];
    p.since = 0;
    if (n[CAUSTIC_CHANGED] > max(CAUSTIC_CHANGED_LEAST, uint(CAUSTIC_CHANGED_SHARE * float(s.read))))
        p.restless = CAUSTIC_RESTLESS;
    if (n[CAUSTIC_MOVED] >= CAUSTIC_MOVED_LEAST)
        p.flows = CAUSTIC_RESTLESS;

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
    float flux = frame_flux(root.caustics);
    float empty = p.empty;
    float absent = p.absent;
    if (n[CAUSTIC_DEPOSITS] == 0 && absent == 0.0)
        empty += 1.0;
    else
    {
        absent += (empty + 1.0) / flux;
        empty = 0.0;
    }
    // Long histories leave the grid before a level does, and come back once the level left has.
    if (held > root.cell_lifetime && ((load > CAUSTIC_LOAD_HIGH && finest < top && p.room == 0.0) || (load < CAUSTIC_LOAD_LOW && finest > 0)))
    {
        finest = load > CAUSTIC_LOAD_HIGH ? finest + 1 : finest - 1;
        held = 0;
        absent = 0.0;
        empty = 0.0;
        p.room = 0.0;
        // What the level left holds goes before the next move, which takes frames whose photons run.
        p.restless = max(p.restless, root.cell_lifetime + 2);
    }
    else
        p.room = saturate(p.room + (load > CAUSTIC_LOAD_TIGHT ? -1.0 / 8.0 : load < CAUSTIC_LOAD_ROOMY ? 1.0 / 64.0 : 0.0));
    p.still = min(p.still + 1, 255);
    p.restless = max(p.restless, 1) - 1;
    p.flows = max(p.flows, 1) - 1;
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
