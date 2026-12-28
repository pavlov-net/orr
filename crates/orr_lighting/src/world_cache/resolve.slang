// The world cache's resolve, once per frame in the scene pass: `begin` settles the global
// light rescale, `resolve` blends every cell's samples into its resolved value and evicts
// stale cells, leaving tombstones, `sweep` empties the tombstones no key lies past, `finish`
// writes the frame's statistics.
#include "orr_root.h"
import orr_color.luminance;
import orr_shaders.packing;
import orr_shaders.random;
import orr_scene.tables;
import orr_scene.view;
import orr_lighting.world_cache;

struct Root
{
    WorldCacheGpu* cache;
    SceneRoot* scene;
    WorldCacheStatsGpu* stats;   // the frame slot's readback
    uint capacity;
    uint cell_lifetime;          // frames without a sample before eviction
    float max_temporal_samples;
    uint clear;                  // 1: empty every cell and start the light estimate over
    uint frame;                  // low bits of the frame index, which the rounding draws by
    float step;                  // what every cell is multiplied by, to try the lights changing
    float changed_samples;       // samples of history a cell keeps while its light changes
    float snap;                  // the change of a cell's light, as a share of it, that it takes over at once; 0 for none
    float snap_noise;            // and that change's square, in variances of its frames
    float hint;                  // samples of history a cell keeps for a while after a light changed; 0 for all
    float fresh;                 // samples of history that every cell keeps at once, as lights changed; 0 for all
    uint sweep_first;            // the first of the workgroups of cells this frame's sweep looks at
    uint _pad0;
    uint _pad1;
}

ORR_ROOT(Root);

// When the global light falls, every cell scales by the fall before its blend; rises are
// left to accumulation.
[shader("compute")]
[numthreads(1, 1, 1)]
void begin()
{
    uint* n = root.cache.counters;
    if (root.clear != 0)
    {
        for (uint k = 0; k < COUNTERS; k++)
            n[k] = 0;
    }
    float light = global_light(*root.scene.sky_stats);
    float last = asfloat(n[COUNT_LIGHT_ESTIMATE]);
    if (!isfinite(light))
        light = last;
    float change = last > 0.0 ? light / last : 1.0;
    n[COUNT_OCCUPIED] = 0;
    n[COUNT_EVICTED] = 0;
    n[COUNT_LIGHT_ESTIMATE] = asuint(light);
    n[COUNT_RESCALE] = asuint(min(change, 1.0) * root.step);
    // A rise takes back the fall it undoes, so a flicker adds up to none.
    n[COUNT_FALL] = asuint(max(1.0 - change * (1.0 - CACHE_FALL_KEEP * asfloat(n[COUNT_FALL])), 0.0));
}

static const uint RESOLVE_GROUP = 256;
static const uint RESOLVE_ROW = 4096;   // workgroups per row of the dispatch

[shader("compute")]
[numthreads(RESOLVE_GROUP, 1, 1)]
void resolve(uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    uint i = (group.y * RESOLVE_ROW + group.x) * RESOLVE_GROUP + lane;
    WorldCacheGpu* c = root.cache;
    bool occupied = false;
    bool evicted = false;
    if (i < root.capacity)
    {
        if (root.clear != 0)
        {
            c.checks[i] = 0;
            c.accumulated[i] = uint4(0);
            c.resolved[i] = uint2(0);
            c.change[i] = 0;
            if (c.premultiplied != nullptr)
            {
                c.premultiplied_accumulated[i] = uint4(0);
                c.premultiplied[i] = uint2(0);
            }
        }
        else if (c.checks[i] != 0 && c.checks[i] != CACHE_TOMBSTONE)
        {
            float rescale = asfloat(c.counters[COUNT_RESCALE]);
            uint4 a = c.accumulated[i];
            uint2 r = c.resolved[i];
            uint life = r.y & 0xFF;
            float history = cache_history(r);
            bool responsive = cache_responsive_flag(r);
            float3 resolved = cache_radiance(r) * rescale;
            // The premultiplied light follows the cell's E / pi: the same weights, the same life.
            bool premultiplies = c.premultiplied != nullptr;
            float3 scattered = premultiplies ? unpack_rgb9e5(c.premultiplied[i].y) * (rescale / CACHE_STORE_SCALE) : float3(0.0);
            float3 scattered_sum = premultiplies ? asfloat(c.premultiplied_accumulated[i].xyz) * rescale : float3(0.0);
            // A scaled value is a guess for cells lit by other light: it keeps the share of its
            // history that the global light kept, however small, which the next samples outweigh.
            if (rescale < 1.0)
                history *= rescale;
            // A cell's light change moves only with its samples and the global light.
            bool changes = a.w != 0 || rescale != 1.0;
            LightChange change = LightChange();
            if (changes)
            {
                change = unpack_light_change(c.change[i]);
                change.fast *= rescale;
                change.sigma *= rescale;
            }
            if (a.w == 0)
            {
                life += 1;
                evicted = life > root.cell_lifetime;
            }
            else
            {
                float n = float(a.w) / float(CACHE_SAMPLE_PARTS);
                float3 sum = asfloat(a.xyz) * rescale;
                float now = luminance_rec2020(sum) / n;
                float limit = max(root.max_temporal_samples, CACHE_RESPONSIVE_SAMPLES);
                if (history == 0.0)
                {
                    resolved = sum / n;
                    scattered = scattered_sum / n;
                    change.fast = now;
                    change.sigma = 0.0;
                }
                else
                {
                    // The history a cell keeps follows its light's change before this frame,
                    // which its last resolve left in its flag (a rescale scales that change with
                    // the light), and the falls of the global light, so a frame never sets its own
                    // weight.
                    if (responsive)
                        limit = root.changed_samples;
                    if (asfloat(c.counters[COUNT_FALL]) > LIGHT_CHANGE_SHARE)
                        limit = CACHE_FALL_SAMPLES;
                    if (root.hint > 0.0)
                        limit = min(limit, root.hint);
                    history = min(history, limit);
                    float moved = n / (history + n);
                    resolved = lerp(resolved, sum / n, moved);
                    scattered = lerp(scattered, scattered_sum / n, moved);
                    change = light_change_after(change, now, moved);
                }
                history = min(min(history + n, limit), 255.0);
                life = 0;
            }
            if (evicted)
            {
                c.checks[i] = CACHE_TOMBSTONE;
                c.resolved[i] = uint2(0);
                if (premultiplies)
                    c.premultiplied[i] = uint2(CACHE_TOMBSTONE, 0);
            }
            else
            {
                if (!all(isfinite(resolved)) || !all(isfinite(scattered)))
                {
                    resolved = float3(0.0);
                    scattered = float3(0.0);
                    history = 0.0;
                    change = LightChange();
                }
                if (changes)
                {
                    float before = luminance_rec2020(resolved);
                    responsive = light_changed(change, before);
                    float d = change.fast - before;
                    if (root.snap > 0.0 && before > 0.0 && abs(d) > root.snap * before && d * d > root.snap_noise * change.sigma * change.sigma)
                    {
                        // The light is now what the fast mean says: scale the old light to it, as
                        // for a fall of the global light, and keep little of its history.
                        float scale = change.fast / before;
                        resolved *= scale;
                        scattered *= scale;
                        change.sigma *= min(scale, 1.0);
                        history = min(history, root.changed_samples) * min(scale, 1.0 / scale);
                    }
                    c.change[i] = pack_light_change(change);
                }
                // Its old light stays for whom any light will do until its next samples outweigh it.
                if (root.fresh > 0.0)
                    history = min(history, root.fresh);
                uint state = life | cache_history_bits(history) | (responsive ? CACHE_FLAG_RESPONSIVE : 0u);
                // Rounded at random: a frame's move toward its samples is often under half a step
                // of a channel well below the cell's brightest (one shared exponent), which
                // rounding to nearest would drop every frame, holding the channel where the last
                // large sample left it.
                float u = unit_float(pcg(i ^ pcg(root.frame)));
                c.resolved[i] = uint2(pack_rgb9e5(resolved * CACHE_STORE_SCALE, u), state);
                // A lookup passes over a cell yet to settle as it does a tombstone.
                if (premultiplies)
                    c.premultiplied[i] = uint2(cache_settled(c, history) ? c.checks[i] : CACHE_TOMBSTONE, pack_rgb9e5(scattered * CACHE_STORE_SCALE, u));
                occupied = true;
            }
            c.accumulated[i] = uint4(0);
            if (premultiplies)
                c.premultiplied_accumulated[i] = uint4(0);
        }
    }
    count_add(c.counters + COUNT_OCCUPIED, occupied);
    count_add(c.counters + COUNT_EVICTED, evicted);
}

// One thread per slot of this frame's share of them, after the resolve. A tombstone kept some frames
// longer only lengthens the lookups that pass it.
[shader("compute")]
[numthreads(RESOLVE_GROUP, 1, 1)]
void sweep(uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    uint i = (root.sweep_first + group.y * RESOLVE_ROW + group.x) * RESOLVE_GROUP + lane;
    WorldCacheGpu* c = root.cache;
    if (i < root.capacity && c.checks[i] == CACHE_TOMBSTONE && sweeps(c.checks, c.capacity_mask, i))
    {
        c.checks[i] = 0;
        if (c.premultiplied != nullptr)
            c.premultiplied[i] = uint2(0);
    }
}

// Copies the counters into the frame's readback: the resolve's, and the lookups and samples
// of the views since the last resolve, which it then clears.
[shader("compute")]
[numthreads(1, 1, 1)]
void finish()
{
    uint* n = root.cache.counters;
    WorldCacheStatsGpu s;
    s.occupied = n[COUNT_OCCUPIED];
    s.evicted = n[COUNT_EVICTED];
    s.queries = n[COUNT_HITS] + n[COUNT_MISSES];
    s.hits = n[COUNT_HITS];
    s.updates = n[COUNT_UPDATES];
    s.overflows = n[COUNT_OVERFLOWS];
    s.rescale = asfloat(n[COUNT_RESCALE]);
    s.light_estimate = asfloat(n[COUNT_LIGHT_ESTIMATE]);
    s.sparse_candidates = n[COUNT_SPARSE_CANDIDATES];
    s.sparse_ends = n[COUNT_SPARSE_ENDS];
    *root.stats = s;
    n[COUNT_MISSES] = 0;
    n[COUNT_HITS] = 0;
    n[COUNT_UPDATES] = 0;
    n[COUNT_OVERFLOWS] = 0;
    n[COUNT_SPARSE_CANDIDATES] = 0;
    n[COUNT_SPARSE_ENDS] = 0;
}
