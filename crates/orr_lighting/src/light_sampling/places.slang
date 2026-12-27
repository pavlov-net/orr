// Ages the lights each cell of the lights by place holds (`orr_lighting.light_places`) and draws
// its samples for this frame.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_scene.surface;
import orr_scene.material;
import orr_scene.tables;
import orr_lighting.light_sampling;
import orr_lighting.light_places;
import orr_lighting.world_cache;

extern struct Surface : ISurfaces = StandardSurface;

// Frames without a light after which a cell is given up.
static const uint PLACE_AGE = 120;
// The weight below which a light leaves its cell, and the weight a cell needs for half its share.
static const float PLACE_LEAST = 0.05;
static const float PLACE_HALF = 2.0;

struct Root
{
    LightSetGpu* set;
    LightPlacesGpu* places;
    float share;
    float keep;
    uint reset;
    uint frame;
    uint seed;
    uint resample;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

groupshared uint held_ids[PLACE_LIGHTS];
groupshared float held_weights[PLACE_LIGHTS];
groupshared float held_tries[PLACE_LIGHTS];
groupshared uint occupied;
groupshared uint fed_lights;

[shader("compute")]
[numthreads(PLACE_DRAWS, 1, 1)]
void main(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    LightPlacesGpu* c = root.places;
    LightSetGpu* set = root.set;
    PlaceCell* cell = c.cells + group.x;
    if (lane == 0)
    {
        if (root.reset != 0)
            c.checks[group.x] = 0;
        else if (c.checks[group.x] == CACHE_TOMBSTONE && sweeps(c.checks, c.mask, group.x))
            c.checks[group.x] = 0;
        uint check = c.checks[group.x];
        occupied = check != 0 && check != CACHE_TOMBSTONE ? 1 : 0;
        fed_lights = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (occupied == 0)
    {
        if (root.reset != 0)
        {
            if (lane < PLACE_LIGHTS)
            {
                cell.ids[lane] = 0;
                cell.fed[lane] = 0;
                cell.weights[lane] = 0.0;
                cell.tries[lane] = 0.0;
            }
            if (lane < PLACE_POINTS)
                cell.points[lane] = uint4(0);
            if (lane == 0)
            {
                cell.age = 0;
                cell.share = 0.0;
            }
        }
        return;
    }
    if (lane < PLACE_LIGHTS)
    {
        uint id = cell.ids[lane];
        uint fed = cell.fed[lane];
        float w = id != 0 ? cell.weights[lane] * root.keep + float(fed >> 16) : 0.0;
        float t = id != 0 ? cell.tries[lane] * root.keep + float(fed & 0xffff) : 0.0;
        if (id != 0 && (!(t > PLACE_LEAST) || id - 1 > feedback_environment(set) || !(global_selection(set, id - 1) > 0.0)))
        {
            id = 0;
            w = 0.0;
            t = 0.0;
        }
        held_ids[lane] = id;
        held_weights[lane] = w;
        held_tries[lane] = t;
        if (fed > 0)
            InterlockedAdd(fed_lights, 1);
    }
    GroupMemoryBarrierWithGroupSync();
    // Every lane takes the same sums in the same order.
    float total = 0.0;
    uint count = 0;
    uint least = 0;
    for (uint k = 0; k < PLACE_LIGHTS; k++)
    {
        total += held_weights[k];
        count += held_ids[k] != 0 ? 1 : 0;
        if (held_weights[k] + 0.01 * held_tries[k] < held_weights[least] + 0.01 * held_tries[least])
            least = k;
    }
    uint age = fed_lights > 0 ? 0 : cell.age + 1;
    bool gone = age > PLACE_AGE;
    float share = gone || !(total > 0.0) ? 0.0 : root.share * total / (total + PLACE_HALF);
    if (lane < PLACE_LIGHTS)
    {
        // A full cell gives up its rarest light, so that another may come in.
        bool leaves = gone || (count == PLACE_LIGHTS && lane == least);
        cell.ids[lane] = leaves ? 0 : held_ids[lane];
        cell.weights[lane] = leaves ? 0.0 : held_weights[lane];
        cell.tries[lane] = leaves ? 0.0 : held_tries[lane];
        cell.fed[lane] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        cell.age = gone ? 0 : age;
        cell.share = share;
        if (gone)
            c.checks[group.x] = CACHE_TOMBSTONE;
    }
    if (!(share > 0.0))
        return;

    // One sample a lane, spread evenly over the mixture of the cell's lights and the light set's, or
    // resampled from several for one of the surfaces that fed the cell.
    Sampler rng = Sampler(uint2(group.x, lane), root.frame, root.seed ^ 0x706c6163u);
    uint4 fed_point = cell.points[lane % PLACE_POINTS];
    if (root.resample == 0 || fed_point.w == 0)
    {
        cell.samples[lane] = place_sample(set, (float(lane) + rng.next()) / float(PLACE_DRAWS), share, total, rng);
        return;
    }
    DrawSurface at;
    at.position = asfloat(fed_point.xyz);
    at.normal = oct_decode_snorm16(fed_point.w ^ PLACE_NO_NORMAL);
    at.wo = at.normal;
    at.diffuse = 1.0;
    at.specular = 0.0;
    at.a2 = 1.0;
    ResampledDraw r = ResampledDraw.none();
    for (uint m = 0; m < root.resample; m++)
    {
        LightSample s = place_sample(set, (float(m) + rng.next()) / float(root.resample), share, total, rng);
        float2 point = rng.next2();
        r.add(set, at, s, drawn_ratio(s), point, rng.next(), place_visibility(cell, s.light));
    }
    cell.samples[lane] = r.finish(root.resample);
}

// A sample by `choice` in [0, 1) of the mixture of the cell's lights, which take `share` of it and
// whose weights add up to `total`, and the light set's: its density the light set's alone, beside
// how often it is drawn over that (`drawn_ratio`).
LightSample place_sample(LightSetGpu* set, float choice, float share, float total, inout Sampler rng)
{
    uint pick = rng.next_bits();
    uint2 bits = uint2(rng.next_bits(), rng.next_bits());
    float4 u = rng.next4();
    LightSample s = LightSample();
    uint held = PLACE_LIGHTS;
    if (choice < share)
    {
        float target = below(choice / share, 1.0) * total;
        float sum = 0.0;
        for (uint k = 0; k < PLACE_LIGHTS; k++)
        {
            if (!(held_weights[k] > 0.0))
                continue;
            held = k;
            sum += held_weights[k];
            if (target < sum)
                break;
        }
        uint id = held_ids[held] - 1;
        uint lights = set.scene.light_capacity;
        uint positions = id >= lights && id != feedback_environment(set) ? set.emissive[id - lights].count : 0;
        s = tile_light_sample<Surface>(set, id, 0, positions, bits, u, global_selection(set, id));
    }
    else if (light_tiles(set))
    {
        s = set.tiles[mulhi(pick, TILE_COUNT * TILE_SIZE)];
    }
    if (s.pdf != 0.0)
    {
        // A light that left a slot open before its own may hold two.
        float own = 0.0;
        for (uint k = 0; k < PLACE_LIGHTS; k++)
            own += held_ids[k] == s.light + 1 ? held_weights[k] / total : 0.0;
        s.bits |= ratio_bits(share * own / global_selection(set, s.light) + 1.0 - share);
    }
    return s;
}
