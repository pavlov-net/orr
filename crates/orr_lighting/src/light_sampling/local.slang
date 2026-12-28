// A view's local light samplers, one per screen tile of `LOCAL_TILE` pixels on a grid that
// moves each frame (`local_tile_offset`): the lights the view's last frame fed back at the
// tile's surfaces, found by reprojecting each pixel through the G-buffer's motion. A pixel
// whose reprojected surface lay at another distance from the camera was hidden then, and adds
// nothing; the sampler's share falls with the tile's surfaces that found no feedback. The tile
// also learns how much of the directional light its surfaces took reached them. `main`
// also bounds the tile's surfaces when a slot's emissive entry has a cooked set holding a tree,
// and `refine` splits those slots toward them. `presample` then draws samples of the
// mixture of each sampler and the light tiles, for the vertices that read them ready drawn.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_pack.mesh;
import orr_scene.hit;
import orr_scene.lights;
import orr_scene.material;
import orr_scene.producer;
import orr_scene.tables;
import orr_scene.view;
import orr_scene.gbuffer;
import orr_scene.surface;
import orr_lighting.environment;
import orr_lighting.light_sampling;
import orr_lighting.light_places;
import orr_lighting.world_cache;

extern struct Surface : ISurfaces = StandardSurface;

// A reprojected pixel's last camera distance must lie within this share of the distance a
// static surface would have had.
static const float DISTANCE_TOLERANCE = 0.05;

// Distinct lights a tile gathers before it keeps the `LOCAL_LIGHTS` most named, ties to the
// lower id, so the samplers do not depend on the order lanes gather in.
static const uint GATHERED = 128;

// A refined slot's bound on how a node's light reaches the tile never falls below this share
// of the node's power, so a node the bounds turn away keeps some of the slot.
static const float IMPORTANCE_FLOOR = 0.05;

struct Root
{
    ViewConstants* view;
    GBufferGpu* gbuffer;
    LightSetGpu* set;
    // Columns x rows of the view's tiles.
    LocalLights* local;
    // RG32_UINT, sampled: the view's last frame's feedback, the feedback id as that frame's
    // light table of `fed_lights` entries and emissive list of `fed_entries` named it and its
    // first vertex's word (`fed_word`).
    TextureIndex previous;
    uint columns;
    // `LocalLights.share` of a tile whose every surface found feedback.
    float share;
    // 1: the view has no usable last frame.
    uint reset;
    // The path kernels' frame and seed, which move the tile grid and draw the samplers' points.
    uint frame;
    uint seed;
    uint fed_lights;
    uint fed_entries;
    // Experiment: draws each ready-drawn sample is resampled from for a surface of its tile; 0 for
    // one draw as it comes.
    uint resample;
    // Experiment, in the low 12 bits: in hundredths, the vertices the directional light is taken to
    // have reached and missed beside those counted, and no least share it misses; 0 for one each and
    // SEEN_MIN. In the next 8, what a pixel of the tiles around counts for, in percent; in the top
    // one, whether pixels read their own tile's share (`LocalLights.directional_seen` below 0); in
    // the one below, whether two lights are for tiles in part in shadow (2 more elsewhere).
    uint seen_prior;
    // The world cache with the view's lights by place.
    WorldCacheGpu* cache;
}
ORR_ROOT(Root);

// The tile's distinct lights in the order lanes gathered them, in entries `0..gathered`, and the
// pixels that named each.
groupshared uint gathered_ids[GATHERED];
groupshared uint gathered_counts[GATHERED];
groupshared uint gathered;
// Gathered lights with points to draw, and the ids of those the sampler keeps, by rank.
groupshared uint kept;
groupshared uint chosen[LOCAL_LIGHTS];
// 1 where a kept light's entry holds a tree.
groupshared uint tree;
// Surfaces in the tile, those that found feedback, those whose first vertex took a directional
// light, and those of them it reached.
groupshared uint surfaces[6];
// The tile's surface points' box as `ordered` floats, the largest distance from its center,
// and the smallest cosine of their normals to their mean.
groupshared uint bounds_lo[3];
groupshared uint bounds_hi[3];
groupshared uint bounds_radius;
groupshared uint bounds_cos;
groupshared float3 normal_sums[LOCAL_TILE * LOCAL_TILE];
// A sampler's slots in order and each one's probability, which `finished_slot` reads.
groupshared LocalLight slots[LOCAL_LIGHTS];
groupshared float slot_p[LOCAL_LIGHTS];
// The lookup table `write_lookup` builds.
groupshared uint2 lookup_table[LOCAL_LOOKUP];

// What the last frame fed back for a surface: the light, or NO_LIGHT, and the second word
// (`fed_word`), 0 where the surface found no feedback.
struct Fed
{
    uint id;
    uint word;
}

// The feedback that `pixel`'s surface found in the last frame; false for sky pixels.
bool reprojected(uint2 pixel, out Fed found)
{
    found = { NO_LIGHT, 0 };
    ViewConstants* v = root.view;
    GBufferGpu* g = root.gbuffer;
    float depth = g.depth.get<Texture2D<float>>().Load(int3(pixel, 0));
    if (!(depth > 0.0))
        return false;
    if (root.reset != 0)
        return true;
    float2 extent = float2(g.extent);
    float2 uv = (float2(pixel) + 0.5) / extent;
    float2 previous_uv = uv + g.motion.get<Texture2D<float2>>().Load(int3(pixel, 0));
    if (any(previous_uv < 0.0) || any(previous_uv >= 1.0))
        return true;
    uint2 last = uint2(previous_uv * extent);
    uint2 fed = root.previous.get<Texture2D<uint2>>().Load(int3(last, 0));
    float3 q = render_from_view(v, view_position(v, uv, depth)) - v.eye_render.xyz;
    float expected = length(q + v.eye_motion.xyz);
    if (abs(fed_distance(fed.y) - expected) > DISTANCE_TOLERANCE * expected)
        return true;
    found = { fed_light(fed.x), fed.y };
    return true;
}

// The light the last frame's feedback id `fed` names in this frame's tables, or NO_LIGHT where
// it names none or the scene's selection leaves it out.
uint fed_light(uint fed)
{
    if (fed == NO_LIGHT)
        return NO_LIGHT;
    // An emissive entry follows the lights and the environment the entries, whose tables may
    // have grown since.
    uint now = fed;
    if (fed >= root.fed_lights)
    {
        uint entry = fed - root.fed_lights;
        now = entry < root.fed_entries ? root.set.scene.light_capacity + entry : feedback_environment(root.set);
    }
    return global_selection(root.set, now) > 0.0 ? now : NO_LIGHT;
}

// Slot `k` of `count` of a sampler whose slots `slots` holds, sorted by light and first position,
// with each one's probability in `slot_p`, finished: its fixed-point CDF, 0xffffffff from the
// last slot with probability on, and its gain, the slot's fixed-point step over its range's.
// Each lane sums the slots up to its own in order, as one lane walking them all would.
LocalLight finished_slot(uint k, uint count)
{
    float total = 0.0;
    for (uint i = 0; i < count; i++)
        total += slot_p[i];
    float sum = 0.0;
    uint previous = 0;
    uint v = 0;
    for (uint i = 0; i <= k; i++)
    {
        previous = v;
        sum += slot_p[i];
        v = max(sum >= total ? 0xffffffffu : fixed_point_share(sum / total), previous);
    }
    LocalLight l = slots[k];
    l.cdf = v;
    float step = float(v - previous);
    uint lights = root.set.scene.light_capacity;
    bool entry = l.id >= lights && l.id != feedback_environment(root.set);
    float mass = entry ? float(range_mass(root.set.emissive[l.id - lights], l.first, l.count)) : 4294967295.0;
    l.gain = mass > 0.0 ? step / mass : 0.0;
    return l;
}

// Writes the lookup table and environment gain of sampler `out`, whose `count` finished slots
// `slots` holds, with `lanes` lanes of the group. One lane inserts the lights in slot order, so the
// table does not depend on lane timing.
void write_lookup(LocalLights* out, uint lane, uint lanes, uint count)
{
    for (uint k = lane; k < LOCAL_LOOKUP; k += lanes)
        lookup_table[k] = uint2(NO_LIGHT, 0);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        uint environment = feedback_environment(root.set);
        float environment_gain = 0.0;
        uint k = 0;
        while (k < count)
        {
            uint id = slots[k].id;
            uint run = 1;
            while (k + run < count && slots[k + run].id == id)
                run++;
            if (id == environment)
                environment_gain = slots[k].gain;
            uint h = local_lookup_index(id);
            while (lookup_table[h].x != NO_LIGHT)
                h = (h + 1) % LOCAL_LOOKUP;
            lookup_table[h] = uint2(id, run == 1 ? asuint(slots[k].gain) : LOOKUP_RUN | (run << 16) | k);
            k += run;
        }
        out.environment_gain = environment_gain;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint k = lane; k < LOCAL_LOOKUP; k += lanes)
        out.lookup[k] = lookup_table[k];
}

// Adds a pixel that names `light` to the tile's gathered lights: to its entry, or to the first
// free one while one is. Each pixel adds its own: a loop that adds a wave's pixels a light at a
// time holds the wave through every light's walk of the entries.
void gather(uint light)
{
    for (uint k = 0; k < GATHERED; k++)
    {
        uint seen;
        InterlockedCompareExchange(gathered_ids[k], NO_LIGHT, light, seen);
        if (seen == NO_LIGHT)
            InterlockedAdd(gathered, 1);
        if (seen == NO_LIGHT || seen == light)
        {
            InterlockedAdd(gathered_counts[k], 1);
            return;
        }
    }
}

[shader("compute")]
[numthreads(LOCAL_TILE, LOCAL_TILE, 1)]
void main(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID, uint lane: SV_GroupIndex)
{
    if (lane < GATHERED)
    {
        gathered_ids[lane] = NO_LIGHT;
        gathered_counts[lane] = 0;
    }
    if (lane < 6)
        surfaces[lane] = 0;
    if (lane < 3)
    {
        bounds_lo[lane] = 0xffffffffu;
        bounds_hi[lane] = 0u;
    }
    if (lane == 0)
    {
        gathered = 0;
        kept = 0;
        tree = 0;
        bounds_radius = 0;
        bounds_cos = 0xffffffffu;
    }
    GroupMemoryBarrierWithGroupSync();

    int2 at = int2(group.xy * LOCAL_TILE + thread.xy) - int2(local_tile_offset(root.frame, root.seed));
    uint2 pixel = uint2(max(at, int2(0)));
    Fed fed = { NO_LIGHT, 0 };
    bool surface = all(at >= 0) && all(pixel < root.gbuffer.extent) && reprojected(pixel, fed);
    uint id = fed.id;
    uint2 directional = WaveActiveSum(uint2(fed_directional(fed.word) ? 1u : 0u, fed_seen(fed.word) ? 1u : 0u));
    uint2 counted = WaveActiveSum(uint2(surface ? 1u : 0u, id != NO_LIGHT ? 1u : 0u));
    if (WaveIsFirstLane())
    {
        InterlockedAdd(surfaces[0], counted.x);
        InterlockedAdd(surfaces[1], counted.y);
        InterlockedAdd(surfaces[2], directional.x);
        InterlockedAdd(surfaces[3], directional.y);
    }
    if (id != NO_LIGHT)
        gather(id);
    float around = 0.01 * float((root.seen_prior >> 12) & 0xff);
    if (around > 0.0 && lane % 4 == 0)
    {
        uint2 drawn = pcg3d(uint3(group.xy * LOCAL_TILE + thread.xy, root.frame ^ pcg(root.seed))).xy % (3 * LOCAL_TILE);
        int2 near = int2(group.xy * LOCAL_TILE + drawn) - int(LOCAL_TILE) - int2(local_tile_offset(root.frame, root.seed));
        Fed other = { NO_LIGHT, 0 };
        if (all(near >= 0) && all(uint2(max(near, int2(0))) < root.gbuffer.extent) && reprojected(uint2(near), other) && fed_directional(other.word))
        {
            InterlockedAdd(surfaces[4], 4);
            InterlockedAdd(surfaces[5], fed_seen(other.word) ? 4 : 0);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // A lane per gathered light. Feedback is the last frame's: an entry this frame's selection
    // left empty has nothing to draw, and the sampler leaves it out.
    uint distinct = gathered;
    uint lights = root.set.scene.light_capacity;
    LocalLight mine = { NO_LIGHT, 0, 0, 0, 0.0 };
    uint named = 0;
    bool holds_tree = false;
    if (lane < distinct)
    {
        mine.id = gathered_ids[lane];
        bool entry = mine.id >= lights && mine.id != feedback_environment(root.set);
        mine.count = entry ? root.set.emissive[mine.id - lights].count : 1;
        named = mine.count > 0 ? gathered_counts[lane] : 0;
        holds_tree = entry && root.set.emissive[mine.id - lights].node_count > 0;
        gathered_counts[lane] = named;
    }
    GroupMemoryBarrierWithGroupSync();
    // The sampler keeps the `LOCAL_LIGHTS` most named, ties to the lower id: a light's rank
    // counts those ahead of it.
    uint rank = LOCAL_LIGHTS;
    if (named > 0)
    {
        rank = 0;
        for (uint j = 0; j < distinct; j++)
        {
            uint c = gathered_counts[j];
            rank += c > named || (c == named && gathered_ids[j] < mine.id) ? 1 : 0;
        }
        InterlockedAdd(kept, 1);
        if (rank < LOCAL_LIGHTS)
        {
            chosen[rank] = mine.id;
            if (holds_tree)
                InterlockedOr(tree, 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // Each kept light takes the slot of its place by light among the kept.
    uint count = min(kept, LOCAL_LIGHTS);
    if (rank < LOCAL_LIGHTS)
    {
        uint slot = 0;
        for (uint r = 0; r < count; r++)
            slot += chosen[r] < mine.id ? 1 : 0;
        slots[slot] = mine;
        slot_p[slot] = float(named);
    }
    GroupMemoryBarrierWithGroupSync();
    LocalLights* out = root.local + group.y * root.columns + group.x;
    if (lane < LOCAL_LIGHTS)
    {
        LocalLight none = { 0, 0, 0, 0, 0.0 };
        LocalLight l = lane < count ? finished_slot(lane, count) : none;
        out.lights[lane] = l;
        // `finished_slot` reads only its own lane's slot.
        if (lane < count)
            slots[lane] = l;
    }
    // Only `refine` reads the bounds, and only for slots whose entries hold trees.
    bool bounded = tree != 0 && surfaces[0] > 0;
    if (lane == 0)
    {
        out.count = count;
        out.share = count > 0 ? root.share * float(surfaces[1]) / float(max(surfaces[0], 1u)) : 0.0;
        // Resampled samples serve a tile without feedback too.
        if (root.resample > 0 && !(out.share > 0.0))
            out.share = 1e-6;
        // One vertex each that the light reached and missed beside those counted: a half without
        // any.
        out.directional_seen = clamp(float(surfaces[3] + 1) / float(surfaces[2] + 2), SEEN_MIN, 1.0 - SEEN_MIN);
        float prior = 0.01 * float(root.seen_prior & 0xfff);
        if (prior > 0.0)
        {
            float hits = float(surfaces[3]) + around * float(surfaces[5]) + prior;
            float tries = float(surfaces[2]) + around * float(surfaces[4]) + 2.0 * prior;
            out.directional_seen = max(hits / tries, SEEN_MIN);
        }
        // A tile the light reached all or none of needs no second ray to tell which.
        if ((root.seen_prior & (1u << 30)) != 0 && (surfaces[3] == 0 || surfaces[3] == surfaces[2]))
            out.directional_seen += 2.0;
        if ((root.seen_prior >> 31) != 0)
            out.directional_seen = -out.directional_seen;
        if (!bounded)
        {
            out.receiver = float4(0.0, 0.0, 0.0, -1.0);
            out.normal = float4(0.0, 0.0, 1.0, -1.0);
        }
    }
    // `refine` rewrites the lookup table of every bounded tile.
    if (!bounded)
    {
        write_lookup(out, lane, LOCAL_TILE * LOCAL_TILE, count);
        return;
    }

    float3 position = float3(0.0);
    float3 normal = float3(0.0);
    if (surface)
    {
        GSurface g = load_gsurface(root.view, root.gbuffer, pixel);
        position = g.position;
        normal = g.normal;
    }
    for (uint c = 0; c < 3; c++)
    {
        uint lo = WaveActiveMin(surface ? ordered(position[c]) : 0xffffffffu);
        uint hi = WaveActiveMax(surface ? ordered(position[c]) : 0u);
        if (WaveIsFirstLane())
        {
            InterlockedMin(bounds_lo[c], lo);
            InterlockedMax(bounds_hi[c], hi);
        }
    }
    normal_sums[lane] = normal;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = LOCAL_TILE * LOCAL_TILE / 2; step > 0; step >>= 1)
    {
        if (lane < step)
            normal_sums[lane] += normal_sums[lane + step];
        GroupMemoryBarrierWithGroupSync();
    }
    float3 lo = float3(unordered(bounds_lo[0]), unordered(bounds_lo[1]), unordered(bounds_lo[2]));
    float3 hi = float3(unordered(bounds_hi[0]), unordered(bounds_hi[1]), unordered(bounds_hi[2]));
    float3 center = 0.5 * (lo + hi);
    float3 sum = normal_sums[0];
    float3 axis = dot(sum, sum) > 0.0 ? normalize(sum) : float3(0.0, 0.0, 1.0);
    uint radius = WaveActiveMax(surface ? asuint(length(position - center)) : 0u);
    uint spread = WaveActiveMin(surface ? ordered(dot(normal, axis)) : 0xffffffffu);
    if (WaveIsFirstLane())
    {
        InterlockedMax(bounds_radius, radius);
        InterlockedMin(bounds_cos, spread);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane != 0)
        return;
    out.receiver = float4(center, asfloat(bounds_radius));
    out.normal = float4(axis, dot(sum, sum) > 0.0 ? unordered(bounds_cos) : -1.0);
}

// The cosine of angle `a` less the angles of `b` and `c`, each given by its cosine, or 1 where
// what remains is no angle at all.
float cos_less(float cos_a, float cos_b, float cos_c)
{
    float angle = acos(clamp(cos_a, -1.0, 1.0)) - acos(clamp(cos_b, -1.0, 1.0)) - acos(clamp(cos_c, -1.0, 1.0));
    return angle <= 0.0 ? 1.0 : cos(min(angle, PI));
}

// How much of node `n` of instance entry `entry`'s set may light the tile bounded by
// `receiver` and `normal`: its share of the entry's power over its squared distance, times
// a bound on the cosine at each end, the node placed by its copy's transform in render space.
// Its cone counts only under a uniform scale; a skinned or posed copy's nodes stay at rest, so
// this guides selection alone.
float importance(SceneRoot* s, uint entry, EmissiveSelection e, SetNode n, float4 receiver, float4 normal)
{
    float power = float(range_mass(e, n.first, n.count)) / 4294967295.0;
    InstanceGpu inst = traced_record(s, s.emissive[entry].source);
    Placement pl;
    if (!copy_placement(s, s.emissive[entry].source, inst, false, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w), pl))
        return power;
    float3 c = place(pl, n.center);
    float r = n.radius * pl.scale;
    float3 d = receiver.xyz - c;
    float dist = length(d);
    float gap = max(dist - receiver.w - r, 0.0);
    float falloff = 1.0 / max(gap * gap, 0.25 * r * r);
    if (!(dist > 0.0) || !isfinite(falloff))
        return power;
    float3 w = d / dist;
    // How far the receiver's and the node's spheres reach across from each other's centers.
    float sin_receiver = min(receiver.w / dist, 1.0);
    float sin_node = min(r / dist, 1.0);
    float cos_receiver_size = sqrt(max(0.0, 1.0 - sin_receiver * sin_receiver));
    float cos_node_size = sqrt(max(0.0, 1.0 - sin_node * sin_node));
    float det = determinant(pl.linear);
    bool uniform = abs(abs(det) - pl.scale * pl.scale * pl.scale) < 1e-3 * abs(det);
    float emitter = 1.0;
    if (uniform && n.cone_cos > -1.0)
    {
        float3 axis = normalize(mul(pl.linear, oct_decode_snorm16(n.axis)));
        emitter = max(cos_less(dot(axis, w), n.cone_cos, cos_receiver_size), 0.0);
    }
    float receiving = 1.0;
    if (normal.w > -1.0)
        receiving = max(cos_less(dot(normal.xyz, -w), normal.w, cos_node_size), 0.0);
    return power * max(emitter * receiving, IMPORTANCE_FLOOR) * falloff;
}

groupshared uint slot_node[LOCAL_LIGHTS];
groupshared float best_p[LOCAL_LIGHTS];
groupshared uint best_slot[LOCAL_LIGHTS];
groupshared uint slot_count;

// The heap node slot `l` covers, or NO_RANK for a slot that never splits.
uint slot_root(LocalLight l)
{
    uint lights = root.set.scene.light_capacity;
    if (l.id < lights || l.id == feedback_environment(root.set))
        return NO_RANK;
    EmissiveSelection e = root.set.emissive[l.id - lights];
    return e.node_count > 0 && l.first == 0 && l.count == e.count ? 0u : NO_RANK;
}

// One workgroup per tile: while slots remain, splits the most probable slot whose node has
// children into its two, by their importance to the tile's surfaces, or by their power where
// neither has any; then sorts the slots and finishes their CDF and gains. Tiles without
// surfaces, and those whose slots hold no tree, stay as `main` left them, lookup table included.
[shader("compute")]
[numthreads(LOCAL_LIGHTS, 1, 1)]
void refine(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    LocalLights* at = root.local + group.y * root.columns + group.x;
    uint n = min(at.count, LOCAL_LIGHTS);
    float4 receiver = at.receiver;
    float4 normal = at.normal;
    if (n == 0 || receiver.w < 0.0)
        return;
    slot_p[lane] = 0.0;
    slot_node[lane] = NO_RANK;
    if (lane < n)
    {
        LocalLight l = at.lights[lane];
        uint previous = lane > 0 ? at.lights[lane - 1].cdf : 0u;
        slots[lane] = l;
        slot_p[lane] = float(l.cdf - previous);
        slot_node[lane] = slot_root(l);
    }
    if (lane == 0)
        slot_count = n;
    GroupMemoryBarrierWithGroupSync();
    SceneRoot* s = root.set.scene;
    uint lights = s.light_capacity;
    for (uint round_ = 0; round_ < LOCAL_LIGHTS; round_++)
    {
        n = slot_count;
        // The most probable slot whose node has children, by a reduction over the lanes.
        float own = -1.0;
        if (lane < n && slot_node[lane] != NO_RANK)
        {
            EmissiveSelection e = root.set.emissive[slots[lane].id - lights];
            if (2 * slot_node[lane] + 2 < e.node_count)
                own = slot_p[lane];
        }
        best_p[lane] = own;
        best_slot[lane] = lane;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = LOCAL_LIGHTS / 2; step > 0; step >>= 1)
        {
            if (lane < step && best_p[lane + step] > best_p[lane])
            {
                best_p[lane] = best_p[lane + step];
                best_slot[lane] = best_slot[lane + step];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (n >= LOCAL_LIGHTS || !(best_p[0] > 0.0))
            break;
        if (lane == 0)
        {
            uint k = best_slot[0];
            LocalLight l = slots[k];
            uint entry = l.id - lights;
            EmissiveSelection e = root.set.emissive[entry];
            SetNode* nodes = (SetNode*)e.nodes;
            uint parent = slot_node[k];
            SetNode a = nodes[2 * parent + 1];
            SetNode b = nodes[2 * parent + 2];
            float ia = importance(s, entry, e, a, receiver, normal);
            float ib = importance(s, entry, e, b, receiver, normal);
            if (!(ia + ib > 0.0))
            {
                ia = float(range_mass(e, a.first, a.count));
                ib = float(range_mass(e, b.first, b.count));
            }
            float pa = ia + ib > 0.0 ? slot_p[k] * ia / (ia + ib) : 0.5 * slot_p[k];
            LocalLight la = { l.id, a.first, a.count, 0, 0.0 };
            LocalLight lb = { l.id, b.first, b.count, 0, 0.0 };
            slots[k] = la;
            slots[n] = lb;
            slot_node[n] = 2 * parent + 2;
            slot_node[k] = 2 * parent + 1;
            slot_p[n] = slot_p[k] - pa;
            slot_p[k] = pa;
            slot_count = n + 1;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    // Sorts the slots by light, then first position: each lane takes its slot's rank.
    n = slot_count;
    LocalLight mine = slots[min(lane, n - 1)];
    float mine_p = slot_p[min(lane, n - 1)];
    uint rank = 0;
    for (uint j = 0; j < n; j++)
    {
        LocalLight o = slots[j];
        rank += o.id < mine.id || (o.id == mine.id && o.first < mine.first) ? 1 : 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < n)
    {
        slots[rank] = mine;
        slot_p[rank] = mine_p;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < n)
    {
        LocalLight l = finished_slot(lane, n);
        at.lights[lane] = l;
        // `finished_slot` reads only its own lane's slot.
        slots[lane] = l;
    }
    if (lane == 0)
        at.count = n;
    // A split moves every later slot, so the whole table is rewritten.
    write_lookup(at, lane, LOCAL_LIGHTS, n);
}

// Experiment: `local_draw`, resampled from `count` draws for surface `g` of the sampler's tile, in
// cell `cell` of the lights by place (null for none).
LightSample resampled_draw<S : ISurfaces>(LightSetGpu* set, LocalLights* local, GSurface g, float3 eye, PlaceCell* cell, uint count, inout Sampler rng)
{
    DrawSurface at = draw_surface(g, eye);
    ResampledDraw r = ResampledDraw.none();
    for (uint m = 0; m < count; m++)
    {
        float choice = (float(m) + rng.next()) / float(count);
        uint pick = rng.next_bits();
        uint2 bits = uint2(rng.next_bits(), rng.next_bits());
        float4 u = rng.next4();
        float2 point = rng.next2();
        LightSample s = mixture_sample<S>(set, local, choice, mulhi(pick, TILE_COUNT * TILE_SIZE), pick, bits, u);
        r.add(set, at, s, 1.0, point, rng.next2(), cell != nullptr ? place_visibility(cell, s.light) : 1.0);
    }
    return r.finish(rng.next());
}

// One group per tile, a thread per sample its vertices read ready drawn (`local_draw`): none
// where its sampler has no share, whose vertices read the light tiles themselves.
[shader("compute")]
[numthreads(LOCAL_DRAWS, 1, 1)]
void presample(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    uint tile = group.y * root.columns + group.x;
    LocalLights* local = root.local + tile;
    if (!(local.share > 0.0))
        return;
    Sampler rng = Sampler(uint2(tile, lane), root.frame, root.seed ^ 0x6c6f6361u);
    if (root.resample > 0)
    {
        // Each sample takes a surface of its own, spread over the tile's rows.
        uint k = 2 * lane + (rng.next_bits() & 1);
        int2 at = int2(group.xy * LOCAL_TILE + uint2(k % LOCAL_TILE, k / LOCAL_TILE)) - int2(local_tile_offset(root.frame, root.seed));
        uint2 pixel = uint2(max(at, int2(0)));
        if (all(at >= 0) && all(pixel < root.gbuffer.extent) && root.gbuffer.depth.get<Texture2D<float>>().Load(int3(pixel, 0)) > 0.0)
        {
            GSurface g = load_gsurface(root.view, root.gbuffer, pixel);
            LightPlacesGpu* places = light_places(root.cache);
            PlaceCell* cell = nullptr;
            if (places != nullptr)
                cell = place_cell(places, root.cache, root.set.scene, g.position, g.normal, rng.next_bits());
            local.samples[lane] = resampled_draw<Surface>(root.set, local, g, root.view.eye_render.xyz, cell, root.resample, rng);
            return;
        }
    }
    // Lanes that resample lie by rows, so those that find no surface aren't spread over the mixture.
    uint draw = root.resample > 0 ? mulhi(rng.next_bits(), LOCAL_DRAWS) : lane;
    local.samples[lane] = local_draw<Surface>(root.set, local, draw, rng);
}
