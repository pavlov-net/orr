// Teaches a view's learned light (`learned_light`) the frame's samples: `reset` draws the first
// features and `clear` empties the pixels, `measure` and `begin` settle the frame's scale and batches,
// `fold` takes in what the whole paths found, then each step teaches the network (`gradients`), whose
// `Learner` moves the weights, and moves the features the samples read (`step_features`). Answers read
// running means of both.
#include "orr_root.h"
import orr_color.luminance;
import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.packing;
import orr_shaders.random;
import orr_lighting.learned_light;
import orr_lighting.world_cache;
import orr_lighting.nn.learn;

struct Root
{
    LearnedLightGpu* light;
    uint step;                   // of the frame's
    uint reserved;
}
ORR_ROOT_INLINE(Root);

// The parts of an entry in `LearnedLightGpu.trained`: its features, their two moments, their slopes
// and their running means.
static const uint FEATURES = 0;
static const uint MOMENTS = 1;
static const uint SQUARES = 2;
static const uint SLOPES = 3;
static const uint MEANS = 4;
/// How many there are.
[Host] static const uint PARTS = 5;

/// Adam's rate, of the weights and the features.
[Host] static const float RATE = 1e-2;
/// The share of the slopes' mean squares that a step keeps after a change of the lights, whose larger
/// slopes would otherwise carry the steps past their aim.
[Host] static const float KEEP_SQUARES_BUSY = 0.9;
// The share of the features' running means that a step keeps, at rest and after a change.
static const float KEEP_FEATURES = 0.95;
static const float KEEP_FEATURES_BUSY = 0.9;
// Added to the squared size of an answer in the relative loss.
static const float LOSS_FLOOR = 0.1;

// How far the samples' mean may leave the network's units before those follow.
static const float SCALE_SLACK = 4.0;
// The most the weights take on of that at once, which keeps them within half floats after a fall of the
// light: the answers fall by the rest.
static const float SCALE_MOST = 64.0;
// The whole paths of a frame, their deviations and the change it takes for the answers to jump.
static const float JUMP_PATHS = 256.0;
static const float JUMP_SURE = 6.0;
static const float JUMP_LEAST = 2.5;
// The share of their sums that a frame keeps.
static const float JUMP_KEEP = 0.5;
// The shares of `LearnedTile.late` and `slow` that a frame keeps.
static const float LATE_KEEP = 0.75;
static const float SLOW_KEEP = 0.96;
static const float SLOW_KEEP_BUSY = 0.75;

float4* part(uint which) { return root.light.trained + which * LEARNED_ENTRIES; }

bool busy() { return (root.light.flags & LEARNED_BUSY) != 0; }

[shader("compute")]
[numthreads(256, 1, 1)]
void reset(uint3 id: SV_DispatchThreadID)
{
    LearnedLightGpu* c = root.light;
    uint i = id.x;
    float4 f = (unit_floats(pcg4d(uint4(i, 0, 0x3C6EF372, 7))) * 2.0 - 1.0) * 0.01;
    part(FEATURES)[i] = f;
    part(MOMENTS)[i] = float4(0.0);
    part(SQUARES)[i] = float4(0.0);
    part(SLOPES)[i] = float4(0.0);
    part(MEANS)[i] = f;
    c.features[i] = half4(f);
    c.stamps[i] = 0;
    c.stamps[LEARNED_ENTRIES + i] = 0;
    if (i == 0)
    {
        LearnedState s = {};
        s.accept = 1.0;
        s.scale = 1.0;
        s.jump = 1.0;
        *c.state = s;
    }
}

// A group a tile, whose pixels it empties: `surfaces` has whole tiles.
[shader("compute")]
[numthreads(LEARNED_TILE, LEARNED_TILE, 1)]
void clear(uint3 id: SV_DispatchThreadID, uint3 tile: SV_GroupID, uint k: SV_GroupIndex)
{
    LearnedLightGpu* c = root.light;
    c.surfaces[id.y * c.columns * LEARNED_TILE + id.x] = {};
    if (k == 0)
        c.tiles[tile.y * c.columns + tile.x] = {};
}

// The samples' mean log luminance, and how many of them hold light.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure(uint3 id: SV_DispatchThreadID)
{
    LearnedLightGpu* c = root.light;
    float3 sum = float3(0.0);
    if (id.x < min(c.state.taken, learned_capacity(c)))
    {
        float l = luminance_rec2020(c.samples[id.x].light);
        sum = l > 0.0 ? float3(log(l), 1.0, 1.0) : float3(0.0, 0.0, 1.0);
    }
    sum = WaveActiveSum(sum);
    if (WaveIsFirstLane() && sum.z > 0.0)
    {
        float* logs = (float*)c.state + 4;
        atomic_add_f32(logs, sum.x);
        atomic_add_f32(logs + 1, sum.y);
        atomic_add_f32(logs + 2, sum.z);
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void begin()
{
    LearnedLightGpu* c = root.light;
    LearnedState* s = c.state;
    bool fresh = learned_warms(c);
    s.batch = min(min(s.taken, learned_capacity(c)) / c.steps, LEARNED_BATCH);
    // Aims past the samples the frame trains on, since the count wanders.
    s.accept = s.offered > 0 ? min(1.1 * float(LEARNED_BATCH * c.steps) / float(s.offered), 1.0) : 1.0;
    s.jump = 1.0;
    // Where the whole paths of all the view surely find other light than the answers, as when a room's
    // lamps switch, the answers take the change over at once.
    float4 whole = s.whole;
    float apart = whole.x - whole.y;
    if (busy() && !fresh && whole.w >= JUMP_PATHS && whole.y > 0.0 && apart * apart > JUMP_SURE * JUMP_SURE * whole.z)
    {
        float jump = clamp(whole.x / whole.y, 0.05, 20.0);
        if (jump > JUMP_LEAST || jump < 1.0 / JUMP_LEAST)
        {
            s.jump = jump;
            s.scale /= jump;
            whole = float4(0.0);
            s.log_sum = 0.0;
            s.log_count = 0.0;
            s.log_seen = 0.0;
        }
    }
    s.whole = busy() ? JUMP_KEEP * whole : float4(0.0);
    // The step that follows hands the answers the weights this scales, where it has samples.
    if (s.log_count >= 256.0 && s.batch > 0)
    {
        // Where few samples hold light, their mean lies far under what those hold.
        float scale = exp(-s.log_sum / s.log_count) * s.log_seen / s.log_count;
        s.log_sum = 0.0;
        s.log_count = 0.0;
        s.log_seen = 0.0;
        float ratio = scale / s.scale;
        if (s.step == 0)
            s.scale = scale;
        else if (ratio > SCALE_SLACK || ratio < 1.0 / SCALE_SLACK)
        {
            // The output is linear in the last layer's weights, which take on the change. What is fresh
            // stays in proportion to the light instead: the first frames' says little of what follows, and
            // weights scaled up for it would take long to learn.
            NetLearnGpu n = *c.learner;
            ratio = min(ratio, SCALE_MOST);
            for (uint i = n.last; i < n.count && !fresh; i++)
            {
                n.masters[i] *= ratio;
                n.means[i] *= ratio;
                ((half*)n.weights)[i] = half(n.masters[i]);
                n.moments[2 * i] /= ratio;
                n.moments[2 * i + 1] /= ratio * ratio;
            }
            s.scale = scale;
        }
    }
    s.offered = 0;
    s.taken = 0;
    float sky = global_light(*c.scene.sky_stats);
    if (isfinite(sky))
        s.sky = sky;
}

// Takes in what the frame's whole paths found (`LearnedTile`), past `begin`.
[shader("compute")]
[numthreads(64, 1, 1)]
void fold(uint3 id: SV_DispatchThreadID)
{
    LearnedLightGpu* c = root.light;
    if (id.x >= c.columns * c.rows)
        return;
    LearnedTile* t = c.tiles + id.x;
    float4 jump = float4(1.0, c.state.jump, 1.0, 1.0);
    t.late = (LATE_KEEP * t.late + t.now) * jump;
    t.slow = ((busy() ? SLOW_KEEP_BUSY : SLOW_KEEP) * t.slow + t.now) * jump;
    t.now = float4(0.0);
}

// The squared error over the squared size of the learning network's own answer. Adam's steps settle
// under the mean of light with rare bright samples, and the own answer's pull upward makes up for part
// of it.
struct RelativeLoss : INetLoss<int(LEARNED_OUTPUTS)>
{
    float3 target;
    float specular;
    bool live;
    void slopes(float y[LEARNED_OUTPUTS], out float dy[LEARNED_OUTPUTS])
    {
        float3 answer = learned_blend(y, specular);
        float size = luminance_rec2020(max(answer, 0.0));
        float3 e = answer - target;
        float weight = live ? 1.0 / (size * size + LOSS_FLOOR) : 0.0;
        [ForceUnroll]
        for (int k = 0; k < int(LEARNED_OUTPUTS); k++)
            dy[k] = (k & 3) < 3 ? 2.0 * weight * e[k & 3] * (k < 4 ? 1.0 - specular : specular) : 0.0;
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void gradients(uint3 id: SV_DispatchThreadID)
{
    LearnedLightGpu* c = root.light;
    LearnedState* s = c.state;
    // Every lane of a SIMD-group calls `net_learn`, where one has a sample.
    bool live = id.x < s.batch;
    if (WaveActiveMax(uint(live)) == 0)
        return;
    LearnedSample sample = {};
    // Samples lie in the order their paths ran, which the stride breaks up.
    if (live)
        sample = c.samples[id.x * c.steps + root.step];
    LearnedQuery q;
    q.normal = oct_decode_snorm16(sample.normal);
    q.view = oct_decode_snorm16(sample.view);
    q.albedo = unpack_rgb9e5(sample.albedo);
    float2 lobes = unpack_half2x16(sample.lobes);
    q.roughness = lobes.x;
    q.specular = lobes.y;
    float4 features[LEARNED_LEVELS];
    [ForceUnroll]
    for (uint l = 0; l < LEARNED_LEVELS; l++)
        features[l] = part(FEATURES)[sample.entry[l]];
    half x[LEARNED_INPUTS];
    learned_inputs(q, features, x);
    RelativeLoss loss = { sample.light * s.scale, q.specular, live };
    float dx[LEARNED_INPUTS];
    net_learn<int(LEARNED_INPUTS), int(LEARNED_WIDTH), int(LEARNED_LAYERS), int(LEARNED_OUTPUTS), RelativeLoss>(c.learner, x, loss, dx);
    if (!live)
        return;
    uint stamp = s.step + 1;
    for (uint l = 0; l < LEARNED_LEVELS; l++)
    {
        uint e = sample.entry[l];
        float* at = (float*)(part(SLOPES) + e);
        for (uint k = 0; k < 4; k++)
            atomic_add_f32(at + k, dx[4 * l + k]);
        uint before;
        InterlockedExchange(c.stamps[e], stamp, before);
        if (before != stamp)
        {
            uint n;
            InterlockedAdd(s.touched, 1, n);
            c.list[n] = e;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void step_features(uint3 id: SV_DispatchThreadID)
{
    LearnedLightGpu* c = root.light;
    LearnedState* s = c.state;
    if (id.x >= s.touched)
        return;
    uint e = c.list[id.x];
    uint reads = c.stamps[LEARNED_ENTRIES + e] + 1;
    c.stamps[LEARNED_ENTRIES + e] = reads;
    float t = float(reads);
    float4 g = part(SLOPES)[e] / float(max(s.batch, 1u));
    float4 m = lerp(g, part(MOMENTS)[e], NET_KEEP_SLOPES);
    float4 v = lerp(g * g, part(SQUARES)[e], busy() ? KEEP_SQUARES_BUSY : NET_KEEP_SQUARES);
    float4 f = part(FEATURES)[e] - net_rate(RATE, t) * m / (sqrt(v) + 1e-8);
    float4 mean = lerp(f, part(MEANS)[e], min(busy() ? KEEP_FEATURES_BUSY : KEEP_FEATURES, 1.0 - 1.0 / t));
    part(FEATURES)[e] = f;
    part(MOMENTS)[e] = m;
    part(SQUARES)[e] = v;
    part(SLOPES)[e] = float4(0.0);
    part(MEANS)[e] = mean;
    c.features[e] = half4(mean);
}

// After each step.
[shader("compute")]
[numthreads(1, 1, 1)]
void next_step()
{
    LearnedState* s = root.light.state;
    if (s.batch > 0)
        s.step += 1;
    s.touched = 0;
}
