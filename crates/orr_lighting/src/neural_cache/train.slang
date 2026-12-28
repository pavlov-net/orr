// Trains the neural radiance cache on the last frame's samples, in the scene pass: `reset` draws the
// first features, `measure` and `begin` settle the frame's scale and batches, then each step teaches
// the network (`gradients`), whose `Learner` moves the weights, and moves the features the samples
// read (`step_features`). Lookups read running means of both.
#include "orr_root.h"
import orr_color.luminance;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_lighting.neural_cache;
import orr_lighting.neural_tables;
import orr_lighting.nn;
import orr_lighting.nn_learn;

struct Root
{
    NeuralCacheGpu* cache;
    NetLearnGpu* learner;
    half* weights;               // `Learner`'s, in its order
    float* masters;
    float* moments;
    float* means;
    float4* features;            // an entry's features, moments, gradient and running mean, `entries` of each
    uint* stamps;                // the last step each entry was read in, then the steps it was read in, `entries` of each
    uint* list;                  // the entries a step's samples read
    float* readback;             // STATS of the frame slot
    uint entries;
    uint iteration;
    uint iterations;
    uint batch;                  // the most samples a step takes
    float rate;
    float mean;                  // what the features' running means keep a step
    float floor;                 // of the relative loss
    uint own;                    // whether that is relative to the learning network's own answer
    uint seed;
    uint last;                   // the first of `Learner`'s weights in the output layer
    uint count;                  // of all of them
    float go;                    // the average shares of bounces to trace where doubts set them
    float seen;
    uint keeps;                  // samples kept for later frames; 0 to train on the frame's own
    NeuralSample* replay;        // `keeps`
    uint fresh;                  // whether the network started a moment ago
    float fade;                  // steps an entry is read in until its features count half; 0 to count in full
    float holds;                 // the most bounces that `change` leaves in a voxel of the table; 0 for no limit
    uint _pad2;
}
ORR_ROOT(Root);

static const uint M = 1;
static const uint V = 2;
static const uint G = 3;
static const uint E = 4;
static const float BETA_1 = 0.9;
static const float BETA_2 = 0.999;

float4* feature_part(uint part) { return root.features + part * root.entries; }

// How much an entry's features count that `reads` steps have read: what few samples taught says little
// yet, so the coarser levels tell the light there.
float feature_share(uint reads)
{
    return root.fade > 0.0 ? float(reads) / (float(reads) + root.fade) : 1.0;
}

float4 draw(uint i)
{
    uint4 h = pcg4d(uint4(i, root.seed, 0x3C6EF372, 7));
    return float4(unit_float(h.x), unit_float(h.y), unit_float(h.z), unit_float(h.w)) * 2.0 - 1.0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void reset(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i < root.entries)
    {
        float4 f = draw(i) * 0.01;
        feature_part(0)[i] = f;
        feature_part(M)[i] = float4(0.0);
        feature_part(V)[i] = float4(0.0);
        feature_part(G)[i] = float4(0.0);
        feature_part(E)[i] = f;
        root.cache.features[i] = half4(f);
        root.stamps[i] = 0;
        root.stamps[root.entries + i] = 0;
        for (uint b = i; b < 2 * NEURAL_BOUNCE_GUIDES; b += root.entries)
            root.cache.bounces[b] = 0;
        for (uint b = i; b < SHADOW_CELLS; b += root.entries)
            root.cache.shadows[b] = 0;
        for (uint b = i; b < FIX_CELLS; b += root.entries)
        {
            root.cache.fix_sums[2 * b] = float4(0.0);
            root.cache.fix_sums[2 * b + 1] = float4(0.0);
            root.cache.fixes[b] = half4(0.0);
        }
        for (uint b = i; b < TABLE_ALL_CELLS; b += root.entries)
        {
            root.cache.table[b] = float4(0.0);
            root.cache.keys[b] = 0;
        }
        for (uint b = i; b < TABLE_REGIONS; b += root.entries)
        {
            TableRegion r = {};
            r.ratio = 1.0;
            root.cache.regions[b] = r;
        }
        for (uint b = i; b < 2 * TABLE_COLUMNS * TABLE_ROWS; b += root.entries)
            root.cache.starts[b] = uint4(0);
    }
    if (i == 0)
    {
        NeuralState s = {};
        s.accept = 1.0;
        s.scale = 1.0;
        s.ratio = 1.0;
        *root.cache.state = s;
    }
}

// The samples' mean log luminance.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure(uint3 id: SV_DispatchThreadID)
{
    NeuralState* s = root.cache.state;
    float2 sum = float2(0.0);
    if (id.x < min(s.taken, root.cache.capacity) && root.cache.samples[id.x].set != 0)
    {
        float l = luminance_rec2020(root.cache.samples[id.x].light);
        if (l > 0.0)
            sum = float2(log(l), 1.0);
    }
    sum = WaveActiveSum(sum);
    if (WaveIsFirstLane() && sum.y > 0.0)
    {
        atomic_add_field_f32(s.log_sum, sum.x);
        atomic_add_field_f32(s.log_count, sum.y);
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void begin()
{
    NeuralState* s = root.cache.state;
    s.count = min(s.taken, root.cache.capacity);
    s.batch = min(s.count / root.iterations, root.batch);
    if (root.keeps > 0)
    {
        s.head = (s.head + min(s.count, root.keeps)) % root.keeps;
        s.kept = min(s.kept + s.count, root.keeps);
        s.batch = s.kept > 0 ? root.batch : 0;
    }
    // Aims past the samples a frame trains on, since the count wanders.
    float wanted = 1.1 * float(min(root.batch * root.iterations, root.cache.capacity));
    s.accept = s.offered > 0 ? min(wanted / float(s.offered), 1.0) : 1.0;
    s.ratio = 1.0;
    if (s.log_count >= 256.0)
    {
        float scale = exp(-s.log_sum / s.log_count);
        float ratio = scale / s.scale;
        if (s.step == 0)
            s.scale = scale;
        else if ((ratio > 2.0 || ratio < 0.5) && (root.fresh != 0 || (root.cache.mode & NEURAL_LOG) == 0))
        {
            // The output is linear in the last layer's weights, which take on the change. What is fresh
            // stays in proportion to the light instead: the first frames' says little of what follows, and
            // weights scaled up for it would take long to learn.
            for (uint i = root.last; i < root.count && root.fresh == 0; i++)
            {
                root.masters[i] *= ratio;
                root.means[i] *= ratio;
                root.weights[i] = half(root.masters[i]);
                root.moments[2 * i] /= ratio;
                root.moments[2 * i + 1] /= ratio * ratio;
            }
            s.ratio = root.fresh == 0 ? ratio : 1.0;
            s.scale = scale;
        }
    }
    root.readback[0] = float(s.offered);
    root.readback[1] = float(s.count);
    root.readback[2] = s.scale;
    root.readback[3] = s.loss / max(float(s.batch), 1.0);
    for (uint i = 0; i < NEURAL_SPREADS; i++)
    {
        root.readback[4 + i] = float(s.spread[i]);
        root.readback[4 + NEURAL_SPREADS + i] = s.spread_light[i];
    }
    s.offered = 0;
    s.taken = 0;
    s.log_sum = 0.0;
    s.log_count = 0.0;
    s.loss = 0.0;
    s.touched = 0;
}

NeuralQuery sample_query(NeuralSample sample)
{
    NeuralQuery q;
    q.entry = sample.entry;
    q.normal = oct_decode_snorm16(sample.normal);
    q.view = oct_decode_snorm16(sample.view);
    q.albedo = unpack_rgb9e5(sample.albedo);
    float2 lobe = unpack_half2x16(sample.lobe);
    q.roughness = lobe.x;
    q.specular = lobe.y;
    q.fix = sample.fix;
    return q;
}

// What the network is to answer for it.
float3 sample_light(NeuralSample sample)
{
    float3 light = sample.light * root.cache.state.scale;
    return (root.cache.mode & NEURAL_RAW) != 0 ? light * unpack_rgb9e5(sample.albedo) : light;
}

void fix_add(float4* sum, float4 more)
{
    float* at = (float*)sum;
    atomic_add_f32(at, more.x);
    atomic_add_f32(at + 1, more.y);
    atomic_add_f32(at + 2, more.z);
    atomic_add_f32(at + 3, more.w);
}

// Keeps the frame's samples for later ones, those before `NeuralState.head`.
[shader("compute")]
[numthreads(64, 1, 1)]
void keep(uint3 id: SV_DispatchThreadID)
{
    NeuralState* s = root.cache.state;
    if (id.x < min(s.count, root.keeps))
        root.replay[(s.head + root.keeps - 1 - id.x) % root.keeps] = root.cache.samples[id.x];
}

// Weighs the frame's samples against the answers lookups get, by place. Adam's steps settle under the
// mean of light with rare bright samples, which the ratio of the two sums makes up for.
[shader("compute")]
[numthreads(64, 1, 1)]
void correct(uint3 id: SV_DispatchThreadID)
{
    NeuralCacheGpu* c = root.cache;
    if (id.x >= c.state.count || c.fix_need <= 0.0)
        return;
    NeuralSample sample = c.samples[id.x];
    if (sample.set == 0 || sample.fix.x >= FIX_CELLS)
        return;
    float3 light = sample_light(sample);
    float3 answer = neural_answer(c, sample_query(sample), false);
    float apart = luminance_rec2020(light - answer);
    if (c.state.step >= 256)
    {
        float over = luminance_rec2020(light) / max(luminance_rec2020(answer), 1e-3);
        uint k = over > 0.0 ? uint(clamp(int(floor(log2(over))) - NEURAL_SPREAD_LEAST + 1, 1, int(NEURAL_SPREADS) - 1)) : 0;
        InterlockedAdd(c.state.spread[k], 1u);
        atomic_add_field_f32(c.state.spread_light[k], over);
    }
    float3 fix = float3(1.0);
    for (int l = 1; l >= 0; l--)
    {
        uint cell = sample.fix[l];
        float4* sums = c.fix_sums + 2 * cell;
        float4 a = sums[0];
        float4 b = sums[1];
        float keep = a.w >= c.fix_most ? 1.0 / a.w : 0.0;
        float4 da = float4(answer, 1.0) - keep * a;
        float4 db = float4(light, apart * apart) - keep * b;
        fix_add(sums, da);
        fix_add(sums + 1, db);
        a += da;
        b += db;
        float held = c.fix_need * (luminance_rec2020(a.xyz) / max(a.w, 1.0) + 1e-4);
        float3 to = clamp((b.xyz + held * fix) / (a.xyz + held), 0.25, 4.0);
        // As far as the samples' noise doesn't explain it.
        float off = luminance_rec2020(b.xyz - fix * a.xyz);
        fix = lerp(fix, to, saturate(1.0 - 2.0 * b.w / max(off * off, 1e-12)));
        c.fixes[cell] = half4(half3(fix), 1.0h);
    }
}

// The squared error over the squared size of an answer: `known`, what lookups give, or if that is
// negative the learning network's own. Adam's steps settle under the mean of light with rare bright
// samples, and the own answer's pull upward makes up for part of it.
struct CacheLoss : INetLoss<int(NEURAL_OUTPUTS)>
{
    float3 target;
    bool live;
    float known;
    float floor;
    bool logs;                   // whether the network answers with the light's logarithm
    float slopes(float y[NEURAL_OUTPUTS], out float dy[NEURAL_OUTPUTS])
    {
        float3 out3 = float3(y[0], y[1], y[2]);
        if (logs)
            out3 = exp(min(out3, NEURAL_LOG_MOST));
        float3 e = out3 - target;
        float size = known < 0.0 ? luminance_rec2020(max(out3, 0.0)) : known;
        float weight = live ? 1.0 / (size * size + floor) : 0.0;
        float3 d = 2.0 * weight * e * (logs ? out3 : 1.0);
        dy[0] = d.x;
        dy[1] = d.y;
        dy[2] = d.z;
        dy[3] = 0.0;
        return dot(e, e) * weight;
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void gradients(uint3 id: SV_DispatchThreadID)
{
    NeuralCacheGpu* c = root.cache;
    NeuralState* s = c.state;
    // Samples lie in the order their paths ran, which the stride breaks up.
    bool live = id.x < s.batch;
    NeuralSample sample = {};
    if (live)
    {
        if (root.keeps > 0)
        {
            // Any of those kept, the last of which lie before `NeuralState.head`.
            uint back = pcg3d(uint3(id.x, s.step, 0x72706c79u)).x % s.kept;
            sample = root.replay[(s.head + root.keeps - 1 - back) % root.keeps];
        }
        else
            sample = c.samples[id.x * root.iterations + root.iteration];
        live = sample.set != 0;
    }
    NeuralQuery q = sample_query(sample);
    float4 features[NEURAL_LEVELS];
    float shares[NEURAL_LEVELS];
    [ForceUnroll]
    for (uint l = 0; l < NEURAL_LEVELS; l++)
    {
        uint e = q.entry[l];
        shares[l] = feature_share(root.stamps[root.entries + e]);
        features[l] = feature_part(0)[e] * shares[l];
    }
    half x[NEURAL_INPUTS];
    neural_vector(c.mode, q, features, x);
    CacheLoss loss;
    loss.target = live ? sample_light(sample) : float3(0.0);
    loss.live = live;
    loss.known = root.own != 0 ? -1.0 : max(luminance_rec2020(neural_answer(c, q, false)) * s.ratio, 0.0);
    loss.floor = root.floor;
    loss.logs = (c.mode & NEURAL_LOG) != 0;
    float dx[NEURAL_INPUTS];
    float off = net_learn_inputs<int(NEURAL_INPUTS), int(NEURAL_WIDTH), int(NEURAL_LAYERS), int(NEURAL_OUTPUTS), CacheLoss>(root.learner, x, loss, dx);
    if (!live)
        return;
    uint stamp = s.step + 1;
    for (uint l = 0; l < NEURAL_LEVELS; l++)
    {
        uint e = sample.entry[l];
        float* at = (float*)(feature_part(G) + e);
        for (uint k = 0; k < 4; k++)
            atomic_add_f32(at + k, dx[4 * l + k] * shares[l]);
        uint before;
        InterlockedExchange(root.stamps[e], stamp, before);
        if (before != stamp)
        {
            uint n;
            InterlockedAdd(s.touched, 1, n);
            root.list[n] = e;
        }
    }
    atomic_add_field_f32(s.loss, off);
}

float4 adam(float4 g, inout float4 m, inout float4 v, float step)
{
    m = lerp(g, m, BETA_1);
    v = lerp(g * g, v, BETA_2);
    float rate = root.rate * sqrt(1.0 - pow(BETA_2, step)) / (1.0 - pow(BETA_1, step));
    return rate * m / (sqrt(v) + 1e-8);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void step_features(uint3 id: SV_DispatchThreadID)
{
    NeuralState* s = root.cache.state;
    if (id.x >= s.touched)
        return;
    uint e = root.list[id.x];
    float4 m = feature_part(M)[e];
    float4 v = feature_part(V)[e];
    uint reads = root.stamps[root.entries + e] + 1;
    root.stamps[root.entries + e] = reads;
    float4 f = feature_part(0)[e] - adam(feature_part(G)[e] / float(max(s.batch, 1u)), m, v, float(reads));
    float4 mean = lerp(f, feature_part(E)[e], min(root.mean, 1.0 - 1.0 / float(reads)));
    feature_part(0)[e] = f;
    feature_part(M)[e] = m;
    feature_part(V)[e] = v;
    feature_part(G)[e] = float4(0.0);
    feature_part(E)[e] = mean;
    root.cache.features[e] = half4(mean * feature_share(reads));
}

// After each step.
[shader("compute")]
[numthreads(1, 1, 1)]
void next_step()
{
    NeuralState* s = root.cache.state;
    if (s.batch > 0)
        s.step += 1;
    s.touched = 0;
    if (root.iteration + 1 < root.iterations)
        s.loss = 0.0;
}

// Multiplies what the table holds by `NeuralCacheGpu.step`; it forgets everything at 0. Leaves each
// voxel at most `Root.holds` bounces.
[shader("compute")]
[numthreads(256, 1, 1)]
void change(uint3 id: SV_DispatchThreadID)
{
    NeuralCacheGpu* c = root.cache;
    bool packed = (c.mode & NEURAL_TABLE_PACKED) != 0;
    for (uint b = id.x; b < TABLE_ALL_CELLS; b += root.entries)
    {
        uint4* cell = (uint4*)c.table + b;
        if (c.step == 0.0)
            *cell = uint4(0);
        else if (packed)
            (*cell).y = asuint(asfloat((*cell).y) * c.step);
        else
            c.table[b] *= float4(float3(c.step), 1.0) * (root.holds > 0.0 ? min(1.0, root.holds / max(c.table[b].w, 1e-9)) : 1.0);
    }
    for (uint r = id.x; r < TABLE_REGIONS; r += root.entries)
    {
        float4 by = float4(c.step, c.step, c.step * c.step, 1.0);
        c.regions[r].late *= by;
        c.regions[r].fast *= by;
    }
}

// The most that a region multiplies the table's light by. What has risen further adds the same light
// everywhere instead, as a place that was dark says little of its new light.
static const float REGION_RISE = 4.0;

// Frames until a bounce counts half in `TableRegion.fast`.
static const float REGION_FAST = 1.5;

// How sure it is that bounces of sums `n` brought other light than `ratio` times what the table held.
float region_sure(float4 n, float ratio)
{
    float apart = n.x - ratio * n.y;
    float chance = root.cache.drift * root.cache.drift * n.z;
    return root.cache.drift > 0.0 && n.w > 16.0 ? saturate(apart * apart / max(chance, 1e-30) - 1.0) : 0.0;
}

// Finds where the bounces of late bring other light than the table holds for them.
[shader("compute")]
[numthreads(64, 1, 1)]
void regions(uint3 id: SV_DispatchThreadID)
{
    TableRegion* at = root.cache.regions + id.x;
    TableRegion r = *at;
    r.late = r.late * exp2(-1.0 / root.cache.drift_frames) + r.now;
    r.fast = r.fast * exp2(-1.0 / REGION_FAST) + r.now;
    r.now = float4(0.0);
    float slow = region_sure(r.late, 1.0);
    float ratio = lerp(1.0, r.late.x / max(r.late.y, 1e-9), slow);
    // The last few frames alone, where they say that this is old as well.
    float quick = region_sure(r.fast, ratio);
    ratio = lerp(ratio, r.fast.x / max(r.fast.y, 1e-9), quick);
    float4 n = quick > 0.5 ? r.fast : r.late;
    r.ratio = min(ratio, REGION_RISE);
    r.more = max(ratio - REGION_RISE, 0.0) * n.y / max(n.w, 1.0);
    r.fades = max(slow, quick) > 0.5 ? 1 : 0;
    *at = r;
}

// Sets what doubts are multiplied by so that the next frame's shares come to `Root.go` and `Root.seen` on
// average.
[shader("compute")]
[numthreads(1, 1, 1)]
void doubts()
{
    NeuralState* s = root.cache.state;
    float2 aims = float2(root.go, root.seen);
    for (uint i = 0; i < 2; i++)
    {
        float gain = s.gains[i] > 0.0 ? s.gains[i] : aims[i];
        if (s.shared[i] > 0)
            gain *= clamp(aims[i] * DOUBT_UNITS * float(s.shared[i]) / max(float(s.shares[i]), 1.0), 0.5, 2.0);
        s.gains[i] = clamp(gain, 1e-3, 1e3);
        s.shares[i] = 0;
        s.shared[i] = 0;
    }
}

// Forgets the samples the frame trained on, so the paths' slots start unset.
[shader("compute")]
[numthreads(64, 1, 1)]
void forget(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.cache.capacity)
        root.cache.samples[id.x].set = 0;
}
