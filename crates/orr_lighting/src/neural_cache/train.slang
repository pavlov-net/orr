// Trains the neural radiance cache on the last frame's samples, in the scene pass: `reset` draws the
// first weights, `measure` and `begin` settle the frame's scale and batches, then each step adds up
// `gradients` and moves the weights (`step_weights`) and the features its samples read
// (`step_features`), and `publish` leaves the next frame's lookups their weights.
#include "orr_root.h"
import orr_color.luminance;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_lighting.neural_cache;
import orr_lighting.neural_tables;

struct Root
{
    NeuralCacheGpu* cache;
    float4* weights;             // the weights trained, their Adam moments, their gradient and their running mean: NEURAL_WEIGHTS each
    float4* features;            // an entry's features, moments and gradient, `entries` of each
    uint* stamps;                // the last step each entry was read in
    uint* list;                  // the entries a step's samples read
    float* readback;             // NEURAL_STATS of the frame slot
    uint entries;
    uint iteration;
    uint iterations;
    uint batch;                  // the most samples a step takes
    float rate;
    float mean;                  // what the running mean keeps a step
    float floor;                 // of the relative loss
    uint seed;
}
ORR_ROOT(Root);

static const uint M = 1;
static const uint V = 2;
static const uint G = 3;
static const uint E = 4;
static const float BETA_1 = 0.9;
static const float BETA_2 = 0.999;

float4* weight_part(uint part) { return root.weights + part * NEURAL_WEIGHTS; }
float4* feature_part(uint part) { return root.features + part * root.entries; }

float4 draw(uint i)
{
    uint4 h = pcg4d(uint4(i, root.seed, 0x3C6EF372, 7));
    return float4(unit_float(h.x), unit_float(h.y), unit_float(h.z), unit_float(h.w)) * 2.0 - 1.0;
}

// Leaves lookups weight `i`.
void put_weight(uint i, half4 w)
{
    root.cache.weights[i] = w;
    uint start = i < NEURAL_AT_1 ? 0 : i < NEURAL_AT_2 ? NEURAL_AT_1 : NEURAL_AT_2;
    uint inputs = i < NEURAL_AT_1 ? NEURAL_INPUTS : NEURAL_WIDTH;
    uint blocks = i < NEURAL_AT_2 ? NEURAL_WIDTH / 4 : 1;
    root.cache.columns[start + (i - start) % inputs * blocks + (i - start) / inputs] = w;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void reset(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i < NEURAL_WEIGHTS)
    {
        float reach = i < NEURAL_AT_1 ? sqrt(6.0 / float(NEURAL_INPUTS + NEURAL_WIDTH)) : i < NEURAL_AT_2 ? sqrt(3.0 / float(NEURAL_WIDTH)) : sqrt(6.0 / float(NEURAL_WIDTH + 3));
        float4 w = draw(i) * reach;
        weight_part(0)[i] = w;
        weight_part(M)[i] = float4(0.0);
        weight_part(V)[i] = float4(0.0);
        weight_part(G)[i] = float4(0.0);
        weight_part(E)[i] = w;
        put_weight(i, half4(w));
    }
    if (i < root.entries)
    {
        float4 f = draw(i + NEURAL_WEIGHTS) * 0.01;
        feature_part(0)[i] = f;
        feature_part(M)[i] = float4(0.0);
        feature_part(V)[i] = float4(0.0);
        feature_part(G)[i] = float4(0.0);
        root.cache.features[i] = half4(f);
        root.stamps[i] = 0;
        for (uint b = i; b < 2 * NEURAL_BOUNCE_GUIDES; b += root.entries)
            root.cache.bounces[b] = 0;
        for (uint b = i; b < SHADOW_CELLS; b += root.entries)
            root.cache.shadows[b] = 0;
        for (uint b = i; b < TABLE_ALL_CELLS; b += root.entries)
        {
            root.cache.table[b] = float4(0.0);
            root.cache.keys[b] = 0;
        }
        for (uint b = i; b < 2 * TABLE_COLUMNS * TABLE_ROWS; b += root.entries)
            root.cache.starts[b] = uint4(0);
    }
    if (i == 0)
    {
        NeuralState s = {};
        s.accept = 1.0;
        s.scale = 1.0;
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
    // Aims past the samples a frame trains on, since the count wanders.
    float wanted = 1.1 * float(min(root.batch * root.iterations, root.cache.capacity));
    s.accept = s.offered > 0 ? min(wanted / float(s.offered), 1.0) : 1.0;
    if (s.log_count >= 256.0)
    {
        float scale = exp(-s.log_sum / s.log_count);
        float ratio = scale / s.scale;
        if (s.step == 0)
            s.scale = scale;
        else if (ratio > 2.0 || ratio < 0.5)
        {
            // The output is linear in the last layer's weights, which take on the change.
            if ((root.cache.mode & NEURAL_LOG) == 0)
            {
                for (uint i = NEURAL_AT_2; i < NEURAL_WEIGHTS; i++)
                {
                    weight_part(0)[i] *= ratio;
                    weight_part(E)[i] *= ratio;
                    weight_part(M)[i] /= ratio;
                    weight_part(V)[i] /= ratio * ratio;
                }
            }
            s.scale = scale;
        }
    }
    root.readback[0] = float(s.offered);
    root.readback[1] = float(s.count);
    root.readback[2] = s.scale;
    root.readback[3] = s.loss / max(float(s.batch), 1.0);
    s.offered = 0;
    s.taken = 0;
    s.log_sum = 0.0;
    s.log_count = 0.0;
    s.loss = 0.0;
    s.touched = 0;
}

static const int I = int(NEURAL_INPUTS) / 4;
static const int W = int(NEURAL_WIDTH) / 4;

[ForceInline]
void forward<let A : int, let B : int>(float4* w, float4 x[A], out float4 y[B])
{
    [ForceUnroll]
    for (int o = 0; o < B; o++)
    {
        float4 sum = float4(0.0);
        [ForceUnroll]
        for (int i = 0; i < A; i++)
        {
            int at = (o * A + i) * 4;
            sum += w[at] * x[i].x + w[at + 1] * x[i].y + w[at + 2] * x[i].z + w[at + 3] * x[i].w;
        }
        y[o] = sum;
    }
}

// What the loss changes by a layer's inputs, from what it changes by its outputs.
[ForceInline]
void backward<let A : int, let B : int>(float4* w, float4 dy[B], out float4 dx[A])
{
    [ForceUnroll]
    for (int i = 0; i < A; i++)
    {
        float4 sum = float4(0.0);
        [ForceUnroll]
        for (int o = 0; o < B; o++)
        {
            int at = (o * A + i) * 4;
            sum += float4(dot(w[at], dy[o]), dot(w[at + 1], dy[o]), dot(w[at + 2], dy[o]), dot(w[at + 3], dy[o]));
        }
        dx[i] = sum;
    }
}

// Adds a wave's gradients of a layer's weights with one atomic a weight.
[ForceInline]
void accumulate<let A : int, let B : int>(float4* g, float4 x[A], float4 dy[B])
{
    for (int o = 0; o < B; o++)
    {
        for (int i = 0; i < A; i++)
        {
            for (int k = 0; k < 4; k++)
            {
                float4 sum = WaveActiveSum(dy[o] * x[i][k]);
                if (WaveIsFirstLane())
                {
                    float* at = (float*)(g + ((o * A + i) * 4 + k));
                    atomic_add_f32(at, sum.x);
                    atomic_add_f32(at + 1, sum.y);
                    atomic_add_f32(at + 2, sum.z);
                    atomic_add_f32(at + 3, sum.w);
                }
            }
        }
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
        sample = c.samples[id.x * root.iterations + root.iteration];
        live = sample.set != 0;
    }
    float4 x[I];
    [ForceUnroll]
    for (int i = 0; i < I; i++)
        x[i] = float4(0.0);
    if (live)
    {
        NeuralQuery q;
        q.entry = sample.entry;
        q.normal = oct_decode_snorm16(sample.normal);
        q.view = oct_decode_snorm16(sample.view);
        q.albedo = unpack_rgb9e5(sample.albedo);
        float2 lobe = unpack_half2x16(sample.lobe);
        q.roughness = lobe.x;
        q.specular = lobe.y;
        for (uint l = 0; l < NEURAL_LEVELS; l++)
            x[l] = feature_part(0)[q.entry[l]];
        float4 rest[NEURAL_INPUTS / 4 - NEURAL_LEVELS];
        neural_inputs(q, rest);
        for (uint i = 0; i < NEURAL_INPUTS / 4 - NEURAL_LEVELS; i++)
            x[NEURAL_LEVELS + i] = rest[i];
    }
    float4* w = weight_part(0);
    float4 a[W];
    float4 b[W];
    float4 y[1];
    forward<I, W>(w, x, a);
    for (int i = 0; i < W; i++)
        a[i] = max(a[i], float4(0.0));
    forward<W, W>(w + NEURAL_AT_1, a, b);
    for (int i = 0; i < W; i++)
        b[i] = max(b[i], float4(0.0));
    forward<W, 1>(w + NEURAL_AT_2, b, y);
    float4 dy[1];
    dy[0] = float4(0.0);
    float loss = 0.0;
    if (live)
    {
        float3 target = sample.light * s.scale;
        // The error is relative to the network's own output, held constant: relative to the sample it
        // would lean toward the dark ones.
        bool logs = (c.mode & NEURAL_LOG) != 0;
        float3 out3 = logs ? neural_output(c.mode, y[0].xyz) : y[0].xyz;
        float l = luminance_rec2020(max(out3, 0.0));
        float3 e = out3 - target;
        float weight = 1.0 / (l * l + root.floor);
        loss = dot(e, e) * weight;
        dy[0] = float4(2.0 * weight * e * (logs ? out3 : float3(1.0)), 0.0) / float(max(s.batch, 1u));
    }
    float4 db[W];
    float4 da[W];
    float4 dx[I];
    backward<W, 1>(w + NEURAL_AT_2, dy, db);
    for (int i = 0; i < W; i++)
        db[i] = select(b[i] > 0.0, db[i], float4(0.0));
    backward<W, W>(w + NEURAL_AT_1, db, da);
    for (int i = 0; i < W; i++)
        da[i] = select(a[i] > 0.0, da[i], float4(0.0));
    backward<I, W>(w, da, dx);
    float4* g = weight_part(G);
    accumulate<W, 1>(g + NEURAL_AT_2, b, dy);
    accumulate<W, W>(g + NEURAL_AT_1, a, db);
    accumulate<I, W>(g, x, da);
    if (live)
    {
        uint stamp = s.step + 1;
        for (uint l = 0; l < NEURAL_LEVELS; l++)
        {
            uint e = sample.entry[l];
            float* at = (float*)(feature_part(G) + e);
            atomic_add_f32(at, dx[l].x);
            atomic_add_f32(at + 1, dx[l].y);
            atomic_add_f32(at + 2, dx[l].z);
            atomic_add_f32(at + 3, dx[l].w);
            uint before;
            InterlockedExchange(root.stamps[e], stamp, before);
            if (before != stamp)
            {
                uint n;
                InterlockedAdd(s.touched, 1, n);
                root.list[n] = e;
            }
        }
        atomic_add_field_f32(s.loss, loss);
    }
}

float4 adam(float4 g, inout float4 m, inout float4 v, float step)
{
    m = lerp(g, m, BETA_1);
    v = lerp(g * g, v, BETA_2);
    float rate = root.rate * sqrt(1.0 - pow(BETA_2, step)) / (1.0 - pow(BETA_1, step));
    return rate * m / (sqrt(v) + 1e-8);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void step_weights(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= NEURAL_WEIGHTS || root.cache.state.batch == 0)
        return;
    float step = float(root.cache.state.step + 1);
    float4 m = weight_part(M)[i];
    float4 v = weight_part(V)[i];
    float4 w = weight_part(0)[i] - adam(weight_part(G)[i], m, v, step);
    weight_part(0)[i] = w;
    weight_part(M)[i] = m;
    weight_part(V)[i] = v;
    weight_part(G)[i] = float4(0.0);
    weight_part(E)[i] = lerp(w, weight_part(E)[i], min(root.mean, 1.0 - 1.0 / (step + 1.0)));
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
    float4 f = feature_part(0)[e] - adam(feature_part(G)[e], m, v, float(s.step + 1));
    feature_part(0)[e] = f;
    feature_part(M)[e] = m;
    feature_part(V)[e] = v;
    feature_part(G)[e] = float4(0.0);
    root.cache.features[e] = half4(f);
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

[shader("compute")]
[numthreads(32, 1, 1)]
void publish(uint3 id: SV_DispatchThreadID)
{
    if (id.x < NEURAL_WEIGHTS)
        put_weight(id.x, half4(weight_part(E)[id.x]));
}

// Forgets the samples the frame trained on, so the paths' slots start unset.
[shader("compute")]
[numthreads(64, 1, 1)]
void forget(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.cache.capacity)
        root.cache.samples[id.x].set = 0;
}
