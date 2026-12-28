// Networks that learn a smooth function while it is asked for, and the error they answer with.
#include "orr_root.h"
import orr_shaders.abi;
import orr_lighting.nn;
import orr_lighting.nn_learn;

struct Root
{
    NetLearnGpu* learner;
    NetGpu* net;
    float* out;
    uint count;
    uint seed;
}
ORR_ROOT_INLINE(Root);

static const int I = 36;
static const int O = 4;

uint mix_bits(uint x)
{
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

void sample(uint i, out half x[I], out float t[O])
{
    uint h = mix_bits(i ^ (root.seed * 0x9e3779b9u));
    for (int k = 0; k < I; k++)
        x[k] = half(float((h * uint(2 * k + 1)) >> 12) * (2.0 / 1048576.0) - 1.0);
    for (int k = 0; k < O; k++)
        t[k] = 0.5 + 0.5 * sin(2.0 * float(x[3 * k]) + float(x[3 * k + 1]) * float(x[3 * k + 2]));
}

[ForceInline]
void learn<let H : int, let L : int>(uint i)
{
    if (i >= root.count)
        return;
    half x[I];
    SquaredLoss<O> loss;
    sample(i, x, loss.target);
    root.out[i] = net_learn<I, H, L, O, SquaredLoss<O>>(root.learner, x, loss);
}

[ForceInline]
void ask<let H : int, let L : int>(uint i)
{
    if (i >= root.count)
        return;
    half x[I];
    half y[O];
    float t[O];
    sample(i, x, t);
    net_eval<I, H, L, O>(root.net, x, y);
    half z[O];
    net_eval_plain<I, H, L, O>(root.net, x, z);
    float2 sum = float2(0.0);
    for (int k = 0; k < O; k++)
    {
        float2 off = float2(y[k], z[k]) - t[k];
        sum += off * off;
    }
    root.out[i] = max(sum.x, sum.y);
}

// The slopes of a layer's inputs `v`, before their max(x, 0) if `clamped`, by float math.
void back<let M : int, let K : int>(half4* m, float d[M], float v[K], out float r[K], bool clamped)
{
    for (int k = 0; k < K; k++)
    {
        r[k] = 0.0;
        for (int i = 0; i < M; i++)
            r[k] += v[k] > 0.0 || !clamped ? d[i] * float(m[i / 4 * (K + 1) + k][i % 4]) : 0.0;
    }
}

void forth<let M : int, let K : int>(half4* m, float v[K], out float r[M], bool last)
{
    for (int i = 0; i < M; i++)
    {
        half4* row = m + i / 4 * (K + 1);
        r[i] = float(row[K][i % 4]);
        for (int k = 0; k < K; k++)
            r[i] += float(row[k][i % 4]) * v[k];
        r[i] = last ? r[i] : max(r[i], 0.0);
    }
}

// The squared error of the loss's slopes by the inputs, and the squared slopes. With an odd seed a
// third of the lanes don't call.
[ForceInline]
void slopes<let H : int, let L : int>(uint i)
{
    if (i >= root.count)
        return;
    root.out[2 * i] = root.out[2 * i + 1] = 0.0;
    if ((root.seed & 1) != 0 && i % 3 == 0)
        return;
    half x[I];
    SquaredLoss<O> loss;
    sample(i, x, loss.target);
    float dx[I];
    net_learn_inputs<I, H, L, O, SquaredLoss<O>>(root.learner, x, loss, dx);
    half4* m[L + 1];
    m[0] = root.net->plain;
    for (int l = 0; l < L; l++)
        m[l + 1] = m[l] + H / 4 * ((l == 0 ? I : H) + 1);
    float v[I];
    for (int k = 0; k < I; k++)
        v[k] = float(x[k]);
    float a[L][H];
    forth<H, I>(m[0], v, a[0], false);
    for (int l = 1; l < L; l++)
        forth<H, H>(m[l], a[l - 1], a[l], false);
    float y[O];
    float dy[O];
    forth<O, H>(m[L], a[L - 1], y, true);
    loss.slopes(y, dy);
    float d[H];
    back<O, H>(m[L], dy, a[L - 1], d, true);
    for (int l = L - 1; l > 0; l--)
    {
        float e[H];
        back<H, H>(m[l], d, a[l - 1], e, true);
        d = e;
    }
    float r[I];
    back<H, I>(m[0], d, v, r, false);
    for (int k = 0; k < I; k++)
    {
        root.out[2 * i] += (dx[k] - r[k]) * (dx[k] - r[k]);
        root.out[2 * i + 1] += r[k] * r[k];
    }
}

#define SHAPE(H, L)                           \
    [shader("compute")]                       \
    [numthreads(32, 1, 1)]                    \
    void learn_##H##x##L(uint3 id: SV_DispatchThreadID) \
    {                                         \
        learn<H, L>(id.x);                    \
    }                                         \
    [shader("compute")]                       \
    [numthreads(32, 1, 1)]                    \
    void ask_##H##x##L(uint3 id: SV_DispatchThreadID) \
    {                                         \
        ask<H, L>(id.x);                      \
    }                                         \
    [shader("compute")]                       \
    [numthreads(32, 1, 1)]                    \
    void slopes_##H##x##L(uint3 id: SV_DispatchThreadID) \
    {                                         \
        slopes<H, L>(id.x);                   \
    }
SHAPE(32, 2)
SHAPE(64, 2)
SHAPE(64, 3)
