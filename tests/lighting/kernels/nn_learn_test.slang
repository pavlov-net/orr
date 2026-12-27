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
    float sum = 0.0;
    for (int k = 0; k < O; k++)
        sum += (float(y[k]) - t[k]) * (float(y[k]) - t[k]);
    root.out[i] = sum;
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
    }
SHAPE(32, 2)
SHAPE(64, 2)
SHAPE(64, 3)
