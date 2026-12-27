// A frame's worth of evaluations of networks of many sizes.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.random;
import orr_lighting.nn;

struct Root
{
    float* out;
    NetGpu* net;
    uint width;
    uint height;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT_INLINE(Root);

static const int I = 32;

half input_of(uint h, int i)
{
    return half(float((h * uint(2 * i + 1)) >> 12) * (2.0 / 1048576.0) - 1.0);
}

bool outside(uint2 p)
{
    return any(p >= uint2(root.width, root.height));
}

void put(uint2 p, float v)
{
    root.out[p.y * root.width + p.x] = v;
}

[ForceInline]
void inputs(uint2 p, out half x[I])
{
    uint h = pcg(p.y * root.width + p.x);
    [ForceUnroll]
    for (int i = 0; i < I; i++)
        x[i] = input_of(h, i);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void net_none(uint3 id: SV_DispatchThreadID)
{
    half x[I];
    inputs(id.xy, x);
    half s = half(0.0);
    [ForceUnroll]
    for (int i = 0; i < I; i++)
        s += x[i];
    if (!outside(id.xy))
        put(id.xy, s);
}

// Every lane asks, also past the edge: the Mac needs whole SIMD-groups.
[ForceInline]
void net<let H : int, let L : int, let O : int>(uint2 p)
{
    half x[I];
    inputs(p, x);
    half y[O];
    net_eval_together<I, H, L, O>(root.net, x, y);
    half s = half(0.0);
    [ForceUnroll]
    for (int k = 0; k < O; k++)
        s += y[k];
    if (!outside(p))
        put(p, s);
}

#define NET(H, L, O)                                                                                \
    [shader("compute")]                                                                             \
    [numthreads(8, 4, 1)]                                                                           \
    void net_##H##x##L##_##O(uint3 id: SV_DispatchThreadID)                                         \
    {                                                                                               \
        net<H, L, O>(id.xy);                                                                        \
    }

NET(32, 2, 16)
NET(32, 3, 16)
NET(32, 4, 16)
NET(48, 2, 16)
NET(48, 3, 16)
NET(48, 4, 16)
NET(64, 2, 16)
NET(64, 3, 16)
NET(64, 4, 16)
NET(96, 2, 16)
NET(96, 3, 16)
NET(96, 4, 16)
NET(128, 2, 16)
NET(128, 3, 16)
NET(128, 4, 16)
NET(192, 2, 16)
NET(192, 3, 16)
NET(192, 4, 16)
NET(256, 2, 16)
NET(256, 3, 16)
NET(256, 4, 16)
NET(64, 3, 48)
NET(128, 3, 48)
