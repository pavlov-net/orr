// `nn_fit`'s networks through cooperative vectors.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.random;
import nn_targets;

struct Root
{
    uint64_t net;
    float4* out;
    // Byte offsets of each layer's matrix and bias.
    uint4 weights;
    uint4 biases;
    uint width;
    uint height;
    uint seed;
    uint _pad0;
}
ORR_ROOT_INLINE(Root);

typealias CT = CoopVecComponentType;

[ForceInline]
CoopVec<half, M> layer<let M : int, let K : int>(CoopVec<half, K> v, int l)
{
    return coopVecMatMulAdd<half, M, K>(v, CT::Float16, (void*)(root.net + root.weights[l]), CT::Float16,
        (void*)(root.net + root.biases[l]), CT::Float16, CoopVecMatrixLayout::InferencingOptimal, false, 0);
}

[ForceInline]
void net<let I : int, T : ITarget<I>, let H : int, let L : int>(uint2 p)
{
    if (any(p >= uint2(root.width, root.height)))
        return;
    T.Raw raw = T.draw(pcg((p.y * root.width + p.x) ^ pcg(root.seed)));
    float x[I];
    T.features(raw, x);
    CoopVec<half, I> u;
    [ForceUnroll]
    for (int k = 0; k < I; k++)
        u[k] = half(x[k]);
    CoopVec<half, H> zero = CoopVec<half, H>(half(0));
    CoopVec<half, H> v = max(layer<H, I>(u, 0), zero);
    [ForceUnroll]
    for (int l = 1; l < L; l++)
        v = max(layer<H, H>(v, l), zero);
    CoopVec<half, 4> o = layer<4, H>(v, L);
    root.out[p.y * root.width + p.x] = float4(T.decode(raw, float3(o[0], o[1], o[2])), 0.0);
}

#define NET(NAME, T, I, H, L)                                                                        \
    [shader("compute")]                                                                             \
    [numthreads(8, 4, 1)]                                                                           \
    void NAME(uint3 id: SV_DispatchThreadID)                                                        \
    {                                                                                               \
        net<I, T, H, L>(id.xy);                                                                     \
    }

NET(energy_16x2, Energy, 4, 16, 2)
NET(film_32x2, Film, 16, 32, 2)
NET(film_64x2, Film, 16, 64, 2)
NET(walk_albedo_32x2, WalkAlbedo, 8, 32, 2)
NET(walk_share_32x2, WalkShare, 12, 32, 2)
NET(walk_share_64x2, WalkShare, 12, 64, 2)
NET(eval_64x2, Eval, 24, 64, 2)
NET(eval_64x3, Eval, 24, 64, 3)
NET(albedo_32x2, Albedo, 12, 32, 2)
