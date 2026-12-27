// Small fully connected networks in shaders: every layer but the last is followed by max(x, 0).
// `orr_lighting::nn` makes, fits and uploads them. Where the device has cooperative vectors a
// layer is one hardware multiply. On Metal a layer of 32 outputs or more is one matrix multiply of
// a whole SIMD-group, where all its lanes make the call together on one network. Everything else is
// plain half math on vectors. All take the same weights and give the same values up to rounding.
// Works in any shader stage, each thread on its own, but on Metal keep the call out of branches
// that lanes take apart, and give the lanes that need no answer any inputs: the plain math that
// a partly empty SIMD-group falls back to costs several times as much.
module nn;

import orr_shaders.abi;
import orr_shaders.coopvec;
import orr_shaders.features;

/// The most layers of weights a network has.
[Host] public static const uint NN_LAYERS = 8;

/// A network in memory.
public struct NetGpu
{
    uint64_t fast;       ///< the layers for cooperative vectors or Metal's matrix multiply, or null
    half4* plain;        ///< the layers for plain math
    uint4 matrices[2];   ///< byte offsets of the layers' weights from `fast`
    uint4 biases[2];     ///< byte offsets of the layers' biases from `fast`
}

[ForceInline]
Vector<M> fast_layer<let M : int, let K : int>(Vector<K> v, NetGpu n, int l)
{
    return matmul_add<M, K>(v, n.fast, n.matrices[l >> 2][l & 3], Weights.F16, n.fast, n.biases[l >> 2][l & 3]);
}

// Per four outputs, one `half4` column for each input, then the bias. Returns the next layer.
[ForceInline]
half4* plain_layer<let M : int, let K : int>(half4 v[K], out half4 r[M], half4* m)
{
    [ForceUnroll]
    for (int i = 0; i < M; i++)
    {
        half4* row = m + i * (4 * K + 1);
        half4 s = row[4 * K];
        [ForceUnroll]
        for (int k = 0; k < K; k++)
        {
            s += row[4 * k] * v[k].x;
            s += row[4 * k + 1] * v[k].y;
            s += row[4 * k + 2] * v[k].z;
            s += row[4 * k + 3] * v[k].w;
        }
        r[i] = s;
    }
    return m + M * (4 * K + 1);
}

// Whether all lanes of the SIMD-group are here, with one network.
public bool metal_together(uint64_t net)
{
    __target_switch
    {
    case metal:
        __requirePrelude(R"(
inline bool orr_net_together(ulong net)
{
    metal::uint2 n = as_type<metal::uint2>(net);
    return metal::popcount(uint(ulong(metal::simd_active_threads_mask()))) == 32 && metal::simd_all(metal::all(n == metal::simd_broadcast_first(n)));
}
)");
        __intrinsic_asm "orr_net_together($0)";
    }
}

// Every lane of the SIMD-group evaluates its own inputs, as a row of one matrix. The weights are
// inputs x outputs, their sizes rounded up to 16 as `matmul2d` needs, and padded with zeros.
void metal_eval<let I : int, let H : int, let L : int, let O : int>(uint64_t net, uint4 m0, uint4 m1, uint4 b0, uint4 b1, half x[I], out half y[O], constexpr int i, constexpr int h, constexpr int l, constexpr int o)
{
    __target_switch
    {
    case metal:
        __requirePrelude(R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
template <typename T> struct orr_bare { using type = T; };
template <typename T> struct orr_bare<thread T> { using type = T; };
template <int H, int L, int O, int N_OUT, int LAYER, int K, typename T>
inline void orr_net_layer(thread T& x, thread half* y, device const uchar* net, const thread uint* matrices, const thread uint* biases)
{
    using namespace metal;
    using namespace mpp::tensor_ops;
    constexpr int N = LAYER == L ? N_OUT : H;
    constexpr auto shape = matmul2d_descriptor(32, N, K);
    matmul2d<shape, execution_simdgroup> op;
    tensor<device half, extents<int, N, K>, tensor_inline> w((device half*)(net + matrices[LAYER]), extents<int, N, K>());
    device const half* bias = (device const half*)(net + biases[LAYER]);
    using X = typename orr_bare<decltype(x)>::type;
    using W = typename orr_bare<decltype(w)>::type;
    if constexpr (LAYER == L)
    {
        auto r = op.template get_destination_cooperative_tensor<T, W, half, int, matmul2d_cooperative_tensor_layout::linear>();
        op.run(x, w, r);
        #pragma clang loop unroll(full)
        for (int i = 0; i < O; i++)
            y[i] = r[i] + bias[i];
    }
    else
    {
        auto r = op.template get_destination_cooperative_tensor<T, W, half>();
        op.run(x, w, r);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < r.get_capacity(); i++)
            if (r.is_valid_element(i))
                r[i] = max(half(r[i] + bias[r.get_multidimensional_index(i)[0]]), half(0));
        constexpr int M = LAYER + 1 == L ? N_OUT : H;
        constexpr auto next = matmul2d_descriptor(32, M, H);
        matmul2d<next, execution_simdgroup> after;
        auto v = after.template get_left_input_cooperative_tensor<half, half, half>(r);
        orr_net_layer<H, L, O, N_OUT, LAYER + 1, H>(v, y, net, matrices, biases);
    }
}
template <int I, int H, int L, int O, typename X, typename Y>
inline void orr_net_eval(ulong net, metal::uint4 m0, metal::uint4 m1, metal::uint4 b0, metal::uint4 b1, X x, thread Y* y)
{
    using namespace metal;
    using namespace mpp::tensor_ops;
    constexpr int K = (I + 15) / 16 * 16;
    const uint matrices[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
    const uint biases[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    constexpr auto shape = matmul2d_descriptor(32, H, K);
    matmul2d<shape, execution_simdgroup> op;
    auto v = op.template get_left_input_cooperative_tensor<half, half, half, int, matmul2d_cooperative_tensor_layout::linear>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < K; i++)
        v[i] = i < I ? x[i] : half(0);
    half r[O];
    orr_net_layer<H, L, O, (O + 15) / 16 * 16, 0, K>(v, r, reinterpret_cast<device const uchar*>(net), matrices, biases);
    #pragma clang loop unroll(full)
    for (int i = 0; i < O; i++)
        (*y)[i] = r[i];
}
)");
        __intrinsic_asm "orr_net_eval<$7, $8, $9, $10>($0, $1, $2, $3, $4, $5, $6)";
    }
}

[ForceInline]
void plain_eval<let I : int, let H : int, let L : int, let O : int>(NetGpu n, half x[I], out half y[O])
{
    half4 u[I / 4];
    [ForceUnroll]
    for (int k = 0; k < I / 4; k++)
        u[k] = half4(x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]);
    half4 v[H / 4];
    half4 t[H / 4];
    half4* m = plain_layer<H / 4, I / 4>(u, t, n.plain);
    [ForceUnroll]
    for (int l = 1; l < L; l++)
    {
        [ForceUnroll]
        for (int k = 0; k < H / 4; k++)
            v[k] = max(t[k], half4(half(0.0)));
        m = plain_layer<H / 4, H / 4>(v, t, m);
    }
    [ForceUnroll]
    for (int k = 0; k < H / 4; k++)
        v[k] = max(t[k], half4(half(0.0)));
    half4 o[O / 4];
    plain_layer<O / 4, H / 4>(v, o, m);
    [ForceUnroll]
    for (int k = 0; k < O; k++)
        y[k] = o[k >> 2][k & 3];
}

[ForceInline]
void vector_eval<let I : int, let H : int, let L : int, let O : int>(NetGpu n, half x[I], out half y[O])
{
    Vector<I> u;
    [ForceUnroll]
    for (int k = 0; k < I; k++)
        u[k] = x[k];
    Vector<H> zero = Vector<H>(half(0.0));
    Vector<H> v = max(fast_layer<H, I>(u, n, 0), zero);
    [ForceUnroll]
    for (int l = 1; l < L; l++)
        v = max(fast_layer<H, H>(v, n, l), zero);
    Vector<O> o = fast_layer<O, H>(v, n, L);
    [ForceUnroll]
    for (int k = 0; k < O; k++)
        y[k] = o[k];
}

/// The outputs of network `net` at inputs `x`: `I` inputs, `L` hidden layers of `H` and `O`
/// outputs, the sizes it was made with. All but `L` are multiples of 4. For compute kernels: Metal
/// compiles no matrix multiply into ray tracing stages, which call `net_eval_stage`.
[ForceInline]
public void net_eval<let I : int, let H : int, let L : int, let O : int>(NetGpu* net, half x[I], out half y[O])
{
    NetGpu n = *net;
    __target_switch
    {
    case metal:
        if (H >= 32 && H % 16 == 0 && metal_together(uint64_t(net)))
            metal_eval<I, H, L, O>(n.fast, n.matrices[0], n.matrices[1], n.biases[0], n.biases[1], x, y, I, H, L, O);
        else
            plain_eval<I, H, L, O>(n, x, y);
        return;
    default:
        if (COOPERATIVE_VECTORS)
            vector_eval<I, H, L, O>(n, x, y);
        else
            plain_eval<I, H, L, O>(n, x, y);
        return;
    }
}

/// `net_eval` where every SIMD-group is full and all its lanes make the call together on one network,
/// as in a compute dispatch of whole groups of 32 threads whose branches are the same for all. `H` is a
/// multiple of 16. It has no plain math to fall back to from 64 wide up, whose code takes compilers
/// minutes: there Vulkan needs cooperative vectors. On Metal a lane that is missing makes the others'
/// results undefined.
[ForceInline]
public void net_eval_together<let I : int, let H : int, let L : int, let O : int>(NetGpu* net, half x[I], out half y[O])
{
    __target_switch
    {
    case metal:
        NetGpu n = *net;
        metal_eval<I, H, L, O>(n.fast, n.matrices[0], n.matrices[1], n.biases[0], n.biases[1], x, y, I, H, L, O);
        return;
    default:
        if (H >= 64)
            vector_eval<I, H, L, O>(*net, x, y);
        else
            net_eval<I, H, L, O>(net, x, y);
        return;
    }
}

/// `net_eval` for ray tracing stages.
[ForceInline]
public void net_eval_stage<let I : int, let H : int, let L : int, let O : int>(NetGpu* net, half x[I], out half y[O])
{
    NetGpu n = *net;
    __target_switch
    {
    case metal:
        plain_eval<I, H, L, O>(n, x, y);
        return;
    default:
        if (COOPERATIVE_VECTORS)
            vector_eval<I, H, L, O>(n, x, y);
        else
            plain_eval<I, H, L, O>(n, x, y);
        return;
    }
}
