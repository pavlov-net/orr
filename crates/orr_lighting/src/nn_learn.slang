// Fits a network of `nn.slang` while frames render: any kernel calls `net_learn` per sample, which
// evaluates the network, asks the caller's loss for its slopes and adds the weights' slopes up.
// `orr_lighting::nn`'s `Learner` then takes a step on those sums (`nn_learn_step.slang`) and copies the
// weights to where `net_eval` reads them. With cooperative vectors every layer is one hardware
// multiply each way. On Metal a SIMD-group whose lanes all call together takes each layer as one
// matrix multiply, as `net_eval` does, and every sample leaves its layers' inputs and slopes in a row
// of its own, whose products the step sums on the matrix unit. Elsewhere it is float math and an
// integer atomic per weight, which costs far more per sample.
module nn_learn;

import orr_shaders.abi;
import orr_shaders.coopvec;
import orr_shaders.features;
import orr_lighting.nn;

/// The scale of the fixed-point sums of plain math.
public static const float FIXED = 4194304.0;
/// The scale of the FP16 sums.
public static const float HALVES = 256.0;

/// A network that learns.
public struct NetLearnGpu
{
    uint64_t weights;    ///< FP16 layers, in the training layout, as `NetGpu::plain`, or with `rows` as `net_eval`'s matrices for Metal
    uint64_t slopes;     ///< sums in the same order, FP16 or fixed point
    NetGpu* net;         ///< what `net_eval` takes: the running mean of the weights
    float share;         ///< one over the samples of a step
    uint fixed;          ///< whether the sums are fixed point, from plain math
    uint4 matrices[2];   ///< byte offsets of the layers' weights and their sums
    uint4 biases[2];     ///< byte offsets of the layers' biases and their sums
    uint64_t rows;       ///< on Metal the samples' layer inputs and slopes, in place of sums
    uint* taken;         ///< the samples given since the last step
    uint capacity;       ///< the samples `rows` holds; more teach nothing
    uint reserved0;      ///< zero
    uint4 inputs[2];     ///< byte offsets in `rows` of the layers' inputs: padded halves and a 1 a sample
    uint4 outputs[2];    ///< byte offsets in `rows` of the layers' slopes: padded floats a sample
}

/// `width` as Metal's matrices pad it.
public int net_pad(int width)
{
    return (width + 15) / 16 * 16;
}

/// What a sample's outputs should be.
public interface INetLoss<let O : int>
{
    /// The loss of outputs `y`, and its derivative by each.
    float slopes(float y[O], out float dy[O]);
}

/// The squared error against `target`.
public struct SquaredLoss<let O : int> : INetLoss<O>
{
    public float target[O];
    public float slopes(float y[O], out float dy[O])
    {
        float sum = 0.0;
        [ForceUnroll]
        for (int k = 0; k < O; k++)
        {
            float e = y[k] - target[k];
            dy[k] = 2.0 * e;
            sum += e * e;
        }
        return sum;
    }
}

/// The squared error against `target` over the outputs' own size, held: noisy targets >= 0 of a
/// high range fit their mean.
public struct RelativeLoss<let O : int> : INetLoss<O>
{
    public float target[O];
    public float slopes(float y[O], out float dy[O])
    {
        float sum = 0.0;
        [ForceUnroll]
        for (int k = 0; k < O; k++)
        {
            float d = 1.0 / (abs(y[k]) + 0.01);
            float e = (y[k] - target[k]) * d;
            dy[k] = 2.0 * e * d;
            sum += e * e;
        }
        return sum;
    }
}

[ForceInline]
Vector<H> positive<let H : int>(Vector<H> d, Vector<H> a)
{
    Vector<H> r;
    [ForceUnroll]
    for (int k = 0; k < H; k++)
        r[k] = a[k] > half(0.0) ? d[k] : half(0.0);
    return r;
}

[ForceInline]
void add_layer<let M : int, let K : int>(NetLearnGpu n, int l, Vector<M> d, Vector<K> v)
{
    training_add_outer<M, K>(d, v, n.slopes + n.matrices[l >> 2][l & 3]);
    training_add<M>(d, n.slopes + n.biases[l >> 2][l & 3]);
}

[ForceInline]
float vector_learn<let I : int, let H : int, let L : int, let O : int, F : INetLoss<O>>(NetLearnGpu n, half x[I], F loss, constexpr bool inputs, out float dx[I])
{
    Vector<I> u;
    [ForceUnroll]
    for (int k = 0; k < I; k++)
        u[k] = x[k];
    Vector<H> zero = Vector<H>(half(0.0));
    Vector<H> a[L];
    a[0] = max(training_matmul_add<H, I>(u, n.weights + n.matrices[0].x, n.weights + n.biases[0].x), zero);
    [ForceUnroll]
    for (int l = 1; l < L; l++)
        a[l] = max(training_matmul_add<H, H>(a[l - 1], n.weights + n.matrices[l >> 2][l & 3], n.weights + n.biases[l >> 2][l & 3]), zero);
    Vector<O> o = training_matmul_add<O, H>(a[L - 1], n.weights + n.matrices[L >> 2][L & 3], n.weights + n.biases[L >> 2][L & 3]);
    float y[O];
    float dy[O];
    [ForceUnroll]
    for (int k = 0; k < O; k++)
        y[k] = float(o[k]);
    float sum = loss.slopes(y, dy);
    Vector<O> e;
    [ForceUnroll]
    for (int k = 0; k < O; k++)
        e[k] = half(clamp(dy[k] * HALVES * n.share, -100.0, 100.0));
    add_layer<O, H>(n, L, e, a[L - 1]);
    Vector<H> d = positive<H>(training_matmul_back<O, H>(e, n.weights + n.matrices[L >> 2][L & 3]), a[L - 1]);
    [ForceUnroll]
    for (int i = 1; i < L; i++)
    {
        int l = L - i;
        add_layer<H, H>(n, l, d, a[l - 1]);
        d = positive<H>(training_matmul_back<H, H>(d, n.weights + n.matrices[l >> 2][l & 3]), a[l - 1]);
    }
    add_layer<H, I>(n, 0, d, u);
    if (inputs)
    {
        Vector<I> g = training_matmul_back<H, I>(d, n.weights + n.matrices[0].x);
        [ForceUnroll]
        for (int k = 0; k < I; k++)
            dx[k] = float(g[k]) / (HALVES * n.share);
    }
    else
    {
        [ForceUnroll]
        for (int k = 0; k < I; k++)
            dx[k] = 0.0;
    }
    return sum;
}

// The half4s of a layer in `NetGpu::plain`.
int plain_size(int inputs, int outputs)
{
    return outputs / 4 * (inputs + 1);
}

void plain_forward<let M : int, let K : int>(half4* m, float v[K], out float r[M], bool last)
{
    for (int i = 0; i < M; i += 4)
    {
        half4* row = m + i / 4 * (K + 1);
        float4 s = float4(row[K]);
        for (int k = 0; k < K; k++)
            s += float4(row[k]) * v[k];
        for (int j = 0; j < 4; j++)
            r[i + j] = last ? s[j] : max(s[j], 0.0);
    }
}

// Adds the layer's slopes to `sums` and gives the loss's derivative by its inputs `v`, before their
// max(x, 0) if `clamped`.
void plain_backward<let M : int, let K : int>(half4* m, uint* sums, float d[M], float v[K], out float r[K], bool clamped)
{
    for (int k = 0; k < K; k++)
        r[k] = 0.0;
    for (int i = 0; i < M; i++)
    {
        half4* row = m + i / 4 * (K + 1);
        uint* sum = sums + 4 * (i / 4 * (K + 1)) + i % 4;
        for (int k = 0; k < K; k++)
        {
            r[k] += v[k] > 0.0 || !clamped ? d[i] * float(row[k][i % 4]) : 0.0;
            int g = int(round(clamp(d[i] * v[k] * FIXED, -1e8, 1e8)));
            if (g != 0)
                InterlockedAdd(sum[4 * k], uint(g));
        }
        InterlockedAdd(sum[4 * K], uint(int(round(clamp(d[i] * FIXED, -1e8, 1e8)))));
    }
}

float plain_learn<let I : int, let H : int, let L : int, let O : int, F : INetLoss<O>>(NetLearnGpu n, half x[I], F loss, out float dx[I])
{
    float u[I];
    for (int k = 0; k < I; k++)
        u[k] = float(x[k]);
    half4* m = (half4*)n.weights;
    uint* s = (uint*)n.slopes;
    let first = plain_size(I, H);
    let size = plain_size(H, H);
    float a[L][H];
    plain_forward<H, I>(m, u, a[0], false);
    for (int l = 1; l < L; l++)
        plain_forward<H, H>(m + first + (l - 1) * size, a[l - 1], a[l], false);
    float y[O];
    float dy[O];
    let at = first + (L - 1) * size;
    plain_forward<O, H>(m + at, a[L - 1], y, true);
    float sum = loss.slopes(y, dy);
    for (int k = 0; k < O; k++)
        dy[k] *= n.share;
    float d[H];
    float e[H];
    plain_backward<O, H>(m + at, s + 4 * at, dy, a[L - 1], d, true);
    for (int l = L - 1; l > 0; l--)
    {
        let here = first + (l - 1) * size;
        plain_backward<H, H>(m + here, s + 4 * here, d, a[l - 1], e, true);
        d = e;
    }
    plain_backward<H, I>(m, s, d, u, dx, false);
    for (int k = 0; k < I; k++)
        dx[k] /= n.share;
    return sum;
}

// Multiplies the rows that a SIMD-group's lanes hold by a layer's weights, or by their transpose.
void metal_rows<let M : int, let K : int>(uint64_t weights, half v[K], out half r[M], constexpr int m, constexpr int k, constexpr bool back)
{
    __target_switch
    {
    case metal:
        __requirePrelude(R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
template <typename T> struct orr_rows_bare { using type = T; };
template <typename T> struct orr_rows_bare<thread T> { using type = T; };
template <int M, int K, bool BACK, typename V, typename R>
inline void orr_net_rows(ulong weights, V v, thread R* r)
{
    using namespace metal;
    using namespace mpp::tensor_ops;
    constexpr int MP = (M + 15) / 16 * 16;
    constexpr int KP = (K + 15) / 16 * 16;
    constexpr auto linear = matmul2d_cooperative_tensor_layout::linear;
    constexpr auto shape = matmul2d_descriptor(32, MP, KP, false, BACK);
    matmul2d<shape, execution_simdgroup> op;
    using W = tensor<device half, extents<int, BACK ? KP : MP, BACK ? MP : KP>, tensor_inline>;
    W w(reinterpret_cast<device half*>(weights), extents<int, BACK ? KP : MP, BACK ? MP : KP>());
    auto x = op.template get_left_input_cooperative_tensor<half, half, half, int, linear>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < KP; i++)
        x[i] = i < K ? v[i] : half(0);
    auto y = op.template get_destination_cooperative_tensor<typename orr_rows_bare<decltype(x)>::type, W, half, int, linear>();
    op.run(x, w, y);
    #pragma clang loop unroll(full)
    for (int i = 0; i < M; i++)
        (*r)[i] = y[i];
}
)");
        __intrinsic_asm "orr_net_rows<$3, $4, $5>($0, $1, $2)";
    }
}

// A layer's outputs before their max(x, 0).
void row_forward<let M : int, let K : int>(uint64_t weights, bool together, half v[K], out half r[M])
{
    let wide = net_pad(M);
    half* bias = (half*)weights + net_pad(K) * wide;
    if (together)
    {
        metal_rows<M, K>(weights, v, r, M, K, false);
        [ForceUnroll]
        for (int i = 0; i < M; i++)
            r[i] += bias[i];
        return;
    }
    half4* w = (half4*)weights;
    for (int i = 0; i < M / 4; i++)
    {
        float4 s = float4(((half4*)bias)[i]);
        for (int k = 0; k < K; k++)
            s += float4(w[k * (wide / 4) + i]) * float(v[k]);
        for (int j = 0; j < 4; j++)
            r[4 * i + j] = half(s[j]);
    }
}

// The slopes of a layer's inputs from those of its outputs.
void row_backward<let M : int, let K : int>(uint64_t weights, bool together, half d[M], out half r[K])
{
    if (together)
    {
        metal_rows<K, M>(weights, d, r, K, M, true);
        return;
    }
    half4* w = (half4*)weights;
    for (int k = 0; k < K; k++)
    {
        float s = 0.0;
        for (int i = 0; i < M / 4; i++)
            s += dot(float4(w[k * (net_pad(M) / 4) + i]), float4(d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]));
        r[k] = half(s);
    }
}

void keep_inputs<let K : int>(NetLearnGpu n, int l, uint row, half v[K])
{
    let wide = net_pad(K) + 1;
    half* to = (half*)(n.rows + n.inputs[l >> 2][l & 3]) + row * uint(wide);
    [ForceUnroll]
    for (int k = 0; k < K; k++)
        to[k] = v[k];
    for (int k = K; k < wide - 1; k++)
        to[k] = half(0.0);
    // The bias's input.
    to[wide - 1] = half(1.0);
}

void keep_slopes<let M : int>(NetLearnGpu n, int l, uint row, half d[M], float scale)
{
    float* to = (float*)(n.rows + n.outputs[l >> 2][l & 3]) + row * uint(net_pad(M));
    [ForceUnroll]
    for (int k = 0; k < M; k++)
        to[k] = float(d[k]) * scale;
    for (int k = M; k < net_pad(M); k++)
        to[k] = 0.0;
}

[ForceInline]
float row_learn<let I : int, let H : int, let L : int, let O : int, F : INetLoss<O>>(NetLearnGpu n, half x[I], F loss, constexpr bool inputs, out float dx[I])
{
    bool together = H >= 32 && H % 16 == 0 && metal_together(n.weights);
    uint row;
    InterlockedAdd(*n.taken, 1u, row);
    bool kept = row < n.capacity;
    half a[L][H];
    row_forward<H, I>(n.weights + n.matrices[0].x, together, x, a[0]);
    [ForceUnroll]
    for (int l = 1; l < L; l++)
    {
        [ForceUnroll]
        for (int k = 0; k < H; k++)
            a[l - 1][k] = max(a[l - 1][k], half(0.0));
        row_forward<H, H>(n.weights + n.matrices[l >> 2][l & 3], together, a[l - 1], a[l]);
    }
    [ForceUnroll]
    for (int k = 0; k < H; k++)
        a[L - 1][k] = max(a[L - 1][k], half(0.0));
    half o[O];
    row_forward<O, H>(n.weights + n.matrices[L >> 2][L & 3], together, a[L - 1], o);
    float y[O];
    float dy[O];
    [ForceUnroll]
    for (int k = 0; k < O; k++)
        y[k] = float(o[k]);
    float sum = loss.slopes(y, dy);
    // Slopes span more than half floats do, and the layers only scale them, so they go back as shares
    // of the largest.
    float scale = 0.0;
    [ForceUnroll]
    for (int k = 0; k < O; k++)
        scale = max(scale, abs(dy[k]));
    half e[O];
    [ForceUnroll]
    for (int k = 0; k < O; k++)
        e[k] = scale > 0.0 ? half(dy[k] / scale) : half(0.0);
    if (kept)
    {
        keep_inputs<I>(n, 0, row, x);
        [ForceUnroll]
        for (int l = 0; l < L; l++)
            keep_inputs<H>(n, l + 1, row, a[l]);
        keep_slopes<O>(n, L, row, e, scale);
    }
    half d[H];
    row_backward<O, H>(n.weights + n.matrices[L >> 2][L & 3], together, e, d);
    [ForceUnroll]
    for (int i = 0; i < L; i++)
    {
        int l = L - 1 - i;
        [ForceUnroll]
        for (int k = 0; k < H; k++)
            d[k] = a[l][k] > half(0.0) ? d[k] : half(0.0);
        if (kept)
            keep_slopes<H>(n, l, row, d, scale);
        if (l > 0)
        {
            half b[H];
            row_backward<H, H>(n.weights + n.matrices[l >> 2][l & 3], together, d, b);
            d = b;
        }
    }
    half g[I] = {};
    if (inputs)
        row_backward<H, I>(n.weights + n.matrices[0].x, together, d, g);
    [ForceUnroll]
    for (int k = 0; k < I; k++)
        dx[k] = float(g[k]) * scale;
    return sum;
}

[ForceInline]
float learn<let I : int, let H : int, let L : int, let O : int, F : INetLoss<O>>(NetLearnGpu* net, half x[I], F loss, constexpr bool inputs, out float dx[I])
{
    NetLearnGpu n = *net;
    __target_switch
    {
    case metal:
        return row_learn<I, H, L, O, F>(n, x, loss, inputs, dx);
    default:
        if (COOPERATIVE_VECTORS)
            return vector_learn<I, H, L, O, F>(n, x, loss, inputs, dx);
        else
            return plain_learn<I, H, L, O, F>(n, x, loss, dx);
    }
}

/// Teaches network `net` one sample: its inputs `x` and what `loss` makes of its outputs. Returns
/// the loss. The sizes are those `net_eval` takes. Lanes that don't call add nothing, but on Metal
/// the others of their SIMD-group fall back to plain math, as with `net_eval`.
[ForceInline]
public float net_learn<let I : int, let H : int, let L : int, let O : int, F : INetLoss<O>>(NetLearnGpu* net, half x[I], F loss)
{
    float dx[I];
    return learn<I, H, L, O, F>(net, x, loss, false, dx);
}

/// `net_learn` that also gives the loss's derivative by each input, to train what they came from.
[ForceInline]
public float net_learn_inputs<let I : int, let H : int, let L : int, let O : int, F : INetLoss<O>>(NetLearnGpu* net, half x[I], F loss, out float dx[I])
{
    return learn<I, H, L, O, F>(net, x, loss, true, dx);
}
