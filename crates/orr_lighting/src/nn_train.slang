// Fits a network of `nn.slang` to batches of samples, in float math that runs on every device.
// A batch lies in rows of `count` samples, one row per number. Per step `forward` and `backward`
// run once a layer, `loss` between them, and `step` runs a thread per weight, which sums its
// derivative over the batch and takes an Adam step. No atomics, so the same samples give the same
// network again.
//
// Each of these sums is a matrix product, which Metal's matrix unit takes: there `matrix_forward`,
// `matrix_backward` and `matrix_gradient` find them, each SIMD-group a tile of MATRIX_TILE squared.
module nn_train;

#include "orr_root.h"
import orr_shaders.abi;
import orr_lighting.nn;

/// What `loss` measures, over the outputs `y` and their targets `t`.
[Host] public static const uint LOSS_SQUARES = 0;    ///< the sum of $(y - t)^2$
/// the cross entropy of softmax(y) against `t`, whose sum is 1: fits a choice among the outputs
[Host] public static const uint LOSS_CHOICE = 1;
/// the sum of $((y - t) / (|y| + 0.01))^2$ with the divisor held: noisy `t` >= 0 of a high range
/// fits its mean
[Host] public static const uint LOSS_RELATIVE = 2;

struct Root
{
    // The layer's weights: per output, one per input and then the bias.
    float* weights;
    float* moments;
    // Rows of what the layer takes, the last all 1, and of what it gives.
    float* inputs;
    float* outputs;
    // Rows of the loss's derivative by what the layer takes and gives, before its max(x, 0).
    float* input_slopes;
    float* slopes;
    float* targets;
    // A weight per sample, or null.
    float* sample_weights;
    float* losses;
    // The network `pack` writes the layer to, from `block` of its `plain` on.
    NetGpu* net;
    uint count;
    uint width;                  // inputs without the bias's
    uint height;                 // outputs
    uint last;                   // whether no max(x, 0) follows
    uint loss;                   // LOSS_*
    uint step;                   // from 1
    float rate;
    uint block;
    // Where `matrix_gradient` leaves the layer's derivatives over each `chunk` samples, or null.
    float* gradients;
    uint chunk;
    uint chunks;
}
ORR_ROOT_INLINE(Root);

[shader("compute")]
[numthreads(32, 1, 1)]
void forward(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x, r = id.y, n = root.count;
    if (i >= n || r >= root.height)
        return;
    float* w = root.weights + r * (root.width + 1);
    float s = w[root.width];
    for (uint k = 0; k < root.width; k++)
        s += w[k] * root.inputs[k * n + i];
    root.outputs[r * n + i] = root.last != 0 ? s : max(s, 0.0);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void loss(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x, n = root.count;
    if (i >= n)
        return;
    float weight = root.sample_weights != nullptr ? root.sample_weights[i] : 1.0;
    float scale = weight / float(n);
    float sum = 0.0;
    float top = -1e30;
    float all = 0.0;
    if (root.loss == LOSS_CHOICE)
    {
        for (uint r = 0; r < root.height; r++)
            top = max(top, root.outputs[r * n + i]);
        for (uint r = 0; r < root.height; r++)
            all += exp(root.outputs[r * n + i] - top);
    }
    for (uint r = 0; r < root.height; r++)
    {
        float y = root.outputs[r * n + i], t = root.targets[r * n + i];
        float slope;
        if (root.loss == LOSS_CHOICE)
        {
            float p = exp(y - top) / all;
            slope = p - t;
            sum += t > 0.0 ? -t * (y - top - log(all)) : 0.0;
        }
        else
        {
            float d = root.loss == LOSS_RELATIVE ? 1.0 / (abs(y) + 0.01) : 1.0;
            float e = (y - t) * d;
            slope = 2.0 * e * d;
            sum += e * e;
        }
        root.slopes[r * n + i] = slope * scale;
    }
    root.losses[i] = sum * weight;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void backward(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x, k = id.y, n = root.count;
    if (i >= n)
        return;
    float s = 0.0;
    if (root.inputs[k * n + i] > 0.0)
    {
        for (uint r = 0; r < root.height; r++)
            s += root.weights[r * (root.width + 1) + k] * root.slopes[r * n + i];
    }
    root.input_slopes[k * n + i] = s;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void step(uint3 id: SV_DispatchThreadID)
{
    uint p = id.x, n = root.count, wide = root.width + 1;
    if (p >= wide * root.height)
        return;
    float g = 0.0;
    if (root.gradients != nullptr)
    {
        for (uint c = 0; c < root.chunks; c++)
            g += root.gradients[c * wide * root.height + p];
    }
    else
    {
        float* a = root.inputs + (p % wide) * n;
        float* d = root.slopes + (p / wide) * n;
        for (uint i = 0; i < n; i++)
            g += a[i] * d[i];
    }
    float m = lerp(g, root.moments[2 * p], 0.9);
    float v = lerp(g * g, root.moments[2 * p + 1], 0.999);
    root.moments[2 * p] = m;
    root.moments[2 * p + 1] = v;
    float t = float(root.step);
    float scale = sqrt(1.0 - pow(0.999, t)) / (1.0 - pow(0.9, t));
    root.weights[p] -= root.rate * scale * m / (sqrt(v) + 1e-10);
}

/// Rows, and samples or columns, that one threadgroup of the `matrix_` kernels takes.
[Host] public static const uint MATRIX_TILE = 32;

static const String MATRIX_PRELUDE = R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using orr_train_extents = metal::dextents<int, 2>;
using orr_train_matrix = metal::tensor<device float, orr_train_extents, metal::tensor_inline>;
template <typename T> struct orr_train_bare { using type = T; };
template <typename T> struct orr_train_bare<thread T> { using type = T; };
// The tile at column `i`, row `r` of outputs = max(weights x inputs, floor).
inline void orr_train_forward(device float* weights, device float* inputs, device float* outputs, int width, int height, int count, int i, int r, float floor)
{
    using namespace metal;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent));
    matmul2d<shape, execution_simdgroup> op;
    auto w = orr_train_matrix(weights, orr_train_extents(width, height)).slice(0, r);
    auto x = orr_train_matrix(inputs, orr_train_extents(count, width)).slice(i, 0);
    auto y = orr_train_matrix(outputs, orr_train_extents(count, height)).slice(i, r);
    auto c = op.template get_destination_cooperative_tensor<typename orr_train_bare<decltype(w)>::type, typename orr_train_bare<decltype(x)>::type, float>();
    op.run(w, x, c);
    #pragma clang loop unroll(full)
    for (ushort k = 0; k < c.get_capacity(); k++)
        if (c.is_valid_element(k))
            c[k] = max(c[k], floor);
    c.store(y);
}
// The tile at column `i`, row `k` of input_slopes = weights^T x slopes, 0 where the input is.
inline void orr_train_backward(device float* weights, device float* slopes, device float* inputs, device float* input_slopes, int width, int height, int count, int i, int k)
{
    using namespace metal;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), true, false);
    matmul2d<shape, execution_simdgroup> op;
    auto w = orr_train_matrix(weights, orr_train_extents(width, height)).slice(k, 0);
    auto s = orr_train_matrix(slopes, orr_train_extents(count, height)).slice(i, 0);
    auto x = orr_train_matrix(inputs, orr_train_extents(count, width - 1)).slice(i, k);
    auto y = orr_train_matrix(input_slopes, orr_train_extents(count, width - 1)).slice(i, k);
    using W = typename orr_train_bare<decltype(w)>::type;
    using S = typename orr_train_bare<decltype(s)>::type;
    auto c = op.template get_destination_cooperative_tensor<W, S, float>();
    auto on = op.template get_destination_cooperative_tensor<W, S, float>();
    op.run(w, s, c);
    on.load(x);
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < c.get_capacity(); j++)
        if (c.is_valid_element(j))
            c[j] = on[j] > 0 ? c[j] : 0;
    c.store(y);
}
// The tile at column `k`, row `r` of gradients = slopes x inputs^T over `chunk` samples from `from`.
inline void orr_train_gradient(device float* slopes, device float* inputs, device float* gradients, int width, int height, int count, int from, int chunk, int k, int r)
{
    using namespace metal;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, true);
    matmul2d<shape, execution_simdgroup> op;
    array<int, 2> rows = {1, count};
    int n = min(chunk, count - from);
    auto s = orr_train_matrix(slopes + from, orr_train_extents(n, height), rows).slice(0, r);
    auto x = orr_train_matrix(inputs + from, orr_train_extents(n, width), rows).slice(0, k);
    auto g = orr_train_matrix(gradients, orr_train_extents(width, height)).slice(k, r);
    op.run(s, x, g);
}
)";

void metal_forward(float* weights, float* inputs, float* outputs, int width, int height, int count, int i, int r, float least)
{
    __target_switch
    {
    case metal:
        __requirePrelude(MATRIX_PRELUDE);
        __intrinsic_asm "orr_train_forward($0, $1, $2, $3, $4, $5, $6, $7, $8)";
    default:
        return;
    }
}

void metal_backward(float* weights, float* slopes, float* inputs, float* input_slopes, int width, int height, int count, int i, int k)
{
    __target_switch
    {
    case metal:
        __requirePrelude(MATRIX_PRELUDE);
        __intrinsic_asm "orr_train_backward($0, $1, $2, $3, $4, $5, $6, $7, $8)";
    default:
        return;
    }
}

void metal_gradient(float* slopes, float* inputs, float* gradients, int width, int height, int count, int from, int chunk, int k, int r)
{
    __target_switch
    {
    case metal:
        __requirePrelude(MATRIX_PRELUDE);
        __intrinsic_asm "orr_train_gradient($0, $1, $2, $3, $4, $5, $6, $7, $8, $9)";
    default:
        return;
    }
}

[shader("compute")]
[numthreads(MATRIX_TILE, 1, 1)]
void matrix_forward(uint3 group: SV_GroupID)
{
    int2 at = int2(group.xy * MATRIX_TILE);
    metal_forward(root.weights, root.inputs, root.outputs, int(root.width + 1), int(root.height), int(root.count), at.x, at.y, root.last != 0 ? -3.4e38 : 0.0);
}

[shader("compute")]
[numthreads(MATRIX_TILE, 1, 1)]
void matrix_backward(uint3 group: SV_GroupID)
{
    int2 at = int2(group.xy * MATRIX_TILE);
    metal_backward(root.weights, root.slopes, root.inputs, root.input_slopes, int(root.width + 1), int(root.height), int(root.count), at.x, at.y);
}

[shader("compute")]
[numthreads(MATRIX_TILE, 1, 1)]
void matrix_gradient(uint3 group: SV_GroupID)
{
    int2 at = int2(group.xy * MATRIX_TILE);
    uint wide = root.width + 1;
    metal_gradient(root.slopes, root.inputs, root.gradients + group.z * wide * root.height, int(wide), int(root.height), int(root.count), int(group.z * root.chunk), int(root.chunk), at.x, at.y);
}

// Writes the layer into a network that kernels evaluate, for plain math.
[shader("compute")]
[numthreads(32, 1, 1)]
void pack(uint3 id: SV_DispatchThreadID)
{
    uint wide = root.width + 1;
    if (id.x >= wide || id.y >= root.height / 4)
        return;
    float4 v;
    for (uint k = 0; k < 4; k++)
        v[k] = root.weights[(4 * id.y + k) * wide + id.x];
    root.net.plain[root.block + id.y * wide + id.x] = half4(v);
}
