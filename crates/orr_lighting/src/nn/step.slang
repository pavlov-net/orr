// `learn.slang`'s step on the slopes that kernels added up.
module step;

#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.features;
import orr_lighting.nn.learn;

struct Root
{
    NetLearnGpu* learner;
    // The step's samples, of which none leaves the network as it is, and the steps before it that had
    // any.
    uint2* batch;
    // `publish`'s layer in `NetGpu::plain` and in Metal's padded matrix and bias.
    half4* plain;
    half* matrix;
    half* bias;
    // The layer that `row_gradient` and `publish` run on, and its inputs and outputs.
    uint layer;
    uint width;
    uint height;
    float rate;
    float keep;                  // the share of the means that a step keeps
    float keep_squares;          // the share of the slopes' mean squares that a step keeps
}
ORR_ROOT_INLINE(Root);

// A step of Adam on every weight, a float `masters` of its own each. Clears the sums.
[shader("compute")]
[numthreads(64, 1, 1)]
void learn_step(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    NetLearnGpu n = *root.learner;
    uint2 batch = *root.batch;
    if (i >= n.count || batch.x == 0)
        return;
    float t = float(batch.y + 1);
    float g;
    if (n.gradients != nullptr)
    {
        g = 0.0;
        for (uint c = 0; c < n.chunks; c++)
            g += n.gradients[c * n.count + i];
        g *= n.share;
        if (i == 0)
            *n.taken = 0;
    }
    else if (!COOPERATIVE_VECTOR_TRAINING)
    {
        int* s = (int*)n.slopes;
        g = float(s[i]) / FIXED;
        s[i] = 0;
    }
    else
    {
        half* s = (half*)n.slopes;
        g = float(s[i]) / HALVES;
        s[i] = half(0.0);
    }
    float p = n.masters[i];
    // A sum past FP16's range teaches nothing.
    if (abs(g) < 1e4)
    {
        float m = lerp(g, n.moments[2 * i], NET_KEEP_SLOPES);
        float v = lerp(g * g, n.moments[2 * i + 1], root.keep_squares);
        n.moments[2 * i] = m;
        n.moments[2 * i + 1] = v;
        p -= net_rate(root.rate, t) * m / (sqrt(v) + 1e-8);
        n.masters[i] = p;
        ((half*)n.weights)[i] = half(p);
    }
    // Early steps move far, so the mean forgets the first ones faster.
    float mean = lerp(p, n.means[i], min(root.keep, t / (t + 9.0)));
    n.means[i] = mean;
    if (n.mean_weights != nullptr)
        n.mean_weights[i] = half(mean);
}

void metal_gradient(half* inputs, float* slopes, float* gradients, int width, int height, int count, int k, int r)
{
    __target_switch
    {
    case metal:
        __requirePrelude(R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
// The tile at column `r`, row `k` of gradients = inputs^T x slopes.
inline void orr_row_gradient(device half* inputs, device float* slopes, device float* gradients, int width, int height, int count, int k, int r)
{
    using namespace metal;
    using namespace mpp::tensor_ops;
    using E = dextents<int, 2>;
    constexpr auto shape = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), true, false);
    matmul2d<shape, execution_simdgroup> op;
    auto a = tensor<device half, E, tensor_inline>(inputs, E(width, count)).slice(k, 0);
    auto d = tensor<device float, E, tensor_inline>(slopes, E(height, count)).slice(r, 0);
    auto g = tensor<device float, E, tensor_inline>(gradients, E(height, width)).slice(r, k);
    op.run(a, d, g);
}
)");
        __intrinsic_asm "orr_row_gradient($0, $1, $2, $3, $4, $5, $6, $7)";
    default:
        return;
    }
}

/// Weights of an input, and of an output, that one threadgroup of `row_gradient` takes.
[Host] public static const uint GRADIENT_TILE = 32;

// Sums the products of a layer's inputs and slopes over the samples of chunk `group.z`. Both are
// padded, and the bias is the input past them, always 1.
[shader("compute")]
[numthreads(GRADIENT_TILE, 1, 1)]
void row_gradient(uint3 group: SV_GroupID, uint3 id: SV_GroupThreadID)
{
    NetLearnGpu n = *root.learner;
    uint k = group.x * GRADIENT_TILE, r = group.y * GRADIENT_TILE;
    uint from = group.z * n.chunk;
    uint have = min(*n.taken, n.capacity);
    uint l = root.layer;
    uint height = uint(net_pad(int(root.height)));
    uint wide = uint(net_pad(int(root.width))) + 1;
    float* to = n.gradients + group.z * n.count + n.matrices[l] / 2;
    if (from >= have)
    {
        for (uint c = r; c < min(r + GRADIENT_TILE, height); c++)
            if (k + id.x < wide)
                to[(k + id.x) * height + c] = 0.0;
        return;
    }
    half* a = (half*)(n.rows + n.inputs[l]) + from * wide;
    float* d = (float*)(n.rows + n.outputs[l]) + from * height;
    metal_gradient(a, d, to, int(wide), int(height), int(min(n.chunk, have - from)), int(k), int(r));
}

// Copies one layer's means to both places that `net_eval` reads on Metal.
[shader("compute")]
[numthreads(8, 8, 1)]
void publish(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x, o = id.y;
    uint inputs = uint(net_pad(int(root.width)));
    uint outputs = uint(net_pad(int(root.height)));
    if (i > root.width || o >= root.height)
        return;
    NetLearnGpu n = *root.learner;
    half w = half(n.means[n.matrices[root.layer] / 2 + (i == root.width ? inputs : i) * outputs + o]);
    root.plain[o / 4 * (root.width + 1) + i][o & 3] = w;
    if (i == root.width)
        root.bias[o] = w;
    else
        root.matrix[i * outputs + o] = w;
}
