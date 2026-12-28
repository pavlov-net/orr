// `nn_learn.slang`'s step on the slopes that kernels added up.
module nn_learn_step;

#include "orr_root.h"
import orr_shaders.abi;
import orr_lighting.nn_learn;

struct Root
{
    NetLearnGpu* learner;
    half* weights;
    float* masters;
    float* moments;
    // The weights' running means, and the copy of them in the order of `weights`.
    float* means;
    half* mean_weights;
    // `publish`'s layer in `NetGpu::plain` and in Metal's padded matrix and bias, or `unpack`'s, whose
    // matrix goes output by output.
    half4* plain;
    half* matrix;
    half* bias;
    uint count;
    uint step;                   // from 1
    float rate;
    uint width;                  // inputs
    uint height;                 // outputs
    float keep;                  // the share of the means that a step keeps
    // Where `row_gradient` leaves the weights' slopes over each `chunk` samples, or null.
    float* gradients;
    uint chunk;
    uint chunks;
    uint layer;
    uint reserved0;
    uint reserved1;
    uint reserved2;
}
ORR_ROOT_INLINE(Root);

// A step of Adam on every weight, a float `masters` of its own each. Clears the sums.
[shader("compute")]
[numthreads(64, 1, 1)]
void learn_step(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= root.count)
        return;
    NetLearnGpu n = *root.learner;
    float g;
    if (root.gradients != nullptr)
    {
        g = 0.0;
        for (uint c = 0; c < root.chunks; c++)
            g += root.gradients[c * root.count + i];
        g *= n.share;
        if (i == 0)
            *n.taken = 0;
    }
    else if (n.fixed != 0)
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
    float p = root.masters[i];
    // A sum past FP16's range teaches nothing.
    if (abs(g) < 1e4)
    {
        float m = lerp(g, root.moments[2 * i], 0.9);
        float v = lerp(g * g, root.moments[2 * i + 1], 0.999);
        root.moments[2 * i] = m;
        root.moments[2 * i + 1] = v;
        float t = float(root.step);
        float scale = sqrt(1.0 - pow(0.999, t)) / (1.0 - pow(0.9, t));
        p -= root.rate * scale * m / (sqrt(v) + 1e-8);
        root.masters[i] = p;
        root.weights[i] = half(p);
    }
    // Early steps move far, so the mean forgets the first ones faster.
    float mean = lerp(p, root.means[i], min(root.keep, float(root.step) / (float(root.step) + 9.0)));
    root.means[i] = mean;
    if (root.mean_weights != nullptr)
        root.mean_weights[i] = half(mean);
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

// Sums the products of a layer's inputs and slopes over the samples of chunk `group.z`. `width` and
// `height` are the padded sizes, and the bias is the input past them, always 1.
[shader("compute")]
[numthreads(GRADIENT_TILE, 1, 1)]
void row_gradient(uint3 group: SV_GroupID, uint3 id: SV_GroupThreadID)
{
    NetLearnGpu n = *root.learner;
    uint k = group.x * GRADIENT_TILE, r = group.y * GRADIENT_TILE;
    uint from = group.z * root.chunk;
    uint have = min(*n.taken, n.capacity);
    uint l = root.layer;
    uint wide = root.width + 1;
    float* to = root.gradients + group.z * root.count + (n.matrices[l >> 2][l & 3] / 2);
    if (from >= have)
    {
        for (uint c = r; c < min(r + GRADIENT_TILE, root.height); c++)
            if (k + id.x < wide)
                to[(k + id.x) * root.height + c] = 0.0;
        return;
    }
    half* a = (half*)(n.rows + n.inputs[l >> 2][l & 3]) + from * wide;
    float* d = (float*)(n.rows + n.outputs[l >> 2][l & 3]) + from * root.height;
    metal_gradient(a, d, to, int(wide), int(root.height), int(min(root.chunk, have - from)), int(k), int(r));
}

// Copies one layer's means to both places that `net_eval` reads on Metal.
[shader("compute")]
[numthreads(8, 8, 1)]
void publish(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x, o = id.y;
    uint inputs = (root.width + 15) / 16 * 16;
    uint outputs = (root.height + 15) / 16 * 16;
    if (i > root.width || o >= root.height)
        return;
    half w = half(root.means[(i == root.width ? inputs : i) * outputs + o]);
    root.plain[o / 4 * (root.width + 1) + i][o & 3] = w;
    if (i == root.width)
        root.bias[o] = w;
    else
        root.matrix[i * outputs + o] = w;
}

// Copies one layer's means from where a cooperative vector matrix was converted to rows to where plain
// math reads them.
[shader("compute")]
[numthreads(8, 8, 1)]
void unpack(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x, o = id.y;
    if (i > root.width || o >= root.height)
        return;
    root.plain[o / 4 * (root.width + 1) + i][o & 3] = i == root.width ? root.bias[o] : root.matrix[o * root.width + i];
}
