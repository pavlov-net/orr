// Fits a network of `nn.slang` to batches of samples, in float math that runs on every device.
// A batch lies in rows of `count` samples, one row per number. Per step `forward` and `backward`
// run once a layer, `loss` between them, and `step` runs a thread per weight, which sums its
// derivative over the batch and takes an Adam step. No atomics, so the same samples give the same
// network again.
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
}
ORR_ROOT_INLINE(Root);

[shader("compute")]
[numthreads(32, 1, 1)]
void forward(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x, r = id.y, n = root.count;
    if (i >= n)
        return;
    if (r == root.height)
    {
        root.outputs[r * n + i] = 1.0;
        return;
    }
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
    float* a = root.inputs + (p % wide) * n;
    float* d = root.slopes + (p / wide) * n;
    float g = 0.0;
    for (uint i = 0; i < n; i++)
        g += a[i] * d[i];
    float m = lerp(g, root.moments[2 * p], 0.9);
    float v = lerp(g * g, root.moments[2 * p + 1], 0.999);
    root.moments[2 * p] = m;
    root.moments[2 * p + 1] = v;
    float t = float(root.step);
    float scale = sqrt(1.0 - pow(0.999, t)) / (1.0 - pow(0.9, t));
    root.weights[p] -= root.rate * scale * m / (sqrt(v) + 1e-10);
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
