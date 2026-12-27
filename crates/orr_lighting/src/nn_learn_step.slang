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
    // `settle`'s layer: from `NetGpu::plain` to Metal's padded matrix and bias.
    half4* plain;
    half* matrix;
    half* bias;
    uint count;
    uint step;                   // from 1
    float rate;
    uint width;                  // inputs
    uint height;                 // outputs
    float keep;                  // the share of the means that a step keeps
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
    if (n.fixed != 0)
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
    root.mean_weights[i] = half(mean);
}

// Copies one layer from plain math's weights to those of Metal's matrix multiply.
[shader("compute")]
[numthreads(8, 8, 1)]
void settle(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x, o = id.y;
    if (i > root.width || o >= root.height)
        return;
    half w = root.plain[o / 4 * (root.width + 1) + i][o & 3];
    if (i == root.width)
        root.bias[o] = w;
    else
        root.matrix[i * ((root.height + 15) / 16 * 16) + o] = w;
}
