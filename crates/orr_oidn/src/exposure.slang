// The exposure that shows the frame to the network at middle gray: from the geometric mean of the
// color's luminance over bins of up to 16 x 16 pixels. It follows a darker frame at once, because
// the network loses detail in a frame shown too dark, and a brighter one slowly.
#include "orr_root.h"
import orr_color.luminance;
import orr_shaders.abi;
import orr_oidn.frame;

ORR_ROOT_INLINE(FrameRoot);

static const float DARKEST = 1e-8;
static const float MIDDLE_GRAY = 0.18;
// The share of a brighter frame's own exposure.
static const float BLEND = 0.05;

groupshared float group_sum[64];
groupshared float2 group_mean[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void bins(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    Buffers* b = root.buffers;
    uint2 from = group.xy * b.input / b.bin_count;
    uint2 size = (group.xy + 1) * b.input / b.bin_count - from;
    Texture2D<float4> color = root.color.get<Texture2D<float4>>();
    float sum = 0.0;
    for (uint i = t; i < size.x * size.y; i += 64)
    {
        float3 c = clamp(finite(color.Load(int3(from + uint2(i % size.x, i / size.x), 0)).rgb), 0.0, FLOAT_MAX);
        sum += luminance_rec2020(c);
    }
    group_sum[t] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0)
        return;
    float total = 0.0;
    for (uint i = 0; i < 64; ++i)
        total += group_sum[i];
    float mean = total / float(size.x * size.y);
    b.bins[group.y * b.bin_count.x + group.x] = mean > DARKEST ? float2(log2(mean), 1.0) : 0.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void adapt(uint t: SV_GroupThreadID)
{
    Buffers* b = root.buffers;
    float2 sum = 0.0;
    for (uint i = t; i < b.bin_count.x * b.bin_count.y; i += 64)
        sum += b.bins[i];
    group_mean[t] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0)
        return;
    sum = 0.0;
    for (uint i = 0; i < 64; ++i)
        sum += group_mean[i];

    float previous = *b.exposure;
    float exposure = sum.y > 0.0 ? MIDDLE_GRAY * exp2(-sum.x / sum.y) : 0.0;
    // A black frame, or one too bright to have a mean, keeps the last exposure.
    if (!(exposure > 0.0 && exposure < FLOAT_MAX))
        exposure = root.first != 0 ? 1.0 : previous;
    if (root.first == 0)
        exposure = max(exposure, 1.0 / (BLEND / exposure + (1.0 - BLEND) / previous));
    *b.exposure = exposure;
    *b.frame = root;
}
