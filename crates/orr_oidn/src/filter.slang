// Filters the noisy color with the weights the network chose. `resample` takes the color to output
// resolution and blends it with the history, `reduce` halves it four times, and `filter` runs
// from the coarsest level to the finest: each filters its color over 3 x 3 pixels and blends that
// with the level below, brought up by a filter over 2 x 2.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.packing;
import orr_oidn.frame;
import orr_oidn.tensor;

ORR_ROOT_INLINE(FrameRoot);

float sigmoid(float x)
{
    return 1.0 / (1.0 + exp(-x));
}

float4 sigmoid(float4 x)
{
    return 1.0 / (1.0 + exp(-x));
}

// The softmax of nine values.
void normalize_weights(inout float4 a, inout float4 b, inout float c)
{
    float4 m = max(a, b);
    float greatest = max(max(max(m.x, m.y), max(m.z, m.w)), c);
    a = exp(a - greatest);
    b = exp(b - greatest);
    c = exp(c - greatest);
    float scale = 1.0 / (dot(a, 1.0) + dot(b, 1.0) + c);
    a *= scale;
    b *= scale;
    c *= scale;
}

float weight(float4 a, float4 b, float c, uint i)
{
    return i < 4 ? a[i] : (i < 8 ? b[i - 4] : c);
}

// The network's 16 features from `16 * part` on.
uint4 features(uint level, uint2 p, uint part)
{
    Buffers* b = root.buffers;
    uint2 extent = b.padded >> level;
    return b.features[level][(part * extent.y + p.y) * extent.x + p.x];
}

// Features of the finest level: 14-17 the new hidden state, 18 the weight of the one before, 19 how
// much of the history to trust at all, 20-28 the filter from input to output, 29 the weight of the
// last output.
[shader("compute")]
[numthreads(8, 8, 1)]
void resample(uint2 p: SV_DispatchThreadID)
{
    Buffers* b = root.buffers;
    if (any(p >= b.output))
        return;
    uint index = p.y * b.output.x + p.x;
    float2 last = feature_values(features(0, p, 0).w).zw;
    uint4 f = features(0, p, 1);
    float4 f16 = feature_values(f.x);
    float4 taps_low = feature_values(f.y);
    float4 taps_high = feature_values(f.z);
    float4 f28 = feature_values(f.w);

    float trust = sigmoid(f16.w) * (root.first != 0 ? 0.0 : b.accumulation);
    float4 hidden = sigmoid(float4(last, f16.xy));
    hidden += sigmoid(f16.z) * trust * (unpack_texel(b.warped_hidden[index]) - hidden);
    b.hidden[index] = pack_texel(hidden);

    float tap_last = f28.x;
    normalize_weights(taps_low, taps_high, tap_last);
    int2 center = int2(floor(input_position(b, root.jitter.xy, p)));
    Texture2D<float4> color = root.color.get<Texture2D<float4>>();
    float3 sum = 0.0;
    [ForceUnroll]
    for (uint i = 0; i < 9; ++i)
    {
        uint2 q = clamped(center + int2(i % 3, i / 3) - 1, b.input);
        sum += clamp(finite(color.Load(int3(q, 0)).rgb), 0.0, HALF_MAX) * weight(taps_low, taps_high, tap_last, i);
    }
    sum += sigmoid(f28.y) * trust * (unpack_texel(b.warped[index]).rgb - sum);
    b.warped[index] = pack_texel(float4(sum, 0.0));
}

groupshared float3 level_sums[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void reduce(uint2 group: SV_GroupID, uint t: SV_GroupIndex)
{
    Buffers* b = root.buffers;
    uint2 at = uint2(t % 8, t / 8);
    uint2 p = group * 8 + at;
    // The finest level ends with the output: past it, its edge repeats.
    float3 sum = 0.0;
    [ForceUnroll]
    for (uint i = 0; i < 4; ++i)
    {
        uint2 q = clamped(int2(p * 2 + uint2(i & 1, i >> 1)), b.output);
        sum += unpack_texel(b.warped[q.y * b.output.x + q.x]).rgb;
    }
    for (uint level = 0; level < 4; ++level)
    {
        if (all((at & ((1u << level) - 1)) == 0))
        {
            if (level > 0)
            {
                uint step = 1u << (level - 1);
                sum = level_sums[t] + level_sums[t + step] + level_sums[t + 8 * step] + level_sums[t + 9 * step];
            }
            uint2 texel = pack_texel(float4(sum * 0.25, 0.0));
            uint2 q = p >> level;
            uint2 extent = b.padded >> (level + 1);
            if (all(q < extent))
                b.color[level][q.y * extent.x + q.x] = texel;
            sum = unpack_texel(texel).rgb;
        }
        GroupMemoryBarrierWithGroupSync();
        level_sums[t] = sum;
        GroupMemoryBarrierWithGroupSync();
    }
}

float3 level_color(uint level, uint2 p)
{
    Buffers* b = root.buffers;
    if (level == 0)
        return unpack_texel(b.warped[p.y * b.output.x + p.x]).rgb;
    return unpack_texel(b.color[level - 1][p.y * (b.padded.x >> level) + p.x]).rgb;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void filter(uint2 p: SV_DispatchThreadID)
{
    Buffers* b = root.buffers;
    uint level = root.level;
    uint2 extent = level == 0 ? b.output : b.padded >> level;
    if (any(p >= extent))
        return;
    uint4 f = features(level, p, 0);
    float4 taps_low = feature_values(f.x);
    float4 taps_high = feature_values(f.y);
    float4 f8 = feature_values(f.z);
    float tap_last = f8.x;
    normalize_weights(taps_low, taps_high, tap_last);
    float3 color = 0.0;
    [ForceUnroll]
    for (uint i = 0; i < 9; ++i)
        color += level_color(level, clamped(int2(p) + int2(i % 3, i / 3) - 1, extent)) * weight(taps_low, taps_high, tap_last, i);

    if (level < 4)
    {
        float2 f12 = feature_values(f.w).xy;
        float4 taps = float4(f8.yzw, f12.x);
        taps = exp(taps - max(max(taps.x, taps.y), max(taps.z, taps.w)));
        taps /= dot(taps, 1.0);
        uint2 below = b.padded >> (level + 1);
        int2 corner = (int2(p) - 1) >> 1;
        float3 coarse = 0.0;
        [ForceUnroll]
        for (uint i = 0; i < 4; ++i)
        {
            uint2 q = clamped(corner + int2(i & 1, i >> 1), below);
            coarse += unpack_texel(b.filtered[level][q.y * below.x + q.x]).rgb * taps[i];
        }
        color += sigmoid(f12.y) * (coarse - color);
    }

    uint2 texel = pack_texel(float4(color, 0.0));
    uint index = p.y * extent.x + p.x;
    if (level != 0)
    {
        b.filtered[level - 1][index] = texel;
        return;
    }
    b.history[index] = texel;
    color = max(color, 0.0);
    if (root.transparency.index != IMAGE_NONE)
    {
        // It is at input resolution, and jittered with it.
        Texture2D<float4> front = root.transparency.get<Texture2D<float4>>();
        float2 at = input_position(b, root.jitter.xy, p) - 0.5;
        float2 corner = floor(at);
        float2 w = at - corner;
        float4 over = 0.0;
        [ForceUnroll]
        for (uint i = 0; i < 4; ++i)
        {
            float2 o = float2(i & 1, i >> 1);
            float2 share = lerp(1.0 - w, w, o);
            over += front.Load(int3(clamped(int2(corner + o), b.input), 0)) * (share.x * share.y);
        }
        color = over.rgb + color * (1.0 - over.a);
    }
    root.target.store(p, float4(quantize_half(color, 0.5), 1.0));
}
