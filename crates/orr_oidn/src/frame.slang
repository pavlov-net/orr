// What the passes around the network read and write, and the math they share.
module frame;

import orr_shaders.abi;
import orr_shaders.math;

// A denoiser's memory and the model's values, the same in every frame.
public struct Buffers
{
    // What color is multiplied by before the network reads it.
    float* exposure;
    // Mean log2 luminance of each bin and 1, or 0 and 0 for a black one.
    float2* bins;
    // Half floats by input pixel: motion in input pixels, how valid the history there is and the
    // depth's slope.
    uint2* guide;
    // Images at output resolution: the last output, the network's memory of it, and both where
    // the frame's motion takes them. The filter's finest level takes the place of `warped`.
    uint2* history;
    uint2* hidden;
    uint2* warped;
    uint2* warped_hidden;
    // The network's input.
    uint4* activations;
    // The one in `EmbedRoot`.
    FrameRoot* frame;
    // By level, finest first.
    uint4* features[5];
    // The levels under the finest, at half its resolution and so on: what the filter reads, and
    // what it puts out.
    uint2* color[4];
    uint2* filtered[4];
    uint2 input;
    uint2 output;
    // The output with what the network needs beyond it.
    uint2 padded;
    uint2 bin_count;
    float accumulation;
    float disocclusion;
    // The input's size over the output's.
    float2 downscale;
}

public struct FrameRoot
{
    Buffers* buffers;
    // Linear depth, the nearest of each pixel's neighborhood.
    float* depth;
    float* previous_depth;
    TextureIndex color;
    TextureIndex device_depth;
    TextureIndex depth_change;
    TextureIndex motion;
    TextureIndex diffuse_albedo;
    TextureIndex specular_albedo;
    TextureIndex normal_roughness;
    // IMAGE_NONE without one.
    TextureIndex transparency;
    WImage2D<float4> target;
    // 1 in a frame without history.
    uint first;
    float near;
    // The level the filter runs on.
    uint level;
    uint64_t _pad;
    // This frame's in xy, the last one's in zw.
    float4 jitter;
}

// The network's channels for an output pixel, and those between the embedding's convolutions, in
// fours.
public static const uint EMBED_INPUTS = 7;
[Host] public static const uint EMBED_MIDDLE = 16;
[Host] public static const uint EMBED_OUTPUTS = 8;

// The weights of the embedding's two convolutions, by four output channels, then input channel. They
// are in the root because devices read a uniform buffer's several times as fast.
public struct EmbedRoot
{
    float4 first[EMBED_MIDDLE * EMBED_INPUTS * 4];
    float4 second[EMBED_OUTPUTS * EMBED_MIDDLE * 4];
    float4 first_bias[EMBED_MIDDLE];
    float4 second_bias[EMBED_OUTPUTS];
    // Where `adapt` puts the frame's root.
    FrameRoot* frame;
    uint64_t _pad;
}

public static const float FLOAT_MAX = 3.40282347e+38;
public static const float HALF_MAX = 65504.0;

public float3 finite(float3 v)
{
    return select(isnan(v), 0.0, v);
}

public float finite(float v)
{
    return isnan(v) ? 0.0 : v;
}

// The transfer function that spreads luminance evenly over what the eye tells apart, which the
// network's colors go through (Open Image Denoise, `core/color.h`).
public float3 perceptual(float3 y)
{
    float3 low = 1.41283765e+03 * y;
    float3 middle = 1.64593172 * pow(max(y, 1e-30), 4.31384981e-01) - 2.94139609e-03;
    float3 high = 1.92653254e-01 * log(y + 6.26026094e-03) + 9.98620152e-01;
    return select(y <= 1.57945760e-06, low, select(y <= 3.22087631e-02, middle, high));
}

// `perceptual(HALF_MAX)`.
public static const float PERCEPTUAL_MAX = 3.13511904;

// A color as the network reads it.
public float3 network_color(float3 color, float exposure)
{
    return perceptual(clamp(finite(color * exposure), 0.0, FLOAT_MAX)) * (1.0 / PERCEPTUAL_MAX);
}

// Unjittered motion at input pixel `p`, in input pixels: 0 in a frame without history.
public float2 pixel_motion(FrameRoot frame, uint2 p)
{
    if (frame.first != 0)
        return 0.0;
    float2 m = frame.motion.get<Texture2D<float2>>().Load(int3(p, 0)) * float2(frame.buffers.input);
    return clamp(select(isnan(m), 0.0, m), -HALF_MAX, HALF_MAX);
}

// Where output pixel `p` lies in the input image, in its pixels.
public float2 input_position(Buffers* b, float2 jitter, uint2 p)
{
    return (float2(p) + 0.5) * b.downscale + jitter;
}

public uint2 clamped(int2 p, uint2 extent)
{
    return uint2(clamp(p, 0, int2(extent) - 1));
}
