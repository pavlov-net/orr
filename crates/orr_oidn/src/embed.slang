// The network's input: moves the history to this frame, gathers each output pixel's 26 channels
// and takes them through two 1x1 convolutions, whose 32 channels of each 2 x 2 pixels become the 128
// of one.
#include "orr_root.h"
import orr_shaders.abi;
import orr_oidn.frame;
import orr_oidn.tensor;

ORR_ROOT(EmbedRoot);

// Channels between the two convolutions, in fours.
[vk::constant_id(0)] const uint MIDDLE = 16;

// The pixels a workgroup takes. With more threads each gets too few registers for the full network.
static const uint WIDTH = 8;
static const uint HEIGHT = 8;
static const uint THREADS = WIDTH * HEIGHT;

groupshared uint codes[THREADS * EMBED_OUTPUTS];

float4 catmull_rom(float t)
{
    return float4(
        t * (-0.5 + t * (1.0 - 0.5 * t)),
        1.0 + t * t * (-2.5 + 1.5 * t),
        t * (0.5 + t * (2.0 - 1.5 * t)),
        t * t * (-0.5 + 0.5 * t));
}

// Two images at `at`, in pixels: Catmull-Rom weights, held within the four nearest pixels, and 0
// outside the image and in a frame without history.
void warp(uint2* first, uint2* second, float2 at, out float4 a, out float4 b)
{
    uint2 extent = root.frame.buffers.output;
    float2 corner = floor(at);
    float4 wx = catmull_rom(at.x - corner.x);
    float4 wy = catmull_rom(at.y - corner.y);
    a = 0.0;
    b = 0.0;
    float4 a_low = FLOAT_MAX;
    float4 a_high = -FLOAT_MAX;
    float4 b_low = FLOAT_MAX;
    float4 b_high = -FLOAT_MAX;
    for (uint y = 0; y < 4; ++y)
    {
        [ForceUnroll]
        for (uint x = 0; x < 4; ++x)
        {
            float2 q = corner + float2(x, y) - 1.0;
            float4 u = 0.0;
            float4 v = 0.0;
            if (root.frame.first == 0 && all(q >= 0.0) && all(q < float2(extent)))
            {
                uint index = uint(q.y) * extent.x + uint(q.x);
                u = unpack_texel(first[index]);
                v = unpack_texel(second[index]);
            }
            float w = wx[x] * wy[y];
            a += u * w;
            b += v * w;
            if ((x == 1 || x == 2) && (y == 1 || y == 2))
            {
                a_low = min(a_low, u);
                a_high = max(a_high, u);
                b_low = min(b_low, v);
                b_high = max(b_high, v);
            }
        }
    }
    a = clamp(a, a_low, a_high);
    b = clamp(b, b_low, b_high);
}

// The network's channels of output pixel `p`, four at a time.
void gather(uint2 p, out float4 x[EMBED_INPUTS])
{
    Buffers* b = root.frame.buffers;
    float2 position = input_position(b, root.frame.jitter.xy, p);
    uint2 source = clamped(int2(floor(position)), b.input);
    int3 texel = int3(source, 0);
    float2 upscale = 1.0 / b.downscale;
    float4 guide = unpack_texel(b.guide[source.y * b.input.x + source.x]);

    // The history moves with the nearest surface around the pixel, and the network sees how fast
    // the pixel's own moves.
    float4 history;
    float4 hidden;
    warp(b.history, b.hidden, float2(p) + guide.xy * upscale, history, hidden);
    uint index = p.y * b.output.x + p.x;
    b.warped[index] = pack_texel(history);
    b.warped_hidden[index] = pack_texel(hidden);
    float speed = length(pixel_motion(*root.frame, source) * upscale);

    float exposure = *b.exposure;
    float3 color = network_color(root.frame.color.get<Texture2D<float4>>().Load(texel).rgb, exposure);
    float3 diffuse = saturate(finite(root.frame.diffuse_albedo.get<Texture2D<float4>>().Load(texel).rgb));
    float3 specular = saturate(finite(root.frame.specular_albedo.get<Texture2D<float4>>().Load(texel).rgb));
    float4 surface = root.frame.normal_roughness.get<Texture2D<float4>>().Load(texel);
    float3 normal = clamp(finite(surface.xyz), -1.0, 1.0) * 0.5 + 0.5;
    float3 before = network_color(history.rgb, exposure);
    x[0] = float4(color, diffuse.r);
    x[1] = float4(diffuse.gb, specular.rg);
    x[2] = float4(specular.b, normal);
    x[3] = float4(saturate(finite(surface.w)), guide.zw, frac(position.x));
    x[4] = float4(frac(position.y), saturate(speed), saturate(speed / 64.0), before.r);
    x[5] = float4(before.gb, hidden.xy);
    x[6] = float4(hidden.zw, 0.0, 0.0);
}

[shader("compute")]
[numthreads(WIDTH, HEIGHT, 1)]
void embed(uint3 group: SV_GroupID, uint t: SV_GroupIndex)
{
    Buffers* b = root.frame.buffers;
    uint2 p = group.xy * uint2(WIDTH, HEIGHT) + uint2(t % WIDTH, t / WIDTH);
    float4 x[EMBED_INPUTS];
    [ForceUnroll]
    for (uint i = 0; i < EMBED_INPUTS; ++i)
        x[i] = 0.0;
    if (all(p < b.output))
        gather(p, x);

    // Unrolled, so that each weight is an operand of its multiply.
    float4 middle[EMBED_MIDDLE];
    [ForceUnroll]
    for (uint o = 0; o < EMBED_MIDDLE; ++o)
    {
        middle[o] = 0.0;
        if (o >= MIDDLE)
            continue;
        float4 sum = root.first_bias[o];
        [ForceUnroll]
        for (uint i = 0; i < EMBED_INPUTS * 4; ++i)
            sum = mad(root.first[o * EMBED_INPUTS * 4 + i], float4(x[i / 4][i % 4]), sum);
        middle[o] = max(sum, 0.0);
    }
    [ForceUnroll]
    for (uint o = 0; o < EMBED_OUTPUTS; ++o)
    {
        float4 sum = root.second_bias[o];
        [ForceUnroll]
        for (uint i = 0; i < EMBED_MIDDLE * 4; ++i)
        {
            if (i < MIDDLE * 4)
                sum = mad(root.second[o * EMBED_MIDDLE * 4 + i], float4(middle[i / 4][i % 4]), sum);
        }
        uint4 code = uint4(clamp(rint(sum), 0.0, 255.0));
        codes[t * EMBED_OUTPUTS + o] = pack_bytes(code);
    }
    GroupMemoryBarrierWithGroupSync();

    // Channel `4 * c + 2 * y + x` is channel `c` of pixel (x, y) of the four.
    for (uint i = t; i < THREADS / 4 * EMBED_OUTPUTS; i += THREADS)
    {
        uint part = i % EMBED_OUTPUTS;
        uint2 quad = uint2(i / EMBED_OUTPUTS % (WIDTH / 2), i / EMBED_OUTPUTS / (WIDTH / 2));
        uint at = (quad.y * WIDTH + quad.x) * 2 * EMBED_OUTPUTS + part;
        uint below = at + WIDTH * EMBED_OUTPUTS;
        uint4 corners = uint4(codes[at], codes[at + EMBED_OUTPUTS], codes[below], codes[below + EMBED_OUTPUTS]);
        uint4 packed;
        [ForceUnroll]
        for (uint c = 0; c < 4; ++c)
        {
            packed[c] = pack_bytes((corners >> (c * 8)) & 0xFF);
        }
        b.activations[activation_index(b.padded / 2, group.xy * uint2(WIDTH, HEIGHT) / 2 + quad, part)] = packed;
    }
}
