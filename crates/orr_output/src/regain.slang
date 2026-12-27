// Experiment: gives back the light a denoiser takes away. Denoisers dim what is noisy. `gather` sums,
// per tile of the traced image and over the last frames, the traced and the denoised luminance, each
// pixel's over the denoised image's around it, so that dark and bright pixels count alike. `apply`
// multiplies the denoised image by the ratio of the sums, blended between tiles.
#include "orr_root.h"
import orr_shaders.abi;
import orr_color.luminance;

struct Root
{
    // Rows of `columns`: traced sum, denoised sum, frames held.
    float4* before;
    float4* after;
    uint4 sizes;               // of the traced image, then of the denoised
    uint columns;              // tiles across and down
    uint rows;
    uint tile;                 // pixels of the traced image per side of a tile
    uint reset;
    TextureIndex traced;       // pre-exposed radiance the denoiser read
    TextureIndex denoised;     // what it wrote
    TextureIndex motion;       // previous UV minus current UV, at the traced image's size
    SamplerIndex linear;
    RWImage2D<float4> image;   // the denoised image, to write
    float frames;              // frames a tile remembers
    float prior;               // frames of no change that a tile's ratio is held back by
    float most;                // the most it multiplies by, and the inverse of the least
}
ORR_ROOT(Root);

// Denoised luminance below which pixels count less, pre-exposed.
static const float DARK = 0.005;

float4 tile_at(float4* tiles, int2 at)
{
    uint2 t = uint2(clamp(at, int2(0), int2(uint2(root.columns, root.rows)) - 1));
    return tiles[t.y * root.columns + t.x];
}

float4 tiles_at(float4* tiles, float2 at)
{
    float2 base = floor(at - 0.5);
    float2 f = at - 0.5 - base;
    int2 i = int2(base);
    return lerp(lerp(tile_at(tiles, i), tile_at(tiles, i + int2(1, 0)), f.x),
                lerp(tile_at(tiles, i + int2(0, 1)), tile_at(tiles, i + int2(1, 1)), f.x), f.y);
}

float denoised_luminance(float2 uv)
{
    return max(luminance_rec2020(root.denoised.get<Texture2D<float4>>().SampleLevel(root.linear.get(), uv, 0.0).rgb), 0.0);
}

[shader("compute")]
[numthreads(4, 4, 1)]
void gather(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.columns, root.rows)))
        return;
    Texture2D<float4> traced = root.traced.get<Texture2D<float4>>();
    float2 texel = 1.0 / float2(root.sizes.xy);
    uint2 first = id.xy * root.tile;
    uint2 end = min(first + root.tile, root.sizes.xy);
    float3 sum = float3(0.0);
    for (uint y = first.y; y < end.y; y++)
    {
        for (uint x = first.x; x < end.x; x++)
        {
            float a = luminance_rec2020(traced.Load(int3(x, y, 0)).rgb);
            if (!isfinite(a))
                continue;
            float2 uv = (float2(x, y) + 0.5) * texel;
            float b = denoised_luminance(uv);
            float around = 0.2 * (b + denoised_luminance(uv + float2(2.0, 1.0) * texel) + denoised_luminance(uv + float2(-1.0, 2.0) * texel) +
                                  denoised_luminance(uv + float2(-2.0, -1.0) * texel) + denoised_luminance(uv + float2(1.0, -2.0) * texel));
            float w = 1.0 / (around + DARK);
            sum += float3(a * w, b * w, 1.0);
        }
    }
    float2 now = sum.xy / max(sum.z, 1.0);
    uint2 center = min((first + end) / 2, root.sizes.xy - 1);
    float2 previous = (float2(center) + 0.5) * texel + root.motion.get<Texture2D<float2>>().Load(int3(center, 0));
    float4 held = float4(0.0);
    if (root.reset == 0 && all(previous >= 0.0) && all(previous < 1.0))
        held = tiles_at(root.before, previous * float2(root.sizes.xy) / float(root.tile));
    float count = min(held.z + 1.0, root.frames);
    float2 mean = lerp(held.xy, now, 1.0 / count);
    root.after[id.y * root.columns + id.x] = float4(mean, count, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void apply(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= root.sizes.zw))
        return;
    float2 uv = (float2(id.xy) + 0.5) / float2(root.sizes.zw);
    float2 at = uv * float2(root.sizes.xy) / float(root.tile);
    // Four taps half a tile apart: a smooth blend without creases at the tiles' centers.
    float4 t = 0.25 * (tiles_at(root.after, at + float2(-0.5, -0.5)) + tiles_at(root.after, at + float2(0.5, -0.5)) +
                       tiles_at(root.after, at + float2(-0.5, 0.5)) + tiles_at(root.after, at + float2(0.5, 0.5)));
    float held = root.prior * t.y;
    float gain = (t.x * t.z + held) / max(t.y * t.z + held, 1e-6);
    gain = clamp(t.y > 1e-6 ? gain : 1.0, 1.0 / root.most, root.most);
    RWTexture2D<float4> image = root.image.get();
    float4 c = image[id.xy];
    image[id.xy] = float4(c.rgb * gain, c.a);
}
