// Experiment: gives back the light a denoiser takes away. Denoisers dim what is noisy. `gather` sums the
// traced and the denoised luminance per tile of the traced image and per range of denoised luminance,
// over the last frames, each pixel's over the denoised image's around it. `apply` multiplies each
// denoised pixel by the ratio of the sums at its place and luminance, blended between tiles and ranges.
#include "orr_root.h"
import orr_shaders.abi;
import orr_color.luminance;

struct Root
{
    // Per tile, rows of `columns`, RANGES pairs of the traced and the denoised sum, then the sum of
    // log2 of the traced luminance and how many pixels it holds.
    float2* before;
    float2* after;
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
    float prior;               // frames of no change that a full tile's ratio is held back by
    float most;                // the most it multiplies by, and the inverse of the least
    float2* shown;             // what `apply` reads: `after`, or what `smooth` makes of it
    float change;              // stops a tile's light changes by before it forgets; below 0 only darker counts
    float pixel;               // the most a traced pixel counts, in the denoised light around it; 0 for no limit
    float frame;               // the most a frame's ratio counts in a range; 0 for no limit
    uint block;                // pixels per side of what `soften` averages; 0 to take each pixel's own range
    TextureIndex transparency; // the premultiplied layer the denoiser drew over its result, or NONE
    float level_frames;        // frames of light a tile compares its own with, to see a change
    float2* fresh;             // this frame's sums
    float* soft;               // the denoised luminance averaged per block, rows of a whole number of tiles
    float4* blocks;            // per block of the cheap version: mean traced and denoised luminance, the mean of
                               // log2 of the traced, and how many pixels count
    float* gains;              // per block: what its pixels are multiplied by
    float clean;               // the noise of a block, as a share of its light, from which it gets its whole factor; 0 for every block
    uint twice;                // whether a tile remembers in two steps of `frames` each
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

// Denoised luminance below which pixels count less, pre-exposed.
static const float DARK = 0.005;

// Ranges of luminance, two stops each, and log2 of the least.
static const uint RANGES = 8;
static const float LEAST = -10.0;

// What a tile holds: the ranges, then its level of light, then the ranges of the second step.
static const uint SLOTS = 2 * RANGES + 1;
static const uint SECOND = RANGES + 1;

float2 tile_at(float2* tiles, int2 at, uint range)
{
    uint2 t = uint2(clamp(at, int2(0), int2(root.columns, root.rows) - 1));
    return tiles[(t.y * root.columns + t.x) * SLOTS + range];
}

float2 tiles_at(float2* tiles, float2 at, uint range)
{
    float2 base = floor(at - 0.5);
    float2 f = at - 0.5 - base;
    int2 i = int2(base);
    return lerp(lerp(tile_at(tiles, i, range), tile_at(tiles, i + int2(1, 0), range), f.x),
                lerp(tile_at(tiles, i + int2(0, 1), range), tile_at(tiles, i + int2(1, 1), range), f.x), f.y);
}

// Where `luminance` lies among the ranges' centers.
float range_of(float luminance)
{
    return clamp((log2(max(luminance, 1e-6)) - LEAST) * 0.5 - 0.5, 0.0, float(RANGES) - 1.001);
}

float denoised_luminance(float2 uv)
{
    return max(luminance_rec2020(root.denoised.get<Texture2D<float4>>().SampleLevel(root.linear.get(), uv, 0.0).rgb), 0.0);
}

uint soft_columns()
{
    return root.columns * root.tile / root.block;
}

// How far the traced image is from the denoised one, as a share of its light, scaled so that 1 and more take the
// whole factor. A denoiser takes no light from what has no noise, such as a lamp in view, but tiles
// around it do lose some.
float noise_of(float apart, float light, float count)
{
    return root.clean > 0.0 ? saturate(apart / ((light + DARK * count) * root.clean)) : 1.0;
}

float traced_luminance(uint2 pixel)
{
    float3 color = root.traced.get<Texture2D<float4>>().Load(int3(pixel, 0)).rgb;
    if (root.transparency.index != IMAGE_NONE)
    {
        float4 layer = root.transparency.get<Texture2D<float4>>().Load(int3(pixel, 0));
        color = layer.rgb + (1.0 - layer.a) * color;
    }
    return luminance_rec2020(color);
}

// The noise of the blocks around `pixel` of the traced image.
float noise_around(float2 pixel)
{
    float2 at = pixel / float(root.block) - 0.5;
    float2 base = floor(at);
    float2 f = at - base;
    int2 last = int2((root.sizes.xy + root.block - 1) / root.block) - 1;
    uint2 a = uint2(clamp(int2(base), int2(0), last));
    uint2 b = uint2(clamp(int2(base) + 1, int2(0), last));
    uint c = soft_columns();
    return lerp(lerp(root.blocks[a.y * c + a.x].x, root.blocks[a.y * c + b.x].x, f.x), lerp(root.blocks[b.y * c + a.x].x, root.blocks[b.y * c + b.x].x, f.x), f.y);
}

// The denoised luminance around `pixel` of the traced image, by which its range is chosen. Among
// leaves a pixel's own luminance says more about where the ray went than about how much light the
// denoiser takes: dark gaps would be filled with the light of the leaves beside them.
float soft_luminance(float2 pixel)
{
    float2 at = pixel / float(root.block) - 0.5;
    float2 base = floor(at);
    float2 f = at - base;
    int2 last = int2((root.sizes.xy + root.block - 1) / root.block) - 1;
    uint2 a = uint2(clamp(int2(base), int2(0), last));
    uint2 b = uint2(clamp(int2(base) + 1, int2(0), last));
    uint c = soft_columns();
    return lerp(lerp(root.soft[a.y * c + a.x], root.soft[a.y * c + b.x], f.x), lerp(root.soft[b.y * c + a.x], root.soft[b.y * c + b.x], f.x), f.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void soften(uint3 id: SV_DispatchThreadID)
{
    uint2 first = id.xy * root.block;
    if (any(first >= root.sizes.xy))
        return;
    float sum = 0.0;
    float apart = 0.0;
    for (uint y = 0; y < root.block; y++)
    {
        for (uint x = 0; x < root.block; x++)
        {
            float b = denoised_luminance((float2(first + uint2(x, y)) + 0.5) / float2(root.sizes.xy));
            sum += isfinite(b) ? b : 0.0;
            if (root.clean > 0.0)
            {
                float a = traced_luminance(min(first + uint2(x, y), root.sizes.xy - 1));
                apart += isfinite(a + b) ? abs(a - b) : 0.0;
            }
        }
    }
    uint slot = id.y * soft_columns() + id.x;
    float count = float(root.block * root.block);
    root.soft[slot] = sum / count;
    if (root.clean > 0.0)
        root.blocks[slot] = float4(noise_of(apart, sum, count), 0.0, 0.0, 0.0);
}

[shader("compute")]
[numthreads(4, 4, 1)]
void gather(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.columns || id.y >= root.rows)
        return;
    float2 texel = 1.0 / float2(root.sizes.xy);
    uint2 first = id.xy * root.tile;
    uint2 end = min(first + root.tile, root.sizes.xy);
    float2 sums[RANGES];
    for (uint k = 0; k < RANGES; k++)
        sums[k] = float2(0.0);
    float2 level = float2(0.0);
    for (uint y = first.y; y < end.y; y++)
    {
        for (uint x = first.x; x < end.x; x++)
        {
            float a = traced_luminance(uint2(x, y));
            float2 uv = (float2(x, y) + 0.5) * texel;
            float b = denoised_luminance(uv);
            float around = root.block > 0 ? soft_luminance(float2(x, y) + 0.5) :
                           0.2 * (b + denoised_luminance(uv + float2(2.0, 1.0) * texel) + denoised_luminance(uv + float2(-1.0, 2.0) * texel) +
                                  denoised_luminance(uv + float2(-2.0, -1.0) * texel) + denoised_luminance(uv + float2(1.0, -2.0) * texel));
            // Either image can hold what overflowed a half, and the sums would keep it for good.
            if (!isfinite(a + around))
                continue;
            float2 pair = float2(a, b) / (around + DARK);
            if (root.pixel > 0.0)
                pair.x = min(pair.x, root.pixel);
            level += float2(log2(max(a, exp2(LEAST))), 1.0);
            float range = range_of(root.block > 0 ? around : b);
            uint low = uint(range);
            float f = range - float(low);
            sums[low] += pair * (1.0 - f);
            sums[low + 1] += pair * f;
        }
    }
    uint slot = (id.y * root.columns + id.x) * SLOTS;
    for (uint k = 0; k < RANGES; k++)
    {
        if (root.frame > 0.0)
            sums[k].x = min(sums[k].x, root.frame * sums[k].y);
        root.fresh[slot + k] = sums[k];
    }
    root.fresh[slot + RANGES] = level;
}

// Adds this frame's sums to what the tiles hold.
[shader("compute")]
[numthreads(4, 4, 1)]
void remember(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.columns || id.y >= root.rows)
        return;
    float2 texel = 1.0 / float2(root.sizes.xy);
    uint2 center = min(id.xy * root.tile + root.tile / 2, root.sizes.xy - 1);
    float2 previous = (float2(center) + 0.5) * texel + root.motion.get<Texture2D<float2>>().Load(int3(center, 0));
    bool held = root.reset == 0 && all(previous >= 0.0) && all(previous < 1.0);
    float keep = 1.0 - 1.0 / max(root.frames, 1.0);
    float2 at = previous * float2(root.sizes.xy) / float(root.tile);
    // The level of light of the tiles around it too, since that of one tile changes by chance.
    float2 level = float2(0.0);
    float2 before = float2(0.0);
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            level += tile_at(root.fresh, int2(id.xy) + int2(x, y), RANGES);
            before += held ? tiles_at(root.before, at + float2(x, y), RANGES) : float2(0.0);
        }
    }
    if (root.change != 0.0 && before.y > 0.0 && level.y > 0.0)
    {
        // What the tile learned under other light is wrong now, and most so right after the change.
        float darker = before.x / before.y - level.x / level.y;
        float change = root.change > 0.0 ? abs(darker) : darker;
        keep *= saturate(2.0 - change / abs(root.change));
    }
    uint slot = (id.y * root.columns + id.x) * SLOTS;
    for (uint k = 0; k < SECOND; k++)
    {
        float2 old = held ? tiles_at(root.before, at, k) : float2(0.0);
        // Every step of a moving camera blurs what the tiles hold, so that a long memory of the light
        // differs from this frame's at every edge between dark and bright.
        float kept = k == RANGES ? min(keep, 1.0 - 1.0 / max(root.level_frames, 1.0)) : keep;
        float2 sum = root.fresh[slot + k] + kept * old;
        root.after[slot + k] = sum;
        if (root.twice != 0 && k < RANGES)
        {
            // One step passes a share of each frame's chance on at once. The second takes the first's sums, so that a
            // frame's weight grows and then falls. Its weights add up to twice `frames`, one step's of that length.
            float2 older = held ? tiles_at(root.before, at, SECOND + k) : float2(0.0);
            root.after[slot + SECOND + k] = 2.0 / root.frames * sum + keep * older;
        }
    }
}

// Blends every tile's sums with those of the tiles around it, so that chance in one tile shows less.
[shader("compute")]
[numthreads(4, 4, 1)]
void smooth(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.columns || id.y >= root.rows)
        return;
    for (uint k = 0; k < RANGES; k++)
    {
        float2 sum = float2(0.0);
        for (int y = -1; y <= 1; y++)
        {
            for (int x = -1; x <= 1; x++)
                sum += tile_at(root.after, int2(id.xy) + int2(x, y), k + (root.twice != 0 ? SECOND : 0)) * float((2 - abs(x)) * (2 - abs(y))) / 16.0;
        }
        root.shown[(id.y * root.columns + id.x) * SLOTS + k] = sum;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void apply(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= root.sizes.zw))
        return;
    RWTexture2D<float4> image = root.image.get();
    float4 c = image[id.xy];
    float2 at = (float2(id.xy) + 0.5) / float2(root.sizes.zw) * float2(root.sizes.xy) / float(root.tile);
    float range = range_of(root.block > 0 ? soft_luminance(at * float(root.tile)) : luminance_rec2020(c.rgb));
    uint low = uint(range);
    float f = range - float(low);
    float2 t = lerp(tiles_at(root.shown, at, low), tiles_at(root.shown, at, low + 1), f);
    float held = root.prior * float(root.tile * root.tile) / 8.0;
    float gain = clamp((t.x + held) / (t.y + held), 1.0 / root.most, root.most);
    if (root.clean > 0.0 && root.block > 0)
        gain = lerp(1.0, gain, noise_around(at * float(root.tile)));
    image[id.xy] = float4(c.rgb * gain, c.a);
}

// The cheap version: `gather_blocks` reads every pixel once, and the rest works on blocks of pixels, down
// to one interpolated factor per denoised pixel.
[shader("compute")]
[numthreads(8, 8, 1)]
void gather_blocks(uint3 id: SV_DispatchThreadID)
{
    uint2 first = id.xy * root.block;
    if (any(first >= root.sizes.xy))
        return;
    uint2 end = min(first + root.block, root.sizes.xy);
    float4 sum = float4(0.0);
    float apart = 0.0;
    for (uint y = first.y; y < end.y; y++)
    {
        for (uint x = first.x; x < end.x; x++)
        {
            float a = traced_luminance(uint2(x, y));
            float b = denoised_luminance((float2(x, y) + 0.5) / float2(root.sizes.xy));
            // Either image can hold what overflowed a half, and the sums would keep it for good.
            if (isfinite(a + b))
            {
                sum += float4(a, b, log2(max(a, exp2(LEAST))), 1.0);
                apart += abs(a - b);
            }
        }
    }
    // `gain_blocks` puts the factor in its place.
    root.gains[id.y * soft_columns() + id.x] = noise_of(apart, sum.y, sum.w);
    root.blocks[id.y * soft_columns() + id.x] = float4(sum.xyz / max(sum.w, 1.0), sum.w);
}

[shader("compute")]
[numthreads(4, 4, 1)]
void gather_tiles(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.columns || id.y >= root.rows)
        return;
    uint side = root.tile / root.block;
    uint2 blocks = (root.sizes.xy + root.block - 1) / root.block;
    uint2 first = id.xy * side;
    uint2 end = min(first + side, blocks);
    float2 sums[RANGES];
    for (uint k = 0; k < RANGES; k++)
        sums[k] = float2(0.0);
    float2 level = float2(0.0);
    for (uint y = first.y; y < end.y; y++)
    {
        for (uint x = first.x; x < end.x; x++)
        {
            float4 block = root.blocks[y * soft_columns() + x];
            float2 pair = block.xy * block.w / (block.y + DARK);
            level += float2(block.z, 1.0) * block.w;
            float range = range_of(block.y);
            uint low = uint(range);
            float f = range - float(low);
            sums[low] += pair * (1.0 - f);
            sums[low + 1] += pair * f;
        }
    }
    uint slot = (id.y * root.columns + id.x) * SLOTS;
    for (uint k = 0; k < RANGES; k++)
    {
        if (root.frame > 0.0)
            sums[k].x = min(sums[k].x, root.frame * sums[k].y);
        root.fresh[slot + k] = sums[k];
    }
    root.fresh[slot + RANGES] = level;
}

// The factor of every block, by its place and luminance.
[shader("compute")]
[numthreads(8, 8, 1)]
void gain_blocks(uint3 id: SV_DispatchThreadID)
{
    uint2 first = id.xy * root.block;
    if (any(first >= root.sizes.xy))
        return;
    uint slot = id.y * soft_columns() + id.x;
    float range = range_of(root.blocks[slot].y);
    uint low = uint(range);
    float2 at = (float2(first) + 0.5 * float(root.block)) / float(root.tile);
    float2 t = lerp(tiles_at(root.shown, at, low), tiles_at(root.shown, at, low + 1), range - float(low));
    float held = root.prior * float(root.tile * root.tile) / 8.0;
    root.gains[slot] = lerp(1.0, clamp((t.x + held) / (t.y + held), 1.0 / root.most, root.most), root.gains[slot]);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void apply_blocks(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= root.sizes.zw))
        return;
    RWTexture2D<float4> image = root.image.get();
    float4 c = image[id.xy];
    float2 at = (float2(id.xy) + 0.5) / float2(root.sizes.zw) * float2(root.sizes.xy) / float(root.block) - 0.5;
    float2 base = floor(at);
    float2 f = at - base;
    int2 last = int2((root.sizes.xy + root.block - 1) / root.block) - 1;
    uint2 a = uint2(clamp(int2(base), int2(0), last));
    uint2 b = uint2(clamp(int2(base) + 1, int2(0), last));
    uint columns = soft_columns();
    float gain = lerp(lerp(root.gains[a.y * columns + a.x], root.gains[a.y * columns + b.x], f.x),
                      lerp(root.gains[b.y * columns + a.x], root.gains[b.y * columns + b.x], f.x), f.y);
    image[id.xy] = float4(c.rgb * gain, c.a);
}
