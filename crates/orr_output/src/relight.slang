// Measures the light in each tile of a frame before it is denoised, and where the tile was in the
// frame before, for `Relight` to compare the two (relight.rs).
#include "orr_root.h"
import orr_shaders.abi;
import orr_color.luminance;
import orr_scene.view;

[Host] public static const uint TILES_X = 16;
[Host] public static const uint TILES_Y = 9;
static const uint RELIGHT_TILES = TILES_X * TILES_Y;

struct TileLight
{
    // The exposure the frame is shown at, or soon will be.
    float exposure;
    // Each tile's mean luminance, cd/m^2, with samples cut at `Root::cut`, and at `Root::cut_before`.
    float luminance[RELIGHT_TILES];
    float as_before[RELIGHT_TILES];
    // Each tile's mean motion, previous UV minus current UV.
    float2 motion[RELIGHT_TILES];
}

struct Root
{
    TileLight* tiles;
    ViewConstants* view;
    // Pre-exposed radiance, linear Rec.2020.
    TextureIndex source;
    TextureIndex motion;
    uint width;
    uint height;
    // Luminances past which a sample counts no more, so a firefly doesn't light up its tile: this
    // frame's, and that of the last frame measured.
    float cut;
    float cut_before;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

static const uint GROUP = 16;
// Samples of each invocation, each way.
static const uint SAMPLES = 2;

// Of each invocation, then of each row of them.
static groupshared float4 sums[GROUP * GROUP];

[shader("compute")]
[numthreads(GROUP, GROUP, 1)]
void main(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uint lane: SV_GroupIndex)
{
    ExposureState* state = root.view.exposure + root.view.exposure_slot;
    Texture2D<float4> source = root.source.get<Texture2D<float4>>();
    Texture2D<float2> motion = root.motion.get<Texture2D<float2>>();
    uint2 extent = uint2(root.width, root.height);
    uint2 tiles = uint2(TILES_X, TILES_Y);
    float4 sum = 0.0;
    for (uint i = 0; i < SAMPLES * SAMPLES; i++)
    {
        uint2 at = local.xy * SAMPLES + uint2(i % SAMPLES, i / SAMPLES);
        float2 place = float2(group.xy) + (float2(at) + 0.5) / float(GROUP * SAMPLES);
        uint2 pixel = min(uint2(place * float2(extent) / float2(tiles)), extent - 1);
        float sample = luminance_rec2020(source.Load(int3(pixel, 0)).rgb) / state.pre_exposure;
        if (sample > 0.0)
            sum.xy += min(sample, float2(root.cut, root.cut_before));
        if (i == 0)
            sum.zw = motion.Load(int3(pixel, 0));
    }
    sums[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (lane < GROUP)
    {
        float4 row = 0.0;
        for (uint i = 0; i < GROUP; i++)
            row += sums[lane + i * GROUP];
        sums[lane] = row;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane != 0)
        return;
    float4 mean = 0.0;
    for (uint i = 0; i < GROUP; i++)
        mean += sums[i] / float(GROUP * GROUP);
    mean.xy /= float(SAMPLES * SAMPLES);
    uint tile = group.y * TILES_X + group.x;
    root.tiles.luminance[tile] = mean.x;
    root.tiles.as_before[tile] = mean.y;
    root.tiles.motion[tile] = mean.zw;
    if (tile == 0)
        root.tiles.exposure = f16tof32(state.level) * state.pre_exposure;
}
