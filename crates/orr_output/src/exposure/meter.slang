// Meters the view's absolute luminance into a histogram of EV100 (exposure.slang has the
// layout), with each bin's chromaticity sums on request, and on request into local
// exposure's grid. Pixels that are black or not finite are left out of both, and out of the
// histogram also masked out ones and an empty sky's, where a denoiser leaves faint light.
#include "orr_root.h"
import orr_shaders.abi;
import orr_color.chromaticity;
import orr_color.primaries;
import orr_scene.view;
import orr_output.exposure;

struct Root
{
    uint* histogram;
    ViewConstants* view;
    // Pre-exposed radiance, linear Rec.2020.
    TextureIndex source;
    // Weights in R, in 16 levels; any size, stretched over the source. NONE weighs all alike.
    TextureIndex mask;
    uint width;
    uint height;
    // EV100 at the bottom of bin 0, and bins per EV.
    float ev_min;
    float bins_per_ev;
    // 1 adds the chromaticity sums.
    uint chroma;
    // Cells across local exposure's grid.
    uint grid_width;
    // Local exposure's grid, two words per bin (exposure.slang), its cells row by row, each
    // cell's bins in order; null without local exposure.
    uint* grid;
    // The pre-exposed radiance the source was denoised from, at the view's render extent, with
    // alpha 0 where it holds no surface. NONE where the source is no denoiser's.
    TextureIndex noisy;
    // 1 on the frame the view starts over on.
    uint starts;
}
ORR_ROOT(Root);

static groupshared uint weights[HISTOGRAM_BINS];
static groupshared uint offsets[HISTOGRAM_BINS];
static groupshared uint xs[HISTOGRAM_BINS];
static groupshared uint ys[HISTOGRAM_BINS];
static groupshared uint grid_counts[LOCAL_BINS];
static groupshared uint grid_sums[LOCAL_BINS];

// A cell of local exposure's grid spans GROUPS_PER_CELL groups each way.
static const uint GROUP = 16;
static const uint GROUPS_PER_CELL = LOCAL_CELL / GROUP;

// Adds `value` to the 64-bit sum whose low word is at `low`.
void add_wide(uint* low, uint value)
{
    uint before;
    InterlockedAdd(*low, value, before);
    if (before + value < before)
        InterlockedAdd(*(low + 1), 1u);
}

// Exposed luminance under which light in an empty sky is left out as the denoiser's own: 7.5 stops
// below mid gray, too dark to see beside a lit scene, where DLSS leaves 13 to 17 stops less than the
// scene's lit part. Such light may also be drawn after the frame was traced, and counts where nothing
// else does: from the second frame of a view that has set no exposure, and later once the
// pre-exposure has risen in search of light.
static const float LEFT_BY_DENOISER = 1.0 / 1024.0;

// Whether the frame the source was denoised from holds neither a surface nor light at `pixel` of the
// source: at the pixel of it there, or beside that, since its jitter moves it by up to half a pixel.
// A surface may be black by chance, in a frame whose few paths found no light.
bool empty_sky(uint2 pixel)
{
    int2 extent = int2(root.view.extent);
    int2 at = int2((float2(pixel) + 0.5) * float2(extent) / float2(root.width, root.height));
    Texture2D<float4> noisy = root.noisy.get<Texture2D<float4>>();
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            if (any(noisy.Load(int3(clamp(at + int2(x, y), 0, extent - 1), 0)) > 0.0))
                return false;
    return true;
}

[shader("compute")]
[numthreads(GROUP, GROUP, 1)]
void main(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    if (lane < HISTOGRAM_BINS)
    {
        weights[lane] = 0;
        offsets[lane] = 0;
        xs[lane] = 0;
        ys[lane] = 0;
    }
    if (lane < LOCAL_BINS)
    {
        grid_counts[lane] = 0;
        grid_sums[lane] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (all(id.xy < uint2(root.width, root.height)))
    {
        ExposureState* cur = root.view.exposure + root.view.exposure_slot;
        float3 rgb = root.source.get<Texture2D<float4>>().Load(int3(id.xy, 0)).rgb;
        float3 xyz = mul(REC2020_TO_XYZ, rgb) / cur.pre_exposure;
        float y = xyz.y;
        uint weight = 1;
        if (root.mask.index != IMAGE_NONE)
        {
            Texture2D<float4> mask = root.mask.get<Texture2D<float4>>();
            uint w, h;
            mask.GetDimensions(w, h);
            uint2 at = id.xy * uint2(w, h) / uint2(root.width, root.height);
            weight = uint(saturate(mask.Load(int3(at, 0)).r) * 15.0 + 0.5);
        }
        bool lit = y > 0.0 && !isinf(y);
        float above = (ev100_from_luminance(y) - root.ev_min) * root.bins_per_ev;
        if (lit && root.grid != nullptr)
        {
            float range = float(HISTOGRAM_BINS);
            float t = clamp(above, 0.0, range);
            uint bin = min(uint(t * float(LOCAL_BINS) / range), LOCAL_BINS - 1);
            InterlockedAdd(grid_counts[bin], 1u);
            InterlockedAdd(grid_sums[bin], uint(t / root.bins_per_ev * LOCAL_EV_STEPS + 0.5));
        }
        ExposureState* newest = root.view.exposure + root.view.exposure_newest;
        float shown = y * max(cur.pre_exposure, exposure_from_ev100(newest.adapted_ev100));
        bool sets = root.starts != 0 || newest.initialized != STATE_UNSET;
        if (root.noisy.index != IMAGE_NONE && sets && shown < LEFT_BY_DENOISER && empty_sky(id.xy))
            weight = 0;
        if (lit && weight != 0)
        {
            float top = float(HISTOGRAM_BINS) - 1.0 / (2.0 * BIN_OFFSET_STEPS);
            float x = clamp(above, 0.0, top);
            uint bin = uint(x);
            uint offset = min(uint((x - float(bin)) * BIN_OFFSET_STEPS), uint(BIN_OFFSET_STEPS) - 1);
            InterlockedAdd(weights[bin], weight);
            InterlockedAdd(offsets[bin], weight * offset);
            if (root.chroma != 0)
            {
                float2 c = saturate(xy_from_xyz(max(xyz, 0.0)));
                uint2 steps = min(uint2(c * CHROMA_STEPS + 0.5), uint(CHROMA_STEPS) - 1);
                InterlockedAdd(xs[bin], weight * steps.x);
                InterlockedAdd(ys[bin], weight * steps.y);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < HISTOGRAM_BINS && weights[lane] != 0)
    {
        uint* bin = root.histogram + HISTOGRAM_WORDS * lane;
        InterlockedAdd(*bin, weights[lane]);
        add_wide(bin + 1, offsets[lane]);
        if (root.chroma != 0)
        {
            add_wide(bin + 3, xs[lane]);
            add_wide(bin + 5, ys[lane]);
        }
    }
    if (root.grid != nullptr && lane < LOCAL_BINS && grid_counts[lane] != 0)
    {
        uint2 cell = group.xy / GROUPS_PER_CELL;
        uint* bin = root.grid + 2 * ((cell.y * root.grid_width + cell.x) * LOCAL_BINS + lane);
        InterlockedAdd(*bin, grid_counts[lane]);
        InterlockedAdd(*(bin + 1), grid_sums[lane]);
    }
}
