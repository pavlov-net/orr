// What `orr_terrain`'s ground asks of the nvidia-forest example's land: its height map, and which of
// the pack's materials its masks put where.
module land;

import orr_color.luminance;
import orr_examples.forest_land;
import orr_terrain;

// How much of the hue of the pack's color map the layers take, and of its brightness: near the eye,
// and where their own textures are too small to show.
static const float2 HUE = float2(0.4, 0.8);
static const float2 LIGHT = float2(0.6, 0.9);
// m between the pixels of the ground, for the two.
static const float2 STEPS = float2(0.05, 1.0);
// The cosines of the slopes between which rock comes to stand out of what lies on it.
static const float2 BARE = float2(0.6, 0.72);

// Adds `share` of `layer` to `c`, in place of its least one where it is full.
void lay(inout LandCover c, uint layer, float share)
{
    if (share <= 0.0)
        return;
    uint least = 0;
    for (uint k = 0; k < LAND_LAYERS; k++)
    {
        if (c.shares[k] > 0.0 && c.layers[k] == layer)
        {
            c.shares[k] += share;
            return;
        }
        least = c.shares[k] < c.shares[least] ? k : least;
    }
    if (share > c.shares[least])
    {
        c.layers[least] = layer;
        c.shares[least] = share;
    }
}

// The share of the blades that wet ground takes.
static const float DROWNED = 0.8;
// The cosines of the slopes between which grass comes to stand.
static const float2 GROWN = float2(0.74, 0.89);

public struct PackLand : ILand
{
    static LandHeight height(uint64_t data, float2 xz, float step)
    {
        ForestLand* land = (ForestLand*)data;
        return height_surface(land.heights, int3(land.origin_x, land.origin_y, land.origin_z), xz, step);
    }

    override static float strays(uint64_t data, float2 xz, float step, float2 slope)
    {
        ForestLand* land = (ForestLand*)data;
        return height_strays(land.heights, int3(land.origin_x, land.origin_y, land.origin_z), xz, step, slope);
    }

    static LandCover cover(uint64_t data, LandPoint p)
    {
        ForestLand* land = (ForestLand*)data;
        int2 origin = int2(land.origin_x, land.origin_z);
        float2 below = floor(p.xz);
        PlanePoint at = { origin + int2(below), p.xz - below };
        ForestValues cells = forest_cells(land, p.xz, p.step);

        LandCover c = bare_cover();
        float rock = 0.0;
        float wet = 0.0;
        float blades = 0.0;
        for (uint k = 0; k < 4; k++)
        {
            ForestCell cell = ForestCell.of(land.cells[cells.at[k]]);
            float share = cells.shares[k];
            rock += share * cell.rock;
            wet += share * cell.wet;
            blades += share * cell.blades;
            lay(c, cell.layers.x, share * cell.first);
            lay(c, cell.layers.y, share * (1.0 - cell.first));
        }
        float steep = 1.0 - smoothstep(BARE.x, BARE.y, p.normal.y);
        // Level rock lies bare in patches, soil in its hollows between them.
        float bare = plane_noise(at, 0.13, 0xf0e9) + 0.5 * plane_noise(at, 0.47, 0xf0ea);
        rock = max(rock * max(smoothstep(-0.25, 0.1, bare), 1.0 - smoothstep(0.85, 0.95, p.normal.y)), steep);
        for (uint k = 0; k < LAND_LAYERS; k++)
            c.shares[k] *= 1.0 - rock;
        lay(c, LAYER_ROCK, rock);

        float3 own = float3(0.0);
        float all = 0.0;
        for (uint k = 0; k < LAND_LAYERS; k++)
        {
            own += c.shares[k] * land.means[c.layers[k]].rgb;
            all += c.shares[k];
        }
        float3 color = forest_color(land, map_point(land.heights, origin, p.xz), p.step);
        own /= all;
        float2 bright = float2(luminance_rec2020(color), luminance_rec2020(own));
        float far = saturate(log(p.step / STEPS.x) / log(STEPS.y / STEPS.x));
        float3 hue = (color / bright.x) / (own / bright.y);
        float light = clamp(bright.x / (bright.y * land.bright), 0.4, 2.5);
        c.tint = pow(hue, lerp(HUE.x, HUE.y, far)) * pow(light, lerp(LIGHT.x, LIGHT.y, far));

        // Water stands only where the ground is level.
        c.wet = wet;
        c.water = lerp(-0.5, 0.0, smoothstep(0.5, 1.0, wet) * smoothstep(0.985, 0.998, p.normal.y));
        // What grows thinly stands short.
        blades *= smoothstep(GROWN.x, GROWN.y, p.normal.y) * (1.0 - DROWNED * wet);
        c.grass = { blades, lerp(0.6, 1.1, blades), 0.0, lerp(0.5, 0.2, wet) };
        return c;
    }

    override static bool present(uint64_t data, float2 lo, float2 hi)
    {
        ForestLand* land = (ForestLand*)data;
        return on_height_map(land.heights, int2(land.origin_x, land.origin_z), lo, hi);
    }
}
