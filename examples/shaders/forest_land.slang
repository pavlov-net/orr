// The land of the nvidia-forest example: the maps of the pack's terrain, as its ground reads them.
module forest_land;

import orr_shaders.abi;
import orr_shaders.packing;
import orr_terrain.ground.height_map;
import orr_terrain.ground.lattice;

/// The kinds of ground, as the pack's masks mark them.
[Host] public static const uint KIND_GROUND = 0;
[Host] public static const uint KIND_LOW_VEGETATION = 1;
[Host] public static const uint KIND_MEDIUM_VEGETATION = 2;
[Host] public static const uint KIND_HIGH_VEGETATION = 3;
[Host] public static const uint KIND_ROAD = 4;
[Host] public static const uint KIND_SNOW = 5;
[Host] public static const uint KIND_SHORE = 6;
[Host] public static const uint KIND_ROCK = 7;
// The bits of a cell its kind takes, and what else marks it.
[Host] public static const uint KIND_BITS = 7;
[Host] public static const uint CELL_DAMAGED = 1 << 5;
[Host] public static const uint CELL_DIRTY = 1 << 6;
[Host] public static const uint CELL_WET = 1 << 7;

/// The layers of its ground.
[Host] public static const uint LAYER_PEBBLES = 0;
[Host] public static const uint LAYER_DIRT = 1;
[Host] public static const uint LAYER_MUD = 2;
[Host] public static const uint LAYER_LOW_VEGETATION = 3;
[Host] public static const uint LAYER_MEDIUM_VEGETATION = 4;
[Host] public static const uint LAYER_HIGH_VEGETATION = 5;
[Host] public static const uint LAYER_PATH = 6;
[Host] public static const uint LAYER_WET_PATH = 7;
[Host] public static const uint LAYER_BROKEN_PATH = 8;
[Host] public static const uint LAYER_ROCK = 9;
[Host] public static const uint FOREST_LAYERS = 10;

/// What the ground reads, for a frame's origin.
public struct ForestLand
{
    HeightMap heights;
    uint* cells;  ///< over the squares of `heights`, in levels as it lies: `ForestCell`
    uint* colors; ///< over the same squares, in the same levels: RGB9E5, linear Rec.2020
    uint64_t ground; ///< the `GroundGpu` of `orr_terrain.ground.layers` on it, for the site of its grass; 0 for none
    int origin_x; ///< m
    int origin_y; ///< m
    int origin_z; ///< m
    float bright; ///< how many times as bright `colors` is as the layers, on the whole
    float4 means[FOREST_LAYERS]; ///< the mean color of each layer, linear Rec.2020; w is zero
}

/// What covers a cell of the land, or on the whole the cells that one of a coarser level spans.
public struct ForestCell
{
    uint2 layers; ///< the two that most of it is in, but for the rock that stands bare
    float first;  ///< the share of the first of them, at least a half
    float rock;   ///< the share of it that is rock
    float wet;    ///< and that is wet
    float blades; ///< the share of the blades of grass that stand on it

    /// As a word of `ForestLand.cells`.
    uint packed()
    {
        return layers.x | layers.y << 4 | uint(round(saturate(2.0 * first - 1.0) * 31.0)) << 8
            | uint(round(saturate(rock) * 63.0)) << 13 | uint(round(saturate(wet) * 63.0)) << 19
            | uint(round(saturate(blades) * 127.0)) << 25;
    }

    /// What `packed` made `word` of.
    static ForestCell of(uint word)
    {
        ForestCell c;
        c.layers = uint2(word & 15, word >> 4 & 15);
        c.first = 0.5 + float(word >> 8 & 31) / 62.0;
        c.rock = float(word >> 13 & 63) / 63.0;
        c.wet = float(word >> 19 & 63) / 63.0;
        c.blades = float(word >> 25) / 127.0;
        return c;
    }
}

/// The four values of a level of the land's maps about a point, and how much each says of it.
public struct ForestValues
{
    uint at[4];
    float shares[4];
}

/// The level that `map` is read at no finer than `step` m.
uint forest_level(HeightMap map, float step)
{
    return uint(clamp(round(log2(max(step * map.per_meter, 1.0))), 0.0, float(map.levels - 1)));
}

/// The values about `p` at level `level`. Past the map, those at its edge.
ForestValues forest_values(HeightMap map, MapPoint p, uint level)
{
    MapPoint at = p.coarser(level);
    int2 back = int2(at.rest < 0.5);
    float2 t = at.rest - 0.5 + float2(back);
    int last = int(map.side >> level) - 1;
    ForestValues v;
    for (uint k = 0; k < 4; k++)
    {
        int2 cell = clamp(at.cell - back + int2(k & 1, k >> 1), 0, last);
        v.at[k] = map_index(map.side, level, uint2(cell));
        v.shares[k] = ((k & 1) != 0 ? t.x : 1.0 - t.x) * ((k >> 1) != 0 ? t.y : 1.0 - t.y);
    }
    return v;
}

/// m: how far off the cells about a point are looked up at most, along each side.
public static const float CELLS_OFF = 0.85;

/// The cells about `xz`, read no finer than `step` m. The finest are looked up a little off it: they
/// are over a m wide, which leaves the sides of what they mark ragged.
public ForestValues forest_cells(ForestLand* land, float2 xz, float step)
{
    int2 origin = int2(land.origin_x, land.origin_z);
    uint level = forest_level(land.heights, step);
    float2 off = float2(0.0);
    if (level == 0)
    {
        float2 below = floor(xz);
        PlanePoint at = { origin + int2(below), xz - below };
        off = 0.6 * float2(plane_noise(at, 0.9, 0xf0e5), plane_noise(at, 0.9, 0xf0e6));
        off += 0.25 * float2(plane_noise(at, 3.1, 0xf0e7), plane_noise(at, 3.1, 0xf0e8));
    }
    return forest_values(land.heights, map_point(land.heights, origin, xz + off), level);
}

/// The color of the land at `p`, read no finer than `step` m.
public float3 forest_color(ForestLand* land, MapPoint p, float step)
{
    ForestValues v = forest_values(land.heights, p, forest_level(land.heights, step));
    float3 color = float3(0.0);
    for (uint k = 0; k < 4; k++)
        color += v.shares[k] * unpack_rgb9e5(land.colors[v.at[k]]);
    return color;
}
