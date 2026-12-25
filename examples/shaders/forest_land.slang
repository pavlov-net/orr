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
    uint* cells;  ///< by rows, over the squares of `heights`: the kind and its marks, and three densities
    uint* colors; ///< over the same squares, in levels as `heights` lies: RGB9E5, linear Rec.2020
    int origin_x; ///< m
    int origin_y; ///< m
    int origin_z; ///< m
    float bright; ///< the mean luminance of `colors`
    float4 means[FOREST_LAYERS]; ///< the mean color of each layer, linear Rec.2020; w is zero
}

/// The four cells about a point, and how much each says of it.
public struct ForestCells
{
    uint cells[4];
    float shares[4];
}

/// m: how far off the cells about a point are looked up at most, along each side.
public static const float CELLS_OFF = 0.85;

/// The cells about `xz`, looked up a little off it: they are over a m wide, which leaves the sides
/// of what they mark ragged. Past the map, those at its edge.
public ForestCells forest_cells(ForestLand* land, float2 xz)
{
    int2 origin = int2(land.origin_x, land.origin_z);
    float2 below = floor(xz);
    PlanePoint at = { origin + int2(below), xz - below };
    float2 off = 0.6 * float2(plane_noise(at, 0.9, 0xf0e5), plane_noise(at, 0.9, 0xf0e6));
    off += 0.25 * float2(plane_noise(at, 3.1, 0xf0e7), plane_noise(at, 3.1, 0xf0e8));
    MapPoint m = map_point(land.heights, origin, xz + off);
    int2 back = int2(m.rest < 0.5);
    float2 t = m.rest - 0.5 + float2(back);
    int side = int(land.heights.side);
    ForestCells c;
    for (uint k = 0; k < 4; k++)
    {
        int2 cell = clamp(m.cell - back + int2(k & 1, k >> 1), 0, side - 1);
        c.cells[k] = land.cells[cell.y * side + cell.x];
        c.shares[k] = ((k & 1) != 0 ? t.x : 1.0 - t.x) * ((k >> 1) != 0 ? t.y : 1.0 - t.y);
    }
    return c;
}

/// The color of the land at `p`, read no finer than `step` m.
public float3 forest_color(ForestLand* land, MapPoint p, float step)
{
    HeightMap map = land.heights;
    uint level = uint(clamp(round(log2(max(step * map.per_meter, 1.0))), 0.0, float(map.levels - 1)));
    MapPoint at = p.coarser(level);
    int2 back = int2(at.rest < 0.5);
    float2 t = at.rest - 0.5 + float2(back);
    int last = int(map.side >> level) - 1;
    float3 c[4];
    for (uint k = 0; k < 4; k++)
    {
        int2 cell = clamp(at.cell - back + int2(k & 1, k >> 1), 0, last);
        c[k] = unpack_rgb9e5(land.colors[map_index(map.side, level, uint2(cell))]);
    }
    return lerp(lerp(c[0], c[1], t.x), lerp(c[2], c[3], t.x), t.y);
}
