/// Heights over a square of the world too large for one height map, for a `Land` to read: the tiles of a
/// quadtree over it that a view needs.
module height_tiles;

import orr_shaders.abi;
import orr_shaders.packing;
import orr_shaders.random;
import orr_terrain.ground.height_map;
import orr_terrain.ground.land_inputs;

/// Heights along a side of a tile, without those it repeats from its neighbors.
[Host] public static const uint TILE_SIDE = 512;
/// The rows of its neighbors' heights on each side of it that its spline reads.
[Host] public static const uint TILE_RIM = 2;
/// Heights along a side as they lie in memory.
[Host] public static const uint TILE_ROW = TILE_SIDE + 2 * TILE_RIM;
/// The most levels of tiles, and tiles along the side of the finest.
[Host] public static const uint TILE_LEVELS = 15;

/// The tiles on the GPU: `HeightTiles` of the crate's Rust API fills them in. Every tile that is there
/// has those of the coarser levels over it there too.
public struct HeightTiles
{
    float* heights;  ///< m, a tile after another by slot, each by rows
    uint2* slopes;   ///< beside each height, how much the land rises per m along x and z over its square on average, and the square of that; four halves
    uint2* table;    ///< the tiles there are, hashed by level and place: `tile_key` or 0, and the slot
    uint64_t rate;   ///< heights in a m of the finest level, times 2^32
    int corner_x;    ///< m: where the square starts in the world
    int corner_z;    ///< m
    float per_meter; ///< heights in a m, rounded
    uint levels;     ///< of tiles, the last of which is one tile
    uint mask;       ///< entries of the table less one, a power of two of them
    uint _pad;       ///< zero
}

/// A point of the tiles: where the finest tile that has it at a step lies in memory, and where in it.
public struct TilePoint
{
    uint slot;   ///< the tile's, below the capacity the app gave; its own maps may lie by it
    uint level;  ///< the tile's
    int2 cell;   ///< the height whose square holds the point, from the tile's first
    float2 rest; ///< how far across that square it lies, 0 to 1
    bool found;  ///< false off the square, where the rest is unset
}

/// What a tile's entry of the table says it is; never 0.
public uint tile_key(uint level, uint2 tile)
{
    return (level + 1) << 28 | tile.y << 14 | tile.x;
}

// The slot of the tile of level `level` or the next coarser there is that has `p`, a point in the finest
// level's heights.
TilePoint find_tile(HeightTiles t, MapPoint p, uint level)
{
    TilePoint o = TilePoint();
    if (any(p.cell < 0) || any(p.cell >= int(TILE_SIDE << (t.levels - 1))))
        return o;
    for (uint l = level; l < t.levels; l++)
    {
        MapPoint at = p.coarser(l);
        uint2 tile = uint2(at.cell) / TILE_SIDE;
        uint key = tile_key(l, tile);
        for (uint k = pcg(key) & t.mask;; k = (k + 1) & t.mask)
        {
            uint2 entry = t.table[k];
            if (entry.x == key)
            {
                o = { entry.y, l, at.cell - int2(tile * TILE_SIDE), at.rest, true };
                return o;
            }
            if (entry.x == 0)
                break;
        }
    }
    return o;
}

// How coarse the heights are that show at `step` m, in levels.
float tile_level(HeightTiles t, float step)
{
    return clamp(log2(max(step * t.per_meter, 1.0)), 0.0, float(t.levels - 1));
}

MapPoint point_on_tiles(HeightTiles t, int3 origin, float2 xz)
{
    return point_in_values(t.rate, t.per_meter, origin.xz - int2(t.corner_x, t.corner_z), xz);
}

/// The finest tile over the point `xz` of the ground's space whose heights are no closer together than
/// `step` m, the ground's origin lying at `origin` in the world, or the next coarser there is.
public TilePoint tile_point(HeightTiles t, int3 origin, float2 xz, float step)
{
    return find_tile(t, point_on_tiles(t, origin, xz), uint(tile_level(t, step)));
}

/// Where the height at `cell` of the tile in slot `slot` lies in memory; up to `TILE_RIM` past its sides.
public uint tile_index(uint slot, int2 cell)
{
    uint2 at = uint2(cell + int(TILE_RIM));
    return (slot * TILE_ROW + at.y) * TILE_ROW + at.x;
}

// The surface of the tile at `p`: the height in x, and how much it rises per m along x and z.
float3 tile_surface(HeightTiles t, TilePoint p)
{
    int2 back = int2(p.rest < 0.5);
    float2 at = p.rest - 0.5 + float2(back);
    int2 first = p.cell - back - 1;
    float4 wx, dx, wz, dz;
    spline(at.x, wx, dx);
    spline(at.y, wz, dz);
    float3 sum = float3(0.0);
    [unroll]
    for (uint j = 0; j < 4; j++)
    {
        uint from = tile_index(p.slot, first + int2(0, j));
        float4 row = float4(t.heights[from], t.heights[from + 1], t.heights[from + 2], t.heights[from + 3]);
        float along = dot(row, wx);
        sum += float3(along * wz[j], dot(row, dx) * wz[j], along * dz[j]);
    }
    return float3(sum.x, sum.yz * (t.per_meter * exp2(-float(p.level))));
}

/// The surface of the tiles at the point `xz` of the ground's space, the ground's origin lying at
/// `origin` in the world, read no finer than `step` m. Off their square it is level at 0.
public LandHeight tiles_surface(HeightTiles t, int3 origin, float2 xz, float step)
{
    float level = tile_level(t, step);
    MapPoint at = point_on_tiles(t, origin, xz);
    TilePoint p = find_tile(t, at, uint(level));
    if (!p.found)
        return { -float(origin.y), float2(0.0) };
    float3 s = tile_surface(t, p);
    // A tile coarser than the step asks for shows whole.
    float over = level - float(p.level);
    if (over > 0.0)
        s = lerp(s, tile_surface(t, find_tile(t, at, p.level + 1)), over);
    return { s.x - float(origin.y), s.yz };
}

// What the squares about `p` hold of the slopes of its tile, mixed between their middles.
float3 tile_slopes(HeightTiles t, TilePoint p)
{
    int2 back = int2(p.rest < 0.5);
    float2 at = p.rest - 0.5 + float2(back);
    float3 sum = float3(0.0);
    for (uint k = 0; k < 4; k++)
    {
        float share = ((k & 1) != 0 ? at.x : 1.0 - at.x) * ((k & 2) != 0 ? at.y : 1.0 - at.y);
        sum += share * unpack_half4x16(t.slopes[tile_index(p.slot, p.cell - back + int2(k & 1, k >> 1))]).xyz;
    }
    return sum;
}

/// How far the land's slopes about the point `xz` of the ground's space stray from `slope`, squared and
/// averaged over about `step` m, the ground's origin lying at `origin` in the world: what
/// `tiles_surface` at that step leaves out of them.
public float tiles_strays(HeightTiles t, int3 origin, float2 xz, float step, float2 slope)
{
    // Heights a step apart show slopes no finer than that: none are left out where the finest are wider.
    float level = log2(max(step * t.per_meter, 1.0));
    if (level <= 0.0)
        return 0.0;
    level = min(level, float(t.levels - 1));
    MapPoint at = point_on_tiles(t, origin, xz);
    TilePoint p = find_tile(t, at, uint(level));
    if (!p.found)
        return 0.0;
    float over = max(level - float(p.level), 0.0);
    // The finest come in as the step grows from their own width to twice that.
    float shown = p.level == 0 ? 0.0 : 1.0 - over;
    float3 seen = shown > 0.0 ? shown * tile_slopes(t, p) : float3(0.0);
    if (over > 0.0)
    {
        shown += over;
        seen += over * tile_slopes(t, find_tile(t, at, p.level + 1));
    }
    return strays_of(seen, shown, slope);
}
