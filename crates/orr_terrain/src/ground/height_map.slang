/// Heights over a square of the world, for a `Land` to read: a smooth surface at any step.
module height_map;

import orr_shaders.abi;
import orr_shaders.packing;
import orr_terrain.ground.land_inputs;

/// A height map: `HeightMap` of the crate's Rust API fills it in. Its heights lie in levels, each half
/// as fine as the one before, and each level in blocks of 4 by 4.
public struct HeightMap
{
    float* heights;  ///< m
    uint2* slopes;   ///< beside each height, how much the finest surface rises per m along x and z over its square on average, and the square of that; four halves
    int corner_x;    ///< m: where the square starts in the world
    int corner_z;    ///< m
    uint64_t rate;   ///< heights in a m of the finest level, times 2^32
    float per_meter; ///< the same, rounded
    uint side;       ///< heights along a side of the finest level
    uint levels;     ///< how many levels there are
    uint _pad;       ///< zero
}

/// Where the value `at` of level `level` lies in a map of levels like a height map's, `side` values
/// wide at its finest.
public uint map_index(uint side, uint level, uint2 at)
{
    uint wide = side >> level;
    uint finer = (side * side - wide * wide) / 3 * 4;
    uint2 block = at >> 2;
    return finer + (((block.y * (wide >> 2) + block.x) << 4) | ((at.y & 3) << 2) | (at.x & 3));
}

/// A point of a map in its values, exact anywhere on it: value 0 lies over 0 to 1.
public struct MapPoint
{
    int2 cell;   ///< the value whose square holds it, which may lie off the map
    float2 rest; ///< how far across that square it lies, 0 to 1

    /// The same point in the values of level `level`.
    MapPoint coarser(uint level)
    {
        MapPoint p;
        p.cell = cell >> int(level);
        p.rest = (float2(cell - (p.cell << int(level))) + rest) * exp2(-float(level));
        return p;
    }
}

// Where `whole + rest` m from a map's corner lies in its values, of which `rate` steps of 2^-32, about
// `per_meter`, lie in a m.
void placed(uint64_t rate, float per_meter, int whole, float rest, out int cell, out float in_cell)
{
    // Whole meters go in whole steps of 2^-32 of a value, so that nothing is lost far from the corner.
    int64_t at = int64_t(whole) * int64_t(rate);
    float place = float(uint(at & 0xffffffffLL)) * exp2(-32.0) + rest * per_meter;
    float below = floor(place);
    cell = int(at >> 32) + int(below);
    in_cell = place - below;
}

/// The point `xz` of the ground's space, whose origin lies `origin` m from a map's corner, in its values,
/// of which `rate` steps of 2^-32, about `per_meter`, lie in a m.
public MapPoint point_in_values(uint64_t rate, float per_meter, int2 origin, float2 xz)
{
    float2 below = floor(xz);
    int2 whole = origin + int2(below);
    MapPoint p;
    placed(rate, per_meter, whole.x, xz.x - below.x, p.cell.x, p.rest.x);
    placed(rate, per_meter, whole.y, xz.y - below.y, p.cell.y, p.rest.y);
    return p;
}

/// The point `xz` of the ground's space on `map`, the ground's origin lying at `origin` in the world.
public MapPoint map_point(HeightMap map, int2 origin, float2 xz)
{
    return point_in_values(map.rate, map.per_meter, origin - int2(map.corner_x, map.corner_z), xz);
}

/// The weights of the four values about a point `t` past the second of them, and how fast they change:
/// a uniform cubic B-spline.
public void spline(float t, out float4 weights, out float4 rates)
{
    float s = 1.0 - t;
    weights = float4(s * s * s, 4.0 + t * t * (3.0 * t - 6.0), 4.0 + s * s * (3.0 * s - 6.0), t * t * t) / 6.0;
    rates = 0.5 * float4(-s * s, t * (3.0 * t - 4.0), s * (4.0 - 3.0 * s), t * t);
}

/// The surface of level `level`: the height in x, and how much it rises per value along x and z.
public float3 level_surface(HeightMap map, MapPoint p, uint level)
{
    MapPoint at = p.coarser(level);
    int2 back = int2(at.rest < 0.5);
    float2 t = at.rest - 0.5 + float2(back);
    int2 first = at.cell - back - 1;
    float4 wx, dx, wz, dz;
    spline(t.x, wx, dx);
    spline(t.y, wz, dz);
    int last = int(map.side >> level) - 1;
    float3 sum = float3(0.0);
    [unroll]
    for (uint j = 0; j < 4; j++)
    {
        float4 row;
        [unroll]
        for (uint i = 0; i < 4; i++)
            row[i] = map.heights[map_index(map.side, level, uint2(clamp(first + int2(i, j), 0, last)))];
        float along = dot(row, wx);
        sum += float3(along * wz[j], dot(row, dx) * wz[j], along * dz[j]);
    }
    return float3(sum.x, sum.yz * exp2(-float(level)));
}

/// The surface of `map` at the point `xz` of the ground's space, the ground's origin lying at `origin`
/// in the world, read no finer than `step` m. Past its edges it goes on level.
public LandHeight height_surface(HeightMap map, int3 origin, float2 xz, float step)
{
    MapPoint p = map_point(map, origin.xz, xz);
    float level = clamp(log2(max(step * map.per_meter, 1.0)), 0.0, float(map.levels - 1));
    uint finer = uint(level);
    float3 s = level_surface(map, p, finer);
    float over = level - float(finer);
    if (over > 0.0)
        s = lerp(s, level_surface(map, p, finer + 1), over);
    return { s.x - float(origin.y), s.yz * map.per_meter };
}

// What the squares about `p` hold of the slopes of level `level`, mixed between their middles. There is
// none past the edges, where the surface is level.
float3 level_slopes(HeightMap map, MapPoint p, uint level)
{
    MapPoint at = p.coarser(level);
    int2 back = int2(at.rest < 0.5);
    float2 t = at.rest - 0.5 + float2(back);
    float3 sum = float3(0.0);
    for (uint k = 0; k < 4; k++)
    {
        int2 cell = at.cell - back + int2(k & 1, k >> 1);
        if (any(cell < 0) || any(cell >= int(map.side >> level)))
            continue;
        float share = ((k & 1) != 0 ? t.x : 1.0 - t.x) * ((k & 2) != 0 ? t.y : 1.0 - t.y);
        sum += share * unpack_half4x16(map.slopes[map_index(map.side, level, uint2(cell))]).xyz;
    }
    return sum;
}

/// How far the slopes of `map` about the point `xz` of the ground's space stray from `slope`, squared and
/// averaged over about `step` m, the ground's origin lying at `origin` in the world: what
/// `height_surface` at that step leaves out of them. None at a step the finest heights show.
public float height_strays(HeightMap map, int3 origin, float2 xz, float step, float2 slope)
{
    float level = clamp(log2(max(step * map.per_meter, 1.0)), 0.0, float(map.levels - 1));
    MapPoint p = map_point(map, origin.xz, xz);
    uint finer = uint(level);
    float over = level - float(finer);
    float3 seen = float3(0.0);
    float shown = 0.0;
    if (finer > 0)
    {
        shown = 1.0 - over;
        seen = shown * level_slopes(map, p, finer);
    }
    if (over > 0.0)
    {
        shown += over;
        seen += over * level_slopes(map, p, finer + 1);
    }
    return strays_of(seen, shown, slope);
}

/// How far slopes stray from `slope`, `seen` being their mean and the mean of their squares, times how
/// much of them counts, `shown`.
public float strays_of(float3 seen, float shown, float2 slope)
{
    // The halves' rounding may leave it under 0.
    return max(seen.z - 2.0 * dot(seen.xy, slope) + shown * dot(slope, slope), 0.0);
}

/// The lowest and the highest that the surface of `map` may lie, at its finest, over the square `lo` to
/// `hi` of the ground's space, the ground's origin lying at `origin` in the world, as x and y. It reads
/// every height about the square.
public float2 height_span(HeightMap map, int3 origin, float2 lo, float2 hi)
{
    // A spline lies between the values it goes by.
    int2 first = map_point(map, origin.xz, lo).cell - 2;
    int2 last = map_point(map, origin.xz, hi).cell + 2;
    int end = int(map.side) - 1;
    float2 span = map.heights[map_index(map.side, 0, uint2(clamp(first, 0, end)))];
    for (int z = first.y; z <= last.y; z++)
    {
        for (int x = first.x; x <= last.x; x++)
        {
            float at = map.heights[map_index(map.side, 0, uint2(clamp(int2(x, z), 0, end)))];
            span = float2(min(span.x, at), max(span.y, at));
        }
    }
    return span - float(origin.y);
}

/// Whether any of the square `lo` to `hi` of the ground's space lies on `map`.
public bool on_height_map(HeightMap map, int2 origin, float2 lo, float2 hi)
{
    float wide = float(map.side) / map.per_meter;
    float2 corner = float2(int2(map.corner_x, map.corner_z) - origin);
    return all(hi > corner) && all(lo < corner + wide);
}
