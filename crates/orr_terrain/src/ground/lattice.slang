/// Lattices over a plane of the world that are exact anywhere in it: a point is whole meters and
/// the rest, and what a lattice gives of it is relative to the lattice's own points, so nothing
/// read by it loses precision far from the world's zero.
module lattice;

import orr_shaders.math;
import orr_shaders.random;

/// A point of a plane in the world, in m.
public struct PlanePoint
{
    int2 whole;  ///< the whole meters below it
    float2 rest; ///< m past them, 0 to 1 but for rounding
}

/// `count` times `whole + rest`, as a whole number and the rest, `count` being below 2^12: exact
/// but for `count`'s own rounding to 2^-20.
public void scaled(int whole, float rest, float count, out int cells, out float in_cell)
{
    // In steps of 2^-20, which a product of whole meters keeps exactly.
    int64_t steps = int64_t(whole) * int64_t(count * 1048576.0 + 0.5);
    float place = float(uint(steps) & 0xfffff) * exp2(-20.0) + rest * count;
    float below = floor(place);
    cells = int(steps >> 20) + int(below);
    in_cell = place - below;
}

/// One of the three corners of the triangle of a hex lattice about a point.
public struct HexCorner
{
    int2 id;      ///< which corner of the lattice
    float2 away;  ///< m: from the corner to the point
    float weight; ///< how near it is, 0 to 1; the three add up to 1
}

/// The triangle of a hex lattice about a point.
public struct HexTriangle
{
    HexCorner corners[3]; ///< its corners
}

/// The corners about `p` of the lattice of equilateral triangles whose sides are `1 / per_meter` m.
public HexTriangle hex_triangle(PlanePoint p, float per_meter)
{
    // Rows of corners lie along x, each half a side farther along than the one before.
    static const float ROW = 1.1547005; // rows in a side
    int2 cell;
    float2 at;
    scaled(p.whole.x, p.rest.x, per_meter, cell.x, at.x);
    scaled(p.whole.y, p.rest.y, per_meter * ROW, cell.y, at.y);
    // Along a row from the corner that row counts from, `cell.y / 2` sides back.
    float along = at.x - 0.5 * float(cell.y & 1) - 0.5 * at.y;
    float back = floor(along);
    along -= back;
    int2 first = int2(cell.x - (cell.y >> 1) + int(back), cell.y);

    bool upper = along + at.y > 1.0;
    float side = 1.0 / per_meter;
    HexTriangle t;
    for (uint k = 0; k < 3; k++)
    {
        int2 step = k == 0 ? int2(upper ? 1 : 0) : k == 1 ? int2(1, 0) : int2(0, 1);
        float2 from = float2(along, at.y) - float2(step);
        t.corners[k].id = first + step;
        t.corners[k].away = side * float2(from.x + 0.5 * from.y, from.y / ROW);
        t.corners[k].weight = k == 0 ? (upper ? along + at.y - 1.0 : 1.0 - along - at.y)
            : k == 1 ? (upper ? 1.0 - at.y : along) : (upper ? 1.0 - along : at.y);
    }
    return t;
}

/// A hash of a lattice's corner, another for each `seed`.
public uint corner_hash(int2 id, uint seed)
{
    return pcg(uint(id.x) + pcg(uint(id.y) + pcg(seed)));
}

// The value at the corner `id` of a noise, -1 to 1.
float noise_corner(int2 id, uint seed)
{
    return 2.0 * pcg_float(corner_hash(id, seed)) - 1.0;
}

/// Smooth noise with a feature about every `1 / per_meter` m, -1 to 1 and 0 on average.
public float plane_noise(PlanePoint p, float per_meter, uint seed)
{
    int2 cell;
    float2 t;
    scaled(p.whole.x, p.rest.x, per_meter, cell.x, t.x);
    scaled(p.whole.y, p.rest.y, per_meter, cell.y, t.y);
    t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    float a = noise_corner(cell, seed);
    float b = noise_corner(cell + int2(1, 0), seed);
    float c = noise_corner(cell + int2(0, 1), seed);
    float d = noise_corner(cell + int2(1, 1), seed);
    return lerp(lerp(a, b, t.x), lerp(c, d, t.x), t.y);
}
