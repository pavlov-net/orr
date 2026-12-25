// A field of grass as its kernel and the blades' surface read it: a frame's settings, how the
// wind leans its blades and what stands at a blade's root. Every position is in the field's
// space: m from its origin, a world point near the eye that moves in whole tiles.
module blades;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_terrain.grass.clearing;
import orr_terrain.grass.inputs;
import orr_terrain.grass.noise;
import orr_terrain.grass.palette;
__exported import orr_terrain_site.site;

// Patches stand in staggered rows: this many m apart along a row, and rows this many quarters of
// a m apart, times the patches' size (`Tile`).
[Host]
public static const uint SPACING = 2;
[Host]
public static const uint ROW_QUARTERS = 7;
// Blades are rooted at the centers of a lattice's cells, this many a side, which spans a square of
// this many m, times the patch's size, about its middle. Where a blade is rooted is all a mesh
// holds of it beside its shape, as it is all a foliage card records, so its cell gives the rest:
// its place in its block of cells is its threshold.
[Host]
public static const uint ROOT_CELLS = 4096;
[Host]
public static const uint ROOT_BLOCK = 16;
[Host]
public static const uint ROOT_SPAN = 6;
// The side of a clearing table's tile, m.
[Host]
public static const uint CLEARING_TILE = 8;

// The copies a tile has of its patch, the first from transform `PIECES * slot` of its slot in the
// field's tiles on, of which the kernel shows what the cover there takes: all
// its blades; all of them, tested one by one as rays meet them; and the half, the quarter and the
// eighth of them with the lowest, the next and the next thresholds.
[Host]
public static const uint PIECES = 5;
public static const uint PIECE_WHOLE = 0;
public static const uint PIECE_TESTED = 1;
public static const uint PIECE_HALF = 2;
public static const uint PIECE_QUARTER = 3;
public static const uint PIECE_EIGHTH = 4;

/// A patch of blades where it stands.
public struct Tile
{
    public float x;             ///< m: its middle, in the field's space
    public float z;
    public float turn;          ///< rad about the up axis
    public float size;          ///< how many times larger it stands than it is cooked; 0: no patch
    public float reach;         ///< m: how far from its middle a blade may be rooted
    public float share;         ///< 0 to 1: how many of its blades stand beside other sizes' over full cover
}

// Where a blade is rooted, from its patch's middle, x and z, in the space it is cooked in, of its
// place `uv` over the lattice.
public float2 patch_root(float2 uv)
{
    return (uv - 0.5) * float(ROOT_SPAN);
}

// The random seed of the blade rooted at `uv`.
public uint blade_seed(float2 uv)
{
    uint2 cell = uint2(uv * float(ROOT_CELLS));
    return cell.y * ROOT_CELLS + cell.x;
}

// The survival threshold of the blade rooted at `uv` where the cover is partial, uniform in 0
// to 1.
public float blade_threshold(float2 uv)
{
    uint2 place = uint2(uv * float(ROOT_CELLS)) % ROOT_BLOCK;
    return (float(place.y * ROOT_BLOCK + place.x) + 0.5) / float(ROOT_BLOCK * ROOT_BLOCK);
}

/// The wind over a field at one time.
public struct Breeze
{
    public float2 lean;         ///< m a blade leans in x and z per m of its height, between gusts
    public float2 gusts;        ///< the origin's place on the lattice of the gusts, in cells
    public float2 ripples;      ///< and on the finer one of the ripples in them
    public float gustiness;     ///< 0 to 1: the share of the lean gusts add and take
}

/// A frame of a field of grass.
public struct Field
{
    public uint64_t site;       ///< what the site's calls get as `data`
    public Tile* tiles;         ///< by slot, a copy's user tag
    public PaletteEntry* palettes;
    public ClearingTile* clearings;
    public float* profiles;
    public uint group;          ///< the transform group of its patches, anchored at its origin
    public uint tile_count;
    public int origin_x;        ///< m: the origin in the world, a multiple of 64
    public int origin_z;
    public float world_y;       ///< m: the origin's height in the world
    public Breeze wind;         ///< this frame's
    public Breeze wind_before;  ///< the last frame's
    public float gust_scale;    ///< cells of the gusts' lattice per m
    public float ripple_scale;  ///< and of the ripples'
    public float unevenness;    ///< the share of their height stands grow taller and shorter by across the field
    public float uneven_scale;  ///< 1 over the m from a tall stand to a short one
    public uint palette_count;
    public uint clearing_side;  ///< a power of two
    public uint profile_rows;
    public uint profile_stride;
    public uint profile_table;  ///< which table the rows are: a clearing laid with another's profile is not capped
    public float tallest;       ///< m: the height of the tallest blade before its place scales it
    public uint _pad0;
}

// Where the point `xz` lies in the world, as the noises read it: exact to f32's step at that
// distance from the world's origin.
public float2 field_world(Field* f, float2 xz)
{
    return float2(int2(f.origin_x, f.origin_z)) + xz;
}

// How far a blade at `xz` leans in x and z per m of its height in the wind `b`: steadily
// downwind, more and less and a little to the sides as the gusts and their ripples pass.
public float2 wind_lean(Field* f, Breeze b, float2 xz)
{
    float2 gusts = b.gusts + xz * f.gust_scale;
    float2 ripples = b.ripples + xz * f.ripple_scale;
    float along = 0.75 * gust_noise(gusts, 0x1d3bu) + 0.25 * gust_noise(ripples, 0x7a15u);
    float aside = 0.25 * gust_noise(gusts, 0x4c9fu);
    return b.lean + b.gustiness * (along * b.lean + aside * float2(-b.lean.y, b.lean.x));
}

// How much taller than their settings the blades of the patch at `xz` stand.
public float stand_unevenness(Field* f, float2 xz)
{
    return 1.0 + f.unevenness * (2.0 * uniform_noise(field_world(f, xz) * f.uneven_scale) - 1.0);
}

// The clearing table's tile about `xz`, and `xz` from its first corner.
int2 clearing_tile(Field* f, float2 xz, out float2 within)
{
    float2 tile = floor(xz / float(CLEARING_TILE));
    within = xz - tile * float(CLEARING_TILE);
    return int2(f.origin_x, f.origin_z) / int(CLEARING_TILE) + int2(tile);
}

ClearingTile* clearings_of(Field* f, int2 tile)
{
    uint2 place = uint2(tile) & (f.clearing_side - 1);
    return f.clearings + (place.y * f.clearing_side + place.x);
}

// Whether a clearing reaches the square `lo` to `hi`.
public bool any_clearing(Field* f, float2 lo, float2 hi)
{
    float2 within;
    int2 first = clearing_tile(f, lo, within);
    int2 last = clearing_tile(f, hi, within);
    for (int z = first.y; z <= last.y; z++)
    {
        for (int x = first.x; x <= last.x; x++)
        {
            ClearingTile* t = clearings_of(f, int2(x, z));
            if (t.tile_x != x || t.tile_z != z)
                continue;
            float2 corner = float2(int2(x, z) * int(CLEARING_TILE) - int2(f.origin_x, f.origin_z));
            for (uint i = 0; i < t.count; i++)
            {
                float2 center = corner + t.discs[i].center;
                float2 off = center - clamp(center, lo, hi);
                float reach = t.discs[i].reach;
                if (dot(off, off) < reach * reach)
                    return true;
            }
        }
    }
    return false;
}

// What the clearings at `xz` leave of grass `height` tall on ground at `ground`: x the share they
// let stand, y its height under their profiles.
public float2 clearings_at(Field* f, float2 xz, float ground, float height)
{
    float2 left = float2(1.0, height);
    float2 within;
    int2 tile = clearing_tile(f, xz, within);
    ClearingTile* t = clearings_of(f, tile);
    if (t.tile_x != tile.x || t.tile_z != tile.y)
        return left;
    Profiles profiles = { f.profiles, f.profile_rows, f.profile_stride, f.profile_table };
    for (uint i = 0; i < t.count; i++)
    {
        float2 offset = within - t.discs[i].center;
        float reach = t.discs[i].reach;
        if (dot(offset, offset) >= reach * reach)
            continue;
        Clearing c = t.discs[i];
        left = min(left, clearing_effect(profiles, c, offset, c.origin - (f.world_y + ground), height));
        if (left.x <= 0.0)
            break;
    }
    return left;
}
