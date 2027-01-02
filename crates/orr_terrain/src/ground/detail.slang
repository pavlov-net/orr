// How finely the ground needs dicing where: for each block of a ring's patches, how far off the
// ground may be where it is diced to segments of each of LEVELS lengths, from as long as a patch,
// each half the one before. `measure.slang` makes the table and the displacement reads it.
//
// An entry holds what it takes for the ground around it too, the farther off the longer the
// segments, so that no patch is diced much finer along one side than along the next.
//
// A second table has how coarsely the land may be read: an entry holds too how far off the ground is
// with its land read no finer than each length. Beside a drop that takes the land finer than its dicing.
module detail;

import orr_shaders.abi;
import orr_shaders.math;
import orr_terrain.ground.layers;

/// Blocks along a side of a ring, four to a patch, and of the ring at half that detail: each of its
/// entries has the most of four.
[Host] public static const uint DETAIL_SIDE = 64;
[Host] public static const uint DETAIL_HALF = DETAIL_SIDE / 2;
// A ring's entries in one table.
static const uint TABLE_ENTRIES = DETAIL_SIDE * DETAIL_SIDE + DETAIL_HALF * DETAIL_HALF;
/// A ring's entries in both.
[Host] public static const uint DETAIL_ENTRIES = 2 * TABLE_ENTRIES;

public static const uint LEVELS = 8;
/// How much longer than the finest the segments are at least. A hit finds the ground's own normals and
/// layers whatever the triangles are, so they only have to be fine enough for its outlines and shadows.
public static const float SHADED = 1.5;
/// How far what the segments draw may be off the ground, over the longest they are where it is rough.
public static const float STRAYS = 0.25;
// An error is kept as steps of a 9th of its base 2 logarithm in a byte, from FINEST m.
static const float STEPS = 9.0;
static const float LEAST = -14.0;

// Error `e` in m as a byte.
public uint error_byte(float e)
{
    return uint(clamp(ceil(STEPS * (log2(max(e, exp2(LEAST))) - LEAST)), 0.0, 255.0));
}

public uint2 with_level(uint2 entry, uint level, uint byte)
{
    entry[level >> 2] |= byte << (8 * (level & 3));
    return entry;
}

public uint level_byte(uint2 entry, uint level)
{
    return (entry[level >> 2] >> (8 * (level & 3))) & 255;
}

// The entry of the table of ring `ring` at `at`, of the half detail with `half`: of how finely the
// ground is diced, or with `read` of how coarsely its land is read.
public uint detail_index(uint ring, bool read, uint2 at, bool half)
{
    uint within = half ? DETAIL_SIDE * DETAIL_SIDE + at.y * DETAIL_HALF + at.x : at.y * DETAIL_SIDE + at.x;
    return ring * DETAIL_ENTRIES + (read ? TABLE_ENTRIES : 0) + within;
}

// The finest ring that covers `xz`, or the last.
uint ring_at(GroundGpu* g, float2 xz)
{
    for (uint k = 0; k + 1 < g.ring_count; k++)
    {
        GroundRing r = g.rings[k];
        precise float2 from = xz - float2(r.at_x, r.at_z);
        float side = 0.25 * float(DETAIL_SIDE) * r.wide;
        if (all(from >= 0.0) && all(from < side))
            return k;
    }
    return g.ring_count - 1;
}

// The table about a point: the four entries it lies between.
struct DetailAbout
{
    uint2 corners[4]; // x first
    float2 t;         // from the first to the last
    float wide;       // m: of the ring's patches

    // The error of the segments of level `level`, as `error_byte` has it.
    float level(uint level)
    {
        precise float2 across = float2(level_byte(corners[0], level), level_byte(corners[2], level)) * (1.0 - t.x)
            + float2(level_byte(corners[1], level), level_byte(corners[3], level)) * t.x;
        precise float e = across.x * (1.0 - t.y) + across.y * t.y;
        return e;
    }

    // m: the longest length whose error is at most `error` m, or `longest` patches where that of a
    // patch is.
    float length_within(float error, float longest)
    {
        precise float most = STEPS * (log2(error) - LEAST);
        float coarser = 0.0;
        precise float at_level = 0.0;
        for (uint k = 0; k < LEVELS; k++)
        {
            at_level = level(k);
            if (at_level <= most)
            {
                if (k == 0)
                    return longest * wide;
                // Between the two lengths whose errors lie about it.
                precise float longer = (most - at_level) / (coarser - at_level);
                precise float found = wide * exp2(longer - float(k));
                return found;
            }
            coarser = at_level;
        }
        // Finer than the table goes, the error falls as the length does.
        precise float finest = wide * exp2((most - at_level) / STEPS - float(LEVELS - 1));
        return finest;
    }
}

// The table about `xz` for an edge `length` m long, as `detail_index` has `read`: what the patches on
// both sides of it hold as far off as it is long to each side.
DetailAbout detail_about(GroundGpu* g, bool read, float2 xz, float length)
{
    uint ring = ring_at(g, xz);
    GroundRing r = g.rings[ring];
    bool half = length > 0.5 * r.wide;
    int side = int(half ? DETAIL_HALF : DETAIL_SIDE);
    precise float2 at = (xz - float2(r.at_x, r.at_z)) / r.wide * (half ? 2.0 : 4.0) - 0.5;
    float2 below = floor(at);
    precise float2 t = at - below;
    int2 first = clamp(int2(below), 0, side - 1);
    int2 next = clamp(int2(below) + 1, 0, side - 1);
    DetailAbout d;
    d.t = t;
    d.wide = r.wide;
    for (uint k = 0; k < 4; k++)
        d.corners[k] = g.detail[detail_index(ring, read, uint2((k & 1) != 0 ? next.x : first.x, (k & 2) != 0 ? next.y : first.y), half)];
    return d;
}

// m: how long the segments may be along an edge `length` m long about `xz` for the ground to be
// within `error` m of what they draw. It goes by the edge's middle and length alone and its
// arithmetic is exact, so the patches on both sides of it get the same bits.
public float detail_segment(GroundGpu* g, float2 xz, float length, float error)
{
    // No edge of a patch is twice as long as the patch is wide.
    return detail_about(g, false, xz, length).length_within(error, 2.0);
}

// m: how coarsely the land may be read at `xz` for the ground to be within `error` m of what is read.
public float detail_step(GroundGpu* g, float2 xz, float error)
{
    return detail_about(g, true, xz, 0.0).length_within(error, 1.0);
}

// m: how far off the ground may be from what segments `length` m long about `xz` draw of it with its
// land read as coarsely, no longer than a patch. As exact as `detail_segment`.
public float detail_error(GroundGpu* g, float2 xz, float length)
{
    DetailAbout d = detail_about(g, true, xz, length);
    precise float level = clamp(log2(d.wide / length), 0.0, float(LEVELS - 1));
    uint k = min(uint(level), LEVELS - 2);
    precise float e = lerp(d.level(k), d.level(k + 1), level - float(k));
    precise float off = exp2(e / STEPS + LEAST);
    return off;
}
