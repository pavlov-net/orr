// Measures how finely the ground needs dicing (`detail.slang`), a ring at a time: `strays` how far
// the land and the relief on it are from what each length of segment draws of them, by itself, and
// `grade` what that takes of the ground around it.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_terrain.ground.detail;
import orr_terrain.ground.form;
import orr_terrain.ground.layers;

struct Root
{
    GroundGpu* ground;
    uint2* raw;    // `strays` for `grade`, as the table without its half detail
    uint2* detail; // the table
    uint rings;    // the rings to measure, a bit each
    uint _pad;
}
ORR_ROOT(Root);

static const uint PATCHES = 16; // along a side of a ring
static const uint BLOCKS = 4;   // along a side of a patch
// Samples of the land along a side of a patch, and of a block, but for the last.
static const uint SAMPLES = 32;
static const uint BLOCK_SAMPLES = SAMPLES / BLOCKS;
static const uint ALONG = SAMPLES + 1;
// The levels the samples tell. A segment has to be longer than what lies between two of them.
static const uint SAMPLED = 5;
// m per m: how far segments cut into the sides of the stones they cross, over their length.
static const float SIDES = 0.4;
// How far off the ground may be without its stones, over what they are apart: where more may stray, the
// finest segments are too long for them to show.
static const float MISSED = STRAYS * GONE / SHADED;

// The bit of `mask` that has `n` set bits below it.
uint nth_bit(uint mask, uint n)
{
    for (uint k = 0; k < n; k++)
        mask &= mask - 1;
    return firstbitlow(mask);
}

// The height at `t` of a square with heights `h` at its corners, x first, drawn as two triangles:
// cut from its first corner to its last, and the other way. The dicing cuts squares both ways.
float2 drawn_height(float4 h, float2 t)
{
    float2 near = t.x > t.y ? t : t.yx;
    float first = h.x + ((t.x > t.y ? h.y : h.z) - h.x) * (near.x - near.y) + (h.w - h.x) * near.y;
    float2 off = 1.0 - t;
    float second = t.x + t.y < 1.0 ? h.x + (h.y - h.x) * t.x + (h.z - h.x) * t.y
                                   : h.w + (h.z - h.w) * off.x + (h.y - h.w) * off.y;
    return float2(first, second);
}

// The heights of the samples, then of the corners of each sampled level's squares, read as coarsely as
// the displacement reads them: that lies off the crests and dips a coarse reading smooths out.
static const uint HEIGHTS = ALONG * ALONG + 4 + 9 + 25 + 81 + 289;
groupshared float g_height[HEIGHTS];
groupshared uint g_strays[BLOCKS * BLOCKS * SAMPLED]; // f32 bits
groupshared uint g_lost[BLOCKS * BLOCKS * LEVELS];    // f32 bits

// One workgroup per patch of a ring, and per ring to measure.
[shader("compute")]
[numthreads(128, 1, 1)]
void strays(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    GroundGpu* g = root.ground;
    uint ring = nth_bit(root.rings, group.y);
    GroundRing r = g.rings[ring];
    uint2 patch = uint2(group.x % PATCHES, group.x / PATCHES);
    float2 corner = float2(r.at_x, r.at_z) + float2(patch) * r.wide;
    float apart = r.wide / float(SAMPLES);
    if (thread < BLOCKS * BLOCKS * SAMPLED)
        g_strays[thread] = 0;
    g_lost[thread] = 0;
    for (uint k = thread; k < HEIGHTS; k += 128)
    {
        uint at = k;
        uint side = ALONG;
        for (uint level = 0; at >= side * side; level++)
        {
            at -= side * side;
            side = (1u << level) + 1;
        }
        float step = r.wide / float(side - 1);
        g_height[k] = Land.height(g.land, corner + step * float2(at % side, at / side), step).height;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint k = thread; k < ALONG * ALONG; k += 128)
    {
        uint2 at = uint2(k % ALONG, k / ALONG);
        uint2 block = min(at / BLOCK_SAMPLES, uint2(BLOCKS - 1));
        uint before = ALONG * ALONG;
        for (uint level = 0; level < SAMPLED; level++)
        {
            uint wide = SAMPLES >> level;
            uint side = (1u << level) + 1;
            uint2 first = min(at / wide, uint2(side - 2));
            float2 t = float2(at - first * wide) / float(wide);
            uint from = before + first.y * side + first.x;
            before += side * side;
            float4 corners = float4(g_height[from], g_height[from + 1], g_height[from + side], g_height[from + side + 1]);
            float2 off = abs(g_height[k] - drawn_height(corners, t));
            InterlockedMax(g_strays[(block.y * BLOCKS + block.x) * SAMPLED + level], asuint(max(off.x, off.y)));
        }
    }
    // The relief at four points of each block, as what is lost of it over segments of each length.
    if (thread < 4 * BLOCKS * BLOCKS)
    {
        uint block = thread / 4;
        float2 place = float2(block % BLOCKS, block / BLOCKS) + 0.25 + 0.5 * float2(thread & 1, (thread >> 1) & 1);
        Roughness rough;
        float2 xz = corner + place * (r.wide / float(BLOCKS));
        GroundPoint p = ground_point(g, xz, apart, rough);
        float stones = rough.stones_apart(g, xz, 0.25 * r.wide / float(BLOCKS));
        LandCover c = p.cover;
        // Segments are measured along x and z, and what is lost of them along the ground.
        float steep = 1.0 / p.land.normal.y;
        for (uint level = 0; level < LEVELS; level++)
        {
            float length = steep * r.wide * exp2(-float(level));
            float shares = 0.0;
            float lost = 0.0;
            for (uint k = 0; k < LAND_LAYERS; k++)
            {
                float share = max(c.shares[k], 0.0);
                shares += share;
                if (share > 0.0)
                    lost += share * lost_variance(g.layers[c.layers[k]], length);
            }
            float off = 2.0 * sqrt(shares > 0.0 ? lost / shares : 0.0);
            // Segments longer than what is even of the blocks cut them off.
            float across = min(length / rough.even, 1.0);
            off += 0.5 * rough.apart * across * across;
            off += min(SIDES * length, MISSED * stones);
            InterlockedMax(g_lost[block * LEVELS + level], asuint(off));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (thread >= BLOCKS * BLOCKS)
        return;
    uint2 entry = uint2(0);
    float land = 0.0;
    float falls = 1.0;
    for (uint level = 0; level < LEVELS; level++)
    {
        if (level < SAMPLED)
        {
            float now = asfloat(g_strays[thread * SAMPLED + level]);
            // From a quarter each time the length halves, as of a smooth land, to as an even mix of
            // features of all sizes falls.
            falls = land > 0.0 ? clamp(now / land, 0.25, 0.71) : 0.25;
            land = now;
        }
        else
        {
            land *= falls;
        }
        entry = with_level(entry, level, error_byte(land + asfloat(g_lost[thread * LEVELS + level])));
    }
    uint2 at = patch * BLOCKS + uint2(thread % BLOCKS, thread / BLOCKS);
    root.raw[ring * DETAIL_SIDE * DETAIL_SIDE + at.y * DETAIL_SIDE + at.x] = entry;
}

// Blocks off as far as which a length of segment has to do for the next shorter ones, by level.
static const int REACH = 7;

// The level whose error at a block `off` blocks away level `level` has to allow for, or LEVELS for
// none: that of half the length as far off as the length itself, of a quarter half that farther,
// and so on.
uint level_off(uint level, uint off)
{
    uint reach = 0;
    for (uint k = level; k < LEVELS; k++)
    {
        if (off <= reach)
            return k;
        reach += BLOCKS >> k;
        if ((BLOCKS >> k) == 0)
            break;
    }
    return LEVELS;
}

// One thread per block of a ring, and a workgroup's worth of rows per ring to measure.
[shader("compute")]
[numthreads(64, 1, 1)]
void grade(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint ring = nth_bit(root.rings, group.y);
    uint2* raw = root.raw + ring * DETAIL_SIDE * DETAIL_SIDE;
    int2 at = int2(thread, group.x);
    uint most[LEVELS];
    for (uint k = 0; k < LEVELS; k++)
        most[k] = 0;
    for (int y = max(at.y - REACH, 0); y <= min(at.y + REACH, int(DETAIL_SIDE) - 1); y++)
    {
        for (int x = max(at.x - REACH, 0); x <= min(at.x + REACH, int(DETAIL_SIDE) - 1); x++)
        {
            uint off = uint(max(abs(x - at.x), abs(y - at.y)));
            uint2 entry = raw[y * int(DETAIL_SIDE) + x];
            for (uint k = 0; k < LEVELS; k++)
            {
                uint from = level_off(k, off);
                if (from < LEVELS)
                    most[k] = max(most[k], level_byte(entry, from));
            }
        }
    }
    uint2 entry = uint2(0);
    uint finer = 0;
    for (int k = int(LEVELS) - 1; k >= 0; k--)
    {
        // Longer segments are never better.
        finer = max(finer, most[k]);
        entry = with_level(entry, uint(k), finer);
    }
    root.detail[detail_index(ring, uint2(at), false)] = entry;
}

// The table at half its detail.
[shader("compute")]
[numthreads(64, 1, 1)]
void halve(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint ring = nth_bit(root.rings, group.y);
    uint2 at = uint2(thread % 32, group.x * 2 + thread / 32);
    uint2 entry = uint2(0);
    for (uint k = 0; k < LEVELS; k++)
    {
        uint most = 0;
        for (uint j = 0; j < 4; j++)
            most = max(most, level_byte(root.detail[detail_index(ring, 2 * at + uint2(j & 1, j >> 1), false)], k));
        entry = with_level(entry, k, most);
    }
    root.detail[detail_index(ring, at, true)] = entry;
}
