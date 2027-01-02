// Measures how finely the ground needs dicing and its land reading (`detail.slang`), a ring at a time:
// `strays` how far the land and the relief on it are from what each length of segment draws of them, by
// itself, and `grade` what that takes of the ground around it. A ring is measured past its border as
// far as `grade` looks, so that what lies just outside it counts.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_terrain.ground.detail;
import orr_terrain.ground.form;
import orr_terrain.ground.layers;

struct Root
{
    GroundGpu* ground;
    uint2* raw;    // `strays` for `grade`: entries of the two tables, `raw_index`
    uint2* detail; // the tables
    uint rings;    // the rings to measure, a bit each
    uint _pad;
}
ORR_ROOT(Root);

static const uint BLOCKS = 4; // along a side of a patch
// Patches past each border of a ring that are measured with it.
static const uint MARGIN = 2;
/// Patches along a side of what is measured of a ring.
[Host] static const uint MEASURED_SIDE = DETAIL_SIDE / BLOCKS + 2 * MARGIN;
/// What `strays` has of a ring: an entry for each block in each table.
[Host] static const uint RAW_ENTRIES = 2 * (MEASURED_SIDE * BLOCKS) * (MEASURED_SIDE * BLOCKS);
// Samples of the land along a side of a patch, and of a block, but for the last.
static const uint SAMPLES = 32;
static const uint BLOCK_SAMPLES = SAMPLES / BLOCKS;
static const uint ALONG = SAMPLES + 1;
// The levels the samples tell. A segment has to be longer than what lies between two of them.
static const uint SAMPLED = 5;
// The corners of the squares as wide as each of those, 2^level + 1 along a side.
static const uint CORNERS = 4 + 9 + 25 + 81 + 289;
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

// Where the entry of block `at` of a ring lies in `raw`, from the ring's first block: of the table of
// how coarsely its land is read with `read`.
uint raw_index(uint ring, bool read, int2 at)
{
    uint2 from = uint2(at + int(MARGIN * BLOCKS));
    return ring * RAW_ENTRIES + (read ? RAW_ENTRIES / 2 : 0) + from.y * MEASURED_SIDE * BLOCKS + from.x;
}

// An entry of the errors of a block's segments of the sampled lengths, and of the shorter ones as they
// go on.
struct Falling
{
    float error;
    float falls;

    // The error of the next level: `now` where it is sampled.
    [mutating]
    float next(uint level, float now)
    {
        if (level < SAMPLED)
        {
            // From a quarter each time the length halves, as of a smooth land, to as an even mix of
            // features of all sizes falls.
            falls = error > 0.0 ? clamp(now / error, 0.25, 0.71) : 0.25;
            error = now;
        }
        else
        {
            error *= falls;
        }
        return error;
    }
}

groupshared float g_height[ALONG * ALONG];
groupshared float g_corners[CORNERS]; // the land read as coarsely as the squares are wide
groupshared uint g_strays[BLOCKS * BLOCKS * SAMPLED]; // f32 bits
groupshared uint g_read[BLOCKS * BLOCKS * SAMPLED];   // f32 bits: with the land of `g_corners`
groupshared uint g_lost[BLOCKS * BLOCKS * LEVELS];    // f32 bits

// One workgroup per patch measured of a ring, and per ring to measure.
[shader("compute")]
[numthreads(128, 1, 1)]
void strays(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    GroundGpu* g = root.ground;
    uint ring = nth_bit(root.rings, group.y);
    GroundRing r = g.rings[ring];
    int2 patch = int2(group.x % MEASURED_SIDE, group.x / MEASURED_SIDE) - int(MARGIN);
    float2 corner = float2(r.at_x, r.at_z) + float2(patch) * r.wide;
    float apart = r.wide / float(SAMPLES);
    if (thread < BLOCKS * BLOCKS * SAMPLED)
    {
        g_strays[thread] = 0;
        g_read[thread] = 0;
    }
    g_lost[thread] = 0;
    // One loop keeps this to one copy of the app's code.
    for (uint k = thread; k < ALONG * ALONG + CORNERS; k += 128)
    {
        uint at = k;
        uint across = ALONG;
        float step = apart;
        if (k >= ALONG * ALONG)
        {
            at -= ALONG * ALONG;
            across = 2;
            step = r.wide;
            while (at >= across * across)
            {
                at -= across * across;
                across = 2 * across - 1;
                step *= 0.5;
            }
        }
        float height = Land.height(g.land, corner + step * float2(at % across, at / across), step).height;
        if (k < ALONG * ALONG)
            g_height[k] = height;
        else
            g_corners[k - ALONG * ALONG] = height;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint k = thread; k < ALONG * ALONG; k += 128)
    {
        uint2 at = uint2(k % ALONG, k / ALONG);
        uint2 block = min(at / BLOCK_SAMPLES, uint2(BLOCKS - 1));
        uint before = 0;
        for (uint level = 0; level < SAMPLED; level++)
        {
            uint wide = SAMPLES >> level;
            uint2 square = min(at / wide, uint2((1u << level) - 1));
            uint2 first = square * wide;
            float2 t = float2(at - first) / float(wide);
            uint from = first.y * ALONG + first.x;
            float4 corners = float4(g_height[from], g_height[from + wide], g_height[from + wide * ALONG], g_height[from + wide * ALONG + wide]);
            float2 off = abs(g_height[k] - drawn_height(corners, t));
            uint into = (block.y * BLOCKS + block.x) * SAMPLED + level;
            InterlockedMax(g_strays[into], asuint(max(off.x, off.y)));
            uint across = (1u << level) + 1;
            from = before + square.y * across + square.x;
            corners = float4(g_corners[from], g_corners[from + 1], g_corners[from + across], g_corners[from + across + 1]);
            off = abs(g_height[k] - drawn_height(corners, t));
            InterlockedMax(g_read[into], asuint(max(off.x, off.y)));
            before += across * across;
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
    uint2 dice = uint2(0);
    uint2 read = uint2(0);
    Falling strayed = Falling();
    Falling blurred = Falling();
    // The samples are blurred too: by no more than land read twice as coarsely strays from them, as
    // where the land bends the blur halves with the step, and elsewhere it falls faster.
    float samples = asfloat(g_read[thread * SAMPLED + SAMPLED - 1]);
    for (uint level = 0; level < LEVELS; level++)
    {
        uint from = thread * SAMPLED + min(level, SAMPLED - 1);
        float lost = asfloat(g_lost[thread * LEVELS + level]);
        dice = with_level(dice, level, error_byte(strayed.next(level, asfloat(g_strays[from])) + lost));
        read = with_level(read, level, error_byte(blurred.next(level, asfloat(g_read[from]) + samples) + lost));
    }
    int2 at = patch * int(BLOCKS) + int2(thread % BLOCKS, thread / BLOCKS);
    root.raw[raw_index(ring, false, at)] = dice;
    root.raw[raw_index(ring, true, at)] = read;
}

// Blocks off as far as which a length of segment has to do for the next shorter ones, by level: no
// farther than a ring is measured past its border.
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
    int2 at = int2(thread, group.x);
    uint most[LEVELS];
    uint blurred[LEVELS];
    for (uint k = 0; k < LEVELS; k++)
    {
        most[k] = 0;
        blurred[k] = 0;
    }
    for (int y = -REACH; y <= REACH; y++)
    {
        for (int x = -REACH; x <= REACH; x++)
        {
            uint off = uint(max(abs(x), abs(y)));
            uint2 entry = root.raw[raw_index(ring, false, at + int2(x, y))];
            for (uint k = 0; k < LEVELS; k++)
            {
                uint from = level_off(k, off);
                if (from < LEVELS)
                    most[k] = max(most[k], level_byte(entry, from));
            }
            // A point goes by entries of the blocks beside its own too.
            if (off > 1)
                continue;
            entry = root.raw[raw_index(ring, true, at + int2(x, y))];
            for (uint k = 0; k < LEVELS; k++)
                blurred[k] = max(blurred[k], level_byte(entry, k));
        }
    }
    uint2 dice = uint2(0);
    uint2 read = uint2(0);
    uint finer = 0;
    uint sharper = 0;
    for (int k = int(LEVELS) - 1; k >= 0; k--)
    {
        // Longer segments are never better.
        finer = max(finer, most[k]);
        dice = with_level(dice, uint(k), finer);
        sharper = max(max(sharper, blurred[k]), finer);
        read = with_level(read, uint(k), sharper);
    }
    root.detail[detail_index(ring, false, uint2(at), false)] = dice;
    root.detail[detail_index(ring, true, uint2(at), false)] = read;
}

// The tables at half their detail.
[shader("compute")]
[numthreads(64, 1, 1)]
void halve(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint ring = nth_bit(root.rings, group.y);
    uint2 at = uint2(thread % 32, group.x * 2 + thread / 32);
    for (uint table = 0; table < 2; table++)
    {
        bool read = table == 1;
        uint2 entry = uint2(0);
        for (uint k = 0; k < LEVELS; k++)
        {
            uint most = 0;
            for (uint j = 0; j < 4; j++)
                most = max(most, level_byte(root.detail[detail_index(ring, read, 2 * at + uint2(j & 1, j >> 1), false)], k));
            entry = with_level(entry, k, most);
        }
        root.detail[detail_index(ring, read, at, true)] = entry;
    }
}
