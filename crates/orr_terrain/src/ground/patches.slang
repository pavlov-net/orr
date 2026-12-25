// The ground's patches, for orr's tessellator to dice as finely as the screen asks and
// `GroundHeight` to displace: rings of squares about the eye, each of squares twice as wide as the
// ring inside it has, so a patch is never large for how far off it is.
//
// The corners lie on the land's surface, so what the tessellator measures is close to what it draws.
// A steep square is cut into pieces about as long along the land as a flat one is wide, both ways,
// as the tessellator dices a triangle as finely across as along its longest edge: one stretched down
// a cliff would come out as slivers.
//
// Where a ring meets the one inside it, its squares have a corner halfway along their side too, for
// the two that meet it there. A side is cut by its own heights alone and every corner is computed
// from its place alone, so squares that share a side agree on it to the bit.
#include "orr_root.h"
import orr_scene;
import orr_shaders.abi;
import orr_shaders.math;
import orr_terrain.ground.layers;

struct Root
{
    SceneRoot* scene;
    GroundGpu* ground;
    uint producer;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

/// Squares along a side of a ring.
[Host] static const uint RING_SIDE = 16;
/// The pieces that a square's side is cut into at most, or each half of one that two others meet.
[Host] static const uint MOST_PIECES = 4;
/// The most corners and triangles of a square's patches: only one side meets two others.
[Host] static const uint SQUARE_CORNERS = (2 * MOST_PIECES + 1) * (MOST_PIECES + 1);
[Host] static const uint SQUARE_TRIANGLES = 2 * (2 * MOST_PIECES) * MOST_PIECES;
static const uint THREADS = 64;

// The sides of a square, by where they lie: at least x, greatest x, least z and greatest z.
static const uint SIDES = 4;
// Heights along a side, and how many of them lie between those that a whole side is measured by.
static const uint SIDE_HEIGHTS = 9;
static const uint WHOLE = 2;

groupshared float g_side[SIDES * SIDE_HEIGHTS];
groupshared float3 g_corner[SQUARE_CORNERS];
groupshared uint g_count[SQUARE_TRIANGLES / 2];

// A square's place and how it is cut.
struct Square
{
    float2 at;       // of its corner of least x and z
    float wide;
    uint halved;     // the side that two others meet, or SIDES
    uint pieces[8];  // per side and half of it; both of a whole side's are the same
    uint2 cut;       // pieces along x and z between its sides
}

// The pieces that five heights `apart` m apart, from the `first` by `stride`, cut what they lie along
// into: a power of two.
uint pieces_along(uint first, uint stride, float apart)
{
    precise float run = 0.0;
    for (uint k = 0; k < 4; k++)
    {
        precise float rise = g_side[first + (k + 1) * stride] - g_side[first + k * stride];
        run += sqrt(apart * apart + rise * rise);
    }
    precise float stretched = run / (4.0 * apart);
    return stretched < 1.5 ? 1 : stretched < 3.0 ? 2 : MOST_PIECES;
}

// Where corner `k` of the `cut` along side `side` lies, in the same pieces: at the nearest of the
// corners the side itself has.
uint on_side(Square s, uint side, uint cut, uint k)
{
    uint wide = side == s.halved ? cut / 2 : cut;
    uint half = k < wide ? 0 : 1;
    uint own = wide / s.pieces[2 * side + (side == s.halved ? half : 0)];
    uint from = side == s.halved ? half * wide : 0;
    return from + (2 * (k - from) + own - 1) / (2 * own) * own;
}

// Corner `k` of the square, in pieces along x and z.
int2 corner(Square s, uint2 k)
{
    uint2 at = k;
    if (k.x == 0 || k.x == s.cut.x)
        at.y = on_side(s, k.x == 0 ? 0 : 1, s.cut.y, k.y);
    if (k.y == 0 || k.y == s.cut.y)
        at.x = on_side(s, k.y == 0 ? 2 : 3, s.cut.x, k.x);
    return int2(at);
}

// Twice the area of a triangle, positive where it faces up.
int area(int2 a, int2 b, int2 c)
{
    int2 u = b - a;
    int2 v = c - a;
    return u.y * v.x - u.x * v.y;
}

// Whether a triangle that isn't one corner or side is flat or faces down.
bool folds(int2 a, int2 b, int2 c)
{
    return area(a, b, c) <= 0 && any(a != b) && any(b != c) && any(c != a);
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void main(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    GroundGpu* g = root.ground;
    GroundRing r = g.rings[group.y];
    int2 place = int2(group.x % RING_SIDE, group.x / RING_SIDE);
    Square s = Square();
    s.at = float2(r.at_x, r.at_z) + float2(place) * r.wide;
    s.wide = r.wide;
    s.halved = SIDES;
    if (group.y > 0)
    {
        int2 hole = int2(r.hole_x, r.hole_z);
        int2 past = hole + int(RING_SIDE / 2);
        bool2 within = place >= hole && place < past;
        if (all(within))
            return;
        if (within.y)
            s.halved = place.x == past.x ? 0 : place.x + 1 == hole.x ? 1 : SIDES;
        else if (within.x)
            s.halved = place.y == past.y ? 2 : place.y + 1 == hole.y ? 3 : SIDES;
    }
    if (!Land.present(g.land, s.at, s.at + s.wide))
        return;

    if (thread < SIDES * SIDE_HEIGHTS)
    {
        uint side = thread / SIDE_HEIGHTS;
        float along = float(thread % SIDE_HEIGHTS) / float(SIDE_HEIGHTS - 1);
        float across = float(side & 1);
        float2 xz = s.at + (side < 2 ? float2(across, along) : float2(along, across)) * s.wide;
        g_side[thread] = Land.height(g.land, xz, corner_step(g, xz)).height;
    }
    GroupMemoryBarrierWithGroupSync();

    float apart = s.wide / float(SIDE_HEIGHTS - 1);
    for (uint side = 0; side < SIDES; side++)
    {
        uint first = side * SIDE_HEIGHTS;
        bool halved = side == s.halved;
        for (uint half = 0; half < 2; half++)
            s.pieces[2 * side + half] = halved ? pieces_along(first + half * (SIDE_HEIGHTS / 2), 1, apart) : pieces_along(first, WHOLE, float(WHOLE) * apart);
        uint most = halved ? 2 * max(s.pieces[2 * side], s.pieces[2 * side + 1]) : s.pieces[2 * side];
        if (side < 2)
            s.cut.y = max(s.cut.y, most);
        else
            s.cut.x = max(s.cut.x, most);
    }
    uint2 corners = s.cut + 1;
    uint count = corners.x * corners.y;
    if (thread < count)
    {
        float2 xz = s.at + float2(corner(s, uint2(thread % corners.x, thread / corners.x))) / float2(s.cut) * s.wide;
        g_corner[thread] = float3(xz.x, Land.height(g.land, xz, corner_step(g, xz)).height, xz.y);
    }
    GroupMemoryBarrierWithGroupSync();

    // A quad between corners of the cut, cut in two along the shorter of its diagonals.
    uint quads = s.cut.x * s.cut.y;
    uint2 q = uint2(thread % s.cut.x, thread / s.cut.x);
    uint around[4] = { q.y * corners.x + q.x, (q.y + 1) * corners.x + q.x, (q.y + 1) * corners.x + q.x + 1, q.y * corners.x + q.x + 1 };
    int2 a = corner(s, q);
    int2 b = corner(s, q + uint2(0, 1));
    int2 c = corner(s, q + uint2(1, 1));
    int2 d = corner(s, q + uint2(1, 0));
    uint turn = 0;
    if (thread < quads)
    {
        bool longer = distance(g_corner[around[1]], g_corner[around[3]]) < distance(g_corner[around[0]], g_corner[around[2]]);
        if (folds(a, b, c) || folds(a, c, d) || (longer && !folds(b, c, d) && !folds(b, d, a)))
            turn = 1;
    }
    int areas[2] = { turn == 0 ? area(a, b, c) : area(b, c, d), turn == 0 ? area(a, c, d) : area(b, d, a) };
    if (thread < SQUARE_TRIANGLES / 2)
        g_count[thread] = thread < quads ? uint(areas[0] > 0) + uint(areas[1] > 0) : 0;
    GroupMemoryBarrierWithGroupSync();

    uint before = 0;
    uint triangles = 0;
    for (uint k = 0; k < SQUARE_TRIANGLES / 2; k++)
    {
        before += k < thread ? g_count[k] : 0;
        triangles += g_count[k];
    }
    uint8_t* own = g.triangles + 3 * SQUARE_TRIANGLES * (group.y * RING_SIDE * RING_SIDE + group.x);
    if (thread < quads)
    {
        for (uint t = 0; t < 2; t++)
        {
            if (areas[t] <= 0)
                continue;
            own[3 * before] = uint8_t(around[turn]);
            own[3 * before + 1] = uint8_t(around[turn + t + 1]);
            own[3 * before + 2] = uint8_t(around[(turn + t + 2) & 3]);
            before++;
        }
    }

    ProducerBatch out = root.scene.patches[root.producer];
    if (thread == 0)
    {
        uint base = alloc_vertices(out, count);
        g_side[0] = asfloat(base);
        if (base != NO_ROOM)
            emit_direct_cluster(out, triangles, count, base, own, 0, 0);
    }
    GroupMemoryBarrierWithGroupSync();
    uint base = asuint(g_side[0]);
    if (base == NO_ROOM || thread >= count)
        return;
    float3 at = g_corner[thread];
    float2 slope = Land.height(g.land, at.xz, corner_step(g, at.xz)).slope;
    out.positions[base + thread] = at;
    out.attrs[base + thread] = producer_attributes(normalize(float3(-slope.x, 1.0, -slope.y)), at.xz);
}

// m: how coarsely the land is read at a corner: the same for every patch that has it.
float corner_step(GroundGpu* g, float2 xz)
{
    float2 off = abs(xz - float2(g.eye_x, g.eye_z));
    return 0.25 * max(max(off.x, off.y) / float(RING_SIDE), g.rings[0].wide);
}
