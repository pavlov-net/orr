// What of the ground's layers shows where. At a point some layers lie over each other, each seen
// from above or from the sides, and each repeated over a hex lattice whose corners shift and turn its
// textures. All of these are candidates for the point: they have a share of it, and the height their
// material's displacement gives there, less the smaller the share is. The higher ones show, as stones
// stand out of the soil between them, each of as much of the ground as its share. The ground's surface
// is one of them, picked by chance where they are about as high, and its height is their soft maximum,
// so geometry and shading meet along the same lines.
module layers;

import orr_scene;
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_terrain.ground.form;
import orr_terrain.ground.lattice;
__exported import orr_terrain.ground.land_inputs;
__exported import orr_terrain_land.land;

/// A layer as the ground's kernels read it.
public struct GroundLayer
{
    uint material;    ///< `MaterialId`
    float repeats;    ///< of its textures per m
    float cells;      ///< of its lattice per m; 0 to repeat its textures plainly
    float turn;       ///< rad: how far a cell may turn them to each side, seen from above
    float side_turn;  ///< and seen from the side
    float spread;     ///< m: the standard deviation of its heights
    float grain;      ///< m: how wide what makes up its heights is
    float breakup;    ///< how far noise moves its borders: the most it changes the logarithm of its share
    float variation;  ///< how far its color varies over the ground: the most stops it changes by
    float beds;       ///< per m, that its rock breaks into; 0 for a layer that doesn't
    float joints;     ///< blocks of them per m
    float depth;      ///< m: from the deepest that blocks lie to the farthest they stand out
    float worn;       ///< m: how wide the blocks' worn edges are
    float dip_x;      ///< how much the beds rise per m along x
    float dip_z;      ///< and along z
    float bands;      ///< how far the color varies from bed to bed and stone to stone: the most stops it changes by
    float stones;     ///< how much of it is under stones, 0 to 1
    float stone_size; ///< m: how wide the largest are
    uint stone_layer; ///< the layer they are of
    uint _pad;        ///< zero
}

/// The most rings of patches a ground has.
[Host] public static const uint GROUND_RINGS = 16;

/// The most layers a ground has: each vertex keeps the index of one in a byte.
[Host] public static const uint MAX_LAYERS = 256;

/// How far a layer's relief reaches, in standard deviations of its heights.
[Host] public static const uint HIGHEST = 3;

/// A ring of patches about the eye.
public struct GroundRing
{
    float at_x; ///< m: its corner of least x and z, in the ground's space
    float at_z; ///< m
    float wide; ///< m: of a patch
    int hole_x; ///< its first patch along x and z that the ring inside covers
    int hole_z; ///< as `hole_x`
    uint _pad0; ///< zero
    uint _pad1; ///< zero
    uint _pad2; ///< zero
}

/// A frame's ground: what its surface and displacement take as their consumer data.
public struct GroundGpu
{
    uint64_t land;       ///< the app's data
    GroundLayer* layers; ///< by layer
    uint2* detail;       ///< how finely each ring needs dicing where
    uint8_t* triangles;  ///< of each square's patches, a byte per corner
    int origin_x;        ///< m: the origin in the world
    int origin_y;        ///< m
    int origin_z;        ///< m
    uint layer_count;    ///< entries of `layers`
    uint ring_count;     ///< of `rings`
    float eye_x;         ///< m: the eye in the ground's space
    float eye_z;         ///< m
    float soft;          ///< m: how close in height candidates mix
    float broad;         ///< m: how coarsely the land is read for what stands off it
    uint forms;          ///< 1 where some layer has beds or stones
    GroundRing rings[GROUND_RINGS]; ///< from the finest
}

// A candidate's share of a point under which it does not enter. The shares of the others are what they
// have above it, so each comes in from nothing.
static const float LEAST_SHARE = 0.02;
// How fast a projection's share falls as the ground turns away from its axis, and a corner's with
// the distance from it: the powers their cosine and weight are raised to.
static const float PLANE_POWER = 8.0;
static const float CORNER_POWER = 3.0;
// The variance of a Gumbel distribution of scale 1. Of values that each add a random number of that
// distribution to the logarithm of a share, the highest is each as often as its share.
static const float GUMBEL = PI * PI / 6.0;

// The world's axes that run along and up a projection's textures, by the axis it looks along.
uint2 plane_axes(uint axis)
{
    return axis == 0 ? uint2(2, 1) : axis == 1 ? uint2(0, 2) : uint2(0, 1);
}

// A point of the ground with what lies there. Blocks of bedrock and stones stand off the land, and what
// lies there lies on the blocks.
//
// They and the relief stand along the normal of the land read at several times their height, and it is
// what lies there at that scale whose blocks they are. Along the normal of its finer detail, points close
// together would move past each other.
public struct GroundPoint
{
    LandPoint land;
    float3 at;     // on the blocks and stones, in the ground's space
    float3 normal; // of them
    float3 out;    // unit: the way they stand off the land
    LandCover cover;
    float stands;  // m: how far `at` is off the land
    float3 lies;   // unit, across which what lies there would have to stay
    float shade;   // how light its block or stone is among the others, -1 to 1
    float room;    // how much of its layers' relief it has room for, 0 to 1
    float stone;   // how much of it a stone covers, 0 to 1
    uint stone_layer; // the layer the stone is of

    // How the surface goes on where the point moves by `v` across `out`.
    float3 over(float3 v)
    {
        return v - dot(v, normal) / max(dot(out, normal), STEEP) * out;
    }
}

// The cosine between a block's side and the way it stands at which relief has no room on it, and at
// which it has all.
static const float STEEP = 0.55;
static const float EVEN = 0.95;
// How far past a block's edge its layers have all their relief: in steps, and in its spreads.
static const float BACK_STEPS = 3.0;
static const float BACK = 4.0;
// m: how far apart the heights are at least that the slope of blocks is taken from.
static const float LEAST_APART = 1e-3;
// The sine of the slope of land whose blocks begin to have ledges, and of land where all of a block's
// top is one.
static const float LEDGES = 0.35;
static const float ALL_LEDGES = 0.7;
// How far from its back what gathers on a ledge starts to end and where none is left, in its widths.
static const float GATHERED = 0.45;
static const float SWEPT = 0.65;
// m: how wide a ledge is on which nothing gathers and one that is wide enough for anything to.
static const float NARROW_LEDGE = 0.1;
static const float WIDE_LEDGE = 0.3;

// The point `p` of the ground's space in the world, as whole meters and the rest.
void world_point(GroundGpu* g, float3 p, out int3 whole, out float3 rest)
{
    float3 below = floor(p);
    whole = int3(g.origin_x, g.origin_y, g.origin_z) + int3(below);
    rest = p - below;
}

LandPoint land_point(GroundGpu* g, float2 xz, float step)
{
    LandHeight h = Land.height(g.land, xz, step);
    LandPoint p;
    p.xz = xz;
    p.height = h.height;
    p.normal = normalize(float3(-h.slope.x, 1.0, -h.slope.y));
    p.step = step;
    return p;
}

// How rough blocks and stones make the ground.
public struct Roughness
{
    float apart; // m: in height
    float even;  // m: how long what is even of them is
}

// The ground over `xz`, read no finer than `step` m.
public GroundPoint ground_point(GroundGpu* g, float2 xz, float step)
{
    Roughness rough;
    return ground_point(g, xz, step, rough);
}

public GroundPoint ground_point(GroundGpu* g, float2 xz, float step, out Roughness rough)
{
    rough = { 0.0, 1e30 };
    GroundPoint p;
    LandCover broad;
    land_under(g, xz, step, p, broad);
    Standing s = standing(g, broad);
    if (s.beds <= 0.0 && s.stones <= 0.0)
    {
        p.cover = Land.cover(g.land, p.land);
        return p;
    }
    if (s.beds > 0.0)
    {
        GroundLayer rock = g.layers[s.rock];
        rough = { rock.depth * s.beds, rock.worn };
    }
    if (s.stones > 0.0)
    {
        float wide = g.layers[s.bed].stone_size;
        rough = { rough.apart + 0.5 * wide * sqrt(s.stones), min(rough.even, 0.1 * wide) };
    }
    float3 n = p.normal;
    float3 land = p.at;
    float3 t0, t1;
    orthonormal_basis(n, t0, t1);
    float apart = max(step, LEAST_APART);
    // How far up and down the slope the blocks past a ledge are, and the way there.
    float slope = sqrt(1.0 - p.out.y * p.out.y);
    bool ledges = s.beds > 0.0 && slope > LEDGES;
    float reach = 0.0;
    float3 uphill = float3(0.0);
    if (ledges)
    {
        GroundLayer rock = g.layers[s.rock];
        reach = max(edge_width(rock.depth * s.beds, rock.worn), 2.0 * step);
        uphill = (float3(0.0, 1.0, 0.0) - p.out.y * p.out) / slope;
    }
    Stood here = Stood();
    float2 past = float2(0.0); // m: the height up the slope and down it
    // Of the land moved along `out` by a height of slope `rises` over it.
    float3 rises = float3(0.0);
    [loop]
    for (uint k = 0; k < (ledges ? 5 : 3); k++)
    {
        float3 off = k == 0 ? float3(0.0) : k == 1 ? apart * t0 : k == 2 ? apart * t1 : k == 3 ? reach * uphill : -reach * uphill;
        Stood at = stand(g, s, land + off, step);
        if (k == 0)
            here = at;
        else if (k < 3)
            rises += (at.height - here.height) / apart * (k == 1 ? t0 : t1);
        else if (k == 3)
            past.x = at.height;
        else
            past.y = at.height;
    }
    p.at += here.height * p.out;
    p.normal = normalize((1.0 + dot(rises, p.out)) * n - dot(p.out, n) * rises);
    p.stands = here.height;
    // What lies on blocks goes by how steep they are, not the land.
    if (s.beds > 0.0)
        p.lies = p.normal;
    if (ledges && p.normal.y > p.out.y)
    {
        // What falls on a ledge gathers at its back, and toward its edge no more stays than on a
        // slope as steep as the whole. The back is the foot of the block above, and the edge that of
        // the one below.
        float wide = slope * (past.y - past.x) + 2.0 * reach * p.out.y;
        float off_back = slope * (here.height - past.x) + reach * p.out.y;
        float held = smoothstep(NARROW_LEDGE, WIDE_LEDGE, wide) * smoothstep(SWEPT, GATHERED, off_back / max(wide, NARROW_LEDGE));
        float all = smoothstep(LEDGES, ALL_LEDGES, slope);
        p.lies = normalize(lerp(p.out, p.normal, lerp(1.0, held, all)));
    }
    p.shade = here.shade;
    // The relief stands off the land as they do, so it has none on their sides.
    p.room = here.even * smoothstep(STEEP, EVEN, dot(p.normal, p.out));
    if (here.on_stone > 0.0)
    {
        p.stone = here.on_stone;
        p.stone_layer = g.layers[s.bed].stone_layer;
        p.room *= min(0.04 * here.stone_wide / max(g.layers[p.stone_layer].spread, 1e-4), 1.0);
    }
    cover_point(g, p);
    return p;
}

// The land at `p` and what covers it, read as broadly as what stands off it goes by.
void land_under(GroundGpu* g, float2 xz, float step, out GroundPoint p, out LandCover broad)
{
    p = GroundPoint();
    p.room = 1.0;
    // A loop keeps this to one copy of the app's code.
    LandPoint at = LandPoint();
    [loop]
    for (uint k = 0; k < 2; k++)
    {
        at = land_point(g, xz, k == 0 ? max(step, g.broad) : step);
        if (k == 0)
            p.land = at;
    }
    broad = LandCover();
    if (g.forms != 0)
        broad = Land.cover(g.land, p.land);
    p.out = p.land.normal;
    p.land = at;
    p.at = float3(xz.x, at.height, xz.y);
    p.normal = at.normal;
    p.lies = at.normal;
}

// What lies at `p`, on what stands there.
void cover_point(GroundGpu* g, inout GroundPoint p)
{
    LandPoint on = p.land;
    on.height = p.at.y;
    on.normal = p.lies;
    p.cover = Land.cover(g.land, on);
    if (p.stone <= 0.0)
        return;
    // The stone shows instead, but for what has gathered about its foot.
    uint least = 0;
    float all = 0.0;
    for (uint k = 0; k < LAND_LAYERS; k++)
    {
        all += p.cover.shares[k];
        least = p.cover.shares[k] < p.cover.shares[least] ? k : least;
    }
    for (uint k = 0; k < LAND_LAYERS; k++)
        p.cover.shares[k] *= (1.0 - p.stone) / all;
    // The least of the layers gives way to it.
    p.cover.layers[least] = p.stone_layer;
    p.cover.shares[least] = p.stone;
}

// What a vertex at `p`, moved `relief` m along `out` from it, keeps for the hits about it: all that
// takes reading the land and what stands on it.
public uint4 kept_point(GroundPoint p, float relief)
{
    uint4 w;
    w.x = oct_encode_snorm16(p.out);
    w.y = oct_encode_snorm16(p.lies);
    w.z = pack_half2x16(float2(relief, p.stands));
    // Its shade in steps of a 127th, so that none is 0 exactly.
    w.w = uint(127.5 + 127.0 * p.shade) | uint(p.room * 255.0 + 0.5) << 8 | p.stone_layer << 16;
    w.w |= uint(p.stone * 255.0 + 0.5) << 24;
    return w;
}

// The ground where a hit found its triangle, of whose corners `words` are what they keep and `w` the
// weights: at `lying` in the ground's space, over `xz` before it was displaced, `normal` being the
// corners' there. What is finer than `step` m doesn't show.
public GroundPoint ground_point(GroundGpu* g, uint4 words[3], float3 w, float2 xz, float step, float3 lying, float3 normal)
{
    GroundPoint p = GroundPoint();
    float relief = 0.0;
    float most = 0.0;
    [unroll]
    for (uint k = 0; k < 3; k++)
    {
        uint4 c = words[k];
        p.out += w[k] * oct_decode_snorm16(c.x);
        p.lies += w[k] * oct_decode_snorm16(c.y);
        float2 off = unpack_half2x16(c.z);
        relief += w[k] * off.x;
        p.stands += w[k] * off.y;
        p.shade += w[k] * (float(c.w & 0xff) - 127.0) / 127.0;
        p.room += w[k] * float((c.w >> 8) & 0xff) / 255.0;
        float on = float(c.w >> 24) / 255.0;
        p.stone += w[k] * on;
        // Only one stone shows, so the corner that is most on one says of which layer.
        if (on > most)
        {
            most = on;
            p.stone_layer = (c.w >> 16) & 0xff;
        }
    }
    p.out = normalize(p.out);
    p.lies = normalize(p.lies);
    p.at = lying - relief * p.out;
    p.normal = normal;
    p.land = { xz, p.at.y - p.stands * p.out.y, p.out, step };
    cover_point(g, p);
    return p;
}

// What stands off the land at a point: how much of the bedrock and the stones of its layers.
struct Standing
{
    float beds;   // 0 to 1
    uint rock;    // the layer whose beds they are
    float stones; // 0 to 1
    uint bed;     // the layer the stones lie in
}

Standing standing(GroundGpu* g, LandCover c)
{
    Standing s = Standing();
    float all = 0.0;
    float2 most = float2(0.0);
    float next = 0.0; // most of the other layers that stones lie in
    for (uint k = 0; k < LAND_LAYERS; k++)
    {
        float share = max(c.shares[k], 0.0);
        all += share;
        GroundLayer l = g.layers[c.layers[k]];
        if (l.beds > 0.0 && share > most.x)
        {
            most.x = share;
            s.rock = c.layers[k];
        }
        if (l.stones > 0.0 && share <= most.y)
            next = max(next, share);
        if (l.stones > 0.0 && share > most.y)
        {
            next = most.y;
            most.y = share;
            s.bed = c.layers[k];
            s.stones = l.stones;
        }
    }
    s.beds = most.x > 0.0 ? smoothstep(0.0, 0.6, most.x / all) : 0.0;
    // Each layer has stones of its own, so none are left where one takes over from another.
    s.stones *= most.y > 0.0 ? min(most.y, 2.0 * (most.y - next)) / all : 0.0;
    return s;
}

struct Stood
{
    float height;     // m
    float shade;
    float even;       // how much of the relief it has room for, but for how steep it is
    float on_stone;   // 0 to 1
    float stone_wide; // m
}

// What stands `s` off the land at `land`, a point of the ground's space.
Stood stand(GroundGpu* g, Standing s, float3 land, float step)
{
    int3 whole;
    float3 rest;
    world_point(g, land, whole, rest);
    Stood out = Stood();
    out.even = 1.0;
    if (s.beds > 0.0)
    {
        GroundLayer l = g.layers[s.rock];
        Beds b = { l.beds, l.joints, l.depth * s.beds, l.worn, float2(l.dip_x, l.dip_z) };
        // Over several of the mesh's segments, or its corners would have all of it and none in turn.
        float back = max(BACK_STEPS * step, BACK * l.spread);
        Form f = rock_form(b, whole, rest, step, back, pcg(0xbed5 + s.rock));
        out.height = f.height;
        out.even = lerp(1.0, f.even, s.beds);
        out.shade = s.beds * f.shade;
    }
    if (s.stones > 0.0)
    {
        GroundLayer l = g.layers[s.bed];
        PlanePoint above = { whole.xz, rest.xz };
        Stone stone = stone_form(above, l.stone_size, s.stones, step, pcg(0x5709 + s.bed));
        if (stone.height > 0.0)
        {
            out.height += stone.height;
            out.on_stone = smoothstep(0.02, 0.07, stone.height / stone.wide);
            out.stone_wide = stone.wide;
            out.shade = lerp(out.shade, stone.shade, out.on_stone);
        }
    }
    return out;
}

// Where a candidate reads its material, and how it is turned.
public struct LayerPlace
{
    uint layer;
    uint axis;   // of the world, that the projection looks along
    float turn;  // rad
    float2 uv;
}

// The world directions in which a projection's u and v grow.
public void place_axes(LayerPlace p, out float3 u, out float3 v)
{
    float3 along = float3(0.0);
    float3 down = float3(0.0);
    uint2 axes = plane_axes(p.axis);
    along[axes.x] = 1.0;
    // Seen from the side, what is up in the textures is up in the world.
    down[axes.y] = p.axis == 1 ? 1.0 : -1.0;
    float c = cos(p.turn);
    float s = sin(p.turn);
    u = c * along + s * down;
    v = c * down - s * along;
}

// How the heights of candidates at a point settle which shows.
public struct Softness
{
    float mix;  // m: how close in height they mix
    float sink; // m: how much lower one lies for each e-fold that its share is smaller
}

// The candidates met so far. `left` is a uniform number that is used up and renewed as they enter,
// or negative for the one with the greatest weight to win.
public struct Contest
{
    LayerPlace won;
    float height; // m: of the one that won
    float left;
    float shares;
    float weights;       // relative to `highest`
    float highest;       // in units of `Softness.mix`
    float greatest;

    __init(float uniform)
    {
        won = LayerPlace();
        won.axis = 1;
        height = 0.0;
        left = uniform;
        shares = 0.0;
        weights = 0.0;
        highest = 0.0;
        greatest = 0.0;
    }

    [mutating]
    void enter(LayerPlace p, float share, float h, Softness soft)
    {
        float at = (h + soft.sink * log(share)) / soft.mix;
        if (weights == 0.0)
            highest = at;
        if (at > highest)
        {
            weights *= exp(highest - at);
            greatest *= exp(highest - at);
            highest = at;
        }
        float weight = exp(at - highest);
        shares += share;
        weights += weight;
        bool wins;
        if (left < 0.0)
        {
            wins = weight > greatest;
        }
        else
        {
            float chance = weight / weights;
            wins = left < chance;
            left = wins ? left / chance : (left - chance) / (1.0 - chance);
        }
        greatest = max(greatest, weight);
        if (wins)
        {
            won = p;
            height = h;
        }
    }

    // m: the height of the ground they make up.
    float surface(Softness soft)
    {
        return weights > 0.0 ? soft.mix * (highest + log(weights)) - soft.sink * log(shares) : 0.0;
    }
}

// How much of a feature `wide` m wide shows with what is finer than `step` m gone.
float shows(float wide, float step)
{
    return 1.0 - smoothstep(0.25, 0.5, step / wide);
}

// The world point `p` on one plane through the world's axes at a slant to all of them, so that noise
// over the plane varies along any slope.
PlanePoint slanted(GroundGpu* g, LandPoint p)
{
    float2 below = floor(p.xz);
    float y = float(g.origin_y) + p.height;
    float2 rest = p.xz - below + y * float2(0.81, -0.59);
    float2 more = floor(rest);
    PlanePoint q;
    q.whole = int2(g.origin_x, g.origin_z) + int2(below) + int2(more);
    q.rest = rest - more;
    return q;
}

// How much noise adds to the logarithm of layer `layer`'s share, -1 to 1.
float border_noise(PlanePoint p, uint layer, float step)
{
    static const float3 WIDE = float3(0.31, 1.07, 3.9);
    float n = 0.0;
    for (uint k = 0; k < 3; k++)
    {
        float shown = shows(WIDE[k], step);
        if (shown > 0.0)
            n += shown * plane_noise(p, 1.0 / WIDE[k], 3 * layer + k);
    }
    return n / 3.0;
}

// How many stops the color of layer `layer` differs by there, -1 to 1.
public float color_noise(GroundGpu* g, LandPoint p, uint layer)
{
    static const float3 WIDE = float3(5.3, 23.0, 117.0);
    PlanePoint at = slanted(g, p);
    float n = 0.0;
    for (uint k = 0; k < 3; k++)
        n += shows(WIDE[k], p.step) * plane_noise(at, 1.0 / WIDE[k], 0x5a11 + 3 * layer + k);
    return n / 3.0;
}

// m^2: how much of the variance of layer `l`'s heights what is finer than `step` m makes up.
public float lost_variance(GroundLayer l, float step)
{
    float finer = step * step;
    return l.spread * l.spread * finer / (finer + l.grain * l.grain);
}

// How the heights of the layers of `p` settle which shows, where what is finer than its step is gone
// from them: what is gone would settle it as often as chance does, and what is left makes up for how
// far apart it puts them, so that each layer has its share on average.
public Softness ground_softness(GroundGpu* g, GroundPoint p)
{
    float shares = 0.0;
    float lost = 0.0;
    float all = 0.0;
    for (uint k = 0; k < LAND_LAYERS; k++)
    {
        float share = p.cover.shares[k];
        if (share <= 0.0)
            continue;
        GroundLayer l = g.layers[p.cover.layers[k]];
        shares += share;
        lost += share * lost_variance(l, p.land.step);
        all += share * l.spread * l.spread;
    }
    float scale = shares > 0.0 ? p.room * p.room / (GUMBEL * shares) : 0.0;
    return { sqrt(g.soft * g.soft + scale * lost), sqrt(g.soft * g.soft + scale * all) };
}

// Enters the candidates at `p` into `contest`. `px` and `py` are the steps between the points that
// ask, in m. Without `heights` they all count as equally high, and the one that wins does by its
// share alone. With `report` the heights read are reported to the frame's texture feedback.
public void enter_layers(GroundGpu* g, SceneRoot* scene, GroundPoint p, float3 px, float3 py, Softness soft, bool heights, bool report, inout Contest contest)
{
    int3 whole;
    float3 rest;
    world_point(g, p.at, whole, rest);

    float3 planes = pow(abs(p.normal), float3(PLANE_POWER));
    planes = max(planes / (planes.x + planes.y + planes.z) - LEAST_SHARE, 0.0);
    planes /= planes.x + planes.y + planes.z;

    vector<float, LAND_LAYERS> shares = max(p.cover.shares, 0.0);
    float total = 0.0;
    uint lie = 0;
    for (uint k = 0; k < LAND_LAYERS; k++)
    {
        total += shares[k];
        lie += shares[k] > 0.0 ? 1 : 0;
    }
    if (lie > 1)
    {
        PlanePoint slant = slanted(g, p.land);
        float moved = 0.0;
        for (uint k = 0; k < LAND_LAYERS; k++)
        {
            float breakup = g.layers[p.cover.layers[k]].breakup;
            if (shares[k] > 0.0 && breakup > 0.0)
                shares[k] *= exp(breakup * border_noise(slant, p.cover.layers[k], p.land.step));
            moved += shares[k];
        }
        total = moved;
    }
    // Without heights, each shows as often as its share.
    if (!heights)
        soft.sink = soft.mix;

    [loop]
    for (uint k = 0; k < LAND_LAYERS; k++)
    {
        float lies = shares[k] / total - LEAST_SHARE;
        if (!(lies > 0.0))
            continue;
        uint layer = p.cover.layers[k];
        GroundLayer l = g.layers[layer];
        MaterialGpu* m = scene.materials + l.material;
        bool reads = heights && material_bound(m, TEXTURE_DISPLACEMENT);
        [loop]
        for (uint axis = 0; axis < 3; axis++)
        {
            if (planes[axis] <= 0.0)
                continue;
            uint2 axes = plane_axes(axis);
            float up = axis == 1 ? 1.0 : -1.0;
            // Each layer and side has a lattice of its own, moved along by a part of a meter.
            uint seed = pcg(3 * layer + axis);
            PlanePoint on;
            on.whole = int2(whole[axes.x], whole[axes.y]);
            on.rest = float2(rest[axes.x], rest[axes.y]) + float2(pcg_float(seed + 1), pcg_float(seed + 2));
            HexTriangle t = HexTriangle();
            if (l.cells > 0.0)
            {
                t = hex_triangle(on, l.cells);
                float3 near = pow(t.weights, float3(CORNER_POWER));
                near = max(near / (near.x + near.y + near.z) - LEAST_SHARE, 0.0);
                t.weights = near / (near.x + near.y + near.z);
            }
            [loop]
            for (uint c = 0; c < (l.cells > 0.0 ? 3 : 1); c++)
            {
                LayerPlace place;
                place.layer = layer;
                place.axis = axis;
                place.turn = 0.0;
                float share = lies * planes[axis];
                if (l.cells > 0.0)
                {
                    HexCorner corner = t.corner(c);
                    if (corner.weight <= 0.0)
                        continue;
                    share *= corner.weight;
                    uint h = corner_hash(corner.id, seed);
                    place.turn = (axis == 1 ? l.turn : l.side_turn) * (2.0 * pcg_float(h) - 1.0);
                    float2 from = float2(corner.away.x, up * corner.away.y);
                    float co = cos(place.turn);
                    float si = sin(place.turn);
                    float2 turned = float2(co * from.x + si * from.y, co * from.y - si * from.x);
                    place.uv = turned * l.repeats + float2(pcg_float(h + 1), pcg_float(h + 2));
                }
                else
                {
                    int2 cell;
                    float2 in_cell;
                    scaled(on.whole.x, on.rest.x, l.repeats, cell.x, in_cell.x);
                    scaled(on.whole.y, on.rest.y, l.repeats, cell.y, in_cell.y);
                    place.uv = float2(in_cell.x, up * in_cell.y);
                }
                float height = 0.0;
                if (reads)
                {
                    UvFootprint f = place_footprint(l, place, px, py, float2(-1.0));
                    UvFootprint uv[2] = { f, f };
                    if (report)
                        material_feedback(m, TEXTURE_DISPLACEMENT, uv);
                    height = m.displacement_scale * material_texture(m, TEXTURE_DISPLACEMENT, uv, float4(0.0)).x + m.displacement_offset;
                    height *= p.room;
                }
                contest.enter(place, share, height, soft);
            }
        }
    }
}

// The footprint of `place` of layer `l`, `px` and `py` being the steps in m between the points that
// ask and `tap` as `UvFootprint.tap`.
public UvFootprint place_footprint(GroundLayer l, LayerPlace place, float3 px, float3 py, float2 tap)
{
    float3 u, v;
    place_axes(place, u, v);
    UvFootprint f;
    f.uv = place.uv;
    f.dx = float2(dot(px, u), dot(px, v)) * l.repeats;
    f.dy = float2(dot(py, u), dot(py, v)) * l.repeats;
    f.tap = tap;
    f.inward = float2(0.0);
    return f;
}
