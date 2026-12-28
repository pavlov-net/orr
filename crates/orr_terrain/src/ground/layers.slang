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
import orr_terrain.grass.inputs;
import orr_terrain.ground.form;
import orr_terrain.ground.lattice;
__exported import orr_terrain.ground.land_inputs;
__exported import orr_terrain.chart;
__exported import orr_terrain.ground.level_land;

/// A layer as the ground's kernels read it.
public struct GroundLayer
{
    uint material;    ///< `MaterialId`
    float repeats;    ///< of its textures per m
    float cells;      ///< of its lattice per m; 0 to repeat its textures plainly
    float turn;       ///< rad: how far a cell may turn them to each side, seen from above
    float side_turn;  ///< and seen from the side
    float scale;      ///< m: how far 1 in its displacement texture stands over 0
    float offset;     ///< m: how high 0 stands over what it lies on
    float rise;       ///< m: its mean height over that
    float spread;     ///< m: the standard deviation of its heights
    float grain;      ///< m: how wide what makes up its heights is
    float breakup;    ///< how far noise moves its borders: the most it changes the logarithm of its share
    float variation;  ///< how far its color varies over the ground: the most stops it changes by
    Beds beds;        ///< how its rock breaks
    float bands;      ///< how far the color varies from bed to bed and stone to stone: the most stops it changes by
    float stones;     ///< how much of it is under stones, 0 to 1
    float stone_size; ///< m: how wide the largest are
    uint stone_layer; ///< the layer they are of
}

/// The most rings of patches a ground has.
[Host] public static const uint GROUND_RINGS = 16;

/// The most layers a ground has: each vertex keeps the index of one in a byte.
[Host] public static const uint MAX_LAYERS = 256;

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
    uint64_t grass;      ///< the `Field` of `orr_terrain.grass.blades` that grows on it, for `GrownGroundSurface`; 0 for none
    int origin_x;        ///< m: the origin in the world
    int origin_y;        ///< m
    int origin_z;        ///< m
    uint ring_count;     ///< of `rings`
    float eye_x;         ///< m: the eye in the ground's space
    float eye_z;         ///< m
    float soft;          ///< m: how close in height candidates mix
    float broad;         ///< m: how coarsely the land is read for what stands off it
    float relief;        ///< m: how high the layers' relief stands off what they lie on at most
    float stands;        ///< m: how far blocks and stones stand off the land at most, and what grows among them
    uint bent;           ///< nonzero where the land's points are not the world's own, but those of a chart
    float curvature;     ///< 1/m: one over the diameter of the planet that chart is of; 0 for a plane
    float center_x;      ///< the origin's point of the chart times `curvature`
    float center_z;      ///< as `center_x`
    float4 along_x;      ///< the unit world direction the chart's x runs in at the origin
    float4 up;           ///< the zenith there
    float4 along_z;      ///< the unit world direction the chart's z runs in there
    GroundRing rings[GROUND_RINGS]; ///< from the finest
}

// Where point `xz` of a `bent` ground's space lies on the chart's rest surface.
public ChartPoint ground_rest(GroundGpu* g, float2 xz)
{
    return chart_rest(float2(g.center_x, g.center_z), g.curvature, xz);
}

// A direction of the ground's space at `r` in the space its entry's positions are in.
public float3 bent_direction(ChartPoint r, float3 v)
{
    return r.along_x * v.x + r.up * v.y + r.along_z * v.z;
}

// A direction of the ground's space at `r` in the world, and back.
public float3 ground_to_world(GroundGpu* g, ChartPoint r, float3 v)
{
    float3 e = bent_direction(r, v);
    return g.along_x.xyz * e.x + g.up.xyz * e.y + g.along_z.xyz * e.z;
}

public float3 world_to_ground(GroundGpu* g, ChartPoint r, float3 v)
{
    float3 e = float3(dot(v, g.along_x.xyz), dot(v, g.up.xyz), dot(v, g.along_z.xyz));
    return float3(dot(e, r.along_x), dot(e, r.up), dot(e, r.along_z));
}

// A candidate's share of a point under which it does not enter. The shares of the others are what they
// have above it, so each comes in from nothing.
static const float LEAST_SHARE = 0.02;
// The variance of a Gumbel distribution of scale 1. Of values that each add a random number of that
// distribution to the logarithm of a share, the highest is each as often as its share.
static const float GUMBEL = PI * PI / 6.0;

// The coordinates of `v` that run along and up the textures of the projection that looks along `axis`.
vector<T, 2> across<T : __BuiltinArithmeticType>(vector<T, 3> v, uint axis)
{
    return axis == 0 ? v.zy : axis == 1 ? v.xz : v.xy;
}

// The direction whose `across` is `v`.
float3 lifted(float2 v, uint axis)
{
    return axis == 0 ? float3(0.0, v.y, v.x) : axis == 1 ? float3(v.x, 0.0, v.y) : float3(v, 0.0);
}

// Seen from the side, what is up in the textures is up in the world.
float upward(uint axis)
{
    return axis == 1 ? 1.0 : -1.0;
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
    float bare;    // how much of its grass the blocks of its bedrock leave no room for, 0 to 1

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
// How much of a point a stone covers where the layer whose place it takes is gone.
static const float GIVES_WAY = 0.25;
// Grass, rooted on the land, ends where the blocks of bedrock have this much of their height.
static const float GRASSY = 0.25;

// The point `p` of the ground's space in the world, as whole meters and the rest.
void world_point(GroundGpu* g, float3 p, out int3 whole, out float3 rest)
{
    float3 below = floor(p);
    whole = int3(g.origin_x, g.origin_y, g.origin_z) + int3(below);
    rest = p - below;
}

// How rough the blocks and stones about a point of the ground make it.
public struct Roughness
{
    float apart; // m: how far apart blocks stand in height
    float even;  // m: how long what is even of them is
    float stones; // the share of the ground that stones cover
    uint bed;    // the layer they are of

    // m: `form.slang` `stones_apart` of the stones within `about` m of `xz` along each axis.
    float stones_apart(GroundGpu* g, float2 xz, float about)
    {
        if (stones <= 0.0)
            return 0.0;
        int3 whole;
        float3 rest;
        world_point(g, float3(xz.x, 0.0, xz.y), whole, rest);
        PlanePoint above = { whole.xz, rest.xz };
        return stones_apart(above, about, g.layers[bed].stone_size, stones, stone_seed(bed));
    }
}

// What the stones of layer `bed` are drawn by.
uint stone_seed(uint bed)
{
    return pcg(0x5709 + bed);
}

// The ground over `xz`, read no finer than `step` m.
public GroundPoint ground_point(GroundGpu* g, float2 xz, float step)
{
    Roughness rough;
    return ground_point(g, xz, step, rough);
}

public GroundPoint ground_point(GroundGpu* g, float2 xz, float step, out Roughness rough)
{
    rough = { 0.0, 1e30, 0.0, 0 };
    LandPoint broad;
    GroundPoint p = land_under(g, xz, step, broad);
    if (g.stands > 0.0)
    {
        Standing s = standing(g, Land.cover(g.land, broad));
        if (s.beds > 0.0 || s.stones > 0.0)
            stand_off(g, s, step, p, rough);
    }
    cover_point(g, p);
    return p;
}

// Where blocks and stones put the ground over `xz`, read no finer than `step` m, without what lies
// there. `water` is how far along `GroundPoint.out` from there it is to the water's level, in m.
public GroundPoint ground_place(GroundGpu* g, float2 xz, float step, out float water)
{
    LandPoint broad;
    GroundPoint p = land_under(g, xz, step, broad);
    LandCover c = Land.cover(g.land, broad);
    p.stands = stand(g, standing(g, c), p.at, step).height;
    p.at += p.stands * p.out;
    water = (broad.height + c.water - p.at.y) / p.out.y;
    return p;
}

// Moves `p`, on the land, onto what `s` says stands there.
void stand_off(GroundGpu* g, Standing s, float step, inout GroundPoint p, inout Roughness rough)
{
    bool shows = false;
    if (s.beds > 0.0)
    {
        GroundLayer rock = g.layers[s.rock];
        rough.apart = rock.beds.depth * s.beds;
        rough.even = rock.beds.worn;
        shows = rock_shows(rock.beds, step);
    }
    if (s.stones > 0.0)
    {
        rough.stones = s.stones;
        rough.bed = s.bed;
        shows = shows || stones_show(g.layers[s.bed].stone_size, step);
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
        reach = max(edge_width(rock.beds.depth * s.beds, rock.beds.worn), 2.0 * step);
        uphill = (float3(0.0, 1.0, 0.0) - p.out.y * p.out) / slope;
    }
    Stood here = Stood();
    here.even = 1.0;
    float2 past = float2(0.0); // m: the height up the slope and down it
    // Of the land moved along `out` by a height of slope `rises` over it.
    float3 rises = float3(0.0);
    [loop]
    for (uint k = 0; k < 5 && shows; k++)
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
        if (k != 2)
            continue;
        p.normal = normalize((1.0 + dot(rises, p.out)) * n - dot(p.out, n) * rises);
        // Only the top of a block may be a ledge.
        if (!ledges || p.normal.y <= p.out.y)
            break;
    }
    p.at += here.height * p.out;
    p.stands = here.height;
    p.bare = bare_of(s);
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
        float held = smoothstep(NARROW_LEDGE, WIDE_LEDGE, wide) * (1.0 - smoothstep(GATHERED, SWEPT, off_back / max(wide, NARROW_LEDGE)));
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
}

// The land over `xz`, with nothing on it yet, and as `broad` the land as what stands off it goes by.
GroundPoint land_under(GroundGpu* g, float2 xz, float step, out LandPoint broad)
{
    GroundPoint p = GroundPoint();
    broad = LandPoint();
    // A loop keeps this to one copy of the app's code.
    [loop]
    for (uint k = 0; k < (step < g.broad ? 2 : 1); k++)
    {
        p.land = land_point<Land>(g.land, xz, k == 0 ? max(step, g.broad) : step);
        if (k == 0)
            broad = p.land;
    }
    p.room = 1.0;
    p.out = broad.normal;
    p.at = float3(xz.x, p.land.height, xz.y);
    p.normal = p.land.normal;
    p.lies = p.land.normal;
    return p;
}

// How much of the grass the blocks of `s` leave no room for, 0 to 1.
float bare_of(Standing s)
{
    return min(s.beds / GRASSY, 1.0);
}

// What lies at `p`, on what stands there.
void cover_point(GroundGpu* g, inout GroundPoint p)
{
    LandPoint on = p.land;
    on.normal = p.lies;
    p.cover = Land.cover(g.land, on);
    // From here on how far along `out` from the point it is to the water's level.
    p.cover.water = p.cover.water / p.out.y - p.stands;
    // As `ground_grass` has it.
    p.cover.grass.density *= 1.0 - p.bare;
    if (p.stone <= 0.0)
        return;
    p.cover.grass.density *= 1.0 - p.stone;
    // The stone shows instead, but for what has gathered about its foot: among the layers where its
    // own is one of them, else in place of the least, which is gone before the stone comes in.
    float4 s = p.cover.shares / (p.cover.shares.x + p.cover.shares.y + p.cover.shares.z + p.cover.shares.w);
    bool4 its = p.cover.layers == uint4(p.stone_layer);
    float comes = p.stone;
    uint k = its.x ? 0 : its.y ? 1 : its.z ? 2 : 3;
    if (!any(its))
    {
        float least = min(min(s.x, s.y), min(s.z, s.w));
        k = s.x == least ? 0 : s.y == least ? 1 : s.z == least ? 2 : 3;
        if (least > 0.0)
            comes = max(p.stone - GIVES_WAY, 0.0) / (1.0 - GIVES_WAY);
    }
    bool4 way = uint4(0, 1, 2, 3) == uint4(k);
    if (!any(its))
        s = select(way, s * (1.0 - min(p.stone / GIVES_WAY, 1.0)), s);
    p.cover.shares = (1.0 - comes) * s + select(way, float4(comes), float4(0.0));
    if (comes > 0.0)
        p.cover.layers = select(way, uint4(p.stone_layer), p.cover.layers);
}

/// What grass grows at `xz` m from the world's `origin` (x and z), for a field's `ISite.cover`: what the land
/// has it, but for where stones lie and on the blocks of bedrock. The land is read as finely as `step` m.
public Cover ground_grass(GroundGpu* g, int2 origin, float2 xz, float step)
{
    LandPoint broad;
    GroundPoint p = land_under(g, xz + float2(origin - int2(g.origin_x, g.origin_z)), step, broad);
    Cover c = Land.cover(g.land, p.land).grass;
    if (g.stands <= 0.0 || c.density <= 0.0)
        return c;
    Standing s = standing(g, Land.cover(g.land, broad));
    c.density *= 1.0 - bare_of(s);
    s.beds = 0.0;
    Stood here = stand(g, s, p.at, step);
    c.above = here.height * p.out.y;
    c.density *= 1.0 - here.on_stone;
    return c;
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
    w.w |= uint(p.stone * 31.0 + 0.5) << 24 | uint(p.bare * 7.0 + 0.5) << 29;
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
        float2 off = halves(c.z);
        relief += w[k] * off.x;
        p.stands += w[k] * off.y;
        p.shade += w[k] * (float(c.w & 0xff) - 127.0) / 127.0;
        p.room += w[k] * float((c.w >> 8) & 0xff) / 255.0;
        float on = float((c.w >> 24) & 0x1f) / 31.0;
        p.stone += w[k] * on;
        p.bare += w[k] * float(c.w >> 29) / 7.0;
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
    // The most there is of a layer with beds and of one with stones, and of another such layer.
    float2 most = float2(0.0);
    float2 next = float2(0.0);
    for (uint k = 0; k < LAND_LAYERS; k++)
    {
        float share = max(c.shares[k], 0.0);
        all += share;
        GroundLayer l = g.layers[c.layers[k]];
        float2 has = select(bool2(l.beds.per_meter > 0.0, l.stones > 0.0), float2(share), float2(0.0));
        next = max(next, min(has, most));
        if (has.x > most.x)
            s.rock = c.layers[k];
        if (has.y > most.y)
        {
            s.bed = c.layers[k];
            s.stones = l.stones;
        }
        most = max(most, has);
    }
    // Each layer has beds and stones of its own, so none are left where one takes over from another.
    float2 clear = all > 0.0 ? min(most, 2.0 * (most - next)) / all : float2(0.0);
    s.beds = smoothstep(0.0, 0.6, clear.x);
    s.stones *= clear.y;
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
        Beds b = l.beds;
        b.depth *= s.beds;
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
        Stone stone = stone_form(above, l.stone_size, s.stones, step, stone_seed(s.bed));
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
    uint what; // its layer, from bit 8 the axis its projection looks along, and from bit 16 its turn
    float2 uv;

    uint layer()
    {
        return what & 0xff;
    }

    uint axis()
    {
        return (what >> 8) & 3;
    }

    // The cosine and the sine of its turn, `l` being its layer.
    float2 turn(GroundLayer* l)
    {
        float part = max(float(int(what) >> 16) / 32767.0, -1.0);
        float turn = part * (axis() == 1 ? l.turn : l.side_turn);
        return float2(cos(turn), sin(turn));
    }
}

// The world directions in which the textures of a place turned by `turn`, whose projection looks along
// `axis`, have their u and v grow.
public void place_axes(float2 turn, uint axis, out float3 u, out float3 v)
{
    u = lifted(float2(turn.x, upward(axis) * turn.y), axis);
    v = lifted(float2(-turn.y, upward(axis) * turn.x), axis);
}

// The greatest number a half holds.
static const float LONGEST_HALF = 65504.0;

// The steps in m between the points that ask of a surface.
public struct Steps
{
    uint3 packed; // the two steps, as halves

    // Steps too long for halves become as many times shorter together: either way they are far wider
    // than any texture's repeat.
    __init(float3 px, float3 py)
    {
        float3 most = max(abs(px), abs(py));
        float fit = min(LONGEST_HALF / max(most.x, max(most.y, most.z)), 1.0);
        px *= fit;
        py *= fit;
        packed = uint3(as_halves(px.xy), as_halves(py.xy), as_halves(float2(px.z, py.z)));
    }

    // Each along `u` and along `v`.
    void along(float3 u, float3 v, out float2 dx, out float2 dy)
    {
        float2 z = halves(packed.z);
        float3 px = float3(halves(packed.x), z.x);
        float3 py = float3(halves(packed.y), z.y);
        dx = float2(dot(px, u), dot(px, v));
        dy = float2(dot(py, u), dot(py, v));
    }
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
    float weights; // relative to the greatest
    float highest; // the logarithm of that

    __init(float uniform)
    {
        won = { 1 << 8, float2(0.0) };
        height = 0.0;
        left = uniform;
        shares = 0.0;
        weights = 0.0;
        highest = 0.0;
    }

    [mutating]
    void enter(LayerPlace p, float share, float h, Softness soft)
    {
        float at = (h + soft.sink * log(share)) / soft.mix;
        bool wins = weights == 0.0 || at > highest;
        if (wins)
        {
            weights = weights > 0.0 ? weights * exp(highest - at) : 0.0;
            highest = at;
        }
        float weight = exp(at - highest);
        shares += share;
        weights += weight;
        if (left >= 0.0)
        {
            float chance = weight / weights;
            wins = left < chance;
            left = wins ? left / chance : (left - chance) / (1.0 - chance);
        }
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
    int3 whole;
    float3 rest;
    world_point(g, float3(p.xz.x, p.height, p.xz.y), whole, rest);
    int2 up;
    float2 past;
    scaled(whole.y, rest.y, 0.81, up.x, past.x);
    scaled(whole.y, rest.y, 0.59, up.y, past.y);
    past += rest.xz;
    float2 more = floor(past);
    return { whole.xz + up + int2(more), past - more };
}

// Noise with features of three sizes, the first about `wide` m and each `grows` times the one before,
// -1 to 1. What is finer than `step` m doesn't show.
float layer_noise(PlanePoint p, float wide, float grows, uint seed, float step)
{
    float n = 0.0;
    [loop]
    for (uint k = 0; k < 3; k++)
    {
        float shown = shows(wide, step);
        if (shown > 0.0)
            n += shown * plane_noise(p, 1.0 / wide, seed + k);
        wide *= grows;
    }
    return n / 3.0;
}

// How many stops the color of layer `layer` differs by there, -1 to 1.
public float color_noise(GroundGpu* g, LandPoint p, uint layer)
{
    return layer_noise(slanted(g, p), 5.3, 4.7, 0x5a11 + 3 * layer, p.step);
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
    [unroll]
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

// The logarithm of no share at all, below that of any there is and within a half's range.
static const float NONE = -60000.0;

// The layers at a point and how much there is of each, relative to the others, in few enough bits to
// hold on to while they are gone through.
struct Lying
{
    uint layers; // a byte each
    uint2 sizes; // the logarithms of their shares, as halves

    __init(LandCover c)
    {
        layers = c.layers.x | c.layers.y << 8 | c.layers.z << 16 | c.layers.w << 24;
        float4 s = c.shares;
        float4 logs = select(s > 0.0, log(s / max(max(s.x, s.y), max(s.z, s.w))), float4(NONE));
        sizes = uint2(as_halves(logs.xy), as_halves(logs.zw));
    }

    uint layer(uint k)
    {
        return (layers >> (8 * k)) & 0xff;
    }

    float size(uint k)
    {
        return f16tof32((k < 2 ? sizes.x : sizes.y) >> (16 * (k & 1)));
    }
}

// The weights `w` as shares of 1, those of LEAST_SHARE and less being none.
float3 shares_of(float3 w)
{
    w = max(w / (w.x + w.y + w.z) - LEAST_SHARE, 0.0);
    return w / (w.x + w.y + w.z);
}

// How much of a surface of normal `n` the projection that looks along each axis has. A share falls with
// the 8th power of the cosine to its axis.
float3 plane_shares(float3 n)
{
    float3 w = n * n;
    w *= w;
    return shares_of(w * w);
}

// How much of a point in triangle `t` of a lattice each of its corners has. A share falls with the 3rd
// power of the corner's weight.
float3 corner_shares(HexTriangle t)
{
    float3 w = t.weights();
    return shares_of(w * w * w);
}

// The chance that settles which of several shows, each as often as its share. `left` is a uniform number
// that is used up and renewed as they enter, or negative for the one of the greatest share to win.
struct Lot
{
    uint won;
    float left;
    float shares;
    float greatest;

    [mutating]
    void enter(uint which, float share)
    {
        if (share <= 0.0)
            return;
        shares += share;
        bool wins = share > greatest;
        if (left >= 0.0)
        {
            float chance = share / shares;
            wins = left < chance;
            left = wins ? left / chance : (left - chance) / (1.0 - chance);
        }
        greatest = max(greatest, share);
        if (wins)
            won = which;
    }

    // Which of three with `share` shows, by what is left of the number.
    [mutating]
    uint of(float3 share)
    {
        shares = 0.0;
        greatest = 0.0;
        for (uint k = 0; k < 3; k++)
            enter(k, share[k]);
        return won;
    }
}

// The standard deviation of the heights left of a layer's relief under which it counts as level, in
// steps: under a tenth of a pixel where the steps are those of segments of a few pixels.
static const float LEVEL = 1.0 / 64.0;

// Whether what the relief of layer `l` has left that is not finer than `step` m is as good as none.
bool is_level(GroundLayer* l, float step)
{
    return l.spread * l.spread - lost_variance(*l, step) < LEVEL * LEVEL * step * step;
}

// Enters the candidates at `p` into `contest`. `steps` are those between the points that ask.
// Without `heights` they all count as equally high: which shows goes by its share alone, which is its
// layer's times its side's times its corner's, so each of those is picked in turn and only that one enters.
// With `report` the heights read are reported to the frame's texture feedback. With `level`, for
// `Contest.surface` alone, layers whose relief is all but gone have their mean height, and enter once
// each where there are no others there: the parts of a layer's share then add up.
public void enter_layers(GroundGpu* g, SceneRoot* scene, GroundPoint p, Steps steps, Softness soft, bool heights, bool report, bool level, inout Contest contest)
{
    Lying lying = Lying(p.cover);
    uint4 there = select(p.cover.shares > 0.0, uint4(1), uint4(0));
    bool several = there.x + there.y + there.z + there.w > 1;
    PlanePoint slant = slanted(g, p.land);
    // The greatest size, and the sum of the shares relative to it.
    float greatest = NONE;
    float total = 0.0;
    uint2 broken = uint2(0);
    // The layers whose heights are read, a bit each.
    uint rough = 0;
    [loop]
    for (uint k = 0; k < LAND_LAYERS; k++)
    {
        float size = lying.size(k);
        uint layer = lying.layer(k);
        float breakup = g.layers[layer].breakup;
        if (several && size > NONE && breakup > 0.0)
            size += breakup * layer_noise(slant, 0.31, 3.5, 3 * layer, p.land.step);
        if (size > NONE && heights && !(level && is_level(g.layers + layer, p.land.step)))
            rough |= 1u << k;
        if (size > greatest)
        {
            total *= exp(greatest - size);
            greatest = size;
        }
        total += exp(size - greatest);
        uint bits = f32tof16(size) << (16 * (k & 1));
        broken |= k < 2 ? uint2(bits, 0) : uint2(0, bits);
    }
    lying.sizes = broken;
    int3 whole;
    float3 rest;
    world_point(g, p.at, whole, rest);
    float3 faces = plane_shares(p.normal);
    Lot lot = { 0, contest.left, 0.0, 0.0 };
    uint only = LAND_LAYERS;
    uint side = 3;
    if (!heights)
    {
        for (uint k = 0; k < LAND_LAYERS; k++)
            lot.enter(k, exp(lying.size(k) - greatest) / total - LEAST_SHARE);
        only = lot.won;
        side = lot.of(faces);
    }

    [loop]
    for (uint k = 0; k < LAND_LAYERS; k++)
    {
        float lies = exp(lying.size(k) - greatest) / total - LEAST_SHARE;
        if (!(lies > 0.0) || (!heights && k != only))
            continue;
        uint layer = lying.layer(k);
        GroundLayer* l = g.layers + layer;
        if (level && rough == 0)
        {
            contest.enter({ layer | 1 << 8, float2(0.0) }, lies, l.rise * p.room, soft);
            continue;
        }
        MaterialGpu* m = scene.materials + l.material;
        bool reads = (rough >> k & 1) != 0 && l.scale > 0.0 && material_bound(m, TEXTURE_DISPLACEMENT);
        [loop]
        for (uint axis = 0; axis < 3; axis++)
        {
            if (faces[axis] <= 0.0 || (!heights && axis != side))
                continue;
            // Each layer and side has a lattice of its own, moved along by a part of a meter.
            uint seed = pcg(3 * layer + axis);
            PlanePoint on = { across(whole, axis), across(rest, axis) + float2(pcg_float(seed + 1), pcg_float(seed + 2)) };
            // Where in its lattice, or without one in a repeat of its textures.
            HexTriangle t;
            bool turns = l.cells > 0.0;
            if (turns)
            {
                t = hex_triangle(on, l.cells);
            }
            else
            {
                scaled(on, float2(l.repeats), t.first, t.past);
            }
            float3 near = turns ? corner_shares(t) : float3(1.0, 0.0, 0.0);
            uint nearest = heights ? 3 : lot.of(near);
            [loop]
            for (uint c = 0; c < (turns ? 3 : 1); c++)
            {
                if (near[c] <= 0.0 || (!heights && c != nearest))
                    continue;
                LayerPlace place = { layer | axis << 8, float2(t.past.x, upward(axis) * t.past.y) };
                float share = lies * faces[axis] * near[c];
                float2 turn = float2(1.0, 0.0);
                if (turns && (reads || !level))
                {
                    HexCorner corner = t.corner(c);
                    uint h = corner_hash(corner.id, seed);
                    place.what |= pcg(h) & 0xffff0000;
                    turn = place.turn(l);
                    float2 from = float2(corner.away.x, upward(axis) * corner.away.y) * (l.repeats / l.cells);
                    place.uv = float2(turn.x * from.x + turn.y * from.y, turn.x * from.y - turn.y * from.x) + float2(pcg_float(h + 1), pcg_float(h + 2));
                }
                float height = l.rise;
                if (reads)
                {
                    UvFootprint f = place_footprint(l, place, turn, steps, float2(-1.0));
                    UvFootprint uv[2] = { f, f };
                    if (report)
                        material_feedback(m, TEXTURE_DISPLACEMENT, uv);
                    height = l.scale * material_texture(m, TEXTURE_DISPLACEMENT, uv, float4(0.0)).x + l.offset;
                }
                contest.enter(place, share, height * p.room, soft);
            }
        }
    }
}

// The footprint of `place` of layer `l`, turned by `turn`, `steps` being those between the points that
// ask and `tap` as `UvFootprint.tap`.
public UvFootprint place_footprint(GroundLayer* l, LayerPlace place, float2 turn, Steps steps, float2 tap)
{
    float3 u, v;
    place_axes(turn, place.axis(), u, v);
    UvFootprint f;
    f.uv = place.uv;
    steps.along(u * l.repeats, v * l.repeats, f.dx, f.dy);
    f.tap = tap;
    f.inward = float2(0.0);
    return f;
}
