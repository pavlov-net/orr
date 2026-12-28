// What stands out of the ground beyond the relief of its layers: bedrock's blocks and loose stones.
//
// Bedrock breaks into beds that lie over each other, each cut across by two sets of joints into
// blocks. Some blocks stand out of a rock face and some have fallen out of it, each a little askew,
// and their edges are worn. The same at three sizes, from buttresses to what a hand holds.
//
// The beds and joints are planes through the world, bent a little, so a face shows level ledges and
// upright cracks whichever way it looks, and they go on around a corner.
module form;

import orr_shaders.math;
import orr_shaders.random;
import orr_terrain.ground.lattice;

/// How a layer's rock breaks.
public struct Beds
{
    float per_meter; ///< beds in a m; 0 for a layer that doesn't break
    float joints;    ///< blocks in a m along a bed
    float depth;     ///< m: from the deepest that blocks lie to the farthest they stand out
    float worn;      ///< m: how wide their worn edges are at least
    float2 dip;      ///< how much the beds rise per m along x and z
}

/// What the rock's form gives at a point.
public struct Form
{
    float height; ///< m: off the land, 0 on average
    float shade;  ///< how light its bed and block are among the others, -1 to 1
    float even;   ///< how much of the relief of what lies there it has room for: none at the edges of blocks
}

// The sizes from the largest, relative to the beds', and what share of the depth each has.
static const uint SIZES = 3;
static const float3 SIZE = float3(3.7, 1.0, 0.27);
static const float3 SHARE = float3(0.5, 0.33, 0.17);
// How far the ends of pieces lie off an even row of them at most, in their mean lengths.
static const float UNEVEN = 0.3;
// The widest an edge may be for a piece's two to stay apart.
static const float WIDEST_EDGE = 0.5 - UNEVEN;
// How deep a crack between two blocks is at most, as a share of how far apart they may stand.
static const float CRACK = 0.3;
// How wide a block's edge is at least, as a share of how far apart blocks may stand: triangles that
// stand off the land can't follow a side much steeper than this makes them.
static const float LEAN = 0.4;
// How far up a block's side its lip starts.
static const float LIP = 0.65;
// The directions along the ground that the joints cut across.
static const float2 ACROSS[2] = { float2(0.913, 0.408), float2(-0.292, 0.956) };

// The sizes of stones, relative to the largest, and how much of the ground those of each cover,
// relative to the smallest: large ones are rare.
static const float3 STONE_SIZE = float3(1.0, 0.43, 0.19);
static const float3 STONE_SHARE = float3(0.3, 0.6, 1.0);
// How much of the ground they cover where they lie thickest, relative to what they cover of all of it.
static const float THICKEST = 2.2;
// How far apart the places are where a stone may lie, in sizes, how far from its place it may lie
// and the widest half of one, in what they are apart.
static const float STONES_APART = 1.25;
static const float STONE_OFF = 0.35;
static const float STONE_HALF = 0.55;
// The faces around a stone: each other one is a side, and those between slope less and cut the edge of
// its top off. How wide the edges between faces are worn, in halves of the stone.
static const uint FACES = 12;
static const float WORN_FACES = 0.12;
// The share of the stones that lie deeper in the ground than the others.
static const float BURIED = 0.3;

/// A stone at a point.
public struct Stone
{
    float height; ///< m: how far it stands out of the ground there; 0 where none lies
    float wide;   ///< m
    float shade;  ///< how light it is among the others, -1 to 1
}

// What `of` has for size `k`. An array would lie in each thread's memory.
float of_size(float3 of, uint k)
{
    return k == 0 ? of.x : k == 1 ? of.y : of.z;
}

/// How long the finest that shows is where nothing is left of pieces, in what they are apart.
public static const float GONE = 0.3;

// How much shows of pieces of which `per_meter` lie in a m, with what is finer than `step` m gone.
float shown_of(float per_meter, float step)
{
    return 1.0 - smoothstep(0.1, GONE, step * per_meter);
}

/// Whether `rock_form` gives rock that breaks as `b` any blocks, `step` m being the finest that shows.
public bool rock_shows(Beds b, float step)
{
    return shown_of(max(b.per_meter, b.joints) / SIZE.x, step) > 0.0;
}

/// Whether `stone_form` gives any stones up to `size` m wide, `step` m being the finest that shows.
public bool stones_show(float size, float step)
{
    return shown_of(1.0 / (STONES_APART * STONE_SIZE.x * size), step) > 0.0;
}

float either_way(uint h)
{
    return 2.0 * pcg_float(h) - 1.0;
}

// A point of a row of pieces of uneven length.
struct Cut
{
    int pieces[2]; // the one the point is in, and the one past its nearer end
    float own;     // how much of the first the point has, the rest being the second's: half at the end
    float end;     // 1 at the end, 0 past its worn edge
    float past;    // how far past that edge the point is, in edges
}

Cut cut(int cell, float at, float edge, uint seed)
{
    float low = at - UNEVEN * either_way(uint(cell) + seed);
    float high = 1.0 + UNEVEN * either_way(uint(cell + 1) + seed) - at;
    Cut c;
    c.pieces[0] = low < 0.0 ? cell - 1 : high < 0.0 ? cell + 1 : cell;
    c.pieces[1] = low < 0.0 || high < 0.0 ? cell : low < high ? cell - 1 : cell + 1;
    float from_end = min(abs(low), abs(high)) / edge;
    float off = saturate(from_end);
    // Even up to the lip, which is round.
    float past = max(off - LIP, 0.0);
    float eased = (2.0 * off - past * past / (1.0 - LIP)) / (1.0 + LIP);
    c.own = 0.5 + 0.5 * eased;
    c.end = 1.0 - eased;
    c.past = max(from_end - 1.0, 0.0);
    return c;
}

// A place along a row of pieces: which it is by the mean length, and where in it.
struct RowPlace
{
    int cell;
    float at;

    RowPlace moved(float by)
    {
        float to = at + by;
        float below = floor(to);
        RowPlace p;
        p.cell = cell + int(below);
        p.at = to - below;
        return p;
    }

    float from_middle(int piece)
    {
        return float(cell - piece) + at - 0.5;
    }
}

// `dot(rate, p) + by` for the point `whole + rest` of the world in m.
RowPlace row_place(int3 whole, float3 rest, float3 rate, float by)
{
    RowPlace p;
    p.cell = 0;
    p.at = by;
    for (uint k = 0; k < 3; k++)
    {
        int cells;
        float in_cell;
        scaled(whole[k], rest[k], rate[k], cells, in_cell);
        p.cell += cells;
        p.at += in_cell;
    }
    return p.moved(0.0);
}

// Blocks of one size at a point: how far out their faces stand, 0 to 1, less the cracks between them.
// Relief comes back over `back` edges.
Form blocks(RowPlace up, RowPlace across, RowPlace along, float2 edges, float2 back, uint seed)
{
    Form f = Form();
    Cut bed = cut(up.cell, up.at, edges.x, seed);
    f.even = saturate(bed.past / back.x);
    [loop]
    for (uint i = 0; i < (bed.own < 1.0 ? 2 : 1); i++)
    {
        uint in_bed = pcg(uint(bed.pieces[i]) + pcg(seed + 1));
        float bed_share = i == 0 ? bed.own : 1.0 - bed.own;
        float stands = pcg_float(in_bed);
        RowPlace a = across.moved(pcg_float(in_bed + 1));
        Cut row = cut(a.cell, a.at, edges.y, in_bed + 2);
        [loop]
        for (uint j = 0; j < (row.own < 1.0 ? 2 : 1); j++)
        {
            uint in_row = pcg(uint(row.pieces[j]) + in_bed);
            float row_share = bed_share * (j == 0 ? row.own : 1.0 - row.own);
            RowPlace b = along.moved(pcg_float(in_row));
            Cut column = cut(b.cell, b.at, edges.y, in_row + 1);
            [loop]
            for (uint k = 0; k < (column.own < 1.0 ? 2 : 1); k++)
            {
                if (i + j + k == 0)
                    f.even = min(f.even, saturate(min(row.past, column.past) / back.y));
                uint block = pcg(uint(column.pieces[k]) + in_row);
                float share = row_share * (k == 0 ? column.own : 1.0 - column.own);
                float askew = either_way(block + 1) * up.from_middle(bed.pieces[i])
                    + either_way(block + 2) * a.from_middle(row.pieces[j])
                    + either_way(block + 3) * b.from_middle(column.pieces[k]);
                f.height += share * (0.5 * stands + 0.4 * pcg_float(block) + 0.1 + 0.12 * askew);
                f.height -= share * CRACK * max(max(bed.end, row.end), column.end);
                f.shade += share * (0.75 * (2.0 * stands - 1.0) + 0.25 * either_way(block + 4));
            }
        }
    }
    return f;
}

// m: how wide the edges of blocks of size `k` are that stand up to `depth` m apart and are `worn` m worn.
float edge_width(float depth, float worn, uint k)
{
    return max(worn, LEAN * of_size(SHARE, k) * depth);
}

/// m: how wide the edges of the largest blocks are.
public float edge_width(float depth, float worn)
{
    return edge_width(depth, worn, 0);
}

/// The form of rock that breaks as `b` at the point `whole + rest` of the world in m, `step` m being
/// the finest that shows, and what lies on it having all of its relief from `back` m past the edges of blocks.
public Form rock_form(Beds b, int3 whole, float3 rest, float step, float back, uint seed)
{
    Form f = { 0.0, 0.0, 1.0 };
    if (!rock_shows(b, step))
        return f;
    // The beds are folded a little and the joints are not straight.
    PlanePoint plan = { whole.xz, rest.xz };
    PlanePoint side = { int2(whole.x - whole.z, whole.y), float2(rest.x - rest.z, rest.y) };
    float folded = 0.9 * plane_noise(plan, 0.07 * b.per_meter, seed) + 0.2 * plane_noise(plan, 0.31 * b.per_meter, seed + 1);
    float2 bent = 0.25 * float2(plane_noise(side, 0.6 * b.joints, seed + 2), plane_noise(side, 0.6 * b.joints, seed + 3));

    float3 up = b.per_meter * float3(-b.dip.x, 1.0, -b.dip.y);
    [loop]
    for (uint k = 0; k < SIZES; k++)
    {
        float finer = 1.0 / of_size(SIZE, k);
        float2 per_meter = finer * float2(b.per_meter, b.joints);
        float2 steps = step * per_meter;
        float shown = shown_of(max(per_meter.x, per_meter.y), step);
        if (shown <= 0.0)
            break;
        float share = of_size(SHARE, k);
        float worn = edge_width(b.depth, b.worn, k);
        float2 edges = clamp(max(worn * per_meter, 2.0 * steps), 1e-3, WIDEST_EDGE);
        RowPlace beds = row_place(whole, rest, finer * up, finer * folded);
        RowPlace across = row_place(whole, rest, per_meter.y * float3(ACROSS[0].x, 0.0, ACROSS[0].y), finer * bent.x);
        RowPlace along = row_place(whole, rest, per_meter.y * float3(ACROSS[1].x, 0.0, ACROSS[1].y), finer * bent.y);
        Form at = blocks(beds, across, along, edges, back * per_meter / edges, pcg(seed + 4 + k));
        f.height += shown * share * b.depth * (at.height - 0.5);
        f.shade += shown * share * at.shade;
        f.even = min(f.even, 1.0 - shown * (1.0 - at.even));
    }
    return f;
}

// How much of the ground stones cover about `p` that are up to `size` m wide and cover `share` of it.
float stones_cover(PlanePoint p, float size, float share, uint seed)
{
    // They lie in drifts, with less between.
    float gathered = plane_noise(p, 0.11 / size, seed + 100) + 0.5 * plane_noise(p, 0.031 / size, seed + 101);
    return THICKEST * share * smoothstep(-0.35, 0.7, gathered);
}

// A place where a stone may lie, as a point sees it.
struct StonePlace
{
    uint h;     // its hash
    float half; // half the width of its stone, in what the places are apart
    float2 off; // from the stone's middle to the point, likewise

    // The place of hash `h` for the point that lies `at` from its corner, in what the places are apart.
    __init(uint h, float2 at)
    {
        this.h = h;
        // The large ones take their size from a square law, as what falls does.
        float smaller = pcg_float(h + 1);
        half = STONE_HALF * lerp(1.0, 0.45, smaller * smaller);
        off = at - 0.5 - STONE_OFF * float2(either_way(h + 2), either_way(h + 3));
    }

    // How much of the ground stones of its size cover about the stone's middle, `p` being the point and
    // `share` what they cover of all of it; 0 where that is too little for one to lie here. A stone has
    // one answer for all of it.
    float covered(PlanePoint p, float apart, float size, float share, uint seed)
    {
        float takes = pcg_float(h);
        if (takes >= THICKEST * share)
            return 0.0;
        PlanePoint middle = { p.whole, p.rest - apart * off };
        float there = stones_cover(middle, size, share, seed);
        return there > takes ? there : 0.0;
    }
}

// The most places of a size that `stones_apart` goes through.
static const int MOST_PLACES = 144;

/// m: how far apart the places are of the largest size of which `stone_form` may put a stone within `about` m
/// of `p` along each axis, seen from above; 0 where it puts none there.
public float stones_apart(PlanePoint p, float about, float size, float share, uint seed)
{
    [loop]
    for (uint k = 0; k < SIZES; k++)
    {
        float apart = STONES_APART * of_size(STONE_SIZE, k) * size;
        int2 cell;
        float2 at;
        scaled(p, float2(1.0 / apart), cell, at);
        // A stone's middle is up to STONE_OFF from that of its place, and it reaches STONE_HALF past it.
        float reach = about / apart + STONE_OFF + STONE_HALF - 0.5;
        int2 first = int2(floor(at - reach));
        int2 across = int2(floor(at + reach)) - first + 1;
        int places = across.x * across.y;
        // Among so many places one is taken to have a stone.
        bool some = places > MOST_PLACES;
        [loop]
        for (int j = 0; j < places && !some; j++)
        {
            int2 place = first + int2(j % across.x, j / across.x);
            StonePlace s = StonePlace(corner_hash(cell + place, seed + k), at - float2(place));
            // One that lies under the ground here may look out of it on its other side.
            some = all(abs(s.off) < about / apart + s.half)
                && s.covered(p, apart, size, share * of_size(STONE_SHARE, k), seed) > 0.0;
        }
        if (some)
            return apart;
    }
    return 0.0;
}

/// The highest of the stones at `p`, seen from above, that cover `share` of the ground and are up to
/// `size` m wide, `step` m being the finest that shows. They are angular, as if fallen from a cliff,
/// and lie in the ground, so none hangs over it.
public Stone stone_form(PlanePoint p, float size, float share, float step, uint seed)
{
    Stone best = Stone();
    if (!stones_show(size, step))
        return best;
    [loop]
    for (uint k = 0; k < SIZES; k++)
    {
        float apart = STONES_APART * of_size(STONE_SIZE, k) * size;
        float shown = shown_of(1.0 / apart, step);
        if (shown <= 0.0)
            break;
        int2 cell;
        float2 at;
        scaled(p, float2(1.0 / apart), cell, at);
        // No stone reaches past the four places nearest to the point.
        int2 first = int2(at.x < 0.5 ? -1 : 0, at.y < 0.5 ? -1 : 0);
        [loop]
        for (uint j = 0; j < 4; j++)
        {
            int2 place = first + int2(j & 1, j >> 1);
            uint h = corner_hash(cell + place, seed + k);
            StonePlace s = StonePlace(h, at - float2(place));
            float2 off = s.off;
            float turn = TWO_PI * pcg_float(h + 4);
            float co = cos(turn);
            float si = sin(turn);
            float2 q = float2(co * off.x + si * off.y, lerp(1.0, 1.4, pcg_float(h + 5)) * (co * off.y - si * off.x)) / s.half;
            if (dot(q, q) >= 1.0)
                continue;
            float there = s.covered(p, apart, size, share * of_size(STONE_SHARE, k), seed);
            if (there <= 0.0)
                continue;
            // In halves of the stone.
            float tall = lerp(0.35, 0.95, pcg_float(h + 6));
            // Where there get to be too few for it, it goes under rather than end.
            float below = 1.5 * tall * saturate(1.0 - (there - pcg_float(h)) / (BURIED * there));
            // Its top leans.
            float height = tall * (1.0 + 0.4 * (either_way(h + 7) * q.x + either_way(h + 8) * q.y));
            float2 toward = float2(1.0, 0.0);
            for (uint f = 0; f < FACES; f++)
            {
                uint r = h + 9 + 3 * f;
                float out = dot(q, toward) + 0.35 * either_way(r) * (toward.x * q.y - toward.y * q.x);
                float a = pcg_float(r + 1);
                float b = pcg_float(r + 2);
                float face = f % 2 == 0 ? lerp(1.2, 2.0, a) * (lerp(0.62, 0.98, b) - out)
                    : tall * lerp(0.5, 1.0, a) + lerp(0.3, 0.8, b) * (0.45 - out);
                float under = saturate(0.5 + 0.5 * (height - face) / WORN_FACES);
                height = lerp(height, face, under) - WORN_FACES * under * (1.0 - under);
                // Five twelfths of a turn on, which comes by every twelfth once.
                toward = float2(-0.866 * toward.x - 0.5 * toward.y, 0.5 * toward.x - 0.866 * toward.y);
            }
            height = (height - below) * shown * s.half * apart;
            if (height > best.height)
            {
                best.height = height;
                best.wide = 2.0 * s.half * apart;
                best.shade = either_way(h + 9 + 3 * FACES);
            }
        }
    }
    return best;
}
