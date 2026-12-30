/// Tessellated producer entries: the pattern table, the records of generated clusters and
/// the barycentric arithmetic that keeps shared edges bit-identical.
///
/// A pattern dices a triangle with odd segment counts on its edges v0-v1, v1-v2 and v2-v0;
/// each edge's fixed-point factor q (FACTOR_ONE per segment) places its points, and a factor
/// of its own places the grid inside (`pattern.rs` describes the layout). Barycentrics
/// are integers in units of 1 / BARY_ONE: a corner stores the weights of v1 and v2, v0's
/// implied. Weights of points on a patch's edge depend only on that edge's factor, and
/// `place` rounds symmetrically, so the patches on both sides of an edge give its corners
/// the same weights and, interpolated with `precise`, the same positions.
module tessellation;

import orr_shaders.math;
import orr_shaders.abi;
__exported import orr_scene.subd_cage;

public static const uint MAX_DICE = 11;       ///< the most segments a pattern puts on an edge
public static const uint BARY_ONE = 1u << 30; ///< one in fixed-point barycentrics
// A pattern's own weights are multiples of this.
static const uint PATTERN_STEP = 1u << 6;
public static const uint FACTOR_ONE = 4096;  ///< one segment in fixed-point edge factors
static const uint COUNTS = (MAX_DICE + 1) / 2;
// What a pattern may have inside: nothing, by which edge is the short one, or a grid of an odd count from
// three.
static const uint INSIDES = COUNTS + 2;
public static const uint PATTERNS = COUNTS * COUNTS * COUNTS * INSIDES;  ///< patterns in the table

// Pattern vertex keys: kind in bits 0-1, corner, edge or side in bits 2-3, ring in bits
// 4-7, the index along the edge or side from bit 8.
static const uint KEY_CORNER = 0;
static const uint KEY_EDGE = 1;

/// One pattern of the table: its vertex keys and triangles.
public struct PatternGpu
{
    uint vertex_first; ///< in the table's vertices
    uint tri_first;    ///< in the table's triangles
    uint vertex_count; ///< vertex keys
    uint tri_count;    ///< triangles
}

/// The pattern table: PATTERNS records, their vertex keys and triangles (u8x3).
public struct PatternTable
{
    PatternGpu* patterns; ///< PATTERNS records
    uint* vertices;       ///< vertex keys
    uint8_t* triangles;   ///< u8x3 per triangle, pattern-local
}

// The odd segment count of fixed-point factor `q`, at least FACTOR_ONE.
uint factor_count(uint q)
{
    return 2 * ((q + FACTOR_ONE - 1) / (2 * FACTOR_ONE)) + 1;
}

/// The pattern that dices fixed-point factors `q`: of the edges, each from one segment to MAX_DICE, and
/// inside, as `fit_inside` gives it.
public uint pattern_index(uint4 q)
{
    uint3 n = uint3(factor_count(q.x), factor_count(q.y), factor_count(q.z)) / 2;
    uint inside = q.w < 3 ? q.w : factor_count(q.w) / 2 + 2;
    return ((n.x * COUNTS + n.y) * COUNTS + n.z) * INSIDES + inside;
}

/// The factors, of the edges and inside, at which pattern `index` has whole segments alone.
public uint4 pattern_factors(uint index)
{
    uint edges = index / INSIDES;
    uint inside = index % INSIDES;
    uint3 n = uint3(edges / (COUNTS * COUNTS), edges / COUNTS % COUNTS, edges % COUNTS);
    return uint4((2 * n + 1) * FACTOR_ONE, inside < 3 ? inside : (2 * inside - 3) * FACTOR_ONE);
}

/// Fixed-point factors, of the edges and inside, as `PatchItem.factors` and
/// `GeneratedClusterGpu.factors` hold them.
public void pack_factors(uint4 q, out uint packed[2])
{
    packed[0] = q.x | (q.y << 16);
    packed[1] = q.z | (q.w << 16);
}

/// The fixed-point factors `pack_factors` packed.
public uint4 unpack_factors(uint packed[2])
{
    return uint4(packed[0] & 0xffff, packed[0] >> 16, packed[1] & 0xffff, packed[1] >> 16);
}

// The share of the most that the grid inside may have for its corners to lie past the lines between
// the points of the edges nearest to them.
static const float ROOM = 0.9;

// How many segments as long as its first an edge of factor `q` would have, fixed-point.
float first_factor(uint q)
{
    float one = float(FACTOR_ONE);
    float over = float(q) - one;
    return q >= 3 * FACTOR_ONE ? float(q) : q > FACTOR_ONE ? 2.0 * one * (1.0 + one / over) : 1e30;
}

/// The factor nearest to `wanted` that the grid inside a triangle may have, its edges' being `q`: its
/// largest edge's while that has no more than three segments, then from three to MAX_DICE; and where
/// `wanted` is 0 or no edge has more than one segment, for nothing inside, the short edge, `shortest`.
public uint fit_inside(float wanted, uint3 q, uint shortest)
{
    uint most = max_component(q);
    if (wanted <= 0.0 || most <= FACTOR_ONE)
        return shortest;
    if (most <= 3 * FACTOR_ONE)
        return most;
    float3 first = float3(first_factor(q.x), first_factor(q.y), first_factor(q.z));
    float room = ROOM * min(min(first.x + first.y, first.y + first.z), first.z + first.x);
    float f = min(min(wanted, room), float(min(most, MAX_DICE * FACTOR_ONE)));
    return f > float(3 * FACTOR_ONE) ? uint(f) : 3 * FACTOR_ONE;
}

// Segment lengths of count `n` at factor `q`: full, then short.
uint2 segment_lengths(uint n, uint q)
{
    return uint2(2 * FACTOR_ONE, n >= 3 ? q - (n - 2) * FACTOR_ONE : 0);
}

// How far point `k` of a side of `c` segments lies along it: c - 2 full segments and two short ones
// beside its middle.
uint along(uint c, uint k, uint2 lengths)
{
    if (c < 2)
        return k * lengths.x;
    uint shorts = (k > (c - 2) / 2 ? 1 : 0) + (k > (c + 1) / 2 ? 1 : 0);
    return (k - shorts) * lengths.x + shorts * lengths.y;
}

// `num / den` in multiples of PATTERN_STEP, rounded half up.
uint scaled(uint num, uint den)
{
    uint64_t one = BARY_ONE / PATTERN_STEP;
    return uint((2 * one * num + den) / (2 * den)) * PATTERN_STEP;
}

// The weight point `s` of an edge with factor `q` gives the edge's far corner, quantized
// from whichever end is nearer.
uint edge_weight(uint s, uint q)
{
    uint n = factor_count(q);
    uint2 l = segment_lengths(n, q);
    bool first = 2 * s < n;
    uint w = scaled(along(n, first ? s : n - s, l), along(n, n, l));
    return first ? w : BARY_ONE - w;
}

/// The weights of the pattern vertex with `key` at fixed-point factors `q`, of the edges and inside.
public uint3 pattern_weights(uint key, uint4 q)
{
    uint e = (key >> 2) & 3;
    uint r = (key >> 4) & 15;
    uint k = key >> 8;
    uint3 w = uint3(0);
    uint kind = key & 3;
    if (kind == KEY_CORNER)
    {
        w[e] = BARY_ONE;
        return w;
    }
    if (kind == KEY_EDGE)
    {
        uint x = edge_weight(k, q[e]);
        w[e] = BARY_ONE - x;
        w[(e + 1) % 3] = x;
        return w;
    }
    uint n = factor_count(q.w);
    uint2 l = segment_lengths(n, q.w);
    uint total = along(n, n, l);
    // How far the point lies from corner `e` of a ring toward the two others: of the ring itself, or
    // for one of a single segment or a point, of the ring around it.
    uint side = n - 3 * r;
    uint ring = side > 1 ? r : r - 1;
    uint next = side > 1 ? along(side, k, l) : side == 1 ? l.x : l.y;
    uint last = side > 1 ? 0 : l.y;
    uint x[3];
    x[(e + 1) % 3] = ring * l.x + next;
    x[(e + 2) % 3] = ring * l.x + last;
    x[e] = total - x[(e + 1) % 3] - x[(e + 2) % 3];
    uint w1 = clamp(scaled(x[1], total), PATTERN_STEP, BARY_ONE - 2 * PATTERN_STEP);
    uint w2 = clamp(scaled(x[2], total), PATTERN_STEP, BARY_ONE - PATTERN_STEP - w1);
    return uint3(BARY_ONE - w1 - w2, w1, w2);
}

/// A generated cluster: the patch triangle it dices and the subpatch's corners in that
/// triangle's barycentrics, its cluster's `topology` the pattern that dices it; or, for a
/// batched cluster (`DIRECT_CLUSTER`), the whole patch triangles of one patch cluster it dices.
public struct GeneratedClusterGpu
{
    uint patch;      ///< patch cluster << 7 | triangle, in the entry's patch batch; triangle 0 for a batched cluster
    uint corners[6]; ///< w1, w2 per subpatch corner; zero for a batched cluster
    uint factors[2]; ///< its fixed-point factors, `pack_factors`; zero for a batched cluster
    uint zeros;      ///< its corners' zero weights, as PATCH_ZEROS; zero for a batched cluster
    /// A batched cluster's patch triangles, bit i for triangle i of the patch cluster; zero for
    /// a diced subpatch. Its vertices are the patch vertices its triangles use, in order, then
    /// each triangle's other pattern vertices; its triangles are each triangle's pattern's.
    uint batched[4];
}

/// Corner `i` of `corners` (w1, w2 per corner).
public uint3 corner_weights(uint corners[6], uint i)
{
    uint w1 = corners[2 * i];
    uint w2 = corners[2 * i + 1];
    return uint3(BARY_ONE - w1 - w2, w1, w2);
}

/// Sets corner `i` of `corners` to weights `w`, keeping v1's and v2's.
public void set_corner(inout uint corners[6], uint i, uint3 w)
{
    corners[2 * i] = w.y;
    corners[2 * i + 1] = w.z;
}

// `s / BARY_ONE` rounded so that r(s) + r(BARY_ONE^2 - s) == BARY_ONE.
uint round_symmetric(uint64_t s)
{
    static const uint64_t ONE = BARY_ONE;
    if (s <= (ONE / 2) * ONE)
        return uint((s + ONE / 2) / ONE);
    return uint(ONE - (ONE * ONE - s + ONE / 2) / ONE);
}

/// Which weights of each corner of a patch triangle are zero by construction: bit j of bits
/// 3i..3i + 2 is set when corner i's weight j is. Only points on a patch edge have a zero
/// weight, and they have it exactly.
public static const uint PATCH_ZEROS = 0x6 | (0x5 << 3) | (0x3 << 6);

/// The zero weights of the pattern vertex with `key` from its subpatch's corner `zeros`: a
/// corner's own, those shared by both ends of the subpatch edge it lies on, else none.
public uint vertex_zeros(uint key, uint zeros)
{
    uint e = (key >> 2) & 3;
    uint kind = key & 3;
    if (kind == KEY_CORNER)
        return (zeros >> (3 * e)) & 7;
    if (kind == KEY_EDGE)
        return (zeros >> (3 * e)) & (zeros >> (3 * ((e + 1) % 3))) & 7;
    return 0;
}

/// The point at weights `w` of a subpatch whose corners are `corners`, in the patch's
/// weights. A weight that is 0 at every corner stays 0, and where two weights are left
/// they still sum to BARY_ONE; a weight that is not zero by construction (`zeros`) but
/// rounds to zero takes a unit from the largest, so only points on a patch edge lie on it.
public uint3 place(uint3 w, uint corners[6], uint zeros)
{
    uint3 c0 = corner_weights(corners, 0);
    uint3 c1 = corner_weights(corners, 1);
    uint3 c2 = corner_weights(corners, 2);
    uint64_t s1 = uint64_t(w.x) * c0.y + uint64_t(w.y) * c1.y + uint64_t(w.z) * c2.y;
    uint64_t s2 = uint64_t(w.x) * c0.z + uint64_t(w.y) * c1.z + uint64_t(w.z) * c2.z;
    uint w1 = round_symmetric(s1);
    uint w2 = round_symmetric(s2);
    uint3 o = uint3(BARY_ONE - w1 - w2, w1, w2);
    for (uint j = 0; j < 3; j++)
    {
        if (o[j] == 0 && ((zeros >> j) & 1) == 0)
        {
            uint most = o.y > o.x ? 1 : 0;
            if (o.z > o[most])
                most = 2;
            o[most] -= 1;
            o[j] = 1;
        }
    }
    return o;
}

/// Fixed-point weights `w` as floats summing to 1.
public float3 bary_weights(uint3 w)
{
    return float3(w) * (1.0 / float(BARY_ONE));
}

/// The patch's undisplaced value at weights `w`, the same on both sides of a shared edge.
public float3 interpolate(float3 c[3], float3 w)
{
    precise float3 p = c[0] * w.x + c[1] * w.y + c[2] * w.z;
    return p;
}

/// `interpolate` of float2 values.
public float2 interpolate(float2 c[3], float3 w)
{
    precise float2 p = c[0] * w.x + c[1] * w.y + c[2] * w.z;
    return p;
}

/// `interpolate` of float4 values.
public float4 interpolate(float4 c[3], float3 w)
{
    precise float4 p = c[0] * w.x + c[1] * w.y + c[2] * w.z;
    return p;
}

/// A subpatch of a patch triangle on its way to the dice list; or a slice of a batch, the
/// patch triangles of one patch cluster whose edges take at most BATCH_DICE segments, which
/// `patches` emits as one cluster. A slice's `factors` are zero; its `corners` hold the
/// batch's first generated vertex, the slice's first batch vertex and its vertex count.
public struct PatchItem
{
    uint patch;      ///< patch cluster << 7 | triangle
    uint corners[6]; ///< w1, w2 per corner
    uint factors[2];      ///< fixed-point factors, `pack_factors`: split factors in a queue, dice factors in the dice list
    uint zeros;      ///< its corners' zero weights, as PATCH_ZEROS
    uint unseen;     ///< in the dice list: bit i set where no view saw corner i
}

/// The passes that split patches: a patch triangle takes up to $\mathit{MAX\_DICE}^{\mathit{TESS\_SPLITS} + 1}$ segments per edge.
[Host] public static const uint TESS_SPLITS = 3;

/// The most subpatches whose vertices one workgroup places.
[Host] public static const uint DICE_PACK = 4;

// `TessGpu.counters`, reset each time the patches are cut.
public static const uint TESS_QUEUE = 0;         ///< TESS_SPLITS: items for each split pass
public static const uint TESS_DICE = 3;          ///< items in the dice list
public static const uint TESS_PATCHES = 4;       ///< patch triangles read
public static const uint TESS_SPLIT_DROPPED = 5; ///< subpatches past a split queue, diced unsplit
public static const uint TESS_DICE_DROPPED = 6;  ///< subpatches and batched patch triangles past the dice list, dropped
public static const uint TESS_UNSEEN = 7;        ///< edges last frame's view did not see
public static const uint TESS_WELDED = 8;        ///< edge vertices given another's displaced position
public static const uint TESS_WELD_DROPPED = 9;  ///< edge vertices past the weld table
public static const uint TESS_SUBPATCHES = 10;   ///< subpatches to dice
public static const uint TESS_BATCHED = 11;      ///< patch triangles read in batches
public static const uint TESS_VERTICES = 12;     ///< vertices of the subpatches to dice
public static const uint TESS_PACKS = 13;        ///< DICE_PACK: items in each of `TessGpu.packs`
[Host] public static const uint TESS_COUNTERS = TESS_PACKS + DICE_PACK; ///< counters

/// How often the patches are cut in a frame at most, each time at a lower rate, for what they are
/// cut into to fit; the last time they stay whole.
[Host] public static const uint TESS_CUTS = 5;

/// `TessGpu.args` grids, three words each.
[Host] public static const uint TESS_ARGS_PATCHES = 0;
[Host] public static const uint TESS_ARGS_DICE = 3;  ///< the grid over the dice list
[Host] public static const uint TESS_ARGS_WELD = 6;  ///< the grid over the weld pass
[Host] public static const uint TESS_ARGS_SIGHT = 9; ///< the grid over the dice list, then over the patch clusters
[Host] public static const uint TESS_ARGS_SPLIT = 12; ///< TESS_SPLITS: the grid of each split pass
[Host] public static const uint TESS_ARGS = TESS_ARGS_SPLIT + 3 * TESS_SPLITS; ///< words of all of them

/// The most segments a batched patch triangle's edges take: larger patterns would crowd small
/// ones out of a batch, and fill a cluster of their own.
public static const uint BATCH_DICE = 3;
/// Where a batch's vertex owners start in its `TessGpu.batched` bytes, past 128 triangles:
/// per vertex the patch triangle and its pattern vertex it lies at, triangle << 8 | vertex (u16).
public static const uint TESS_BATCH_OWNERS = 3 * 128;
/// Where a batch's factors start in its `TessGpu.batched` bytes, past 256 vertex owners: per
/// patch triangle its fixed-point factors, `pack_factors`.
[Host] public static const uint TESS_BATCH_FACTORS = TESS_BATCH_OWNERS + 2 * 256;
/// Where they say, past 128 triangles' factors, which patch vertices no view saw: a byte each, 1 or 0.
public static const uint TESS_BATCH_UNSEEN = TESS_BATCH_FACTORS + 8 * 128;
/// Where they say how many patch vertices the batch uses, a uint: these are its first vertices.
public static const uint TESS_BATCH_USED = TESS_BATCH_UNSEEN + 256;
/// Bytes of `TessGpu.batched` per patch cluster, all of those.
[Host] public static const uint TESS_BATCH_BYTES = TESS_BATCH_USED + 16;

/// A tessellated entry's work memory.
public struct TessGpu
{
    PatchItem* queue[2];  ///< the split passes take turns in them: `queue_capacity` items each
    PatchItem* dice;      ///< the dice list, `dice_capacity` items
    uint* packs[DICE_PACK]; ///< of `dice`, those that go k + 1 to a workgroup, `dice_capacity` each
    float4* undisplaced;  ///< per generated vertex: its point before displacement; none where no vertices are welded; w the frame's weld tag on a patch triangle's edge, else 0
    uint* weld;           ///< weld_mask + 1 slots: a generated vertex + 1, 0 empty
    uint64_t* weld_owner; ///< per slot: the largest ~uv << 32 | ~vertex of its vertices
    uint* counters;       ///< TESS_*
    uint* args;           ///< TESS_ARGS_*
    SubdCopyGpu* subd;    ///< a subdivision copy's: patch triangles lie on its limit surface; null for producer kernels' patches
    uint8_t* batched;     ///< per patch cluster, TESS_BATCH_BYTES: its batch's triangles (u8x3), vertex owners and factors, and what no view saw
    uint queue_capacity;  ///< items per split queue
    uint dice_capacity;   ///< items in each dice list: a subpatch per cluster, and a batch's slices
    uint weld_mask;       ///< slots of `weld` minus 1, a power of two minus 1; 0 where no vertices are welded
    float reach;          ///< m, entry space: the most its displacement moves a point
}
