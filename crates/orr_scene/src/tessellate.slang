// The tessellator: dices the patch triangles a tessellated entry's kernel emits into
// `SceneRoot.patches` into generated clusters in the entry's batch, once per frame for
// raster and ray tracing alike.
//
// `begin` resets the entry's counts and steers its rate, and where what the patches are then cut into
// does not fit its capacity, lowers the rate and has them cut again, the last time into nothing;
// `patches` classifies each patch triangle, and emits a patch cluster's triangles whose edges all
// take at most BATCH_DICE segments as one batch built directly; each of TESS_SPLITS `split`
// passes cuts the subpatches whose edges need more than MAX_DICE segments by the pattern of
// their split factors; `args` sizes `sight`, which notes the subpatch corners no view saw, and
// `dice`, which writes one generated cluster per subpatch and places every vertex, as many
// subpatches to a workgroup as it has threads for, on the patch triangle or a subdivision
// copy's limit surface, displaced through the linked `IDisplacement` with
// normals from finite differences of the displaced field, and a copy's uv sets and vertex color
// stream at each;
// `weld_clear`, `weld` and `weld_apply` give vertices on patch triangle edges that share an
// undisplaced point one displaced position, which closes uv seams; `finish` keeps the
// figures. An edge's factor depends only on its endpoints, this frame's and last frame's, so
// patches on both sides of it cut it alike: its undisplaced world length in pixels over the dice
// rate, the largest over the scene's foci each at its own pixels per radian, times the entry's
// rate scale, over 8 where no view's last render of the scene saw the triangles about the edge,
// where they were then, neither in its frustum nor in front of its HZB.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_shaders.packing;
import orr_scene.producer;
import orr_gpu.rtas;
import orr_scene.tables;
import orr_scene.tessellation;
import orr_scene.visibility;

// Its taps drive texture streaming.
export static const bool TEXTURE_FEEDBACK = true;
__exported import orr_scene.displacement;

extern struct Displace : IDisplacement = TextureDisplacement;

static const uint MAX_FACTOR = MAX_DICE * MAX_DICE * MAX_DICE * MAX_DICE * FACTOR_ONE;
// The sides of an even triangle, relative to the radius of the circle through its corners.
static const float EVEN_SIDE = 1.7320508;
// How high a triangle is over its longest side, relative to that, for one too thin to have points inside.
static const float THIN = 0.1;
// How many times faster than its edge's factor the next two pieces of a split grow.
static const uint SPLIT_GROWS = 4;
// How far from an edge's middle the triangles on both sides of it reach, by its length, where they
// are half squares: one whose edge is out of sight but not all of it is seen with it.
static const float TRIANGLES_ABOUT = 1.12;
// Edges no view sees ask for segments at this share of the rate, before their displacement
// takes longer ones: what they cast shows still.
static const float UNSEEN_RATE = 1.0 / 8.0;
// How long a segment is where the screen asks for none, in the entry's space: as good as no limit to
// the detail there, and unlike the length of an edge, the same for all patches about a point.
static const float UNASKED = 1e-3;
// The share of the capacity its patches leave uncut (`asked`) that an entry's rate is steered to in
// the frame that asks for the most.
static const float FULL = 0.85;
// The share a rate is lowered to ask for at once where what it asked for did not fit.
static const float FILL = 0.7;
// The most the rate changes by from frame to frame while all fits: too little to see.
static const float RATE_STEP = 1.01;
// For how many frames at least the most asked for counts. What is out of sight changes with a view's
// jitter, so these are as many as the longest cycle of jitters has: 8 times the square of 3, at a
// third of the output's size.
static const uint HELD = 72;
static const uint WELD_PROBES = 32;
// A `dice` workgroup places one vertex per thread, of up to DICE_PACK items.
static const uint DICE_THREADS = 128;

// A view whose sight sets how finely edges are diced.
struct EdgeView
{
    ViewConstants* now; ///< the camera it renders with this frame, `camera_constants`; null where the update did not know it
    SeenView* last;     ///< its last render of the scene; null at a camera cut and before its first
}

struct TessRoot
{
    SceneRoot* scene;
    TessGpu* tess;
    TessStateGpu* state;      // the entry's
    PatternTable* patterns;
    EdgeView* views;          // `view_count`
    uint view_count;
    uint entry;
    uint level;               // the split pass; of `begin`, how often the patches were cut before
    float dice_pixels;
    uint64_t _pad;
}
ORR_ROOT(TessRoot);

ProducerGpu entry()
{
    return root.scene.producers[root.entry];
}

ProducerBatch patches()
{
    return root.scene.patches[root.entry];
}

ProducerBatch drawn()
{
    return root.scene.batches[root.entry];
}

// An item's fixed-point factors, the edges' each from one segment to MAX_DICE.
uint4 item_factors(PatchItem item)
{
    uint4 q = unpack_factors(item.factors);
    return uint4(clamp(q.xyz, FACTOR_ONE, MAX_DICE * FACTOR_ONE), min(q.w, MAX_DICE * FACTOR_ONE));
}

// One patch triangle: entry-space corners, attributes and words, and for a subdivision
// copy the base triangle it covers.
struct Patch
{
    ProducerClusterGpu cluster;
    ProducerTriangle current;
    ProducerTriangle previous;
    float3 normals[3];          // `current`'s
    float3 previous_normals[3];
    bool has_previous;
    SubdTriangleGpu base;
}

Patch load_patch(uint code)
{
    ProducerBatch b = patches();
    Patch p;
    p.cluster = b.clusters[code >> 7];
    p.current = producer_triangle(b, p.cluster, code & 127, false);
    p.has_previous = b.previous != nullptr;
    p.previous = producer_triangle(b, p.cluster, code & 127, p.has_previous);
    for (uint i = 0; i < 3; i++)
    {
        p.normals[i] = p.current.corners.attributes[i].normal();
        p.previous_normals[i] = p.previous.corners.attributes[i].normal();
    }
    p.base = SubdTriangleGpu();
    SubdCopyGpu* c = root.tess.subd;
    if (c != nullptr)
        p.base = c.cage.triangles[c.cage.clusters[code >> 7].z + (code & 127)];
    return p;
}

// What edge factors read: the entry's group entry, placed relative to the first focus where
// `placed`, and relative to the first view (`EdgeView`) as it is now and as its last render had it.
struct Rates
{
    GroupGpu* group;
    uint index;
    Placement focus;
    bool placed;
    Placement now;
    bool now_known;
    Placement last;
    bool last_known;
    float scale;
    float reach;
}

// Where its group hid it at view `v`'s last render, that render's depth holds nothing of it,
// and it is tested where it is now. False where its group hides it now too.
bool view_placement(Rates r, ViewConstants* v, out Placement p)
{
    return placement(r.group, true, r.index, v, p) || placement(r.group, false, r.index, v, p);
}

Rates rates()
{
    Rates r;
    r.scale = root.state.rate_scale;
    r.reach = root.tess.reach;
    ProducerGpu p = entry();
    SceneRoot* s = root.scene;
    r.group = s.groups + p.group;
    r.index = p.group_index;
    r.placed = focus_placement(s, r.group, r.index, 0, r.focus);
    if (!r.placed)
        r.focus = Placement();
    r.now = Placement();
    r.last = Placement();
    EdgeView* v = root.views;
    r.now_known = root.view_count > 0 && v.now != nullptr && placement(r.group, false, r.index, v.now, r.now);
    r.last_known = root.view_count > 0 && v.last != nullptr && view_placement(r, v.last.view, r.last);
    return r;
}

// A sphere in entry space.
struct Sphere
{
    float3 center;
    float radius;
}

// Whether view `i` sees `sphere`, which was `before` last frame. A placement not known is seen.
bool seen_by(Rates r, uint i, Sphere sphere, Sphere before)
{
    EdgeView v = root.views[i];
    Placement last = r.last;
    bool last_known = i == 0 ? r.last_known : v.last != nullptr && view_placement(r, v.last.view, last);
    float3 center = place(last, before.center);
    precise float radius = before.radius * last.scale;
    if (v.now == nullptr)
        return !last_known || !sphere_unseen(v.last, false, center, radius);
    Placement now = r.now;
    if (!(i == 0 ? r.now_known : placement(r.group, false, r.index, v.now, now)))
        return true;
    precise float around = sphere.radius * now.scale;
    if (!sphere_visible(v.now, place(now, sphere.center), around))
        return false;
    // The HZB tells nothing of what lay outside its render's frustum.
    return !last_known || !sphere_visible(v.last.view, center, radius) || !sphere_unseen(v.last, false, center, radius);
}

// Whether some view sees `sphere`, which was `before` last frame. Without a view, it is seen.
bool seen(Rates r, Sphere sphere, Sphere before)
{
    for (uint i = 0; i < root.view_count; i++)
    {
        if (seen_by(r, i, sphere, before))
            return true;
    }
    return root.view_count == 0;
}

// The sphere that holds what the undisplaced points within `radius` of the middle of `i` are moved to.
Sphere displaced_about(Rates r, SegmentInput i, float radius)
{
    precise float3 center = 0.5 * (i.from + i.to);
    precise float around = radius;
    if (!Displace.displaced_sphere(i, center, around))
        around = radius + r.reach;
    return { center, around };
}

// The segments an edge asks for per m of the world where its nearer end is that of `a` and `b` (entry
// space), before its displacement takes longer ones; 0 where the entry has no focus or its group
// hides it. The largest over the foci; relative to each it rounds as a scene with only that focus.
float segments_per_m(Rates r, float3 a, float3 b)
{
    SceneRoot* s = root.scene;
    precise float most = 0.0;
    uint foci = r.placed ? s.focus_count : 0;
    for (uint k = 0; k < foci; k++)
    {
        // Only the translation differs from focus to focus.
        Placement q = r.focus;
        if (k > 0)
            q.translation = focus_translation(s, r.group, r.index, k);
        precise float d = max(min(length(place(q, a)), length(place(q, b))), FOCUS_NEAR);
        precise float at = s.foci[k].offset.w / d;
        most = max(most, at);
    }
    precise float rate = most / root.dice_pixels * r.scale;
    return rate;
}

// What the entry's displacement is asked of the segment from `from` to `to`, off by at most `error`.
SegmentInput segment_input(float3 from, float3 to, float error, uint64_t data)
{
    SegmentInput i = SegmentInput();
    i.from = from;
    i.to = to;
    i.displacement = entry().displacement;
    i.user_tag = entry().user_tag;
    i.error = error;
    i.scene = root.scene;
    i.data = data;
    return i;
}

// Segments edge a-b asks for, which ran from `a0` to `b0` last frame: the same from either
// end, bit for bit.
float edge_factor(Rates r, float3 a, float3 b, float3 a0, float3 b0, uint64_t data)
{
    if (root.scene.focus_count == 0)
        return 1.0;
    precise float t = length(mul(r.focus.linear, a - b)) * segments_per_m(r, a, b);
    // An edge of no length, or of an entry its group hides, asks for nothing.
    if (!(t > 0.0))
        return t;
    precise float whole = length(a - b);
    precise float error = whole / t;
    precise float longest = Displace.longest_segment(segment_input(a, b, error, data));
    t *= error / longest;
    if (t <= 1.0)
        return t;
    precise float radius = TRIANGLES_ABOUT * whole;
    precise float before = TRIANGLES_ABOUT * length(a0 - b0);
    if (seen(r, displaced_about(r, segment_input(a, b, error, data), radius), displaced_about(r, segment_input(a0, b0, error, data), before)))
        return t;
    InterlockedAdd(root.tess.counters[TESS_UNSEEN], 1);
    precise float coarse = whole / Displace.longest_segment(segment_input(a, b, error / UNSEEN_RATE, data));
    return coarse;
}

// The dice list item of the whole patch triangle `patch`.
PatchItem whole_triangle(uint patch)
{
    PatchItem item = PatchItem();
    item.patch = patch;
    set_corner(item.corners, 0, uint3(BARY_ONE, 0, 0));
    set_corner(item.corners, 1, uint3(0, BARY_ONE, 0));
    set_corner(item.corners, 2, uint3(0, 0, BARY_ONE));
    item.zeros = PATCH_ZEROS;
    return item;
}

// Whether dice list item `item` is a batch.
bool is_batch(PatchItem item)
{
    return item.factors[0] == 0;
}

// The pattern of subpatch `item`.
PatternGpu item_pattern(PatchItem item)
{
    return root.patterns.patterns[pattern_index(item_factors(item))];
}

// Has `dice` place the vertices of item `item` of the dice list, `pack` such items to a workgroup.
void push_pack(uint pack, uint item)
{
    uint at;
    InterlockedAdd(root.tess.counters[TESS_PACKS + pack - 1], 1, at);
    root.tess.packs[pack - 1][at] = item;
}

// Sends subpatch `item` to the dice list, with as many to a workgroup as it has threads for.
void push_dice(PatchItem item)
{
    TessGpu* t = root.tess;
    uint vertices = item_pattern(item).vertex_count;
    InterlockedAdd(t.counters[TESS_SUBPATCHES], 1);
    InterlockedAdd(t.counters[TESS_VERTICES], vertices);
    uint at;
    InterlockedAdd(t.counters[TESS_DICE], 1, at);
    if (at >= t.dice_capacity)
    {
        InterlockedAdd(t.counters[TESS_DICE_DROPPED], 1);
        return;
    }
    t.dice[at] = item;
    push_pack(clamp(DICE_THREADS / vertices, 1, DICE_PACK), at);
}

// The items in the dice list.
uint dice_items()
{
    return min(root.tess.counters[TESS_DICE], root.tess.dice_capacity);
}

// The workgroups that place `pack` items each.
uint dice_groups(uint pack)
{
    return (root.tess.counters[TESS_PACKS + pack - 1] + pack - 1) / pack;
}

// The material of patch cluster `k`, or the first for one without.
uint patch_material(ProducerClusterGpu k)
{
    uint m = producer_material(entry(), k);
    return m == MATERIAL_NONE ? 0 : m;
}

// The least component of `v`.
uint shortest(float3 v)
{
    return v.x <= v.y && v.x <= v.z ? 0 : v.y <= v.z ? 1 : 2;
}

// What the edges of a subpatch ask for, and the grid inside it: fixed-point factors, the edges' of at
// least one segment and all of at most what the splits reach.
struct Asked
{
    uint3 edges;
    float inside; // 0 for a thin subpatch, which has nothing inside
    uint shortest; // the edge
}

// The factors of the subpatch with corners at `p`, at `p0` last frame.
Asked subpatch_factors(Rates r, float3 p[3], float3 p0[3], uint64_t data)
{
    float3 t;
    // What displaces the ends of an edge is long, so one loop asks for all three.
    [loop]
    for (uint k = 0; k < 3; k++)
    {
        uint to = (k + 1) % 3;
        t[k] = edge_factor(r, p[k], p[to], p0[k], p0[to], data);
    }
    float3 f = round(t * float(FACTOR_ONE));
    Asked a;
    // NaN asks for one segment.
    a.edges = select(f >= float(FACTOR_ONE), uint3(min(f, float(MAX_FACTOR))), uint3(FACTOR_ONE));
    // Inside, triangles whose corners lie on circles as large as those of even ones of the edges'
    // mean segments per m: how far a triangle's slope is off what it stands for goes with that circle,
    // far larger for a blunt triangle than for an even one of its area.
    float3 u = mul(r.focus.linear, p[1] - p[0]);
    float3 v = mul(r.focus.linear, p[2] - p[0]);
    float3 sides = float3(length(u), length(v - u), length(v));
    float longest = max_component(sides);
    float twice = length(cross(u, v));
    a.shortest = shortest(sides);
    a.inside = 0.0;
    if (twice > THIN * longest * longest)
    {
        // The circle's radius is the product of the sides over twice `twice`, so an edge's segments
        // per m times it leaves the other two sides.
        float across = dot(float3(a.edges), sides.yzx * sides.zxy) / (2.0 * twice);
        a.inside = min(EVEN_SIDE * across / 3.0, float(max_component(a.edges)));
    }
    return a;
}

// How many pieces a split cuts an edge of fixed-point factor `q` into: enough for none to need more
// than MAX_DICE segments. They are even pieces of an odd count but over short ranges of `q`, where
// the next two grow out of nothing, so that subpatch corners move continuously with the factors as
// dice points do and few subpatches are slivers.
uint split_factor(uint q)
{
    static const uint TWO = 2 * FACTOR_ONE;
    uint least = clamp((q + MAX_DICE - 1) / MAX_DICE, FACTOR_ONE, MAX_DICE * FACTOR_ONE);
    uint past = (least - FACTOR_ONE) % TWO;
    return least - past + min(past * SPLIT_GROWS, past > 0 ? TWO : 0);
}

// Sends the subpatch that asks for `asked` to the split queue of pass `level` or the dice list.
void classify(inout PatchItem item, Asked asked, uint level)
{
    uint3 q = asked.edges;
    TessGpu* g = root.tess;
    if (max_component(q) > MAX_DICE * FACTOR_ONE && level < TESS_SPLITS)
    {
        uint3 split = uint3(split_factor(q.x), split_factor(q.y), split_factor(q.z));
        uint at;
        InterlockedAdd(g.counters[TESS_QUEUE + level], 1, at);
        if (at < g.queue_capacity)
        {
            // Beside an edge that stays whole, a point inside would leave a subpatch as long as the edge
            // and nearly flat. So those inside come all at once, when the last edge splits.
            bool points = asked.inside > 0.0 && all(split > FACTOR_ONE);
            float inside = points ? float(split_factor(uint(asked.inside))) : 0.0;
            // Without them the pieces of the two edges that are cut the most meet, unless all three lie
            // along each other.
            uint least = asked.inside > 0.0 ? shortest(float3(split)) : asked.shortest;
            pack_factors(uint4(split, fit_inside(inside, split, least)), item.factors);
            g.queue[level & 1][at] = item;
            uint* grid = g.args + TESS_ARGS_SPLIT + 3 * level;
            uint2 size = grid_size(at + 1);
            InterlockedMax(grid[0], size.x);
            if (size.y > 1)
                InterlockedMax(grid[1], size.y);
            return;
        }
        InterlockedAdd(g.counters[TESS_SPLIT_DROPPED], 1);
    }
    q = min(q, MAX_DICE * FACTOR_ONE);
    pack_factors(uint4(q, fit_inside(asked.inside, q, asked.shortest)), item.factors);
    push_dice(item);
}

// The point of the patch triangle at `corner`, last frame's with `previous`.
float3 corner_point(Patch pt, uint3 corner, bool previous)
{
    ProducerTriangle tri = previous ? pt.previous : pt.current;
    float3 c[3] = tri.corners.position;
    return interpolate(c, bary_weights(corner));
}

// The corners of triangle `i` of patch cluster `k`, last frame's with `previous` where the
// batch keeps them, as `load_patch` reads them.
void patch_corners(ProducerBatch b, ProducerClusterGpu k, uint i, bool previous, out float3 p[3])
{
    uint3 c = cluster_corners(k, i) + k.first_vertex;
    float3* positions = previous && b.previous != nullptr ? b.previous : b.positions;
    for (uint j = 0; j < 3; j++)
        p[j] = positions[c[j]];
}

// The share that `taken` takes up of what `least` leaves of `capacity`.
float share_of_rest(uint taken, uint least, uint capacity)
{
    return (float(taken) - float(least)) / max(float(capacity) - float(least), 1.0);
}

// The largest share that what the patches are cut into asks for of the capacity they leave uncut,
// the only part that goes with the rate.
float asked()
{
    TessGpu* t = root.tess;
    ProducerBatch d = drawn();
    ProducerBatch uncut = patches();
    float clusters = share_of_rest(*d.cluster_count + t.counters[TESS_SUBPATCHES], emitted_clusters(uncut), d.max_clusters);
    float vertices = share_of_rest(*d.vertex_count + t.counters[TESS_VERTICES], min(*uncut.vertex_count, uncut.max_vertices), d.max_vertices);
    uint split = t.counters[TESS_SPLIT_DROPPED];
    float queued = split > 0 ? 1.0 + float(split) / float(max(t.queue_capacity, 1)) : 0.0;
    // The dice list has room for all that fits the clusters.
    return max(max(clusters, vertices), queued);
}

// Whether all that the patches are cut into has room.
bool fits()
{
    TessGpu* t = root.tess;
    ProducerBatch d = drawn();
    return *d.cluster_count + t.counters[TESS_SUBPATCHES] <= d.max_clusters && *d.vertex_count + t.counters[TESS_VERTICES] <= d.max_vertices &&
           t.counters[TESS_DICE] <= t.dice_capacity && t.counters[TESS_SPLIT_DROPPED] == 0;
}

// Keeps that the patches asked for `usage` at rate `scale`.
void note(float usage, float scale)
{
    TessStateGpu* st = root.state;
    st.need = max(st.need, usage / (scale * scale));
}

// The rate at which the patches would have asked for FULL of the capacity in the frame that asked for
// the most of late, or a step from last frame's toward it. Even segments along a surface grow in
// number with the square of the rate; where they do otherwise, later frames correct it.
float steered()
{
    TessStateGpu* st = root.state;
    float last = st.rate_scale;
    bool viewed = root.view_count > 0;
    if (viewed && st.viewed == 0)
    {
        // With no view to tell what is out of sight, all edges asked at the full rate, far more than
        // they do from now on.
        last = 0.0;
        st.need = 0.0;
        st.need_before = 0.0;
        st.held = 0;
    }
    st.viewed = uint(viewed);
    float need = max(st.need, st.need_before);
    if (++st.held == HELD)
    {
        st.need_before = st.need;
        st.need = 0.0;
        st.held = 0;
    }
    float to = need > FULL ? sqrt(FULL / need) : 1.0;
    // A new entry, one a view shows first, or one drawn uncut last frame has no rate to step from.
    st.before = last > 0.0 ? last : to;
    return clamp(to, st.before / RATE_STEP, st.before * RATE_STEP);
}

// The rate to cut the patches at again where what they were cut into at the last one did not fit.
float lowered()
{
    TessStateGpu* st = root.state;
    float scale = st.rate_scale;
    // Patches that leave no room take no share of it.
    float usage = max(asked(), 1.0);
    note(usage, scale);
    // Uncut, they take what they were given room for.
    if (root.level + 1 == TESS_CUTS)
        return 0.0;
    // A rate that rose since last frame goes back first: that fit then, however much more a slightly
    // higher one asks for.
    if (scale > st.before)
        return st.before;
    // Where the square of the rate did not take it low enough, the rate itself.
    float share = FILL / usage;
    return scale * (scale < st.before ? share : sqrt(share));
}

// Steers the rate by the capacity asked for up to last frame and resets this frame's counts. After
// the patches were cut this frame, lowers the rate for them to be cut again where they did not fit.
[shader("compute")]
[numthreads(1, 1, 1)]
void begin(uint3 id: SV_DispatchThreadID)
{
    TessGpu* t = root.tess;
    TessStateGpu* st = root.state;
    if (root.level == 0)
        st.rate_scale = steered();
    else if (fits())
    {
        // Neither the patches nor the split passes run again.
        write_grid(t.args + TESS_ARGS_PATCHES, 0);
        empty_splits();
        return;
    }
    else
        st.rate_scale = lowered();
    for (uint i = 0; i < TESS_COUNTERS; i++)
        t.counters[i] = 0;
    ProducerBatch d = drawn();
    *d.cluster_count = 0;
    *d.vertex_count = 0;
    *d.direct_count = 0;
    write_grid(t.args + TESS_ARGS_PATCHES, emitted_clusters(patches()));
    empty_splits();
}

// Leaves the split passes nothing: `classify` grows the grid of the one it queues for.
void empty_splits()
{
    for (uint k = 0; k < TESS_SPLITS; k++)
    {
        uint* grid = root.tess.args + TESS_ARGS_SPLIT + 3 * k;
        grid[0] = 0;
        grid[1] = 1;
        grid[2] = 1;
    }
}

// A patch cluster's batch: its patch triangles' bits, the patch vertices they use, per patch
// vertex the first patch triangle and corner that uses it (triangle << 8 | corner), and the
// batch's triangle and own vertex counts, packed as `patches` scans them.
groupshared uint g_batched[4];
groupshared uint g_used[8];
groupshared uint g_owner[256];
groupshared uint g_scan[128];
groupshared uint g_totals;

// The set bits of `mask` below bit `i`.
uint bits_below<let N : int>(uint mask[N], uint i)
{
    uint n = countbits(mask[i >> 5] & ((1u << (i & 31)) - 1));
    for (uint w = 0; w < i >> 5; w++)
        n += countbits(mask[w]);
    return n;
}

// A patch cluster's batch bytes, `TESS_BATCH_BYTES` at patch cluster `c`.
uint8_t* batch_bytes(uint c)
{
    return root.tess.batched + uint64_t(TESS_BATCH_BYTES) * c;
}

// `x` summed over the workgroup's threads up to `thread`, inclusive.
uint scan(uint x, uint thread)
{
    g_scan[thread] = x;
    GroupMemoryBarrierWithGroupSync();
    for (uint d = 1; d < 128; d <<= 1)
    {
        uint y = thread >= d ? g_scan[thread - d] : 0;
        GroupMemoryBarrierWithGroupSync();
        g_scan[thread] += y;
        GroupMemoryBarrierWithGroupSync();
    }
    return g_scan[thread];
}

// One workgroup per patch cluster, one thread per triangle. Triangles whose edges all take at
// most BATCH_DICE segments, in order while they fit one cluster, make one batch, diced whole
// into one cluster over the patch vertices they share and their own, in place of a small
// cluster each.
[shader("compute")]
[numthreads(128, 1, 1)]
void patches(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    ProducerBatch b = patches();
    uint c = grid_index(group);
    if (c >= emitted_clusters(b))
        return;
    ProducerClusterGpu k = b.clusters[c];
    if (!producer_cluster_valid(b, k))
        return;
    if (thread < 4)
        g_batched[thread] = 0;
    if (thread < 8)
        g_used[thread] = 0;
    if (thread == 0)
        g_totals = 0;
    g_owner[thread] = 0xffffffff;
    g_owner[thread + 128] = 0xffffffff;
    Asked asked = Asked();
    uint4 q = uint4(0);
    uint3 tri = uint3(0);
    PatternGpu pattern = PatternGpu();
    bool small = false;
    if (thread < k.tri_count)
    {
        tri = cluster_corners(k, thread);
        InterlockedAdd(root.tess.counters[TESS_PATCHES], 1);
        float3 p[3], p0[3];
        patch_corners(b, k, thread, false, p);
        patch_corners(b, k, thread, true, p0);
        asked = subpatch_factors(rates(), p, p0, consumer_data(root.scene, root.scene.materials + patch_material(k)));
        // A corner past the cluster's vertices would take a batch past its own.
        small = max_component(asked.edges) <= BATCH_DICE * FACTOR_ONE && all(tri < k.vertex_count);
        if (small)
        {
            q = uint4(asked.edges, fit_inside(asked.inside, asked.edges, asked.shortest));
            pattern = root.patterns.patterns[pattern_index(q)];
        }
    }
    // Triangles in the low half, vertices other than the corners in the high half.
    uint own = small ? pattern.tri_count | ((pattern.vertex_count - 3) << 16) : 0;
    uint end = scan(own, thread);
    bool batched = small && (end & 0xffff) <= 128 && k.vertex_count + (end >> 16) <= 256;
    if (batched)
    {
        InterlockedOr(g_batched[thread >> 5], 1u << (thread & 31));
        for (uint j = 0; j < 3; j++)
        {
            InterlockedOr(g_used[tri[j] >> 5], 1u << (tri[j] & 31));
            InterlockedMin(g_owner[tri[j]], (thread << 8) | j);
        }
        // Both halves grow with the thread, so the last one's is the largest.
        InterlockedMax(g_totals, end);
    }
    else if (thread < k.tri_count)
    {
        PatchItem item = whole_triangle((c << 7) | thread);
        classify(item, asked, 0);
    }
    GroupMemoryBarrierWithGroupSync();
    uint used = 0;
    for (uint w = 0; w < 8; w++)
        used += countbits(g_used[w]);
    uint8_t* out = batch_bytes(c);
    if (thread == 0)
        *(uint*)(out + TESS_BATCH_USED) = used;
    uint totals = g_totals;
    if (totals == 0)
        return;
    uint16_t* owners = (uint16_t*)(out + TESS_BATCH_OWNERS);
    if (batched)
    {
        uint start = end - own;
        uint first = start & 0xffff;
        uint base = used + (start >> 16);
        PatternTable* table = root.patterns;
        uint3 corner = uint3(bits_below(g_used, tri.x), bits_below(g_used, tri.y), bits_below(g_used, tri.z));
        for (uint i = 0; i < pattern.tri_count; i++)
        {
            for (uint j = 0; j < 3; j++)
            {
                uint v = table.triangles[3 * (pattern.tri_first + i) + j];
                out[3 * (first + i) + j] = uint8_t(v < 3 ? corner[v] : base + v - 3);
            }
        }
        for (uint v = 3; v < pattern.vertex_count; v++)
            owners[base + v - 3] = uint16_t((thread << 8) | v);
        uint factors[2];
        pack_factors(q, factors);
        uint* at = (uint*)(out + TESS_BATCH_FACTORS) + 2 * thread;
        at[0] = factors[0];
        at[1] = factors[1];
    }
    // Corners index up to 255, whatever the cluster's vertex count.
    for (uint v = thread; v < 256; v += 128)
    {
        if ((g_used[v >> 5] & (1u << (v & 31))) != 0)
            owners[bits_below(g_used, v)] = uint16_t(g_owner[v]);
    }
    if (thread == 0)
        emit_batch(c, k, totals & 0xffff, used + (totals >> 16));
}

// Emits patch cluster `c`'s batch of `triangles` over `vertices` as one cluster, and sends its
// slices of up to DICE_THREADS vertices to the dice list: all of them, or where they do not
// all fit, those that do, placing nothing.
void emit_batch(uint c, ProducerClusterGpu k, uint triangles, uint vertices)
{
    TessGpu* t = root.tess;
    uint members = countbits(g_batched[0]) + countbits(g_batched[1]) + countbits(g_batched[2])
        + countbits(g_batched[3]);
    uint slices = (vertices + DICE_THREADS - 1) / DICE_THREADS;
    uint at;
    InterlockedAdd(t.counters[TESS_DICE], slices, at);
    ProducerBatch d = drawn();
    uint first = NO_ROOM;
    if (at + slices <= t.dice_capacity)
    {
        InterlockedAdd(t.counters[TESS_BATCHED], members);
        first = alloc_vertices(d, vertices);
        uint cluster = first == NO_ROOM ? NO_ROOM
                                        : emit_direct_cluster(d, triangles, vertices, first, batch_bytes(c), k.material, k.user);
        // Vertices allocated without a cluster are placed all the same, as the weld reads them.
        if (cluster != NO_ROOM && d.generated != nullptr)
        {
            GeneratedClusterGpu g = GeneratedClusterGpu();
            g.patch = c << 7;
            g.batched = g_batched;
            d.generated[cluster] = g;
        }
    }
    else
        InterlockedAdd(t.counters[TESS_DICE_DROPPED], members);
    for (uint s = 0; s < slices && at + s < t.dice_capacity; s++)
    {
        PatchItem item = PatchItem();
        item.patch = c << 7;
        item.corners[0] = first;
        item.corners[1] = s * DICE_THREADS;
        item.corners[2] = first == NO_ROOM ? 0 : min(DICE_THREADS, vertices - s * DICE_THREADS);
        t.dice[at + s] = item;
        push_pack(1, at + s);
    }
}

// Sizes the sight and dice passes and keeps the capacity asked for, unless the patches are drawn uncut.
[shader("compute")]
[numthreads(1, 1, 1)]
void args(uint3 id: SV_DispatchThreadID)
{
    TessGpu* t = root.tess;
    if (root.state.rate_scale > 0.0)
        note(asked(), root.state.rate_scale);
    uint groups = 0;
    for (uint pack = 1; pack <= DICE_PACK; pack++)
        groups += dice_groups(pack);
    write_grid(t.args + TESS_ARGS_SIGHT, (dice_items() + 63) / 64 + emitted_clusters(patches()));
    write_grid(t.args + TESS_ARGS_DICE, groups);
}

// One workgroup per subpatch of split pass `level`, one thread per triangle of its pattern, which
// becomes a subpatch of the next level.
[shader("compute")]
[numthreads(128, 1, 1)]
void split(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    TessGpu* t = root.tess;
    uint level = root.level;
    uint i = grid_index(group);
    if (i >= min(t.counters[TESS_QUEUE + level], t.queue_capacity))
        return;
    PatchItem item = t.queue[level & 1][i];
    PatternTable* table = root.patterns;
    uint4 q = item_factors(item);
    PatternGpu pattern = table.patterns[pattern_index(q)];
    if (thread >= pattern.tri_count)
        return;
    Patch pt = load_patch(item.patch);
    uint8_t* tri = table.triangles + 3 * (pattern.tri_first + thread);
    PatchItem child = item;
    child.zeros = 0;
    float3 p[3], p0[3];
    for (uint j = 0; j < 3; j++)
    {
        uint key = table.vertices[pattern.vertex_first + uint(tri[j])];
        uint zeros = vertex_zeros(key, item.zeros);
        child.zeros |= zeros << (3 * j);
        uint3 c = place(pattern_weights(key, q), item.corners, zeros);
        set_corner(child.corners, j, c);
        p[j] = corner_point(pt, c, false);
        p0[j] = corner_point(pt, c, true);
    }
    classify(child, subpatch_factors(rates(), p, p0, consumer_data(root.scene, root.scene.materials + patch_material(pt.cluster))), level + 1);
}

// A point of the undisplaced surface.
struct Surface
{
    float3 position;
    float3 normal;
    float2 uv[2];
}

// Where patch weights `w` of a subdivision copy's patch triangle lie on its patch.
float2 patch_st(Patch pt, float3 w)
{
    float2 corners[3] = { triangle_corner(pt.base, 0), triangle_corner(pt.base, 1), triangle_corner(pt.base, 2) };
    return interpolate(corners, w);
}

// The undisplaced surface at patch weights `w`, last frame's with `previous`: the patch
// triangle interpolated, or a subdivision copy's limit surface.
Surface undisplaced(Patch pt, float3 w, bool previous)
{
    ProducerTriangle tri = previous ? pt.previous : pt.current;
    float3 positions[3] = tri.corners.position;
    float3 normals[3] = previous ? pt.previous_normals : pt.normals;
    Surface o;
    o.normal = safe_normalize(interpolate(normals, w), float3(0.0, 1.0, 0.0));
    SubdCopyGpu* c = root.tess.subd;
    if (c == nullptr)
    {
        o.position = interpolate(positions, w);
        for (uint s = 0; s < 2; s++)
        {
            float2 uvs[3] = { tri.corners.attributes[0].uv[s], tri.corners.attributes[1].uv[s], tri.corners.attributes[2].uv[s] };
            o.uv[s] = interpolate(uvs, w);
        }
        return o;
    }
    float2 st = patch_st(pt, w);
    float3 du, dv;
    o.position = subd_limit(c.cage, previous ? c.previous : c.points, pt.base.patch, st, du, dv);
    o.normal = subd_normal(du, dv, o.normal);
    o.uv[0] = subd_limit_uv(c.cage, pt.base.patch, st, 0);
    o.uv[1] = drawn().uv1 != nullptr ? subd_limit_uv(c.cage, pt.base.patch, st, 1) : o.uv[0];
    return o;
}

// The vertex color stream at patch weights `w`: the patch triangle's interpolated, or a
// subdivision copy's limit color.
float4 patch_color(Patch pt, float3 w)
{
    SubdCopyGpu* c = root.tess.subd;
    if (c != nullptr)
        return subd_limit_color(c.cage, pt.base.patch, patch_st(pt, w));
    float4 colors[3] = { pt.current.corners.attributes[0].color(), pt.current.corners.attributes[1].color(), pt.current.corners.attributes[2].color() };
    return interpolate(colors, w);
}

// What places the entry: last frame's with `previous`, this frame's where its group hid it then.
float3x3 entry_linear(bool previous)
{
    SceneRoot* s = root.scene;
    ProducerGpu p = entry();
    Placement placed;
    if (previous && producer_placement(s, p, true, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w), placed))
        return placed.linear;
    if (producer_placement(s, p, false, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w), placed))
        return placed.linear;
    return float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
}

// What places the entry, and the frame a section's heights pass through, read once per point.
struct Placing
{
    float3x3 linear;
    float3x3 frame;
    uint framed;
}

// The placing of section `section`, last frame's with `previous`. A subdivision copy's section
// takes its cage's frame; the identity stands in for a section without one, which takes none.
Placing entry_placing(uint section, bool previous)
{
    Placing p;
    p.linear = entry_linear(previous);
    p.frame = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    p.framed = 0;
    SubdCopyGpu* copy = root.tess.subd;
    if (copy != nullptr && copy.cage.frames != nullptr)
    {
        float* f = copy.cage.frames + 9 * section;
        float3x3 frame = float3x3(f[0], f[3], f[6], f[1], f[4], f[7], f[2], f[5], f[8]);
        if (any(frame[0] != float3(1, 0, 0)) || any(frame[1] != float3(0, 1, 0)) || any(frame[2] != float3(0, 0, 1)))
        {
            p.frame = frame;
            p.framed = 1;
        }
    }
    return p;
}

// What the vertices of a patch triangle read their displacement by at one of them: the change of
// each uv set along its edges from corner 0, over a segment as long as the screen asks for there, or
// where no view saw it, as long as the edges out of sight get. It goes by the place alone, so what is
// drawn on both sides of an edge has the same detail.
struct Footprint
{
    float2 along[2];
    float2 across[2];
    float2 segments; // how many of those segments the two edges have
    float segment;   // its length in the entry's space
}

// Whether no view sees the point at fixed-point weights `wi`, displaced, where the screen
// asks for `per_m` segments per m.
bool point_unseen(Rates r, Patch pt, uint3 wi, float per_m)
{
    if (per_m <= 0.0)
        return false;
    float error = 1.0 / (per_m * r.focus.scale);
    float3 position = corner_point(pt, wi, false);
    float3 before = corner_point(pt, wi, true);
    uint64_t data = consumer_data(root.scene, root.scene.materials + patch_material(pt.cluster));
    // What lies within a segment of the coarse rate may be a triangle that is seen.
    float radius = error / UNSEEN_RATE;
    return !seen(r, displaced_about(r, segment_input(position, position, error, data), radius), displaced_about(r, segment_input(before, before, error, data), radius));
}

// That where segments are `per_m` to the m, 0 where the entry has no focus or its patches are uncut.
Footprint footprint(Rates r, Patch pt, float per_m, Placing placing)
{
    ProducerTriangle tri = pt.current;
    float3 e1 = tri.corners.position[1] - tri.corners.position[0];
    float3 e2 = tri.corners.position[2] - tri.corners.position[0];
    Footprint f;
    f.segments = float2(1.0);
    f.segment = UNASKED;
    if (per_m > 0.0)
    {
        float2 n = per_m * float2(length(mul(placing.linear, e1)), length(mul(placing.linear, e2)));
        f.segments = select(n > 0.0, n, float2(1.0));
        f.segment = 1.0 / (per_m * r.focus.scale);
    }
    for (uint s = 0; s < 2; s++)
    {
        float2 first = tri.corners.attributes[0].uv[s];
        f.along[s] = (tri.corners.attributes[1].uv[s] - first) / f.segments.x;
        f.across[s] = (tri.corners.attributes[2].uv[s] - first) / f.segments.y;
    }
    return f;
}

// The point at patch weights `w` as its displacement takes it, last frame's with `previous`, under
// `placing`.
DisplacementInput displacement_input(Patch pt, Footprint read, uint material, float3 w, bool previous, Placing placing, out Surface base)
{
    ProducerTriangle tri = previous ? pt.previous : pt.current;
    MaterialGpu* m = root.scene.materials + material;
    base = undisplaced(pt, w, previous);
    DisplacementInput i = DisplacementInput();
    i.position = base.position;
    i.displacement = entry().displacement;
    i.normal = base.normal;
    i.material = material;
    i.linear = placing.linear;
    i.frame = placing.frame;
    i.framed = placing.framed;
    i.segment = read.segment;
    float3 e1 = tri.corners.position[1] - tri.corners.position[0];
    float3 e2 = tri.corners.position[2] - tri.corners.position[0];
    uint set = material_uv_set(m, TEXTURE_DISPLACEMENT);
    float2 first = tri.corners.attributes[0].uv[set];
    float3 along, across;
    uv_directions(e1, e2, tri.corners.attributes[1].uv[set] - first, tri.corners.attributes[2].uv[set] - first, along, across);
    i.tangent = unit_direction(along - base.normal * dot(base.normal, along), float3(0.0));
    i.bitangent = unit_direction(across - base.normal * dot(base.normal, across), float3(0.0));
    for (uint s = 0; s < 2; s++)
    {
        float2 uvs[3] = { tri.corners.attributes[0].uv[s], tri.corners.attributes[1].uv[s], tri.corners.attributes[2].uv[s] };
        float2 inward = (uvs[0] + uvs[1] + uvs[2]) / 3.0 - base.uv[s];
        UvFootprint f = { base.uv[s], read.along[s], read.across[s], float2(-1.0), inward };
        i.uv[s] = f;
    }
    i.user = pt.cluster.user;
    i.user_tag = entry().user_tag;
    i.previous = previous ? 1 : 0;
    i.scene = root.scene;
    i.data = consumer_data(root.scene, m);
    return i;
}

// The displaced point there.
float3 displaced(Patch pt, Footprint read, uint material, float3 w, bool previous, Placing placing)
{
    Surface base;
    DisplacementInput i = displacement_input(pt, read, material, w, previous, placing, base);
    return base.position + Displace.displace(i);
}

// Whether patch weights `w` lie on a subdivision copy's patch, where its limit surface is
// defined; always for other entries.
bool on_patch(Patch pt, float3 w)
{
    if (root.tess.subd == nullptr)
        return true;
    float2 st = patch_st(pt, w);
    return all(st >= -1e-6) && all(st <= 1.0 + 1e-6);
}

// The two steps along which differences of the displaced field give a vertex's normal: over a quarter
// of the segment that the displacement is read by and at most a quarter of the finest step one pattern
// dices, the patch triangle's edges, or a subdivision patch's s and t, which always have a side on the
// patch.
void normal_steps(Patch pt, Footprint read, out float3 e1, out float3 e2)
{
    float2 h = 0.25 / max(read.segments, float2(MAX_DICE));
    e1 = float3(-h.x, h.x, 0.0);
    e2 = float3(-h.y, 0.0, h.y);
    if (root.tess.subd == nullptr)
        return;
    float2 a = triangle_corner(pt.base, 1) - triangle_corner(pt.base, 0);
    float2 b = triangle_corner(pt.base, 2) - triangle_corner(pt.base, 0);
    float k = 0.5 * min(h.x, h.y) / (a.x * b.y - a.y * b.x);
    float2 s = float2(b.y, -a.y) * k;
    float2 t = float2(-b.x, a.x) * k;
    e1 = float3(-s.x - s.y, s.x, s.y);
    e2 = float3(-t.x - t.y, t.x, t.y);
}

// Writes generated vertex `v` at fixed-point weights `wi` of the patch triangle of `item`, `unseen`
// where no view saw the subpatch corners about it, or with `corner` it, being one.
void dice_vertex(PatchItem item, uint3 wi, bool unseen, bool corner, uint v)
{
    ProducerBatch d = drawn();
    Patch pt = load_patch(item.patch);
    uint material = patch_material(pt.cluster);
    float3 w = bary_weights(wi);
    float3 corners[3] = pt.current.corners.position;
    float3 flat = interpolate(corners, w);
    Surface base;
    Placing placing = entry_placing(pt.cluster.material, false);
    Rates r = rates();
    float per_m = segments_per_m(r, flat, flat);
    // A view may see what lies between the corners of a large subpatch and none of them.
    if (unseen && (corner || point_unseen(r, pt, wi, per_m)))
        per_m *= UNSEEN_RATE;
    Footprint read = footprint(r, pt, per_m, placing);
    DisplacementInput input = displacement_input(pt, read, material, w, false, placing, base);
    DisplacedPoint to = Displace.displaced_point(input);
    float3 x = base.position + to.offset;
    // The other points that the vertex needs: four about it where its displacement gives no normal,
    // and where it was last frame. What displaces a point is long, so one loop takes them all.
    const uint BEFORE = 4;
    bool normal_given = any(to.normal != 0.0);
    float3 e1, e2;
    normal_steps(pt, read, e1, e2);
    float3 du = float3(0.0), dv = float3(0.0);
    float3 x_before = x;
    uint end = d.previous != nullptr && pt.has_previous ? BEFORE + 1 : BEFORE;
    for (uint i = normal_given ? BEFORE : 0; i < end; i++)
    {
        bool before = i == BEFORE;
        if (before)
            placing = entry_placing(pt.cluster.material, true);
        // Twice each step times the field's derivative along it: central differences, or second-order
        // one-sided ones toward the patch where a step would leave it.
        float3 e = i < 2 ? e1 : e2;
        bool first = (i & 1) == 0;
        bool plus = on_patch(pt, w + e);
        bool central = plus == on_patch(pt, w - e);
        float side = central ? (first ? 1.0 : -1.0) : (plus ? 1.0 : -1.0) * (first ? 1.0 : 2.0);
        float3 at = displaced(pt, read, material, before ? w : w + side * e, before, placing);
        if (before)
        {
            x_before = at;
            break;
        }
        float3 difference = central ? side * at : first ? side * (4.0 * at - 3.0 * x) : -0.5 * side * at;
        du += i < 2 ? difference : float3(0.0);
        dv += i < 2 ? float3(0.0) : difference;
    }
    float3 nd = to.normal;
    if (!normal_given)
    {
        nd = safe_normalize(cross(du, dv), base.normal);
        nd = dot(nd, base.normal) < 0.0 ? -nd : nd;
    }
    d.positions[v] = x;
    d.attrs[v] = producer_attributes(nd, base.uv[0]);
    if (d.displaced_words != nullptr)
        d.displaced_words[v] = to.words;
    if (d.uv1 != nullptr)
        d.uv1[v] = base.uv[1];
    if (d.colors != nullptr)
        d.colors[v] = producer_color_word(patch_color(pt, w));
    if (d.previous != nullptr)
        d.previous[v] = x_before;
    if (d.vertex_user != nullptr)
    {
        uint corner = wi.x >= wi.y && wi.x >= wi.z ? 0 : wi.y >= wi.z ? 1 : 2;
        d.vertex_user[v] = pt.current.vertex_user[corner];
    }
    // The weld matches points of the patch triangle interpolated, which both sides of a
    // shared edge agree on where a subdivision copy's limit surface comes from two patches.
    bool edge = wi.x == 0 || wi.y == 0 || wi.z == 0;
    if (root.tess.weld_mask != 0)
        root.tess.undisplaced[v] = float4(flat, asfloat(edge ? weld_tag() : 0));
}

// Per item of the workgroup: its first generated vertex, the count it places, and a
// subpatch's pattern's first vertex key.
groupshared uint g_first[DICE_PACK];
groupshared uint g_count[DICE_PACK];
groupshared uint g_pattern[DICE_PACK];

// Whether no view saw corner `corner` of `item`, displaced.
bool corner_unseen(Rates r, PatchItem item, uint corner)
{
    Patch pt = load_patch(item.patch);
    uint3 wi = corner_weights(item.corners, corner);
    float3 position = corner_point(pt, wi, false);
    return point_unseen(r, pt, wi, segments_per_m(r, position, position));
}

// Notes which corners of the subpatches and which patch vertices of the batches no view saw, one thread
// per item of the dice list, then one workgroup per patch cluster. To ask can cost as much as to
// displace a vertex, so `dice` asks only of vertices with no seen corner about them. It leaves the
// corners to this pass, for a kernel of its own may round otherwise, and where a batch and a subpatch
// share an edge both have to go by the same answer.
//
// Each half has a loop of its own: in one loop for both, a SIMD group on an Apple GPU now and then took
// all its corners for seen, which left cracks.
[shader("compute")]
[numthreads(64, 1, 1)]
void sight(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    TessGpu* t = root.tess;
    uint g = grid_index(group);
    uint items = dice_items();
    uint item_groups = (items + 63) / 64;
    if (g < item_groups)
    {
        uint i = 64 * g + thread;
        if (i >= items || is_batch(t.dice[i]))
            return;
        PatchItem item = t.dice[i];
        Rates r = rates();
        uint unseen = 0;
        [loop]
        for (uint corner = 0; corner < 3; corner++)
            unseen |= uint(corner_unseen(r, item, corner)) << corner;
        t.dice[i].unseen = unseen;
        return;
    }
    uint c = g - item_groups;
    ProducerBatch b = patches();
    if (c >= emitted_clusters(b))
        return;
    ProducerClusterGpu k = b.clusters[c];
    if (!producer_cluster_valid(b, k))
        return;
    uint8_t* batch = batch_bytes(c);
    // A batch's first vertices are the patch vertices it uses.
    uint used = *(uint*)(batch + TESS_BATCH_USED);
    Rates r = rates();
    [loop]
    for (uint v = thread; v < used; v += 64)
    {
        uint owner = uint(((uint16_t*)(batch + TESS_BATCH_OWNERS))[v]);
        uint corner = owner & 255;
        uint vertex = cluster_corners(k, owner >> 8)[corner];
        bool unseen = corner_unseen(r, whole_triangle((c << 7) | owner >> 8), corner);
        batch[TESS_BATCH_UNSEEN + vertex] = uint8_t(unseen ? 1 : 0);
    }
}

// One workgroup per as many items as `push_pack` put to one, one thread per vertex. A subpatch writes
// one cluster of its pattern; a batch slice places vertices of the cluster `patches` emitted. Each
// vertex lies at a pattern vertex of a subpatch.
[shader("compute")]
[numthreads(DICE_THREADS, 1, 1)]
void dice(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    TessGpu* t = root.tess;
    uint base = grid_index(group);
    uint pack = 1;
    while (pack <= DICE_PACK && base >= dice_groups(pack))
        base -= dice_groups(pack++);
    if (pack > DICE_PACK)
        return;
    base *= pack;
    uint* list = t.packs[pack - 1];
    uint items = min(pack, t.counters[TESS_PACKS + pack - 1] - base);
    PatternTable* table = root.patterns;
    if (thread < items)
    {
        PatchItem item = t.dice[list[base + thread]];
        uint first = item.corners[0];
        uint count = item.corners[2];
        if (!is_batch(item))
        {
            ProducerBatch d = drawn();
            ProducerClusterGpu k = patches().clusters[item.patch >> 7];
            uint4 q = item_factors(item);
            uint pattern = pattern_index(q);
            count = table.patterns[pattern].vertex_count;
            g_pattern[thread] = table.patterns[pattern].vertex_first;
            first = alloc_vertices(d, count);
            uint c = first == NO_ROOM ? NO_ROOM : emit_template_cluster(d, pattern, first, k.material, k.user);
            if (c != NO_ROOM && d.generated != nullptr)
            {
                GeneratedClusterGpu g = GeneratedClusterGpu();
                g.patch = item.patch;
                g.corners = item.corners;
                pack_factors(q, g.factors);
                g.zeros = item.zeros;
                d.generated[c] = g;
            }
            if (first == NO_ROOM)
                count = 0;
        }
        g_first[thread] = first;
        g_count[thread] = count;
    }
    GroupMemoryBarrierWithGroupSync();
    uint i = 0;
    uint local = thread;
    while (i + 1 < items && local >= g_count[i])
    {
        local -= g_count[i];
        i++;
    }
    if (local >= g_count[i])
        return;
    PatchItem item = t.dice[list[base + i]];
    uint unseen = item.unseen;
    uint vertex = local;
    uint pattern_first = g_pattern[i];
    uint v = g_first[i] + local;
    if (is_batch(item))
    {
        // The batch vertex is a pattern vertex of one of its whole patch triangles.
        uint at = item.corners[1] + local;
        v = item.corners[0] + at;
        uint8_t* batch = batch_bytes(item.patch >> 7);
        uint owner = uint(((uint16_t*)(batch + TESS_BATCH_OWNERS))[at]);
        uint* factors = (uint*)(batch + TESS_BATCH_FACTORS) + 2 * (owner >> 8);
        item = whole_triangle(item.patch | owner >> 8);
        item.factors = { factors[0], factors[1] };
        uint3 corner = cluster_corners(patches().clusters[item.patch >> 7], owner >> 8);
        for (uint j = 0; j < 3; j++)
            unseen |= uint(batch[TESS_BATCH_UNSEEN + corner[j]]) << j;
        uint4 q = item_factors(item);
        vertex = owner & 255;
        pattern_first = table.patterns[pattern_index(q)].vertex_first;
    }
    uint4 q = item_factors(item);
    uint key = table.vertices[pattern_first + vertex];
    uint3 within = pattern_weights(key, q);
    bool hidden = true;
    for (uint j = 0; j < 3; j++)
        hidden = hidden && (within[j] == 0 || (unseen >> j & 1) != 0);
    uint3 wi = place(within, item.corners, vertex_zeros(key, item.zeros));
    dice_vertex(item, wi, hidden, vertex < 3, v);
}

// Empties the weld table; one thread per slot.
[shader("compute")]
[numthreads(64, 1, 1)]
void weld_clear(uint3 id: SV_DispatchThreadID)
{
    uint i = grid_thread(id);
    TessGpu* t = root.tess;
    if (i <= t.weld_mask)
    {
        t.weld[i] = 0;
        t.weld_owner[i] = 0;
    }
}

// `TessGpu.undisplaced` w of this frame's vertices on a patch triangle's edge: vertices
// left from an earlier frame past a failed allocation never weld.
uint weld_tag()
{
    return (root.scene.frame_index << 1) | 1;
}

uint weld_hash(float3 p)
{
    uint3 b = asuint(p);
    uint h = b.x * 0x8da6b343u ^ b.y * 0xd8163841u ^ b.z * 0xcb1ab31fu;
    return h ^ (h >> 15);
}

uint generated_vertices()
{
    ProducerBatch d = drawn();
    return min(*d.vertex_count, d.max_vertices);
}

// The slot of the undisplaced point of vertex `v`, which `claim` takes when it is free;
// false past WELD_PROBES.
bool weld_slot(uint v, float3 u, bool claim, out uint slot)
{
    TessGpu* t = root.tess;
    slot = weld_hash(u) & t.weld_mask;
    for (uint probe = 0; probe < WELD_PROBES; probe++)
    {
        uint before = t.weld[slot];
        if (before == 0 && claim)
            InterlockedCompareExchange(t.weld[slot], 0, v + 1, before);
        if (before == 0)
            return claim;
        if (all(t.undisplaced[before - 1].xyz == u))
            return true;
        slot = (slot + 1) & t.weld_mask;
    }
    return false;
}

// One thread per generated vertex on a patch triangle's edge: its slot keeps, of the
// vertices at its undisplaced point, the one with the lowest hash of its uv and then the lowest
// index, whose displaced position they all take. Indices follow the order `patches` and the dice
// allocated vertices in, so where hashes tie the owner can change from frame to frame.
[shader("compute")]
[numthreads(64, 1, 1)]
void weld(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    TessGpu* t = root.tess;
    uint v = grid_index(group) * 64 + thread;
    if (v >= generated_vertices())
        return;
    float4 u = t.undisplaced[v];
    if (asuint(u.w) != weld_tag())
        return;
    uint slot;
    if (!weld_slot(v, u.xyz, true, slot))
    {
        InterlockedAdd(t.counters[TESS_WELD_DROPPED], 1);
        return;
    }
    uint uv = weld_hash(float3(producer_uv(drawn().attrs[v]), 0.0));
    atomic_max_u64(t.weld_owner + slot, (uint64_t(~uv) << 32) | uint64_t(~v));
}

// One thread per generated vertex on a patch triangle's edge: it takes the displaced
// position of its slot's owner.
[shader("compute")]
[numthreads(64, 1, 1)]
void weld_apply(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    TessGpu* t = root.tess;
    uint v = grid_index(group) * 64 + thread;
    if (v >= generated_vertices())
        return;
    float4 u = t.undisplaced[v];
    if (asuint(u.w) != weld_tag())
        return;
    uint slot;
    if (!weld_slot(v, u.xyz, false, slot))
        return;
    uint owner = ~uint(t.weld_owner[slot]);
    if (owner == v)
        return;
    ProducerBatch d = drawn();
    float3 x = d.positions[owner];
    if (any(x != d.positions[v]))
        InterlockedAdd(t.counters[TESS_WELDED], 1);
    d.positions[v] = x;
    if (d.previous != nullptr)
        d.previous[v] = d.previous[owner];
}

// Sizes the weld to the generated vertices.
[shader("compute")]
[numthreads(1, 1, 1)]
void weld_args(uint3 id: SV_DispatchThreadID)
{
    write_grid(root.tess.args + TESS_ARGS_WELD, (generated_vertices() + 63) / 64);
}

// Keeps the frame's figures.
[shader("compute")]
[numthreads(1, 1, 1)]
void finish(uint3 id: SV_DispatchThreadID)
{
    TessGpu* t = root.tess;
    TessStateGpu* st = root.state;
    st.patches = t.counters[TESS_PATCHES];
    st.subpatches = t.counters[TESS_SUBPATCHES];
    st.batched = t.counters[TESS_BATCHED];
    st.split_dropped = t.counters[TESS_SPLIT_DROPPED];
    st.dice_dropped = t.counters[TESS_DICE_DROPPED];
    st.weld_dropped = t.counters[TESS_WELD_DROPPED];
    st.unseen = t.counters[TESS_UNSEEN];
    st.welded = t.counters[TESS_WELDED];
}
