// The tessellator: dices the patch triangles a tessellated entry's kernel emits into
// `SceneRoot.patches` into generated clusters in the entry's batch, once per frame for
// raster and ray tracing alike.
//
// `begin` resets the entry's counts and steps its rate; `patches` classifies each patch
// triangle, and emits a patch cluster's triangles whose edges all take at most BATCH_DICE
// segments as one batch built directly; `args` sizes the next pass; each of SPLITS `split`
// passes cuts the subpatches whose edges need more than MAX_DICE segments by the pattern of
// their split factors; `fit` has `patches` and the splits run again at a lower rate where what
// they ask for is past the batch's capacity, up to TRIES times in all; `dice` writes one generated cluster per subpatch and places every
// vertex, small subpatches several to a workgroup, on the patch triangle or a subdivision
// copy's limit surface, displaced through the linked `IDisplacement` with
// normals from finite differences of the displaced field, and a copy's uv sets and vertex color
// stream at each;
// `weld_clear`, `weld` and `weld_apply` give vertices on patch triangle edges that share an
// undisplaced point one displaced position, which closes uv seams; `finish` keeps the
// figures. An edge's factor depends only on its endpoints, this frame's and last frame's, so
// patches on both sides of it cut it alike: its undisplaced world length in pixels over the dice
// rate, the largest over the scene's foci each at its own pixels per radian, times the entry's
// rate scale, over 15 where no view sees the edge: it lies outside the frustum the view renders
// with this frame, or the view's last render of the scene found it, where it was then, behind its
// HZB. A view not known before this frame's update is taken to see what its last render saw.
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

// Split passes: patch triangles take up to MAX_DICE^(SPLITS + 1) segments per edge.
static const uint SPLITS = 3;
static const uint MAX_FACTOR = MAX_DICE * MAX_DICE * MAX_DICE * MAX_DICE * FACTOR_ONE;
// Runs of `patches` and the splits, the last at a rate of 0: one segment per edge, which takes one
// cluster per patch cluster.
static const uint TRIES = 4;
// Edges no view sees take this share of the rate, never less than one segment.
static const float UNSEEN_RATE = 1.0 / 15.0;
// The rate steps by this factor above STEP_DOWN and below STEP_UP of capacity asked for.
static const float RATE_STEP = 0.9;
static const float STEP_DOWN = 0.85;
static const float STEP_UP = 0.6;
// The share of capacity a run after one that asked for too much aims at: between those two, so
// the next frames keep its rate.
static const float TRY_USAGE = 0.7;
static const uint WELD_PROBES = 32;
// A `dice` workgroup places one vertex per thread: of one item of the dice list, or of up to
// DICE_PACK of the small dice list, whose subpatches have at most DICE_SMALL vertices.
static const uint DICE_THREADS = 128;
static const uint DICE_PACK = 4;
static const uint DICE_SMALL = DICE_THREADS / DICE_PACK;

/// A view as edge factors test what it sees.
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
    uint level;               // the split pass, or the run `fit` starts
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

// An item's fixed-point factors, each from one segment to MAX_DICE.
uint3 item_factors(PatchItem item)
{
    return clamp(unpack_factors(item.factors), FACTOR_ONE, MAX_DICE * FACTOR_ONE);
}

// One patch triangle: entry-space corners, attributes and words, and for a subdivision
// copy the base triangle it covers.
struct Patch
{
    ProducerClusterGpu cluster;
    ProducerTriangle current;
    ProducerTriangle previous;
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
    p.base = SubdTriangleGpu();
    SubdCopyGpu* c = root.tess.subd;
    if (c != nullptr)
        p.base = c.cage.triangles[c.cage.clusters[code >> 7].z + (code & 127)];
    return p;
}

// What edge factors read: the entry's group entry, placed relative to the first focus where
// `placed`, and as the first view and its last render place it.
struct Rates
{
    GroupGpu* group;
    uint index;
    Placement focus;
    bool placed;
    Placement now;     // the first view's, as `EdgeView`
    Placement last;
    bool now_known;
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

// Whether view `i` sees `sphere`, which was `previous` last frame. A placement not known is seen.
bool seen_by(Rates r, uint i, Sphere sphere, Sphere previous)
{
    EdgeView v = root.views[i];
    Placement last = r.last;
    bool last_known = i == 0 ? r.last_known : v.last != nullptr && view_placement(r, v.last.view, last);
    float3 center = place(last, previous.center);
    float radius = previous.radius * last.scale;
    if (v.now == nullptr)
        return !last_known || !sphere_unseen(v.last, false, center, radius);
    Placement now = r.now;
    if (!(i == 0 ? r.now_known : placement(r.group, false, r.index, v.now, now)))
        return true;
    if (!sphere_visible(v.now, place(now, sphere.center), sphere.radius * now.scale))
        return false;
    // The HZB tells nothing of what lay outside its render's frustum.
    return !last_known || !sphere_visible(v.last.view, center, radius) || !sphere_unseen(v.last, false, center, radius);
}

// Whether some view sees `sphere`, which was `previous` last frame. Without a view, it is seen.
bool seen(Rates r, Sphere sphere, Sphere previous)
{
    for (uint i = 0; i < root.view_count; i++)
    {
        if (seen_by(r, i, sphere, previous))
            return true;
    }
    return root.view_count == 0;
}

// The sphere around edge a-b and all it may be displaced to.
Sphere edge_sphere(Rates r, float3 a, float3 b)
{
    return { 0.5 * (a + b), 0.5 * length(a - b) + r.reach };
}

// Adds `n` to the two words of counter `counter`.
void ask(uint counter, uint n)
{
    uint* c = root.tess.counters + counter;
    uint before;
    InterlockedAdd(c[0], n, before);
    if (before + n < before)
        InterlockedAdd(c[1], 1);
}

// Asks for a cluster of `vertices`.
void ask_cluster(uint vertices)
{
    ask(TESS_ASKED_CLUSTERS, 1);
    ask(TESS_ASKED_VERTICES, vertices);
}

// Asks for what a subpatch with edge factors `q` that found no room to be split would have taken:
// the clusters of the largest pattern that cover a triangle of sides `q`, which are at least as
// many as they need along its longest.
void ask_unsplit(uint3 q)
{
    float3 f = float3(q) / float(MAX_DICE * FACTOR_ONE);
    float s = 0.5 * (f.x + f.y + f.z);
    // Factors differ in distance along the edges, so they need not close a triangle.
    float squares = max(s * (s - f.x) * (s - f.y) * (s - f.z), 0.0);
    uint clusters = uint(ceil(max(sqrt(squares) / (sqrt(3.0) / 4.0), max_component(f))));
    PatternGpu largest = root.patterns.patterns[pattern_index(uint3(MAX_DICE * FACTOR_ONE))];
    ask(TESS_ASKED_CLUSTERS, clusters);
    ask(TESS_ASKED_VERTICES, clusters * largest.vertex_count);
}

// The largest share of the batch's cluster or vertex capacity asked for.
float asked()
{
    uint* c = root.tess.counters;
    ProducerBatch d = drawn();
    float2 n = float2(c[TESS_ASKED_CLUSTERS], c[TESS_ASKED_VERTICES])
        + 4294967296.0 * float2(c[TESS_ASKED_CLUSTERS + 1], c[TESS_ASKED_VERTICES + 1]);
    return max(n.x / float(max(d.max_clusters, 1)), n.y / float(max(d.max_vertices, 1)));
}

// Segments edge a-b asks for, which ran from `a0` to `b0` last frame: the same from either
// end, bit for bit. The largest over the foci; relative to each it rounds as a scene with only
// that focus dices it.
float edge_factor(Rates r, float3 a, float3 b, float3 a0, float3 b0)
{
    SceneRoot* s = root.scene;
    if (s.focus_count == 0)
        return 1.0;
    float t = 0.0;
    // An entry its group hides asks no segments of any focus.
    uint foci = r.placed ? s.focus_count : 1;
    for (uint k = 0; k < foci; k++)
    {
        // Only the translation differs from focus to focus.
        Placement q = r.focus;
        if (k > 0)
            q.translation = focus_translation(s, r.group, r.index, k);
        precise float len = length(mul(q.linear, a - b));
        precise float d = max(min(length(place(q, a)), length(place(q, b))), FOCUS_NEAR);
        precise float at = len / d * s.foci[k].offset.w / root.dice_pixels * r.scale;
        t = max(t, at);
    }
    if (!seen(r, edge_sphere(r, a, b), edge_sphere(r, a0, b0)))
    {
        InterlockedAdd(root.tess.counters[TESS_UNSEEN], 1);
        t *= UNSEEN_RATE;
    }
    return t;
}

// The dice list item of the whole patch triangle `patch`.
PatchItem whole_triangle(uint patch)
{
    PatchItem item = PatchItem();
    item.patch = patch;
    set_corner(item.corners, 0, uint3(BARY_ONE, 0, 0));
    set_corner(item.corners, 1, uint3(0, BARY_ONE, 0));
    set_corner(item.corners, 2, uint3(0, 0, BARY_ONE));
    item.rate = 1.0;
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

// Sends subpatch `item` to the small dice list where its pattern has few vertices, else to
// the dice list.
void push_dice(PatchItem item)
{
    TessGpu* t = root.tess;
    uint vertices = item_pattern(item).vertex_count;
    ask_cluster(vertices);
    bool small = vertices <= DICE_SMALL;
    uint at;
    InterlockedAdd(t.counters[small ? TESS_SMALL : TESS_DICE], 1, at);
    if (at >= t.dice_capacity)
        InterlockedAdd(t.counters[TESS_DICE_DROPPED], 1);
    else if (small)
        t.small[at] = item;
    else
        t.dice[at] = item;
}

// The fixed-point edge factors of the subpatch with corners at `p`, at `p0` last frame: at
// least one segment (NaN included) and at most what the splits reach.
uint3 subpatch_factors(Rates r, float3 p[3], float3 p0[3])
{
    float3 t = float3(edge_factor(r, p[0], p[1], p0[0], p0[1]), edge_factor(r, p[1], p[2], p0[1], p0[2]),
                      edge_factor(r, p[2], p[0], p0[2], p0[0]));
    float3 f = round(t * float(FACTOR_ONE));
    return select(f >= float(FACTOR_ONE), uint3(min(f, float(MAX_FACTOR))), uint3(FACTOR_ONE));
}

// Sends the subpatch with fixed-point edge factors `q` to the split queue of pass `level` or
// the dice list; `item.rate` is set at level 0. A split cuts each edge by a fraction of its
// factor, so subpatch corners move continuously with the factors as dice points do.
void classify(inout PatchItem item, uint3 q, uint level)
{
    uint most = max_component(q);
    if (level == 0)
        item.rate = float(most) / float(FACTOR_ONE);
    TessGpu* g = root.tess;
    if (most > MAX_DICE * FACTOR_ONE && level < SPLITS)
    {
        uint3 split = clamp((q + MAX_DICE - 1) / MAX_DICE, FACTOR_ONE, MAX_DICE * FACTOR_ONE);
        uint at;
        InterlockedAdd(g.counters[TESS_QUEUE + (level & 1)], 1, at);
        if (at < g.queue_capacity)
        {
            pack_factors(split, item.factors);
            g.queue[level & 1][at] = item;
            return;
        }
        InterlockedAdd(g.counters[TESS_SPLIT_DROPPED], 1);
        ask_unsplit(q);
    }
    pack_factors(min(q, MAX_DICE * FACTOR_ONE), item.factors);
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

// Resets the frame's counts and has `patches` run.
void start()
{
    TessGpu* t = root.tess;
    for (uint i = 0; i < TESS_COUNTERS; i++)
        t.counters[i] = 0;
    ProducerBatch d = drawn();
    *d.cluster_count = 0;
    *d.vertex_count = 0;
    *d.direct_count = 0;
    write_grid(t.args + TESS_ARGS_PATCHES, emitted_clusters(patches()));
}

// Steps the rate from last frame's capacity asked for and starts the frame's first run.
[shader("compute")]
[numthreads(1, 1, 1)]
void begin(uint3 id: SV_DispatchThreadID)
{
    TessStateGpu* st = root.state;
    float scale = st.rate_scale > 0.0 ? st.rate_scale : 1.0;
    if (st.usage > STEP_DOWN)
        scale *= RATE_STEP;
    else if (st.usage < STEP_UP)
        scale = min(scale / RATE_STEP, 1.0);
    st.rate_scale = scale;
    start();
}

// Starts run `level` at a lower rate where the last one asked for more than the batch holds, else
// leaves its lists to the dice.
[shader("compute")]
[numthreads(1, 1, 1)]
void fit(uint3 id: SV_DispatchThreadID)
{
    float usage = asked();
    if (usage > 1.0)
    {
        TessStateGpu* st = root.state;
        st.rate_scale = root.level + 1 < TRIES ? st.rate_scale * sqrt(TRY_USAGE / usage) : 0.0;
        start();
        return;
    }
    TessGpu* t = root.tess;
    write_grid(t.args + TESS_ARGS_PATCHES, 0);
    t.counters[TESS_QUEUE] = 0;
    t.counters[TESS_QUEUE + 1] = 0;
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
    return root.tess.batched + TESS_BATCH_BYTES * c;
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
    uint3 q = uint3(0);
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
        q = subpatch_factors(rates(), p, p0);
        // A corner past the cluster's vertices would take a batch past its own.
        small = all(factor_counts(q) <= BATCH_DICE) && all(tri < k.vertex_count);
        if (small)
            pattern = root.patterns.patterns[pattern_index(q)];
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
        classify(item, q, 0);
    }
    GroupMemoryBarrierWithGroupSync();
    uint totals = g_totals;
    if (totals == 0)
        return;
    uint used = 0;
    for (uint w = 0; w < 8; w++)
        used += countbits(g_used[w]);
    uint8_t* out = batch_bytes(c);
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
    ask_cluster(vertices);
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
        item.rate = 1.0;
        item.corners[0] = first;
        item.corners[1] = s * DICE_THREADS;
        item.corners[2] = first == NO_ROOM ? 0 : min(DICE_THREADS, vertices - s * DICE_THREADS);
        t.dice[at + s] = item;
    }
}

// Sizes the next split pass and empties the queue it pushes to; with `level` == SPLITS,
// sizes the dice pass.
[shader("compute")]
[numthreads(1, 1, 1)]
void args(uint3 id: SV_DispatchThreadID)
{
    TessGpu* t = root.tess;
    uint level = root.level;
    if (level < SPLITS)
    {
        uint n = min(t.counters[TESS_QUEUE + (level & 1)], t.queue_capacity);
        write_grid(t.args + TESS_ARGS_SPLIT, (n + 63) / 64);
        t.counters[TESS_QUEUE + ((level + 1) & 1)] = 0;
        return;
    }
    uint small = min(t.counters[TESS_SMALL], t.dice_capacity);
    write_grid(t.args + TESS_ARGS_DICE, min(t.counters[TESS_DICE], t.dice_capacity) + (small + DICE_PACK - 1) / DICE_PACK);
}

// One thread per subpatch of split pass `level`: its pattern's triangles become the
// subpatches of the next level.
[shader("compute")]
[numthreads(64, 1, 1)]
void split(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    TessGpu* t = root.tess;
    uint level = root.level;
    uint i = grid_index(group) * 64 + thread;
    if (i >= min(t.counters[TESS_QUEUE + (level & 1)], t.queue_capacity))
        return;
    PatchItem item = t.queue[level & 1][i];
    Patch pt = load_patch(item.patch);
    Rates r = rates();
    PatternTable* table = root.patterns;
    uint3 q = item_factors(item);
    PatternGpu pattern = table.patterns[pattern_index(q)];
    for (uint k = 0; k < pattern.tri_count; k++)
    {
        uint8_t* tri = table.triangles + 3 * (pattern.tri_first + k);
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
        classify(child, subpatch_factors(r, p, p0), level + 1);
    }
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
    float3 normals[3] = { tri.corners.attributes[0].normal, tri.corners.attributes[1].normal, tri.corners.attributes[2].normal };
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
    float4 colors[3] = { pt.current.corners.attributes[0].color, pt.current.corners.attributes[1].color, pt.current.corners.attributes[2].color };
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

// The displaced point at patch weights `w`, last frame's with `previous`, under `placing`.
float3 displaced(Patch pt, PatchItem item, uint material, float3 w, bool previous, Placing placing, out Surface base)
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
        UvFootprint f = { base.uv[s], (uvs[1] - uvs[0]) / item.rate, (uvs[2] - uvs[0]) / item.rate, float2(-1.0), inward };
        i.uv[s] = f;
    }
    i.user = pt.cluster.user;
    i.user_tag = entry().user_tag;
    i.previous = previous ? 1 : 0;
    i.scene = root.scene;
    i.data = m.data != 0 ? m.data : root.scene.surface_data;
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

// Twice a step `e` times the displaced field's derivative along it at `w`, where it is `x`:
// central differences, or second-order one-sided ones toward the patch where a step would
// leave it.
float3 difference(Patch pt, PatchItem item, uint material, float3 w, float3 e, float3 x, Placing placing)
{
    Surface unused;
    bool plus = on_patch(pt, w + e);
    bool minus = on_patch(pt, w - e);
    if (plus == minus)
        return displaced(pt, item, material, w + e, false, placing, unused) - displaced(pt, item, material, w - e, false, placing, unused);
    float s = plus ? 1.0 : -1.0;
    float3 a = displaced(pt, item, material, w + s * e, false, placing, unused);
    float3 b = displaced(pt, item, material, w + 2.0 * s * e, false, placing, unused);
    return s * (4.0 * a - b - 3.0 * x);
}

// Writes generated vertex `v` at fixed-point weights `wi` of the patch triangle of `item`.
void dice_vertex(PatchItem item, uint3 wi, uint v)
{
    ProducerBatch d = drawn();
    Patch pt = load_patch(item.patch);
    uint material = producer_material(entry(), pt.cluster);
    if (material == MATERIAL_NONE)
        material = 0;
    float3 w = bary_weights(wi);
    Surface base;
    Placing placing = entry_placing(pt.cluster.material, false);
    float3 x = displaced(pt, item, material, w, false, placing, base);
    // Differences along two directions, over a quarter of a generated step and at most a
    // quarter of the finest step one pattern dices: the patch triangle's edges, or a
    // subdivision patch's s and t, which always have a side on the patch.
    float h = 0.25 / max(item.rate, float(MAX_DICE));
    float3 e1 = float3(-h, h, 0.0);
    float3 e2 = float3(-h, 0.0, h);
    if (root.tess.subd != nullptr)
    {
        float2 a = triangle_corner(pt.base, 1) - triangle_corner(pt.base, 0);
        float2 b = triangle_corner(pt.base, 2) - triangle_corner(pt.base, 0);
        float k = 0.5 * h / (a.x * b.y - a.y * b.x);
        float2 s = float2(b.y, -a.y) * k;
        float2 t = float2(-b.x, a.x) * k;
        e1 = float3(-s.x - s.y, s.x, s.y);
        e2 = float3(-t.x - t.y, t.x, t.y);
    }
    float3 du = difference(pt, item, material, w, e1, x, placing);
    float3 dv = difference(pt, item, material, w, e2, x, placing);
    float3 n = base.normal;
    float3 nd = safe_normalize(cross(du, dv), n);
    if (dot(nd, n) < 0.0)
        nd = -nd;
    d.positions[v] = x;
    d.attrs[v] = producer_attributes(nd, base.uv[0]);
    if (d.uv1 != nullptr)
        d.uv1[v] = base.uv[1];
    if (d.colors != nullptr)
        d.colors[v] = producer_color_word(patch_color(pt, w));
    if (d.previous != nullptr)
    {
        Surface before;
        d.previous[v] = pt.has_previous ? displaced(pt, item, material, w, true, entry_placing(pt.cluster.material, true), before) : x;
    }
    if (d.vertex_user != nullptr)
    {
        uint corner = wi.x >= wi.y && wi.x >= wi.z ? 0 : wi.y >= wi.z ? 1 : 2;
        d.vertex_user[v] = pt.current.vertex_user[corner];
    }
    // The weld matches points of the patch triangle interpolated, which both sides of a
    // shared edge agree on where a subdivision copy's limit surface comes from two patches.
    bool edge = wi.x == 0 || wi.y == 0 || wi.z == 0;
    float3 corners[3] = pt.current.corners.position;
    root.tess.undisplaced[v] = float4(interpolate(corners, w), asfloat(edge ? weld_tag() : 0));
}

// Per item of the workgroup: its first generated vertex, the count it places, and a
// subpatch's pattern's first vertex key.
groupshared uint g_first[DICE_PACK];
groupshared uint g_count[DICE_PACK];
groupshared uint g_pattern[DICE_PACK];

// One workgroup per item of the dice list, then per DICE_PACK items of the small dice list,
// one thread per vertex. A subpatch writes one cluster of its pattern; a batch slice places
// vertices of the cluster `patches` emitted. Each vertex lies at a pattern vertex of a subpatch.
[shader("compute")]
[numthreads(DICE_THREADS, 1, 1)]
void dice(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    TessGpu* t = root.tess;
    uint base = grid_index(group);
    uint listed = min(t.counters[TESS_DICE], t.dice_capacity);
    PatchItem* list = t.dice;
    uint items = 1;
    if (base >= listed)
    {
        uint small = min(t.counters[TESS_SMALL], t.dice_capacity);
        base = (base - listed) * DICE_PACK;
        if (base >= small)
            return;
        list = t.small;
        items = min(DICE_PACK, small - base);
    }
    PatternTable* table = root.patterns;
    if (thread < items)
    {
        PatchItem item = list[base + thread];
        uint first = item.corners[0];
        uint count = item.corners[2];
        if (!is_batch(item))
        {
            ProducerBatch d = drawn();
            ProducerClusterGpu k = patches().clusters[item.patch >> 7];
            uint3 q = item_factors(item);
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
            InterlockedAdd(t.counters[TESS_SUBPATCHES], 1);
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
    PatchItem item = list[base + i];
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
        uint3 q = item_factors(item);
        item.rate = float(max_component(q)) / float(FACTOR_ONE);
        vertex = owner & 255;
        pattern_first = table.patterns[pattern_index(q)].vertex_first;
    }
    uint3 q = item_factors(item);
    uint key = table.vertices[pattern_first + vertex];
    uint3 wi = place(pattern_weights(key, q), item.corners, vertex_zeros(key, item.zeros));
    dice_vertex(item, wi, v);
}

// Empties the weld table; one thread per slot.
[shader("compute")]
[numthreads(64, 1, 1)]
void weld_clear(uint3 id: SV_DispatchThreadID)
{
    TessGpu* t = root.tess;
    if (id.x <= t.weld_mask)
    {
        t.weld[id.x] = 0;
        t.weld_owner[id.x] = 0;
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

// Keeps the frame's figures and the capacity it asked for.
[shader("compute")]
[numthreads(1, 1, 1)]
void finish(uint3 id: SV_DispatchThreadID)
{
    TessGpu* t = root.tess;
    TessStateGpu* st = root.state;
    st.usage = asked();
    st.patches = t.counters[TESS_PATCHES];
    st.subpatches = t.counters[TESS_SUBPATCHES];
    st.batched = t.counters[TESS_BATCHED];
    st.split_dropped = t.counters[TESS_SPLIT_DROPPED];
    st.dice_dropped = t.counters[TESS_DICE_DROPPED];
    st.weld_dropped = t.counters[TESS_WELD_DROPPED];
    st.unseen = t.counters[TESS_UNSEEN];
    st.welded = t.counters[TESS_WELDED];
}
