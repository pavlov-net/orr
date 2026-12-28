// A scene's cuts for the frame, from hierarchical traversals of its meshes' DAGs over the
// scene's focus set: one for the ray-tracing cuts, and in a frame whose views draw the scene one
// for the raster candidates. `clear` resets the frame's counters, keys, merged cuts and feedback;
// `init` decides per slot what rays trace of it (a gathered cut, a model's merged cut or a cached
// cut) and pushes the DAG roots of the stage a gathered cut takes; `raster_init` writes the
// candidate items of discrete meshes and pushes the roots of the stage the raster takes; `args`
// sizes each pass to the items the previous one pushed and `traverse` runs one level: an internal
// node pushes the children whose projected error exceeds the cut's threshold, a leaf applies the
// cluster rule to its group's clusters and writes raster candidate items or ray-tracing cut
// clusters. A group's own sphere, at its leaf and in the cluster rule, takes the hidden threshold
// where no view's last render saw it (`sphere_hidden`); merged spheres of several groups take the
// visible one. A group's sphere is tested where its leaf is entered and where the clusters
// simplified from it are decided, and a cut is whole only if both find the same: the kernel holds
// one site of that test, of `precise` arithmetic, and a leaf is entered only where its own group
// is over the threshold. While the mesh page of a group is not resident, the clusters simplified
// from it stand in for its clusters even where their own error is over the threshold, and the page
// is requested: only what the page holds stays coarser. A child in a non-resident node page is
// requested and not entered: a streamed mesh page is resident only with the node pages over its
// groups' leaves, so the groups below it are not resident either and their stand-ins cover them.
// These passes count and hash each gathered ray-tracing cut without keeping its clusters.
//
// `assign` then gives each gathered cut equal to a cached cut that cut, and `insert`, `rank`
// and `own` put the others in a table of equal cuts, one entry a cut, whose first slot builds
// the BLAS the others share, at the distance of the cut's nearest slot. `select` and `refine`
// admit the cuts whose CLAS and BLAS builds fit the frame's capacity in the order of their
// keys, the distance and then the cut's first slot, up to the first that does not fit: a
// digit of the key a pass, `select` finding the bucket of that digit the capacity runs out in
// and `refine` counting that bucket's cuts by the next digit. Which cuts are built is so a
// function of the scene and not of the order threads ran in; `admit` and `link` give the
// others their cached cuts, each asking for the finer cached cut that would serve it.
// `fill_roots` and the fill passes walk the built cuts again and write their clusters, `gather`
// lists them by BLAS, which `sort.slang` puts back in the cook's order, `list_clas` writes their
// CLAS addresses and `jobs` their build records. A posed copy of an edit builds a BLAS for its body
// and one per animated part with clusters in the cut: `split` counts them and `place_lists` gives
// them their jobs and CLAS ranges.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.trace;
import orr_pack.mesh;
import orr_gpu.rtas;
import orr_scene.hit;
import orr_scene.lights;
import orr_scene.order;
import orr_scene.scene_may;
import orr_scene.tables;
import orr_scene.visibility;

// `TraverseRoot.flags`.
static const uint TRAVERSE_ERRORS = 1;  // `clear` zeroes `CutGpu.wanted_errors`: the first frame of each allocation of them
#ifdef ORR_UNSPECIALIZED
static const uint merge_resident = 0;
#else
[vk::constant_id(113)] const uint merge_resident = 0;
#endif
static const uint TRAVERSE_FILL = 2;    // the passes write the clusters of the cuts built this frame
static const uint TRAVERSE_RASTER = 4;  // the passes take the raster cut and write its candidates

// `CutGpu.args` grids after the passes': gather, then jobs, then the elements', then per digit of
// the admission keys past the first its `refine` and its `select`, then the sort's.
static const uint ARGS_PASSES = 64;
static const uint ARGS_GATHER = 3 * ARGS_PASSES;
static const uint ARGS_JOBS = ARGS_GATHER + 3;
static const uint ARGS_ELEMENTS = ARGS_JOBS + 3;
static const uint ARGS_LISTED = ARGS_ELEMENTS + 3;
static const uint ARGS_ADMIT = ARGS_LISTED + 3;
static const uint ARGS_SORT = ARGS_ADMIT + 6 * (ADMIT_LEVELS - 1);
static const uint ARGS_TOTAL = ARGS_SORT + SORT_GRIDS;
// `CutGpu.counters` past CUT_COUNTERS: the BLAS build count.
static const uint CUT_BUILDS = CUT_COUNTERS;

static const uint SELECT_THREADS = 256;
static const uint SELECT_SPAN = ADMIT_BUCKETS / SELECT_THREADS;

struct TraverseRoot
{
    SceneRoot* scene;
    CutGpu* cut;
    float raster_pixels;
    float rt_pixels;        // the cached cuts copies trace, and times `gather_scale` the gathered ones
    float culled_scale;     // RT error threshold scale of slots no view drew last frame
    float merge_pixels;     // slots of a smaller projected radius trace a merged cut
    uint slots;
    uint pass;
    uint flags;             // TRAVERSE_*
    uint models;
    float gather_scale;     // RT error threshold scale of gathered cuts, so that they fit
    uint view_count;
    SeenView* views;        // `view_count`: each view's last render of the scene
    NodeItem* queues;       // the walk's two node queues, `queue_capacity` items each (`queue_at`)
    ClusterWork* candidates; // TRAVERSE_RASTER: the raster candidate cut
    uint queue_capacity;     // items per node queue
    uint candidate_capacity; // entries of `candidates`
    uint64_t _pad;
}
ORR_ROOT(TraverseRoot);

// `NodeItem.flags`: a merged stage, and of a leaf whether the parent's pass tested its group's
// sphere and found it hidden, and whether its group's error projects to infinity.
static const uint ITEM_MERGED = 1;
static const uint ITEM_TESTED = 2;
static const uint ITEM_HIDDEN = 4;
static const uint ITEM_FIXED = 8;

bool has_focus()
{
    return root.scene.focus_count != 0;
}

// The share by which an internal node's tests reach past its sphere: 64 units of f32
// roundoff u = 2^-24. The cook's node spheres hold their children's and a node's error is
// the largest under it, so computed exactly a node is no farther from a focus and no less
// pinned than any group under it, and its error no smaller: entering nodes by their error
// reaches every group a cut takes. As `focus_error` computes it, a placed center is off by
// up to 4 u a component of scale |center| + |translation|, its length by 11 u more (Vulkan
// lets a square root err 9 u), the scaled radius and the difference by u each, and
// `largest_scale` may fall 17 u short of what the linear part stretches. The distances of a
// node and of a group under it are so off by under 41 u of (|center| + radius) scale +
// |translation| of the node together, which `node_slack` takes off the node's. The quotient
// may err 5 u on either side and the products around it u each, and each side of the pin
// test 4 u: the same share on the node's error and on its pin reach covers them.
static const float NODE_SLACK = 1.0 / 262144.0;

// What an internal node's distance from a focus gives up to rounding, in m.
float node_slack(Placement p, float4 sphere)
{
    return NODE_SLACK * ((length(sphere.xyz) + sphere.w) * p.scale + length(p.translation));
}

// A copy's stage part as the error and hidden tests read it. The copy's own placement, unposed,
// is its merged stage's.
struct Stage
{
    SceneRoot* scene;
    uint copy;
    InstanceGpu inst;
    MeshGpu* mesh;
    uint part;
    bool merged;
}

// Slot copy `copy` (record `inst`) of `mesh` unposed, as its merged stage places it.
Stage copy_stage(SceneRoot* s, uint copy, InstanceGpu inst, MeshGpu* mesh)
{
    Stage st;
    st.scene = s;
    st.copy = copy;
    st.inst = inst;
    st.mesh = mesh;
    st.part = 0;
    st.merged = true;
    return st;
}

// Whether stage part `part` of slot copy `copy` of `mesh` takes the copy's pose, or with
// `previous` took it in the previous frame: an animated part of a copy that takes it.
bool stage_posed(SceneRoot* s, uint copy, MeshGpu* mesh, uint part, bool merged, bool previous)
{
    bool animated = !merged && mesh.animated_parts > 0 && part >= mesh.first_animated && part < mesh.first_animated + mesh.animated_parts;
    return animated && copy_posed(s, copy, previous);
}

// The placement of stage part `part` of slot copy `copy` (record `inst`), from the copy's
// `placed`, in this frame or with `previous` in the previous one: posed when the copy takes its
// pose and the part is animated. False when the pose hides it.
bool stage_placement(SceneRoot* s, uint copy, InstanceGpu inst, MeshGpu* mesh, Placement placed, uint part, bool merged, bool previous, out Placement p)
{
    p = placed;
    if (!stage_posed(s, copy, mesh, part, merged, previous))
        return true;
    float3x4 pose;
    if (!part_pose(s, inst, mesh, part, previous, pose))
        return false;
    p = placed_after(placed, pose);
    return true;
}

// Stage `st` placed relative to focus `k`, from `p`, its placement relative to the first: as a
// scene with only focus `k` places it, bit for bit.
bool stage_at_focus(Stage st, Placement p, uint k, out Placement q)
{
    q = p;
    if (k == 0)
        return true;
    GroupGpu* g = st.scene.groups + st.inst.group;
    // Unposed, only the translation differs from `p`, and the group showed the copy at the first.
    if (!stage_posed(st.scene, st.copy, st.mesh, st.part, st.merged, false))
    {
        q.translation = focus_translation(st.scene, g, st.inst.group_index, k);
        return true;
    }
    Placement placed;
    return focus_placement(st.scene, g, st.inst.group_index, k, placed)
        && stage_placement(st.scene, st.copy, st.inst, st.mesh, placed, st.part, st.merged, false, q);
}

// `error` (m, mesh space) over `sphere` of stage `st`, which `p` places relative to the first
// focus, in pixels: the largest over the scene's foci, each at its own pixels per radian. An
// internal node's sphere, `node`, is taken `node_slack` nearer at each. Without a focus every
// error above 0 projects to infinity. Each focus's arithmetic is exact (`exact_place`), and a
// largest of exact results is too.
float focus_error(Stage st, Placement p, float4 sphere, float error, bool node = false)
{
    SceneRoot* s = st.scene;
    if (s.focus_count == 0)
        return error > 0.0 ? asfloat(0x7f800000u) : 0.0;
    float e = 0.0;
    for (uint k = 0; k < s.focus_count; k++)
    {
        Placement q;
        if (!stage_at_focus(st, p, k, q))
            continue;
        float slack = node ? node_slack(q, sphere) : 0.0;
        e = max(e, focus_pixels(q, sphere, error, s.foci[k].offset.w, slack));
    }
    return e;
}

bool filling()
{
    return (root.flags & TRAVERSE_FILL) != 0;
}

bool rastering()
{
    return (root.flags & TRAVERSE_RASTER) != 0;
}

// Item `i` of queue `queue`, 0 or 1, among `TraverseRoot.queues`.
uint64_t queue_at(uint queue, uint i)
{
    return uint64_t(queue) * root.queue_capacity + i;
}

// Counts mesh cluster `mesh_cluster` into the ray-tracing cut of slot `c`; `fixed` when no
// coarser threshold would leave it out. The cut's hash is over mesh clusters, as a cached
// cut's.
void gather_cluster(CutGpu* cut, SlotCutGpu* c, uint mesh_cluster, bool fixed)
{
    if (!fixed)
        InterlockedOr(cut.counters[CUT_SHEDDABLE], 1);
    uint2 h = cluster_hash(mesh_cluster);
    InterlockedAdd(c.rt_count, 1);
    atomic_add_at(c.rt_hash, 0, h.x);
    atomic_add_at(c.rt_hash, 1, h.y);
}

// In the fill passes: the cluster of cluster id `id`, of section `section` and self error
// `error`, in the cut of slot `slot`, which traces a BLAS built this frame. Mesh cluster
// `mesh_cluster` as `gather_cluster` has it is its place in the cook's order; the ids of a mesh's
// pages follow the order they loaded in. An owner's walk writes as many entries as the count pass
// counted: both walk the same tables at the same thresholds.
void fill_cluster(SceneRoot* s, CutGpu* cut, uint slot, uint mesh_cluster, uint id, uint section, float error)
{
    SlotCutGpu* c = cut.slots + slot;
    if ((c.flags & CUT_OWNER) != 0)
    {
        uint k;
        InterlockedAdd(c.rt_fill, 1, k);
        cut.entries[c.rt_first + k] = uint3(slot, mesh_cluster, id);
        // Errors are at least 0, whose f32 bits order like the errors.
        InterlockedMax(c.rt_error, asuint(error));
    }
    InstanceGpu inst = s.instances[slot];
    gather_emissive(s, inst, s.meshes + s.models[inst.model].mesh, id, section);
}

// Whether `mesh` is an edit that holds what `sphere`, reaching `grow` times as far, covers at
// level 0.
bool edit_pins(MeshGpu* mesh, float4 sphere, float grow)
{
    EditGpu* e = mesh.edit;
    if (e == nullptr)
        return false;
    if (e.whole != 0)
        return true;
    for (uint i = 0; i < e.sphere_count; i++)
    {
        float4 t = e.spheres[i];
        precise float3 d = sphere.xyz - t.xyz;
        precise float apart = d.x * d.x + d.y * d.y + d.z * d.z;
        precise float r = (sphere.w + t.w) * grow;
        precise float reach = r * r;
        if (apart <= reach)
            return true;
    }
    return false;
}

// `focus_error`, infinite where an edit pins the sphere so that coarser clusters are never
// taken there. A group's entry and the clusters simplified from it read one sphere, so the
// cut stays watertight around what is pinned.
// An internal node's sphere, `node`, reaches 1 + NODE_SLACK as far in the pin test; a group's
// takes 1, which changes no bit.
float cut_error(Stage st, Placement p, float4 sphere, float error, bool node)
{
    if (error > 0.0 && edit_pins(st.mesh, sphere, node ? 1.0 + NODE_SLACK : 1.0))
        return asfloat(0x7f800000u);
    return focus_error(st, p, sphere, error, node);
}

// What scales a slot's errors and thresholds this frame.
struct Lod
{
    float threshold;      // the cut's, raster or gathered ray tracing: pixels
    float hidden;         // the same over a group sphere no view saw: at least `threshold`
    float cached;         // the ray-tracing threshold of the cached cuts it traces or wants
    float scale;          // the error scale debug_lod sets
    int level;            // DAG level held by debug_lod, -1 none
}

Lod slot_lod(SceneRoot* s, InstanceGpu inst, uint slot)
{
    Lod l;
    float debug = 1.0;
    l.level = -1;
    uint d = s.meshes[s.models[inst.model].mesh].edit != nullptr ? 0 : inst.debug_lod;
    if ((d & DEBUG_LOD_LEVEL) != 0)
        l.level = int(d & 0xff);
    else if (d != 0)
        debug = 1.0 / unpack_half(d);
    // A copy no view drew traces at the hidden threshold throughout; the raster takes no such
    // term, as what it draws would decide what it draws.
    bool seen = s.slot_state[slot].last_visible_frame + 1 >= s.frame_index && s.slot_state[slot].last_visible_frame != 0;
    l.cached = root.rt_pixels * (seen ? 1.0 : root.culled_scale);
    l.threshold = rastering() ? root.raster_pixels : l.cached * root.gather_scale;
    l.hidden = rastering() ? root.raster_pixels * root.culled_scale : root.rt_pixels * root.culled_scale * root.gather_scale;
    l.scale = debug;
    return l;
}

// Stage `st` placed relative to the eye of view render `seen` as that render placed it. False
// when unknown: the group or the pose hid it then.
bool seen_placement(Stage st, SeenView* seen, out Placement p)
{
    p = Placement();
    bool previous = seen.current == 0;
    Placement placed;
    return placement(st.scene.groups + st.inst.group, previous, st.inst.group_index, seen.view, placed)
        && stage_placement(st.scene, st.copy, st.inst, st.mesh, placed, st.part, st.merged, previous, p);
}

// Whether no view saw group sphere `sphere` (mesh space) of stage `st`: the scene has a view,
// and for every view, the sphere placed as the view's last render placed the stage lies
// outside that render's frustum or behind its depth (`sphere_unseen`). Unknown is seen: a
// copy or part with no previous placement, a box reaching the near plane. Since a group's
// sphere holds the spheres of the groups its clusters come from and the test grows with the
// sphere, a hidden group's finer groups are hidden too.
bool sphere_hidden(Stage st, float4 sphere)
{
    if (root.view_count == 0)
        return false;
    bool layer = mesh_has_layers(st.mesh) && layer_traced(st.inst.flags);
    SeenView* views = root.views;
    for (uint i = 0; i < root.view_count; i++)
    {
        Placement p;
        if (!seen_placement(st, views + i, p))
            return false;
        float3 center = exact_place(p, sphere.xyz);
        precise float radius = sphere.w * p.scale;
        if (!sphere_unseen(views + i, layer, center, radius))
            return false;
    }
    return true;
}

// Whether error `e` (pixels) of group sphere `sphere` is over the cut's threshold: over the
// hidden one, or over the visible one with the sphere seen. The sphere is tested only for an
// error between the two: `known` then holds its test (0 seen, 1 hidden), which `tests` counts.
bool over(Stage st, Lod l, float e, float4 sphere, inout int known, inout uint tests)
{
    if (e <= l.threshold)
        return false;
    if (e > l.hidden)
        return true;
    known = sphere_hidden(st, sphere) ? 1 : 0;
    tests += root.view_count > 0 ? 1 : 0;
    return known == 0;
}

// Whether a copy gathers one BLAS per animated part: an edit's copy taking its pose, which no
// cached cut can serve, with some animated part shown.
bool gathers_parts(MeshGpu* mesh, InstanceGpu inst, SlotStateGpu st)
{
    return mesh.edit != nullptr && mesh.animated_parts > 0 && (st.rt_flags & RT_ANIMATED) != 0
        && (mesh.animated_sections & ~hidden_sections(inst)) != 0;
}

// Cached cut `k`'s error over scale `scale` in pixels at `distance`, a detail distance
// (`focus_distances`).
float projected_cut(RtCutGpu* cuts, uint k, float scale, float distance)
{
    if (!has_focus())
        return 0.0;
    return cuts[k].error * scale / max(distance, 1e-3) * root.scene.focus_pixels;
}

// The coarsest built cached cut whose error at `distance` stays at or under
// `limit` pixels, or else the finest built one.
uint coarsest_cut(MeshGpu* mesh, float scale, float distance, float limit)
{
    uint built = mesh.selectable - 1;
    for (uint k = mesh.selectable; k > 0; k--)
    {
        uint c = k - 1;
        if (c < mesh.fine_cuts && mesh.rt_cuts[c].blas == 0)
            continue;
        built = c;
        if (projected_cut(mesh.rt_cuts, c, scale, distance) <= limit)
            return c;
    }
    return built;
}

// The cached cut a slot traces at `distance`, kept within 15% of its error from the one its
// PTLAS instance holds when that instance `holds` a cut of `mesh`.
uint cached_cut(MeshGpu* mesh, SlotStateGpu st, bool holds, float scale, float distance, float limit)
{
    uint fresh = coarsest_cut(mesh, scale, distance, limit);
    if (!holds || !has_focus() || st.rt_lod >= mesh.rt_cut_count || (st.rt_lod < mesh.fine_cuts && mesh.rt_cuts[st.rt_lod].blas == 0))
        return fresh;
    // A copy refused its run may hold a cut past those it picks among.
    uint current = min(st.rt_lod, mesh.selectable - 1);
    uint coarser = coarsest_cut(mesh, scale, distance, limit / RT_HYSTERESIS);
    if (coarser > current)
        return coarser;
    if (projected_cut(mesh.rt_cuts, current, scale, distance) > limit * RT_HYSTERESIS)
        return fresh;
    return current;
}

void push(CutGpu* cut, uint queue, NodeItem item)
{
    uint at;
    InterlockedAdd(cut.counters[CUT_QUEUE + queue], 1, at);
    if (at < root.queue_capacity)
    {
        root.queues[queue_at(queue, at)] = item;
        return;
    }
    InterlockedAdd(cut.counters[CUT_NODES_DROPPED], 1);
}

// Notes that a pass of the walk was to hold `pushed` items, and gives how many it holds.
uint queued(CutGpu* cut, uint pushed)
{
    uint peak = rastering() ? CUT_RASTER_QUEUE_PEAK : CUT_QUEUE_PEAK;
    cut.counters[peak] = max(cut.counters[peak], pushed);
    return min(pushed, root.queue_capacity);
}

void candidate(CutGpu* cut, ClusterWork w)
{
    uint at;
    InterlockedAdd(cut.counters[CUT_CANDIDATES], 1, at);
    if (at >= root.candidate_capacity)
    {
        InterlockedAdd(cut.counters[CUT_CANDIDATES_DROPPED], 1);
        return;
    }
    root.candidates[at] = w;
    InterlockedAdd(cut.counters[CUT_CANDIDATE_CLUSTERS], countbits(w.mask));
}

// Writes the candidate items of clusters `first..end` of `mesh` for slot copy `slot`, in runs
// of up to 32 of one page: the copy's own mesh's, or with `element` that element's shape mesh's.
void candidates(CutGpu* cut, MeshGpu* mesh, uint slot, uint first, uint end, uint element = NO_ELEMENT)
{
    uint c = first;
    for (uint page = cluster_page(mesh, first); page < mesh.page_count && c < end; page++)
    {
        if (mesh_page(root.scene, mesh, page) == 0)
        {
            c = min(end, mesh.page_clusters[page + 1]);
            continue;
        }
        uint page_end = min(end, mesh.page_clusters[page + 1]);
        for (; c < page_end; c += 32)
        {
            uint n = min(32, page_end - c);
            ClusterWork w;
            w.instance = slot;
            w.page = page;
            w.first = c - mesh.page_clusters[page];
            w.mask = n == 32 ? 0xffffffff : (1u << n) - 1;
            w.element = element;
            candidate(cut, w);
        }
        c = page_end;
    }
}

// Writes the candidate items of the clusters skinned for `inst` this frame, in runs of up to
// 32 of one page.
void skinned_candidates(SceneRoot* s, CutGpu* cut, MeshGpu* mesh, uint slot, InstanceGpu inst)
{
    SkinStateGpu st = s.skin_state[inst.pose_index];
    ClusterWork w = ClusterWork();
    w.instance = slot;
    w.element = NO_ELEMENT;
    uint start = 0;
    for (uint i = 0; i < st.clusters; i++)
    {
        uint c = s.skin_work[st.first + i].y;
        if (w.mask != 0 && c >= start && c - start < 32 && c < mesh.page_clusters[w.page + 1])
        {
            w.mask |= 1u << (c - start);
            continue;
        }
        if (w.mask != 0)
            candidate(cut, w);
        w.page = cluster_page(mesh, c);
        w.first = c - mesh.page_clusters[w.page];
        w.mask = 1;
        start = c;
    }
    if (w.mask != 0)
        candidate(cut, w);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear(uint3 id: SV_DispatchThreadID)
{
    uint i = grid_thread(id);
    CutGpu* cut = root.cut;
    if (i <= CUT_BUILDS)
        cut.counters[i] = 0;
    if (i <= cut.key_mask)
    {
        cut.keys[i].digest = 0;
        cut.keys[i].rank = 0xffffffff;
        cut.keys[i].collided = 0;
    }
    if (i < ADMIT_STOPS)
        cut.admit[i] = 0;
    if (i < root.models)
    {
        cut.model_cut[i] = 0xffffffff;
        if (merge_resident != 0)
        {
            ResidentCut* r = cut.resident + i;
            *r = ResidentCut();
            r.owner = NO_KEY;
            r.rank = NO_KEY;
        }
    }
    if (i < cut.feedback_words)
    {
        cut.touched[i] = 0;
        cut.wanted[i] = 0;
    }
    if ((root.flags & TRAVERSE_ERRORS) != 0 && i < 32 * cut.feedback_words)
        cut.wanted_errors[i] = 0;
    if (i < FEEDBACK_BUCKETS)
        cut.histogram[i] = 0;
}

// Lists slot `slot`, whose cut the passes after the traversal decide.
void list_slot(CutGpu* cut, uint slot)
{
    uint at;
    InterlockedAdd(cut.counters[CUT_LISTED], 1, at);
    cut.listed[at] = slot;
}

// The slot that thread `thread` of a pass over the listed slots takes; false past the last.
bool listed_slot(uint thread, out uint slot)
{
    CutGpu* cut = root.cut;
    bool any = thread < cut.counters[CUT_LISTED];
    slot = any ? cut.listed[thread] : 0;
    return any;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void init(uint3 id: SV_DispatchThreadID)
{
    uint slot = grid_thread(id);
    if (slot >= root.slots)
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    SlotCutGpu c = SlotCutGpu();
    c.owner = slot;
    c.rt_key = NO_KEY;
    SlotStateGpu st = s.slot_state[slot];
    // The copy's nearer chain step; a step past the first traces a cached cut of its model.
    uint near = chain_near(st);
    InstanceGpu inst = step_record(s, s.instances[slot], near);
    // What rays trace of the copy: the step it draws, or the step its chain gives rays there,
    // which traces a cached cut of that step's model.
    InstanceGpu traced = traced_step_record(s, s.instances[slot], near);
    bool other = traced_step(s, s.instances[slot].model, near) != near;
    // The fill passes list the emissive clusters of a cut built this frame anew.
    InstanceGpu base = s.instances[slot];
    for (uint k = 0; base.first_emissive != NO_EMISSIVE && k < base.emissive_count; k++)
        s.emissive[base.first_emissive + k].gathered = 0;
    Placement p;
    // A skinned copy traces the BLAS built over the clusters its skinning took this frame.
    if (inst.flags == 0 || (inst.flags & INSTANCE_SKINNED) != 0 || (st.rt_flags & RT_STOOD_IN) != 0 || !focus_placement(s, s.groups + inst.group, inst.group_index, 0, p))
    {
        cut.slots[slot] = c;
        return;
    }
    ModelGpu* model = s.models + traced.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    Lod l = slot_lod(s, traced, slot);
    float4 sphere = model_sphere(model);
    float radius = sphere.w * p.scale;
    // Projections take the detail distance, ranges the nearest focus's.
    float2 distances = focus_distances(s, place(p, sphere.xyz), radius);
    float distance = distances.y;
    float range = instance_rt_range(traced) * ((st.rt_flags & RT_IN_RANGE) != 0 ? RT_HYSTERESIS : 1.0);
    bool ray = mesh.rt_cut_count > 0 && copy_traced(mesh, traced.flags, !has_focus() || distances.x <= range);
    c.rt_distance = distances.x;
    c.rt_detail = distance;
    c.rt_scale = p.scale * l.scale;
    c.rt_limit = l.cached;
    bool holds = (st.rt_flags & RT_WRITTEN) != 0 && st.rt_model == traced.model;
    // Copies of a mesh that merges its elements at cuts they pick take coarser cuts, nearer those,
    // while the pool of run instances at its cap refuses runs.
    float elements_limit = may2(MAY2_ELEMENTS) && mesh.element_count != 0 && mesh.element_levels < mesh.selectable ? l.cached / s.part_throttle : l.cached;
    if (ray)
        c.rt_cut = cached_cut(mesh, st, holds, c.rt_scale, distance, elements_limit);
    // The BLAS of a finer cut stay while a slot's PTLAS instance or this frame's cut names them.
    if (holds)
        touch_cut(cut, mesh, st.rt_lod);
    if (ray)
        touch_cut(cut, mesh, c.rt_cut);

    // A fading copy also traces a cached cut of its far step, or of the step its chain gives rays
    // there.
    if (st.fade != 0)
    {
        InstanceGpu far = traced_step_record(s, s.instances[slot], chain_far(st));
        MeshGpu* far_mesh = s.meshes + s.models[far.model].mesh;
        float4 far_sphere = model_sphere(s.models + far.model);
        float far_distance = focus_distances(s, place(p, far_sphere.xyz), far_sphere.w * p.scale).y;
        if (ray && far_mesh.rt_cut_count > 0)
        {
            c.far_cut = coarsest_cut(far_mesh, c.rt_scale, far_distance, l.cached);
            touch_cut(cut, far_mesh, c.far_cut);
            want_cut(cut, far_mesh, c.rt_scale, far_distance, l.cached);
        }
        // Its far run holds a cut of the model it was last written with, which the fade may
        // have turned from or its chain replaced.
        HeldRun held_far = held_run(s, st, RUN_FAR);
        if (held_far.count != 0)
            touch_cut(cut, s.meshes + s.models[held_far.model].mesh, run_cut(held_far));
    }
    if (!ray)
    {
        cut.slots[slot] = c;
        return;
    }

    // A step traced where another is drawn traces a cached cut.
    if (mesh.level_count > 0)
    {
        if (l.level >= 0)
            c.rt_cut = min(uint(l.level), mesh.rt_cut_count - 1);
        // An edit's copies gather their one level, whose CLAS rebuild, and fall back on its rest
        // cut, which rebuilds with them.
        bool gather = !other && mesh.edit != nullptr;
        if (gather)
            c.flags |= CUT_TRAVERSED | (gathers_parts(mesh, traced, st) ? CUT_PARTS : 0);
        cut.slots[slot] = c;
        if (gather)
        {
            list_slot(cut, slot);
            edit_clusters(s, cut, slot, mesh, traced);
        }
        return;
    }

    // DAG: copies posed in ray tracing and steps past the first trace cached cuts, as do
    // copies of a mesh whose cuts can hold more clusters of an emissive or caster section than
    // a gathered list keeps; distant ones their model's merged cut; the rest a cut gathered
    // here. An edit's copies always gather: the mesh's cached cuts hold unedited CLAS. Past the
    // frame's admission they trace the edit's rest cut, its one cached cut.
    bool cached = other || (st.rt_flags & RT_ANIMATED) != 0 || near > 0 || mesh.emissive.cached != 0 || mesh.casters.cached != 0;
    bool distant = has_focus() && radius * s.focus_pixels / max(distance, FOCUS_NEAR) < root.merge_pixels;
    bool gather = !other && (mesh.edit != nullptr || (!cached && (!distant || l.level >= 0)));
    if (!gather)
    {
        if (!cached)
        {
            c.flags |= CUT_DISTANT;
            InterlockedMin(cut.model_cut[traced.model], c.rt_cut);
            list_slot(cut, slot);
        }
        want_cut(cut, mesh, c.rt_scale, distance, l.cached);
        cut.slots[slot] = c;
        return;
    }
    bool merged = takes_merged(copy_stage(s, slot, traced, mesh), p, sphere, l);
    c.flags |= CUT_TRAVERSED | (gathers_parts(mesh, traced, st) ? CUT_PARTS : 0) | (merged ? CUT_STAGE_MERGED : 0);
    cut.slots[slot] = c;
    list_slot(cut, slot);
    push_roots(cut, slot, mesh, merged);
}

groupshared uint g_awake;

// Counts, for a test, the slots by why they have no work this frame: no copy, stood in, a hidden
// step, out of range; those written, those awake, and the groups of 64 with one awake, of all.
[shader("compute")]
[numthreads(64, 1, 1)]
void census(uint3 id: SV_DispatchThreadID, uint thread: SV_GroupIndex)
{
    if (thread == 0)
        g_awake = 0;
    GroupMemoryBarrierWithGroupSync();
    uint slot = grid_thread(id);
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    if (slot < root.slots)
    {
        SlotStateGpu st = s.slot_state[slot];
        InstanceGpu inst = s.instances[slot];
        bool written = (st.rt_flags & RT_WRITTEN) != 0;
        uint why = 4;
        if (inst.flags == 0)
            why = 0;
        else if ((st.rt_flags & RT_STOOD_IN) != 0)
            why = 1;
        else if (traced_step_record(s, inst, chain_near(st)).flags == 0)
            why = 2;
        else if (!written)
            why = 3;
        InterlockedAdd(cut.counters[CUT_CENSUS + why], 1);
        bool awake = written || st.runs != 0 || st.fade != 0 || (st.rt_flags & RT_ANIMATED) != 0 || st.pixels != 0
            || (cut.slots[slot].flags & (CUT_TRAVERSED | CUT_DISTANT)) != 0;
        if (awake)
        {
            InterlockedAdd(cut.counters[CUT_CENSUS + 5], 1);
            InterlockedOr(g_awake, 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0 && slot < root.slots)
    {
        InterlockedAdd(cut.counters[CUT_CENSUS + 6], g_awake);
        InterlockedAdd(cut.counters[CUT_CENSUS + 7], 1);
    }
}

// Sizes the passes over the slots `init` listed.
[shader("compute")]
[numthreads(1, 1, 1)]
void list_args(uint3 id: SV_DispatchThreadID)
{
    write_grid(root.cut.args + ARGS_LISTED, (root.cut.counters[CUT_LISTED] + 63) / 64);
}

// Starts the raster candidates of each step a copy shows, both while it fades.
[shader("compute")]
[numthreads(64, 1, 1)]
void raster_init(uint3 id: SV_DispatchThreadID)
{
    uint slot = grid_thread(id);
    if (slot >= root.slots)
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    if (!copy_rastered(s, slot, copy_record(s, slot)))
        return;
    uint steps = copy_fading(s, slot) ? 2 : 1;
    for (uint i = 0; i < steps; i++)
    {
        uint copy = i == 0 ? slot : slot | COPY_FAR;
        InstanceGpu inst = copy_record(s, copy);
        ModelGpu* model = s.models + inst.model;
        MeshGpu* mesh = s.meshes + model.mesh;
        Placement p;
        if (!focus_placement(s, s.groups + inst.group, inst.group_index, 0, p))
            continue;
        if ((inst.flags & INSTANCE_SKINNED) != 0)
        {
            // Its candidates are the clusters its skinning took this frame.
            float3 lo, hi;
            if (copy_bounds(s, inst, lo, hi))
                skinned_candidates(s, cut, mesh, slot, inst);
            return;
        }
        raster_roots(copy_stage(s, copy, inst, mesh), p, model_sphere(model), slot_lod(s, inst, slot));
    }
}

// The clusters of an edit's held groups and its placed element clusters that copy `inst` of slot
// `slot` shows: counted into its cut, or in the fill passes written as its entries.
void edit_clusters(SceneRoot* s, CutGpu* cut, uint slot, MeshGpu* mesh, InstanceGpu inst)
{
    for (uint g = 0; g < mesh.edit.group_count; g++)
    {
        EditGroupGpu held = mesh.edit.groups[g];
        uint8_t* data = (uint8_t*)mesh_page(s, mesh, held.page);
        uint mesh_first = mesh.page_clusters[held.page] + held.first_cluster;
        uint id_first = mesh_page_base(s, mesh, held.page) + held.first_cluster;
        for (uint i = 0; i < held.cluster_count; i++)
        {
            Cluster cl = load_cluster(data, held.first_cluster + i);
            uint section = cl.section;
            if (section_hidden(inst, section))
                continue;
            if (filling())
                fill_cluster(s, cut, slot, mesh_first + i, id_first + i, section, cl.self_error);
            else
                gather_cluster(cut, cut.slots + slot, mesh_first + i, true);
        }
    }
    if (!may2(MAY2_ELEMENTS) || mesh.element_count == 0)
        return;
    // Placed element clusters key the cut past the mesh's own clusters. Those of the elements the
    // edit did not choose are its rest cut's alone: copies trace those elements on their runs.
    EditGpu* e = mesh.edit;
    for (uint i = 0; i < e.placed_moving; i++)
    {
        uint id = e.placed_base + i;
        ClusterRef r = s.clusters[id];
        Cluster cl = load_cluster(r.page, r.local);
        uint section = mesh.shape_sections[mesh_element(s, mesh, e.placed_elements[i]).sections + cl.section];
        if (section_hidden(inst, section))
            continue;
        if (filling())
            fill_cluster(s, cut, slot, mesh.cluster_count + i, id, section, cl.self_error);
        else
            gather_cluster(cut, cut.slots + slot, mesh.cluster_count + i, true);
    }
}

// The raster candidates of the copy of `st`, which `p` places: a discrete mesh's coarsest
// level whose error stays under the threshold at the nearest point, or a DAG's roots.
void raster_roots(Stage st, Placement p, float4 sphere, Lod l)
{
    CutGpu* cut = root.cut;
    uint copy = st.copy;
    MeshGpu* mesh = st.mesh;
    if (mesh.level_count == 0)
    {
        push_roots(cut, copy, mesh, takes_merged(st, p, sphere, l));
        return;
    }
    uint level = 0;
    if (l.level >= 0)
    {
        level = min(uint(l.level), mesh.level_count - 1);
    }
    else
    {
        for (uint k = mesh.selectable; k > 0; k--)
        {
            if (focus_error(st, p, sphere, mesh.levels[k - 1].error * l.scale) <= l.threshold)
            {
                level = k - 1;
                break;
            }
        }
    }
    candidates(cut, mesh, copy, mesh.levels[level].first, mesh.levels[level].first + mesh.levels[level].count);
    if (!may2(MAY2_ELEMENTS) || level >= mesh.element_levels)
        return;
    // The queue the first pass pushes to is free until then.
    for (uint e = 0; e < mesh.element_count; e += 64)
    {
        NodeItem item;
        item.slot = copy;
        item.node = e;
        item.flags = level;
        item.part = 0;
        push(cut, 1, item);
    }
}

// Sizes `raster_elements` to the items `raster_init` pushed for it.
[shader("compute")]
[numthreads(1, 1, 1)]
void element_args(uint3 id: SV_DispatchThreadID)
{
    CutGpu* cut = root.cut;
    write_grid(cut.args + ARGS_ELEMENTS, queued(cut, cut.counters[CUT_QUEUE + 1]));
}

// The raster candidates of the elements a copy of a discrete mesh places at the level it draws: a
// workgroup per 64 of them, a thread per element.
[shader("compute")]
[numthreads(64, 1, 1)]
void raster_elements(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    uint at = grid_index(group);
    if (at >= min(cut.counters[CUT_QUEUE + 1], root.queue_capacity))
        return;
    NodeItem item = root.queues[queue_at(1, at)];
    MeshGpu* mesh = s.meshes + s.models[copy_record(s, item.slot).model].mesh;
    uint e = item.node + thread;
    if (e >= mesh.element_count)
        return;
    ElementGpu el = mesh_element(s, mesh, e);
    MeshGpu* shape = s.meshes + el.mesh;
    MeshLevel k = shape.levels[element_level(mesh, shape, item.flags, el)];
    candidates(cut, shape, item.slot, k.first, k.first + k.count, e);
}

// Whether the cut takes the merged stage of the copy of `st`, which `p` places: where its error
// stays under the threshold at the copy's nearest point. Else it takes the part stage.
bool takes_merged(Stage st, Placement p, float4 sphere, Lod l)
{
    MeshGpu* mesh = st.mesh;
    return mesh_has_merged_stage(mesh) && l.level < 0 && focus_error(st, p, sphere, mesh.merge_error * l.scale) <= l.threshold;
}

// Pushes the roots of the merged stage or of the part stage, for pass `root.pass`.
void push_roots(CutGpu* cut, uint slot, MeshGpu* mesh, bool merged)
{
    uint sections = mesh.section_count;
    uint part_roots = mesh.part_count * sections;
    uint end = merged ? mesh.root_count : part_roots;
    // A root covers every section of its stage, so hidden sections are left to the
    // clusters' own test.
    for (uint i = merged ? part_roots : 0; i < end; i++)
    {
        NodeItem item;
        item.slot = slot;
        item.node = mesh.roots[i];
        item.flags = merged ? ITEM_MERGED : 0;
        item.part = merged ? 0 : i / sections;
        if (item.node != NO_ROOT)
            push(cut, root.pass % 2, item);
    }
}

// Sizes pass `root.pass` to the items the last pass pushed and empties the queue it pushes to.
[shader("compute")]
[numthreads(1, 1, 1)]
void args(uint3 id: SV_DispatchThreadID)
{
    CutGpu* cut = root.cut;
    uint pass = root.pass;
    uint n = queued(cut, cut.counters[CUT_QUEUE + pass % 2]);
    write_grid(cut.args + 3 * pass, (n + 63) / 64);
    cut.counters[CUT_QUEUE + (pass + 1) % 2] = 0;
}

// Where node `node` of the mesh's hierarchy is, or null when its node page is not resident.
// `page` is its node page, or ~0 in a resident hierarchy.
Node* node_at(MeshGpu* mesh, uint node, out uint page)
{
    page = 0xffffffff;
    if (mesh.nodes != nullptr)
        return (Node*)mesh.nodes + node;
    NodePage* t = (NodePage*)mesh.node_table;
    uint lo = 0;
    uint hi = mesh.node_page_count;
    while (hi - lo > 1)
    {
        uint mid = (lo + hi) / 2;
        if (t[mid].first_node <= node)
            lo = mid;
        else
            hi = mid;
    }
    page = lo;
    uint64_t base = mesh_node_page(root.scene, mesh, lo);
    if (base == 0)
        return nullptr;
    return (Node*)base + (node - t[lo].first_node);
}

// Tells the loading side that the traversal read mesh page table entry `entry` this frame,
// or with `wanted` that it wanted it to refine `error` pixels; the largest error a copy
// wants it for stands.
void report(CutGpu* cut, uint entry, bool wanted, float error)
{
    uint bit = 1u << (entry % 32);
    if (!wanted)
    {
        InterlockedOr(cut.touched[entry / 32], bit);
        return;
    }
    InterlockedOr(cut.wanted[entry / 32], bit);
    InterlockedMax(cut.wanted_errors[entry], asuint(error));
}

// Reports finer cut `k` of a streaming mesh in use.
void touch_cut(CutGpu* cut, MeshGpu* mesh, uint k)
{
    if (k < mesh.fine_cuts)
        report(cut, mesh.node_pages + mesh.node_page_count + k, false, 0.0);
}

// Asks for the finer cut of a streaming mesh that would serve a copy tracing a cached cut, when
// no built cut does.
void want_cut(CutGpu* cut, MeshGpu* mesh, float scale, float distance, float limit)
{
    if (mesh.fine_cuts == 0 || !has_focus())
        return;
    float have = projected_cut(mesh.rt_cuts, mesh.fine_cuts, scale, distance);
    if (have <= limit)
        return;
    uint target = 0;
    for (uint k = mesh.fine_cuts; k > 0; k--)
    {
        if (projected_cut(mesh.rt_cuts, k - 1, scale, distance) <= limit)
        {
            target = k - 1;
            break;
        }
    }
    if (mesh.rt_cuts[target].blas != 0)
        touch_cut(cut, mesh, target);
    else
        report(cut, mesh.node_pages + mesh.node_page_count + target, true, have);
}

// Node page `page`, unless it is pinned: the top page, and every node page of a mesh whose
// pages do not stream.
void report_node_page(CutGpu* cut, MeshGpu* mesh, uint page, bool wanted, float error)
{
    if (page == 0xffffffff || page == 0 || mesh.pinned_pages == mesh.page_count)
        return;
    report(cut, mesh.node_pages + page, wanted, error);
}

// Mesh page `page`, if it streams.
void report_mesh_page(CutGpu* cut, MeshGpu* mesh, uint page, bool wanted, float error)
{
    if (page < mesh.pinned_pages)
        return;
    report(cut, mesh.pages + page, wanted, error);
}

// Whether the group cluster `cl` was simplified from cannot be drawn: its mesh page is not
// resident. A streamed page is resident only with the node pages over its groups' leaves, and
// a node's bounds and error hold those of every group below it, so the cut reaches a group
// whose page is resident wherever `cl` would stand in for it. Only the pages of a mesh whose
// pages stream leave, so no other mesh reads the group.
bool finer_absent(MeshGpu* mesh, Cluster cl)
{
    if (mesh.pinned_pages == mesh.page_count)
        return false;
    return mesh_page(root.scene, mesh, ((Group*)mesh.groups)[cl.from_group].page) == 0;
}

// Adds a thread's hidden tests and the decisions the hidden threshold took to counter
// `decided`, in the count passes.
void tally(uint tests, uint decisions, uint decided)
{
    if (filling())
        return;
    if (tests != 0)
        InterlockedAdd(root.cut.counters[CUT_HIDDEN_TESTS], tests);
    if (decisions != 0)
        InterlockedAdd(root.cut.counters[decided], decisions);
}

// One thread per item of the pass. The fill passes report nothing to the loading side: the
// count passes reported what the same walk reads and wants.
//
// An internal node enters each child whose error is over the threshold, a leaf child by its
// group's sphere (`over`). A leaf, whose own group is over, decides that group's clusters: one is
// in the cut while the group it was simplified from is not over, and otherwise stands in for that
// group's clusters where they cannot be drawn. A source cluster, at depth 0, has none finer and
// is in. A root that is a leaf comes with no entry test: its group is the only one of its stage,
// which nothing replaces. Under a debug level the groups at that level are in and the coarser
// ones stand in.
[shader("compute")]
[numthreads(64, 1, 1)]
void traverse(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    uint pass = root.pass;
    uint n = min(cut.counters[CUT_QUEUE + pass % 2], root.queue_capacity);
    uint index = grid_index(group) * 64 + thread;
    if (index >= n)
        return;
    NodeItem item = root.queues[queue_at(pass % 2, index)];
    uint copy = item.slot;
    uint slot = copy_slot(copy);
    uint part = item.part;
    bool merged = (item.flags & ITEM_MERGED) != 0;
    InstanceGpu inst = copy_record(s, copy);
    ModelGpu* model = s.models + inst.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    SlotCutGpu* c = cut.slots + slot;
    Lod l = slot_lod(s, inst, slot);
    Placement placed;
    Placement p;
    if (!focus_placement(s, s.groups + inst.group, inst.group_index, 0, placed) || !stage_placement(s, copy, inst, mesh, placed, part, merged, false, p))
        return;
    uint page;
    Node* at = node_at(mesh, item.node, page);
    if (at == nullptr)
        return;
    InterlockedAdd(cut.counters[CUT_NODES], 1);
    Node node = *at;
    Stage st;
    st.scene = s;
    st.copy = copy;
    st.inst = inst;
    st.mesh = mesh;
    st.part = part;
    st.merged = merged;
    uint tests = 0;
    uint decisions = 0;

    bool internal = node.group < 0;
    Node* children = nullptr;
    Group g = Group();
    uint8_t* data = nullptr;
    uint count = node.child_count;
    uint mesh_first = 0;
    uint id_first = 0;
    if (internal)
    {
        uint child_page;
        children = node_at(mesh, node.child_first, child_page);
        bool resident = children != nullptr;
        if (!filling())
            report_node_page(cut, mesh, child_page, !resident, resident ? 0.0 : focus_error(st, p, node.sphere, node.max_error * l.scale));
        if (!resident)
            return;
    }
    else
    {
        g = ((Group*)mesh.groups)[node.group];
        // An edit of the whole mesh takes only level 0, whose pages it holds.
        if (mesh.edit != nullptr && mesh.edit.whole != 0 && g.depth != 0)
            return;
        // Under a debug level no cluster of a group finer than the level is taken unless the
        // group is terminal, so its page is neither wanted nor read.
        if (l.level >= 0 && int(g.depth) < l.level && !isinf(g.error))
            return;
        data = (uint8_t*)mesh_page(s, mesh, g.page);
        if (data == nullptr)
        {
            // The clusters this group simplifies into stand in for it. The request ranks by the
            // error the cut compares: over a hidden sphere, the error over the hidden scale.
            if (!filling())
            {
                float e = focus_error(st, p, g.simplified, g.error * l.scale);
                if (root.view_count > 0 && l.level < 0)
                {
                    bool hidden = (item.flags & ITEM_HIDDEN) != 0;
                    if ((item.flags & ITEM_TESTED) == 0)
                    {
                        hidden = sphere_hidden(st, g.simplified);
                        tests++;
                    }
                    e /= hidden ? root.culled_scale : 1.0;
                }
                report_mesh_page(cut, mesh, g.page, true, e);
                tally(tests, 0, CUT_HIDDEN_RULES);
            }
            return;
        }
        // An edit's copy of a page is no read of the source's page its entry reports.
        if (!filling() && !edit_copy(mesh, data))
            report_mesh_page(cut, mesh, g.page, false, 0.0);
        count = g.cluster_count;
        mesh_first = mesh.page_clusters[g.page] + g.first_cluster;
        id_first = mesh_page_base(s, mesh, g.page) + g.first_cluster;
    }
    // A cluster whose group no threshold takes, or one a debug level holds.
    bool fixed = l.level >= 0 || (item.flags & ITEM_FIXED) != 0 || isinf(g.error);

    // The sphere the entries are decided by, a child's or that of the group a cluster was
    // simplified from, and once `decided` what its test found: whether its error is over the
    // threshold, and whether the sphere was tested and found hidden (`over`).
    uint from = CLUSTER_SOURCE;
    bool decided = false;
    bool finer = false;
    int known = -1;
    uint raster_mask = 0;
    for (uint i = 0; i < count; i++)
    {
        Node child = Node();
        Cluster cl = Cluster();
        float4 sphere;
        float error;
        bool several = false;
        if (internal)
        {
            child = children[i];
            sphere = child.sphere;
            error = child.max_error;
            several = child.group < 0;
            decided = false;
        }
        else
        {
            cl = load_cluster(data, g.first_cluster + i);
            sphere = cl.self_sphere;
            error = cl.self_error;
            if (cl.from_group != from)
            {
                from = cl.from_group;
                decided = false;
            }
            // The raster's culling leaves hidden sections out.
            if (!rastering() && section_hidden(inst, cl.section))
                continue;
        }
        bool endless = false;
        if (!decided)
        {
            finer = false;
            known = -1;
            // A debug level decides without the spheres, and a source cluster has none finer.
            if (l.level < 0 && (internal || g.depth != 0))
            {
                float e = cut_error(st, p, sphere, error * l.scale, several);
                endless = isinf(e);
                // A merged sphere of several groups takes the visible threshold, which with its
                // slack enters it wherever a cut takes a group below it.
                finer = several ? e * (1.0 + NODE_SLACK) > l.threshold : over(st, l, e, sphere, known, tests);
                decided = true;
            }
        }
        if (internal)
        {
            decisions += known > 0 ? 1 : 0;
            if (l.level < 0 && !finer)
                continue;
            NodeItem next = item;
            next.node = node.child_first + i;
            next.flags = (item.flags & ITEM_MERGED) | (known >= 0 ? ITEM_TESTED : 0) | (known > 0 ? ITEM_HIDDEN : 0) | (endless ? ITEM_FIXED : 0);
            push(cut, (pass + 1) % 2, next);
            continue;
        }
        // Whether the cluster is in the cut, and whether it stands in for finer geometry there.
        bool taken = !finer;
        bool stands = finer;
        if (l.level >= 0)
        {
            taken = int(g.depth) == l.level || (int(g.depth) < l.level && isinf(g.error));
            stands = int(g.depth) > l.level;
        }
        decisions += known > 0 ? 1 : 0;
        if (taken || (stands && finer_absent(mesh, cl)))
        {
            if (rastering())
                raster_mask |= 1u << (i % 32);
            else if (filling())
                fill_cluster(s, cut, slot, mesh_first + i, id_first + i, cl.section, cl.self_error);
            else
                gather_cluster(cut, c, mesh_first + i, fixed);
        }
        if (raster_mask != 0 && (i % 32 == 31 || i + 1 == count))
        {
            ClusterWork w;
            w.instance = copy;
            w.page = g.page;
            w.first = g.first_cluster + i - i % 32;
            w.mask = raster_mask;
            w.element = NO_ELEMENT;
            candidate(cut, w);
            raster_mask = 0;
        }
    }
    tally(tests, decisions, internal ? CUT_HIDDEN_LEAVES : CUT_HIDDEN_RULES);
}

// Ends a walk: counts what its last pass left in the queues as dropped and empties them for the
// next walk. The fill passes leave what the count passes did, which counted it.
[shader("compute")]
[numthreads(1, 1, 1)]
void finish(uint3 id: SV_DispatchThreadID)
{
    CutGpu* cut = root.cut;
    if (!filling())
        cut.counters[CUT_NODES_DROPPED] += min(cut.counters[CUT_QUEUE + root.pass % 2], root.queue_capacity);
    cut.counters[CUT_QUEUE] = 0;
    cut.counters[CUT_QUEUE + 1] = 0;
}

// What a slot's cut is keyed by besides its clusters: its mesh, and whether it splits by part.
uint key_mesh(SlotCutGpu c, uint mesh)
{
    return mesh | ((c.flags & CUT_PARTS) != 0 ? 0x80000000u : 0);
}

// A mix of a slot's cut and its key mesh `mesh`, never 0.
uint key_digest(SlotCutGpu c, uint mesh)
{
    uint h = c.rt_hash.x ^ (c.rt_hash.y * 0x9e3779b1u) ^ (c.rt_count * 0x85ebca6bu) ^ (mesh * 0xc2b2ae35u);
    h ^= h >> 15;
    return h != 0 ? h : 1;
}

// Sends slot `slot`, which gathered its cut, to its cached cut and asks for the finer cached
// cut that would serve it; counter `why` counts it.
void fall_back(SceneRoot* s, CutGpu* cut, uint slot, uint why)
{
    SlotCutGpu c = cut.slots[slot];
    cut.slots[slot].flags = (c.flags & ~(CUT_TRAVERSED | CUT_OWNER)) | CUT_FELL_BACK;
    InterlockedAdd(cut.counters[why], 1);
    MeshGpu* mesh = s.meshes + s.models[s.instances[slot].model].mesh;
    want_cut(cut, mesh, c.rt_scale, c.rt_detail, c.rt_limit);
}

// The f32 bits of the distance that orders a gathered cut's admission: its nearest slot's.
uint cut_rank(CutGpu* cut, SlotCutGpu c)
{
    return c.rt_key != NO_KEY ? cut.keys[c.rt_key].rank : asuint(c.rt_distance);
}

// Bits of an admission key: the 31 of a distance, then those that tell the scene's slots
// apart.
uint admit_bits()
{
    return 31 + (root.slots > 1 ? firstbithigh(root.slots - 1) + 1 : 0);
}

// Digits of ADMIT_BITS bits in an admission key. `traverse.rs` records a pass per digit.
uint admit_levels()
{
    return (admit_bits() + ADMIT_BITS - 1) / ADMIT_BITS;
}

// The key that orders the admission of the cut owner slot `slot` builds: the distance `rank`,
// then the slot, which no other cut has.
uint64_t admit_key(uint rank, uint slot)
{
    return (uint64_t(rank) << (admit_bits() - 31)) | slot;
}

// Digit `level` of `key`, the most significant first: its bucket in that digit's pass. The
// digits count from the key's top bit, so the first is `rank >> ADMIT_SHIFT` and the last
// holds the bits left over at its top: a key padded to whole digits can pass 64 bits.
uint admit_digit(uint64_t key, uint level)
{
    uint bits = admit_bits();
    uint end = ADMIT_BITS * (level + 1);
    uint64_t digit;
    if (end > bits)
        digit = key << (end - bits);
    else
        digit = key >> (bits - end);
    return uint(digit) & (ADMIT_BUCKETS - 1);
}

// The bucket of digit `level` the capacity runs out in, among the cuts in that bucket of every
// digit before it; ADMIT_BUCKETS when it holds them all.
uint admit_stop(CutGpu* cut, uint level)
{
    return level == 0 ? cut.counters[CUT_ADMITTED] : cut.admit[ADMIT_STOPS + level - 1];
}

// The sums of `CutGpu.admit` are 64 bits in two words, low first: a frame's gathered cuts
// can hold more clusters than 32 bits count, and a sum that wrapped would pass for room.

// Adds `v` to the sum at word `at`.
void admit_add(CutGpu* cut, uint at, uint v)
{
    uint before;
    InterlockedAdd(cut.admit[at], v, before);
    if (before + v < before)
        InterlockedAdd(cut.admit[at + 1], 1);
}

uint64_t admit_sum(CutGpu* cut, uint at)
{
    return uint64_t(cut.admit[at]) | (uint64_t(cut.admit[at + 1]) << 32);
}

void admit_store(CutGpu* cut, uint at, uint64_t v)
{
    cut.admit[at] = uint(v);
    cut.admit[at + 1] = uint(v >> 32);
}

// The BLAS builds the cut of owner slot `slot` takes: one, or by part its body's, each animated
// part's and the whole cut's at rest.
uint cut_jobs(SceneRoot* s, uint slot, SlotCutGpu c)
{
    if ((c.flags & CUT_PARTS) == 0)
        return 1;
    return 2 + s.meshes[s.models[s.instances[slot].model].mesh].animated_parts;
}

// A gathered cut equal to a cached cut traces it; the others ask the table of equal cuts for
// an entry. A gathered cut that holds no cluster traces its cached cut, as does every one in
// a frame whose traversal dropped nodes: which items a full queue drops hangs on the order
// threads ran in, while whether the first full pass dropped any does not. Distant slots take
// their model's merged cut.
[shader("compute")]
[numthreads(64, 1, 1)]
void assign(uint3 id: SV_DispatchThreadID)
{
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    SlotCutGpu c = cut.slots[slot];
    InstanceGpu inst = s.instances[slot];
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    if ((c.flags & CUT_DISTANT) != 0)
    {
        cut.slots[slot].rt_cut = cut.model_cut[inst.model];
        InterlockedAdd(cut.counters[CUT_MERGED], 1);
        return;
    }
    if ((c.flags & CUT_TRAVERSED) == 0)
        return;
    InterlockedAdd(cut.counters[CUT_TRAVERSED_SLOTS], 1);
    if (cut.counters[CUT_NODES_DROPPED] != 0)
    {
        fall_back(s, cut, slot, CUT_LOST);
        return;
    }
    if (c.rt_count == 0)
    {
        fall_back(s, cut, slot, CUT_EMPTY);
        return;
    }
    if (hidden_sections(inst) == 0)
    {
        uint request = mesh.fine_cuts;
        for (uint k = 0; k < mesh.rt_cut_count; k++)
        {
            RtCutGpu r = mesh.rt_cuts[k];
            if (r.clusters == c.rt_count && all(r.hash == c.rt_hash))
            {
                if (r.blas == 0)
                {
                    request = k;
                    continue;
                }
                touch_cut(cut, mesh, k);
                cut.slots[slot].rt_cut = k;
                cut.slots[slot].flags = c.flags & ~CUT_TRAVERSED;
                InterlockedAdd(cut.counters[CUT_CACHED], 1);
                return;
            }
        }
        // Several thresholds can name the same clusters. Ask once, only if none
        // are built, and keep tracing the gathered list until the shared BLAS lands.
        if (request < mesh.fine_cuts)
        {
            float have = projected_cut(mesh.rt_cuts, mesh.fine_cuts, c.rt_scale, c.rt_detail);
            report(cut, mesh.node_pages + mesh.node_page_count + request, true, have);
        }
    }
    InterlockedAdd(cut.counters[CUT_KEYS], 1);
}

// Each slot whose cut is in the table takes the entry of its cut's digest, the first taking it
// and writing its cut there. While the table holds twice the slots that ask, each finds an
// entry; otherwise no cut is shared this frame, so that which are does not hang on the order
// slots came in.
[shader("compute")]
[numthreads(64, 1, 1)]
void insert(uint3 id: SV_DispatchThreadID)
{
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    SlotCutGpu c = cut.slots[slot];
    if ((c.flags & CUT_TRAVERSED) == 0 || 2 * cut.counters[CUT_KEYS] > cut.key_mask + 1)
        return;
    uint key = key_mesh(c, s.models[s.instances[slot].model].mesh);
    uint d = key_digest(c, key);
    uint b = d & cut.key_mask;
    for (uint i = 0; i <= cut.key_mask; i++)
    {
        uint prev;
        InterlockedCompareExchange(cut.keys[b].digest, 0, d, prev);
        if (prev == 0)
        {
            cut.keys[b].hash = c.rt_hash;
            cut.keys[b].count = c.rt_count;
            cut.keys[b].mesh = key;
            cut.keys[b].owner = slot;
        }
        if (prev == 0 || prev == d)
        {
            cut.slots[slot].rt_key = b;
            return;
        }
        b = (b + 1) & cut.key_mask;
    }
}

// A slot whose cut is its entry's lowers the entry's rank to its distance and its owner to
// itself, so the cut's first slot owns it whichever took the entry; one of another cut with
// the same digest marks the entry, which then serves no slot.
[shader("compute")]
[numthreads(64, 1, 1)]
void rank(uint3 id: SV_DispatchThreadID)
{
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    SlotCutGpu c = cut.slots[slot];
    if ((c.flags & CUT_TRAVERSED) == 0 || c.rt_key == NO_KEY)
        return;
    uint key = key_mesh(c, s.models[s.instances[slot].model].mesh);
    CutKey k = cut.keys[c.rt_key];
    if (k.count == c.rt_count && k.mesh == key && all(k.hash == c.rt_hash))
    {
        InterlockedMin(cut.keys[c.rt_key].rank, asuint(c.rt_distance));
        InterlockedMin(cut.keys[c.rt_key].owner, slot);
    }
    else
        InterlockedOr(cut.keys[c.rt_key].collided, 1);
}

// Price only distinct, uncached builds. An equal cut also used by an
// ineligible copy must keep its old owner and geometry.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure(uint3 id: SV_DispatchThreadID)
{
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    SlotCutGpu c = cut.slots[slot];
    if ((c.flags & CUT_TRAVERSED) == 0)
        return;
    InstanceGpu inst = s.instances[slot];
    uint index = s.models[inst.model].mesh;
    ResidentCut* r = cut.resident + index;
    MeshGpu* mesh = s.meshes + index;
    // The flat group table spans both stages on meshes with a merged stage.
    if (mesh.edit != nullptr || mesh.animated_parts != 0 || mesh_has_merged_stage(mesh)
        || inst.debug_lod != 0 || hidden_sections(inst) != 0)
    {
        InterlockedOr(r.excluded, 1);
        return;
    }
    if (c.rt_key != NO_KEY && cut.keys[c.rt_key].collided == 0 && cut.keys[c.rt_key].owner != slot)
        return;
    InterlockedAdd(r.jobs, 1);
    uint before;
    InterlockedAdd(r.work, c.rt_count, before);
    if (before + c.rt_count < before)
        InterlockedMax(r.work, 0xffffffffu);
    InterlockedMin(r.owner, slot);
    InterlockedMin(r.rank, c.rt_key != NO_KEY && cut.keys[c.rt_key].collided == 0
        ? cut.keys[c.rt_key].rank : asuint(c.rt_distance));
}

// The group's page can be resident only with the node pages leading to
// it. Count and fill the same cut directly, without touching streaming age.
[shader("compute")]
[numthreads(64, 1, 1)]
void resident_groups(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    uint index = grid_index(group);
    if (index >= root.models)
        return;
    CutGpu* cut = root.cut;
    ResidentCut* r = cut.resident + index;
    if (r.jobs <= 1 || r.excluded != 0)
        return;
    uint slot = r.owner;
    if (filling() && ((cut.slots[slot].flags & CUT_RESIDENT) == 0 || cut.slots[slot].rt_cut != RT_CUT_BUILT))
        return;
    SceneRoot* s = root.scene;
    MeshGpu* mesh = s.meshes + index;
    uint count = 0;
    uint2 hash = 0;
    for (uint i = thread; i < mesh.group_count; i += 64)
    {
        Group g = ((Group*)mesh.groups)[i];
        uint8_t* data = (uint8_t*)mesh_page(s, mesh, g.page);
        if (data == nullptr)
            continue;
        for (uint k = 0; k < g.cluster_count; k++)
        {
            uint local = g.first_cluster + k;
            Cluster cl = load_cluster(data, local);
            if (g.depth > 0 && !finer_absent(mesh, cl))
                continue;
            uint mesh_cluster = mesh.page_clusters[g.page] + local;
            if (filling())
                fill_cluster(s, cut, slot, mesh_cluster, mesh_page_base(s, mesh, g.page) + local, cl.section, cl.self_error);
            else
            {
                count++;
                hash += cluster_hash(mesh_cluster);
            }
        }
    }
    if (count != 0)
    {
        InterlockedAdd(r.clusters, count);
        atomic_add_at(r.hash, 0, hash.x);
        atomic_add_at(r.hash, 1, hash.y);
    }
}

// The first slot of a cut's entry owns the cut, as does a slot whose cut has none: it counts
// the cut's CLAS and BLAS builds into the bucket of its key's first digit, the distance bucket
// of the cut's nearest slot.
[shader("compute")]
[numthreads(64, 1, 1)]
void own(uint3 id: SV_DispatchThreadID)
{
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    SlotCutGpu c = cut.slots[slot];
    if ((c.flags & CUT_TRAVERSED) == 0)
        return;
    if (c.rt_key != NO_KEY && cut.keys[c.rt_key].collided != 0)
    {
        c.rt_key = NO_KEY;
        cut.slots[slot].rt_key = NO_KEY;
    }
    uint owner = c.rt_key != NO_KEY ? cut.keys[c.rt_key].owner : slot;
    if (merge_resident != 0)
    {
        ResidentCut r = cut.resident[s.models[s.instances[slot].model].mesh];
        if (r.excluded == 0 && r.jobs > 1 && r.clusters <= min(r.work, cut.clas_capacity))
        {
            owner = r.owner;
            c.rt_key = NO_KEY;
            c.rt_distance = asfloat(r.rank);
            c.rt_count = r.clusters;
            c.rt_hash = r.hash;
            c.flags |= CUT_RESIDENT;
            cut.slots[slot] = c;
        }
    }
    if (owner != slot)
    {
        cut.slots[slot].owner = owner;
        return;
    }
    uint jobs = cut_jobs(s, slot, c);
    cut.slots[slot].flags = c.flags | CUT_OWNER;
    uint b = cut_rank(cut, c) >> ADMIT_SHIFT;
    admit_add(cut, 4 * b, c.rt_count);
    admit_add(cut, 4 * b + 2, jobs);
}

groupshared uint64_t g_clas[SELECT_THREADS];
groupshared uint64_t g_jobs[SELECT_THREADS];
groupshared uint g_first;

// One group, for digit `root.pass` of the keys. Thread t sums `SELECT_SPAN` buckets, thread 0
// the first, on top of what the cuts before the digit's buckets take; the thread whose buckets
// a running sum passes its capacity in finds the bucket the capacity runs out in, the earlier
// of the CLAS's and the builds'. It leaves what the cuts before that bucket take for the next
// digit, and the buckets empty for `refine`. With room for all, no bucket is found. The first
// digit's pass also leaves what all the cuts take in the counters, at most what they count.
//
// The passes of the digits after the first run by grids this kernel sizes. The first digit's
// pass leaves them empty, with stops that build nothing of a stop bucket, and each pass gives
// the next digit's theirs only where that digit has cuts to order: a bucket found, of more
// than the one build that is one cut, which is then the first without room.
[shader("compute")]
[numthreads(SELECT_THREADS, 1, 1)]
void select(uint3 id: SV_GroupThreadID)
{
    CutGpu* cut = root.cut;
    uint level = root.pass;
    uint t = id.x;
    uint first = SELECT_SPAN * t;
    uint64_t taken_clas = level > 0 ? admit_sum(cut, ADMIT_TAKEN) : 0;
    uint64_t taken_jobs = level > 0 ? admit_sum(cut, ADMIT_TAKEN + 2) : 0;
    uint64_t clas = 0;
    uint64_t jobs = 0;
    for (uint i = 0; i < SELECT_SPAN; i++)
    {
        clas += admit_sum(cut, 4 * (first + i));
        jobs += admit_sum(cut, 4 * (first + i) + 2);
    }
    g_clas[t] = clas;
    g_jobs[t] = jobs;
    if (t == 0)
        g_first = ADMIT_BUCKETS;
    if (t == 0 && level == 0)
    {
        for (uint k = 0; k < ADMIT_LEVELS - 1; k++)
            cut.admit[ADMIT_STOPS + k] = 0;
        for (uint k = ARGS_ADMIT; k < ARGS_TOTAL; k++)
            cut.args[k] = 0;
    }
    // Over device memory too: the stop's thread sizes grids this thread has emptied.
    AllMemoryBarrierWithGroupSync();
    for (uint d = 1; d < SELECT_THREADS; d *= 2)
    {
        uint64_t add_clas = t >= d ? g_clas[t - d] : 0;
        uint64_t add_jobs = t >= d ? g_jobs[t - d] : 0;
        GroupMemoryBarrierWithGroupSync();
        g_clas[t] += add_clas;
        g_jobs[t] += add_jobs;
        GroupMemoryBarrierWithGroupSync();
    }
    uint64_t above_clas = taken_clas + (t > 0 ? g_clas[t - 1] : 0);
    uint64_t above_jobs = taken_jobs + (t > 0 ? g_jobs[t - 1] : 0);
    bool clas_here = above_clas <= cut.clas_capacity && taken_clas + g_clas[t] > cut.clas_capacity;
    bool jobs_here = above_jobs <= cut.job_capacity && taken_jobs + g_jobs[t] > cut.job_capacity;
    if (clas_here || jobs_here)
    {
        uint64_t to_clas = above_clas;
        uint64_t to_jobs = above_jobs;
        for (uint i = 0; i < SELECT_SPAN; i++)
        {
            to_clas += admit_sum(cut, 4 * (first + i));
            to_jobs += admit_sum(cut, 4 * (first + i) + 2);
            if (to_clas > cut.clas_capacity || to_jobs > cut.job_capacity)
            {
                InterlockedMin(g_first, first + i);
                break;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint stop = g_first;
    for (uint i = 0; i < SELECT_SPAN; i++)
    {
        if (first + i == stop)
        {
            admit_store(cut, ADMIT_TAKEN, above_clas);
            admit_store(cut, ADMIT_TAKEN + 2, above_jobs);
            if (level + 1 < admit_levels() && admit_sum(cut, 4 * (first + i) + 2) != 1)
            {
                uint* grids = cut.args + ARGS_ADMIT + 6 * level;
                write_grid(grids, (cut.counters[CUT_LISTED] + 63) / 64);
                for (uint k = 3; k < 6; k++)
                    grids[k] = 1;
            }
        }
        above_clas += admit_sum(cut, 4 * (first + i));
        above_jobs += admit_sum(cut, 4 * (first + i) + 2);
        admit_store(cut, 4 * (first + i), 0);
        admit_store(cut, 4 * (first + i) + 2, 0);
    }
    if (t == 0 && level == 0)
    {
        cut.counters[CUT_ADMITTED] = stop;
        cut.counters[CUT_CLAS_WANTED] = uint(min(g_clas[SELECT_THREADS - 1], uint64_t(0xffffffffu)));
        cut.counters[CUT_JOBS_WANTED] = uint(min(g_jobs[SELECT_THREADS - 1], uint64_t(0xffffffffu)));
    }
    if (t == 0 && level > 0)
        cut.admit[ADMIT_STOPS + level - 1] = stop;
}

// For digit `root.pass` of the keys, past the first: the owners in the bucket the capacity ran
// out in at every digit before count their cuts' CLAS and BLAS builds into the digit's
// buckets.
[shader("compute")]
[numthreads(64, 1, 1)]
void refine(uint3 id: SV_DispatchThreadID)
{
    CutGpu* cut = root.cut;
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    SlotCutGpu c = cut.slots[slot];
    if ((c.flags & CUT_OWNER) == 0)
        return;
    uint64_t key = admit_key(cut_rank(cut, c), slot);
    for (uint i = 0; i < root.pass; i++)
    {
        if (admit_digit(key, i) != admit_stop(cut, i))
            return;
    }
    uint b = admit_digit(key, root.pass);
    admit_add(cut, 4 * b, c.rt_count);
    admit_add(cut, 4 * b + 2, cut_jobs(root.scene, slot, c));
}

// Whether the admission builds the cut of `key`: it comes before the first cut the capacity
// does not hold, the one in the bucket the capacity ran out in at every digit.
bool admit_builds(CutGpu* cut, uint64_t key)
{
    uint levels = admit_levels();
    for (uint i = 0; i < levels; i++)
    {
        uint digit = admit_digit(key, i);
        uint stop = admit_stop(cut, i);
        if (digit != stop)
            return digit < stop;
    }
    return false;
}

// Owners of the admitted cuts take their CLAS ranges and build jobs, or for a cut built by
// part its lists, whose jobs `place_lists` hands out; the others trace their cached cuts. The
// admission keeps both within capacity.
[shader("compute")]
[numthreads(64, 1, 1)]
void admit(uint3 id: SV_DispatchThreadID)
{
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    SlotCutGpu c = cut.slots[slot];
    if ((c.flags & CUT_OWNER) == 0)
        return;
    if (!admit_builds(cut, admit_key(cut_rank(cut, c), slot)))
    {
        fall_back(s, cut, slot, CUT_FALLBACK);
        return;
    }
    uint first;
    InterlockedAdd(cut.counters[CUT_CLAS], c.rt_count, first);
    c.rt_first = first;
    c.rt_fill = 0;
    c.rt_cut = RT_CUT_BUILT;
    if ((c.flags & CUT_PARTS) != 0)
    {
        uint n = 2 + s.meshes[s.models[s.instances[slot].model].mesh].animated_parts;
        uint lists;
        InterlockedAdd(cut.counters[CUT_PART_LISTS], n, lists);
        for (uint i = 0; i < n; i++)
            cut.part_lists[lists + i] = PartListGpu();
        c.rt_parts = lists;
        cut.slots[slot] = c;
        return;
    }
    uint job;
    InterlockedAdd(cut.counters[CUT_JOBS], 1, job);
    BlasJob j;
    j.first = first;
    j.count = c.rt_count;
    cut.jobs[job] = j;
    c.rt_job = job;
    cut.slots[slot] = c;
}

// Slots sharing another's cut trace its BLAS, or their cached cut when it builds none.
[shader("compute")]
[numthreads(64, 1, 1)]
void link(uint3 id: SV_DispatchThreadID)
{
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    CutGpu* cut = root.cut;
    SlotCutGpu c = cut.slots[slot];
    if ((c.flags & (CUT_TRAVERSED | CUT_OWNER)) != CUT_TRAVERSED)
        return;
    SlotCutGpu o = cut.slots[c.owner];
    if ((o.flags & CUT_OWNER) == 0)
    {
        fall_back(root.scene, cut, slot, CUT_FALLBACK);
        return;
    }
    cut.slots[slot].rt_cut = RT_CUT_BUILT;
    cut.slots[slot].rt_job = o.rt_job;
    cut.slots[slot].rt_parts = o.rt_parts;
    InterlockedAdd(cut.counters[CUT_SHARED], 1);
}

// Whether a slot of record `inst` tracing a cut built this frame lists its emissive and
// caster clusters.
bool gathers_emissive(InstanceGpu inst, MeshGpu* mesh)
{
    return inst.first_emissive != NO_EMISSIVE && mesh.edit == nullptr && (mesh.emissive.count != 0 || mesh.casters.count != 0);
}

// With TRAVERSE_FILL: pushes the ray-tracing roots of each slot whose cut is built this frame
// and that writes its clusters, an owner its entries and any such slot its gathered emissive
// lists, of the stage `init` took for it. An edit of discrete levels writes its held clusters
// here.
[shader("compute")]
[numthreads(64, 1, 1)]
void fill_roots(uint3 id: SV_DispatchThreadID)
{
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    SlotCutGpu c = cut.slots[slot];
    if (c.rt_cut != RT_CUT_BUILT)
        return;
    InstanceGpu inst = step_record(s, s.instances[slot], chain_near(s.slot_state[slot]));
    ModelGpu* model = s.models + inst.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    if ((c.flags & CUT_OWNER) == 0 && !gathers_emissive(s.instances[slot], mesh))
        return;
    if (merge_resident != 0 && (c.flags & CUT_RESIDENT) != 0)
    {
        // The owner filled its entries and lights in resident_groups.
        if ((c.flags & CUT_OWNER) == 0)
        {
            uint first = cut.slots[c.owner].rt_first;
            for (uint i = 0; i < c.rt_count; i++)
            {
                uint cluster = cut.entries[first + i].z;
                ClusterRef source = s.clusters[cluster];
                gather_emissive(s, inst, mesh, cluster, load_cluster(source.page, source.local).section);
            }
        }
        return;
    }
    if (mesh.level_count > 0)
    {
        edit_clusters(s, cut, slot, mesh, inst);
        return;
    }
    push_roots(cut, slot, mesh, (c.flags & CUT_STAGE_MERGED) != 0);
}

// Which of a CUT_PARTS slot's lists the cluster of cluster id `id` goes to: 0 the body, else
// 1 + its animated part. An edit's placed element cluster goes with its element's part.
uint part_list(SceneRoot* s, MeshGpu* mesh, uint id)
{
    if (may2(MAY2_ELEMENTS) && mesh.element_count != 0 && mesh.edit != nullptr)
    {
        uint e = placed_element(mesh, id);
        if (e != NO_ELEMENT)
        {
            uint part = mesh_element(s, mesh, e).part;
            return part != ELEMENT_BODY && part >= mesh.first_animated ? 1 + part - mesh.first_animated : 0;
        }
    }
    ClusterRef r = s.clusters[id];
    Cluster cl = load_cluster(r.page, r.local);
    bool animated = (cl.flags & CLUSTER_ANIMATED_PART) != 0 && cl.part >= mesh.first_animated;
    return animated ? 1 + cl.part - mesh.first_animated : 0;
}

// One thread per entry of the cuts built this frame: counts a CUT_PARTS cut's cluster in its
// list.
[shader("compute")]
[numthreads(64, 1, 1)]
void split(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    uint i = grid_index(group) * 64 + thread;
    if (i >= cut.counters[CUT_CLAS])
        return;
    uint3 e = cut.entries[i];
    SlotCutGpu c = cut.slots[e.x];
    if ((c.flags & CUT_PARTS) == 0)
        return;
    MeshGpu* mesh = s.meshes + s.models[s.instances[e.x].model].mesh;
    InterlockedAdd(cut.part_lists[c.rt_parts + part_list(s, mesh, e.z)].count, 1);
}

// One thread per slot: a CUT_PARTS owner's lists take their CLAS ranges and their jobs, of
// which the admission kept one per list. The last list, the whole cut at rest, spans the others,
// which lie one after another.
[shader("compute")]
[numthreads(64, 1, 1)]
void place_lists(uint3 id: SV_DispatchThreadID)
{
    uint slot;
    if (!listed_slot(grid_thread(id), slot))
        return;
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    SlotCutGpu c = cut.slots[slot];
    if ((c.flags & (CUT_OWNER | CUT_PARTS)) != (CUT_OWNER | CUT_PARTS))
        return;
    uint n = 1 + s.meshes[s.models[s.instances[slot].model].mesh].animated_parts;
    uint wanted = 0;
    uint total = 0;
    for (uint i = 0; i < n; i++)
    {
        uint count = cut.part_lists[c.rt_parts + i].count;
        wanted += count > 0 ? 1 : 0;
        total += count;
    }
    cut.part_lists[c.rt_parts + n].count = total;
    wanted += total > 0 ? 1 : 0;
    uint job;
    InterlockedAdd(cut.counters[CUT_JOBS], wanted, job);
    uint at = c.rt_first;
    for (uint i = 0; i <= n; i++)
    {
        PartListGpu* l = cut.part_lists + c.rt_parts + i;
        uint count = l.count;
        l.first = i < n ? at : c.rt_first;
        at += i < n ? count : 0;
        if (count == 0)
            continue;
        l.job = job;
        BlasJob j;
        j.first = l.first;
        j.count = count;
        cut.jobs[job++] = j;
    }
}

// Sizes `gather`, the sort and `jobs` to the frame's CLAS and builds.
[shader("compute")]
[numthreads(1, 1, 1)]
void prepare(uint3 id: SV_DispatchThreadID)
{
    CutGpu* cut = root.cut;
    uint jobs = cut.counters[CUT_JOBS];
    cut.counters[CUT_BUILDS] = jobs;
    write_grid(cut.args + ARGS_GATHER, (cut.counters[CUT_CLAS] + 63) / 64);
    write_grid(cut.args + ARGS_JOBS, (jobs + 63) / 64);
    write_sort_grids(cut.args + ARGS_SORT, cut.counters[CUT_CLAS]);
}

// Adds the cluster of cluster id `id` of a slot tracing a cut built this frame to the gathered
// list of entry `entry` of its copy, which has `entries` from `first`.
void gather_into(SceneRoot* s, uint first, uint entries, uint entry, uint id)
{
    if (entry >= entries)
        return;
    uint at;
    InterlockedAdd(s.emissive[first + entry].gathered, 1, at);
    if (at < GATHERED_CLUSTERS)
        gathered_list(s.emissive_lists, first + entry)[at] = id;
}

// Adds the cluster of cluster id `id`, of section `section`, of a slot of record `inst` tracing
// a cut built this frame to the gathered lists of its section's emissive entry and caster
// entry, where it has them.
void gather_emissive(SceneRoot* s, InstanceGpu inst, MeshGpu* mesh, uint id, uint section)
{
    if (!gathers_emissive(inst, mesh))
        return;
    if (mesh.emissive.count != 0)
        gather_into(s, inst.first_emissive, inst.emissive_count, mesh.emissive.ranks[section], id);
    if (mesh.casters.count != 0)
    {
        uint rank = mesh.casters.ranks[section];
        if (rank != NO_RANK)
            gather_into(s, inst.first_emissive, inst.emissive_count, mesh.emissive.count + rank, id);
    }
}

// One thread per entry of the cuts built this frame: lists it at a place of its cut's BLAS, or of
// its part's.
[shader("compute")]
[numthreads(64, 1, 1)]
void gather(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    CutGpu* cut = root.cut;
    uint i = grid_index(group) * 64 + thread;
    if (i >= cut.counters[CUT_CLAS])
        return;
    uint3 e = cut.entries[i];
    SlotCutGpu c = cut.slots[e.x];
    uint first = c.rt_first;
    uint at = i;
    if ((c.flags & CUT_PARTS) != 0)
    {
        MeshGpu* mesh = s.meshes + s.models[s.instances[e.x].model].mesh;
        PartListGpu* l = cut.part_lists + c.rt_parts + part_list(s, mesh, e.z);
        uint k;
        InterlockedAdd(l.fill, 1, k);
        first = l.first;
        at = first + k;
    }
    cut.order[0][at] = uint3(first, e.yz);
}

// One thread per CLAS of the BLAS built this frame: its address. Every BLAS has the places from its
// first on, so an entry's place in the sorted list is its place in `CutGpu.clas`.
[shader("compute")]
[numthreads(64, 1, 1)]
void list_clas(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    CutGpu* cut = root.cut;
    uint i = grid_index(group) * 64 + thread;
    uint n = cut.counters[CUT_CLAS];
    if (i < n)
        cut.clas[i] = root.scene.clusters[sorted_list(cut.order, n)[i].z].clas;
}

// One thread per BLAS built this frame: its cluster BLAS record.
[shader("compute")]
[numthreads(64, 1, 1)]
void jobs(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    CutGpu* cut = root.cut;
    uint i = grid_index(group) * 64 + thread;
    if (i >= cut.counters[CUT_BUILDS])
        return;
    BlasJob j = cut.jobs[i];
    ClusterBlas b;
    b.clas_addresses = (uint64_t)(cut.clas + j.first);
    b.clas_count = j.count;
    b.pad = 0;
    store((uint64_t)cut.records, i, b);
}
