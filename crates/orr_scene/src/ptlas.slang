// A scene's PTLAS work for one frame. `clear` resets the frame's marks and `recycle` returns
// the part runs released last frame to the free lists; `want` decides each slot's operation
// (a write, a null write, a BLAS update, taking, rewriting or releasing a part run, or
// nothing) from its record, its transform, its pose, its distance from the nearest focus, the cut
// the traversal gave it and what its PTLAS instances hold, and charges it to the distance
// bucket of its partition; `cutoff` and `admit` spend the frame's budget of rebuilt
// instances bucket by bucket from the foci outward, mandatory work first; `emit` writes the
// admitted records and ages the rest; `translate` writes partition translations and
// `commands` the build's one command per record type. `producer_want` and `producer_emit`
// do the same for producer entries: an entry's instance at `producer_base + id`, in the
// global partition, is rewritten as mandatory work every frame it builds, moves or the
// render origin moves, and null-written when it has nothing to trace. `proxy_write` writes
// the instances of the medium proxies set or cleared since the last build, and of every set
// one when the render origin moves, at `proxy_base + id` in the global partition, as
// mandatory work.
//
// A traced copy inside its animation range whose cut has animated part clusters holds a
// run of part instances, one per animated part: its body instance traces the cut's body
// BLAS and each part instance the part's BLAS posed by `pose[part]`, rewritten (mandatory
// work) every frame the pose or the copy changes. Other copies trace the rest-pose BLAS of
// the cut. Copies with animated parts stay in their cell partition. Runs come from free
// lists per run class (2^c part instances), filled from a bump pointer; a run released in
// a frame is reused from the next.
//
// A slot tracing a cluster BLAS built this frame (RT_CUT_BUILT) holds memory the next
// frame's builds reuse, so every operation on it is mandatory and it takes an update every
// frame it keeps one. A posed copy of an edit builds its body and part BLAS that way
// (CUT_PARTS); without a run it traces its body alone.
//
// A slot's instance traces its copy's nearer chain step. While the copy fades between two
// steps, a part instance of its own (a run of one, named in `part_slots` with COPY_FAR)
// traces the farther step's cached cut, and both are written non-opaque so hits test the
// fade. Chain work is mandatory, a chain replacing a step's model included, so ray tracing
// changes step and model in the frame the raster does.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.trace;
import orr_gpu.rtas;
import orr_scene.hit;
import orr_scene.runs;
import orr_scene.lights;
import orr_scene.producer;

static const uint PARTITION_NONE = 0xffffffff;
static const uint DISTANCE_BUCKETS = 64;
// Frames without a transform change after which a mover returns to its cell partition.
static const uint MOVER_FRAMES = 30;

// `PtlasGpu.counters`. Those from COUNTERS_CLEARED on persist across frames.
static const uint COUNTER_WRITES = 0;
static const uint COUNTER_UPDATES = 1;
static const uint COUNTER_TRANSLATES = 2;
static const uint COUNTER_MANDATORY = 3;   // rebuilt instances of mandatory work
static const uint COUNTER_REBUILT = 4;     // rebuilt instances admitted, mandatory included
static const uint COUNTER_DEFERRED = 5;    // operations left for a later frame
static const uint COUNTER_MAX_AGE = 6;     // frames the oldest deferred operation has waited
static const uint COUNTER_DROPPED = 7;     // records past their array's capacity
static const uint COUNTER_CUTOFF = 8;      // the first bucket not admitted whole
static const uint COUNTER_REMAINING = 9;   // budget left for the cutoff bucket
static const uint COUNTER_CLAIMED = 10;    // budget the cutoff bucket has claimed
static const uint COUNTER_BELOW = 11;      // budget the buckets before the cutoff took
static const uint COUNTER_GLOBAL_CLAIMS = 12;
static const uint COUNTER_PARTS_REFUSED = 13; // part runs not taken: no room left
static const uint COUNTERS_CLEARED = 14;
static const uint COUNTER_GLOBAL = 14;     // copies in the global partition
static const uint COUNTER_PARTS = 15;      // part instances in held runs
static const uint COUNTER_PRODUCERS = 16;  // producer instances, all in the global partition
static const uint COUNTERS = 17;

// `PtlasRoot.flags`.
static const uint PTLAS_REBASE = 1;        // the render origin moved: mandatory work only
static const uint PTLAS_FIRST = 2;         // the first build: the persistent state starts at 0
// A new PTLAS of a larger layout replaces the last: every instance is written anew, as
// mandatory work, into the new instance indices; the part pool and its counter carry over.
static const uint PTLAS_REBUILD = 4;

// `PtlasGpu.part_state`.
static const uint PART_BUMP = 0;           // part instances handed out from the pool
static const uint PART_RELEASED = 1;       // runs in `part_released`
static const uint PART_TOPS = 2;           // one free-list size per run class
static const uint PART_CLASSES = 17;       // runs of 1 to 65,536 part instances, a mesh's most
static const uint PART_STATE = PART_TOPS + PART_CLASSES;

// `partition_state` bits.
static const uint PS_TOUCHED = 1;
static const uint PS_MANDATORY = 2;
static const uint PS_ADMITTED = 4;

// `PendingGpu.op`.
static const uint OP_NONE = 0;
static const uint OP_WRITE = 1;
static const uint OP_UPDATE = 2;
static const uint OP_NULL = 4;             // with OP_WRITE: disables the instance
static const uint OP_MANDATORY = 8;
static const uint OP_TAKE = 16;            // take a part run and write its parts
static const uint OP_RELEASE = 32;         // null-write the held part run and release it
static const uint OP_POSE = 64;            // rewrite the held part run
static const uint OP_PARTS = OP_TAKE | OP_RELEASE | OP_POSE;
static const uint OP_FAR_TAKE = 128;       // take a far instance and write it
static const uint OP_FAR_WRITE = 256;      // rewrite the held far instance
static const uint OP_FAR_RELEASE = 512;    // null-write the held far instance and release it
static const uint OP_FAR = OP_FAR_TAKE | OP_FAR_WRITE | OP_FAR_RELEASE;
static const uint OP_INTERIOR = 1024;      // the slot holds MASK_INTERIOR instances: their box goes into the scene's
static const uint OP_SEEN = 2048;          // with OP_POSE: only the pose moved, so part instances the views missed keep theirs

// A cell partition: the world cell its transforms are relative to and the instances it holds.
struct PartitionGpu
{
    int3 cell;
    uint count;
}

// A partition translation to write this frame.
struct TranslateJob
{
    float3 translation;
    uint partition;
}

// One slot's operation this frame.
struct PendingGpu
{
    uint op;               // OP_*
    uint partition;        // the partition written or updated; partition_count: global
    uint64_t blas;         // the body BLAS with a part run, else the rest-pose BLAS
    uint64_t rest;         // the rest-pose BLAS
    uint2 key;
    uint cut;
    uint far_cut;          // the cut of the far instance
}

struct PtlasGpu
{
    PartitionGpu* partitions;
    PendingGpu* pending;   // per slot
    uint* partition_state; // per partition, then the global partition
    uint* buckets;         // DISTANCE_BUCKETS costs in rebuilt instances
    uint* counters;        // COUNTER_*
    uint8_t* writes;
    uint8_t* updates;
    uint8_t* translates;
    uint8_t* commands;
    uint* command_count;
    uint* part_state;      // PART_*
    uint* part_free;       // per run class c, from part_stack(c): part_capacity >> c free run starts
    uint* part_released;   // runs released this frame: first part instance | class << 24
    uint partition_count;
    uint write_capacity;
    uint update_capacity;
    uint global_capacity;  // copies the global partition takes
}

struct PtlasRoot
{
    SceneRoot* scene;
    PtlasGpu* ptlas;
    uint slots;            // slots to walk
    uint budget;           // rebuilt instances beyond mandatory work
    uint flags;            // PTLAS_*
    uint proxies;          // medium and light proxies set
    TranslateJob* translate_jobs;
    uint translate_count;
    uint proxy_job_count;
    uint* proxy_jobs;      // medium proxies whose instance this frame writes, and LIGHT_JOB | LightId
    uint* slot_partition;  // per slot: its cell partition, or PARTITION_NONE
    uint64_t proxy_blas;   // the BLAS every medium and light proxy traces
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(PtlasRoot);

uint global_partition()
{
    return root.ptlas.partition_count;
}

uint partition_cost(uint p)
{
    PtlasGpu* t = root.ptlas;
    return p < t.partition_count ? t.partitions[p].count : max(t.counters[COUNTER_GLOBAL] + t.counters[COUNTER_PRODUCERS] + root.proxies, 1u);
}

// Integer cell distance of a partition from the nearest focus.
uint partition_bucket(uint p)
{
    PtlasGpu* t = root.ptlas;
    SceneRoot* s = root.scene;
    if (p >= t.partition_count || s.focus_count == 0)
        return 0;
    int3 cell = t.partitions[p].cell;
    uint nearest = DISTANCE_BUCKETS - 1;
    for (uint k = 0; k < s.focus_count; k++)
        nearest = min(nearest, uint(max_component(abs(cell - s.foci[k].cell.xyz))));
    return nearest;
}

// The rays a copy of `mesh` with instance flags `flags` meets, from the sections it shows, as
// `PartGpu.sections`.
uint section_ray_mask(MeshGpu* mesh, uint shown, uint flags)
{
    uint mask = 0;
    if ((mesh.opaque_sections & shown) != 0)
        mask |= opaque_ray_mask(flags);
    if ((mesh.layer_sections & shown) != 0)
        mask |= MASK_DIELECTRIC;
    if ((mesh.dielectric_sections & shown) != 0)
        mask |= MASK_INTERIOR;
    return mask;
}

// What copy `inst` shows of its sections, bit per section below 32; only the first 16 hide.
uint shown_sections(InstanceGpu inst)
{
    return ~((inst.variant >> 16) & 0xffff);
}

uint mix(uint h, uint v)
{
    h ^= v;
    h *= 0x9e3779b1u;
    return h ^ (h >> 15);
}

// A hash of what a write puts in the PTLAS besides the BLAS: transform and the anchor it is
// relative to, model and shown sections, which set its mask.
uint2 instance_key(GroupGpu* g, InstanceGpu inst)
{
    float3x4 m = group_transform(g, inst.group_index);
    uint a = 0x811c9dc5u;
    uint b = 0x01000193u;
    for (uint k = 0; k < 3; k++)
    {
        a = mix(a, asuint(g.anchor_cell[k]));
        b = mix(b, asuint(g.anchor_offset[k]) + 0x632be5abu);
    }
    for (uint r = 0; r < 3; r++)
    {
        for (uint c = 0; c < 4; c++)
        {
            a = mix(a, asuint(m[r][c]));
            b = mix(b, asuint(m[r][c]) + 0x632be5abu);
        }
    }
    uint shown = shown_sections(inst);
    // The kinds of ray it meets are in its mask.
    a = mix(mix(a, inst.model), shown ^ ((inst.flags & INSTANCE_RAY_KINDS) << 24));
    b = mix(mix(b, inst.group), inst.model ^ (shown << 16));
    return uint2(a, b);
}

bool moved(GroupGpu* g, uint index)
{
    if (g.frame == 0 && g.previous == g.current)
        return false;
    float3x4 a = group_transform(g, index);
    float3x4 b = previous_group_transform(g, index);
    return any(a[0] != b[0]) || any(a[1] != b[1]) || any(a[2] != b[2]);
}

// The BLAS of list `list` of a CUT_PARTS slot built this frame; 0 when it holds no cluster.
uint64_t part_list_blas(SceneRoot* s, SlotCutGpu c, uint list)
{
    PartListGpu l = s.cut.part_lists[c.rt_parts + list];
    return l.count > 0 ? s.cut.job_blas[l.job] : 0;
}

// The rest-pose and body BLAS of `cut` for the copy's section mask; false when the mask
// names a set whose BLAS are not built.
bool cut_blas(SceneRoot* s, uint slot, MeshGpu* mesh, ModelGpu* model, InstanceGpu inst, uint cut, out uint64_t rest, out uint64_t body)
{
    if (cut == RT_CUT_BUILT)
    {
        SlotCutGpu c = s.cut.slots[slot];
        rest = (c.flags & CUT_PARTS) != 0 ? part_list_blas(s, c, 0) : s.cut.job_blas[c.rt_job];
        body = rest;
        return true;
    }
    RtCutGpu k = mesh.rt_cuts[cut];
    rest = k.blas;
    body = k.body;
    uint mask = (inst.variant >> 16) & ((1u << min(model.section_count, 16u)) - 1);
    if (mask == 0)
        return true;
    for (uint i = 0; i < mesh.mask_count; i++)
    {
        MaskGpu m = mesh.masks[i];
        if (m.mask == mask)
        {
            rest = m.blas[cut];
            body = m.blas[mesh.rt_cut_count + cut];
            return true;
        }
    }
    rest = 0;
    body = 0;
    return false;
}

// Whether any animated part's pose changed since the previous frame.
bool pose_moved(SceneRoot* s, InstanceGpu inst, MeshGpu* mesh)
{
    GroupGpu* g = s.groups + inst.pose_group;
    if (g.previous == g.current)
        return false;
    for (uint j = 0; j < mesh.animated_parts; j++)
    {
        float3x4 a;
        float3x4 b;
        bool shown = part_pose(s, inst, mesh, mesh.first_animated + j, false, a);
        if (shown != part_pose(s, inst, mesh, mesh.first_animated + j, true, b))
            return true;
        if (any(a[0] != b[0]) || any(a[1] != b[1]) || any(a[2] != b[2]))
            return true;
    }
    return false;
}

// Whether the views met part instance `j` of the run slot state `st` holds in at least
// COVERAGE_PIXELS pixels last frame, or the raster drew some of its copy, whose pixels name no part
// instance.
bool part_seen(SceneRoot* s, SlotStateGpu st, uint j)
{
    return (st.pixels & (PIXELS_DRAWN << 16)) != 0
        || (s.part_pixels[(st.part_run & PART_RUN_START) + j] >> 16) >= COVERAGE_PIXELS;
}

// Whether a held run of slot state `st` must follow its copy's pose: some part instance of it was
// seen (`part_seen`), as NVIDIA's forest sample writes only its instances the views met
// (`useVisibilityBasedUpdate`); always for copies of other chains, whose hits count nothing.
bool parts_seen(SceneRoot* s, SlotStateGpu st, ModelGpu* model)
{
    if ((model.chain_flags & CHAIN_PIXELS) == 0)
        return true;
    for (uint j = 0; j < st.part_count; j++)
    {
        if (part_seen(s, st, j))
            return true;
    }
    return false;
}

void charge_write(uint p, bool mandatory)
{
    PtlasGpu* t = root.ptlas;
    mandatory = mandatory || (root.flags & PTLAS_REBUILD) != 0;
    uint prev;
    InterlockedOr(t.partition_state[p], PS_TOUCHED | (mandatory ? PS_MANDATORY : 0), prev);
    if ((prev & PS_MANDATORY) != 0 || ((prev & PS_TOUCHED) != 0 && !mandatory))
        return;
    // One charged as optional before keeps that charge in its bucket too: counting it twice
    // only defers optional work.
    uint cost = partition_cost(p);
    if (mandatory)
        InterlockedAdd(t.counters[COUNTER_MANDATORY], cost);
    else
        InterlockedAdd(t.buckets[partition_bucket(p)], cost);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    bool first = (root.flags & PTLAS_FIRST) != 0;
    if (id.x <= t.partition_count)
        t.partition_state[id.x] = 0;
    if (id.x < DISTANCE_BUCKETS)
        t.buckets[id.x] = 0;
    if (id.x < (first ? COUNTERS : COUNTERS_CLEARED))
        t.counters[id.x] = 0;
    // A rebuild writes every global and producer instance anew; held part runs stay.
    if ((root.flags & PTLAS_REBUILD) != 0 && (id.x == COUNTER_GLOBAL || id.x == COUNTER_PRODUCERS))
        t.counters[id.x] = 0;
    if (first && id.x < PART_STATE)
        t.part_state[id.x] = 0;
    if (id.x < 6)
        root.scene.interior[id.x < 3 ? id.x : id.x + 1] = ordered(asfloat(id.x < 3 ? 0x7f800000u : 0xff800000u));
}

// Grows the scene's box of the instances that may show dielectric-class geometry (`interior`) by
// write `w` of an instance of `partition`, which lies relative to its cell, as the partition's
// translation places it, but in the global partition, which lies in render space: by its box
// there, grown by the rounding of its render-space coordinates.
void merge_interior(SceneRoot* s, PtlasGpu* t, PtlasWrite w, uint partition)
{
    if (w.blas == 0 || (w.mask & MASK_INTERIOR) == 0)
        return;
    float3 shift = float3(0.0);
    if (partition != global_partition())
        shift = float3((t.partitions[partition].cell - s.origin_cell.xyz) << uint(s.origin_cell.w));
    float3 lo = float3(w.aabb_min[0], w.aabb_min[1], w.aabb_min[2]) + shift;
    float3 hi = float3(w.aabb_max[0], w.aabb_max[1], w.aabb_max[2]) + shift;
    float pad = F32_PRECISION * max(max_component(abs(lo)), max_component(abs(hi)));
    for (uint c = 0; c < 3; c++)
    {
        InterlockedMin(s.interior[c], ordered(lo[c] - pad));
        InterlockedMax(s.interior[4 + c], ordered(hi[c] + pad));
    }
}

// Grows the scene's box of the instances that may show dielectric-class geometry by those slot
// `slot` holds: its instance, its parts and its far instance, as the writes that put them in
// the PTLAS made them. Their writes are mandatory (`want`), so this frame's tables give each
// instance as the PTLAS holds it.
void slot_interior(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st, uint slot)
{
    InstanceGpu base = s.instances[slot];
    if ((st.rt_flags & (RT_WRITTEN | RT_INTERIOR)) == (RT_WRITTEN | RT_INTERIOR))
    {
        InstanceGpu inst = traced_step_record(s, base, (st.rt_flags >> RT_STEP_SHIFT) & CHAIN_STEP_MASK);
        merge_interior(s, t, copy_write(s, t, slot, st.rt_partition, inst, st.rt_blas), st.rt_partition);
        if (st.part_count != 0)
            write_parts(s, t, st, slot, inst, st.rt_lod, st.rt_partition, false, true);
    }
    if ((st.rt_flags & RT_FAR_INTERIOR) != 0 && st.far_part != 0)
    {
        InstanceGpu far = traced_step_record(s, base, chain_far(*st));
        MeshGpu* mesh = s.meshes + s.models[far.model].mesh;
        uint64_t blas = mesh.rt_cuts[(st.rt_flags >> RT_FAR_CUT_SHIFT) & 0xff].blas;
        merge_interior(s, t, copy_write(s, t, s.part_base + st.far_part - 1, st.rt_partition, far, blas), st.rt_partition);
    }
}

// The class of a run of `n` part instances: runs of class c hold 2^c.
uint run_class(uint n)
{
    return n <= 1 ? 0 : firstbithigh(n - 1) + 1;
}


// The class of the run a posed copy of record `base` holds `n` parts in: that of its own model's
// animated parts, which the CPU counts for it, so a copy whose part level or step changes the
// parts it traces keeps its run.
uint copy_run_class(SceneRoot* s, InstanceGpu base, uint n)
{
    return run_class(max(n, s.meshes[s.models[base.model].mesh].animated_parts));
}

// The first entry of class `c`'s free list in `part_free`.
uint part_stack(uint c)
{
    uint at = 0;
    for (uint k = 0; k < c; k++)
        at += root.scene.part_capacity >> k;
    return at;
}

// One workgroup: puts the runs released last frame on their free lists.
[shader("compute")]
[numthreads(256, 1, 1)]
void recycle(uint t: SV_GroupThreadID)
{
    PtlasGpu* p = root.ptlas;
    if ((root.flags & PTLAS_FIRST) != 0)
        return;
    uint n = p.part_state[PART_RELEASED];
    for (uint i = t; i < n; i += 256)
    {
        uint e = p.part_released[i];
        uint c = e >> 24;
        uint at;
        InterlockedAdd(p.part_state[PART_TOPS + c], 1, at);
        p.part_free[part_stack(c) + at] = e & 0xffffff;
    }
    AllMemoryBarrierWithGroupSync();
    if (t == 0)
        p.part_state[PART_RELEASED] = 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void want(uint3 id: SV_DispatchThreadID)
{
    uint slot = id.x;
    if (slot >= root.slots)
        return;
    SceneRoot* s = root.scene;
    PtlasGpu* t = root.ptlas;
    InstanceGpu base = s.instances[slot];
    SlotStateGpu* st = s.slot_state + slot;
    // A rebuild's PTLAS holds none of what the slot wrote before.
    if ((root.flags & PTLAS_REBUILD) != 0)
    {
        st.rt_flags &= ~(RT_WRITTEN | RT_GLOBAL | RT_INTERIOR | RT_FAR_INTERIOR);
        st.rt_blas = 0;
    }
    uint near = chain_near(*st);
    bool fading = st.fade != 0;
    InstanceGpu inst = traced_step_record(s, base, near);
    bool seen = (st.rt_flags & RT_SEEN) != 0;
    bool written = (st.rt_flags & RT_WRITTEN) != 0;
    // A slot whose instances may show dielectric-class geometry writes them the frame it asks,
    // so the scene's box of those (`slot_interior`) holds them where the PTLAS does.
    bool interior = (st.rt_flags & (RT_INTERIOR | RT_FAR_INTERIOR)) != 0;
    // The instance holds another chain step, model or fade state than the copy shows: a
    // chain can replace a step's model, and a model past step 0 shows other materials,
    // sections and no pose.
    bool stepped = written && (((st.rt_flags >> RT_STEP_SHIFT) & CHAIN_STEP_MASK) != near || st.rt_model != inst.model);
    // A copy that shows another row of hit records (another material set) takes its contribution
    // now, so traces through the records never read another row's.
    bool rerun = written && st.rt_run != copy_run(s, inst);
    bool restep = stepped || (written && ((st.rt_flags & RT_FADING) != 0) != fading) || rerun;
    bool has_focus = s.focus_count != 0;

    PendingGpu op = PendingGpu();
    op.partition = st.rt_partition;
    op.cut = st.rt_lod;
    bool active = (inst.flags & INSTANCE_RAY) != 0;
    GroupGpu* g = s.groups + inst.group;
    ModelGpu* model = s.models + inst.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    Placement pl = Placement();
    // A skinned copy traces the BLAS its skinning built this frame, in the global partition;
    // its skinning decided the range.
    bool skinned = (inst.flags & INSTANCE_SKINNED) != 0;
    uint64_t skinned_blas = skinned && inst.pose_index < s.skinned_capacity ? s.skin_state[inst.pose_index].blas : 0;
    active = active && (st.rt_flags & RT_STOOD_IN) == 0 && focus_placement(s, g, inst.group_index, 0, pl);
    active = active && (skinned || mesh.rt_cut_count > 0);
    uint cell = !active ? PARTITION_NONE : skinned ? global_partition() : root.slot_partition[slot];
    active = active && cell != PARTITION_NONE;

    uint stable = 255;
    bool in_range = false;
    uint64_t body = 0;
    bool parted_built = false;
    if (active)
        stable = !seen ? 255 : moved(g, inst.group_index) ? 0 : min(uint(st.stable_frames) + 1, 255u);
    if (active && skinned)
    {
        in_range = skinned_blas != 0;
        // An update keeps the instance's explicit AABB, which only a bounded mesh's reach
        // covers in every pose; an unbounded one is rewritten with this frame's bounds.
        float3 lo, hi;
        if (!skinned_reach(s, inst, lo, hi))
            st.rt_key = uint2(0);
        op.cut = RT_CUT_BUILT;
        op.rest = skinned_blas;
        op.blas = skinned_blas;
        op.key = instance_key(g, inst);
    }
    else if (active)
    {
        float3 center = place(pl, 0.5 * (model.bounds_min + model.bounds_max));
        float radius = 0.5 * length(model.bounds_max - model.bounds_min) * pl.scale;
        float range = instance_rt_range(inst) * ((st.rt_flags & RT_IN_RANGE) != 0 ? RT_HYSTERESIS : 1.0);
        in_range = !has_focus || focus_distances(s, center, radius).x <= range;
        op.cut = s.cut.slots[slot].rt_cut;
        cut_blas(s, slot, mesh, model, inst, op.cut, op.rest, body);
        parted_built = op.cut == RT_CUT_BUILT && (s.cut.slots[slot].flags & CUT_PARTS) != 0;
        active = op.rest != 0 || parted_built;
        op.blas = op.rest;
        op.key = instance_key(g, inst);
    }
    st.stable_frames = uint8_t(stable);
    st.rt_flags = (st.rt_flags & ~RT_IN_RANGE) | RT_SEEN | (in_range ? RT_IN_RANGE : 0);

    // A traced copy inside its animation range holds a run while its cut has animated
    // part clusters and its section mask leaves some part shown. A body may be empty: all of
    // the copy is then on its parts, and the slot's own instance holds nothing.
    uint held = st.part_count;
    uint hidden = (inst.variant >> 16) & 0xffff;
    // What a BLAS built last frame holds is gone after this frame's builds.
    bool held_built = written && st.rt_lod == RT_CUT_BUILT;
    bool built = op.cut == RT_CUT_BUILT;
    bool posed = active && in_range && (st.rt_flags & RT_ANIMATED) != 0
        && (parted_built || (!built && mesh.rt_cuts[op.cut].parts != nullptr))
        && (mesh.animated_sections & ~hidden) != 0;
    uint size = posed ? run_size(mesh, *st, op.cut, hidden) : 0;
    // A held run of the class the copy takes keeps it as its size changes.
    bool reclass = held != 0 && posed && (st.part_run >> PART_RUN_CLASS_SHIFT) != copy_run_class(s, base, size);
    bool release = held != 0 && (!posed || reclass);
    bool take = posed && (held == 0 || release);

    // A copy the CPU took out of its cell partition, as a moved group's re-placement does,
    // leaves one that may be handed to another cell once this frame has completed.
    bool recelled = written && st.rt_partition < global_partition() && st.rt_partition != root.slot_partition[slot];

    if (!active || !in_range)
    {
        // A removed slot's instances go now: its slot may be handed out again. So does one
        // holding another chain step than the copy's, whose hits resolve through the copy's,
        // one whose contribution names another row's hit records, and one recelled.
        bool mandatory = inst.flags == 0 || held_built || stepped || rerun || st.far_part != 0 || interior || recelled;
        if (written)
            op.op = OP_WRITE | OP_NULL;
        if (release)
            op.op |= OP_RELEASE;
        if (st.far_part != 0)
            op.op |= OP_FAR_RELEASE;
        if (op.op != OP_NONE)
        {
            op.op |= mandatory ? OP_MANDATORY : 0;
            charge_write(op.partition, mandatory);
        }
        if (interior)
            op.op |= OP_INTERIOR;
        t.pending[slot] = op;
        return;
    }

    uint target = cell;
    bool parted = inst.pose_group != 0 && mesh.animated_parts > 0;
    bool in_global = written && (st.rt_flags & RT_GLOBAL) != 0;
    if (!skinned && !parted && seen && stable < MOVER_FRAMES)
    {
        uint claim = 0;
        if (!in_global)
            InterlockedAdd(t.counters[COUNTER_GLOBAL_CLAIMS], 1, claim);
        if (in_global || t.counters[COUNTER_GLOBAL] + claim < t.global_capacity)
            target = global_partition();
    }
    if (posed)
        op.blas = body;
    // Global instances are in render space, so a rebase rewrites every one of them now.
    bool rebased = (root.flags & PTLAS_REBASE) != 0;
    // An update cannot take an instance to or from an empty body.
    bool body_held = parted_built ? op.blas != 0 && st.rt_blas != 0
                                  : (op.blas != 0) == (st.rt_blas != 0);
    bool placed = written && !restep && st.rt_partition == target && all(st.rt_key == op.key) && body_held;
    bool update = false;
    if (!placed || (target == global_partition() && rebased))
    {
        bool mandatory = (in_global && target == global_partition() && rebased) || held_built || restep || interior || recelled;
        op.op = OP_WRITE | (mandatory ? OP_MANDATORY : 0);
        charge_write(target, mandatory);
        // The write takes the instance out of the partition it leaves.
        if (written && st.rt_partition != target)
            charge_write(st.rt_partition, mandatory);
    }
    else if (st.rt_blas != op.blas || built)
    {
        update = true;
    }

    // Part runs: taken and released as the budget admits them; a held run follows its copy every
    // frame, and its pose where the views met some of it (`parts_seen`).
    bool reshaped = op.op != OP_NONE || update || op.cut != st.rt_lod || held != size || (st.rt_flags & RT_RELEVEL) != 0;
    bool repose = posed && !take && (reshaped || (pose_moved(s, inst, mesh) && parts_seen(s, *st, model)));
    bool counted = (model.chain_flags & CHAIN_PIXELS) != 0;
    op.op |= (take ? OP_TAKE : 0) | (release ? OP_RELEASE : 0) | (repose ? OP_POSE : 0) | (repose && !reshaped && counted ? OP_SEEN : 0);
    bool parts_mandatory = repose || (take && built) || (interior && (take || release));
    if (parts_mandatory)
        op.op |= OP_MANDATORY;
    if ((op.op & OP_PARTS) != 0)
    {
        // The body's update lands in the partition the parts rebuild.
        charge_write(target, parts_mandatory);
    }
    else if (update)
    {
        // The same cut at a new address is a rebuilt BLAS: mandatory.
        bool mandatory = op.cut == st.rt_lod || held_built;
        op.op = OP_UPDATE | (mandatory ? OP_MANDATORY : 0);
        if (mandatory)
            InterlockedAdd(t.counters[COUNTER_MANDATORY], 1);
        else
            InterlockedAdd(t.buckets[partition_bucket(target)], 1);
    }

    // The far instance of a fading copy: taken when the fade starts, rewritten with the
    // slot's instance or a new cut, released when it ends.
    bool far = false;
    bool far_moved = false;
    if (fading)
    {
        InstanceGpu far_record = traced_step_record(s, base, chain_far(*st));
        uint far_model = far_record.model;
        MeshGpu* far_mesh = s.meshes + s.models[far_model].mesh;
        far = far_mesh.rt_cut_count > 0;
        op.far_cut = far ? s.cut.slots[slot].far_cut : 0;
        // A fade can turn to another far step, or its chain replace the far step's model, or
        // the far step's row of hit records change, while the near one stays.
        far_moved = (op.op & OP_WRITE) != 0 || op.far_cut != ((st.rt_flags >> RT_FAR_CUT_SHIFT) & 0xff)
            || far_model != st.far_model || copy_run(s, far_record) != st.far_run || target != st.rt_partition;
    }
    bool far_held = st.far_part != 0;
    uint far_op = far && !far_held ? OP_FAR_TAKE : far && far_moved ? OP_FAR_WRITE : !far && far_held ? OP_FAR_RELEASE : 0;
    if (far_op != 0)
    {
        op.op |= far_op;
        charge_write(target, true);
        if (far_op == OP_FAR_RELEASE && st.rt_partition != target)
            charge_write(st.rt_partition, true);
    }
    op.partition = target;
    if (interior)
        op.op |= OP_INTERIOR;
    t.pending[slot] = op;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void cutoff(uint3 id: SV_DispatchThreadID)
{
    uint* c = root.ptlas.counters;
    uint* buckets = root.ptlas.buckets;
    uint mandatory = c[COUNTER_MANDATORY];
    bool rebased = (root.flags & PTLAS_REBASE) != 0;
    uint remaining = rebased || root.budget <= mandatory ? 0 : root.budget - mandatory;
    uint below = 0;
    uint cut = DISTANCE_BUCKETS;
    for (uint b = 0; b < DISTANCE_BUCKETS; b++)
    {
        if (buckets[b] > remaining)
        {
            cut = b;
            break;
        }
        remaining -= buckets[b];
        below += buckets[b];
    }
    c[COUNTER_CUTOFF] = cut;
    c[COUNTER_REMAINING] = remaining;
    c[COUNTER_BELOW] = below;
    c[COUNTER_REBUILT] = mandatory + below;
}

// Whether the cutoff bucket can take `cost` more. When nothing before it was admitted, its
// first claim always is, so a bucket larger than the budget still makes progress.
bool claim(uint cost)
{
    uint* c = root.ptlas.counters;
    uint prev;
    InterlockedAdd(c[COUNTER_CLAIMED], cost, prev);
    bool first = prev == 0 && c[COUNTER_BELOW] == 0 && (root.flags & PTLAS_REBASE) == 0;
    bool fits = prev + cost <= c[COUNTER_REMAINING] || first;
    if (fits)
        InterlockedAdd(c[COUNTER_REBUILT], cost);
    return fits;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void admit(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    uint p = id.x;
    if (p > t.partition_count)
        return;
    uint state = t.partition_state[p];
    if ((state & PS_TOUCHED) == 0)
        return;
    uint b = partition_bucket(p);
    uint cut = t.counters[COUNTER_CUTOFF];
    bool admitted = (state & PS_MANDATORY) != 0 || b < cut || (b == cut && claim(partition_cost(p)));
    if (admitted)
        t.partition_state[p] = state | PS_ADMITTED;
}

uint ptlas_partition(uint p)
{
    return p == global_partition() ? PTLAS_GLOBAL_PARTITION : p;
}

// `count` consecutive records of a type's array from `index`; false past its capacity.
bool reserve(uint counter, uint capacity, uint count, out uint index)
{
    InterlockedAdd(root.ptlas.counters[counter], count, index);
    if (index + count > capacity)
    {
        InterlockedAdd(root.ptlas.counters[COUNTER_DROPPED], count);
        return false;
    }
    return true;
}

// Decompose a transform row into three signed grid directions. For x >= y >= z >= 0,
// (x,y,z) = (x-y)(1,0,0) + (y-z)(1,1,0) + z(1,1,1). The projections of each
// direction bound every cut, including after an address-only update.
float2 project_row(float2* intervals, float3 row, float offset)
{
    int3 code = select(row < 0, -int3(1,3,9), int3(1,3,9));
    float3 v = abs(row);
    if (v.x < v.y) { v.xy = v.yx; code.xy = code.yx; }
    if (v.y < v.z) { v.yz = v.zy; code.yz = code.zy; }
    if (v.x < v.y) { v.xy = v.yx; code.xy = code.yx; }
    int3 d = int3(code.x, code.x + code.y, code.x + code.y + code.z);
    precise float3 weight = v - float3(v.yz, 0);
    precise float2 b = float2(offset);
    float magnitude = abs(offset);
    [ForceUnroll]
    for (uint i = 0; i < 3; ++i)
    {
        float2 p = intervals[abs(d[i]) - 1];
        b += weight[i] * (d[i] < 0 ? -p.yx : p);
        magnitude += v[i] * max(abs(p.x), abs(p.y));
    }
    // Round outwards for the weight subtraction, products and accumulation.
    float error = magnitude * F32_PRECISION;
    return b + float2(-error, error);
}

// The write of an instance over `blas` placed by `pl` with mesh-space bounds `lo`..`hi`, whose
// hit records start at run `run`.
PtlasWrite instance_write(uint index, uint partition, Placement pl, float3 lo, float3 hi, uint64_t blas, uint custom_index, uint mask, uint run, float2* projections = nullptr)
{
    PtlasWrite w = PtlasWrite();
    w.instance_index = index;
    w.partition = ptlas_partition(partition);
    w.transform = float3x4(
        float4(pl.linear[0], pl.translation.x),
        float4(pl.linear[1], pl.translation.y),
        float4(pl.linear[2], pl.translation.z));
    if (projections != nullptr)
    {
        [ForceUnroll]
        for (uint i = 0; i < 3; ++i)
        {
            float2 b = project_row(projections, pl.linear[i], pl.translation[i]);
            w.aabb_min[i] = b.x;
            w.aabb_max[i] = b.y;
        }
    }
    else
    {
        float3 a = float3(1e30);
        float3 b = float3(-1e30);
        for (uint k = 0; k < 8; k++)
        {
            float3 corner = float3((k & 1) != 0 ? hi.x : lo.x, (k & 2) != 0 ? hi.y : lo.y, (k & 4) != 0 ? hi.z : lo.z);
            float3 p = place(pl, corner);
            a = min(a, p);
            b = max(b, p);
        }
        w.aabb_min = a;
        w.aabb_max = b;
    }
    w.blas = blas;
    w.custom_index = custom_index;
    w.mask = mask;
    w.hit_group = contribution(run);
    w.flags = INSTANCE_EXPLICIT_AABB;
    return w;
}

// Null-writes the `n` part instances from `start` in `partition`; false when the frame has no
// room left for the writes.
bool null_parts(SceneRoot* s, PtlasGpu* t, uint start, uint n, uint partition)
{
    uint index;
    if (!reserve(COUNTER_WRITES, t.write_capacity, n, index))
        return false;
    for (uint j = 0; j < n; j++)
    {
        PtlasWrite w = PtlasWrite();
        w.instance_index = s.part_base + start + j;
        w.partition = ptlas_partition(partition);
        store((uint64_t)t.writes, index + j, w);
    }
    return true;
}

// Null-writes the `n` part instances from `start` in `partition` and puts their run, of class
// `c`, on the released list.
void release_part_run(SceneRoot* s, PtlasGpu* t, uint start, uint n, uint c, uint partition)
{
    null_parts(s, t, start, n, partition);
    uint at;
    InterlockedAdd(t.part_state[PART_RELEASED], 1, at);
    t.part_released[at] = start | (c << 24);
    InterlockedAdd(t.counters[COUNTER_PARTS], uint(-int(n)));
}

// Null-writes the slot's part run and releases it.
void release_run(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st, uint slot)
{
    release_part_run(s, t, st.part_run & PART_RUN_START, st.part_count, st.part_run >> PART_RUN_CLASS_SHIFT, st.rt_partition);
    st.part_count = 0;
    // An emptied slot's record stays zero.
    if (s.instances[slot].flags != 0)
        s.instances[slot].first_part = NO_PART_RUN;
}

// Null-writes the slot's far instance and releases it.
void release_far(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st)
{
    release_part_run(s, t, st.far_part - 1, 1, 0, st.rt_partition);
    st.far_part = 0;
    st.rt_flags &= ~RT_FAR_INTERIOR;
}

// Takes a run of class `c` for `n` part instances of slot copy `copy`, from the class's free list
// or else the pool; false when the pool is full.
bool take_part_run(SceneRoot* s, PtlasGpu* t, uint copy, uint n, uint c, out uint start)
{
    uint top;
    InterlockedAdd(t.part_state[PART_TOPS + c], uint(-1), top);
    start = 0;
    if (int(top) > 0)
    {
        start = t.part_free[part_stack(c) + top - 1];
    }
    else
    {
        InterlockedAdd(t.part_state[PART_BUMP], 1u << c, start);
        if (start + (1u << c) > s.part_capacity)
        {
            InterlockedAdd(t.counters[COUNTER_PARTS_REFUSED], 1);
            return false;
        }
    }
    for (uint j = 0; j < (1u << c); j++)
    {
        s.part_slots[start + j] = copy;
        s.part_pixels[start + j] = 0;
    }
    InterlockedAdd(t.counters[COUNTER_PARTS], n);
    return true;
}

// Takes a run of class `c` for `n` part instances of the slot's animated parts.
bool take_run(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st, uint slot, uint n, uint c)
{
    uint start;
    if (!take_part_run(s, t, slot, n, c, start))
        return false;
    st.part_run = start | (c << PART_RUN_CLASS_SHIFT);
    st.part_count = n;
    return true;
}

// Has the slot's held run trace `n` part instances, null-writing those it no longer does. A frame
// without room for those writes leaves it as it was, to resize on a later one.
void resize_run(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st, uint n)
{
    if (n < st.part_count && !null_parts(s, t, (st.part_run & PART_RUN_START) + n, st.part_count - n, st.rt_partition))
        return;
    InterlockedAdd(t.counters[COUNTER_PARTS], n - st.part_count);
    st.part_count = n;
}

// The write of slot copy `inst` over `blas` as PTLAS instance `index` of `partition`, in
// render space for the global partition and relative to its cell for the others.
PtlasWrite copy_write(SceneRoot* s, PtlasGpu* t, uint index, uint partition, InstanceGpu inst, uint64_t blas)
{
    GroupGpu* g = s.groups + inst.group;
    int3 cell = partition == global_partition() ? s.origin_cell.xyz : t.partitions[partition].cell;
    Placement pl;
    placement(g, false, inst.group_index, cell, float3(0.0), uint(s.origin_cell.w), pl);
    float3 lo, hi;
    if ((inst.flags & INSTANCE_SKINNED) == 0 || !skinned_reach(s, inst, lo, hi))
        copy_bounds(s, inst, lo, hi);
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    float2* projections = nullptr;
    if ((inst.flags & INSTANCE_SKINNED) == 0)
        projections = mesh.projections;
    return instance_write(index, partition, pl, lo, hi, blas, 0, section_ray_mask(mesh, shown_sections(inst), inst.flags), copy_run(s, inst), projections);
}

// Writes the slot's far instance: its copy's far chain step at `cut`, non-opaque.
void write_far(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st, InstanceGpu base, uint partition, uint cut)
{
    uint index;
    if (!reserve(COUNTER_WRITES, t.write_capacity, 1, index))
        return;
    InstanceGpu far = traced_step_record(s, base, chain_far(*st));
    MeshGpu* mesh = s.meshes + s.models[far.model].mesh;
    PtlasWrite w = copy_write(s, t, s.part_base + st.far_part - 1, partition, far, mesh.rt_cuts[cut].blas);
    w.flags |= INSTANCE_FORCE_NO_OPAQUE;
    store((uint64_t)t.writes, index, w);
    st.rt_flags = (st.rt_flags & ~((0xffu << RT_FAR_CUT_SHIFT) | RT_FAR_INTERIOR)) | (cut << RT_FAR_CUT_SHIFT) | ((w.mask & MASK_INTERIOR) != 0 ? RT_FAR_INTERIOR : 0);
    st.far_model = far.model;
    st.far_run = copy_run(s, far);
}

// Writes every part instance of the slot's run: the cut's part BLAS posed by the copy's
// transform and `pose[part]`, null where the part has no clusters at the cut, its sections
// are all hidden or its pose hides it; non-opaque while the copy fades. With `seen`, only those
// seen last frame (`part_seen`).
void write_parts(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st, uint slot, InstanceGpu inst, uint cut, uint partition, bool fading, bool bounds = false, bool seen = false)
{
    uint n = st.part_count;
    uint writes = 0;
    for (uint j = 0; j < n; j++)
        writes += !seen || part_seen(s, *st, j) ? 1 : 0;
    uint index = 0;
    if (!bounds && !reserve(COUNTER_WRITES, t.write_capacity, writes, index))
        return;
    ModelGpu* model = s.models + inst.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    bool built = cut == RT_CUT_BUILT;
    uint hidden = (inst.variant >> 16) & 0xffff;
    GroupGpu* g = s.groups + inst.group;
    Placement copy;
    bool shown = placement(g, false, inst.group_index, t.partitions[partition].cell, float3(0.0), uint(s.origin_cell.w), copy);
    uint groups;
    uint first_group = part_groups(mesh, *st, cut, hidden, groups);
    for (uint j = 0; j < n; j++)
    {
        if (seen && !part_seen(s, *st, j))
            continue;
        // A part group's parts take the pose of its first, as its part level poses them alike.
        PartGpu part = mesh.parts[j];
        uint posed_part = j;
        uint64_t blas;
        if (groups == n)
        {
            PartGroupGpu group = mesh.part_groups[first_group + j];
            part.bounds_min = group.bounds_min;
            part.bounds_max = group.bounds_max;
            part.sections = group.sections;
            posed_part = group.part;
            blas = mesh.rt_cuts[cut].groups[first_group + j];
        }
        else if (built)
            blas = part_list_blas(s, s.cut.slots[slot], 1 + j);
        else
            blas = mesh.rt_cuts[cut].parts[j];
        float3x4 pose;
        PtlasWrite w = PtlasWrite();
        w.instance_index = s.part_base + (st.part_run & PART_RUN_START) + j;
        w.partition = ptlas_partition(partition);
        if (shown && blas != 0 && (part.sections & ~hidden) != 0 && part_pose(s, inst, mesh, mesh.first_animated + posed_part, false, pose))
            w = instance_write(w.instance_index, partition, placed_after(copy, pose), part.bounds_min, part.bounds_max, blas, 0, section_ray_mask(mesh, part.sections & ~hidden, inst.flags), copy_run(s, inst));
        if (fading && w.blas != 0)
            w.flags |= INSTANCE_FORCE_NO_OPAQUE;
        if (bounds)
            merge_interior(s, t, w, partition);
        else
            store((uint64_t)t.writes, index++, w);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void emit(uint3 id: SV_DispatchThreadID)
{
    uint slot = id.x;
    if (slot >= root.slots)
        return;
    SceneRoot* s = root.scene;
    PtlasGpu* t = root.ptlas;
    PendingGpu op = t.pending[slot];
    if (op.op == OP_NONE)
        return;
    SlotStateGpu* st = s.slot_state + slot;
    if (op.op == OP_INTERIOR)
    {
        slot_interior(s, t, st, slot);
        return;
    }
    bool mandatory = (op.op & OP_MANDATORY) != 0;
    bool admitted;
    if ((op.op & (OP_WRITE | OP_PARTS | OP_FAR)) != 0)
    {
        admitted = (t.partition_state[op.partition] & PS_ADMITTED) != 0;
    }
    else
    {
        uint b = partition_bucket(op.partition);
        uint cut = t.counters[COUNTER_CUTOFF];
        admitted = mandatory || b < cut || (b == cut && claim(1));
    }
    if (!admitted)
    {
        st.rt_age = st.rt_age + 1;
        InterlockedAdd(t.counters[COUNTER_DEFERRED], 1);
        InterlockedMax(t.counters[COUNTER_MAX_AGE], st.rt_age);
        if ((op.op & OP_INTERIOR) != 0)
            slot_interior(s, t, st, slot);
        return;
    }
    st.rt_age = 0;
    InstanceGpu base = s.instances[slot];
    uint near = chain_near(*st);
    bool fading = st.fade != 0;
    InstanceGpu inst = traced_step_record(s, base, near);

    if ((op.op & OP_RELEASE) != 0)
        release_run(s, t, st, slot);
    if ((op.op & OP_FAR_RELEASE) != 0)
        release_far(s, t, st);
    bool held = st.part_count != 0;
    uint size = run_size(s.meshes + s.models[inst.model].mesh, *st, op.cut, (inst.variant >> 16) & 0xffff);
    if ((op.op & OP_TAKE) != 0)
        held = take_run(s, t, st, slot, size, copy_run_class(s, base, size));
    else if (held && (op.op & OP_POSE) != 0 && size != st.part_count)
        resize_run(s, t, st, size);
    uint64_t blas = held ? op.blas : op.rest;
    bool written = (st.rt_flags & RT_WRITTEN) != 0;

    if ((op.op & OP_WRITE) == 0)
    {
        uint index;
        bool rebuilt = op.cut == RT_CUT_BUILT;
        bool changed = blas != st.rt_blas || rebuilt;
        if (written && changed && reserve(COUNTER_UPDATES, t.update_capacity, 1, index))
        {
            PtlasUpdate u;
            u.blas = blas;
            u.instance_index = slot;
            u.hit_group = contribution(st.rt_run);
            store((uint64_t)t.updates, index, u);
            st.rt_blas = blas;
            st.rt_lod = uint8_t(op.cut);
        }
        else if (!changed)
        {
            st.rt_lod = uint8_t(op.cut);
        }
    }
    else
    {
        uint index;
        if (!reserve(COUNTER_WRITES, t.write_capacity, 1, index))
            return;
        bool was_global = written && (st.rt_flags & RT_GLOBAL) != 0;
        bool disable = (op.op & OP_NULL) != 0;
        bool global = !disable && op.partition == global_partition();
        PtlasWrite w = PtlasWrite();
        w.instance_index = slot;
        w.partition = ptlas_partition(op.partition);
        if (!disable)
        {
            w = copy_write(s, t, slot, op.partition, inst, blas);
            if (fading)
                w.flags |= INSTANCE_FORCE_NO_OPAQUE;
        }
        store((uint64_t)t.writes, index, w);
        if (global && !was_global)
            InterlockedAdd(t.counters[COUNTER_GLOBAL], 1);
        if (was_global && !global)
            InterlockedAdd(t.counters[COUNTER_GLOBAL], uint(-1));
        st.rt_blas = disable ? 0 : blas;
        st.rt_lod = uint8_t(op.cut);
        st.rt_partition = op.partition;
        st.rt_key = op.key;
        st.rt_model = inst.model;
        st.rt_run = copy_run(s, inst);
        uint chain = disable ? 0 : (near << RT_STEP_SHIFT) | (fading ? RT_FADING : 0);
        st.rt_flags = (st.rt_flags & ~(RT_WRITTEN | RT_GLOBAL | RT_FADING | RT_INTERIOR | (CHAIN_STEP_MASK << RT_STEP_SHIFT)))
            | (disable ? 0 : RT_WRITTEN) | (global ? RT_GLOBAL : 0) | chain | (!disable && (w.mask & MASK_INTERIOR) != 0 ? RT_INTERIOR : 0);
    }
    if (held && (op.op & (OP_TAKE | OP_POSE)) != 0)
    {
        // A slot handed out again keeps a run of the same size, but its new record does not
        // name it.
        s.instances[slot].first_part = st.part_run & PART_RUN_START;
        write_parts(s, t, st, slot, inst, op.cut, op.partition, fading, false, (op.op & OP_SEEN) != 0);
    }
    uint start;
    if ((op.op & OP_FAR_TAKE) != 0 && take_part_run(s, t, slot | COPY_FAR, 1, 0, start))
        st.far_part = start + 1;
    if ((op.op & (OP_FAR_TAKE | OP_FAR_WRITE)) != 0 && st.far_part != 0)
        write_far(s, t, st, base, op.partition, op.far_cut);
    if ((st.rt_flags & (RT_INTERIOR | RT_FAR_INTERIOR)) != 0)
        slot_interior(s, t, st, slot);
}

// `ProducerStateGpu.rt_flags` of this frame's decision.
static const uint PRODUCER_RT_WRITE = 4;
static const uint PRODUCER_RT_NULL = 8;
// Its instance may show dielectric-class geometry (MASK_INTERIOR).
static const uint PRODUCER_RT_INTERIOR = 16;

// What a producer instance is written with besides its BLAS address: transform and the anchor
// it is relative to, class and the first run of its hit records.
uint2 producer_key(GroupGpu* g, ProducerGpu p, uint run)
{
    float3x4 m = group_transform(g, p.group_index);
    uint a = 0x811c9dc5u;
    uint b = 0x01000193u;
    for (uint k = 0; k < 3; k++)
    {
        a = mix(a, asuint(g.anchor_cell[k]));
        b = mix(b, asuint(g.anchor_offset[k]) + 0x632be5abu);
    }
    for (uint r = 0; r < 3; r++)
    {
        for (uint c = 0; c < 4; c++)
        {
            a = mix(a, asuint(m[r][c]));
            b = mix(b, asuint(m[r][c]) + 0x632be5abu);
        }
    }
    return uint2(mix(mix(mix(a, p.class_id), p.group), run), mix(b, p.group_index ^ (p.class_id << 24)));
}

// The rays producer entry `p` meets: its class's, or the classes of its materials.
uint producer_ray_mask(SceneRoot* s, ProducerGpu p)
{
    uint mask = 0;
    if (p.opacity != PRODUCER_SECTIONS)
        mask = class_mask(p.class_id);
    else
    {
        for (uint i = 0; i < p.material_count; i++)
            mask |= class_mask(material_class(s.materials + p.materials[i]));
    }
    // Its opaque clusters meet the kinds of ray its flags leave them.
    if ((mask & MASK_OPAQUE_KINDS) != 0)
        mask = (mask & ~MASK_OPAQUE_KINDS) | opaque_ray_mask(p.flags);
    return mask;
}

// The render-space placement of producer entry `p`; false when its group hides it.
bool producer_render_placement(SceneRoot* s, ProducerGpu p, out Placement pl)
{
    return producer_placement(s, p, false, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w), pl);
}

// One thread per producer entry: whether its instance is written or null-written this frame.
[shader("compute")]
[numthreads(64, 1, 1)]
void producer_want(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    uint e = id.x;
    if (e >= s.producer_capacity)
        return;
    ProducerGpu p = s.producers[e];
    ProducerStateGpu* st = s.producer_state + e;
    uint flags = st.rt_flags & ~(PRODUCER_RT_WRITE | PRODUCER_RT_NULL);
    if ((root.flags & PTLAS_REBUILD) != 0)
        flags &= ~(PRODUCER_RT_WRITTEN | PRODUCER_RT_INTERIOR);
    bool written = (flags & PRODUCER_RT_WRITTEN) != 0;
    Placement pl;
    float3 lo, hi;
    bool active = (p.flags & INSTANCE_RAY) != 0 && st.blas != 0 && producer_bounds(*st, lo, hi)
        && producer_render_placement(s, p, pl);
    if (active)
    {
        uint2 key = producer_key(s.groups + p.group, p, producer_run(s, p));
        bool rebased = (root.flags & PTLAS_REBASE) != 0;
        if (!written || (flags & PRODUCER_RT_BUILT) != 0 || rebased || any(st.rt_key != key))
            flags |= PRODUCER_RT_WRITE;
    }
    else if (written)
    {
        flags |= PRODUCER_RT_NULL;
    }
    st.rt_flags = flags;
    if ((flags & (PRODUCER_RT_WRITE | PRODUCER_RT_NULL)) != 0)
        charge_write(global_partition(), true);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void producer_emit(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    PtlasGpu* t = root.ptlas;
    uint e = id.x;
    if (e >= s.producer_capacity)
        return;
    ProducerStateGpu* st = s.producer_state + e;
    uint flags = st.rt_flags;
    if ((flags & (PRODUCER_RT_WRITE | PRODUCER_RT_NULL)) == 0)
    {
        st.rt_flags = flags & ~PRODUCER_RT_BUILT;
        if ((flags & PRODUCER_RT_INTERIOR) != 0)
            merge_interior(s, t, producer_write(s, e, *st), global_partition());
        return;
    }
    uint index;
    if (!reserve(COUNTER_WRITES, t.write_capacity, 1, index))
        return;
    ProducerGpu p = s.producers[e];
    PtlasWrite w = PtlasWrite();
    w.instance_index = s.producer_base + e;
    w.partition = PTLAS_GLOBAL_PARTITION;
    bool write = (flags & PRODUCER_RT_WRITE) != 0;
    if (write)
    {
        w = producer_write(s, e, *st);
        st.rt_key = producer_key(s.groups + p.group, p, producer_run(s, p));
        merge_interior(s, t, w, global_partition());
    }
    store((uint64_t)t.writes, index, w);
    bool was = (flags & PRODUCER_RT_WRITTEN) != 0;
    if (write && !was)
        InterlockedAdd(t.counters[COUNTER_PRODUCERS], 1);
    if (!write && was)
        InterlockedAdd(t.counters[COUNTER_PRODUCERS], uint(-1));
    st.rt_flags = write ? PRODUCER_RT_WRITTEN | ((w.mask & MASK_INTERIOR) != 0 ? PRODUCER_RT_INTERIOR : 0) : 0;
}

// The write of producer entry `e`'s instance in state `st`, in the global partition.
PtlasWrite producer_write(SceneRoot* s, uint e, ProducerStateGpu st)
{
    ProducerGpu p = s.producers[e];
    Placement pl;
    float3 lo, hi;
    producer_render_placement(s, p, pl);
    producer_bounds(st, lo, hi);
    return instance_write(s.producer_base + e, global_partition(), pl, lo, hi, st.blas, p.class_id, producer_ray_mask(s, p), producer_run(s, p));
}

// A proxy job naming light `job & ~LIGHT_JOB`.
static const uint LIGHT_JOB = 0x80000000;

// The placement of light `l`'s proxy: the proxy BLAS's cube [-1, 1]^3 around a `sphere_light`,
// or flat around a rect, a little larger so its box holds every point light sampling and hits
// test. A light surfaces cast no shadow from has none.
bool light_placement(LightGpu l, out Placement pl)
{
    pl = Placement();
    pl.translation = l.position;
    if ((l.flags & LIGHT_UNSHADOWED) != 0)
        return false;
    float r2;
    float3 radiance;
    if (sphere_light(l, r2, radiance))
    {
        float r = l.radius * 1.001;
        pl.linear = float3x3(r, 0.0, 0.0, 0.0, r, 0.0, 0.0, 0.0, r);
        pl.scale = r;
        return true;
    }
    if (l.kind != LIGHT_RECT)
        return false;
    float3 x = 0.5005 * l.edge_x;
    float3 y = 0.5005 * l.edge_y;
    float3 n = cross(l.edge_x, l.edge_y);
    float size = max(length(l.edge_x), length(l.edge_y));
    if (!(size > 0.0) || !(length(n) > 0.0))
        return false;
    float3 z = normalize(n) * (1e-3 * size);
    pl.linear = transpose(float3x3(x, y, z));
    pl.scale = max(length(x), length(y));
    return true;
}

// One thread per medium or light proxy job: its instance written over the proxy BLAS in
// render space, or null-written once it is cleared. Runs beside `want`, so its charge is in
// before the cutoff.
[shader("compute")]
[numthreads(64, 1, 1)]
void proxy_write(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    PtlasGpu* t = root.ptlas;
    if (id.x >= root.proxy_job_count)
        return;
    if (id.x == 0)
        charge_write(global_partition(), true);
    uint e = root.proxy_jobs[id.x];
    uint index;
    if (!reserve(COUNTER_WRITES, t.write_capacity, 1, index))
        return;
    PtlasWrite w = PtlasWrite();
    w.partition = PTLAS_GLOBAL_PARTITION;
    if ((e & LIGHT_JOB) != 0)
    {
        uint light = e & ~LIGHT_JOB;
        w.instance_index = s.light_base + light;
        Placement pl;
        if (light_placement(s.lights[light], pl))
            w = instance_write(w.instance_index, global_partition(), pl, float3(-1.0), float3(1.0), root.proxy_blas, CLASS_LIGHT, MASK_LIGHT, RUN_LIGHT);
        store((uint64_t)t.writes, index, w);
        return;
    }
    MediumProxyGpu p = s.proxies[e];
    w.instance_index = s.proxy_base + e;
    if ((p.flags & PROXY_LIVE) != 0)
    {
        Placement pl;
        pl.linear = transpose(float3x3(p.axis_x, p.axis_y, p.axis_z));
        pl.translation = proxy_render_center(s, p);
        pl.scale = max(length(p.axis_x), max(length(p.axis_y), length(p.axis_z)));
        w = instance_write(w.instance_index, global_partition(), pl, float3(-1.0), float3(1.0), root.proxy_blas, CLASS_MEDIUM, MASK_MEDIUM, RUN_MEDIUM);
    }
    store((uint64_t)t.writes, index, w);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void translate(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    if (id.x >= root.translate_count)
        return;
    TranslateJob j = root.translate_jobs[id.x];
    PtlasTranslate r;
    r.translation = j.translation;
    r.partition = j.partition;
    store((uint64_t)t.translates, id.x, r);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void commands(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    uint* c = t.counters;
    uint n = 0;
    // Pops past an empty free list took from the pool instead; a refused bump keeps none.
    for (uint k = 0; k < PART_CLASSES; k++)
    {
        if (int(t.part_state[PART_TOPS + k]) < 0)
            t.part_state[PART_TOPS + k] = 0;
    }
    t.part_state[PART_BUMP] = min(t.part_state[PART_BUMP], root.scene.part_capacity);
    uint writes = min(c[COUNTER_WRITES], t.write_capacity);
    uint updates = min(c[COUNTER_UPDATES], t.update_capacity);
    c[COUNTER_TRANSLATES] = root.translate_count;
    PtlasCommand cmd;
    if (writes > 0)
    {
        cmd.args = (uint64_t)t.writes;
        cmd.op = PTLAS_WRITE;
        cmd.count = writes;
        store((uint64_t)t.commands, n++, cmd);
    }
    if (updates > 0)
    {
        cmd.args = (uint64_t)t.updates;
        cmd.op = PTLAS_UPDATE;
        cmd.count = updates;
        store((uint64_t)t.commands, n++, cmd);
    }
    if (root.translate_count > 0)
    {
        cmd.args = (uint64_t)t.translates;
        cmd.op = PTLAS_TRANSLATE;
        cmd.count = root.translate_count;
        store((uint64_t)t.commands, n++, cmd);
    }
    *t.command_count = n;
}
