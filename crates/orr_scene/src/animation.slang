// Decides per slot the copy's representation chain step and whether it takes its pose this
// frame, before the traversal, so the raster and ray tracing see one step.
//
// A copy whose model has a chain takes the step whose switch distance it has passed, with
// 15% hysteresis: it moves farther past a switch distance x CHAIN_HYSTERESIS and nearer
// inside the switch distance. A copy seen for the first time takes its step at once; a later
// change cross-fades over CHAIN_FADE_FRAMES frames, and one back to the step it fades from
// reverses the fade. A fade from a step its chain loses ends at once.
//
// Both distances are from the nearest focus of the scene's set. A CHAIN_PIXELS chain instead
// measures a copy by how far off it is per pixel of the focus that sees it largest, 8 times that
// out of view and less where its joints turn past the cook's bounds (`exceeded_reach`), and
// switches as soon as a step's error is small enough there, without a fade. Without a focus every
// such copy is past its last switch distance: a scene no view has seen yet spends nothing on plants.
//
// A copy with animated parts inside its `animation_range` of the focus takes its pose, every
// such copy without a focus, skinned copies aside, while its nearer step is the model itself or
// a step a posed chain poses; a CHAIN_PIXELS chain's copies also stop past its still distance,
// both with 15% hysteresis. The raster poses the clusters of animated parts of these copies; the
// PTLAS kernels give the traced ones part runs. A posed copy of a pixel chain also takes a part
// level (`frame_part_level`): its sway writer, which runs before this pass, takes the same one
// to write its pose, and the PTLAS kernels group its parts by it. A pixel chain's copy the
// views met in fewer than COVERAGE_PIXELS pixels last frame (`count_traced_pixel`) keeps its part
// level, and one met in fewer than its fresh step asks stays a step coarser (`decide_step`). This
// pass also turns over the copy's pixel count and whether hits met an instance of its near run in
// enough pixels (MARK_SEEN), by which the PTLAS kernels hold its pose.
//
// A page's aggregate stands in for the page's PAGE_COPY_AGGREGATED copies once its box is more than
// `GroupGpu.aggregate_start` off per foliage pixel, or that only where taken 8 times farther off
// and no view's frustum holds it: a pass of its own decides before this one, so the aggregate and
// its copies take one decision, and the side that stands aside takes RT_STOOD_IN, which the raster
// and ray tracing leave out.
#include "orr_debug.h"
#include "orr_root.h"
import orr_shaders.debug;
import orr_scene.scene_may;
import orr_scene.tables;
import orr_scene.hit;
import orr_scene.visibility;
import orr_scene.foliage;

struct AnimationRoot
{
    SceneRoot* scene;
    SeenView* views;       // `view_count`: each view's last render of the scene
    uint slots;            // slots to walk
    uint view_count;
    uint last;             // `size_blocks`: 1 once the frame's blocks are all listed
    uint room;             // blocks the frame may list, which the tables of the awake blocks hold
    uint open;             // of them, those listed up to which pages may have their copies come in
    uint most;             // blocks' room that the slots take with every block awake
    uint64_t _pad1;
}
ORR_ROOT(AnimationRoot);

// The animation kernels are made with and without MAY2_ZONES.
export static const bool PATH_SPECIALIZES = true;

// Whether group `g` is an instance page with an aggregate.
bool aggregated(GroupGpu* g)
{
    return g.format == GROUP_QUANTIZED_PAGE && g.aggregate_start > 0.0;
}

// The slot state of the aggregate of the page whose record `record` is in `slot`.
SlotStateGpu* aggregate_state(SceneRoot* s, uint slot, uint record, GroupGpu* g)
{
    return s.slot_state + (slot - record + g.count - 1);
}

// Whether the copy in `slot`, record `record` of group `g`, stands aside for its page's aggregate,
// or, as that aggregate, for its copies, as `aggregates` decided this frame.
bool stood_in(SceneRoot* s, uint slot, uint record, uint page_flags, GroupGpu* g)
{
    if (!aggregated(g))
        return false;
    if (record + 1 == g.count)
        return (s.slot_state[slot].marks & MARK_STANDS) == 0;
    return (page_flags & PAGE_COPY_AGGREGATED) != 0 && (aggregate_state(s, slot, record, g).marks & MARK_STANDS) != 0;
}

// Whether a slot with flags `flags` and `page_flags` keeps its block awake while it does not stand aside: one that
// holds a copy, unless its page's aggregate would stand in for it and it is hidden.
bool keeps_awake(uint flags, uint page_flags)
{
    uint hides = flags == 0 ? PAGE_COPY_AGGREGATED : 0;
    return (page_flags & (COPY_PLACED | hides)) == COPY_PLACED;
}

// Lists block `b` among those the frame's kernels walk.
void list_block(SceneRoot* s, uint b)
{
    InterlockedMax(s.blocks[BLOCK_LAST], b + 1);
    uint at;
    InterlockedAdd(s.blocks[BLOCK_COUNT], 1, at);
    orr_assert(at < root.room, "block %u is number %u of %u awake", b, at, root.room);
    // Past the end of the tables the kernels would write over other memory.
    if (at >= root.room)
        return;
    *listed_block(s, at) = b;
    *block_state(s, b) = BLOCK_AWAKE | (at << BLOCK_PLACE_SHIFT);
}

// One thread per block: lists those that had work last frame or that a write woke, and the lone slots
// of those that had it for one slot.
[shader("compute")]
[numthreads(64, 1, 1)]
void awake_blocks(uint3 id: SV_DispatchThreadID)
{
    uint b = grid_thread(id);
    if (b * SLOT_BLOCK >= root.slots)
        return;
    SceneRoot* s = root.scene;
    uint work = *block_work(s, b);
    uint* state = block_state(s, b);
    if (work != 0)
        *block_work(s, b) = 0;
    uint walk = (work % BLOCK_HIDDEN) / BLOCK_WORK;
    // A lone slot beside hidden copies would take room beside the block's.
    if (walk > 1 || (walk == 1 && work >= BLOCK_HIDDEN))
    {
        list_block(s, b);
        return;
    }
    if (walk == 1)
    {
        InterlockedMax(s.blocks[BLOCK_LAST], b + 1);
        uint at;
        InterlockedAdd(s.blocks[BLOCK_LONE_COUNT], 1, at);
        *lone_slot(s, at) = b * SLOT_BLOCK + work % BLOCK_WORK;
        *state = BLOCK_LONE | (at << BLOCK_PLACE_SHIFT);
        return;
    }
    // Until `wake_blocks` has looked at it, a block new to sleep may hold hidden copies.
    if ((*state & BLOCK_STATE) == BLOCK_AWAKE)
        InterlockedAdd(s.blocks[BLOCK_HELD], 1);
    *state = BLOCK_ASLEEP;
}

// One thread per block, after `aggregates`: lists the sleeping blocks that hold a copy whose page's
// aggregate does not stand this frame, and counts those whose copies are all hidden.
[shader("compute")]
[numthreads(64, 1, 1)]
void wake_blocks(uint3 id: SV_DispatchThreadID)
{
    uint b = grid_thread(id);
    SceneRoot* s = root.scene;
    if (b * SLOT_BLOCK >= root.slots)
        return;
    uint state = *block_state(s, b);
    if ((state & BLOCK_STATE) == BLOCK_AWAKE)
        return;
    uint lone = (state & BLOCK_STATE) == BLOCK_LONE ? *lone_slot(s, state >> BLOCK_PLACE_SHIFT) : ~0u;
    uint end = min((b + 1) * SLOT_BLOCK, root.slots);
    bool held = false;
    for (uint slot = b * SLOT_BLOCK; slot < end;)
    {
        CopyGpu c = s.copies[slot];
        if ((c.page_flags & COPY_PLACED) == 0 || slot == lone)
        {
            slot++;
            continue;
        }
        GroupGpu* g = s.groups + s.placed[c.placed].group;
        if (stood_in(s, slot, c.group_index, c.page_flags, g))
        {
            // The page's other copies in the block slept under the same aggregate.
            slot += g.count - c.group_index;
            continue;
        }
        if (keeps_awake(c.flags, c.page_flags))
        {
            list_block(s, b);
            return;
        }
        held = true;
        slot++;
    }
    if (held)
        InterlockedAdd(s.blocks[BLOCK_HELD], 1);
}

// One thread: sizes the kernels over the blocks and lone slots listed so far.
[shader("compute")]
[numthreads(1, 1, 1)]
void size_blocks()
{
    uint* blocks = root.scene.blocks;
    uint n = blocks[BLOCK_COUNT];
    uint listed = min(n, root.room);
    uint lone = min(blocks[BLOCK_LONE_COUNT], (root.room - listed) * SLOT_BLOCK);
    orr_assert(lone == blocks[BLOCK_LONE_COUNT], "no room for %u lone slots beside %u blocks", blocks[BLOCK_LONE_COUNT], listed);
    blocks[BLOCK_LISTED] = listed;
    blocks[BLOCK_LONE_LISTED] = lone;
    uint walked = listed + (lone + SLOT_BLOCK - 1) / SLOT_BLOCK;
    write_grid(blocks + BLOCK_ARGS, walked);
    uint taken = walked + blocks[BLOCK_HELD];
    blocks[BLOCK_TAKEN] = taken;
    blocks[BLOCK_ASKED] = root.last != 0 ? max(blocks[BLOCK_ASKED], taken) : taken;
    // The last pass keeps what the next frame starts from.
    if (root.last == 0)
    {
        blocks[BLOCK_HELD] = 0;
        return;
    }
    blocks[BLOCK_COUNT] = 0;
    blocks[BLOCK_LONE_COUNT] = 0;
    blocks[BLOCK_END] = blocks[BLOCK_LAST];
    blocks[BLOCK_LAST] = 0;
}

// Whether the `count` copies from slot `first` may come in for their page's aggregate: the blocks of
// theirs that sleep fit in what the frame opens to pages.
bool copies_fit(SceneRoot* s, uint first, uint count)
{
    if (count == 0)
        return true;
    uint asleep = 0;
    uint asked = 0;
    for (uint b = first / SLOT_BLOCK; b <= (first + count - 1) / SLOT_BLOCK; b++)
    {
        uint* state = block_state(s, b);
        if ((*state & BLOCK_STATE) == BLOCK_AWAKE)
            continue;
        asleep++;
        // Pages may share a block.
        uint was;
        InterlockedOr(*state, BLOCK_WANTED, was);
        asked += (was & BLOCK_WANTED) == 0 ? 1 : 0;
    }
    if (asleep == 0)
        return true;
    InterlockedAdd(s.blocks[BLOCK_ASKED], asked);
    if (root.open >= root.most)
        return true;
    uint before;
    InterlockedAdd(s.blocks[BLOCK_TAKEN], asleep, before);
    if (before + asleep <= root.open)
        return true;
    // Smaller pages may still fit.
    InterlockedAdd(s.blocks[BLOCK_TAKEN], 0 - asleep);
    return false;
}

// Decides per page aggregate whether it stands in this frame (MARK_STANDS): past its start, while
// the page's records are not resident, and where its copies find no room to come in. An aggregate
// holds no run, whose marks hits set.
[shader("compute")]
[numthreads(64, 1, 1)]
void aggregates(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    uint slot;
    if (!awake_slot(s, id, root.slots, slot))
        return;
    InstanceGpu inst = slot_record(s, slot);
    GroupGpu* g = s.groups + inst.group;
    if ((inst.page_flags & COPY_PLACED) == 0 || !aggregated(g) || inst.group_index + 1 != g.count)
        return;
    ModelGpu* model = s.models + inst.model;
    Placement pl;
    bool stands = true;
    if (focus_placement(s, g, inst.group_index, 0, pl))
    {
        float3 center, half;
        placed_box(pl, model.bounds_min, model.bounds_max, center, half);
        float d = foliage_measure(s, center, half) / s.part_throttle;
        // The frustum test runs only where it can change the decision.
        stands = d > g.aggregate_start
            || (d * CHAIN_UNSEEN_SCALE > g.aggregate_start && !box_in_views(s, root.views, root.view_count, center, half));
    }
    SlotStateGpu* st = s.slot_state + slot;
    if (!stands && (st.rt_flags & RT_STOOD_IN) == 0)
        stands = !copies_fit(s, slot - inst.group_index, inst.group_index);
    st.marks = stands ? MARK_STANDS : 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void animate(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    uint slot;
    if (!awake_slot(s, id, root.slots, slot))
        return;
    InstanceGpu inst = slot_record(s, slot);
    SlotStateGpu* st = s.slot_state + slot;
    uint flags = st.rt_flags;
    bool was = (flags & RT_ANIMATED) != 0;
    bool now = false;
    ModelGpu* model = s.models + inst.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    GroupGpu* g = s.groups + inst.group;
    Placement pl = Placement();
    bool placed = inst.flags != 0 && (inst.flags & INSTANCE_SKINNED) == 0
        && focus_placement(s, g, inst.group_index, 0, pl);
    float distance = 0.0;
    // A pixel chain's measure: m off per pixel at one pixel per radian, in mesh space.
    float reach = 0.0;
    bool aside = stood_in(s, slot, inst.group_index, inst.page_flags, g);
    if (placed)
        reach = copy_reach(s, root.views, root.view_count, model, pl, joint_exceed(*st, s.frame_index), distance);

    uint step;
    uint fade;
    frame_chain_step(s, *st, model, placed, reach, distance, step, fade);
    // A copy that comes back takes its step without a fade from the one it had when it left.
    if (aside && (model.chain_flags & (CHAIN_PIXELS | CHAIN_POSED)) == 0)
    {
        step = 0;
        fade = 0;
    }

    // The state as the frame found it, by which a copy the views met in too few pixels keeps its
    // part level (`frame_part_level`).
    SlotStateGpu found = *st;
    st.pixels = (st.pixels & 0xffff) << 16;
    st.marks = (st.marks & MARK_STANDS) | ((st.marks & MARK_SEEN) != 0 ? MARK_SEEN_LAST : 0);

    st.chain_step = uint8_t(step);
    st.fade = uint8_t(fade);

    uint near = chain_near(st);
    bool posable = near == 0 || step_posed(s, model, model.chain[near - 1]);
    if (placed && !aside && inst.pose_group != 0 && mesh.animated_parts > 0 && posable)
    {
        now = pose_in_reach(inst, model, distance, reach, was ? ANIMATION_HYSTERESIS : 1.0);
    }
    if (may2(MAY2_ZONES))
    {
        RunStateGpu* runs = run_state(s, st.runs);
        if (now && may_hold_runs(inst, model))
        {
            if (take_run_state(s, st) == nullptr)
                st.marks |= MARK_REFUSED;
        }
        else if (runs != nullptr && runs.runs[RUN_NEAR].count == 0 && runs.runs[RUN_FAR].count == 0)
        {
            uint at;
            InterlockedAdd(s.run_state_free[RUN_STATE_RELEASED], 1, at);
            s.run_state_released[at] = st.runs - 1;
            st.runs = 0;
        }
    }
    uint level = 0;
    if (now)
        level = frame_part_level(s, model, s.meshes + s.models[step_record(s, inst, near).model].mesh, found, near, reach);
    bool relevel = ((level ^ held_part_level(found)) & PART_LEVEL_MASK) != 0;
    uint kept = flags & ((1 << RT_LEVEL_SHIFT) - 1) & ~(RT_ANIMATED | RT_WAS_ANIMATED | RT_RELEVEL | RT_STOOD_IN);
    st.rt_flags = kept | (now ? RT_ANIMATED : 0) | (was ? RT_WAS_ANIMATED : 0)
        | (relevel ? RT_RELEVEL : 0) | (aside ? RT_STOOD_IN : 0) | (level << RT_LEVEL_SHIFT);

    // A copy that stood aside last frame too has had the kernels after this one see it so.
    bool aggregate = aggregated(g) && inst.group_index + 1 == g.count;
    bool hidden = !keeps_awake(inst.flags, inst.page_flags);
    bool idle = hidden || (aside && !aggregate && (flags & RT_STOOD_IN) != 0);
    if (!idle || was || (flags & RT_WRITTEN) != 0 || st.runs != 0 || found.pixels != 0 || fade != 0 || st.marks != 0)
        InterlockedAdd(*block_work(s, slot / SLOT_BLOCK), BLOCK_WORK + slot % SLOT_BLOCK);
    else if (hidden && !aside && (inst.page_flags & COPY_PLACED) != 0)
        InterlockedAdd(*block_work(s, slot / SLOT_BLOCK), BLOCK_HIDDEN);
}

// One workgroup, after `animate`: puts the run states given back this frame on the free stack,
// from which the next frame's sway writers and `animate` take them.
[shader("compute")]
[numthreads(256, 1, 1)]
void recycle_run_states(uint i: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    uint* free = s.run_state_free;
    // Takes past an empty stack took from the table's room.
    uint top = uint(max(int(free[RUN_STATE_TOP]), 0));
    uint n = free[RUN_STATE_RELEASED];
    for (uint k = i; k < n; k += 256)
        free[RUN_STATE_STACK + top + k] = s.run_state_released[k];
    AllMemoryBarrierWithGroupSync();
    if (i == 0)
    {
        free[RUN_STATE_TOP] = top + n;
        free[RUN_STATE_RELEASED] = 0;
    }
}
