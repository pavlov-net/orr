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
// measures a copy by how far off it is per pixel of the focus that sees it largest, 8 times
// that out of view and less in stronger wind than the cook's (`windy_reach`), and switches as soon
// as a step's error is small enough there, without a fade, as NVIDIA's forest sample does.
//
// A copy with animated parts inside its `animation_range` of the focus (15% hysteresis) takes
// its pose, every such copy without a focus, skinned copies aside, while its nearer step is
// the model itself or a step a posed chain poses; a CHAIN_PIXELS chain's copies also stop past
// its still distance, both without hysteresis. The raster poses the clusters of animated parts of these copies; the
// PTLAS kernels give the traced ones part runs. A posed copy of a pixel chain also takes a part
// level for the next frame (`part_level`): its sway writer, which runs before this pass, writes
// its pose for it, and the PTLAS kernels group its parts by it then. A pixel chain's copy the
// views met in fewer than COVERAGE_PIXELS pixels last frame (`count_pixel`) keeps its part level
// while it traces as one instance, and its part run keeps its pose (RT_UNSEEN); one met in fewer
// than its fresh step asks stays a step coarser (`decide_step`).
//
// A page's aggregate stands in for the page's PAGE_COPY_AGGREGATED copies where a pixel spans its
// `GroupGpu.aggregate_error` at its nearest point (the measure of a pixel chain, without wind),
// as NVIDIA's forest sample switches a group of plants to its merged proxy, without hysteresis,
// once every such copy is at its pixel chain's last step: a copy short of it, or of a model
// without a pixel chain, keeps the aggregate back for a frame (`veto_aggregate`).
// The aggregate decides each frame, and it and the copies take the decision it made the frame
// before (`stands_in`), so both sides switch on one frame; the side that stands aside takes
// RT_STOOD_IN, and the raster and ray tracing leave it out. The last frame a view drew or met a
// copy counts as the aggregate's, so a page out of every view takes its aggregate 8 times nearer.
#include "orr_root.h"
import orr_scene.tables;
import orr_scene.hit;

struct AnimationRoot
{
    SceneRoot* scene;
    uint slots;            // slots to walk
    uint _pad;
}
ORR_ROOT(AnimationRoot);

// Whether the page aggregate with slot state `aggregate` stands in for its copies this frame: what
// it decided last frame.
bool stands_in(SceneRoot* s, SlotStateGpu* aggregate)
{
    return ((aggregate.stands >> ((s.frame_index + 1) & 1)) & 1) != 0;
}

// `SlotStateGpu.stands` of a page's aggregate: a copy on frame `k` that is not yet at its pixel
// chain's last step sets bit `2 + k mod 2`.
static const uint AGGREGATE_VETO = 4;

// Whether group `g` is an instance page with an aggregate.
bool aggregated(GroupGpu* g)
{
    return g.format == GROUP_QUANTIZED_PAGE && g.aggregate_error > 0.0;
}

// The slot state of the aggregate of the page whose record `inst` is in `slot`.
SlotStateGpu* aggregate_state(SceneRoot* s, uint slot, InstanceGpu inst, GroupGpu* g)
{
    return s.slot_state + (slot - inst.group_index + g.count - 1);
}

// Whether the copy in `slot` with record `inst` of group `g` stands aside for its page's aggregate,
// or, as that aggregate, for its copies; the aggregate also decides for the next frame here,
// standing in where a pixel spans its error and no copy kept it from doing so last frame.
bool stood_in(SceneRoot* s, uint slot, InstanceGpu inst, GroupGpu* g, SlotStateGpu* st, ModelGpu* model, bool placed, Placement pl)
{
    if (!aggregated(g))
        return false;
    uint now = s.frame_index & 1;
    if (inst.group_index + 1 == g.count)
    {
        bool stood = stands_in(s, st);
        bool vetoed = ((st.stands >> (now ^ 1)) & AGGREGATE_VETO) != 0;
        float distance;
        bool stands = placed && !vetoed && copy_reach(s, *st, model, pl, distance) >= g.aggregate_error;
        // Copies set this frame's veto bit while this runs; last frame's is cleared for the next.
        InterlockedAnd(st.stands, ~((1u << now) | (AGGREGATE_VETO << (now ^ 1))));
        if (stands)
            InterlockedOr(st.stands, 1u << now);
        return !stood;
    }
    if ((inst.page_flags & PAGE_COPY_AGGREGATED) == 0)
        return false;
    SlotStateGpu* aggregate = aggregate_state(s, slot, inst, g);
    if (stands_in(s, aggregate))
        return true;
    // Stamped with this frame, which the aggregate's measure reads as seen whether it runs
    // before this or next frame.
    bool met = (st.pixels & 0xffff) != 0 || (st.last_visible_frame + 1 >= s.frame_index && st.last_visible_frame != 0);
    if (met)
        InterlockedMax(aggregate.last_visible_frame, s.frame_index);
    return false;
}

// A placed PAGE_COPY_AGGREGATED copy with slot state `st` keeps its page's aggregate from standing
// in next frame unless its model is a pixel chain and the copy is at its last step: the aggregate
// is the step past the proxy.
void veto_aggregate(SceneRoot* s, uint slot, InstanceGpu inst, GroupGpu* g, ModelGpu* model, bool placed, SlotStateGpu st)
{
    if (!placed || !aggregated(g) || (inst.page_flags & PAGE_COPY_AGGREGATED) == 0)
        return;
    uint last = chain_last(model);
    bool farthest = (model.chain_flags & CHAIN_PIXELS) != 0 && last > 0 && chain_near(st) >= last;
    if (!farthest)
        InterlockedOr(aggregate_state(s, slot, inst, g).stands, AGGREGATE_VETO << (s.frame_index & 1));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void animate(uint3 id: SV_DispatchThreadID)
{
    uint slot = id.x;
    if (slot >= root.slots)
        return;
    SceneRoot* s = root.scene;
    InstanceGpu inst = s.instances[slot];
    SlotStateGpu* st = s.slot_state + slot;
    uint flags = st.rt_flags;
    bool was = (flags & RT_ANIMATED) != 0;
    bool now = false;
    ModelGpu* model = s.models + inst.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    GroupGpu* g = s.groups + inst.group;
    bool focus = s.focus_count != 0;
    Placement pl = Placement();
    bool placed = inst.flags != 0 && (inst.flags & INSTANCE_SKINNED) == 0
        && focus_placement(s, g, inst.group_index, 0, pl);
    float distance = 0.0;
    // A pixel chain's measure: m off per pixel at one pixel per radian, in mesh space.
    float reach = 0.0;
    if (placed)
        reach = windy_reach(copy_reach(s, *st, model, pl, distance), st.wind);
    bool aside = stood_in(s, slot, inst, g, st, model, placed, pl);

    uint step;
    uint fade;
    frame_chain_step(*st, model, placed, reach, distance, step, fade);
    uint was_near = chain_near(*st);

    // The pixels the views met a pixel chain's copy in last frame. One they met in fewer than
    // COVERAGE_PIXELS keeps the pose of its held part run, and, traced as one instance, its part
    // level.
    bool unseen = copy_unseen(*st, model);
    bool holds = copy_holds(*st, model);
    st.pixels = (st.pixels & 0xffff) << 16;

    st.chain_step = uint8_t(step);
    st.fade = uint8_t(fade);
    veto_aggregate(s, slot, inst, g, model, placed, *st);

    uint near = chain_near(*st);
    bool posable = near == 0 || step_posed(s, model, model.chain[near - 1]);
    if (placed && !aside && inst.pose_group != 0 && mesh.animated_parts > 0 && posable)
    {
        now = !focus || pose_in_reach(inst, model, distance, reach, was ? ANIMATION_HYSTERESIS : 1.0);
    }
    uint active = frame_part_level(st.part_level >> PART_LEVEL_NEXT_SHIFT, was_near != near);
    uint level = 0;
    if (now && was && holds)
        level = active;
    else if (now)
        level = part_level(s, model, s.meshes + s.models[step_record(s, inst, near).model].mesh, near, reach);
    bool relevel = ((active ^ st.part_level) & PART_LEVEL_MASK) != 0;
    st.part_level = active | (level << PART_LEVEL_NEXT_SHIFT);
    st.rt_flags = (flags & ~(RT_ANIMATED | RT_WAS_ANIMATED | RT_RELEVEL | RT_UNSEEN | RT_STOOD_IN)) | (now ? RT_ANIMATED : 0) | (was ? RT_WAS_ANIMATED : 0)
        | (relevel ? RT_RELEVEL : 0) | (unseen ? RT_UNSEEN : 0) | (aside ? RT_STOOD_IN : 0);
}
