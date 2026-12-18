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
// that out of view and less in stronger wind than the cook's (`windy_reach`) or in strong gusts
// (`gusty_reach`), and switches as soon as a step's error is small enough there, without a fade, as NVIDIA's
// forest sample does.
//
// A copy with animated parts inside its `animation_range` of the focus takes its pose, every
// such copy without a focus, skinned copies aside, while its nearer step is the model itself or
// a step a posed chain poses; a CHAIN_PIXELS chain's copies also stop past its still distance,
// both with 15% hysteresis. The raster poses the clusters of animated parts of these copies; the
// PTLAS kernels give the traced ones part runs. A posed copy of a pixel chain also takes a part
// level for the next frame (`part_level`): its sway writer, which runs before this pass, writes
// its pose for it, and the PTLAS kernels group its parts by it then. A pixel chain's copy the
// views met in fewer than COVERAGE_PIXELS pixels last frame (`count_traced_pixel`) keeps its part
// level while it traces as one instance, and one met in fewer than its fresh step asks stays a
// step coarser (`decide_step`). This pass also turns over the pixel counts of the copy and of
// each part instance of its run, whose own the PTLAS kernels hold poses by.
//
// A page's aggregate stands in for the page's PAGE_COPY_AGGREGATED copies once its box is more
// than `GroupGpu.aggregate_start` off per foliage pixel, or that only where taken 8 times farther
// off and no view's frustum holds it, as NVIDIA's forest sample switches a group of plants to its
// merged proxy (`forest_2_update_groups`): a pass of its own decides before this one, so the
// aggregate and its copies take one decision, and the side that stands aside takes RT_STOOD_IN,
// which the raster and ray tracing leave out.
#include "orr_root.h"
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
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(AnimationRoot);

// Whether group `g` is an instance page with an aggregate.
bool aggregated(GroupGpu* g)
{
    return g.format == GROUP_QUANTIZED_PAGE && g.aggregate_start > 0.0;
}

// The slot state of the aggregate of the page whose record `inst` is in `slot`.
SlotStateGpu* aggregate_state(SceneRoot* s, uint slot, InstanceGpu inst, GroupGpu* g)
{
    return s.slot_state + (slot - inst.group_index + g.count - 1);
}

// Whether the copy in `slot` with record `inst` of group `g` stands aside for its page's aggregate,
// or, as that aggregate, for its copies, as `aggregates` decided this frame.
bool stood_in(SceneRoot* s, uint slot, InstanceGpu inst, GroupGpu* g)
{
    if (!aggregated(g))
        return false;
    if (inst.group_index + 1 == g.count)
        return s.slot_state[slot].stands == 0;
    return (inst.page_flags & PAGE_COPY_AGGREGATED) != 0 && aggregate_state(s, slot, inst, g).stands != 0;
}

// Decides per page aggregate whether it stands in this frame (`SlotStateGpu.stands`).
[shader("compute")]
[numthreads(64, 1, 1)]
void aggregates(uint3 id: SV_DispatchThreadID)
{
    uint slot = id.x;
    if (slot >= root.slots)
        return;
    SceneRoot* s = root.scene;
    InstanceGpu inst = s.instances[slot];
    GroupGpu* g = s.groups + inst.group;
    if (inst.flags == 0 || !aggregated(g) || inst.group_index + 1 != g.count)
        return;
    ModelGpu* model = s.models + inst.model;
    Placement pl;
    bool stands = false;
    if (s.focus_count != 0 && focus_placement(s, g, inst.group_index, 0, pl))
    {
        float3 center, half;
        placed_box(pl, model.bounds_min, model.bounds_max, center, half);
        float d = foliage_measure(s, center, half) / s.part_throttle;
        // The frustum test runs only where it can change the decision.
        stands = d > g.aggregate_start
            || (d * CHAIN_UNSEEN_SCALE > g.aggregate_start && !box_in_views(s, root.views, root.view_count, center, half));
    }
    s.slot_state[slot].stands = stands ? 1 : 0;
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
    float posing = 0.0;
    if (placed)
    {
        posing = windy_reach(copy_reach(s, root.views, root.view_count, model, pl, distance), st.wind);
        reach = gusty_reach(s, model, posing, st.gust);
    }
    bool aside = stood_in(s, slot, inst, g);

    uint step;
    uint fade;
    frame_chain_step(*st, model, placed, reach, distance, step, fade);
    uint was_near = chain_near(*st);

    // A pixel chain's copy the views met in fewer than COVERAGE_PIXELS pixels last frame keeps
    // its part level while it traces as one instance.
    bool holds = copy_holds(*st, model);
    st.pixels = (st.pixels & 0xffff) << 16;
    if (st.part_count != 0)
    {
        uint* parts = s.part_pixels + (st.part_run & PART_RUN_START);
        for (uint j = 0; j < 1u << (st.part_run >> PART_RUN_CLASS_SHIFT); j++)
            parts[j] = (parts[j] & 0xffff) << 16;
    }

    st.chain_step = uint8_t(step);
    st.fade = uint8_t(fade);

    uint near = chain_near(*st);
    bool posable = near == 0 || step_posed(s, model, model.chain[near - 1]);
    if (placed && !aside && inst.pose_group != 0 && mesh.animated_parts > 0 && posable)
    {
        now = !focus || pose_in_reach(inst, model, distance, posing, was ? ANIMATION_HYSTERESIS : 1.0);
    }
    uint active = frame_part_level(st.part_level >> PART_LEVEL_NEXT_SHIFT, was_near != near);
    uint level = 0;
    if (now && was && holds)
        level = active;
    else if (now)
        level = part_level(s, model, s.meshes + s.models[step_record(s, inst, near).model].mesh, near, reach);
    bool relevel = ((active ^ st.part_level) & PART_LEVEL_MASK) != 0;
    st.part_level = active | (level << PART_LEVEL_NEXT_SHIFT);
    st.rt_flags = (flags & ~(RT_ANIMATED | RT_WAS_ANIMATED | RT_RELEVEL | RT_STOOD_IN)) | (now ? RT_ANIMATED : 0) | (was ? RT_WAS_ANIMATED : 0)
        | (relevel ? RT_RELEVEL : 0) | (aside ? RT_STOOD_IN : 0);
}
