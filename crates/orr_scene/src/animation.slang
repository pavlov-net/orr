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
// its still distance. The raster poses the clusters of animated parts of these copies; the
// PTLAS kernels give the traced ones part runs. A posed copy of a pixel chain also takes a part
// level for the next frame (`part_level`): its sway writer, which runs before this pass, writes
// its pose for it, and the PTLAS kernels group its parts by it then. A pixel chain's copy the
// views met in fewer than COVERAGE_PIXELS pixels last frame (`count_pixel`) keeps its step and
// part level while it traces as one instance, and its part run keeps its pose (RT_UNSEEN).
//
// A page's aggregate stands in for the page's PAGE_COPY_AGGREGATED copies where a pixel spans its
// `GroupGpu.aggregate_error` at its nearest point (the measure of a pixel chain, without wind),
// as NVIDIA's forest sample switches a group of plants to its merged proxy, without hysteresis.
// The aggregate decides each frame, and it and the copies take the decision it made the frame
// before (`stands_in`), so both sides switch on one frame; the side that stands aside takes
// RT_STOOD_IN, and the raster and ray tracing leave it out. The copies' last frame drawn counts
// as the aggregate's, so a page out of every view takes its aggregate 8 times nearer.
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

// The step at `distance` m without hysteresis.
uint fresh_step(ModelGpu* model, float distance)
{
    uint n = min(model.chain_count, CHAIN_STEPS - 1);
    uint k = 0;
    while (k < n && distance >= model.chain_distance[k])
        k++;
    return k;
}

// The step at `distance` m for a copy at step `current`.
uint chain_step_at(ModelGpu* model, uint current, float distance)
{
    uint n = min(model.chain_count, CHAIN_STEPS - 1);
    uint k = current;
    while (k < n && distance > model.chain_distance[k] * CHAIN_HYSTERESIS)
        k++;
    while (k > 0 && distance < model.chain_distance[k - 1])
        k--;
    return k;
}

// The step the copy takes this frame and its fade, from what it held. A copy that `holds` keeps
// its step but where the fresh one is two or more finer, and then goes one finer than that.
void decide_step(ModelGpu* model, float distance, bool holds, inout uint step, inout uint fade)
{
    if ((model.chain_flags & (CHAIN_PIXELS | CHAIN_POSED)) != 0)
    {
        // Steps a chain switches without a fade; a pixel chain without hysteresis too.
        uint held = step & CHAIN_STEP_MASK;
        bool lost = (step & CHAIN_SEEN) == 0 || held > min(model.chain_count, CHAIN_STEPS - 1);
        uint next = lost || (model.chain_flags & CHAIN_PIXELS) != 0 ? fresh_step(model, distance) : chain_step_at(model, held, distance);
        if (holds && !lost)
            next = next + 1 < held ? next + 1 : held;
        step = next | CHAIN_SEEN;
        fade = 0;
        return;
    }
    bool seen = (step & CHAIN_SEEN) != 0;
    uint to = step & CHAIN_STEP_MASK;
    uint from = (step >> CHAIN_FROM_SHIFT) & CHAIN_STEP_MASK;
    uint n = min(model.chain_count, CHAIN_STEPS - 1);
    if (!seen || to > n)
    {
        // A copy seen for the first time, or whose chain lost its step, takes its step now.
        step = fresh_step(model, distance) | CHAIN_SEEN;
        fade = 0;
        return;
    }
    // A fade from a step the chain lost ends on the step it fades to, which keeps its
    // hysteresis. Outside a fade `from` is 0.
    if (from > n)
        fade = 0;
    if (fade != 0)
        fade = fade + 1 >= CHAIN_FADE_FRAMES ? 0 : fade + 1;
    uint next = chain_step_at(model, to, distance);
    if (next != to)
    {
        if (fade != 0 && next == from)
        {
            from = to;
            fade = CHAIN_FADE_FRAMES - fade;
        }
        else
        {
            // Past a fade's halfway point the step it fades to is the one that stays.
            from = fade != 0 && fade < CHAIN_FADE_FRAMES / 2 ? from : to;
            fade = from != next ? 1 : 0;
        }
        to = next;
    }
    step = to | (fade != 0 ? from << CHAIN_FROM_SHIFT : 0) | CHAIN_SEEN;
}

// Whether the page aggregate with slot state `aggregate` stands in for its copies this frame: what
// it decided last frame.
bool stands_in(SceneRoot* s, SlotStateGpu* aggregate)
{
    return ((aggregate.stands >> ((s.frame_index + 1) & 1)) & 1) != 0;
}

// Whether the copy in `slot` with record `inst` of group `g` stands aside for its page's aggregate,
// or, as that aggregate, for its copies; the aggregate also decides for the next frame here.
bool stood_in(SceneRoot* s, uint slot, InstanceGpu inst, GroupGpu* g, SlotStateGpu* st, ModelGpu* model, bool placed, Placement pl)
{
    if (g.format != GROUP_QUANTIZED_PAGE || g.aggregate_error <= 0.0)
        return false;
    if (inst.group_index + 1 == g.count)
    {
        bool stood = stands_in(s, st);
        // The aggregate is the step past the proxy: only a pixel chain of the copies' model, by its
        // page's first record, takes it.
        ModelGpu* copies = s.models + s.instances[slot - inst.group_index].model;
        float distance;
        bool stands = placed && (copies.chain_flags & CHAIN_PIXELS) != 0
            && copy_reach(s, *st, model, pl, distance) >= g.aggregate_error;
        uint now = s.frame_index & 1;
        st.stands = (stands ? 1u << now : 0u) | (stood ? 1u << (now ^ 1) : 0u);
        return !stood;
    }
    if ((inst.page_flags & PAGE_COPY_AGGREGATED) == 0)
        return false;
    SlotStateGpu* aggregate = s.slot_state + (slot - inst.group_index + g.count - 1);
    if (stands_in(s, aggregate))
        return true;
    InterlockedMax(aggregate.last_visible_frame, st.last_visible_frame);
    return false;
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
    bool pixels = (model.chain_flags & CHAIN_PIXELS) != 0;
    bool aside = stood_in(s, slot, inst, g, st, model, placed, pl);

    // The pixels the views met a pixel chain's copy in last frame. One they met in fewer than
    // COVERAGE_PIXELS keeps the pose of its held part run, and, traced as one instance, its step
    // and part level.
    uint met = st.pixels & 0xffff;
    st.pixels = met << 16;
    bool unseen = pixels && met < COVERAGE_PIXELS;
    bool single = !was || st.part_count <= 1;

    uint step = st.chain_step;
    uint fade = st.fade;
    if (placed && model.chain_count > 0)
    {
        decide_step(model, pixels ? reach : distance, unseen && single, step, fade);
    }
    else
    {
        step = 0;
        fade = 0;
    }
    st.chain_step = uint8_t(step);
    st.fade = uint8_t(fade);

    uint near = chain_near(*st);
    bool posable = near == 0 || step_posed(s, model, model.chain[near - 1]);
    if (placed && !aside && inst.pose_group != 0 && mesh.animated_parts > 0 && posable)
    {
        float hysteresis = was ? ANIMATION_HYSTERESIS : 1.0;
        float range = instance_animation_range(inst) * hysteresis;
        now = !focus || (distance <= range && (!pixels || reach <= model.still_distance * hysteresis));
    }
    uint active = st.part_level >> PART_LEVEL_NEXT_SHIFT;
    uint level = 0;
    if (now && was && unseen && single)
        level = active;
    else if (now)
        level = part_level(s, model, s.meshes + s.models[step_record(s, inst, near).model].mesh, near, reach);
    bool relevel = ((active ^ st.part_level) & PART_LEVEL_MASK) != 0;
    st.part_level = active | (level << PART_LEVEL_NEXT_SHIFT);
    st.rt_flags = (flags & ~(RT_ANIMATED | RT_WAS_ANIMATED | RT_RELEVEL | RT_UNSEEN | RT_STOOD_IN)) | (now ? RT_ANIMATED : 0) | (was ? RT_WAS_ANIMATED : 0)
        | (relevel ? RT_RELEVEL : 0) | (unseen ? RT_UNSEEN : 0) | (aside ? RT_STOOD_IN : 0);
}
