// Sways the parts of copies whose joints sway in the wind, as NVIDIA's forest sample does in its
// wind simulation mode (vk_forest_ray_tracing, Apache 2.0: forest_shaderio.h
// computeLocalBoneTransform3x4, forest_3_register_plants.comp.glsl, forest_6_write_instances.comp.glsl,
// plant_sway.h). One thread per part of each slot of a range; each writes its part's transform
// into the copy's pose block of its pose group.
//
// Every joint turns about its pivot by its lean and a sway wave, both scaled by the wind's
// influence at the copy's root, about the axis across the wind; a part takes the turns of its
// joint and every joint above it. A copy takes the part level of its mesh at its pixel chain
// measure, scaled down in wind stronger than the cook's (`DEFAULT_INFLUENCE`), and blends each
// joint's amplitudes toward the level after it, the first level of the next chain step, or none
// where the copy stops swaying first. Joints a level merges into their parents do not turn; a
// part on one moves with the joint it merged into.
//
// The animation pass decides which copies take their pose after scene compute, so a copy is
// written wherever that pass may pose it: inside its animation range and still distance, with
// hysteresis, while its nearer step is the model or a posed step.
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.random;
import orr_scene.tables;
import orr_scene.hit;

struct WindRoot
{
    SceneRoot* scene;
    float2* field;       // wind per field cell, world x and z, x-major; null: `wind` everywhere
    uint first;          // the first slot
    uint count;          // slots
    uint parts;          // threads per slot: the most parts of its copies' meshes
    uint _pad0;
    uint size_x;         // field cells along x
    uint size_z;         // field cells along z
    float cell;          // m per field cell edge
    float time;          // s, in a 1000 s cycle
    float4 wind;         // xy: the wind where there is no field; zw: the field's corner, x and z in
                         // the frame of the scene's first focus
    float motion_pixels; // a part level's budget, pixels
    uint _pad1;
    uint _pad2;
    uint _pad3;
}
ORR_ROOT(WindRoot);

// Wind speed to influence, half at 2 (`getWindInfluence`).
float influence(float speed)
{
    return speed / (speed + 2.0);
}

// The influence part levels are made for (`getDefaultWindInfluence`).
static const float DEFAULT_INFLUENCE = 0.4 / 2.4;
// The most a joint turns, radians.
static const float MOST_TURN = 0.3;
// Chains shorter than this bend more, up to `MOST_COMPENSATION` times; none shallower than
// `LEAST_COMPENSATED_DEPTH` (`getBoneChainCompensation`).
static const float REFERENCE_CHAIN = 12.0;
static const float MOST_COMPENSATION = 4.0;
static const uint LEAST_COMPENSATED_DEPTH = 2;
static const float FAR = 3.402823466e38;

// The wind at render-space point `p`, world x and z.
float2 wind_at(float3 p)
{
    uint2 size = uint2(root.size_x, root.size_z);
    if (root.field == nullptr)
        return root.wind.xy;
    float2 at = (p.xz - root.wind.zw) / root.cell - 0.5;
    float2 lo = floor(at);
    float2 f = at - lo;
    int2 hi = int2(size) - 1;
    int2 a = clamp(int2(lo), int2(0), hi);
    int2 b = clamp(int2(lo) + 1, int2(0), hi);
    float2 w00 = root.field[a.y * size.x + a.x];
    float2 w10 = root.field[a.y * size.x + b.x];
    float2 w01 = root.field[b.y * size.x + a.x];
    float2 w11 = root.field[b.y * size.x + b.x];
    return lerp(lerp(w00, w10, f.x), lerp(w01, w11, f.x), f.y);
}

// sin(2 pi t / period + phase) at `time` in a 1000 s cycle, the period snapped to a whole number
// of them in a cycle (`getSwayWave`).
float sway_wave(float time, float period, float phase)
{
    float cycles = max(round(1000.0 / period), 1.0);
    return sin(time * cycles * (2.0 * PI / 1000.0) + phase);
}

// A joint's lean, sway and still sway at part level `level` of `mesh`, or none where the level
// merges it into its parent.
float3 joint_motion(MeshGpu* mesh, uint level, uint joint)
{
    uint at = level * mesh.motion_joints + joint;
    if (level >= mesh.motion_level_count || joint >= mesh.motion_joints || mesh.survivors[at] != joint)
        return float3(0.0);
    return float3(mesh.joint_motion[3 * at], mesh.joint_motion[3 * at + 1], mesh.joint_motion[3 * at + 2]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sway(uint3 id: SV_DispatchThreadID)
{
    // Rows of 65535 groups of 64, as the dispatch lays them out.
    uint t = id.y * (65535 * 64) + id.x;
    if (t >= root.count * root.parts)
        return;
    uint slot = root.first + t / root.parts;
    uint part = t % root.parts;
    SceneRoot* s = root.scene;
    InstanceGpu base = s.instances[slot];
    if (base.flags == 0 || (base.flags & INSTANCE_SKINNED) != 0 || base.pose_group == 0)
        return;
    SlotStateGpu st = s.slot_state[slot];
    ModelGpu* model = s.models + base.model;
    uint near = chain_near(st);
    if (near > 0 && !step_posed(s, model, model.chain[near - 1]))
        return;
    InstanceGpu inst = step_record(s, base, near);
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    if (mesh.motion_joints == 0 || part < mesh.first_animated || part >= mesh.first_animated + mesh.animated_parts)
        return;
    GroupGpu* poses = s.groups + inst.pose_group;
    uint variant = min(inst.variant & 0xff, max(uint(inst.pose_variants), 1u) - 1);
    uint block = inst.pose_index + inst.group_index * uint(inst.pose_stride) + variant;
    uint index = block * mesh.part_count + part;
    Placement pl;
    if (poses.current == nullptr || index >= poses.count || !focus_placement(s, s.groups + inst.group, inst.group_index, 0, pl))
        return;

    // Where the animation pass may pose the copy.
    float distance;
    float reach = copy_reach(s, st, model, pl, distance);
    bool pixels = (model.chain_flags & CHAIN_PIXELS) != 0;
    float still = pixels ? model.still_distance : FAR;
    if (s.focus_count != 0 && (distance > instance_animation_range(base) * ANIMATION_HYSTERESIS || reach > still * ANIMATION_HYSTERESIS))
        return;

    float2 wind = wind_at(pl.translation);
    float speed = length(wind);
    float strength = influence(speed);

    // The part level and the blend toward what follows it. Copies in stronger wind than the
    // levels are made for take a finer one.
    float scaled = reach * DEFAULT_INFLUENCE / max(DEFAULT_INFLUENCE, strength);
    float budget = max(root.motion_pixels, 1e-6);
    uint level = 0;
    while (level + 1 < mesh.motion_level_count && mesh.motion_levels[level + 1] / budget <= scaled)
        level++;
    float start = mesh.motion_levels[level] / budget;
    float end = still;
    MeshGpu* next = mesh;
    uint next_level = level + 1;
    if (next_level < mesh.motion_level_count)
    {
        end = min(end, mesh.motion_levels[next_level] / budget);
    }
    else if (pixels && near < min(model.chain_count, CHAIN_STEPS - 1))
    {
        end = min(end, model.chain_distance[near]);
        uint after = model.chain[near];
        next = nullptr;
        if (step_posed(s, model, after))
            next = s.meshes + s.models[after].mesh;
        next_level = 0;
    }
    else
    {
        next = nullptr;
    }
    // Past the still distance the copy stops: its amplitudes blend toward none.
    if (end >= still)
        next = nullptr;
    float blend = end > start && end < FAR ? saturate((scaled - start) / (end - start)) : 0.0;

    // The wind across the copy in mesh space: the axis a joint turns about to lean downwind.
    float3x3 to_mesh = linear_inverse(pl.linear);
    float3 up = unit_direction(mul(to_mesh, float3(0, 1, 0)), float3(0, 1, 0));
    float3 along = mul(to_mesh, float3(wind.x, 0.0, wind.y));
    float3 axis = unit_direction(cross(up, along - up * dot(along, up)), float3(1, 0, 0));
    float lean_on = speed > 0.001 ? strength : 0.0;

    float compensation = mesh.deepest_joint < LEAST_COMPENSATED_DEPTH
        ? 1.0
        : clamp(REFERENCE_CHAIN / (float(mesh.deepest_joint) + 1.0), 1.0, MOST_COMPENSATION);

    uint joint = mesh.survivors[level * mesh.motion_joints + mesh.parts[part - mesh.first_animated].joint];
    float3x4 m = float3x4(float4(1, 0, 0, 0), float4(0, 1, 0, 0), float4(0, 0, 1, 0));
    while (joint != JOINT_NO_PARENT)
    {
        JointRestGpu rest = mesh.joints[joint];
        if (mesh.survivors[level * mesh.motion_joints + joint] == joint)
        {
            float3 own = joint_motion(mesh, level, joint);
            float3 after = next != nullptr ? joint_motion(next, next_level, joint) : float3(0.0);
            float3 a = lerp(own, after, blend) * compensation;
            uint depth = (rest.packed >> 16) & 0xff;
            bool leaf = (rest.packed & JOINT_LEAF) != 0;
            float relative = mesh.deepest_joint == 0 ? 1.0 : min(float(depth) / float(mesh.deepest_joint), 1.0);
            uint h = pcg(block + joint + depth);
            float r0 = float(h & 0xffff) / 65536.0;
            float r1 = float(h >> 16) / 65536.0;
            float r3 = 0.5 * (r0 + r1);
            if (r0 == 0.0 && r1 == 0.0)
                r0 = 1.0;
            float period = depth == 0 ? 6.0 + r3 * 3.0 : leaf ? 1.2 + r3 * 0.6 : 4.0 - relative * 2.0 + r3;
            float phase = (r0 + r1) * PI + float(block & 0xff) * 0.1;
            float angle = sway_wave(root.time, period, phase) * (a.y + a.z) * strength + a.x * lean_on;
            angle = clamp(angle, -MOST_TURN, MOST_TURN);
            float3x3 r = quat_to_matrix(float4(axis * sin(0.5 * angle), cos(0.5 * angle)));
            m = affine_mul(affine(r, rest.pivot - mul(r, rest.pivot)), m);
        }
        joint = rest.packed & 0xffff;
    }
    ((float3x4*)poses.current)[index] = m;
}
