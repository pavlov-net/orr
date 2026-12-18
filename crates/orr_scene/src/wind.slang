// Sways the parts of copies whose joints sway in the wind, as NVIDIA's forest sample does in its
// wind simulation mode (vk_forest_ray_tracing, Apache 2.0: forest_shaderio.h
// computeLocalBoneTransform3x4, plant_sway.h). One thread per part of each slot of a range; each
// writes its part's transform into the copy's pose block of its pose group.
//
// Every joint turns about its pivot by its lean and a sway wave, both scaled by the influence of
// the plants' bend at the copy's root, about the axis across that bend; a part takes the turns of
// its joint and every joint above it. Joints the copy's part level merges into their parents do
// not turn, and the others' amplitudes blend toward what follows the level (`part_level`).
//
// The bend follows the wind with inertia, per cell of the wind's field: a spring pulls it toward
// the air's velocity plus a breeze along the prevailing wind, as NVIDIA's sample bends its plants
// (wind_update.comp.glsl). Its peak, which decays slowly, brings copies in strong gusts nearer
// (`windy_reach`).
//
// This runs before the animation pass decides which copies take their pose and at which chain
// step, so it takes the step that pass will and writes a copy wherever that pass may pose it.
#include "orr_root.h"
import orr_shaders.math;
import orr_scene.tables;
import orr_scene.hit;
import orr_scene.visibility;
import orr_scene.foliage;

/// The plants' bend toward the wind in a cell of the wind's field, which the sway writer keeps
/// from frame to frame: all zero before its first.
public struct WindBend
{
    float2 deflection; ///< the bend, a speed, world x and z, m/s
    float2 velocity;   ///< how fast it changes
    float peak;        ///< the bend's largest length lately, m/s
    uint settled;      ///< 0 before its first frame
}

struct WindRoot
{
    SceneRoot* scene;
    float2* field;       // the air's velocity per field cell, world x and z, x-major; null: `wind` everywhere
    SeenView* views;     // `view_count`: each view's last render of the scene
    WindBend* bend;      // per field cell; one without a field
    uint first;          // the first slot
    uint count;          // slots
    uint parts;          // threads per slot: the most parts of its copies' meshes
    uint view_count;
    uint size_x;         // field cells along x; 1 without a field
    uint size_z;         // field cells along z; 1 without a field
    float cell;          // m per field cell edge
    float time;          // s, in a 1000 s cycle
    float4 wind;         // xy: the prevailing wind; zw: the field's corner, x and z in the frame of
                         // the scene's first focus
}
ORR_ROOT(WindRoot);

// Wind speed to influence, half at 2 (`getWindInfluence`).
float influence(float speed)
{
    return speed / (speed + 2.0);
}

// The most a joint turns, radians.
static const float MOST_TURN = 0.3;
// Chains shorter than this bend more, up to `MOST_COMPENSATION` times; none shallower than
// `LEAST_COMPENSATED_DEPTH` (`getBoneChainCompensation`).
static const float REFERENCE_CHAIN = 12.0;
static const float MOST_COMPENSATION = 4.0;
static const uint LEAST_COMPENSATED_DEPTH = 2;

// The share of the prevailing wind plants bend to beside the air, NVIDIA's sample's ambient breeze
// (`breezeStrength`).
static const float BREEZE = 0.15;
// The bend's spring, per s^2, its damping, per s, the bend past which the spring weakens to keep
// its pull, m/s, the share of its velocity it keeps per step, and the share of the peak a frame
// keeps (wind_update.comp.glsl, `m_windLodDecayRate`).
static const float BEND_SPRING = 3.0;
static const float BEND_DAMPING = 1.8;
static const float BEND_STRETCH = 5.0;
static const float BEND_KEEP = 0.995;
static const float PEAK_KEEP = 0.98;

// The field cell of render-space point `p`, as NVIDIA's sample reads its grid
// (`getWindGridLocationForPlant`): 0 without a field.
uint cell_at(float3 p)
{
    if (root.field == nullptr)
        return 0;
    int2 hi = int2(root.size_x, root.size_z) - 1;
    int2 c = clamp(int2(floor((p.xz - root.wind.zw) / root.cell)), int2(0), hi);
    return c.y * root.size_x + c.x;
}

// Steps each cell's bend by the frame's time toward the air's velocity plus the breeze: a
// spring-damper, which a new bend starts settled on (`updateWindGrids`, `initializeGrids`).
[shader("compute")]
[numthreads(64, 1, 1)]
void bend(uint3 group: SV_GroupID, uint3 lane: SV_GroupThreadID)
{
    uint c = grid_index(group) * 64 + lane.x;
    if (c >= root.size_x * root.size_z)
        return;
    float2 air = root.field == nullptr ? root.wind.xy : root.field[c];
    float2 target = air + root.wind.xy * BREEZE;
    WindBend b = root.bend[c];
    if (b.settled == 0)
    {
        b.deflection = target;
        b.velocity = float2(0.0);
        b.peak = length(target);
        b.settled = 1;
        root.bend[c] = b;
        return;
    }
    float2 apart = target - b.deflection;
    float far = length(apart);
    float spring = far > BEND_STRETCH ? BEND_SPRING * BEND_STRETCH / far : BEND_SPRING;
    float2 acceleration = spring * apart - BEND_DAMPING * b.velocity;
    float dt = root.scene.delta_time;
    b.velocity = b.velocity * BEND_KEEP + acceleration * dt;
    b.deflection += b.velocity * dt;
    b.peak = max(b.peak * PEAK_KEEP, length(b.deflection));
    root.bend[c] = b;
}

// Thomas Wang's integer hash, which the sample seeds each joint's period and phase with.
uint wang_hash(uint seed)
{
    seed = (seed ^ 61) ^ (seed >> 16);
    seed *= 9;
    seed = seed ^ (seed >> 4);
    seed *= 0x27d4eb2d;
    return seed ^ (seed >> 15);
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
void sway(uint3 group: SV_GroupID, uint3 lane: SV_GroupThreadID)
{
    uint t = grid_index(group) * 64 + lane.x;
    if (t >= root.count * root.parts)
        return;
    uint slot = root.first + t / root.parts;
    uint part = t % root.parts;
    SceneRoot* s = root.scene;
    InstanceGpu base = s.instances[slot];
    if (base.flags == 0 || (base.flags & INSTANCE_SKINNED) != 0 || base.pose_group == 0)
        return;
    SlotStateGpu* st = s.slot_state + slot;
    ModelGpu* model = s.models + base.model;
    Placement pl;
    if (!focus_placement(s, s.groups + base.group, base.group_index, 0, pl))
        return;
    WindBend bent = root.bend[cell_at(pl.translation)];
    float2 wind = bent.deflection;
    float speed = length(wind);
    float strength = influence(speed);
    // The animation pass takes the copy's chain step and part level by them.
    if (part == 0)
    {
        st.wind = strength;
        st.gust = bent.peak;
    }

    float distance;
    float reach = windy_reach(s, model, copy_reach(s, root.views, root.view_count, model, pl, distance), strength, bent.peak);
    // The step the animation pass gives the copy this frame, whose pose block this writes.
    SlotStateGpu now = *st;
    uint step;
    uint fade;
    frame_chain_step(now, model, true, reach, distance, step, fade);
    now.chain_step = uint8_t(step);
    now.fade = uint8_t(fade);
    uint near = chain_near(now);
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
    if (poses.current == nullptr || index >= poses.count)
        return;

    // Where the animation pass may pose the copy.
    if (s.focus_count != 0 && !pose_in_reach(base, model, distance, reach, ANIMATION_HYSTERESIS))
        return;

    // The part level the animation pass takes this frame, and what its amplitudes blend toward.
    uint word = frame_part_level(st.part_level >> PART_LEVEL_NEXT_SHIFT, chain_near(*st) != near);
    uint level = min(word & PART_LEVEL_MASK, mesh.motion_level_count - 1);
    float blend = float((word >> PART_LEVEL_BLEND_SHIFT) & 0xff) / 255.0;
    MeshGpu* next = mesh;
    uint next_level = level + 1;
    if ((word & PART_LEVEL_TO_REST) != 0)
    {
        next = nullptr;
    }
    else if ((word & PART_LEVEL_TO_STEP) != 0 && near < chain_last(model))
    {
        next = s.meshes + s.models[model.chain[near]].mesh;
        next_level = 0;
    }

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
            uint h = wang_hash(block + joint + depth);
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
