// Sways the parts of copies whose joints sway in the wind, as NVIDIA's forest sample does in its
// wind simulation mode (vk_forest_ray_tracing, Apache 2.0: forest_shaderio.h
// computeLocalBoneTransform3x4, plant_sway.h). One thread per part of each slot of each range, a
// range in workgroups of its own; each writes its part's transform into the copy's pose block of its
// pose group.
//
// Every joint turns about its pivot by its lean and a sway wave, both scaled by the influence of
// the plants' bend at the copy's root, about the axis across that bend; a part takes the turns of
// its joint and every joint above it. Joints the copy's part level merges into their parents do
// not turn, and the others' amplitudes blend toward what follows the level (`part_level`).
//
// The bend follows the wind with inertia, per cell of the wind's field: a spring pulls it toward
// the air's velocity plus a breeze along the prevailing wind, as NVIDIA's sample bends its plants
// (wind_update.comp.glsl).
//
// Where the joints turn past the angles the cook bounded their merges by, the copy is measured
// as nearer by the largest factor by which any joint passes its bound (`exceed_joints`), counting the
// wind's influence, the chain compensation and the wake, as the paper scales a plant's LOD
// distances (van Antwerpen et al. 2026, §7).
//
// A body brushing through the foliage pushes each joint whose shaft its trail meets aside, the
// trunk hardly at all, and lets it spring back as the trail ages, NVIDIA's sample's player wake
// (player_wake_shaderio.h); a joint's turn by the wind and by the wake add as rotation vectors
// before the turn is clamped.
//
// A copy's turns fade out over the outer half of its animation range, so it stands as it rests
// where it stops taking its pose (`moving_share`).
//
// This runs before the animation pass decides which copies take their pose and at which chain
// step, so it takes the step that pass will and writes a copy wherever that pass may pose it.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_shaders.sampling;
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
    uint settled;      ///< 0 before its first frame
    uint _pad;         ///< zero
}

/// The most points of a wake's trail.
[Host] public static const uint WAKE_POINTS = 24;

/// Where a body brushing through foliage was, `age` s ago (`PlayerWakePoint`).
public struct WakePoint
{
    float4 place;      ///< xyz: its center, render space; w: its reach across, m
    float4 motion;     ///< xyz: the unit direction it moved in; w: its speed over the wake's reference, at most 2
    float age;         ///< s
    float half_height; ///< its reach up and down from its center, m
    float _pad0;       ///< padding
    float _pad1;       ///< padding
}

/// A body's trail through foliage this frame, and how the foliage answers it (`PlayerWake`).
public struct WakeGpu
{
    float4 lo;                 ///< xyz: the low corner of every point's reach, render space; w: the push's strength
    float4 hi;                 ///< xyz: the high corner
    uint count;                ///< points
    float recovery_frequency;  ///< Hz of the springback's swing
    float recovery_damping;    ///< per s of its decay
    float most_push;           ///< radians a joint turns at most
    float depth_exponent;      ///< the trunk's gate: relative depth to this power
    float overshoot;           ///< how far the springback swings past rest, as a share
    float _pad0;               ///< padding
    float _pad1;               ///< padding
    WakePoint points[WAKE_POINTS];
}

// Slots whose copies sway.
struct WindRange
{
    uint first; // the first slot
    uint count; // slots
    uint parts; // threads per slot: the most parts of its copies' meshes
    uint _pad0;
}

struct WindRoot
{
    SceneRoot* scene;
    float2* field;       // the air's velocity per field cell, world x and z, x-major; null: `wind` everywhere
    SeenView* views;     // `view_count`: each view's last render of the scene
    WindBend* bend;      // per field cell; one without a field
    WakeGpu* wake;       // null: none
    WindRange* ranges;   // `range_count`
    uint* slots_end;     // per range, the slots of those up to it
    uint* groups_end;    // per range, the workgroups `sway` gives those up to it
    uint range_count;
    uint slots;          // in every range
    uint groups;         // workgroups of `sway` in every range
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
// its pull, m/s, and the share of its velocity it keeps per step (wind_update.comp.glsl).
static const float BEND_SPRING = 3.0;
static const float BEND_DAMPING = 1.8;
static const float BEND_STRETCH = 5.0;
static const float BEND_KEEP = 0.995;
// The wind influence the cook bounds a model's merges at (orr_cook's `WIND_INFLUENCE`, NVIDIA's
// sample's `getDefaultWindInfluence`): a speed of 0.4 at half influence at 2.
static const float NOMINAL_WIND = 0.4 / 2.4;
static const float LARGEST_FLOAT = 3.4028235e38;
// The longest step the bend takes in one frame, s: the spring diverges past about 0.7 s, and a
// pause or hitch makes a frame's time arbitrarily long (`WindVk::update`).
static const float MOST_BEND_STEP = 0.5;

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

// Steps each cell's bend by the frame's time, at most `MOST_BEND_STEP`, toward the air's velocity
// plus the breeze: a spring-damper, which a new bend starts settled on (`updateWindGrids`,
// `initializeGrids`). A paused frame, of no time, leaves it be.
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
    float dt = min(root.scene.delta_time, MOST_BEND_STEP);
    // A paused frame holds the bend as it stands.
    if (b.settled != 0 && !(dt > 0.0))
        return;
    if (b.settled == 0)
    {
        b.deflection = target;
        b.velocity = float2(0.0);
        b.settled = 1;
        root.bend[c] = b;
        return;
    }
    float2 apart = target - b.deflection;
    float far = length(apart);
    float spring = far > BEND_STRETCH ? BEND_SPRING * BEND_STRETCH / far : BEND_SPRING;
    float2 acceleration = spring * apart - BEND_DAMPING * b.velocity;
    b.velocity = b.velocity * BEND_KEEP + acceleration * dt;
    b.deflection += b.velocity * dt;
    root.bend[c] = b;
}

// sin(2 pi t / period + phase) at `time` in a 1000 s cycle, the period snapped to a whole number
// of them in a cycle (`getSwayWave`).
float sway_wave(float time, float period, float phase)
{
    float cycles = max(round(1000.0 / period), 1.0);
    return sin(time * cycles * (2.0 * PI / 1000.0) + phase);
}

// The floats per entry of `MeshGpu.joint_motion`.
static const uint JOINT_MOTION_FLOATS = 6;

// A joint's lean, sway and still sway at part level `level` of `mesh`, or none where the level
// merges it into its parent.
float3 joint_motion(MeshGpu* mesh, uint level, uint joint)
{
    uint at = level * mesh.motion_joints + joint;
    if (level >= mesh.motion_level_count || joint >= mesh.motion_joints || mesh.survivors[at] != joint)
        return float3(0.0);
    float* m = mesh.joint_motion + JOINT_MOTION_FLOATS * at;
    return float3(m[0], m[1], m[2]);
}

// The far end of a joint's shaft at part level `level` of `mesh`, mesh space.
float3 shaft_end(MeshGpu* mesh, uint level, uint joint)
{
    float* m = mesh.joint_motion + JOINT_MOTION_FLOATS * (level * mesh.motion_joints + joint) + 3;
    return float3(m[0], m[1], m[2]);
}

// Chain compensation of `mesh`'s joints' turns (`getBoneChainCompensation`).
float chain_compensation(MeshGpu* mesh)
{
    return mesh.deepest_joint < LEAST_COMPENSATED_DEPTH
        ? 1.0
        : clamp(REFERENCE_CHAIN / (float(mesh.deepest_joint) + 1.0), 1.0, MOST_COMPENSATION);
}

// Depth `depth` of a joint of `mesh` over its deepest joint's, at most 1.
float relative_depth(MeshGpu* mesh, uint depth)
{
    return mesh.deepest_joint == 0 ? 1.0 : min(float(depth) / float(mesh.deepest_joint), 1.0);
}

// The springback of a wake point `age` s old: a damped swing, its part past rest scaled by the
// wake's overshoot (`playerWakeEnvelope`).
float wake_envelope(WakeGpu* w, float age)
{
    float e = exp(-w.recovery_damping * age) * cos(2.0 * PI * w.recovery_frequency * age);
    return e >= 0.0 ? e : e * w.overshoot;
}

// The signed strength with which wake point `p` pushes a shaft from `a` to `b`, render space, and
// its unit direction; 0 out of its reach (`playerWakePointPush`).
float wake_point_push(WakeGpu* w, WakePoint p, float3 a, float3 b, out float3 dir)
{
    dir = float3(0.0);
    // The reach is an upright ellipsoid; scaling y makes it a sphere.
    float radius = p.place.w;
    float3 squash = float3(1.0, radius / max(p.half_height, 1e-3), 1.0);
    float3 sa = a * squash;
    float3 ab = (b - a) * squash;
    float3 center = p.place.xyz * squash;
    float along = dot(ab, ab);
    float t = along > 1e-8 ? saturate(dot(center - sa, ab) / along) : 0.0;
    float distance = length(center - (sa + t * ab));
    if (distance >= radius)
        return 0.0;
    float falloff = 1.0 - smoothstep(0.0, radius, distance);
    // Away from the body, trusted less near its line of travel, blended with that travel.
    float3 away = lerp(a, b, t) - p.place.xyz;
    float apart = length(away);
    float3 away_dir = apart > 1e-5 ? away / apart : p.motion.xyz;
    float confidence = smoothstep(0.0, 0.35 * radius, apart);
    float3 blended = away_dir * confidence + p.motion.xyz * (0.5 * saturate(p.motion.w));
    float blend_length = length(blended);
    if (blend_length < 1e-4)
        return 0.0;
    dir = blended / blend_length;
    return falloff * p.motion.w * min(blend_length, 1.0) * wake_envelope(w, p.age);
}

// The wake's push on a shaft from `a` to `b`, render space: its points' directions averaged by
// their strengths, as long as the strongest (`playerWakeAccumulate`, `playerWakeResolve`).
float3 wake_push(WakeGpu* w, float3 a, float3 b)
{
    float3 weighted = float3(0.0);
    float total = 0.0;
    float peak = 0.0;
    for (uint i = 0; i < min(w.count, WAKE_POINTS); i++)
    {
        float3 dir;
        float strength = wake_point_push(w, w.points[i], a, b, dir);
        if (strength == 0.0)
            continue;
        weighted += dir * strength;
        total += abs(strength);
        if (abs(strength) > abs(peak))
            peak = strength;
    }
    return total < 1e-6 ? float3(0.0) : weighted / total * abs(peak);
}

// Whether a copy placed by `pl` with mesh-space bounds `lo` to `hi` may meet the wake.
bool near_wake(WakeGpu* w, Placement pl, float3 lo, float3 hi)
{
    float3 center;
    float3 half;
    placed_box(pl, lo, hi, center, half);
    return all(center + half >= w.lo.xyz) && all(center - half <= w.hi.xyz);
}

// The radians by which wake `w` turns joint `joint` of relative depth `relative` at part level
// `level` of `mesh`, on a copy placed by `pl` with chain compensation `compensation`, gated off
// toward the trunk (`playerWakeRotationVector`), and in `along` the push on its shaft, world x
// and z; 0 where the wake does not meet the shaft.
float wake_angle(WakeGpu* w, MeshGpu* mesh, uint level, uint joint, float relative, Placement pl, float compensation, out float2 along)
{
    float3 push = wake_push(w, place(pl, mesh.joints[joint].pivot), place(pl, shaft_end(mesh, level, joint)));
    along = push.xz;
    float pushed = length(along);
    if (pushed <= 1e-4)
        return 0.0;
    return min(pushed * w.lo.w * pow(relative, w.depth_exponent) * compensation, w.most_push);
}

// The share of its turns that a copy `distance` m from the nearest focus shows: all of them to half
// its animation range, none from the range on, and all of them in a scene without a focus.
float moving_share(SceneRoot* s, InstanceGpu inst, float distance)
{
    if (s.focus_count == 0)
        return 1.0;
    float range = instance_animation_range(inst);
    return distance < range ? 1.0 - smoothstep(0.5, 1.0, distance / range) : 0.0;
}

// The wake where it may meet a copy of `model` placed by `pl`, else null.
WakeGpu* wake_over(ModelGpu* model, Placement pl)
{
    if (root.wake == nullptr || !near_wake(root.wake, pl, model.bounds_min, model.bounds_max))
        return nullptr;
    return root.wake;
}

// Per slot of the ranges, before `exceed_joints`: starts the measure of its copy's joints
// (`RunStateGpu.exceed`) where some may turn past the angles the cook bounds its merges by. Without
// the wake none does at an influence of NOMINAL_WIND or less, which is at most 1:
// (lean + sway + still) * influence stays under (lean + sway) * NOMINAL_WIND + still.
[shader("compute")]
[numthreads(64, 1, 1)]
void exceed(uint3 group: SV_GroupID, uint3 lane: SV_GroupThreadID)
{
    uint t = grid_index(group) * 64 + lane.x;
    if (t >= root.slots)
        return;
    uint r = upper_bound(root.slots_end, root.range_count, t);
    uint slot = root.ranges[r].first + (r > 0 ? t - root.slots_end[r - 1] : t);
    SceneRoot* s = root.scene;
    InstanceGpu base = s.instances[slot];
    if (base.flags == 0 || (base.flags & INSTANCE_SKINNED) != 0 || base.pose_group == 0)
        return;
    ModelGpu* model = s.models + base.model;
    Placement pl;
    if ((model.chain_flags & CHAIN_RUNS) == 0 || !focus_placement(s, s.groups + base.group, base.group_index, 0, pl))
        return;
    float share = moving_share(s, base, copy_distance(s, model, pl));
    float strength = influence(length(root.bend[cell_at(pl.translation)].deflection)) * share;
    // A state no writer measured this frame reads as 0 (`run_exceed`).
    if (share == 0.0 || (wake_over(model, pl) == nullptr && strength <= NOMINAL_WIND))
        return;
    RunStateGpu* run = take_run_state(s, s.slot_state + slot);
    if (run == nullptr)
        return;
    run.exceed = 0;
    run.exceed_frame = s.frame_index;
}

// The slot lane `lane` of workgroup `g` of a grid with a thread per part of each slot of each range
// works on, its part and how many threads the slot has; false past its range's last.
bool part_thread(uint g, uint lane, out uint slot, out uint part, out uint parts)
{
    slot = 0;
    part = 0;
    parts = 0;
    if (g >= root.groups)
        return false;
    uint r = upper_bound(root.groups_end, root.range_count, g);
    WindRange range = root.ranges[r];
    uint t = (r > 0 ? g - root.groups_end[r - 1] : g) * 64 + lane;
    slot = range.first + t / range.parts;
    part = t % range.parts;
    parts = range.parts;
    return t < range.count * range.parts;
}

// Before `sway`, on its threads: how far the joints of the copies `exceed` picked turn past the
// angles the cook bounds their merges by (`RunStateGpu.exceed`), by which `sway` and the animation
// pass measure them (`exceeded_reach`). A joint turns by its lean and sway times the wind's
// influence and the chain compensation, plus the wake's push, at most MOST_TURN, all times
// `moving_share`; the cook bounds its turn by its lean and sway at NOMINAL_WIND plus its still sway,
// times the same compensation. Every joint counts, at the finest part level, which merges none: the
// joints a coarser level merges lose the motion they would have there. A copy's threads share its
// joints, which may outnumber its parts.
[shader("compute")]
[numthreads(64, 1, 1)]
void exceed_joints(uint3 group: SV_GroupID, uint3 lane: SV_GroupThreadID)
{
    uint slot, part, parts;
    if (!part_thread(grid_index(group), lane.x, slot, part, parts))
        return;
    SceneRoot* s = root.scene;
    RunStateGpu* run = run_state(s, s.slot_state[slot].runs);
    if (run == nullptr || run.exceed_frame != s.frame_index)
        return;
    InstanceGpu base = s.instances[slot];
    ModelGpu* model = s.models + base.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    Placement pl;
    if (part >= mesh.motion_joints || !focus_placement(s, s.groups + base.group, base.group_index, 0, pl))
        return;
    float strength = influence(length(root.bend[cell_at(pl.translation)].deflection));
    WakeGpu* wake = wake_over(model, pl);
    float compensation = chain_compensation(mesh);
    float share = moving_share(s, base, copy_distance(s, model, pl));
    float most = 1.0;
    for (uint joint = part; joint < mesh.motion_joints; joint += parts)
    {
        float3 a = joint_motion(mesh, 0, joint);
        float turn = (a.x + a.y + a.z) * strength * compensation;
        if (wake != nullptr)
        {
            float2 along;
            uint depth = (mesh.joints[joint].packed >> 16) & 0xff;
            turn += wake_angle(wake, mesh, 0, joint, relative_depth(mesh, depth), pl, compensation, along);
        }
        turn = min(turn, MOST_TURN) * share;
        float bound = ((a.x + a.y) * NOMINAL_WIND + a.z) * compensation;
        // A joint the cook bounds at no turn, which only the wake turns, passes it by any turn.
        if (turn > most * bound)
            most = bound > 0.0 ? turn / bound : LARGEST_FLOAT;
    }
    if (most > 1.0)
        InterlockedMax(run.exceed, asuint(most - 1.0));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sway(uint3 group: SV_GroupID, uint3 lane: SV_GroupThreadID)
{
    uint slot, part, parts;
    if (!part_thread(grid_index(group), lane.x, slot, part, parts))
        return;
    SceneRoot* s = root.scene;
    InstanceGpu base = s.instances[slot];
    if (base.flags == 0 || (base.flags & INSTANCE_SKINNED) != 0 || base.pose_group == 0)
        return;
    SlotStateGpu* st = s.slot_state + slot;
    ModelGpu* model = s.models + base.model;
    Placement pl;
    if (!focus_placement(s, s.groups + base.group, base.group_index, 0, pl))
        return;
    // Most copies of a range may lie past where the animation pass poses any.
    if (s.focus_count != 0 && copy_distance(s, model, pl) > instance_animation_range(base) * ANIMATION_HYSTERESIS)
        return;
    float2 wind = root.bend[cell_at(pl.translation)].deflection;
    float speed = length(wind);
    float strength = influence(speed);
    // How far its joints pass their bounds, as `exceed_joints` found and the animation pass reads it.
    RunStateGpu* runs = run_state(s, st.runs);
    float distance;
    float reach = copy_reach(s, root.views, root.view_count, model, pl, run_exceed(s, runs), distance);
    // Where the animation pass may pose the copy.
    if (s.focus_count != 0 && !pose_in_reach(base, model, distance, reach, ANIMATION_HYSTERESIS))
        return;
    // The step the animation pass gives the copy this frame, whose pose block this writes.
    SlotStateGpu now = *st;
    uint step;
    uint fade;
    frame_chain_step(s, now, model, true, reach, distance, step, fade);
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

    // The part level the animation pass takes this frame, and what its amplitudes blend toward.
    uint word = frame_part_level(s, model, mesh, *st, near, reach);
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

    float compensation = chain_compensation(mesh);
    WakeGpu* wake = wake_over(model, pl);
    float share = moving_share(s, base, distance);

    uint joint = mesh.survivors[level * mesh.motion_joints + mesh.parts[part - mesh.first_animated].joint];
    float3x4 m = float3x4(float4(1, 0, 0, 0), float4(0, 1, 0, 0), float4(0, 0, 1, 0));
    while (share > 0.0 && joint != JOINT_NO_PARENT)
    {
        JointRestGpu rest = mesh.joints[joint];
        if (mesh.survivors[level * mesh.motion_joints + joint] == joint)
        {
            float3 own = joint_motion(mesh, level, joint);
            float3 after = next != nullptr ? joint_motion(next, next_level, joint) : float3(0.0);
            float3 a = lerp(own, after, blend) * compensation;
            uint depth = (rest.packed >> 16) & 0xff;
            bool leaf = (rest.packed & JOINT_LEAF) != 0;
            float relative = relative_depth(mesh, depth);
            uint h = wang_hash(block + joint + depth);
            float r0 = float(h & 0xffff) / 65536.0;
            float r1 = float(h >> 16) / 65536.0;
            float r3 = 0.5 * (r0 + r1);
            if (r0 == 0.0 && r1 == 0.0)
                r0 = 1.0;
            float period = depth == 0 ? 6.0 + r3 * 3.0 : leaf ? 1.2 + r3 * 0.6 : 4.0 - relative * 2.0 + r3;
            float phase = (r0 + r1) * PI + float(block & 0xff) * 0.1;
            float angle = sway_wave(root.time, period, phase) * (a.y + a.z) * strength + a.x * lean_on;
            // The wake turns the joint sideways by the push on its shaft, gated off toward the
            // trunk (`playerWakeRotationVector`); both turns add as rotation vectors.
            float3 turn = axis * angle;
            if (wake != nullptr)
            {
                float2 pushed;
                float push_angle = wake_angle(wake, mesh, level, joint, relative, pl, compensation, pushed);
                if (push_angle > 0.0)
                {
                    float3 push_along = mul(to_mesh, float3(pushed.x, 0.0, pushed.y));
                    turn += unit_direction(cross(up, push_along - up * dot(push_along, up)), axis) * push_angle;
                }
            }
            float turned = length(turn);
            if (turned > 1e-6)
            {
                float half_angle = 0.5 * min(turned, MOST_TURN) * share;
                float3x3 r = quat_to_matrix(float4(turn / turned * sin(half_angle), cos(half_angle)));
                m = affine_mul(affine(r, rest.pivot - mul(r, rest.pivot)), m);
            }
        }
        joint = rest.packed & 0xffff;
    }
    ((float3x4*)poses.current)[index] = m;
}
