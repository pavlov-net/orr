// Poses the copies of a skinned pool from the frame's job list, in scene compute before orr
// skins. A copy's model-space joint transforms live in the pool's own buffer from frame to
// frame. `sample` blends the clips of the jobs that sample into each joint's transform
// relative to its parent, and `chain` takes those into model space. A copy posed on the CPU
// has its model-space transforms copied into the buffer before these run, and a copy whose
// pose holds keeps what the buffer has. `palette` then writes every job's entries of the
// GPU-written palette group from the buffer, for each of the rig's pieces, so each entry is
// written every frame and the group's previous transforms are last frame's pose.
#include "orr_root.h"
import orr_shaders.math;
import orr_pack.skeleton;
import orr_scene.tables;

// `JobGpu.flags`.
static const uint JOB_SHOWN = 1;    // its entries take its pose; without, they are unset
static const uint JOB_STILL = 2;    // last frame's entries take this frame's too: no motion

// One clip at one time in a blend, as `orr_animation::Sample`.
struct SampleGpu
{
    uint clip;              // its entry in the clip table
    float time;             // s into the clip
    float weight;           // of its fade over the samples before it; not read on the first
    uint _pad;
}

// A resident clip: blob 0 and blob 1 of `orr_pack::clip`.
struct ClipGpu
{
    uint8_t* header;
    uint8_t* samples;
}

// One skinned mesh of the rig: copies of its model, posed by the rig's joints.
struct PieceGpu
{
    uint8_t* skeleton;      // its own skeleton blob, for its inverse binds
    uint* remap;            // per joint of the piece: the rig joint that poses it
    uint palette_first;     // the palette entry of slot 0's joint 0
    uint joints;
    uint entry_first;       // its first entry among a slot's palette entries
    uint _pad;
}

struct PoolGpu
{
    uint8_t* skeleton;      // the rig's skeleton blob
    float3x4* model;        // per slot, per rig joint: its model-space transform
    ClipGpu* clips;         // the rig's clips, as the samples name them
    PieceGpu* pieces;       // in order of `entry_first`, which the last entry of a slot ends
    uint joints;            // rig joints
    uint entries;           // palette entries of one slot, over its pieces
    uint palette_group;
    uint _pad;
}

struct JobGpu
{
    uint slot;
    uint flags;             // JOB_*
    uint first;             // jobs that sample: the first sample
    uint count;             // and how many
}

struct Root
{
    SceneRoot* scene;
    PoolGpu* pool;
    JobGpu* jobs;           // one per row of `sample` and `palette`; those that sample come first
    SampleGpu* samples;
    uint sampled;           // jobs that sample
    uint _pad0;
    uint64_t _pad1;
}
ORR_ROOT(Root);

// Joint `j`'s local transform `s.time` seconds into the clip of `s`.
Trs sample_joint(ClipGpu* clips, SampleGpu s, uint j)
{
    Clip c;
    c.header = clips[s.clip].header;
    c.samples = clips[s.clip].samples;
    return clip_sample(c, s.time, j);
}

// Joint `j`'s local transform from a blend of `count` samples, as
// `orr_animation::PoseArrays::sample` evaluates it on the CPU: the first sample is the pose
// and each later one fades in over the pose so far; no samples give the rest pose.
Trs blend_joint(Skeleton k, ClipGpu* clips, SampleGpu* samples, uint count, uint j)
{
    if (count == 0)
        return skeleton_rest(k, j);
    Trs pose = sample_joint(clips, samples[0], j);
    for (uint i = 1; i < count; i++)
        pose = trs_interpolate(pose, sample_joint(clips, samples[i], j), samples[i].weight);
    return pose;
}

// One thread per rig joint (x) of each job that samples (y).
[shader("compute")]
[numthreads(64, 1, 1)]
void sample(uint3 id: SV_DispatchThreadID)
{
    PoolGpu* pool = root.pool;
    if (id.x >= pool.joints)
        return;
    JobGpu job = root.jobs[id.y];
    Skeleton k;
    k.blob = pool.skeleton;
    Trs local = blend_joint(k, pool.clips, root.samples + job.first, job.count, id.x);
    pool.model[job.slot * pool.joints + id.x] = trs_affine(local);
}

// One thread per job that samples: its joints' transforms into model space, parents first.
[shader("compute")]
[numthreads(64, 1, 1)]
void chain(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.sampled)
        return;
    PoolGpu* pool = root.pool;
    Skeleton k;
    k.blob = pool.skeleton;
    float3x4* model = pool.model + root.jobs[id.x].slot * pool.joints;
    for (uint j = 0; j < pool.joints; j++)
    {
        uint parent = skeleton_parent(k, j);
        float3x4 above = skeleton_root(k);
        if (parent != NO_PARENT)
            above = model[parent];
        model[j] = affine_mul(above, model[j]);
    }
}

// One thread per palette entry of a slot (x) of each job (y).
[shader("compute")]
[numthreads(64, 1, 1)]
void palette(uint3 id: SV_DispatchThreadID)
{
    PoolGpu* pool = root.pool;
    if (id.x >= pool.entries)
        return;
    JobGpu job = root.jobs[id.y];
    uint p = 0;
    while (id.x >= pool.pieces[p].entry_first + pool.pieces[p].joints)
        p++;
    PieceGpu piece = pool.pieces[p];
    uint j = id.x - piece.entry_first;
    float3x4 m = float3x4(float4(0.0), float4(0.0), float4(0.0));
    if ((job.flags & JOB_SHOWN) != 0)
    {
        Skeleton k;
        k.blob = piece.skeleton;
        m = skeleton_palette(k, j, pool.model[job.slot * pool.joints + piece.remap[j]]);
    }
    GroupGpu* group = root.scene.groups + pool.palette_group;
    uint at = piece.palette_first + job.slot * piece.joints + j;
    ((float3x4*)group.current)[at] = m;
    if ((job.flags & JOB_STILL) != 0)
        ((float3x4*)group.previous)[at] = m;
}
