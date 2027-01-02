// Copies joints of a skinned pool's poses out for the CPU: one thread per joint.
#include "orr_root.h"

// A joint's model-space transform, and the frame that wrote it: a frame can be lost after it is
// recorded, and then the memory holds what an earlier one wrote.
struct JointGpu
{
    float4 rows[3];
    uint64_t frame;
    uint64_t _pad;
}

struct Root
{
    float3x4* model;        // the pool's, per slot, per rig joint
    uint* joints;           // the entries of `model` to read
    JointGpu* read;
    uint64_t frame;
    uint count;
    uint _pad0;
    uint64_t _pad1;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float3x4 m = root.model[root.joints[id.x]];
    JointGpu joint;
    joint.rows[0] = m[0];
    joint.rows[1] = m[1];
    joint.rows[2] = m[2];
    joint.frame = root.frame;
    joint._pad = 0;
    root.read[id.x] = joint;
}
