// The slot gains a local sampler's lookup table gives, against a scan of its slots.
#include "orr_root.h"
import orr_scene.lights;
import orr_lighting.light_sampling;

struct Root
{
    LocalLights* local;
    // Per query: a feedback id, then a position in it.
    uint2* queries;
    // Queries whose gain differs from the scan's, bit for bit.
    uint* mismatches;
    uint count;
    uint _pad0;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void gains(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    uint2 q = root.queries[id.x];
    LocalLights* local = root.local;
    float expected = 0.0;
    for (uint k = 0; k < min(local.count, LOCAL_LIGHTS); k++)
    {
        LocalLight l = local.lights[k];
        if (l.id == q.x && q.y - l.first < l.count)
            expected = l.gain;
    }
    if (asuint(local_gain(local, q.x, q.y)) != asuint(expected))
        InterlockedAdd(root.mismatches[0], 1);
}
