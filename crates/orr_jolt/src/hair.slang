// Hair on the way between the last two steps of its simulation. One thread for each vertex.
#include "orr_root.h"

struct Root
{
    float3* before;    // the vertices after the last two steps, in the space of the hair
    float3* after;
    float3* shown;     // what the scene reads, at the size that the groom has in its model
    float3* previous;  // last frame
    float to_model;    // from the size of the hair
    float t;           // of the way from `before` to `after`
    uint vertex_count;
    uint moved;        // 0 shows no motion
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= root.vertex_count)
        return;
    float3 at = lerp(root.before[i], root.after[i], root.t) * root.to_model;
    root.previous[i] = root.moved != 0 ? root.shown[i] : at;
    root.shown[i] = at;
}
