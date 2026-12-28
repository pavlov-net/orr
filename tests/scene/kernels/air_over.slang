// The scene's air over points on the ground, or as trees there feel it.
#include "orr_root.h"
import orr_scene;

struct Root
{
    SceneRoot* scene;
    float2* points; // `count`: x and z in render space
    float2* winds;  // of each
    uint count;
    uint trees;     // whether trees feel it
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float2 p = root.points[id.x];
    root.winds[id.x] = air_at(root.scene.air, float3(p.x, 0.0, p.y), root.trees != 0);
}
