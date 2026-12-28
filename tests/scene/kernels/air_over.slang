// The scene's air over points on the ground, as what trails it by a given lag feels it.
#include "orr_root.h"
import orr_scene;

struct Root
{
    SceneRoot* scene;
    AirGpu* air;    // the scene's, once `trail` has run
    float2* points; // `count`: x and z in render space
    float2* winds;  // of each
    uint count;
    float lag;      // `AirGpu.lag`
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

// Before `main`: takes the scene's air with the lag.
[shader("compute")]
[numthreads(1, 1, 1)]
void trail()
{
    AirGpu air = *root.scene.air;
    air.lag = root.lag;
    *root.air = air;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float2 p = root.points[id.x];
    root.winds[id.x] = air_at(root.air, float3(p.x, 0.0, p.y));
}
