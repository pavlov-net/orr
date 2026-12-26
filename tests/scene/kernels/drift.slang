// Places the copies of a group on a square grid about its anchor, the first `moving` of them a little
// off their places by the time.
#include "orr_root.h"
import orr_scene;

struct Root
{
    SceneRoot* scene;
    uint group;
    uint side;       // copies along each side of the grid
    uint moving;
    float time;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

static const float SPACING = 1.5; // m

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= root.side * root.side)
        return;
    float3 at = SPACING * (float3(i % root.side, 0.0, i / root.side) - 0.5 * float3(root.side, 0.0, root.side));
    if (i < root.moving)
        at.y = 0.3 * sin(root.time + float(i));
    float3x4* current = (float3x4*)root.scene.groups[root.group].current;
    current[i] = float3x4(float4(1.0, 0.0, 0.0, at.x), float4(0.0, 1.0, 0.0, at.y), float4(0.0, 0.0, 1.0, at.z));
}
