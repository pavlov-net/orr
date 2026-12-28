// What the clearings of a field of grass leave of it at points of its ground.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.grass.blades;

struct Root
{
    Field* field;
    float4* points; // where the ground lies, and how tall the grass is there, m
    float2* left;   // as `clearings_at` gives it
    uint count;
    uint _pad0;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float4 p = root.points[id.x];
    root.left[id.x] = clearings_at(root.field, p.xyz, p.w);
}
