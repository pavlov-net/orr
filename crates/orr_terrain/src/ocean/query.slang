// Reads the water above points of the chart back for the CPU: one thread per point.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.ocean.waves;

struct Root
{
    OceanGpu* ocean;
    // m of the chart along x and z from the viewer's point.
    float2* points;
    OceanSample* samples;
    uint count;
    uint _pad0;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.count)
        root.samples[id.x] = ocean_sample(root.ocean, root.points[id.x]);
}
