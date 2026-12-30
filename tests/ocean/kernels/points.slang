// Reads the ocean's surface at points of its chart, as its surface shades them.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.ocean.waves;

public struct PointGpu
{
    float2 slope;
    float2 unresolved;
    float height;
    float foam;
}

struct Root
{
    OceanGpu* ocean;
    // m from the viewer's point.
    float2* points;
    PointGpu* out;
    uint count;
    float footprint;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    OceanPoint p = ocean_point(root.ocean, root.points[id.x], root.footprint);
    PointGpu o;
    o.slope = p.slope;
    o.unresolved = p.unresolved;
    o.height = p.offset.y;
    o.foam = p.foam;
    root.out[id.x] = o;
}
