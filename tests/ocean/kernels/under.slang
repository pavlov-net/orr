// The chart under points of the world, as the surface on a mesh finds it.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.ocean.waves;

public struct WorldGpu
{
    int3 cell;
    float3 offset;
}

public struct UnderGpu
{
    float2 at;
    float3 along_x;
    float3 up;
    float3 along_z;
}

struct Root
{
    OceanGpu* ocean;
    // In cells of 1 m.
    WorldGpu* points;
    UnderGpu* out;
    uint count;
    uint _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    WorldGpu p = root.points[id.x];
    OceanUnder u = ocean_under(root.ocean, p.cell, p.offset);
    UnderGpu o;
    o.at = u.at;
    o.along_x = u.along_x;
    o.up = u.up;
    o.along_z = u.along_z;
    root.out[id.x] = o;
}
