// The surface of a land's tiles at points.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain;

struct Root
{
    HeightTiles* tiles;
    float4* points; // xz in m from the origin, and in z the step to read at
    float4* out;    // the height, the slope and how far slopes stray from it
    uint count;
    uint _pad0;
    int4 origin;    // m
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float4 p = root.points[id.x];
    LandHeight h = tiles_surface(*root.tiles, root.origin.xyz, p.xy, p.z);
    root.out[id.x] = float4(h.height, h.slope, tiles_strays(*root.tiles, root.origin.xyz, p.xy, p.z, h.slope));
}
