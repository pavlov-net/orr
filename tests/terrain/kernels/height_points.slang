// A height map's surface at points.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain;

struct Root
{
    HeightMap* map;
    float4* points; // xz in m from the origin, the step to read at in z, and half the side of a square in w
    float4* out;    // the height, the slope and how far slopes stray from TILT
    float2* spans;  // the lowest and the highest over the square
    int4 origin;    // m
}
ORR_ROOT(Root);

// `height_map.rs`'s in Rust.
static const float2 TILT = float2(0.3, -0.7);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    float4 p = root.points[id.x];
    LandHeight h = height_surface(*root.map, root.origin.xyz, p.xy, p.z);
    root.out[id.x] = float4(h.height, h.slope, height_strays(*root.map, root.origin.xyz, p.xy, p.z, TILT));
    root.spans[id.x] = height_span(*root.map, root.origin.xyz, p.xy - p.w, p.xy + p.w);
}
