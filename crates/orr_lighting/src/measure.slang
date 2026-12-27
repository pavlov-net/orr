// Adds up a view's radiance over frames, for measuring what its paths' estimate is off by and how
// noisy a frame is.
#include "orr_root.h"
import orr_color.luminance;
import orr_shaders.abi;
import orr_scene.view;

struct Root
{
    ViewConstants* view;
    RWImage2D<float4> radiance;
    uint width;
    uint height;
    uint _pad1;
    float4* sums;                // radiance, and its squared luminance
    float4* last;
    uint count;                  // frames before this one
    uint _pad0;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(8, 8, 1)]
void add(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.width || id.y >= root.height)
        return;
    uint i = id.y * root.width + id.x;
    ViewConstants* v = root.view;
    float3 c = root.radiance.get()[id.xy].rgb / v.exposure[v.exposure_slot].pre_exposure;
    float l = luminance_rec2020(c);
    float4 before = root.count == 0 ? float4(0.0) : root.sums[i];
    root.sums[i] = before + float4(c, l * l);
    root.last[i] = float4(c, 1.0);
}
