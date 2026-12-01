// orr_lighting's `ray_origin` over a batch of surface points.
#include "orr_root.h"
import orr_lighting.path;
import orr_lighting.shadow;

struct OriginCase
{
    float3 position;
    uint policy;
    float3 plane_point;
    uint _pad;
    float3 geometric_normal;
    float error;
    float3 dir;
    float scale;
}

struct Root
{
    OriginCase* cases;
    float4* origins;
    uint count;
    uint _pad0;
    uint64_t _pad1;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    OriginCase c = root.cases[id.x];
    SurfaceOrigin o = surface_origin(c.position, c.plane_point, c.geometric_normal, c.policy, c.error, c.scale);
    root.origins[id.x] = float4(ray_origin(c.position, c.geometric_normal, c.dir, o), 0.0);
}
