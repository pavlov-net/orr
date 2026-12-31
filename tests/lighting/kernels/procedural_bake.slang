// The environment bake with a procedural sky: a gradient over a darker ground and a hot
// spot of 3 deg radius.
#include "orr_root.h"
import orr_lighting.environment;
// The kernel it stands in for holds the mask's constant in its interface.
import orr_lighting.specialize;

public struct ProceduralSky : IEnvironment
{
    static float3 radiance(uint64_t data, float3 dir, float3 eye_render, float jitter)
    {
        float3 sky = float3(600.0, 800.0, 1000.0) * (0.3 + 0.7 * max(dir.y, 0.0));
        float3 ground = float3(150.0, 120.0, 90.0);
        float3 c = dir.y >= 0.0 ? sky : ground;
        float3 spot = normalize(float3(0.4, 0.5, -0.6));
        if (dot(dir, spot) > cos(radians(3.0)))
            c += float3(20000.0, 18000.0, 15000.0);
        return c;
    }

    static float3 reference_radiance(uint64_t data, float3 dir, float3 eye_render, uint seed)
    {
        return radiance(data, dir, eye_render, 0.5);
    }

    static float3 baked_radiance(uint64_t data, float3 dir, float3 focus)
    {
        return ProceduralSky.radiance(data, dir, focus, 0.5);
    }

    static float medium_end(uint64_t data, float3 origin, float3 dir, out float3 ground)
    {
        ground = float3(0.0);
        return 0.0;
    }

    static float light_share(uint64_t data, uint light)
    {
        return 0.0;
    }
}

ORR_ROOT(BakeRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID, uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    bake_environment<ProceduralSky>(root, id.xy, lane, group.y * (root.size / 8) + group.x);
}
