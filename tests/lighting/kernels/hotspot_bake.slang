// The environment bake with a dim sky and a hot spot of 0.5 deg diameter, centered on a point
// the bake samples so that the baked map holds it.
#include "orr_root.h"
import orr_lighting.environment;
// The kernel it stands in for holds the mask's constant in its interface.
import orr_lighting.specialize;

public struct HotSpot : IEnvironment
{
    static float3 radiance(uint64_t data, float3 dir, float3 eye_render, float jitter)
    {
        float3 c = dir.y >= 0.0 ? float3(200.0, 250.0, 300.0) * (0.4 + 0.6 * dir.y)
                                : float3(50.0, 45.0, 40.0);
        if (dot(dir, hot_spot()) > cos(radians(0.25)))
            c += float3(250000.0, 240000.0, 230000.0);
        return c;
    }

    static float3 reference_radiance(uint64_t data, float3 dir, float3 eye_render, uint seed)
    {
        return radiance(data, dir, eye_render, 0.5);
    }

    static float3 baked_radiance(uint64_t data, float3 dir, float3 focus)
    {
        return HotSpot.radiance(data, dir, focus, 0.5);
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

// A sample point of texel (100, 60) of the 256^2 bake.
public float3 hot_spot()
{
    return equal_area_to_dir((float2(100.0, 60.0) + 0.25) / 256.0);
}

ORR_ROOT(BakeRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID, uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    bake_environment<HotSpot>(root, id.xy, lane, group.y * (root.size / 8) + group.x);
}
