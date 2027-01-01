import orr_lighting.environment;

public struct Dome : IEnvironment
{
    static float3 radiance(uint64_t data, float3 dir, float3 eye_render, float jitter)
    {
        return float3(4.0, dir.y, 6.0);
    }

    static float3 reference_radiance(uint64_t data, float3 dir, float3 eye_render, uint seed)
    {
        return radiance(data, dir, eye_render, 0.5);
    }

    static float3 baked_radiance(uint64_t data, float3 dir, float3 focus)
    {
        return radiance(data, dir, focus, 0.5);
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
