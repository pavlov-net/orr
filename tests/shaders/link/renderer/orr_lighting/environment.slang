// The environment link point.
module environment;

public interface IEnvironment
{
    static float3 radiance(uint64_t data, float3 dir, float3 eye_render, float jitter);
    static float3 reference_radiance(uint64_t data, float3 dir, float3 eye_render, uint seed);
    static float3 baked_radiance(uint64_t data, float3 dir, float3 focus);
    static float medium_end(uint64_t data, float3 origin, float3 dir, out float3 ground);
    static float light_share(uint64_t data, uint light);
}

public struct EnvironmentMap : IEnvironment
{
    static float3 radiance(uint64_t data, float3 dir, float3 eye_render, float jitter)
    {
        return float3(1.0);
    }

    static float3 reference_radiance(uint64_t data, float3 dir, float3 eye_render, uint seed)
    {
        return float3(1.0);
    }

    static float3 baked_radiance(uint64_t data, float3 dir, float3 focus)
    {
        return float3(1.0);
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
