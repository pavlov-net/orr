// The medium link point.
module media;

public struct MediumPoint
{
    float3 sigma_s;
    float3 sigma_t;
    float3 emission;
    float phase_parameter;
    float3 phase_share;
}

public struct MediumLayer
{
    float3 radiance;
    float3 transmittance;
    float distance;
    float3 moved;
}

public MediumLayer no_layer()
{
    return { float3(0.0), float3(1.0), 0.0, float3(0.0) };
}

public interface IMedium
{
    static MediumPoint sample(uint64_t data, float3 p_render);
    static float3 phase(uint64_t data, MediumPoint m, float cos_theta);
    static float3 multiple_scattering(uint64_t data, float3 p_render, float3 dir_to_light, float3 dir);
    static float3 transmittance(uint64_t data, float3 origin, float3 dir, float t);
    static float3 light_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin);
    static float2 step(uint64_t data, float3 origin, float3 dir, float t, uint i, uint n, float jitter);
    static float distance(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float depth);
    static float3 sample_phase(uint64_t data, MediumPoint m, float3 dir, float3 u, out float pdf);
    static float phase_pdf(uint64_t data, MediumPoint m, float cos_theta);
    static MediumLayer layer(uint64_t data, float3 origin, float3 dir, float t, float spread, float4 jitter);
    static float3 light_through(uint64_t data, float3 origin, float3 to_light)
    {
        return float3(1.0);
    }
    static float flight(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float u, uint seed, out float3 passed)
    {
        float s = This.distance(data, origin, dir, t_max, channel, -log(1.0 - u));
        passed = This.transmittance(data, origin, dir, min(s, t_max));
        return s;
    }
    static MediumPoint flight_point(uint64_t data, float3 p_render)
    {
        return This.sample(data, p_render);
    }
    static float3 flight_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin)
    {
        return This.light_scattering(data, m, p_render, to_light, dir, view_origin);
    }
    static float3 flight_through(uint64_t data, float3 origin, float3 dir, float t)
    {
        return float3(1.0);
    }
}

public struct NoMedium : IMedium
{
    static MediumPoint sample(uint64_t data, float3 p_render)
    {
        return {};
    }

    static float3 phase(uint64_t data, MediumPoint m, float cos_theta)
    {
        return float3(0.0);
    }

    static float3 multiple_scattering(uint64_t data, float3 p_render, float3 dir_to_light, float3 dir)
    {
        return float3(0.0);
    }

    static float3 transmittance(uint64_t data, float3 origin, float3 dir, float t)
    {
        return float3(1.0);
    }

    static float3 light_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin)
    {
        return float3(0.0);
    }

    static float2 step(uint64_t data, float3 origin, float3 dir, float t, uint i, uint n, float jitter)
    {
        return even_step(t, i, n, jitter);
    }

    static float distance(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float depth)
    {
        return asfloat(0x7f800000u);
    }

    static float3 sample_phase(uint64_t data, MediumPoint m, float3 dir, float3 u, out float pdf)
    {
        pdf = 0.0;
        return dir;
    }

    static float phase_pdf(uint64_t data, MediumPoint m, float cos_theta)
    {
        return 0.0;
    }

    static MediumLayer layer(uint64_t data, float3 origin, float3 dir, float t, float spread, float4 jitter)
    {
        return no_layer();
    }
}

public float2 even_step(float t, uint i, uint n, float jitter)
{
    float dt = t / float(n);
    return float2((float(i) + jitter) * dt, dt);
}
