// The ground of the terrain area's tests: level but for hills where x is above 0, all of it grown but
// for a path along x. Its data is a float4: xyz where the field's space lies in the world, and w how far all of
// the ground is raised, m.
module site;

import orr_terrain;

static const float PATH = 1.5;

public struct PathSite : ISite
{
    static float3 origin(uint64_t data)
    {
        float4 at = ((float4*)data)[0];
        return float3(at.x, at.y - at.w, at.z);
    }

    public static float height(uint64_t data, float2 xz)
    {
        float3 o = origin(data);
        float2 p = o.xz + xz;
        return (p.x < 0.0 ? 0.0 : 1.5 * (1.0 - cos(p.x / 6.0)) * cos(p.y / 9.0)) - o.y;
    }

    public static float2 height_span(uint64_t data, float2 lo, float2 hi)
    {
        float3 o = origin(data);
        return (o.x + hi.x < 0.0 ? float2(0.0) : float2(-3.0, 3.0)) - o.y;
    }

    public static float3 normal(uint64_t data, float2 xz)
    {
        float2 p = origin(data).xz + xz;
        if (p.x < 0.0)
            return float3(0.0, 1.0, 0.0);
        float along_x = 1.5 / 6.0 * sin(p.x / 6.0) * cos(p.y / 9.0);
        float along_z = -1.5 / 9.0 * (1.0 - cos(p.x / 6.0)) * sin(p.y / 9.0);
        return normalize(float3(-along_x, 1.0, -along_z));
    }

    public static Cover cover(uint64_t data, float2 xz)
    {
        Cover c = { abs(origin(data).z + xz.y) < PATH ? 0.0 : 1.0, 1.0, 0.0, 0.5 };
        return c;
    }

    public static float most(uint64_t data, float2 lo, float2 hi)
    {
        float z = origin(data).z;
        return z + lo.y > -PATH && z + hi.y < PATH ? 0.0 : 1.0;
    }
}
