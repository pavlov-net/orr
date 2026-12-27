// The site the crate builds its own kernels with: level ground at the field's origin, grass
// everywhere, the palette's first entry.
module site;

import orr_terrain;

public struct Site : ISite
{
    public static float height(uint64_t data, float2 xz)
    {
        return 0.0;
    }

    public static float2 height_span(uint64_t data, float2 lo, float2 hi)
    {
        return float2(0.0);
    }

    public static float3 normal(uint64_t data, float2 xz)
    {
        return float3(0.0, 1.0, 0.0);
    }

    public static Cover cover(uint64_t data, float2 xz)
    {
        Cover c = { 1.0, 1.0, 0.0, 0.5 };
        return c;
    }

    public static float most(uint64_t data, float2 lo, float2 hi)
    {
        return 1.0;
    }
}
