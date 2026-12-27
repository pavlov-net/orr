// The ground the grass's kernels ask: the type an app links as its `Site` (`LinkPoint::Site`), or
// where it links none, level ground at the field's origin with grass everywhere, of the palette's
// first entry.
module level_site;

import orr_terrain.grass.inputs;

public struct LevelSite : ISite
{
    static float height(uint64_t data, float2 xz)
    {
        return 0.0;
    }

    static float2 height_span(uint64_t data, float2 lo, float2 hi)
    {
        return float2(0.0);
    }

    static float3 normal(uint64_t data, float2 xz)
    {
        return float3(0.0, 1.0, 0.0);
    }

    static Cover cover(uint64_t data, float2 xz)
    {
        Cover c = { 1.0, 1.0, 0.0, 0.5 };
        return c;
    }

    static float most(uint64_t data, float2 lo, float2 hi)
    {
        return 1.0;
    }
}

public extern struct Site : ISite = LevelSite;
