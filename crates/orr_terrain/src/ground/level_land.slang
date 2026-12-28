// The land the ground's kernels ask: the type an app links as its `Land` (`LinkPoint::Land`), or
// where it links none, level ground at the ground's origin under its first layer.
module level_land;

import orr_terrain.ground.land_inputs;

public struct LevelLand : ILand
{
    static LandHeight height(uint64_t data, float2 xz, float step)
    {
        return LandHeight();
    }

    static LandCover cover(uint64_t data, LandPoint p)
    {
        LandCover c = bare_cover();
        c.shares[0] = 1.0;
        return c;
    }
}

public extern struct Land : ILand = LevelLand;
