// The land the crate builds its own ground kernels with: level ground at the ground's origin under
// its first layer.
module land;

import orr_terrain;

public struct Land : ILand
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
