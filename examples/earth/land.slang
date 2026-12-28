// The earth example's land: the ground and the sea floor under its ocean. Its data is a `HeightMap` over
// the ocean's chart, whose own point (0, 0) is the origin of the space that the kernels ask in.
module land;

import orr_terrain;

public struct CoastLand : ILand
{
    static LandHeight height(uint64_t data, float2 xz, float step)
    {
        return height_surface(*(HeightMap*)data, int3(0), xz, step);
    }

    static LandCover cover(uint64_t data, LandPoint p)
    {
        return bare_cover();
    }
}
