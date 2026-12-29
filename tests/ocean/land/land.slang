// The land of the ocean area's tests: a plane that rises along x.
module land;

import orr_terrain;

// `statistics.rs`'s `Slope` in Rust.
public struct Slope
{
    float2 at;    // m: the land's space's origin from where the slope's x and z are 0
    float height; // m: how high the land lies there over that origin
    float rise;   // m per m along x
}

public struct SlopingLand : ILand
{
    static LandHeight height(uint64_t data, float2 xz, float step)
    {
        Slope* s = (Slope*)data;
        LandHeight h = { s.height + s.rise * (xz.x + s.at.x), float2(s.rise, 0.0) };
        return h;
    }

    static LandCover cover(uint64_t data, LandPoint p)
    {
        LandCover c = bare_cover();
        c.shares[0] = 1.0;
        return c;
    }
}
