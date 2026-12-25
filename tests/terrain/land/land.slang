// The land of the terrain area's tests: level ground where x < 0, and past it hills 3 m high whose
// crests lie 38 m apart, a second layer lying past z = 0; or a rippled slope all of the second layer.
module land;

import orr_shaders.abi;
import orr_shaders.math;
import orr_terrain;

// `ground.rs`'s `land` in Rust.
public struct Place
{
    float2 at;   // m: the ground's origin from where the land's x and z are 0
    float slope; // how much it rises per m along x; 0 for the hills
    float _pad;
}

public struct Land : ILand
{
    static LandHeight height(uint64_t data, float2 xz, float step)
    {
        LandHeight h = LandHeight();
        Place* place = (Place*)data;
        float2 p = xz + place.at;
        if (place.slope > 0.0)
        {
            float2 waves = 2.0 * PI / float2(0.1, 0.13);
            float high = 0.004 * (1.0 - smoothstep(0.02, 0.05, step));
            h.height = place.slope * p.x + high * (sin(waves.x * p.x) + sin(waves.y * p.y));
            h.slope = float2(place.slope, 0.0) + high * waves * cos(waves * p);
            return h;
        }
        if (p.x < 0.0)
            return h;
        float2 a = p / float2(6.0, 9.0);
        h.height = 1.5 * (1.0 - cos(a.x)) * cos(a.y);
        h.slope = 1.5 * float2(sin(a.x) * cos(a.y) / 6.0, (cos(a.x) - 1.0) * sin(a.y) / 9.0);
        return h;
    }

    static LandCover cover(uint64_t data, LandPoint p)
    {
        LandCover c = bare_cover();
        c.layers[1] = 1;
        Place* place = (Place*)data;
        c.shares[place.slope > 0.0 || p.xz.y + place.at.y > 0.0 ? 1 : 0] = 1.0;
        return c;
    }
}
