// The land of the terrain area's tests: level ground where x < 0, and past it hills 3 m high whose
// crests lie 38 m apart, a second layer lying past z = 0; or a rippled slope all of the second layer; or
// straight slopes that meet in ridges and valleys.
// Or its layers are mixed, under water that stands to a height of 5 cm.
module land;

import orr_shaders.abi;
import orr_shaders.math;
import orr_terrain;

// `ground.rs`'s `land` in Rust.
public struct Place
{
    float2 at;   // m: the ground's origin from where the land's x and z are 0
    float slope; // how much it rises per m along x; 0 for the hills, under 0 for the ridges
    float mixed; // under 1, how much of the ground the second of two layers has; 1 for two bedrocks that meet where x is -10, 2 for four layers
}

public struct HillyLand : ILand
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
        if (place.slope < 0.0)
        {
            // A triangle wave 8 m long and 0.3 m high to either side, each of its waves as much lower as
            // `step` blurs it.
            for (uint k = 1; k < 32; k += 2)
            {
                float wave = 0.25 * PI * float(k);
                float high = 2.4 / (PI * PI * float(k * k)) * exp(-0.1 * wave * wave * step * step);
                h.height += high * cos(wave * p.y);
                h.slope.y -= high * wave * sin(wave * p.y);
            }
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
        if (place.mixed > 0.0)
        {
            c.layers = { 0, 1, 2, 3 };
            float past = saturate(0.5 + 0.1 * (p.xz.x + place.at.x + 10.0));
            c.shares = place.mixed < 1.0 ? float4(1.0 - place.mixed, place.mixed, 0.0, 0.0) : place.mixed == 1.0 ? float4(0.0, 0.0, 1.0 - past, past) : float4(0.3, 0.3, 0.25, 0.15);
            c.grass.density = 1.0;
            c.water = place.mixed < 1.0 ? c.water : 0.05 - p.height;
            return c;
        }
        c.shares[place.slope > 0.0 || p.xz.y + place.at.y > 0.0 ? 1 : 0] = 1.0;
        return c;
    }
}
