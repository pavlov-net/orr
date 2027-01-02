// The land of the terrain area's tests: level ground where x < 0, and past it hills 3 m high whose
// crests lie 38 m apart, a second layer lying past z = 0; or a rippled slope all of the second layer;
// or level ground that drops within 0.25 m where x > 0. Or its layers are mixed, under water that
// stands to a height of 5 cm.
module land;

import orr_shaders.abi;
import orr_shaders.math;
import orr_terrain;

// `ground.rs`'s `land` in Rust.
public struct Place
{
    float2 at;   // m: the ground's origin from where the land's x and z are 0
    float slope; // how much it rises per m along x; 0 for the hills, and under 0 how far the land drops
    float mixed; // under 1, how much of the ground the second of two layers has; 1 for two bedrocks that meet where x is -10, 2 for four layers
}

// m: how wide the drop is.
static const float DROP = 0.25;

// How far the land of the drop has fallen, summed up to `x`.
float fall(float x)
{
    float within = clamp(x, 0.0, DROP);
    return 0.5 * within * within / DROP + max(x - DROP, 0.0);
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
            // Read over twice the step to each side, as far as a height map's splines reach.
            float2 ends = p.x + max(2.0 * step, 1e-3) * float2(-1.0, 1.0);
            float2 fallen = float2(fall(ends.x), fall(ends.y));
            float2 steep = saturate(ends / DROP);
            h.height = -place.slope * (fallen.x - fallen.y) / (ends.y - ends.x);
            h.slope.x = -place.slope * (steep.x - steep.y) / (ends.y - ends.x);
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
