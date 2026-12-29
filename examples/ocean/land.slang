// The ocean example's land: an islet of sand and rock on a level sea floor, and which of the
// example's two layers lies where. Its data is an `int4` of where the origin of the kernels' space
// lies in the world, m.
module land;

import orr_examples.mountains;
import orr_terrain;

// The example's layers, by index.
static const uint SAND = 0;
static const uint ROCK = 1;

// The islet's middle, m in the world.
static const float2 MIDDLE = float2(-70.0, -170.0);

// m over the sea at `p` in the world.
float islet_height(float2 p)
{
    float2 from = p - MIDDLE;
    // Its shores bend in and out.
    float r = length(from) * (1.0 + 0.16 * noise(p / 60.0).x) + 5.0 * noise(p / 23.0 + 3.7).x;
    float high = 12.0 * (1.0 - smoothstep(0.0, 60.0, r)) - 5.0 * smoothstep(48.0, 150.0, r) - 55.0 * smoothstep(100.0, 500.0, r);
    float crags = smoothstep(2.5, 7.0, high);
    return high + crags * (2.4 * noise(p / 11.0 + 8.1).x + 0.8 * noise(p / 3.1).x) + 0.12 * noise(p / 7.0).x;
}

public struct IsletLand : ILand
{
    static LandHeight height(uint64_t data, float2 xz, float step)
    {
        int3 origin = (*(int4*)data).xyz;
        float2 p = xz + float2(origin.xz);
        float d = max(0.5 * step, 0.05);
        LandHeight h;
        h.height = islet_height(p) - float(origin.y);
        h.slope = float2(islet_height(p + float2(d, 0.0)) - islet_height(p - float2(d, 0.0)), islet_height(p + float2(0.0, d)) - islet_height(p - float2(0.0, d))) / (2.0 * d);
        return h;
    }

    static LandCover cover(uint64_t data, LandPoint p)
    {
        int3 origin = (*(int4*)data).xyz;
        float over = p.height + float(origin.y);
        LandCover c = bare_cover();
        float rock = smoothstep(2.5, 4.0, over + 1.5 * noise((p.xz + float2(origin.xz)) / 9.0).x) + 1.0 - smoothstep(0.7, 0.85, p.normal.y);
        rock = saturate(rock);
        c.layers = { SAND, ROCK, 0, 0 };
        c.shares = { 1.0 - rock, rock, 0.0, 0.0 };
        // The waves keep the foot of the beach wet.
        c.wet = 1.0 - smoothstep(0.2, 0.9, over);
        return c;
    }
}
