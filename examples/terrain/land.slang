// The terrain example's land: mountains (`shaders/mountains.slang`) and which of the example's four
// layers lies where.
module land;

import orr_examples.mountains;
import orr_terrain;

// The example's layers, by index.
static const uint SOIL = 0;
static const uint MEADOW = 1;
static const uint GRAVEL = 2;
static const uint ROCK = 3;

public struct Land : ILand
{
    static LandHeight height(uint64_t data, float2 xz, float step)
    {
        Mountains* g = (Mountains*)data;
        float2 p = xz + float2(g.origin_x, g.origin_z);
        float e = max(0.5 * step, 0.04);
        LandHeight h = LandHeight();
        float at = mountain_surface(p, step);
        h.height = at - float(g.origin_y);
        h.slope = float2(mountain_surface(p + float2(e, 0.0), step) - at, mountain_surface(p + float2(0.0, e), step) - at) / e;
        return h;
    }

    static LandCover cover(uint64_t data, LandPoint p)
    {
        Mountains* g = (Mountains*)data;
        float2 at = p.xz + float2(g.origin_x, g.origin_z);
        float up = p.normal.y;
        float broad = noise(at / 47.0).x;
        float fine = noise(at / 9.0 + 4.1).x;
        LandCover c = bare_cover();
        // Rock where it is too steep for anything to lie, stones that fell off it under it, and
        // grass where soil gathers.
        float rock = smoothstep(0.80, 0.68, up + 0.06 * fine);
        float scree = (1.0 - rock) * smoothstep(0.93, 0.84, up + 0.05 * broad);
        float rest = (1.0 - rock) * (1.0 - scree);
        float grown = smoothstep(-0.25, 0.15, broad + 0.5 * fine);
        c.layers = { SOIL, MEADOW, GRAVEL, ROCK };
        c.shares = { rest * (1.0 - grown), rest * grown, scree, rock };
        // The hollows stay damp, and the lowest hold water.
        float hollow = smoothstep(0.05, -0.35, broad) * smoothstep(0.97, 0.995, up);
        c.wet = hollow;
        c.water = lerp(-1.0, 0.012, hollow);
        return c;
    }
}
