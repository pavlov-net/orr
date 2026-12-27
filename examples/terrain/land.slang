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

public struct MountainLand : ILand
{
    static LandHeight height(uint64_t data, float2 xz, float step)
    {
        Mountains* g = (Mountains*)data;
        float3 at = mountain_surface(xz + float2(g.origin_x, g.origin_z), step);
        return { at.x - float(g.origin_y), at.yz };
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
        float rock = 1.0 - smoothstep(0.68, 0.80, up + 0.06 * fine);
        float scree = (1.0 - rock) * (1.0 - smoothstep(0.84, 0.93, up + 0.05 * broad));
        float rest = (1.0 - rock) * (1.0 - scree);
        float grown = smoothstep(-0.42, -0.02, noise(at / 27.0 + 17.3).x + 0.5 * fine);
        c.layers = { SOIL, MEADOW, GRAVEL, ROCK };
        c.shares = { rest * (1.0 - grown), rest * grown, scree, rock };
        // Hollows stay damp, and the lowest hold water where they are level.
        float damp = (1.0 - smoothstep(-0.5, -0.05, broad)) * smoothstep(0.96, 0.99, up);
        c.wet = 0.4 * damp;
        c.water = lerp(-1.0, 0.006, damp * smoothstep(0.992, 0.998, up));
        // Grass is short where it thins out, lush where the ground is damp, and hay up on the heights.
        float meadow = rest * grown;
        float high = smoothstep(-40.0, 160.0, p.height + float(g.origin_y));
        float hay = saturate(0.35 + 0.45 * high + 0.5 * noise(at / 210.0).x + 0.25 * noise(at / 31.0).x + 0.2 * fine - 0.4 * damp);
        c.grass = { smoothstep(0.15, 0.7, meadow), lerp(0.55, 1.0 + 0.25 * damp, meadow), hay, 0.55 - 0.3 * damp };
        return c;
    }
}
