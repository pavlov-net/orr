// The ground the examples' grass grows on: a height raster and one of cover (`Meadow`).
module site;

import orr_examples.field;
import orr_terrain;

public struct Site : ISite
{
    public static float height(uint64_t data, float2 xz)
    {
        Meadow* m = (Meadow*)data;
        float2 p = meadow_world(m, xz);
        return height_at(m.ground, p.x, p.y) - m.origin.y;
    }

    public static Cover cover(uint64_t data, float2 xz)
    {
        Meadow* m = (Meadow*)data;
        float2 p = meadow_world(m, xz);
        float density = height_at(m.cover, p.x, p.y);
        // Grass that gets little light stands short, on ground that stays damp.
        Cover c = { density, lerp(0.6, 1.0, density), 0.0, lerp(0.35, 0.5, density) };
        return c;
    }

    public static float2 density_span(uint64_t data, float2 lo, float2 hi)
    {
        Meadow* m = (Meadow*)data;
        Heights c = m.cover;
        float2 corner = float2(c.origin_x, c.origin_z);
        int2 last = int2(c.side - 1);
        int2 a = clamp(int2(floor((meadow_world(m, lo) - corner) / c.spacing)), 0, last);
        int2 b = clamp(int2(ceil((meadow_world(m, hi) - corner) / c.spacing)), 0, last);
        float2 span = float2(1.0, 0.0);
        for (int z = a.y; z <= b.y; z++)
        {
            for (int x = a.x; x <= b.x; x++)
            {
                float d = c.samples[z * c.side + x];
                span = float2(min(span.x, d), max(span.y, d));
            }
        }
        return span;
    }
}
