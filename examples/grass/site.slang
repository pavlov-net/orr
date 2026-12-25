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
        Heights h = m.ground;
        if (m.far.side > 0 && !raster_holds(h, p.x, p.y))
            h = m.far;
        return height_at(h, p.x, p.y) - m.origin.y;
    }

    public static Cover cover(uint64_t data, float2 xz)
    {
        Meadow* m = (Meadow*)data;
        float2 p = meadow_world(m, xz);
        float density = raster_holds(m.cover, p.x, p.y) ? height_at(m.cover, p.x, p.y)
            : m.far.side > 0 && raster_holds(m.far, p.x, p.y) ? 1.0 : 0.0;
        // Grass that gets little light stands short, on ground that stays damp.
        Cover c = { density, lerp(0.6, 1.0, density), 0.0, lerp(0.35, 0.5, density) };
        return c;
    }

    public static float2 density_span(uint64_t data, float2 lo, float2 hi)
    {
        Meadow* m = (Meadow*)data;
        Heights c = m.cover;
        float2 corner = float2(c.origin_x, c.origin_z);
        // The square over the raster's samples.
        float2 first = (meadow_world(m, lo) - corner) / c.spacing;
        float2 end = (meadow_world(m, hi) - corner) / c.spacing;
        int last = int(c.side) - 1;
        // Past the raster all is covered, or nothing is.
        float past = m.far.side > 0 ? 1.0 : 0.0;
        if (any(first > float(last)) || any(end < 0.0))
            return float2(past);
        float2 span = any(first < 0.0) || any(end > float(last)) ? float2(past) : float2(1.0, 0.0);
        int2 a = max(int2(floor(first)), 0);
        int2 b = min(int2(ceil(end)), last);
        for (int z = a.y; z <= b.y; z++)
        {
            for (int x = a.x; x <= b.x; x++)
            {
                // Between samples the cover is bilinear, so its extremes over the part of a cell
                // that the square takes are at that part's corners.
                float2 p = clamp(float2(x, z), first, end);
                float2 at = corner + p * c.spacing;
                float d = all(p == float2(x, z)) ? c.samples[z * c.side + x] : height_at(c, at.x, at.y);
                span = float2(min(span.x, d), max(span.y, d));
            }
        }
        return span;
    }
}
