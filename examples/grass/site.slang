// The ground the examples' grass grows on: a height raster and one of cover (`Meadow`).
module site;

import orr_examples.field;
import orr_terrain;

// The lowest and highest of the samples of `h` around the square `lo` to `hi`.
float2 samples_span(Heights h, float2 lo, float2 hi)
{
    int last = int(h.side) - 1;
    int2 a = clamp(int2(floor(raster_place(h, lo))), 0, last);
    int2 b = clamp(int2(ceil(raster_place(h, hi))), 0, last);
    float2 span = float2(h.samples[a.y * h.side + a.x]);
    for (int z = a.y; z <= b.y; z++)
    {
        for (int x = a.x; x <= b.x; x++)
        {
            float y = h.samples[z * h.side + x];
            span = float2(min(span.x, y), max(span.y, y));
        }
    }
    return span;
}

// Whether `h` covers some of the square `lo` to `hi`.
bool raster_meets(Heights h, float2 lo, float2 hi)
{
    return all(raster_place(h, hi) >= 0.0) && all(raster_place(h, lo) <= float(h.side) - 1.0);
}

public struct MeadowSite : ISite
{
    public static float height(uint64_t data, float2 xz)
    {
        Meadow* m = (Meadow*)data;
        float2 p = meadow_world(m, xz);
        Heights h = m.ground;
        if (m.far.side > 0 && !raster_holds(h, p))
            h = m.far;
        return height_at(h, p.x, p.y) - m.origin.y;
    }

    public static Cover cover(uint64_t data, float2 xz)
    {
        Meadow* m = (Meadow*)data;
        float2 p = meadow_world(m, xz);
        float density = raster_holds(m.cover, p) ? height_at(m.cover, p.x, p.y)
            : m.far.side > 0 && raster_holds(m.far, p) ? 1.0 : 0.0;
        // Grass that gets little light stands short, on ground that stays damp.
        Cover c = { density, lerp(0.6, 1.0, density), 0.0, lerp(0.35, 0.5, density) };
        return c;
    }

    // The rasters are bilinear between their samples, so the samples around the square bound it.
    public static float2 height_span(uint64_t data, float2 lo, float2 hi)
    {
        Meadow* m = (Meadow*)data;
        lo = meadow_world(m, lo);
        hi = meadow_world(m, hi);
        float2 span = samples_span(m.ground, lo, hi);
        if (m.far.side > 0 && !(raster_holds(m.ground, lo) && raster_holds(m.ground, hi)))
        {
            float2 past = samples_span(m.far, lo, hi);
            span = float2(min(span.x, past.x), max(span.y, past.y));
        }
        return span - m.origin.y;
    }

    public static float3 normal(uint64_t data, float2 xz)
    {
        Meadow* m = (Meadow*)data;
        float2 p = meadow_world(m, xz);
        Heights h = m.ground;
        if (m.far.side > 0 && !raster_holds(h, p))
            h = m.far;
        return normal_at(h, p.x, p.y);
    }

    // Past the cover's raster the ground around it is covered.
    public static float most(uint64_t data, float2 lo, float2 hi)
    {
        Meadow* m = (Meadow*)data;
        lo = meadow_world(m, lo);
        hi = meadow_world(m, hi);
        bool past = !(raster_holds(m.cover, lo) && raster_holds(m.cover, hi));
        if (past && m.far.side > 0 && raster_meets(m.far, lo, hi))
            return 1.0;
        return raster_meets(m.cover, lo, hi) ? samples_span(m.cover, lo, hi).y : 0.0;
    }
}
