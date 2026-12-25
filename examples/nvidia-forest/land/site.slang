// Where `orr_terrain`'s grass grows in the nvidia-forest example: as the pack's map of low plants
// has it, thinner under trees, and none on roads, rock and steep ground.
module site;

import orr_examples.forest_land;
import orr_terrain;

// The share of the blades that wet ground takes.
static const float DROWNED = 0.8;

// The share of them that ground as steep as `slope` holds.
float on_slope(float slope)
{
    return smoothstep(0.9, 0.5, slope);
}

// The share of the blades that stand on cell `cell`.
float grown(uint cell)
{
    float low = float(cell >> 24) / 255.0;
    switch (cell & KIND_BITS)
    {
    case KIND_GROUND: return 0.75 * low;
    case KIND_LOW_VEGETATION: return low;
    case KIND_MEDIUM_VEGETATION: return 0.6 * low;
    case KIND_HIGH_VEGETATION: return 0.35 * low;
    default: return 0.0;
    }
}

public struct Site : ISite
{
    static float height(uint64_t data, float2 xz)
    {
        ForestLand* land = (ForestLand*)data;
        return height_surface(land.heights, int3(land.origin_x, land.origin_y, land.origin_z), xz, 0.0).height;
    }

    static Cover cover(uint64_t data, float2 xz)
    {
        ForestLand* land = (ForestLand*)data;
        ForestCells cells = forest_cells(land, xz);
        float density = 0.0;
        float wet = 0.0;
        for (uint k = 0; k < 4; k++)
        {
            density += cells.shares[k] * grown(cells.cells[k]);
            wet += (cells.cells[k] & CELL_WET) != 0 ? cells.shares[k] : 0.0;
        }
        int3 origin = int3(land.origin_x, land.origin_y, land.origin_z);
        float2 slope = height_surface(land.heights, origin, xz, 0.0).slope;
        density *= on_slope(length(slope)) * (1.0 - DROWNED * wet);
        // What grows thinly stands short.
        Cover c = { density, lerp(0.6, 1.1, density), 0.0, lerp(0.5, 0.2, wet) };
        return c;
    }

    static float2 density_span(uint64_t data, float2 lo, float2 hi)
    {
        ForestLand* land = (ForestLand*)data;
        int2 origin = int2(land.origin_x, land.origin_z);
        if (!on_height_map(land.heights, origin, lo, hi))
            return float2(0.0);
        // The cells about a point are looked up as much as this away from it.
        int2 first = map_point(land.heights, origin, lo - CELLS_OFF).cell - 1;
        int2 last = map_point(land.heights, origin, hi + CELLS_OFF).cell + 1;
        // Many cells hold both bare and grown ones more often than not.
        if (any(last - first > 12))
            return float2(0.0, 1.0);
        int side = int(land.heights.side);
        first = clamp(first, 0, side - 1);
        last = clamp(last, 0, side - 1);
        float2 span = float2(1.0, 0.0);
        bool wet = false;
        for (int z = first.y; z <= last.y; z++)
        {
            for (int x = first.x; x <= last.x; x++)
            {
                uint cell = land.cells[z * side + x];
                float stands = grown(cell);
                span = float2(min(span.x, stands), max(span.y, stands));
                wet |= (cell & CELL_WET) != 0;
            }
        }
        if (span.x > 0.0)
            span.x *= on_slope(steepest(land.heights, origin, lo, hi)) * (wet ? 1.0 - DROWNED : 1.0);
        return span;
    }
}
