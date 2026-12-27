// The nvidia-forest example's land (`land.slang`) as the ground `orr_terrain`'s grass grows on: as the
// pack's map of low plants has it, thinner under trees, and none on roads, rock and steep ground.
module site;

import orr_examples.forest_land;
import orr_terrain;
import orr_terrain.ground.layers;
import orr_terrain_land.land;

public struct Site : ISite
{
    static float height(uint64_t data, float2 xz)
    {
        return Land.height(data, xz, 0.0).height;
    }

    static float2 height_span(uint64_t data, float2 lo, float2 hi)
    {
        ForestLand* land = (ForestLand*)data;
        float2 span = height_span(land.heights, int3(land.origin_x, land.origin_y, land.origin_z), lo, hi);
        return span + float2(0.0, ((GroundGpu*)land.ground).stands);
    }

    static float3 normal(uint64_t data, float2 xz)
    {
        return Land.height(data, xz, 0.0).normal();
    }

    static Cover cover(uint64_t data, float2 xz)
    {
        ForestLand* land = (ForestLand*)data;
        GroundGpu* g = (GroundGpu*)land.ground;
        return ground_grass(g, xz + float2(land.origin_x - g.origin_x, land.origin_z - g.origin_z), 0.0);
    }

    // Many cells hold both bare and grown ones more often than not, so a wide square is not looked at.
    static float most(uint64_t data, float2 lo, float2 hi)
    {
        ForestLand* land = (ForestLand*)data;
        int2 origin = int2(land.origin_x, land.origin_z);
        if (!on_height_map(land.heights, origin, lo, hi))
            return 0.0;
        // The cells about a point are looked up as much as this away from it.
        int2 first = map_point(land.heights, origin, lo - CELLS_OFF).cell - 1;
        int2 last = map_point(land.heights, origin, hi + CELLS_OFF).cell + 1;
        if (any(last - first > 12))
            return 1.0;
        int side = int(land.heights.side);
        first = clamp(first, 0, side - 1);
        last = clamp(last, 0, side - 1);
        float most = 0.0;
        for (int z = first.y; z <= last.y; z++)
        {
            for (int x = first.x; x <= last.x; x++)
                most = max(most, ForestCell.of(land.cells[map_index(uint(side), 0, uint2(x, z))]).blades);
        }
        return most;
    }
}
