// The terrain example's land (`land.slang`) as the ground its grass grows on.
module site;

import land;
import orr_examples.mountains;
import orr_terrain;
import orr_terrain.ground.layers;

// m: how finely the land under the blades is read.
static const float STEP = 0.05;
// How much the land rises per m at most.
static const float STEEPEST = 4.0;
// Along each side of a square, how many points its heights are read at.
static const uint READ = 5;

public struct MountainSite : ISite
{
    public static float height(uint64_t data, float2 xz)
    {
        return MountainLand.height(data, xz, STEP).height;
    }

    public static float2 height_span(uint64_t data, float2 lo, float2 hi)
    {
        float2 apart = (hi - lo) / float(READ - 1);
        float2 span = float2(1e30, -1e30);
        for (uint k = 0; k < READ * READ; k++)
        {
            float at = MountainLand.height(data, lo + apart * float2(k % READ, k / READ), max(apart.x, apart.y)).height;
            span = float2(min(span.x, at), max(span.y, at));
        }
        float off = 0.5 * length(apart) * STEEPEST;
        return span + float2(-off, off + ((GroundGpu*)((Mountains*)data).ground).stands);
    }

    public static float3 normal(uint64_t data, float2 xz)
    {
        return MountainLand.height(data, xz, STEP).normal();
    }

    public static Cover cover(uint64_t data, float2 xz)
    {
        Mountains* at = (Mountains*)data;
        return ground_grass((GroundGpu*)at.ground, int2(at.origin_x, at.origin_z), xz, STEP);
    }

    public static float most(uint64_t data, float2 lo, float2 hi)
    {
        return 1.0;
    }
}
