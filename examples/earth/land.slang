// The earth example's land: the ground and the sea floor under its ocean, or the ground of a region
// along with what lies on it (`shaders/coast.slang`).
module land;

import orr_examples.coast;
import orr_examples.mountains;
import orr_terrain;

float4 shares_at(Coast* g, int2 at)
{
    uint2 p = uint2(clamp(at, int2(0), int2(g.heights.side - 1)));
    return unpackUnorm4x8ToFloat(g.shares[p.y * g.heights.side + p.x]);
}

public struct CoastLand : ILand
{
    static LandHeight height(uint64_t data, float2 xz, float step)
    {
        Coast* g = (Coast*)data;
        LandHeight h = height_surface(g.heights, int3(g.origin_x, 0, g.origin_z), xz, step);
        h.height -= float(g.origin_y);
        return h;
    }

    override static float strays(uint64_t data, float2 xz, float step, float2 slope)
    {
        Coast* g = (Coast*)data;
        return height_strays(g.heights, int3(g.origin_x, 0, g.origin_z), xz, step, slope);
    }

    static LandCover cover(uint64_t data, LandPoint p)
    {
        LandCover c = bare_cover();
        Coast* g = (Coast*)data;
        if (g.shares == nullptr)
            return c;
        int2 corner = int2(g.heights.corner_x - g.origin_x, g.heights.corner_z - g.origin_z);
        float2 at = (p.xz - float2(corner)) * g.heights.per_meter - 0.5;
        int2 below = int2(floor(at));
        float2 t = at - floor(at);
        c.layers = { 0, 1, 2, 3 };
        c.shares = lerp(
            lerp(shares_at(g, below), shares_at(g, below + int2(1, 0)), t.x),
            lerp(shares_at(g, below + int2(0, 1)), shares_at(g, below + int2(1, 1)), t.x),
            t.y);
        float thick = dot(c.shares, g.grass);
        if (thick > 0.0)
        {
            // It stands in tufts and thins out in patches, where it is shorter and dries sooner.
            float2 on = p.xz + float2(g.origin_x, g.origin_z);
            float broad = noise(on / 6.1).x;
            float tufts = noise(on / 0.9 + 3.7).x;
            float grown = saturate(thick * (1.3 + 0.9 * broad) + 0.5 * tufts * smoothstep(0.0, 0.3, thick));
            c.grass = { grown, g.grass_height * (0.65 + 0.35 * grown + 0.25 * tufts), saturate(0.6 - 0.7 * broad), 0.6 };
        }
        return c;
    }

    override static bool present(uint64_t data, float2 lo, float2 hi)
    {
        Coast* g = (Coast*)data;
        float2 corner = float2(int2(g.heights.corner_x - g.origin_x, g.heights.corner_z - g.origin_z));
        float size = float(g.heights.side) / g.heights.per_meter;
        return all(lo >= corner) && all(hi <= corner + size);
    }
}
