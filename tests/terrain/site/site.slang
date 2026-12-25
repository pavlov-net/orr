// Level ground on one side and rolling hills on the other, all of it grown but for a path along x.
// The field's origin is the world's zero.
module site;

import orr_terrain;

static const float PATH = 1.5;

public struct Site : ISite
{
    public static float height(uint64_t data, float2 xz)
    {
        return xz.x < 0.0 ? 0.0 : 1.5 * (1.0 - cos(xz.x / 6.0)) * cos(xz.y / 9.0);
    }

    public static Cover cover(uint64_t data, float2 xz)
    {
        Cover c = { abs(xz.y) < PATH ? 0.0 : 1.0, 1.0, 0.0, 0.5 };
        return c;
    }

    public static float2 density_span(uint64_t data, float2 lo, float2 hi)
    {
        bool on = lo.y < PATH && hi.y > -PATH;
        bool off = lo.y < -PATH || hi.y > PATH;
        return float2(on ? 0.0 : 1.0, off ? 1.0 : 0.0);
    }
}
