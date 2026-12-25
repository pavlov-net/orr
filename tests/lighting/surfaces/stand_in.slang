// A surface that shows the material its data names, whose base color it halves by what `pick` hands
// on to `adjust`.
module stand_in;

import orr_scene.surface;

public struct StandIn : ISurface
{
    override static void pick(inout SurfaceInput i, inout float4 own, bool report)
    {
        i.material = uint(i.data);
        own = float4(0.5);
    }

    override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        s.base_color *= s.own.rgb;
    }
}
