// A surface that shows the material its data's low word names, at the hits its high word says, and
// whose base color it halves by what `pick` hands on to `adjust`.
module stand_in;

import orr_scene.surface;

// The high word, by `linked.rs`' `When`: at every hit where neither.
static const uint WITHOUT_FOOTPRINT = 1; // at those asked with none and no view
static const uint AT_POINTS = 2;         // at those told as the points of `assert_picked` are
static const uint BY_CHANCE = 3;         // at one in four

public struct StandIn : ISurface
{
    override static void pick(inout SurfaceInput i, inout float4 own, bool report)
    {
        own = float4(0.5);
        uint when = uint(i.data >> 32);
        if (when == WITHOUT_FOOTPRINT && (any(i.uv[0].dx != 0.0) || i.view != nullptr))
            return;
        // Point k lies at x = 0.9 (k - 1) and z = 0.
        float3 off = i.object_position - float3(0.9 * (float(i.primitive) - 1.0), i.object_position.y, 0.0);
        if (when == AT_POINTS && (!i.on_point || i.element != NO_ELEMENT || i.cluster != NO_CLUSTER || any(abs(off) > 1e-4)))
            return;
        if (when == BY_CHANCE && i.context.chance >= 0.25)
            return;
        i.show(uint(i.data));
    }

    override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        s.base_color *= s.own.rgb;
        // A hit on a point is shaded where its ray met it.
        if (uint(i.data >> 32) == AT_POINTS && all(i.object_position == i.point_center))
            s.base_color = float3(0.0);
    }
}
