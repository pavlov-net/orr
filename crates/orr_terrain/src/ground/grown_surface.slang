// The ground's surface where a field of grass grows on it: what the field leaves undrawn shows as the
// look of its blades from afar.
module grown_surface;

import orr_scene;
import orr_terrain.grass.stands;
import orr_terrain.ground.ground_surface;
import orr_terrain.ground.layers;

public struct GrownGroundSurface : ISurface
{
    override static void pick(inout SurfaceInput i, inout float4 own, bool report)
    {
        GroundSurface.pick(i, own, report);
    }

    override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        GroundSurface.adjust(i, s, depth_offset);
        cover_with_grass((Field*)((GroundGpu*)i.data).grass, KeptGround.of(s.own).grass, i, s);
    }
}
