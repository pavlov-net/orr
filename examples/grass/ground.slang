// The examples' ground: bare soil, which takes on the look of the grass that a field leaves undrawn.
module ground;

import orr_scene;
import orr_terrain.grass.stands;

public struct GroundSurface : ISurface
{
    public override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        cover_with_grass((Field*)i.data, i, s);
    }
}
