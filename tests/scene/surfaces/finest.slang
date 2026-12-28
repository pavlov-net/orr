// A surface that shows the material its data names, but only where it is asked with no footprint.
module finest;

import orr_scene.surface;

public struct Finest : ISurface
{
    override static void pick(inout SurfaceInput i, inout float4 own, bool report)
    {
        if (all(i.uv[0].dx == 0.0))
            i.show(uint(i.data));
    }
}
