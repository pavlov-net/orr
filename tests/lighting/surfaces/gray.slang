// A gray surface that shades every hit itself and shows nothing of its material.
module gray;

import orr_scene.surface;

public struct Gray : ISurface
{
    override static bool surface(SurfaceInput i, out PlainSurface s, out float depth_offset)
    {
        depth_offset = 0.0;
        s = PlainSurface();
        s.base_color = float3(0.5);
        s.specular_ior = 1.5;
        s.normal = i.normal;
        s.geometric_normal = i.geometric_normal;
        return true;
    }

    override static void always_shades()
    {
    }
}
