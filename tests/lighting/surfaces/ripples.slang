// Ripples in the shading normal of a surface whose triangles are much wider than they are.
module ripples;

import orr_scene.surface;

// A ripple's wavelength and the length of the uv square's side, m, and the steepest slope.
static const float WAVELENGTH = 0.1;
static const float SIDE = 6.0;
static const float SLOPE = 0.06;

/// Over the standard surface, egg-crate ripples on the faces of an unturned copy that face up.
public struct Ripples : ISurface
{
    override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        if (i.object_normal.y < 0.5)
            return;
        float2 slope = SLOPE * sin(i.object_position.xz * (6.28318530718 / WAVELENGTH));
        s.normal = normalize(float3(slope.x, 1.0, slope.y));
    }

    override static float normal_step(SurfaceInput i)
    {
        return WAVELENGTH / SIDE / 64.0;
    }
}
