/// The scene's light on clay: a matte gray in place of every opaque surface.
module clay;

import orr_shaders.abi;
import orr_scene.gbuffer;
import orr_scene.material;
import orr_scene.surface;
import orr_scene.tables;

/// The clay's albedo.
public static const float CLAY_ALBEDO = 0.5;

/// `S` whose opaque hits are of clay, to link around a kernel set's surfaces
/// (`Build::wrap_surfaces`). Its paths then show the scene's own light, shadows and bounces with no
/// material's color or gloss. A surface keeps its shape: its normal, its depth offset and its
/// coverage. It keeps its emission too, by which light sampling finds it. Dielectrics, such as glass,
/// stay as they are, and so does hair, which has no surface to be matte.
public struct ClaySurface<S : ISurfaces> : ISurfaces
{
    /// `S.surface`, of clay.
    static GSurface surface(SurfaceInput i, out float depth_offset, bool report)
    {
        GSurface g = S.surface(i, depth_offset, report);
        to_clay(i, g);
        return g;
    }

    /// `S.pick`.
    static void pick(inout SurfaceInput i)
    {
        S.pick(i);
    }

    /// `S.emitter_surface`, of clay: nothing coats what it emits.
    static GSurface emitter_surface(SurfaceInput i)
    {
        GSurface g = S.emitter_surface(i);
        to_clay(i, g);
        return g;
    }

    /// `S.coverage`.
    static float coverage(SurfaceInput i, bool presence, bool report)
    {
        return S.coverage(i, presence, report);
    }

    /// `S.coverage_reads`.
    static uint coverage_reads(SurfaceInput i)
    {
        return S.coverage_reads(i);
    }

    /// `S.normal_step`.
    static float normal_step(SurfaceInput i)
    {
        return S.normal_step(i);
    }
}

// Makes `g`, the surface of hit `i`, of clay unless it stays as it is.
void to_clay(SurfaceInput i, inout GSurface g)
{
    if ((i.scene.materials[i.material].flags & MATERIAL_DIELECTRIC) != 0 || gsurface_hair(g))
        return;
    g.bsdf.base_color = float3(CLAY_ALBEDO);
    g.bsdf.metalness = 0.0;
    g.bsdf.diffuse_roughness = 0.0;
    g.bsdf.specular_weight = 0.0;
    g.bsdf.transmission_weight = 0.0;
    g.bsdf.subsurface_weight = 0.0;
    g.bsdf.coat_weight = 0.0;
    g.bsdf.fuzz_weight = 0.0;
    g.bsdf.thin_film_weight = 0.0;
    g.bsdf.specular_anisotropy = 0.0;
    g.bsdf.flags &= BSDF_THIN_WALLED;
}
