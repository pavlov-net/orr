/// Matte gray surfaces under the scene's own light.
module clay;

import orr_shaders.abi;
import orr_scene.gbuffer;
import orr_scene.material;
import orr_scene.surface;
import orr_scene.tables;

/// The clay's albedo.
public static const float CLAY_ALBEDO = 0.5;

/// Wraps a kernel set's surfaces with `Build::wrap_surfaces`. Opaque surfaces lose their color
/// and gloss but keep their normals, depth offsets, coverage and emission. Dielectrics and hair
/// keep their original shading.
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

    /// `S.emitter_surface` with no layers over the clay's emission.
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
}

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
