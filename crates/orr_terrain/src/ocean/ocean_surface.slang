/// The ocean's surfaces: the waves' normals, the glitter of those too small to show and the foam.
module ocean_surface;

import orr_scene.surface;
import orr_shaders.math;
import orr_terrain.ocean.waves;

// The widest of a uv footprint's two steps, for uvs in m.
float footprint_width(UvFootprint f)
{
    return max(length(f.dx), length(f.dy));
}

// The water of `o` over the surface `s` at chart point `at`, for a footprint `footprint` m wide.
// `x`, `up` and `z` are the directions in render space of the chart's axes and the zenith there.
void ocean_adjust(SurfaceInput i, OceanGpu* o, float2 at, float footprint, float3 x, float3 up, float3 z, inout PlainSurface s)
{
    OceanPoint p = ocean_point(o, at, footprint);
    float3 n = ocean_normal(p);
    // Where steep ripples fold past the triangles that carry them the chart's orientation turns
    // over, and the tangent plane's normal still faces out of the water.
    float3 facing = x * n.x + up * n.y + z * n.z;
    s.normal = safe_normalize(dot(facing, i.normal) < 0.0 ? -facing : facing, i.normal);
    // A lobe of roughness r has alpha^2 = r^4, twice the slope variance along an axis.
    float r = s.specular_roughness;
    float2 alpha = sqrt(r * r * r * r + 2.0 * p.unresolved);
    float water = sqrt(sqrt(0.5 * dot(alpha, alpha)));
    s.specular_roughness = lerp(min(water, 1.0), o.foam_roughness, p.foam);
    s.base_color = lerp(s.base_color, o.foam_color, p.foam);
    float3 along = x * o.wind.x + z * o.wind.y;
    float3 t, b;
    orthonormal_basis(s.normal, t, b);
    s.own = float4(p.foam, max(1.0 - alpha.y / max(alpha.x, 1e-6), 0.0) * (1.0 - p.foam), atan2(dot(along, b), dot(along, t)), 0.0);
}

// A quarter of the finest cascade's texel.
float ocean_normal_step(OceanGpu* o)
{
    float texel = o.cascades[0].texel;
    for (uint k = 1; k < o.cascade_count; k++)
        texel = min(texel, o.cascades[k].texel);
    return 0.25 * texel;
}

/// The ocean as a surface: links at `LinkPoint::Surface`, for the material of an
/// `OceanDisplacement` entry. Over the material's own water it takes the shading normal from
/// the cascades at the level the hit's footprint resolves, widens the highlight, along the wind
/// and across it, by the slopes of the waves that level drops (Bruneton et al. 2010), and covers
/// the water with foam where it breaks.
public struct OceanSurface : ISurface
{
    /// The waves' normal and roughness and the foam over the standard surface's water.
    override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        OceanGpu* o = (OceanGpu*)i.data;
        float2 at = i.uv[0].uv;
        ChartPoint rest = chart_rest(o.center, o.curvature, at);
        float3x3 c = normal_matrix(i.object_to_render);
        ocean_adjust(i, o, at, footprint_width(i.uv[0]), mul(c, rest.along_x), mul(c, rest.up), mul(c, rest.along_z), s);
    }

    /// A quarter of the finest cascade's texel.
    override static float normal_step(SurfaceInput i)
    {
        return ocean_normal_step((OceanGpu*)i.data);
    }

    /// Foam lets no light into the water.
    override static void transmission(SurfaceInput i, PlainSurface s, inout TransmissionLobe lobe)
    {
        lobe.weight *= 1.0 - s.own.x;
    }

    /// The dropped waves are steeper along the wind than across it.
    override static void anisotropy(SurfaceInput i, PlainSurface s, inout AnisotropyLobe lobe)
    {
        lobe.anisotropy = s.own.y;
        lobe.tangent_angle = s.own.z;
    }
}

/// The ocean's waves on a mesh that lies in its rest surface, such as a lake's: links at
/// `LinkPoint::Surface`, for a material whose consumer data is `OceanState::data`. The waves turn
/// the mesh's normals as `OceanSurface` does and leave it flat.
public struct OceanSheet : ISurface
{
    /// The waves' normal and roughness and the foam over the standard surface's water.
    override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        OceanGpu* o = (OceanGpu*)i.data;
        // World directions are render space's.
        OceanUnder u = ocean_under(o, i.cell << uint(i.scene.origin_cell.w), i.offset);
        // The ray's cone covers the longest stretch of the water along the way it looks.
        float footprint = i.context.cone_width / abs(dot(u.up, i.view_direction));
        ocean_adjust(i, o, u.at, footprint, u.along_x, u.up, u.along_z, s);
    }

    /// A quarter of the finest cascade's texel.
    override static float normal_step(SurfaceInput i)
    {
        return ocean_normal_step((OceanGpu*)i.data);
    }

    /// Foam lets no light into the water.
    override static void transmission(SurfaceInput i, PlainSurface s, inout TransmissionLobe lobe)
    {
        lobe.weight *= 1.0 - s.own.x;
    }

    /// The dropped waves are steeper along the wind than across it.
    override static void anisotropy(SurfaceInput i, PlainSurface s, inout AnisotropyLobe lobe)
    {
        lobe.anisotropy = s.own.y;
        lobe.tangent_angle = s.own.z;
    }
}
