/// The ocean's data block and reads of its surface: the cascades' displacement, slopes and
/// breaking at a point, each read at the level the point's footprint resolves.
module ocean;

import orr_shaders.abi;
import orr_shaders.math;
import orr_scene.displacement;
import orr_scene.surface;

/// The most cascades an ocean has.
[Host] public static const uint OCEAN_MAX_CASCADES = 4;
/// The most texels across a cascade.
[Host] public static const uint OCEAN_MAX_SIZE = 1024;
/// The most levels a cascade's textures have.
[Host] public static const uint OCEAN_MAX_LEVELS = 11;

/// One cascade: the waves of one band of wavenumbers over a periodic tile. Texel (i, j) of
/// level 0 is the surface at (i, j) `texel` m; each further level is the mean of the 2 x 2
/// texels above it.
public struct CascadeGpu
{
    /// Per undisplaced point: its horizontal displacement along x, its height, its displacement
    /// along z, all in m, and $\partial D_x/\partial z$; the horizontal parts before choppiness.
    TextureIndex displacement;
    TextureIndex previous;  ///< `displacement` last frame
    /// The slopes $\partial h/\partial x$ and $\partial h/\partial z$, then
    /// $\partial D_x/\partial x$ and $\partial D_z/\partial z$.
    TextureIndex gradient;
    /// `ocean_fold` of the cascade's own displacement, with choppiness, and its square.
    TextureIndex moments;
    float tile;             ///< m across the tile
    float texel;            ///< m across a level 0 texel
    uint levels;            ///< levels of each texture
    float breaking;         ///< 1: the cascade's waves count toward breaking; else 0
    /// Per level, the mean square slope of the cascade's waves the level is too coarse to hold;
    /// its own at entry `levels`.
    float unresolved[OCEAN_MAX_LEVELS + 1];
}

/// An ocean: what `OceanState::data` points at.
public struct OceanGpu
{
    CascadeGpu cascades[OCEAN_MAX_CASCADES]; ///< the first `cascade_count` are set
    uint cascade_count;      ///< cascades
    SamplerIndex sampler;    ///< trilinear and repeating
    float choppiness;        ///< scales the horizontal displacement
    float inverse_dt;        ///< one over the seconds from `previous` to `displacement`; 0 where they are the same
    float foam_cutoff;       ///< waves break where the displacement's Jacobian determinant falls below it
    float foam_falloff;      ///< the determinant's range over which breaking sets in
    float far_foam_cutoff;   ///< `foam_cutoff` of footprints wider than `far_foam_texel`
    float far_foam_texel;    ///< m: footprints from this width to twice it pass to the determinant's statistics
    float3 foam_color;       ///< the foam's base color, linear Rec.2020
    float foam_roughness;    ///< the foam's specular roughness
}

/// The Jacobian determinant of the horizontal displacement, less 1, from
/// $(\partial D_x/\partial x, \partial D_z/\partial z, \partial D_x/\partial z)$ with
/// choppiness: below 0 the surface is squeezed, at -1 it folds over itself.
public float ocean_fold(float3 j)
{
    return j.x + j.y + j.x * j.y - j.z * j.z;
}

// The level of cascade `c` a footprint `footprint` m wide reads.
float cascade_level(CascadeGpu c, float footprint)
{
    return log2(max(footprint / c.texel, 1.0));
}

// Where cascade `c`'s textures hold undisplaced point `xz`.
float2 cascade_uv(CascadeGpu c, float2 xz)
{
    return (xz + 0.5 * c.texel) / c.tile;
}

/// How far the surface point that rests at `xz`, m, is from there, in m along x, up and z,
/// averaged over a footprint `footprint` m wide; last frame's with `previous`.
public float3 ocean_offset(OceanGpu* o, float2 xz, float footprint, bool previous)
{
    SamplerState s = o.sampler.get();
    float3 sum = float3(0.0);
    for (uint i = 0; i < o.cascade_count; i++)
    {
        CascadeGpu c = o.cascades[i];
        float level = cascade_level(c, footprint);
        // The last level is the tile's mean, which is 0.
        if (level >= float(c.levels - 1))
            continue;
        TextureIndex t = previous ? c.previous : c.displacement;
        sum += t.get<Texture2D<float4>>().SampleLevel(s, cascade_uv(c, xz), level).xyz;
    }
    return sum * float3(o.choppiness, 1.0, o.choppiness);
}

/// The surface at a point.
public struct OceanPoint
{
    float3 offset;      ///< how far the point is from where it rests, m along x, up and z
    float2 slope;       ///< $\partial h/\partial x$ and $\partial h/\partial z$ over the undisplaced plane
    /// $(\partial D_x/\partial x, \partial D_z/\partial z, \partial D_x/\partial z)$ of the
    /// horizontal displacement, with choppiness.
    float3 jacobian;
    float unresolved;   ///< the mean square slope of the waves the footprint is too wide to show
    float foam;         ///< the share of the footprint that breaks, 0 to 1
}

// The error function, after Abramowitz and Stegun 7.1.26, to 1.5e-7.
float erf_approx(float x)
{
    float t = 1.0 / (1.0 + 0.3275911 * abs(x));
    float poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign(x) * (1.0 - poly * exp(-x * x));
}

/// The surface whose point rests at `xz`, m, averaged over a footprint `footprint` m wide.
///
/// Breaking follows Dupuy and Bruneton (2012): where the footprint is narrow, the point
/// breaks as the determinant of the breaking cascades' summed Jacobian falls below
/// `foam_cutoff`; where it is wide, the share of it below `far_foam_cutoff` comes from the
/// determinant's mean and variance over it, taken as normally distributed.
public OceanPoint ocean_point(OceanGpu* o, float2 xz, float footprint)
{
    SamplerState s = o.sampler.get();
    OceanPoint p = OceanPoint();
    // Of the breaking cascades alone, at their finest level.
    float3 breaking = float3(0.0);
    float mean = 1.0;
    float variance = 0.0;
    float far = smoothstep(o.far_foam_texel, 2.0 * o.far_foam_texel, footprint);
    for (uint i = 0; i < o.cascade_count; i++)
    {
        CascadeGpu c = o.cascades[i];
        float level = cascade_level(c, footprint);
        float top = float(c.levels - 1);
        float2 uv = cascade_uv(c, xz);
        uint below = uint(min(level, top));
        float f = min(level, top) - float(below);
        p.unresolved += lerp(c.unresolved[below], c.unresolved[below + 1], f);
        if (c.breaking > 0.0)
        {
            if (far > 0.0)
            {
                float2 m = c.moments.get<Texture2D<float4>>().SampleLevel(s, uv, level).xy;
                mean += m.x;
                variance += max(m.y - m.x * m.x, 0.0);
            }
            if (far < 1.0)
            {
                float4 d = c.displacement.get<Texture2D<float4>>().SampleLevel(s, uv, 0.0);
                float4 g = c.gradient.get<Texture2D<float4>>().SampleLevel(s, uv, 0.0);
                breaking += float3(g.z, g.w, d.w);
            }
        }
        if (level >= top)
            continue;
        float4 d = c.displacement.get<Texture2D<float4>>().SampleLevel(s, uv, level);
        float4 g = c.gradient.get<Texture2D<float4>>().SampleLevel(s, uv, level);
        p.offset += d.xyz;
        p.slope += g.xy;
        p.jacobian += float3(g.z, g.w, d.w);
    }
    p.offset *= float3(o.choppiness, 1.0, o.choppiness);
    p.jacobian *= o.choppiness;
    float near_foam = saturate((o.foam_cutoff - 1.0 - ocean_fold(breaking * o.choppiness)) / o.foam_falloff);
    float far_foam = 0.0;
    if (far > 0.0)
        far_foam = variance > 0.0 ? 0.5 + 0.5 * erf_approx((o.far_foam_cutoff - mean) / sqrt(2.0 * variance)) : float(mean < o.far_foam_cutoff);
    p.foam = lerp(near_foam, far_foam, far);
    return p;
}

/// The water at a point of the plane, as `OceanQueries` reads it back.
public struct OceanSample
{
    float3 velocity;    ///< m/s along x, up and z, of the surface point there
    float height;       ///< m above the level the sea rests at
    float3 normal;      ///< the surface's unit normal, y up
    float foam;         ///< how much the water there breaks, 0 to 1
    float2 displacement; ///< m along x and z from where that surface point rests
    float2 rest;        ///< where that surface point rests, m along x and z
}

/// Fixed-point steps `ocean_sample` undoes the horizontal displacement in.
static const uint REST_STEPS = 6;

/// The water above `xz`, m along x and z, at the cascades' finest level: of the surface point
/// that the waves have carried there, found from where it rests by fixed-point steps
/// $\mathbf{x}_0 \leftarrow \mathbf{x} - \mathbf{D}(\mathbf{x}_0)$, which close in where the
/// surface has not folded.
public OceanSample ocean_sample(OceanGpu* o, float2 xz)
{
    float2 rest = xz;
    for (uint i = 0; i < REST_STEPS; i++)
        rest = xz - ocean_offset(o, rest, 0.0, false).xz;
    OceanPoint p = ocean_point(o, rest, 0.0);
    float3 before = ocean_offset(o, rest, 0.0, true);
    float3 along_x = float3(1.0 + p.jacobian.x, p.slope.x, p.jacobian.z);
    float3 along_z = float3(p.jacobian.z, p.slope.y, 1.0 + p.jacobian.y);
    OceanSample s;
    s.velocity = (p.offset - before) * o.inverse_dt;
    s.height = p.offset.y;
    s.normal = safe_normalize(cross(along_z, along_x), float3(0.0, 1.0, 0.0));
    s.foam = p.foam;
    s.displacement = p.offset.xz;
    s.rest = rest;
    return s;
}

/// The widest of a uv footprint's two steps, for uvs in m.
float footprint_width(UvFootprint f)
{
    return max(length(f.dx), length(f.dy));
}

/// The ocean as a displacement: links at `LinkPoint::Displacement`. Its patches lie in a plane
/// of constant y of their entry's space, y up, with their position along x and z, in m, as
/// their uv, and their material's consumer data is `OceanState::data`. Each generated vertex
/// reads the cascades at the level its spacing resolves.
public struct OceanDisplacement : IDisplacement
{
    /// The offset of the surface point that rests at `i`'s uv.
    static float3 displace(DisplacementInput i)
    {
        OceanGpu* o = (OceanGpu*)i.data;
        return ocean_offset(o, i.uv[0].uv, footprint_width(i.uv[0]), i.previous != 0);
    }
}

/// The ocean as a surface: links at `LinkPoint::Surface`, for the material of an
/// `OceanDisplacement` entry. Over the material's own water it takes the shading normal from
/// the cascades at the level the hit's footprint resolves, widens the highlight by the slopes
/// of the waves that level drops (Bruneton et al. 2010), and covers the water with foam where
/// it breaks.
public struct OceanSurface : ISurface
{
    /// The waves' normal and roughness and the foam over the standard surface's water.
    override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        OceanGpu* o = (OceanGpu*)i.data;
        OceanPoint p = ocean_point(o, i.uv[0].uv, footprint_width(i.uv[0]));
        // The surface's tangents along the undisplaced x and z.
        float3 along_x = float3(1.0 + p.jacobian.x, p.slope.x, p.jacobian.z);
        float3 along_z = float3(p.jacobian.z, p.slope.y, 1.0 + p.jacobian.y);
        float3x3 c = normal_matrix(i.object_to_render);
        float side = dot(mul(c, i.object_normal), i.normal) < 0.0 ? -1.0 : 1.0;
        s.normal = safe_normalize(mul(c, cross(along_z, along_x)) * side, i.normal);
        // A GGX lobe of roughness r has slope variance r^4 / 2 along each axis, and the dropped
        // waves' is half their mean square slope.
        float r = s.specular_roughness;
        float water = sqrt(sqrt(r * r * r * r + p.unresolved));
        s.specular_roughness = lerp(min(water, 1.0), o.foam_roughness, p.foam);
        s.base_color = lerp(s.base_color, o.foam_color, p.foam);
        s.own.x = p.foam;
    }

    /// Foam lets no light into the water.
    override static void transmission(SurfaceInput i, PlainSurface s, inout TransmissionLobe lobe)
    {
        lobe.weight *= 1.0 - s.own.x;
    }
}
