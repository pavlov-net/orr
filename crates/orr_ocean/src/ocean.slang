/// The ocean's data block and reads of its surface: the cascades' displacement, slopes and
/// breaking at a point, each read at the level the point's footprint resolves.
module ocean;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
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
///
/// The water shows the tile from a random offset at each corner of a lattice of triangles
/// `tile` m on a side, blended between them by weights whose squares sum to 1, so it never
/// repeats and its waves' variance is the tile's everywhere (`cascade_blend`).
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
    float breaking;         ///< how much the cascade's waves count toward breaking, 0 to not at all
    float2 phase;           ///< where in the tile, in tiles, the viewer's point of the chart lies
    int2 cell;              ///< the lattice cell the viewer's point lies in, along the lattice's axes
    float2 corner;          ///< where in `cell` it lies, 0 to 1
    float wavenumber;       ///< rad/m: the waves' mean, weighed by their height's variance
    uint seed;              ///< seeds the lattice's offsets
    float settled;          ///< the height of waves of `wavenumber` at the spectrum's own depth over that in deep water
    /// Per level, the slope variances along the wind and across it of the cascade's waves that
    /// a read of the level does not show; its own at entry `levels`.
    float2 unresolved[OCEAN_MAX_LEVELS + 1];
}

/// An ocean: what `OceanState::data` points at.
///
/// The waves are functions of a chart of the water's rest surface (`orr_ocean::Chart`). Its
/// points are given relative to the viewer's, m along the chart's x and z, which keeps them
/// exact near the viewer wherever it is. Positions are relative to the viewer's point too, with
/// x and z along the chart's there and y the zenith, which is the water's entry's space.
public struct OceanGpu
{
    CascadeGpu cascades[OCEAN_MAX_CASCADES]; ///< the first `cascade_count` are set
    float3x4 before;         ///< takes positions of this frame's entry space to last frame's
    uint cascade_count;      ///< cascades
    SamplerIndex sampler;    ///< trilinear and repeating
    float choppiness;        ///< scales the horizontal displacement
    float inverse_dt;        ///< one over the seconds from `previous` to `displacement`; 0 where they are the same
    float curvature;         ///< 1/m: one over the planet's diameter; 0 for a plane
    uint ground;             ///< the heap slot of the ground's height texture; IMAGE_NONE for deep water
    float2 center;           ///< the viewer's point of the chart times `curvature`
    float2 ground_at;        ///< the viewer's point in the ground's texture, 0 to 1 across it
    float ground_scale;      ///< 1/m: one over the width of the ground's texture
    SamplerIndex ground_sampler; ///< bilinear and clamping
    float2 wind;             ///< the unit direction the wind blows toward, along the chart's x and z
    float2 unheld;           ///< the slope variances along the wind and across it of the waves no cascade holds
    float foam_cutoff;       ///< waves break where the displacement's Jacobian determinant, less 1, falls below it
    float foam_softness;     ///< the variance of the determinant within what a read shows at its finest
    float foam_roughness;    ///< the foam's specular roughness
    float _pad;              ///< zero
    float3 foam_color;       ///< the foam's base color, linear Rec.2020
    float _pad1;             ///< zero
    float3 along_x;          ///< the unit world direction the chart's x runs in at the viewer's point
    float _pad2;             ///< zero
    float3 up;               ///< the zenith there
    float _pad3;             ///< zero
    float3 along_z;          ///< the unit world direction the chart's z runs in there
    float _pad4;             ///< zero
    int3 cell;               ///< the viewer's point in the world, in cells of 1 m
    float _pad5;             ///< zero
    float3 offset;           ///< m into `cell`
    float _pad6;             ///< zero
}

/// The Jacobian determinant of the horizontal displacement, less 1, from
/// $(\partial D_x/\partial x, \partial D_z/\partial z, \partial D_x/\partial z)$ with
/// choppiness: below 0 the surface is squeezed, at -1 it folds over itself.
public float ocean_fold(float3 j)
{
    return j.x + j.y + j.x * j.y - j.z * j.z;
}

/// The rest surface at a point of the chart, in the water's entry's space.
public struct OceanRest
{
    float3 position; ///< m
    float3 along_x;  ///< the unit direction the chart's x runs in there
    float3 up;       ///< the zenith there
    float3 along_z;  ///< the unit direction the chart's z runs in there
    float scale;     ///< m of the surface per m of the chart
}

// The product of complex numbers `a` and `b`.
float2 complex_mul(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// The complex quotient `a / b`.
float2 complex_div(float2 a, float2 b)
{
    return complex_mul(a, float2(b.x, -b.y)) / dot(b, b);
}

/// The rest surface at chart point `at`, m from the viewer's, which `center` places in the
/// chart (`OceanGpu.center`), under `curvature`.
///
/// A rotation of the sphere is a Moebius transform of its stereographic chart. The one that
/// brings the viewer's point $c$ to 0 takes $c + d$ to
/// $d / (1 + |c|^2 + \bar{c} d)$ in units of the diameter, which subtracts nothing.
public OceanRest ocean_rest(float2 center, float curvature, float2 at)
{
    float size = 1.0 + dot(center, center);
    float2 under = float2(size, 0.0) + complex_mul(float2(center.x, -center.y), at * curvature);
    // Where the point lies in the chart around the viewer's point.
    float2 w = complex_div(at, under);
    float2 c = w * curvature;
    float m = 1.0 + dot(c, c);
    OceanRest r;
    r.position = float3(w.x, -curvature * dot(w, w), w.y) / m;
    r.up = float3(2.0 * c.x, 2.0 - m, 2.0 * c.y) / m;
    // The rotation that takes the viewer's zenith to this one's the short way.
    float3 both = r.up + float3(0.0, 1.0, 0.0);
    float3 x = float3(1.0, 0.0, 0.0) - both * c.x;
    float3 z = float3(0.0, 0.0, 1.0) - both * c.y;
    // The derivative of w turns the axes by its angle.
    float2 slope = complex_div(float2(size, 0.0), complex_mul(under, under));
    float stretch = length(slope);
    float2 turn = slope / stretch;
    r.along_x = x * turn.x + z * turn.y;
    r.along_z = z * turn.x - x * turn.y;
    r.scale = stretch / m;
    return r;
}

/// The chart point, m from the viewer's, whose place in the chart around the viewer's own point
/// is `w`, m: what `ocean_rest` undoes.
public float2 ocean_chart(float2 center, float curvature, float2 w)
{
    float size = 1.0 + dot(center, center);
    float2 under = float2(1.0, 0.0) - complex_mul(float2(center.x, -center.y), w * curvature);
    return complex_div(w * size, under);
}

/// The chart under a point of the world.
public struct OceanUnder
{
    float2 at;       ///< the chart point, m from the viewer's
    float3 along_x;  ///< the unit world direction the chart's x runs in there
    float3 up;       ///< the zenith there
    float3 along_z;  ///< the unit world direction the chart's z runs in there
}

/// The chart under the point of the rest surface `offset` m into the world's 1 m cell `cell`.
public OceanUnder ocean_under(OceanGpu* o, int3 cell, float3 offset)
{
    float3 p = float3(cell - o.cell) + (offset - o.offset);
    float3 q = float3(dot(p, o.along_x), dot(p, o.up), dot(p, o.along_z));
    OceanUnder u;
    // The stereographic projection about the viewer's point, which `ocean_rest` undoes.
    u.at = ocean_chart(o.center, o.curvature, q.xz / (1.0 + o.curvature * q.y));
    OceanRest r = ocean_rest(o.center, o.curvature, u.at);
    u.along_x = o.along_x * r.along_x.x + o.up * r.along_x.y + o.along_z * r.along_x.z;
    u.up = o.along_x * r.up.x + o.up * r.up.y + o.along_z * r.up.z;
    u.along_z = o.along_x * r.along_z.x + o.up * r.along_z.y + o.along_z * r.along_z.z;
    return u;
}

// The level of cascade `c` a footprint `footprint` m wide reads.
float cascade_level(CascadeGpu c, float footprint)
{
    return log2(max(footprint / c.texel, 1.0));
}

// How a point shows a cascade's tile: from three places in it, uv, each weighed by `weight`,
// whose squares sum to 1 and whose gradients along x and z, 1/m, are `slope`.
struct CascadeBlend
{
    float2 uv[3];
    float weight[3];
    float2 slope[3];
}

// The share of a lattice corner's weight below which it counts for nothing, so that most
// points read one or two places.
static const float BLEND_EDGE = 0.2;

// The blend of cascade `c`'s tile at chart point `at`.
CascadeBlend cascade_blend(CascadeGpu c, float2 at)
{
    // Along the lattice's axes, the chart's x and 60 degrees from it toward z.
    static const float SKEW = 0.57735026919;
    float2 q = c.corner + float2(at.x - SKEW * at.y, 2.0 * SKEW * at.y) / c.tile;
    float2 base = floor(q);
    float2 f = q - base;
    int2 cell = c.cell + int2(base);
    bool far = f.x + f.y > 1.0;
    float side = far ? -1.0 : 1.0;
    // The weight of the corner on the diagonal's near side, then of its neighbors along each axis.
    float3 b = far ? float3(f.x + f.y - 1.0, 1.0 - f.x, 1.0 - f.y) : float3(1.0 - f.x - f.y, f.x, f.y);
    int2 corners[3] = { cell + int2(far ? 1 : 0), cell + (far ? int2(0, 1) : int2(1, 0)), cell + (far ? int2(1, 0) : int2(0, 1)) };
    float2 gx = side * float2(1.0, -SKEW) / c.tile;
    float2 gy = side * float2(0.0, 2.0 * SKEW) / c.tile;
    float2 db[3] = { -(gx + gy), gx, gy };
    float2 uv = c.phase + at / c.tile + 0.5 * c.texel / c.tile;
    CascadeBlend o;
    float sum = 0.0;
    float2 half_sum_slope = float2(0.0);
    float g[3];
    float2 dg[3];
    for (uint i = 0; i < 3; i++)
    {
        float r = max(b[i] - BLEND_EDGE, 0.0);
        g[i] = r * r;
        dg[i] = 2.0 * r * db[i];
        sum += g[i] * g[i];
        half_sum_slope += g[i] * dg[i];
        uint h = pcg(uint(corners[i].x) ^ pcg(uint(corners[i].y) ^ c.seed));
        o.uv[i] = uv + float2(h & 0xffff, h >> 16) / 65536.0;
    }
    float scale = 1.0 / sqrt(sum);
    for (uint i = 0; i < 3; i++)
    {
        o.weight[i] = g[i] * scale;
        o.slope[i] = (dg[i] - g[i] * half_sum_slope / sum) * scale;
    }
    return o;
}

// How much of cascade `c`'s waves is left over the ground at chart point `at`: their height
// over that at the spectrum's own depth, by the TMA depth factor at their mean wavenumber; 0 over
// dry land.
float cascade_shoal(OceanGpu* o, CascadeGpu c, float depth)
{
    float kh = c.wavenumber * max(depth, 0.0);
    float w = sqrt(kh * tanh(kh));
    float rest = max(2.0 - w, 0.0);
    return sqrt(w <= 1.0 ? 0.5 * w * w : 1.0 - 0.5 * rest * rest) / c.settled;
}

// The water's depth at chart point `at`, m, below 0 over dry land; `ground` is set.
float ground_depth(OceanGpu* o, float2 at)
{
    TextureIndex t = { o.ground };
    return -t.get<Texture2D<float4>>().SampleLevel(o.ground_sampler.get(), o.ground_at + at * o.ground_scale, 0.0).x;
}

/// How far the surface point that rests at chart point `at`, m from the viewer's, is from
/// there, in m of the chart along its x, up and its z, averaged over a footprint `footprint` m
/// of the chart wide; last frame's with `previous`.
public float3 ocean_offset(OceanGpu* o, float2 at, float footprint, bool previous)
{
    SamplerState s = o.sampler.get();
    bool shoals = o.ground != IMAGE_NONE;
    float depth = shoals ? ground_depth(o, at) : 0.0;
    float3 sum = float3(0.0);
    for (uint i = 0; i < o.cascade_count; i++)
    {
        CascadeGpu c = o.cascades[i];
        float level = cascade_level(c, footprint);
        // The last level is the tile's mean, which is 0.
        if (level >= float(c.levels - 1))
            continue;
        TextureIndex t = previous ? c.previous : c.displacement;
        float shoal = shoals ? cascade_shoal(o, c, depth) : 1.0;
        CascadeBlend b = cascade_blend(c, at);
        for (uint j = 0; j < 3; j++)
        {
            if (b.weight[j] > 0.0)
                sum += (b.weight[j] * shoal) * t.get<Texture2D<float4>>().SampleLevel(s, b.uv[j], level).xyz;
        }
    }
    return sum * float3(o.choppiness, 1.0, o.choppiness);
}

/// The surface at a point.
public struct OceanPoint
{
    float3 offset;      ///< how far the point is from where it rests, m of the chart along x, up and z
    float2 slope;       ///< $\partial h/\partial x$ and $\partial h/\partial z$ over the chart
    /// $(\partial D_x/\partial x, \partial D_z/\partial z, \partial D_x/\partial z,
    /// \partial D_z/\partial x)$ of the horizontal displacement, with choppiness.
    float4 jacobian;
    float2 unresolved;  ///< the slope variances along the wind and across it of the waves the footprint is too wide to show
    float foam;         ///< the share of the footprint that breaks, 0 to 1
}

// The error function, after Abramowitz and Stegun 7.1.26, to 1.5e-7.
float erf_approx(float x)
{
    float t = 1.0 / (1.0 + 0.3275911 * abs(x));
    float poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign(x) * (1.0 - poly * exp(-x * x));
}

/// The surface whose point rests at chart point `at`, m from the viewer's, averaged over a
/// footprint `footprint` m of the chart wide.
///
/// Breaking follows Dupuy and Bruneton (2012): the share of the footprint where the Jacobian
/// determinant falls below the cutoff comes from the determinant's mean and variance over it,
/// taken as normally distributed.
public OceanPoint ocean_point(OceanGpu* o, float2 at, float footprint)
{
    SamplerState s = o.sampler.get();
    bool shoals = o.ground != IMAGE_NONE;
    float depth = shoals ? ground_depth(o, at) : 0.0;
    OceanPoint p = OceanPoint();
    p.unresolved = shoals && depth <= 0.0 ? float2(0.0) : o.unheld;
    float mean = 0.0;
    float variance = o.foam_softness;
    for (uint i = 0; i < o.cascade_count; i++)
    {
        CascadeGpu c = o.cascades[i];
        float level = cascade_level(c, footprint);
        float top = float(c.levels - 1);
        float shoal = shoals ? cascade_shoal(o, c, depth) : 1.0;
        uint below = uint(min(level, top));
        // A mix of a level and the next keeps the square of the first's share of what only
        // the first shows.
        float f = 1.0 - (min(level, top) - float(below));
        p.unresolved += shoal * shoal * lerp(c.unresolved[below + 1], c.unresolved[below], f * f);
        if (level >= top && c.breaking == 0.0)
            continue;
        CascadeBlend b = cascade_blend(c, at);
        for (uint j = 0; j < 3; j++)
        {
            float w = b.weight[j] * shoal;
            if (w <= 0.0)
                continue;
            if (c.breaking > 0.0)
            {
                float2 m = c.moments.get<Texture2D<float4>>().SampleLevel(s, b.uv[j], level).xy;
                mean += w * c.breaking * m.x;
                variance += w * w * c.breaking * c.breaking * max(m.y - m.x * m.x, 0.0);
            }
            if (level >= top)
                continue;
            float2 dw = b.slope[j] * shoal;
            float4 d = c.displacement.get<Texture2D<float4>>().SampleLevel(s, b.uv[j], level);
            float4 g = c.gradient.get<Texture2D<float4>>().SampleLevel(s, b.uv[j], level);
            p.offset += w * d.xyz;
            p.slope += w * g.xy + d.y * dw;
            p.jacobian += w * float4(g.zw, d.ww) + float4(d.xz, d.xz) * float4(dw, dw.yx);
        }
    }
    p.offset *= float3(o.choppiness, 1.0, o.choppiness);
    p.jacobian *= o.choppiness;
    p.foam = 0.5 + 0.5 * erf_approx((o.foam_cutoff - mean) / sqrt(2.0 * variance));
    return p;
}

// The surface's normal at `p`, not unit, along the chart's x, up and its z.
float3 ocean_normal(OceanPoint p)
{
    float3 along_x = float3(1.0 + p.jacobian.x, p.slope.x, p.jacobian.w);
    float3 along_z = float3(p.jacobian.z, p.slope.y, 1.0 + p.jacobian.y);
    return cross(along_z, along_x);
}

/// The water at a point, as `OceanQueries` reads it back.
public struct OceanSample
{
    float3 velocity;    ///< m/s along the chart's x, up and its z, of the surface point there
    float height;       ///< m above the level the sea rests at
    float3 normal;      ///< the surface's unit normal along the chart's x, up and its z
    float foam;         ///< how much the water there breaks, 0 to 1
    float2 displacement; ///< m of the chart along x and z from where that surface point rests
    float2 rest;        ///< where that surface point rests, m of the chart along x and z from the point asked for
}

/// Fixed-point steps `ocean_sample` undoes the horizontal displacement in.
static const uint REST_STEPS = 6;

/// The water above chart point `at`, m from the viewer's, at the cascades' finest level: of the
/// surface point that the waves have carried there, found from where it rests by fixed-point
/// steps $\mathbf{x}_0 \leftarrow \mathbf{x} - \mathbf{D}(\mathbf{x}_0)$, which close in where
/// the surface has not folded.
public OceanSample ocean_sample(OceanGpu* o, float2 at)
{
    float2 rest = float2(0.0);
    for (uint i = 0; i < REST_STEPS; i++)
        rest = -ocean_offset(o, at + rest, 0.0, false).xz;
    OceanPoint p = ocean_point(o, at + rest, 0.0);
    float3 before = ocean_offset(o, at + rest, 0.0, true);
    float scale = ocean_rest(o.center, o.curvature, at).scale;
    OceanSample s;
    s.velocity = (p.offset - before) * (o.inverse_dt * scale);
    s.height = p.offset.y * scale;
    s.normal = safe_normalize(ocean_normal(p), float3(0.0, 1.0, 0.0));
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

/// The ocean as a displacement: links at `LinkPoint::Displacement`, for the patches of an
/// `OceanPatches` entry, whose uv is their chart point, m from the viewer's, and whose
/// material's consumer data is `OceanState::data`. Each generated vertex lies on the curved rest
/// surface, which its flat patch only comes near, moved by the cascades at the level its spacing
/// resolves.
public struct OceanDisplacement : IDisplacement
{
    /// The offset to the surface point that rests at `i`'s uv.
    static float3 displace(DisplacementInput i)
    {
        OceanGpu* o = (OceanGpu*)i.data;
        float2 at = i.uv[0].uv;
        OceanRest r = ocean_rest(o.center, o.curvature, at);
        float3 d = ocean_offset(o, at, footprint_width(i.uv[0]), i.previous != 0) * r.scale;
        float3 p = r.position + r.along_x * d.x + r.up * d.y + r.along_z * d.z;
        if (i.previous != 0)
            p = mul(o.before, float4(p, 1.0));
        return p - i.position;
    }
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
        OceanRest rest = ocean_rest(o.center, o.curvature, at);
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
