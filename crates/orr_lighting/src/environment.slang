/// The environment link point, the default environment map, and lighting's baked copy of
/// whatever environment is linked: an equal-area octahedral map with an importance pyramid
/// that BSDF misses and next-event estimation read.
module environment;

import orr_shaders.abi;
import orr_shaders.math;
import orr_color.luminance;
import orr_color.primaries;
import orr_shaders.packing;
import orr_shaders.sampling;
import orr_scene.scene_may;
import orr_scene.tables;
// A linked environment may test the mask, whose constant is part of the interface of every kernel that
// links one.
import orr_lighting.specialize;

/// An environment linked into orr's kernels. `data` is the address the scene was given for
/// it. Radiance in nits, linear Rec.2020, without directional light discs. `eye_render` is the
/// same for every invocation of a dispatch (the camera eye or the bake focus), so heap slots
/// chosen from it are read as uniform.
public interface IEnvironment
{
    /// The radiance along `dir` from the eye at `eye_render`; `jitter` is a uniform number in [0, 1)
    /// for an environment that marches.
    static float3 radiance(uint64_t data, float3 dir, float3 eye_render, float jitter);
    /// The finite distance the reference path flies through the linked medium on a miss.
    /// An environment drawn by rays can leave the whole volume to the path tracer.
    static float reference_distance(uint64_t data, float3 origin, float3 dir, float near_range)
    {
        return near_range;
    }
    /// A draw of the environment's exact radiance along the reference path's ray from
    /// `origin`, including any medium past `reference_distance`. The origin varies per
    /// ray, including rays from surfaces and scattering events.
    static float3 reference_radiance(uint64_t data, float3 dir, float3 origin, uint seed);
    /// What lighting's bake holds along `dir` from the scene's first focus `focus`, the light a ray
    /// leaving the focus meets: `radiance`, with whatever medium of its own the environment holds
    /// within the scene's `near_range` in front of it, which the camera's view takes from the
    /// froxels instead.
    static float3 baked_radiance(uint64_t data, float3 dir, float3 focus);
    /// How far along unit `dir` from `origin`, in render space, the light of the linked medium that
    /// `radiance` holds comes from, which may be +inf: lighting takes out of it what the scene's
    /// geometry blocks of it. 0 for an environment that holds none of it. `ground` is the unit
    /// normal of the ground it ends at, whose light `radiance` holds too, and 0 where it ends at
    /// none.
    static float medium_end(uint64_t data, float3 origin, float3 dir, out float3 ground);
    /// The share, in [0, 1], of what the linked medium scatters of directional light `light` (a
    /// LightId) that `radiance` holds: what geometry blocks of a light it holds none of is no light
    /// to take out of it.
    static float light_share(uint64_t data, uint light);
}

/// How far from where a ray starts the scene's geometry shades the medium that the environment
/// holds along it, m: over this distance a flat scene's altitudes stay those of a planet's.
static const float SHADED_SKY_RANGE = 32000.0;

/// How far along unit `dir` from `origin` shadows take light out of the medium that the environment
/// `E` of `data` holds, for shadows that reach `range` m.
public float shaded_sky_end<E : IEnvironment>(uint64_t data, float3 origin, float3 dir, float range)
{
    float3 ground;
    return min(E.medium_end(data, origin, dir, ground), min(range, SHADED_SKY_RANGE));
}

float copy_sign(float magnitude, float sign)
{
    return asfloat((asuint(magnitude) & 0x7fffffffu) | (asuint(sign) & 0x80000000u));
}

/// The equal-area octahedral mapping (Clarberg 2008) of environment maps. Map points cover
/// $[0, 1]^2$ with $t$ growing with the texel row; the center is +Y, the corners -Y and the edge
/// midpoints lie on the horizon. Every texel of an $n \times n$ map covers
/// $4\pi / n^2\,\mathrm{sr}$.
public float3 equal_area_to_dir(float2 st)
{
    float u = 2.0 * st.x - 1.0;
    float v = 2.0 * st.y - 1.0;
    float up = abs(u);
    float vp = abs(v);
    float signed_distance = 1.0 - (up + vp);
    float r = 1.0 - abs(signed_distance);
    float phi = (r == 0.0 ? 1.0 : (vp - up) / r + 1.0) * (PI / 4.0);
    float y = copy_sign(1.0 - r * r, signed_distance);
    float k = r * sqrt(max(0.0, 2.0 - r * r));
    return float3(copy_sign(abs(cos(phi)), u) * k, y, copy_sign(abs(sin(phi)), v) * k);
}

/// The map coordinates in $[0, 1]^2$ of unit direction `d`, the inverse of `equal_area_to_dir`.
public float2 equal_area_from_dir(float3 d)
{
    float x = abs(d.x);
    float z = abs(d.z);
    float r = sqrt(max(0.0, 1.0 - abs(d.y)));
    float a = max(x, z);
    float b = a == 0.0 ? 0.0 : min(x, z) / a;
    float phi = atan(b) * (2.0 / PI);
    if (x < z)
        phi = 1.0 - phi;
    float v = phi * r;
    float u = r - v;
    if (d.y < 0.0)
    {
        float u0 = u;
        u = 1.0 - v;
        v = 1.0 - u0;
    }
    return float2(0.5 * (copy_sign(u, d.x) + 1.0), 0.5 * (copy_sign(v, d.z) + 1.0));
}

/// The texel holding a texel one step outside an $n \times n$ map: across an edge, texel
/// $(-1, y)$ is $(0, n - 1 - y)$, and likewise on the other edges.
public int2 equal_area_fold(int2 t, int n)
{
    if (t.x < 0 || t.x >= n)
        t = int2(t.x < 0 ? 0 : n - 1, n - 1 - t.y);
    if (t.y < 0 || t.y >= n)
        t = int2(n - 1 - t.x, t.y < 0 ? 0 : n - 1);
    return t;
}

/// The index, in rows of `n`, of the texel of an $n \times n$ equal-area map that direction `dir`
/// falls in.
uint equal_area_texel_of(float3 dir, uint n)
{
    uint2 t = min(uint2(equal_area_from_dir(dir) * float(n)), uint2(n - 1));
    return t.y * n + t.x;
}

/// Radiance of dome `d` along `dir`, linear Rec.2020.
float3 dome_radiance(DomeGpu d, float3 dir)
{
    if (d.map.index == IMAGE_NONE)
        return d.color;
    float3 map_dir = normalize(mul(d.from_world, float4(dir, 0.0)));
    float3 c = d.map.get<Texture2D<float4>>()
                   .SampleLevel(d.sampler.get(), equal_area_from_dir(map_dir), 0.0)
                   .rgb;
    if (d.primaries == PRIMARIES_REC709)
        c = mul(REC709_TO_REC2020, c);
    else if (d.primaries == PRIMARIES_DISPLAY_P3)
        c = mul(P3_TO_REC2020, c);
    return c * d.color;
}

/// The light of scene `s`'s domes along `dir`, added: what every environment lookup adds to the
/// linked environment's.
public float3 scene_domes(SceneRoot* s, float3 dir)
{
    float3 sum = float3(0.0);
    if (may2(MAY2_DOMES))
        for (uint k = 0; k < s.dome_count; k++)
            sum += dome_radiance(s.domes[k], dir);
    return sum;
}

/// The default environment: one dome's record (`DomeGpu`), or none for black.
public struct EnvironmentMap : IEnvironment
{
    /// The dome's radiance along `dir`; black when `data` is 0.
    static float3 radiance(uint64_t data, float3 dir, float3 eye_render, float jitter)
    {
        if (data == 0)
            return float3(0.0);
        return dome_radiance(*(DomeGpu*)data, dir);
    }

    /// `radiance`, which is exact.
    static float3 reference_radiance(uint64_t data, float3 dir, float3 eye_render, uint seed)
    {
        return radiance(data, dir, eye_render, 0.5);
    }

    /// `radiance`: a dome holds no medium.
    static float3 baked_radiance(uint64_t data, float3 dir, float3 focus)
    {
        return radiance(data, dir, focus, 0.5);
    }

    /// 0: a dome's light holds no medium that the scene knows of.
    static float medium_end(uint64_t data, float3 origin, float3 dir, out float3 ground)
    {
        ground = float3(0.0);
        return 0.0;
    }

    /// 0, as `medium_end`.
    static float light_share(uint64_t data, uint light)
    {
        return 0.0;
    }
}

/// Lighting's baked environment, rebuilt every frame at the scene's first focus.
public struct EnvironmentGpu
{
    /// Mean radiance over the sphere; a is its luminance.
    float4 mean;
    /// Importance pyramid, finest level first: level 0 is `size` $\times$ `size` texels of
    /// $\max(0, \text{luminance} - \text{mean luminance})$, each level above sums $2 \times 2$
    /// texels of the one below, up to one texel holding the total.
    float* pyramid;
    /// The baked radiance map, RGBA16F.
    TextureIndex map;
    uint size;  ///< the map's width and height, a power of two
}

/// Offset of `level` in a pyramid over an $n \times n$ map ($n$ a power of two).
public uint pyramid_offset(uint n, uint level)
{
    uint m = n >> level;
    return 4 * (n * n - m * m) / 3;
}

// The largest f32 below 1.
static const float ONE_BELOW_ONE = 0.99999994;

uint pyramid_levels(uint n)
{
    return firstbithigh(n);
}

float pyramid_total(EnvironmentGpu* e)
{
    return e.pyramid[pyramid_offset(e.size, pyramid_levels(e.size))];
}

/// Baked radiance in direction `dir`: bilinear over the map, folding across its edges.
public float3 environment_map(EnvironmentGpu* e, float3 dir)
{
    int n = int(e.size);
    float2 p = equal_area_from_dir(dir) * float(n) - 0.5;
    int2 i = int2(floor(p));
    float2 f = p - float2(i);
    Texture2D<float4> map = e.map.get<Texture2D<float4>>();
    float3 c00 = map.Load(int3(equal_area_fold(i, n), 0)).rgb;
    float3 c10 = map.Load(int3(equal_area_fold(i + int2(1, 0), n), 0)).rgb;
    float3 c01 = map.Load(int3(equal_area_fold(i + int2(0, 1), n), 0)).rgb;
    float3 c11 = map.Load(int3(equal_area_fold(i + int2(1, 1), n), 0)).rgb;
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

/// Density per steradian of `environment_sample` in direction `dir`: proportional to the
/// compensated importance of the map texel `dir` falls in, uniform over the sphere when the
/// compensated importance is zero everywhere.
public float environment_pdf(EnvironmentGpu* e, float3 dir)
{
    float total = pyramid_total(e);
    if (!(total > 0.0))
        return INV_FOUR_PI;
    uint n = e.size;
    return e.pyramid[equal_area_texel_of(dir, n)] / total * float(n * n) * INV_FOUR_PI;
}

/// A direction drawn with density `pdf` (see `environment_pdf`): a texel by descending the
/// pyramid with `u.x`, then a point in the texel by `u.yz`.
public float3 environment_sample(EnvironmentGpu* e, float3 u, out float pdf)
{
    uint n = e.size;
    uint levels = pyramid_levels(n);
    float total = e.pyramid[pyramid_offset(n, levels)];
    if (!(total > 0.0))
    {
        pdf = INV_FOUR_PI;
        return sample_uniform_sphere(u.yz);
    }
    uint2 t = uint2(0);
    float x = min(u.x, ONE_BELOW_ONE);
    float w = total;
    for (uint level = levels; level > 0; level--)
    {
        uint m = n >> (level - 1);
        float* row0 = e.pyramid + pyramid_offset(n, level - 1) + 2 * t.y * m + 2 * t.x;
        float4 c = float4(row0[0], row0[1], row0[m], row0[m + 1]);
        float target = x * (c.x + c.y + c.z + c.w);
        // The child holding `target`, or the last non-empty one when rounding carries
        // `target` past the sum. An empty child's sum equals the one before it, so no comparison
        // stops at it.
        float3 sums = float3(c.x, c.x + c.y, c.x + c.y + c.z);
        uint pick = uint(target >= sums.x) + uint(target >= sums.y) + uint(target >= sums.z);
        if (!(c[pick] > 0.0))
            pick = c.z > 0.0 ? 2 : c.y > 0.0 ? 1 : 0;
        w = c[pick];
        x = clamp((target - float4(0.0, sums)[pick]) / w, 0.0, ONE_BELOW_ONE);
        t = 2 * t + uint2(pick & 1, pick >> 1);
    }
    pdf = w / total * float(n * n) * INV_FOUR_PI;
    return equal_area_to_dir((float2(t) + u.yz) / float(n));
}

/// The radiance a texel of the baked map holds: the mean of `E.baked_radiance` at $2 \times 2$
/// points, with the domes of `scene` (nullptr for none) added, non-finite values dropped and the
/// result capped to what RGBA16F holds.
public float3 bake_texel<E : IEnvironment>(uint64_t data, SceneRoot* scene, float3 focus, uint2 texel, uint n)
{
    float3 sum = float3(0.0);
    for (uint k = 0; k < 4; k++)
    {
        float2 st = (float2(texel) + 0.25 + 0.5 * float2(k & 1, k >> 1)) / float(n);
        float3 dir = equal_area_to_dir(st);
        float3 c = E.baked_radiance(data, dir, focus);
        if (scene != nullptr)
            c += scene_domes(scene, dir);
        if (all(isfinite(c)))
            sum += max(c, 0.0);
    }
    return min(sum * 0.25, 65504.0);
}

/// Root of the bake kernel.
public struct BakeRoot
{
    /// The scene; its `environment` is the linked environment's data.
    SceneRoot* scene;
    /// One rgb sum per $8 \times 8$ workgroup.
    float4* partials;
    /// Level 0 of the pyramid; the bake writes luminance there.
    float* luminance;
    WImage2D<float4> map;  ///< the radiance map the bake writes
    uint size;             ///< the map's width and height, a power of two
    /// The scene's first focus in render space.
    float4 focus;
}

static groupshared float3 bake_sums[64];

/// One texel of the bake, for an $8 \times 8$ workgroup: writes the map texel and its luminance and
/// the workgroup's rgb sum.
public void bake_environment<E : IEnvironment>(BakeRoot r, uint2 texel, uint lane, uint group)
{
    float3 c = bake_texel<E>(r.scene.environment, r.scene, r.focus.xyz, texel, r.size);
    r.map.store(texel, float4(quantize_half(c, 0.5), 1.0));
    r.luminance[texel.y * r.size + texel.x] = luminance_rec2020(c);
    bake_sums[lane] = c;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (lane < s)
            bake_sums[lane] += bake_sums[lane + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0)
        r.partials[group] = float4(bake_sums[0], 0.0);
}
