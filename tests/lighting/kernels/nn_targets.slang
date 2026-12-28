// What `nn_fit` fits small networks to: orr's own functions, the inputs they are drawn at, and what
// a network sees of them.
module nn_targets;

import orr_shaders.abi;
import orr_shaders.random;
import orr_scene.gbuffer;
import orr_lighting.bsdf;
import orr_lighting.film;
import orr_lighting.openpbr;
import orr_lighting.subsurface;

public struct Context
{
    public SubsurfaceTableGpu* subsurface;
}

// `I` inputs, a multiple of 4.
public interface ITarget<let I : int>
{
    associatedtype Raw;
    // The inputs of draw `h`, which a caller would hold anyway.
    static Raw draw(uint h);
    static float3 exact(Context c, Raw r);
    // What the network sees, in about -1 to 1.
    static void features(Raw r, out float x[I]);
    // The network's outputs for `y`, and the value of outputs `o`.
    static float3 encode(Raw r, float3 y);
    static float3 decode(Raw r, float3 o);
}

public uint next(inout uint h)
{
    h = pcg(h);
    return h;
}

public float unit(inout uint h)
{
    return float(next(h) >> 8) * (1.0 / 16777216.0);
}

float schlick(float c)
{
    float m = 1.0 - c;
    float m2 = m * m;
    return m2 * m2 * m;
}

float f0_of(float a, float b)
{
    float r = (a - b) / (a + b);
    return r * r;
}

// One trilinear look-up of OpenPBR's tables: 8 texels.
public struct Energy : ITarget<4>
{
    public struct Raw
    {
        float ior;
        float alpha;
        float c;
    }
    public static Raw draw(uint h)
    {
        Raw r;
        r.ior = lerp(1.05, 2.5, unit(h));
        float rough = unit(h);
        r.alpha = max(rough * rough, 1e-3);
        r.c = max(unit(h), 0.01);
        return r;
    }
    public static float3 exact(Context c, Raw r)
    {
        return float3(openpbr_look_up_opaque_dielectric_energy_complement(r.ior, r.alpha, r.c));
    }
    public static void features(Raw r, out float x[4])
    {
        x[0] = 2.0 * r.c - 1.0;
        x[1] = 2.0 * sqrt(r.alpha) - 1.0;
        x[2] = 5.0 * f0_of(r.ior, 1.0);
        x[3] = schlick(r.c);
    }
    public static float3 encode(Raw r, float3 y)
    {
        return y;
    }
    public static float3 decode(Raw r, float3 o)
    {
        return o;
    }
}

// The reflectance of a thin film on a dielectric.
public struct Film : ITarget<16>
{
    public struct Raw
    {
        float c;
        float film;
        float base;
        float thickness;
    }
    public static Raw draw(uint h)
    {
        Raw r;
        r.c = max(unit(h), 0.01);
        r.film = lerp(1.1, 2.0, unit(h));
        r.base = lerp(1.1, 2.0, unit(h));
        r.thickness = lerp(50.0, 1000.0, unit(h));
        return r;
    }
    public static float3 exact(Context c, Raw r)
    {
        return film_reflectance(r.c, 1.0, r.film, r.base, float3(0.0), float3(0.0), true, false, r.thickness).dielectric;
    }
    public static void features(Raw r, out float x[16])
    {
        float cf = sqrt(1.0 - (1.0 - r.c * r.c) / (r.film * r.film));
        float opd = 2.0 * r.film * r.thickness * cf;
        float3 s, c;
        sincos(float3(0.0104821602, 0.0114132701, 0.0139430403) * opd, s, c);
        // The fringes fade with the path difference and grow with both interfaces' reflection.
        float fade = exp(-2e-7 * opd * opd);
        x[0] = 2.0 * r.c - 1.0;
        x[1] = schlick(r.c);
        x[2] = 5.0 * f0_of(r.film, 1.0);
        x[3] = 5.0 * f0_of(r.film, r.base);
        x[4] = 2.0 * (r.base - r.film);
        x[5] = opd * 0.0005 - 1.0;
        x[6] = fade;
        x[7] = 2.0 * cf - 1.0;
        x[8] = s.x * fade;
        x[9] = s.y * fade;
        x[10] = s.z * fade;
        x[11] = c.x * fade;
        x[12] = c.y * fade;
        x[13] = c.z * fade;
        x[14] = 10.0 * (r.film - 1.0) / (r.film + 1.0) * (r.film - r.base) / (r.film + r.base);
        x[15] = 5.0 * f0_of(r.base, 1.0);
    }
    public static float3 encode(Raw r, float3 y)
    {
        return sqrt(y);
    }
    public static float3 decode(Raw r, float3 o)
    {
        return o * o;
    }
}

// The scattering albedo of a subsurface color: 48 loads.
public struct WalkAlbedo : ITarget<8>
{
    public struct Raw
    {
        float3 color;
        float g;
        float rough;
        float ior;
    }
    public static Raw draw(uint h)
    {
        Raw r;
        r.color = float3(unit(h), unit(h), unit(h));
        r.g = lerp(-0.9, 0.9, unit(h));
        r.rough = unit(h);
        r.ior = lerp(1.0, 2.0, unit(h));
        return r;
    }
    public static float3 exact(Context c, Raw r)
    {
        return subsurface_albedo(c.subsurface, r.color, r.g, r.rough, r.ior);
    }
    public static void features(Raw r, out float x[8])
    {
        x[0] = 2.0 * r.color.x - 1.0;
        x[1] = 2.0 * r.color.y - 1.0;
        x[2] = 2.0 * r.color.z - 1.0;
        x[3] = r.g;
        x[4] = 2.0 * r.rough - 1.0;
        x[5] = 1.0 - 1.0 / (r.ior * r.ior);
        x[6] = r.g * r.g;
        x[7] = 1.0;
    }
    // Van de Hulst's s, which the table holds too.
    public static float3 encode(Raw r, float3 y)
    {
        return sqrt(max((1.0 - y) / (1.0 - r.g * y), 0.0));
    }
    public static float3 decode(Raw r, float3 o)
    {
        float3 s = saturate(o);
        return (1.0 - s * s) / (1.0 - r.g * s * s);
    }
}

// What a walk stopped inside a plane surface would yet carry out: 96 loads.
public struct WalkShare : ITarget<12>
{
    public struct Raw
    {
        float3 albedo;
        float3 depth;
        float g;
        float c;
        float ior;
    }
    public static Raw draw(uint h)
    {
        Raw r;
        // As even in s as in depth on a log scale.
        float3 s = float3(unit(h), unit(h), unit(h));
        r.g = lerp(-0.9, 0.9, unit(h));
        r.albedo = (1.0 - s * s) / (1.0 - r.g * s * s);
        r.depth = exp2(lerp(-4.0, 5.0, unit(h)) + 2.0 * (float3(unit(h), unit(h), unit(h)) - 0.5));
        r.c = 2.0 * unit(h) - 1.0;
        r.ior = lerp(1.0, 2.0, unit(h));
        return r;
    }
    public static float3 exact(Context c, Raw r)
    {
        Walk e = Walk();
        e.ior = r.ior;
        e.volume.extinction = r.depth;
        e.volume.albedo = r.albedo;
        e.volume.anisotropy = r.g;
        return capped_walk_share(c.subsurface, e, float3(0.0, 0.0, -1.0), float3(sqrt(max(1.0 - r.c * r.c, 0.0)), 0.0, r.c), float3(0.0),
            float3(0.0, 0.0, 1.0), 0.0);
    }
    public static void features(Raw r, out float x[12])
    {
        float3 transport = 1.0 - r.g * r.albedo;
        float3 s = sqrt(saturate((1.0 - r.albedo) / transport));
        float3 tau = r.depth * transport;
        for (int k = 0; k < 3; k++)
        {
            x[k] = 2.0 * s[k] - 1.0;
            x[3 + k] = 0.4 * log2(1.0 + tau[k]) - 1.0;
            x[6 + k] = 0.2 * min(s[k] * tau[k], 20.0) - 1.0;
        }
        x[9] = r.g;
        x[10] = r.c;
        x[11] = 1.0 - 1.0 / (r.ior * r.ior);
    }
    public static float3 encode(Raw r, float3 y)
    {
        return 0.25 * log(max(y, 1e-5));
    }
    public static float3 decode(Raw r, float3 o)
    {
        return exp(4.0 * o);
    }
}

// A metal or an opaque dielectric under a coat and fuzz, seen along `wo` in the plane y = 0.
public struct Surface
{
    float3 wo;
    float3 base;
    float metal;
    float rough;
    float ior;
    float coat;
    float coat_rough;
    float fuzz;
    float fuzz_rough;
}

Surface draw_surface(inout uint h)
{
    Surface s;
    float c = max(unit(h), 0.02);
    s.wo = float3(sqrt(1.0 - c * c), 0.0, c);
    s.base = float3(unit(h), unit(h), unit(h));
    // Mostly one or the other, as materials are.
    s.metal = saturate(2.0 * unit(h) - 0.5);
    s.rough = lerp(0.1, 1.0, unit(h));
    s.ior = lerp(1.3, 1.8, unit(h));
    s.coat = saturate(2.0 * unit(h) - 0.5);
    s.coat_rough = lerp(0.1, 0.6, unit(h));
    s.fuzz = saturate(2.0 * unit(h) - 1.0);
    s.fuzz_rough = lerp(0.2, 0.8, unit(h));
    return s;
}

Bsdf prepare(Surface s)
{
    BsdfParams p = BsdfParams();
    p.base_color = s.base;
    p.metalness = s.metal;
    p.specular_color = float3(1.0);
    p.specular_weight = 1.0;
    p.specular_roughness = s.rough;
    p.specular_ior = s.ior;
    p.transmission_color = float3(1.0);
    p.subsurface_color = float3(1.0);
    p.subsurface_radius = float3(1.0);
    p.coat_weight = s.coat;
    p.coat_color = float3(1.0);
    p.coat_roughness = s.coat_rough;
    p.coat_ior = 1.6;
    p.coat_darkening = 1.0;
    p.coat_normal = float3(0.0, 0.0, 1.0);
    p.fuzz_weight = s.fuzz;
    p.fuzz_color = float3(1.0);
    p.fuzz_roughness = s.fuzz_rough;
    p.thin_film_ior = 1.4;
    p.flags = BSDF_COAT | BSDF_FUZZ;
    float3 n = float3(0.0, 0.0, 1.0);
    return bsdf_prepare(p, n, n, s.wo);
}

// The BSDF times cosine toward one light, its preparation included.
public struct Eval : ITarget<24>
{
    public struct Raw
    {
        Surface s;
        float3 wi;
    }
    public static Raw draw(uint h)
    {
        Raw r;
        r.s = draw_surface(h);
        // Half over the hemisphere by cosine, half around the mirror direction by the roughness.
        float u = unit(h), phi = 6.2831853 * unit(h);
        float2 circle = float2(cos(phi), sin(phi));
        if (unit(h) < 0.5)
            r.wi = float3(sqrt(u) * circle, sqrt(1.0 - u));
        else
        {
            float a = unit(h) < 0.5 ? r.s.rough : r.s.coat_rough;
            float a4 = a * a * a * a;
            float c = sqrt((1.0 - u) / (1.0 + (a4 - 1.0) * u));
            float3 m = float3(sqrt(max(1.0 - c * c, 0.0)) * circle, c);
            r.wi = 2.0 * dot(m, r.s.wo) * m - r.s.wo;
        }
        r.wi.z = max(r.wi.z, 0.01);
        r.wi = normalize(r.wi);
        return r;
    }
    public static float3 exact(Context c, Raw r)
    {
        return prepare(r.s).eval(r.wi);
    }
    static float lobe(float hz2, float rough)
    {
        float a2 = rough * rough * rough * rough;
        float d = hz2 * (a2 - 1.0) + 1.0;
        return 0.1 * log2(a2 / (d * d));
    }
    public static void features(Raw r, out float x[24])
    {
        Surface s = r.s;
        float3 m = normalize(s.wo + r.wi);
        float hz2 = m.z * m.z;
        float c = dot(m, r.wi);
        x[0] = 2.0 * s.wo.z - 1.0;
        x[1] = 2.0 * r.wi.z - 1.0;
        x[2] = 2.0 * m.z - 1.0;
        x[3] = 2.0 * c - 1.0;
        x[4] = schlick(c);
        x[5] = lobe(hz2, s.rough);
        x[6] = lobe(hz2, s.coat_rough);
        x[7] = 0.2 * log2(r.wi.z);
        x[8] = 0.2 * log2(s.wo.z);
        x[9] = 0.2 * log2(s.base.x + 0.01);
        x[10] = 0.2 * log2(s.base.y + 0.01);
        x[11] = 0.2 * log2(s.base.z + 0.01);
        x[12] = s.metal;
        x[13] = 2.0 * s.rough - 1.0;
        x[14] = 4.0 * (s.ior - 1.5);
        x[15] = s.coat;
        x[16] = 2.0 * s.coat_rough - 1.0;
        x[17] = s.fuzz;
        x[18] = 2.0 * s.fuzz_rough - 1.0;
        x[19] = dot(s.wo, r.wi);
        x[20] = 2.0 * s.base.x - 1.0;
        x[21] = 2.0 * s.base.y - 1.0;
        x[22] = 2.0 * s.base.z - 1.0;
        x[23] = s.coat * lobe(hz2, s.coat_rough);
    }
    public static float3 encode(Raw r, float3 y)
    {
        return 0.25 * log2(y + 0.005);
    }
    public static float3 decode(Raw r, float3 o)
    {
        return max(exp2(4.0 * o) - 0.005, 0.0);
    }
}

// The share of light the same surface scatters toward the view, its preparation included.
public struct Albedo : ITarget<12>
{
    public typealias Raw = Surface;
    public static Raw draw(uint h)
    {
        return draw_surface(h);
    }
    public static float3 exact(Context c, Raw r)
    {
        LobeAlbedo a = prepare(r).albedo();
        return a.diffuse + a.specular;
    }
    public static void features(Raw s, out float x[12])
    {
        x[0] = 2.0 * s.wo.z - 1.0;
        x[1] = schlick(s.wo.z);
        x[2] = 2.0 * s.base.x - 1.0;
        x[3] = 2.0 * s.base.y - 1.0;
        x[4] = 2.0 * s.base.z - 1.0;
        x[5] = s.metal;
        x[6] = 2.0 * s.rough - 1.0;
        x[7] = 4.0 * (s.ior - 1.5);
        x[8] = s.coat;
        x[9] = 2.0 * s.coat_rough - 1.0;
        x[10] = s.fuzz;
        x[11] = 2.0 * s.fuzz_rough - 1.0;
    }
    public static float3 encode(Raw r, float3 y)
    {
        return y;
    }
    public static float3 decode(Raw r, float3 o)
    {
        return o;
    }
}
