// Reservoir reuse of the first vertex's lights (ReSTIR DI) across pixels and frames: what the
// passes `path/restir_initial`, `path/restir_visibility` and `path/restir_spatial` share.
//
// Each pixel whose path starts on the G-buffer keeps a reservoir: a light sample by reference
// (`LightRef`), its unbiased contribution weight per unit of the reference's measure and its
// confidence. The initial pass draws the pixel's candidates from its tile or local sampler as
// the path's first vertex would, keeps one by resampling, and resamples it with the reservoir
// last frame's surface there held. The visibility pass drops a sample a shadow ray finds blocked.
// The spatial pass resamples it with its neighbors' and writes the pixel's first light
// (`FirstLight`), which the path's first vertex takes as its lone candidate.
//
// Every pixel resamples with the same target function, `target`, of a surface's record
// (`SurfaceRecord`): a cheap BSDF bound, not the material's, so that one pixel can weigh another's
// samples. The path shades with its full BSDF and its own NEE/BSDF MIS weight, which the
// reservoirs estimate as part of the integrand. Directional lights stay out of the reservoirs:
// the path draws them alone with its own share, and the first light's weight leaves that share
// out.
module restir;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_color.luminance;
import orr_scene.gbuffer;
import orr_scene.tables;
import orr_scene.view;
import orr_lighting.bsdf;
import orr_lighting.light_sampling;
import orr_lighting.subsurface;

// A pixel's reservoir, 24 B.
public struct Reservoir
{
    LightRef light;
    // The unbiased contribution weight, per unit of the reference's measure; 0 for none.
    float weight;
    // The confidence, in samples' worth.
    float confidence;
}

// What a pixel's surface resamples with (`target`), 20 B: none without RECORD_SURFACE.
public struct SurfaceRecord
{
    // Render-space position less the frame's eye (`ViewConstants.eye_render`).
    float3 q;
    // Octahedral snorm16 shading normal.
    uint normal;
    // unorm8 diffuse albedo, specular albedo and specular roughness from the low bits; in the
    // top byte unorm6 transmitted albedo, RECORD_SURFACE and RECORD_TWO_SIDED.
    uint params;
}

// The pixel has a surface that resamples light.
static const uint RECORD_SURFACE = 1u << 30;
// The surface takes light from both sides (`two_sided_nee`).
static const uint RECORD_TWO_SIDED = 1u << 31;

// `RestirRoot.flags`.
[Host] public static const uint RESTIR_RESET = 1;      // no history this frame
[Host] public static const uint RESTIR_TEMPORAL = 2;   // reuse last frame's reservoirs
[Host] public static const uint RESTIR_SPATIAL = 4;    // reuse neighbors' reservoirs

// The most spatial neighbors a pixel reuses.
[Host] public static const uint RESTIR_MAX_NEIGHBORS = 4;

// The passes' root.
public struct RestirRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    GBufferGpu* gbuffer;
    LightSetGpu* set;
    // The view's local light samplers, in rows of `local_columns`; null for none.
    LocalLights* local;
    // Last frame's reservoirs until the spatial pass writes this frame's.
    Reservoir* history;
    // The initial pass's reservoirs, which the spatial pass reads.
    Reservoir* temporal;
    SurfaceRecord* surfaces;
    SurfaceRecord* previous_surfaces;
    FirstLight* first_lights;
    // The paths' `PathRoot` fields that say where their first vertices walk (`first_vertex_bsdf`).
    SubsurfaceTableGpu* subsurface_table;
    uint dielectric_flags;
    uint sss_flags;
    uint width;
    uint local_columns;
    // The path's frame (`PathRoot.frame`) and seed, which place its local sampler tiles.
    uint frame;
    uint seed;
    uint candidates;
    uint neighbors;
    float radius;
    float confidence_cap;
    uint flags;
    // Most chance a pixel's path takes its initial pass's sample in place of the reused one.
    float decorrelation;
    uint _pad0;
    uint _pad1;
}

// The stream of the chance a pixel's path takes its own candidates' sample (`decorrelates`).
static const uint DECORRELATION_STREAM = 0x3D1C0BA7;

// Whether `pixel`'s path takes this frame the sample its own candidates gave in place of the
// reused one (`RestirRoot.decorrelation`), its reservoir after temporal reuse holding
// `confidence`: a chance that grows with the confidence and never with a sample, so either choice
// leaves the path unbiased, drawn alike by the initial pass, which writes those paths' first
// lights, and the spatial pass, which writes the rest.
public bool decorrelates(RestirRoot r, uint2 pixel, float confidence)
{
    if (!(r.decorrelation > 0.0))
        return false;
    Sampler rng = Sampler(pixel, 0, hash_combine(r.seed ^ DECORRELATION_STREAM, r.frame));
    return rng.next() < r.decorrelation * saturate(confidence / r.confidence_cap);
}

// `pixel`'s local light sampler, as the path's first vertex reads it (`pixel_local_lights`).
public LocalLights* restir_local(RestirRoot r, uint2 pixel)
{
    if (r.local == nullptr)
        return nullptr;
    uint2 t = (pixel + local_tile_offset(r.frame, r.seed)) / LOCAL_TILE;
    return r.local + t.y * r.local_columns + t.x;
}

// The record of surface `g` at `q` from the eye, whose BSDF `b` was prepared toward the eye,
// taking light from both sides where `two_sided`.
public SurfaceRecord surface_record(GSurface g, Bsdf b, float3 q, bool two_sided)
{
    LobeAlbedo a = b.albedo();
    float diffuse = luminance_rec2020(a.diffuse + a.subsurface);
    float specular = luminance_rec2020(a.specular);
    float transmitted = luminance_rec2020(a.transmission);
    SurfaceRecord s;
    s.q = q;
    s.normal = oct_encode_snorm16(g.normal);
    s.params = pack_unorm8(diffuse) | (pack_unorm8(specular) << 8) | (pack_unorm8(g.bsdf.specular_roughness) << 16)
        | (uint(round(saturate(transmitted) * 63.0)) << 24) | RECORD_SURFACE | (two_sided ? RECORD_TWO_SIDED : 0);
    return s;
}

public bool has_surface(SurfaceRecord s)
{
    return (s.params & RECORD_SURFACE) != 0;
}

public float3 record_normal(SurfaceRecord s)
{
    return oct_decode_snorm16(s.normal);
}

public bool record_two_sided(SurfaceRecord s)
{
    return (s.params & RECORD_TWO_SIDED) != 0;
}

// The target function: the luminance light `c` brings the surface recorded in `s` per unit of its
// reference's measure, with `geometry` (`ref_resolve`), under a bound of its BSDF: a Lambert
// diffuse and a GGX lobe at its albedos and roughness, transmitted light below a two-sided
// surface, and a floor of a fiftieth of that albedo on the sides it takes light from, so that no
// lobe the bound leaves out gives a weight far past it.
public float target(SurfaceRecord s, ResolvedLightSample c, float geometry)
{
    if (!(c.pdf > 0.0) || !(geometry > 0.0))
        return 0.0;
    float3 n = record_normal(s);
    float3 wo = -normalize(s.q);
    float cos_l = dot(n, c.dir);
    float diffuse = unpack_unorm8(s.params & 0xff);
    float specular = unpack_unorm8((s.params >> 8) & 0xff);
    float roughness = unpack_unorm8((s.params >> 16) & 0xff);
    float transmitted = float((s.params >> 24) & 0x3f) / 63.0;
    bool two_sided = record_two_sided(s);
    float albedo = diffuse + specular + transmitted;
    float f = 0.0;
    if (cos_l > 0.0)
    {
        float cos_o = max(dot(n, wo), 0.05);
        float3 h = normalize(wo + c.dir);
        float a = max(roughness * roughness, 0.05);
        float a2 = a * a;
        float nh = saturate(dot(n, h));
        float d = nh * nh * (a2 - 1.0) + 1.0;
        float ggx = a2 / (PI * d * d);
        f = (diffuse + 0.02 * albedo) * INV_PI * cos_l + specular * ggx / (4.0 * cos_o);
    }
    else if (two_sided)
        f = (diffuse + transmitted + 0.02 * albedo) * INV_PI * -cos_l;
    return luminance_rec2020(c.radiance) * f * geometry;
}

// A reservoir being filled by weighted reservoir sampling.
public struct Stream
{
    LightRef light;
    // The kept sample's target at the pixel resampling.
    float target;
    float sum;
    float confidence;

    // Keeps `light`, whose target is `t`, in place of the kept sample with chance `w` over the
    // sum of the weights so far, from uniform `u`; whether it kept it.
    [mutating]
    bool add(LightRef y, float w, float t, float u)
    {
        if (!(w > 0.0) || !isfinite(w))
            return false;
        sum += w;
        if (u * sum < w)
        {
            light = y;
            target = t;
            return true;
        }
        return false;
    }

    // The reservoir: weight `sum / target` (the stream's resampling weights hold the MIS weights
    // and the counts), at confidence `c`.
    Reservoir finish(float c)
    {
        Reservoir r;
        r.light = light;
        r.weight = target > 0.0 ? sum / target : 0.0;
        r.confidence = c;
        if (!(r.weight > 0.0) || !isfinite(r.weight))
        {
            r.light = LightRef();
            r.weight = 0.0;
        }
        return r;
    }
}

public Stream empty_stream()
{
    Stream s;
    s.light = LightRef();
    s.target = 0.0;
    s.sum = 0.0;
    s.confidence = 0.0;
    return s;
}

// Whether reservoirs may carry reference `r` to another pixel or frame: an emissive point faces
// each vertex anew and is read only in the frame that drew it.
public bool shiftable(LightRef r)
{
    uint k = ref_kind(r);
    return k != REF_NONE && k != REF_ROUND;
}

// How well surface `n` at `y` suits surface `s` at `x` as a neighbor whose samples it reuses
// (Junkins et al. 2026, "Compatibility-guided neighbor selection"): its normal's agreement to the
// eighth power, falling off with the distance between the points over a length that grows with
// `s`'s distance from the eye; 0 without a surface or facing away.
public float compatibility(SurfaceRecord s, float3 x, SurfaceRecord n, float3 y)
{
    if (!has_surface(n))
        return 0.0;
    float facing = max(dot(record_normal(s), record_normal(n)), 0.0);
    float f2 = facing * facing;
    float f4 = f2 * f2;
    // s = sqrt(0.05 d^2 / pi).
    float length_scale = length(s.q) * sqrt(0.05 * INV_PI);
    return f4 * f4 * exp(-length(y - x) / length_scale);
}
