// ReSTIR DI's initial pass (`restir`): each G-buffer pixel's surface record, its candidates drawn
// as its path's first vertex would draw them and resampled into one, and that resampled with the
// reservoir last frame left where the surface was.
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.random;
import orr_scene.gbuffer;
import orr_scene.surface;
import orr_scene.view;
import orr_lighting.bsdf;
import orr_lighting.light_sampling;
import orr_lighting.path;
import orr_lighting.restir;
import orr_lighting.specialize;

extern struct Surface : ISurfaces = StandardSurface;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(RestirRoot);

// The stream of the sampler a pixel's candidates are drawn from, apart from its path's.
static const uint RESTIR_STREAM = 0x5E517D11;

// `pixel`'s reservoir after the initial pass, in `record` its surface's record and in `canonical_light`
// the first light of its canonical sample alone, which the spatial pass leaves in place where the
// pixel's path takes that sample (`RestirRoot.decorrelation`).
Reservoir initial(RestirRoot r, uint2 pixel, out SurfaceRecord record, out FirstLight canonical_light)
{
    record = SurfaceRecord();
    canonical_light = FirstLight();
    PathVertex x;
    if (!gbuffer_vertex(r.scene, r.view, r.gbuffer, pixel, x))
        return Reservoir();
    Bsdf b;
    if (!first_vertex_bsdf(r.dielectric_flags, r.sss_flags, r.subsurface_table, r.view, x, b))
        return Reservoir();
    GSurface g = x.surface;
    bool two_sided = two_sided_nee(g, false);
    record = surface_record(g, b, g.position - r.view.eye_render.xyz, two_sided);
    NeeVertex v = nee_vertex(r.set, g.position, two_sided ? float3(0.0) : g.normal, pixel, nullptr);
    LocalLights* local = restir_local(r, pixel);
    v.local = local;
    // White noise from frame to frame, not the paths' sequence over frames: a reservoir carries
    // what earlier frames drew, and resampling it is unbiased only with draws independent of those.
    Sampler rng = Sampler(pixel, 0, hash_combine(r.seed ^ RESTIR_STREAM, r.frame));
    // The canonical sample: the candidates' picks are evenly spaced from one draw, so that no two
    // take one sample, and each is weighed by its target over the density it was drawn with in the
    // reference's measure.
    uint pick = rng.next_bits();
    uint stride = 0xffffffffu / max(r.candidates, 1u);
    float sum = 0.0;
    float won_target = 0.0;
    LightSample won = LightSample();
    uint won_point = 0;
    ResolvedLightSample won_c = no_candidate();
    for (uint i = 0; i < r.candidates; i++)
    {
        LightSample s = nee_tile_sample<true>(r.set, v, local != nullptr, pick + i * stride);
        uint point = nee_sample_point(s, rng);
        ResolvedLightSample c = resolve_light_sample(r.set, s, g.position, sample_point(point));
        float u = rng.next();
        if (!(c.pdf > 0.0))
            continue;
        float geometry = drawn_geometry(s, c);
        float t = target(record, c, geometry);
        float w = t / (c.pdf * geometry);
        if (!(w > 0.0) || !isfinite(w))
            continue;
        sum += w;
        if (u * sum < w)
        {
            won = s;
            won_point = point;
            won_c = c;
            won_target = t;
        }
    }
    Stream out = empty_stream();
    LightRef canonical = LightRef();
    float canonical_weight = 0.0;
    if (won_target > 0.0)
    {
        // Drawn here this frame, the winner holds this pixel's density for it.
        canonical_light.sample = won;
        canonical_light.point = won_point;
        canonical_light.scale = sum / (float(r.candidates) * won_target) * drawn_geometry(won, won_c) * won_c.pdf;
        canonical = light_ref(r.set, won, won_c);
        if (ref_kind(canonical) != REF_NONE)
            canonical_weight = sum / (float(r.candidates) * won_target);
    }
    float confidence = 1.0;
    // Last frame's reservoir at the surface's place then, where its record agrees.
    Reservoir h = Reservoir();
    SurfaceRecord before = SurfaceRecord();
    if ((r.flags & RESTIR_TEMPORAL) != 0 && (r.flags & RESTIR_RESET) == 0)
    {
        float2 extent = float2(r.gbuffer.extent);
        float2 uv = (float2(pixel) + 0.5) / extent;
        float2 previous_uv = uv + r.gbuffer.motion.get<Texture2D<float2>>().Load(int3(pixel, 0));
        // Where the motion leads off the image or to another surface, the surface may not have
        // moved: the motion of a moving part is the part's, and a still surface it uncovers takes
        // none.
        uint2 at[2] = { uint2(previous_uv * extent), pixel };
        uint tries = all(previous_uv >= 0.0) && all(previous_uv < 1.0) ? 2 : 1;
        uint first = 2 - tries;
        // Last frame's eye lies `eye_motion` behind this one's.
        float3 now = record.q + r.view.eye_motion.xyz;
        for (uint k = first; k < 2; k++)
        {
            uint index = at[k].y * r.width + at[k].x;
            SurfaceRecord held = r.previous_surfaces[index];
            if (has_surface(held) && dot(record_normal(held), record_normal(record)) >= 0.9
                && abs(length(held.q) - length(now)) <= 0.1 * length(now))
            {
                before = held;
                h = r.history[index];
                break;
            }
        }
    }
    float3 eye = r.view.eye_render.xyz;
    float3 then = before.q + eye - r.view.eye_motion.xyz;
    // Last frame's surface counts with its confidence wherever it matched, also where its
    // reservoir holds no sample or one this frame cannot read (its weight is 0 there, or it took
    // an emissive point): it could have drawn the canonical sample, so the canonical sample's
    // weight must count its share.
    // Targets read a sample's light and not its density, so the samples here skip the local
    // sampler's lookup: the spatial pass gives the kept one its density.
    float c_c = 1.0;
    float c_t = has_surface(before) ? min(h.confidence, r.confidence_cap) : 0.0;
    bool reused = c_t > 0.0 && shiftable(h.light) && h.weight > 0.0;
    if (canonical_weight > 0.0)
    {
        // The canonical sample's generalized balance weight against last frame's surface.
        float t_c = won_target;
        float t_t = 0.0;
        if (c_t > 0.0 && shiftable(canonical))
        {
            float geometry;
            uint point;
            LightSample s = ref_sample<Surface>(r.set, nullptr, canonical);
            t_t = target(before, ref_resolve(r.set, canonical, s, then, geometry, point), geometry);
        }
        float m = c_c * t_c / (c_c * t_c + c_t * t_t);
        out.add(canonical, m * t_c * canonical_weight, t_c, rng.next());
    }
    if (reused)
    {
        LightSample s = ref_sample<Surface>(r.set, nullptr, h.light);
        float geometry;
        uint point;
        float t_c = target(record, ref_resolve(r.set, h.light, s, g.position, geometry, point), geometry);
        float t_t = target(before, ref_resolve(r.set, h.light, s, then, geometry, point), geometry);
        float m = c_t * t_t / (c_c * t_c + c_t * t_t);
        out.add(h.light, m * t_c * h.weight, t_c, rng.next());
    }
    return out.finish(c_c + c_t);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    RestirRoot r = root;
    if (any(id.xy >= r.gbuffer.extent))
        return;
    uint index = id.y * r.width + id.x;
    SurfaceRecord record;
    FirstLight canonical;
    r.temporal[index] = initial(r, id.xy, record, canonical);
    r.surfaces[index] = record;
    r.first_lights[index] = canonical;
}
