// ReSTIR DI's spatial pass (`restir`): each pixel's reservoir resampled with those of neighbors
// whose surfaces agree with its own, by defensive pairwise MIS with confidence weights, kept as
// the pixel's history and written as its first light (`FirstLight`).
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.random;
import orr_scene.surface;
import orr_scene.view;
import orr_lighting.light_sampling;
import orr_lighting.restir;
import orr_lighting.specialize;

extern struct Surface : ISurfaces = StandardSurface;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(RestirRoot);

static const uint SPATIAL_STREAM = 0x2C1B3C6D;

// `ref_resolve`'s target at the surface recorded in `s`, at render-space `x`.
float target_at(LightSetGpu* set, SurfaceRecord s, float3 x, LightRef y, LightSample sample)
{
    float geometry;
    uint point;
    return target(s, ref_resolve(set, y, sample, x, geometry, point), geometry);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    RestirRoot r = root;
    uint2 pixel = id.xy;
    uint2 extent = r.gbuffer.extent;
    if (any(pixel >= extent))
        return;
    uint index = pixel.y * r.width + pixel.x;
    SurfaceRecord record = r.surfaces[index];
    Reservoir own = r.temporal[index];
    if (!has_surface(record))
    {
        r.history[index] = Reservoir();
        r.first_lights[index] = FirstLight();
        return;
    }
    float3 eye = r.view.eye_render.xyz;
    float3 x = record.q + eye;
    LocalLights* local = restir_local(r, pixel);
    Sampler rng = Sampler(pixel, r.frame, r.seed ^ SPATIAL_STREAM);

    // The neighbors: points of a disc of `radius` pixels along a spiral turned per pixel and
    // frame, each kept where its surface agrees with this one's.
    uint found[RESTIR_MAX_NEIGHBORS];
    uint count = 0;
    float c_n = 0.0;
    uint neighbors = (r.flags & RESTIR_SPATIAL) != 0 ? min(r.neighbors, RESTIR_MAX_NEIGHBORS) : 0;
    float2 turn = rng.next2();
    for (uint i = 0; i < neighbors; i++)
    {
        float rho = r.radius * sqrt((float(i) + turn.x) / float(neighbors));
        float phi = TWO_PI * (float(i) * 0.618034 + turn.y);
        int2 at = int2(pixel) + int2(round(rho * float2(cos(phi), sin(phi))));
        if (any(at < 0) || any(at >= int2(extent)) || all(at == int2(pixel)))
            continue;
        uint j = uint(at.y) * r.width + uint(at.x);
        SurfaceRecord n = r.surfaces[j];
        if (!similar(record, x, n, n.q + eye))
            continue;
        Reservoir rj = r.temporal[j];
        if (!shiftable(rj.light) && rj.confidence <= 0.0)
            continue;
        found[count] = j;
        count++;
        c_n += rj.confidence;
    }

    // Defensive pairwise MIS (GRIS supplemental S.1.2; the 2023 ReSTIR course, algorithm 7): each
    // neighbor's sample is weighed against this pixel's target alone, and this pixel's against each
    // neighbor's in turn.
    float c_c = own.confidence;
    float c_tot = c_c + c_n;
    Stream out = empty_stream();
    LightSample own_sample = LightSample();
    float own_target = 0.0;
    if (own.weight > 0.0)
    {
        own_sample = ref_sample<Surface>(r.set, local, own.light);
        own_target = target_at(r.set, record, x, own.light, own_sample);
    }
    float m_c = c_c / c_tot;
    for (uint k = 0; k < count; k++)
    {
        uint j = found[k];
        SurfaceRecord n = r.surfaces[j];
        float3 y = n.q + eye;
        Reservoir rj = r.temporal[j];
        // This pixel's sample against neighbor j.
        if (own_target > 0.0)
        {
            float t_j = shiftable(own.light) ? target_at(r.set, n, y, own.light, own_sample) : 0.0;
            m_c += rj.confidence / c_tot * c_c * own_target / (c_n * t_j + c_c * own_target);
        }
        // Neighbor j's sample against this pixel.
        if (rj.weight > 0.0 && shiftable(rj.light))
        {
            LightSample s = ref_sample<Surface>(r.set, local, rj.light);
            float t_c = target_at(r.set, record, x, rj.light, s);
            float t_j = target_at(r.set, n, y, rj.light, s);
            float m = rj.confidence / c_tot * c_n * t_j / (c_n * t_j + c_c * t_c);
            out.add(rj.light, m * t_c * rj.weight, t_c, rng.next());
        }
    }
    if (own_target > 0.0)
        out.add(own.light, m_c * own_target * own.weight, own_target, rng.next());
    Reservoir kept = out.finish(c_tot);
    r.history[index] = kept;

    // The first light: the kept sample with this pixel's density for it, so that the path's
    // NEE/BSDF MIS weight is its own, and the scale that turns the path's weight for it as a lone
    // candidate, `scale / pdf`, into the reservoir's weight per sr.
    FirstLight first = FirstLight();
    if (kept.weight > 0.0)
    {
        LightSample s = ref_sample<Surface>(r.set, local, kept.light);
        float geometry;
        uint point;
        ResolvedLightSample c = ref_resolve(r.set, kept.light, s, x, geometry, point);
        if (c.pdf > 0.0 && geometry > 0.0)
        {
            first.sample = s;
            first.point = point;
            first.scale = kept.weight * geometry * c.pdf;
        }
    }
    r.first_lights[index] = first;
}
