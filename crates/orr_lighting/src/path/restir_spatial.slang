// ReSTIR DI's spatial pass (`restir`): each pixel's reservoir resampled with those of neighbors
// whose surfaces agree with its own, by defensive pairwise MIS with confidence weights, kept as
// the pixel's history and written as its first light (`FirstLight`). By chance a pixel's path
// takes its initial pass's sample instead, which that pass left as its first light: reused samples
// repeat across pixels and frames, and a denoiser that takes noise for signal where it repeats
// sees some fresh noise there. Either sample's weight estimates the pixel's light alone, so the
// choice, made by a chance that grows with the reservoir's confidence and never with its sample,
// keeps it unbiased.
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

// Points each neighbor is chosen from.
static const uint NEIGHBOR_TRIES = 4;
static const uint NO_NEIGHBOR = 0xffffffff;

// `ref_light`'s target at the surface recorded in `s`, at render-space `x`.
float target_at(LightSetGpu* set, SurfaceRecord s, float3 x, LightRef y, LightSample sample)
{
    float geometry;
    return target(s, ref_light(set, y, sample, x, geometry), geometry);
}

// Sample `y` (`ref_sample`'s `sample`) as the first light of the pixel whose surface is recorded
// in `s` at `x`, in `first` without its scale's reservoir weight: what `scale` multiplies by the
// kept reservoir's weight. Its target there.
float first_at(LightSetGpu* set, SurfaceRecord s, float3 x, LightRef y, LightSample sample, out FirstLight first)
{
    float geometry;
    uint point;
    ResolvedLightSample c = ref_resolve(set, y, sample, x, geometry, point);
    first = FirstLight();
    if (!(c.pdf > 0.0) || !(geometry > 0.0))
        return 0.0;
    first.sample = sample;
    first.point = point;
    first.scale = geometry * c.pdf;
    return target(s, c, geometry);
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
        return;
    }
    float3 eye = r.view.eye_render.xyz;
    float3 x = record.q + eye;
    LocalLights* local = restir_local(r, pixel);
    // White noise from frame to frame, not the paths' sequence over frames: a reservoir carries
    // what earlier frames drew, and resampling it is unbiased only with draws independent of those.
    Sampler rng = Sampler(pixel, 0, hash_combine(r.seed ^ SPATIAL_STREAM, r.frame));

    // The neighbors, chosen by how well their surfaces suit this one's (`compatibility`;
    // Junkins et al. 2026): each from a few points of its own stretch of a spiral through a disc
    // of `radius` pixels, turned per pixel and frame, by weighted reservoir sampling of their
    // scores, or the first whose score passes a half. A choice by surfaces alone leaves the
    // resampling unbiased whichever neighbors it takes.
    // This pixel, then the neighbors it finds.
    uint found[RESTIR_MAX_NEIGHBORS + 1];
    found[0] = index;
    uint count = 0;
    float c_n = 0.0;
    // A pixel without history, freshly uncovered or after a cut, takes as many neighbors as it
    // may.
    uint neighbors = r.neighbors == 0 ? 0 : own.confidence > 1.0 ? r.neighbors : RESTIR_MAX_NEIGHBORS;
    uint points = neighbors * NEIGHBOR_TRIES;
    float2 turn = rng.next2();
    for (uint i = 0; i < neighbors; i++)
    {
        uint chosen = NO_NEIGHBOR;
        float sum = 0.0;
        for (uint t = 0; t < NEIGHBOR_TRIES; t++)
        {
            uint k = i * NEIGHBOR_TRIES + t;
            float rho = r.radius * sqrt((float(k) + turn.x) / float(points));
            float phi = TWO_PI * (float(k) * 0.618034 + turn.y);
            int2 at = int2(pixel) + int2(round(rho * float2(cos(phi), sin(phi))));
            float u = rng.next();
            if (any(at < 0) || any(at >= int2(extent)) || all(at == int2(pixel)))
                continue;
            uint j = uint(at.y) * r.width + uint(at.x);
            SurfaceRecord n = r.surfaces[j];
            float score = compatibility(record, x, n, n.q + eye);
            if (!(score > 0.0))
                continue;
            if (score > 0.5)
            {
                chosen = j;
                break;
            }
            sum += score;
            if (u * sum < score)
                chosen = j;
        }
        if (chosen == NO_NEIGHBOR)
            continue;
        count++;
        found[count] = chosen;
        c_n += r.temporal[chosen].confidence;
    }

    // Defensive pairwise MIS (GRIS supplemental S.1.2; the 2023 ReSTIR course, algorithm 7): each
    // neighbor's sample is weighed against this pixel's target alone, and this pixel's against each
    // neighbor's in turn.
    float c_c = own.confidence;
    float c_tot = c_c + c_n;
    Stream out = empty_stream();
    // The kept sample as this pixel's first light, scaled by all but the reservoir's weight.
    FirstLight first = FirstLight();
    LightSample own_sample = LightSample();
    FirstLight own_first = FirstLight();
    float own_target = 0.0;
    float m_c = c_c / c_tot;
    // This pixel's sample first, then each neighbor's: each is read and resolved here at one site,
    // so the kernel holds one copy of what reads a light.
    for (uint k = 0; k <= count; k++)
    {
        uint j = found[k];
        Reservoir rk = r.temporal[j];
        LightSample s = LightSample();
        FirstLight as_first = FirstLight();
        float t_c = 0.0;
        if (rk.weight > 0.0 && (k == 0 || shiftable(rk.light)))
        {
            s = ref_sample<Surface>(r.set, local, rk.light);
            t_c = first_at(r.set, record, x, rk.light, s, as_first);
        }
        if (k == 0)
        {
            own_sample = s;
            own_first = as_first;
            own_target = t_c;
            continue;
        }
        SurfaceRecord n = r.surfaces[j];
        float3 y = n.q + eye;
        // This pixel's sample against neighbor j.
        if (own_target > 0.0)
        {
            float t_j = shiftable(own.light) ? target_at(r.set, n, y, own.light, own_sample) : 0.0;
            m_c += rk.confidence / c_tot * c_c * own_target / (c_n * t_j + c_c * own_target);
        }
        // Neighbor j's sample against this pixel.
        if (t_c > 0.0)
        {
            float t_j = target_at(r.set, n, y, rk.light, s);
            float m = rk.confidence / c_tot * c_n * t_j / (c_n * t_j + c_c * t_c);
            if (out.add(rk.light, m * t_c * rk.weight, t_c, rng.next()))
                first = as_first;
        }
    }
    if (own_target > 0.0 && out.add(own.light, m_c * own_target * own.weight, own_target, rng.next()))
        first = own_first;
    Reservoir kept = out.finish(c_tot);
    r.history[index] = kept;
    if (rng.next() < r.decorrelation * saturate(c_tot / r.confidence_cap))
        return;

    // The first light: the kept sample with this pixel's density for it, so that the path's
    // NEE/BSDF MIS weight is its own, and the scale that turns the path's weight for it as a lone
    // candidate, `scale / pdf`, into the reservoir's weight per sr.
    if (kept.weight > 0.0)
        first.scale *= (r.flags & RESTIR_DROPS_BLOCKED) != 0 ? kept.weight : -kept.weight;
    else
        first = FirstLight();
    r.first_lights[index] = first;
}
