// Bounced light reuse's spatial pass (`bounce_reuse`): each pixel's reservoir resampled with those of
// the pixels it is paired with, by defensive pairwise MIS with confidence weights. The image takes
// every sample at its resampling weight, color by color, and the next frame the one kept. By chance a
// pixel shows its own path's light instead: reused samples repeat across pixels and frames, and a
// denoiser takes noise that repeats for signal.
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_color.luminance;
import orr_scene.gbuffer;
import orr_scene.surface;
import orr_scene.view;
import orr_lighting.bounce_record;
import orr_lighting.bounce_reuse;
import orr_lighting.bsdf;
import orr_lighting.light_sampling;
import orr_lighting.shadow;
import orr_lighting.path;
import orr_lighting.restir;
import orr_lighting.specialize;

extern struct Surface : ISurfaces = StandardSurface;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(BounceReuseRoot);

static const uint SPATIAL_STREAM = 0x3D9A7F21;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    BounceReuseRoot r = root;
    uint2 extent = r.gbuffer.extent;
    if (any(id.xy >= extent))
        return;
    uint index = id.y * r.width + id.x;
    SurfaceRecord record = r.surfaces[index];
    if (!has_surface(record))
    {
        r.history[index] = BounceReservoir();
        r.seeds[index] = 0;
        return;
    }
    Sampler rng = bounce_sampler(r, id.xy, SPATIAL_STREAM);
    BounceReservoir own = r.temporal[index];
    float3 own_light = unpack_ratio(own.light);
    float own_target = own.weight > 0.0 ? luminance_rec2020(unpack_ratio(own.response) * own_light) : 0.0;

    uint found[BOUNCE_PAIRS];
    float c_n = 0.0;
    for (uint k = 0; k < BOUNCE_PAIRS; k++)
    {
        found[k] = 0xffffffff;
        if (k >= r.neighbors)
            continue;
        int2 at = bounce_partner(r, k, id.xy);
        if (any(at < 0) || any(at >= int2(extent)))
            continue;
        uint j = uint(at.y) * r.width + uint(at.x);
        // A pixel linked to itself has nothing to give.
        if (j == index || !bounce_alike(record, r.surfaces[j]))
            continue;
        found[k] = j;
        c_n += r.temporal[j].confidence;
    }

    // Defensive pairwise MIS (the 2023 ReSTIR course, algorithm 7).
    float c_c = own.confidence;
    float c_tot = c_c + c_n;
    float m_c = c_c / c_tot;
    float3 shown = float3(0.0);
    BounceReservoir kept = own;
    float kept_target = own_target;
    float sum = 0.0;
    for (uint k = 0; k < BOUNCE_PAIRS; k++)
    {
        uint j = found[k];
        if (j == 0xffffffff)
            continue;
        BounceReservoir y = r.temporal[j];
        // This pixel's sample against the partner.
        if (own_target > 0.0)
        {
            float there = luminance_rec2020(unpack_ratio(r.shifts[j * BOUNCE_PAIRS + k]) * own_light);
            m_c += y.confidence / c_tot * c_c * own_target / (c_n * there + c_c * own_target);
        }
        // The partner's against this pixel.
        if (!(y.weight > 0.0))
            continue;
        uint2 packed = r.shifts[index * BOUNCE_PAIRS + k];
        float3 light = unpack_ratio(y.light);
        float3 lit = unpack_ratio(packed) * light;
        float here = luminance_rec2020(lit);
        if (!(here > 0.0))
            continue;
        float there = luminance_rec2020(unpack_ratio(y.response) * light);
        float m = y.confidence / c_tot * c_n * there / (c_n * there + c_c * here);
        float w = m * here * y.weight;
        if (!(w > 0.0) || !isfinite(w))
            continue;
        shown += m * y.weight * lit;
        sum += w;
        if (rng.next() * sum < w)
        {
            kept = y;
            kept.response = packed;
            kept_target = here;
        }
    }
    if (own_target > 0.0)
    {
        float w = m_c * own_target * own.weight;
        shown += m_c * own.weight * unpack_ratio(own.response) * own_light;
        sum += w;
        if (rng.next() * sum < w)
        {
            kept = own;
            kept_target = own_target;
        }
    }
    bool holds = sum > 0.0 && isfinite(sum) && kept_target > 0.0;
    kept.weight = holds ? sum / kept_target : 0.0;
    kept.confidence = c_tot;
    r.history[index] = kept;
    r.seeds[index] = holds ? kept.seed : 0;

    if (r.fresh > 0.0 && rng.next() < r.fresh)
    {
        BounceRecord fresh = r.records[index];
        shown = float3(0.0);
        if (fresh.mark == bounce_mark(r.frame, BOUNCE_DONE))
        {
            // What the temporal pass already added is past the threshold.
            BounceSurface s;
            float3 to = fresh.point - r.view.eye_render.xyz - record.q;
            float d2 = dot(to, to);
            float cos_y = -dot(oct_decode_snorm16(fresh.normal), to) * rsqrt(max(d2, 1e-30));
            if (bounce_surface(r, id.xy, s) && cos_y > 0.0 && s.shares(fresh.drawn_pdf, cos_y, d2))
                shown = unpack_ratio(fresh.through) * fresh.light;
        }
    }
    bounce_add_light(r, id.xy, shown);
}
