// Bounced light reuse's temporal pass (`bounce_reuse`): each pixel's fresh sample, the light its
// path's first bounce found, resampled with the one last frame left where its surface was. A fresh
// sample past the footprint threshold is none of the reuse's: its light goes to the image at once.
// Where no pixels are paired the image takes both samples here, color by color, and no pass follows.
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

static const uint TEMPORAL_STREAM = 0x71C3A5E9;

// How much more or less the surface recorded in `s` makes of light from direction and distance `to`
// than a white one, by the bound light reuse resamples with (`restir.target`).
float bound(SurfaceRecord s, float3 to, float3 ny)
{
    float d2 = max(dot(to, to), 1e-30);
    ResolvedLightSample c = no_candidate();
    c.pdf = 1.0;
    c.radiance = float3(1.0);
    c.dir = to * rsqrt(d2);
    return target(s, c, max(-dot(ny, c.dir), 0.0) / d2);
}

// The target that last frame's surface `before` had for the point `q` from this frame's eye, whose
// target is `now` at this frame's surface `record`: last frame's G-buffer is gone, so the bounds of
// the two records say how they compare.
float target_then(BounceReuseRoot r, SurfaceRecord record, SurfaceRecord before, float3 q, float3 ny, float now)
{
    if (!(now > 0.0))
        return 0.0;
    float here = bound(record, q - record.q, ny);
    float there = bound(before, q + r.view.eye_motion.xyz - before.q, ny);
    return here > 0.0 ? now * there / here : 0.0;
}

BounceReservoir resample(BounceReuseRoot r, uint2 pixel, out SurfaceRecord record, out float3 shown)
{
    shown = float3(0.0);
    record = SurfaceRecord();
    BounceReservoir none = BounceReservoir();
    uint index = pixel.y * r.width + pixel.x;
    BounceRecord fresh = r.records[index];
    bool found = fresh.mark == bounce_mark(r.frame, BOUNCE_DONE);
    if (fresh.mark < bounce_mark(r.frame, BOUNCE_SHARES) || fresh.mark > bounce_mark(r.frame, BOUNCE_DONE))
        return none;
    float3 through = unpack_ratio(fresh.through);
    float3 fresh_light = through * fresh.light;
    BounceSurface s;
    if (!bounce_surface(r, pixel, s))
    {
        if (found)
            bounce_add_light(r, pixel, fresh_light);
        return none;
    }
    GSurface g = s.x.surface;
    float3 eye = r.view.eye_render.xyz;
    record = surface_record(g, s.b, s.b.facing(), g.position - eye, two_sided_nee(g, false), coat_apart(g));
    Sampler rng = bounce_sampler(r, pixel, TEMPORAL_STREAM);

    // The fresh sample. The BSDF the path drew it by gives its response.
    float3 y_c = fresh.point - eye;
    float3 n_c = oct_decode_snorm16(fresh.normal);
    float3 response_c = float3(0.0);
    float weight_c = 0.0;
    float target_c = 0.0;
    if (found)
    {
        float3 to = fresh.point - g.position;
        float d2 = dot(to, to);
        float cos_y = -dot(n_c, to) * rsqrt(max(d2, 1e-30));
        if (cos_y > 0.0 && s.shares(fresh.drawn_pdf, cos_y, d2))
        {
            response_c = through * fresh.pdf * (cos_y / d2);
            weight_c = d2 / (fresh.pdf * cos_y);
            target_c = luminance_rec2020(response_c * fresh.light);
        }
        else
            bounce_add_light(r, pixel, fresh_light);
        if (!(target_c > 0.0) || !isfinite(weight_c) || !isfinite(target_c))
            weight_c = target_c = 0.0;
    }

    // Last frame's reservoir at the surface's place then, where its record agrees.
    BounceReservoir h = none;
    SurfaceRecord before = SurfaceRecord();
    if ((r.flags & BOUNCE_HISTORY) != 0)
    {
        float2 extent = float2(r.gbuffer.extent);
        float2 uv = (float2(pixel) + 0.5) / extent;
        float2 previous_uv = uv + r.gbuffer.motion.get<Texture2D<float2>>().Load(int3(pixel, 0));
        // Where the motion leads off the image or to another surface, the surface may not have
        // moved: a still surface that a moving one uncovers takes none.
        uint2 at[2] = { min(uint2(previous_uv * extent), r.gbuffer.extent - 1), pixel };
        SurfaceRecord then = record;
        then.q += r.view.eye_motion.xyz;
        for (uint k = all(previous_uv >= 0.0) && all(previous_uv < 1.0) ? 0 : 1; k < 2; k++)
        {
            uint held = at[k].y * r.width + at[k].x;
            SurfaceRecord surface = r.previous_surfaces[held];
            if (bounce_alike(surface, then))
            {
                before = surface;
                h = r.history[held];
                break;
            }
        }
    }
    float c_c = 1.0;
    float c_t = min(h.confidence, r.confidence_cap);
    float3 y_t = h.q - r.view.eye_motion.xyz;
    float3 n_t = oct_decode_snorm16(h.normal);
    float3 light_t = unpack_ratio(h.light);
    float3 response_t = float3(0.0);
    float target_t = 0.0;
    if (c_t > 0.0 && h.weight > 0.0)
    {
        response_t = s.response(y_t + eye, n_t);
        target_t = luminance_rec2020(response_t * light_t);
        if (target_t > 0.0)
            target_t *= s.sees<Surface>(r, y_t + eye);
    }

    // The two samples weighed by the balance heuristic, each against both surfaces.
    float w_c = 0.0;
    if (target_c > 0.0)
    {
        float other = c_t > 0.0 ? target_then(r, record, before, y_c, n_c, target_c) : 0.0;
        w_c = c_c * target_c / (c_c * target_c + c_t * other);
        // Where last frame's surface could not have found the sample, all of its weight is this
        // frame's. A ray for a share of the pixels tells, each for those that trace none.
        if (other > 0.0 && rng.next() < r.back_rays)
        {
            float3 from = before.q - r.view.eye_motion.xyz + eye;
            // What moves toward the sample has come past that place, which now lies inside it. A place
            // behind the surface as it stands goes onto its plane.
            float3 toward = y_c + eye - g.position;
            float3 n = dot(g.geometric_normal, toward) < 0.0 ? -g.geometric_normal : g.geometric_normal;
            from -= min(dot(from - g.position, n), 0.0) * n;
            // It leaves as this frame's rays do, past the surface's own error (`vertex_origin`).
            float3 origin = ray_origin(from, g.geometric_normal, y_c + eye - from, vertex_surface_origin(s.x));
            float seen = bounce_sees<Surface>(r, origin, y_c + eye);
            w_c += (1.0 - seen) * (1.0 - w_c) / r.back_rays;
        }
        w_c *= target_c * weight_c;
    }
    float w_t = 0.0;
    if (target_t > 0.0)
    {
        float other = target_then(r, record, before, y_t, n_t, target_t);
        w_t = c_t * other / (c_c * target_t + c_t * other) * target_t * h.weight;
    }
    BounceReservoir o = none;
    o.confidence = c_c + c_t;
    float sum = w_c + w_t;
    if (!(sum > 0.0) || !isfinite(sum))
        return o;
    if (w_c > 0.0)
        shown += w_c / target_c * response_c * fresh.light;
    if (w_t > 0.0)
        shown += w_t / target_t * response_t * light_t;
    if (rng.next() * sum < w_c)
    {
        o.q = y_c;
        o.normal = fresh.normal;
        o.light = pack_ratio(fresh.light);
        o.response = pack_ratio(response_c);
        o.weight = sum / target_c;
        o.seed = max(pcg3d(uint3(pixel, r.frame ^ r.seed)).x, 1u);
    }
    else
    {
        o.q = y_t;
        o.normal = h.normal;
        o.light = h.light;
        o.response = pack_ratio(response_t);
        o.weight = sum / target_t;
        o.seed = h.seed;
    }
    return o;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    BounceReuseRoot r = root;
    if (any(id.xy >= r.gbuffer.extent))
        return;
    uint index = id.y * r.width + id.x;
    SurfaceRecord record;
    float3 shown;
    r.temporal[index] = resample(r, id.xy, record, shown);
    r.surfaces[index] = record;
    if (r.neighbors == 0)
        bounce_add_light(r, id.xy, shown);
}
