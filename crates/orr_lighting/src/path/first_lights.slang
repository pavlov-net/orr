// The first lights pass: for each pixel of a view whose paths start on the G-buffer, the light its
// path's first vertex takes (`FirstLight`), drawn ahead of the paths as that vertex would draw
// it: streaming RIS over its candidates from its light tile or its screen tile's local sampler,
// weighed by the luminance of their light times the density its BSDF draws their direction with.
// The path kernels then evaluate the winner alone, and hold none of the loop.
#include "orr_root.h"
import orr_shaders.random;
import orr_color.luminance;
import orr_scene.gbuffer;
import orr_lighting.bsdf;
import orr_lighting.light_sampling;
import orr_lighting.path;
import orr_lighting.path.common;
import orr_lighting.specialize;

export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(PathRoot);

// The stream of the sampler a pixel's first light is drawn from, apart from its path's.
static const uint FIRST_LIGHT_STREAM = 0x7FEB352D;

// `pixel`'s first light: what the first vertex of its path (`path_vertex` with FIRST 1, on an
// opaque surface outside every interior) draws, a sample of no density where it draws nothing.
FirstLight first_light(PathRoot r, uint2 pixel)
{
    FirstLight out = FirstLight();
    PathVertex x;
    if (!gbuffer_vertex(r.scene, r.view, r.gbuffer, pixel, x))
        return out;
    Bsdf b;
    if (!first_vertex_bsdf(r.dielectric_flags, r.sss_flags, r.subsurface_table, r.view, x, b))
        return out;
    GSurface g = x.surface;
    float3 nee_normal = two_sided_nee(g, false) ? float3(0.0) : g.normal;
    NeeVertex v = nee_vertex(r.set, g.position, nee_normal, pixel, nullptr);
    bool local = may(MAY_LOCAL);
    if (local)
        v.local = pixel_local_lights(r, pixel);
    Sampler rng = Sampler(pixel, r.frame, path_stream(r) ^ FIRST_LIGHT_STREAM);
    uint candidates = primary_candidates(r);
    // The candidates' picks are evenly spaced from one draw, so that no two take one sample.
    uint pick = rng.next_bits();
    uint stride = 0xffffffffu / candidates;
    float sum = 0.0;
    float won = 0.0;
    for (uint i = 0; i < candidates; i++)
    {
        LightSample s = nee_tile_sample<true>(r.set, v, local, pick + i * stride);
        uint point = nee_sample_point(s, rng);
        ResolvedLightSample c = nee_resolve(r.set, v, s, point);
        float u = rng.next();
        if (!(c.pdf > 0.0))
            continue;
        float w = luminance_rec2020(c.radiance) * b.density(c.dir) / c.pdf;
        if (!(w > 0.0) || !isfinite(w))
            continue;
        sum += w;
        if (u * sum < w)
        {
            out.sample = s;
            out.point = point;
            won = w;
        }
    }
    if (won > 0.0)
        out.scale = sum / (float(candidates) * won);
    else
        out.sample.pdf = 0.0;
    return out;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    PathRoot r = root;
    if (all(id.xy < r.gbuffer.extent))
        r.first_lights[id.y * r.width + id.x] = first_light(r, id.xy);
}
