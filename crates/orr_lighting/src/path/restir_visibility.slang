// ReSTIR DI's visibility pass (`restir`): one shadow ray from each pixel's surface to the sample
// its initial pass kept, which drops the sample's weight where opaque geometry blocks it and keeps
// its confidence. Dielectrics, which light reaches the surface through by manifold walks, and
// alpha-tested candidates count as open, and a light that casts no shadow takes no ray: what is
// only uncertain stays for the path's own shadow ray to decide.
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.trace;
import orr_scene.hit;
import orr_scene.surface;
import orr_scene.view;
import orr_lighting.light_sampling;
import orr_lighting.path;
import orr_lighting.restir;
import orr_lighting.specialize;

extern struct Surface : ISurfaces = StandardSurface;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(RestirRoot);

struct Open : IAnyHit
{
    bool accept(Candidate c)
    {
        return false;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    RestirRoot r = root;
    uint2 pixel = id.xy;
    if (any(pixel >= r.gbuffer.extent))
        return;
    uint index = pixel.y * r.width + pixel.x;
    Reservoir h = r.temporal[index];
    if (!(h.weight > 0.0))
        return;
    PathVertex x;
    if (!gbuffer_vertex(r.scene, r.view, r.gbuffer, pixel, x))
        return;
    LightSample s = ref_sample<Surface>(r.set, nullptr, h.light);
    float geometry;
    uint point;
    ResolvedLightSample c = ref_resolve(r.set, h.light, s, x.surface.position, geometry, point);
    if (!(c.pdf > 0.0) || (c.kind & LIGHT_SAMPLE_UNSHADOWED) != 0)
        return;
    float3 origin = vertex_origin(x, c.dir);
    float t_max = c.distance;
    float3 toward = c.dir;
    if (isfinite(t_max))
    {
        // Short of the light's own surface by its point's rounding.
        float3 to = c.point - origin;
        float length_to = length(to);
        toward = length_to > 0.0 ? to / length_to : c.dir;
        float magnitude = max(abs(c.point.x), max(abs(c.point.y), abs(c.point.z)));
        t_max = max(0.0, length_to - max(1e-4 * length_to, magnitude * F32_PRECISION));
    }
    if (trace_any(scene_traced(r.scene), path_ray(origin, toward, t_max), MASK_SHADOW, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, Open()))
        r.temporal[index].weight = 0.0;
}
