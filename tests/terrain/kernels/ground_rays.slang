// Per pixel, what the raster shows of the ground and what the camera ray through the pixel's center
// hits: how far off, and the color the raster gives it.
#include "orr_root.h"
import orr_shaders.trace;
import orr_scene.gbuffer;
import orr_scene.hit;
import orr_scene.surface;
import orr_scene.visibility;

extern struct Surface : ISurfaces = StandardSurface;

struct Seen
{
    float raster;  // m; 0 where the raster shows no ground
    float traced;  // m; 0 for a miss
    float red;     // of the base color the raster shows
}

struct Root
{
    SceneRoot* scene;
    ViewConstants* view;
    GBufferGpu* gbuffer;
    Seen* out;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    ViewConstants* v = root.view;
    uint2 extent = v.extent;
    if (id.x >= extent.x * extent.y)
        return;
    uint2 pixel = uint2(id.x % extent.x, id.x / extent.x);
    Seen o = Seen();
    uint64_t w = root.gbuffer.visibility[id.x];
    uint entry;
    if (w != 0)
    {
        VisibleCluster vc = load_visible(s, *root.gbuffer, visibility_cluster(*root.gbuffer, id.x, w));
        if (visible_producer(s, vc, entry))
        {
            PrimaryHit p = primary_hit(s, v, vc, visibility_triangle(w), float2(pixel) + 0.5);
            o.raster = length(p.input.position - v.eye_render.xyz);
            o.red = load_gsurface(s, v, root.gbuffer, pixel).bsdf.base_color.r;
        }
    }
    RayDesc ray;
    ray.Origin = v.eye_render.xyz;
    ray.Direction = render_direction(v, view_direction(v, (float2(pixel) + 0.5) / float2(extent)));
    ray.TMin = 0.0;
    ray.TMax = 1e30;
    AcceptAll all;
    float3 positions[3];
    Hit h = trace_closest(scene_traced(s), ray, MASK_OPAQUE, RAY_FLAG_NONE, all, positions);
    if (h.hit && hit_producer(s, h.instance_index, entry))
        o.traced = h.t;
    root.out[id.x] = o;
}
