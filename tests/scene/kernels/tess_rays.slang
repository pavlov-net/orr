// Per pixel, the distance from the eye to what the raster shows of producer entries and to
// what the camera ray through the pixel's center hits, and whether the words a ripple left at the
// corners of both triangles are found from the hit.
#include "orr_root.h"
import orr_shaders.trace;
import orr_scene.hit;
import orr_scene.producer;
import orr_scene.visibility;

extern struct Surface : ISurfaces = StandardSurface;

struct Depths
{
    float raster;   // m; 0 where the raster shows no producer cluster
    float traced;   // m; 0 for a miss
    uint class_id;  // of the traced hit
    uint words;     // 1 where the raster's are the corners' own, and 2 where the traced hit's are
}

struct Root
{
    SceneRoot* scene;
    ViewConstants* view;
    GBufferGpu* gbuffer;
    Depths* out;
    uint mask;      // of the camera rays
    uint _pad0;
    uint64_t _pad1;
}
ORR_ROOT(Root);

// Whether each corner of the triangle that `i` hit keeps the uv its attributes hold.
bool own_words(SurfaceInput i)
{
    uint4 words[3];
    uint entry;
    if (!displaced_words(i, words) || !hit_producer(i.scene, i.instance, entry))
        return false;
    ProducerBatch b = i.scene.batches[entry];
    ProducerTriangle t = producer_triangle(b, b.clusters[i.cluster], i.primitive, false);
    bool own = true;
    for (uint j = 0; j < 3; j++)
        own = own && all(words[j].xy == asuint(t.corners.attributes[j].uv[0])) && words[j].w == 1;
    return own;
}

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
    Depths o = Depths();
    float3 d = render_direction(v, view_direction(v, (float2(pixel) + 0.5) / float2(extent)));
    uint64_t w = root.gbuffer.visibility[id.x];
    uint entry;
    if (w != 0)
    {
        VisibleCluster vc = load_visible(s, *root.gbuffer, visibility_cluster(*root.gbuffer, id.x, w));
        if (visible_producer(s, vc, entry))
        {
            PrimaryHit p = primary_hit(s, v, vc, visibility_triangle(w), float2(pixel) + 0.5);
            o.raster = length(p.input.position - v.eye_render.xyz);
            o.words |= own_words(p.input) ? 1 : 0;
        }
    }
    RayDesc ray;
    ray.Origin = v.eye_render.xyz;
    ray.Direction = d;
    ray.TMin = 0.0;
    ray.TMax = 1e30;
    AcceptAll all;
    float3 positions[3];
    Hit h = trace_closest(scene_traced(s), ray, root.mask, RAY_FLAG_NONE, all, positions);
    if (h.hit && hit_producer(s, h.instance_index, entry))
    {
        o.traced = h.t;
        o.class_id = h.class_id;
        SurfaceInput i = SurfaceInput();
        i.scene = s;
        i.instance = h.instance_index;
        i.cluster = h.cluster_id;
        i.primitive = h.primitive_index;
        o.words |= own_words(i) ? 2 : 0;
    }
    root.out[id.x] = o;
}
