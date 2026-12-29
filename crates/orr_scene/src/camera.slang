// A view's camera rays, in place of the cull and the raster. `camera_rays` traces a ray through
// each pixel's center from the near plane to the nearest opaque or alpha-tested surface the camera
// sees, and writes what the raster writes there: the pixel's own visible cluster, which holds what the
// ray hit, and its visibility word, which names that cluster and the surface bins it resolves in. The
// opaque hook then draws over it by depth, and the resolve, the HZB and every later pass read it as
// they read a raster. `layer_rays` marks the layer tiles where a dielectric or presence surface lies in
// front of what a pixel's word holds.
#include "orr_root.h"
import orr_shaders.packing;
import orr_shaders.trace;
import orr_pack.mesh;
import orr_scene.gbuffer;
import orr_scene.hit;
import orr_scene.producer;
import orr_scene.scene_may;
import orr_scene.splats;
import orr_scene.surface;
import orr_scene.tables;
import orr_scene.view;
import orr_scene.visibility;

extern struct Surface : ISurfaces = StandardSurface;

// Its pipelines are made for what a scene's surfaces and hits may meet (`path_may2`).
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT(RasterRoot);

// Commits the alpha-tested candidates of a camera ray that starts `from` m from the eye by their
// surface's coverage, as the raster's alpha test keeps a pixel, and the fading copies' by their
// share of the fade. Searches the splats beside them (`SplatSearch`).
struct CameraCoverage : IBoxHit
{
    SceneRoot* scene;
    ViewConstants* view;
    float3 dir;
    float from;
    float2 tap;
    bool feedback;
    SplatSearch splats;

    bool accept(Candidate c)
    {
        if (c.cluster_id < 0)
            return false;
        HitContext context = hit_context(HIT_PRIMARY, 0, camera_cone(view), from + c.t, tap, feedback);
        return resolve_alpha<CoverageFeedback<Surface>>(scene, view, dir, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics, context);
    }

    [mutating]
    bool box(Candidate c, RayDesc ray, out float t)
    {
        return splats.box(c, ray.TMin, t);
    }
}

// The visible cluster of hit `h`, its material in `material`, and the triangle in it; false where
// the hit shows nothing, on a section its copy hides or the back of a single-sided surface.
bool hit_cluster(SceneRoot* s, Hit h, out VisibleClusterGpu vc, out uint material, out uint triangle)
{
    vc = VisibleClusterGpu();
    triangle = h.primitive_index;
    uint cluster = uint(h.cluster_id);
    bool back = h.triangle && !h.front_face;
    uint entry;
    if (hit_producer(s, h.instance_index, entry))
    {
        ProducerGpu p = s.producers[entry];
        if (may2(MAY2_SPLATS) && h.class_id == CLASS_SPLAT)
        {
            material = p.materials[0];
            vc = visible_cluster(h.instance_index, h.primitive_index, material, NO_ELEMENT, VISIBLE_TRACED);
            triangle = 0;
            return true;
        }
        if (may2(MAY2_STRANDS) && p.strands != 0)
        {
            uint segment = strand_segment(cluster, h.primitive_index);
            triangle = 2 * (segment % STRAND_GROUP);
            material = strand_material(p);
            vc = visible_cluster(h.instance_index, segment / STRAND_GROUP, material, NO_ELEMENT, VISIBLE_TRACED);
            return material != MATERIAL_NONE;
        }
        material = traced_material(s, h.instance_index, cluster);
        vc = visible_cluster(h.instance_index, cluster, material, NO_ELEMENT, VISIBLE_TRACED);
        return side_shown(s, material, back);
    }
    uint copy;
    material = MATERIAL_NONE;
    if (!hit_copy(s, h.instance_index, copy))
        return false;
    ClusterRef r;
    uint element;
    uint pool;
    material = traced_cluster(s, h.instance_index, cluster, copy, r, element, pool);
    vc = visible_cluster(h.instance_index, cluster, material, element, VISIBLE_TRACED | (pool != NO_POOL ? VISIBLE_POSED : 0));
    return side_shown(s, material, back);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void camera_rays(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    ViewConstants* v = root.view;
    RasterGpu* r = root.raster;
    uint2 pixel = id.xy;
    uint index = pixel.y * r.gbuffer.extent.x + pixel.x;
    // The list holds an entry per pixel unless memory was short for it, where the pixel shows
    // nothing.
    if (any(pixel >= r.gbuffer.extent) || index >= r.visible_capacity)
        return;
    float2 uv = (float2(pixel) + 0.5) / float2(r.gbuffer.extent);
    float3 near = view_position(v, uv, 1.0);
    float from = length(near);
    RayDesc ray;
    ray.Origin = render_from_view(v, near);
    ray.Direction = render_direction(v, view_direction(v, uv));
    ray.TMin = 0.0;
    ray.TMax = asfloat(0x7f800000u);
    float2 tap = texture_tap(v, pixel / 2, v.sample_index, v.seed, 0);
    CameraCoverage coverage = { s, v, ray.Direction, from, tap, texture_feedback_drawn(pixel, v.frame_index), splat_search(s, v, ray.Origin, ray.Direction, true, from) };
    // Solid glass stops a ray whatever its mask where its model holds opaque geometry too, and so
    // do a section the copy hides and a back the camera does not see: the search goes on past them.
    CameraSearch search = CameraSearch();
    Hit h;
    do
    {
        h = trace_closest_boxes(scene_traced(s), ray, MASK_CAMERA, search.flags, coverage);
        float end = h.hit && h.class_id != CLASS_SPLAT ? h.t : asfloat(0x7f800000u);
        if (may2(MAY2_SPLATS) && coverage.splats.t < end)
        {
            h = Hit();
            h.hit = true;
            h.t = coverage.splats.t;
            h.class_id = CLASS_SPLAT;
            h.instance_index = coverage.splats.instance;
            h.primitive_index = coverage.splats.splat;
            h.cluster_id = -1;
        }
        VisibleClusterGpu vc;
        uint material;
        uint triangle;
        if (h.hit && !layer_class(h.class_id) && hit_cluster(s, h, vc, material, triangle))
        {
            uint entry;
            Placement pl;
            if (may2(MAY2_SPLATS) && h.class_id == CLASS_SPLAT && hit_producer(s, h.instance_index, entry) && producer_render_placement(s, s.producers[entry], pl))
                vc.element = pack_rgb9e5(splat_blend(coverage.splats, entry, end, splat_eye(pl, v.eye_render.xyz)));
            r.gbuffer.clusters[index] = vc;
            MaterialGpu* m = s.materials + material;
            r.gbuffer.visibility[index] = camera_word(relative_depth(v, (from + h.t) * ray.Direction), triangle, surface_bin(r, m.surface), back_bin(s, r, m));
            if (may2(MAY2_PIXEL_CHAINS))
                count_traced_pixel(s, h.instance_index, pixel);
            return;
        }
    } while (search.next(ray, h.hit, h.t, h.triangle && !h.front_face));
}

// A workgroup per layer tile. A pixel's ray runs from the eye, so that a surface it meets before the
// near plane marks every tile.
[shader("compute")]
[numthreads(LAYER_TILE, LAYER_TILE, 1)]
void layer_rays(uint3 id: SV_DispatchThreadID)
{
    ViewConstants* v = root.view;
    GBufferGpu g = root.raster.gbuffer;
    uint2 pixel = id.xy;
    if (any(pixel >= g.extent))
        return;
    float2 uv = (float2(pixel) + 0.5) / float2(g.extent);
    float depth = visibility_depth(g.visibility[pixel.y * g.extent.x + pixel.x]);
    RayDesc ray;
    ray.Origin = v.eye_render.xyz;
    ray.Direction = render_direction(v, view_direction(v, uv));
    ray.TMin = 0.0;
    ray.TMax = depth > 0.0 ? length(view_position(v, uv, depth)) * (1.0 + LAYER_DEPTH_SLACK) : asfloat(0x7f800000u);
    // A model that mixes classes holds opaque geometry the mask can't turn away: the search goes on
    // past it.
    CameraSearch search = CameraSearch();
    Hit h;
    do
        h = trace_closest(scene_traced(root.scene), ray, MASK_DIELECTRIC, search.flags, AcceptAll());
    while (!layer_class(h.class_id) && search.next(ray, h.hit, h.t, false));
    if (!h.hit)
        return;
    g.layer_tiles[layer_tile(g.extent, pixel)] = 1;
    if (h.t < length(view_position(v, uv, 1.0)))
        g.layer_tiles[layer_tile_count(g.extent)] = 1;
}
