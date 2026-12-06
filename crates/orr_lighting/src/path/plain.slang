// The path tracer's stages: the raygens of a view's paths, of its background layer's, of its update
// paths, of its froxels' manifold walks and of the frame's caustic photons; the callables of a path's first vertex and of a debug
// view of it alone, the ones that start a path in the interiors around the eye or at a thin lens's
// point, the one that runs its vertex in an interior's medium, the one of the end step of a
// manifold walk, the one that takes what a path's ray meets in front of its hit, the one that
// marches the medium proxies with a volume a shadow ray passed, and those of the caustic photons'
// gathers, a photon's start and its deposit; the hit shaders of a plain opaque surface and of a
// strand, the any-hit shaders of a path's ray and of its shadow ray at a candidate that is not
// opaque, a medium proxy's intersection and any-hit shaders under a shadow ray, the miss
// shaders of the two, and the stage of manifold walks, which the raygens invoke as a miss.
#include "orr_root.h"
import orr_shaders.pipeline;
import orr_shaders.trace;
import orr_lighting.environment;
import orr_lighting.media;
import orr_scene.surface;
import orr_scene.candidates;
import orr_scene.runs;
import orr_scene.hit;
import orr_scene.scene_may;
import orr_lighting.path;
import orr_lighting.path.vertex;
import orr_lighting.path.raygen;
import orr_lighting.path.manifold;

extern struct Surface : ISurfaces = StandardSurface;
extern struct Medium : IMedium = NoMedium;
extern struct Environment : IEnvironment = EnvironmentMap;
export static const bool PATH_SPECIALIZES = true;
export static const uint BSDF_CLASS = 0;

ORR_ROOT_INLINE(PathRoot);

[shader("raygeneration")]
void paths()
{
    ORR_OMM(paths);
    view_paths(root);
}

[shader("closesthit")]
void surface_hit(inout Payload p, TriangleAttributes a, uniform HitData data)
{
    ORR_OMM(surface_hit);
    TriangleHit h = { a };
    path_hit<Surface, Medium, TriangleHit, SectionGiven>(root, launch_index().x, p.words, section_given(data.material), h);
    // Tells the raygen a shader took the hit.
    p.words.x = 0;
}

[shader("closesthit")]
void strand_hit(inout Payload p, TriangleAttributes a, uniform HitData data)
{
    ORR_OMM(strand_hit);
    BuiltInHit h = { a };
    path_hit<Surface, Medium, BuiltInHit, SectionGiven>(root, launch_index().x, p.words, section_given(data.material), h);
    // Tells the raygen a shader took the hit.
    p.words.x = 0;
}

[shader("raygeneration")]
void backgrounds()
{
    ORR_OMM(backgrounds);
    background_paths<Environment, Medium>(root);
}

[shader("raygeneration")]
void updates()
{
    ORR_OMM(updates);
    update_paths(root);
}

[shader("raygeneration")]
void froxel_walks()
{
    ORR_OMM(froxel_walks);
    path_froxel_walks(root);
}

[shader("raygeneration")]
void photons()
{
    ORR_OMM(photons);
    photon_paths(root);
}

[shader("callable")]
void caster_photon(inout Payload p)
{
    ORR_OMM(caster_photon);
    float reach;
    p.words.x = path_photon_start<Medium>(root, launch_index().x, reach) ? 1 : 0;
    p.words.y = asuint(reach);
}

[shader("callable")]
void deposit(inout Payload p)
{
    ORR_OMM(deposit);
    path_deposit(root, launch_index().x, may2(MAY2_MANIFOLDS) && p.words.x != 0);
}

[shader("callable")]
void gather(inout GatherCall c)
{
    ORR_OMM(gather);
    path_gather(root, launch_index().x, c);
}

[shader("callable")]
void map_gather(inout MapGatherCall c)
{
    ORR_OMM(map_gather);
    path_map_gather(root, launch_index().x, c);
}

[shader("callable")]
void first_vertex(inout Payload p)
{
    ORR_OMM(first_vertex);
    path_first<Medium>(root, launch_index().x, p.words);
}

[shader("callable")]
void eye_interior(inout Payload p)
{
    ORR_OMM(eye_interior);
    p.words.x = path_eye_interior<Surface>(root, launch_index().x, p.words.x != 0) ? 1 : 0;
}

[shader("callable")]
void eye_lens(inout Payload p)
{
    ORR_OMM(eye_lens);
    path_lens_interior<Surface>(root, launch_index().x);
}

[shader("callable")]
void medium_vertex(inout Payload p)
{
    ORR_OMM(medium_vertex);
    path_medium_vertex<Medium>(root, launch_index().x, p.words);
}

[shader("miss")]
void manifold_walk(inout Payload p)
{
    ORR_OMM(manifold_walk);
    path_manifold_walk(root, launch_index().x, p.words);
}

[shader("callable")]
void manifold_end(inout Payload p)
{
    ORR_OMM(manifold_end);
    path_manifold_end<Medium>(root, launch_index().x, p.words);
}

[shader("callable")]
void front(inout Payload p)
{
    ORR_OMM(front);
    p.words.x = path_front<Medium>(root, launch_index().x, asfloat(p.words.x), p.words.y, (p.words.z & 1) != 0, p.words.w, (p.words.z & 2) != 0) ? 1 : 0;
}

[shader("callable")]
void volume_march(inout ProxyMarch m)
{
    ORR_OMM(volume_march);
    path_proxy_march(root, m);
}

[shader("callable")]
void first_view(inout Payload p)
{
    ORR_OMM(first_view);
    path_first_view<Surface>(root, launch_index().x);
}

[shader("anyhit")]
void cover_hit(inout Payload p, TriangleAttributes a, uniform HitData data)
{
    ORR_OMM(cover_hit);
    TriangleHit h = { a };
    any_hit_decides(path_any_hit<CoverageFeedback<Surface>>(root.scene, root.view, p.words, data, h));
}

[shader("anyhit")]
void shadow_hit(inout Payload p, TriangleAttributes a, uniform HitData data)
{
    ORR_OMM(shadow_hit);
    TriangleHit h = { a };
    any_hit_decides(shadow_any_hit<CoverageFeedback<Surface>>(root.scene, root.view, p.words, data, h));
}

// A particle under a path ray whose mask takes particles, and a sphere or rect light's proxy where
// it takes lights: the ray marks its payload and goes on past it (`FRONT_MET`). A proxy's box reports
// where the ray meets its light.
[shader("anyhit")]
void front_met_hit(inout Payload p, TriangleAttributes a)
{
    ORR_OMM(front_met_hit);
    path_front_met(p.words);
    ignore_hit();
}

[shader("intersection")]
void light_box_hit()
{
    ORR_OMM(light_box_hit);
    RayBuiltIns r = ray_builtins();
    float t;
    if (path_light_box(root, r.instance_index(), r.world_origin(), r.world_direction(), r.t_min(), r.t(), t))
    {
        SpanAttributes a = { float2(t, t) };
        report_hit(t, 0, a);
    }
}

[shader("anyhit")]
void light_met_hit(inout Payload p, SpanAttributes a)
{
    ORR_OMM(light_met_hit);
    path_front_met(p.words);
    ignore_hit();
}

// A point of a point entry under a path ray: its box reports where the ray meets its sphere, at
// the ray's nearest approach to its center, with its place in the disc facing the ray, and the
// ray marks its payload there (`light_met_hit`).
[shader("intersection")]
void point_box_hit()
{
    ORR_OMM(point_box_hit);
    RayBuiltIns r = ray_builtins();
    uint entry;
    float t;
    float2 q;
    if (point_box(root.scene, r.instance_index(), r.primitive_index(), r.world_origin(), r.world_direction(), entry, t, q) && t >= r.t_min() && t <= r.t())
    {
        SpanAttributes a = { q };
        report_hit(t, 0, a);
    }
}

// A point under a shadow ray: as `point_box_hit`, but where `point_shadow_box` meets it, before
// the ray's end and not around it; there the ray takes what the point lets through. A shadow ray
// commits only a hit that blocks it whole, past which what it passes no longer counts, so the
// current end stands for its own.
[shader("intersection")]
void point_shadow_box_hit()
{
    ORR_OMM(point_shadow_box_hit);
    RayBuiltIns r = ray_builtins();
    uint entry;
    float t;
    float2 q;
    if (point_shadow_box(root.scene, r.instance_index(), r.primitive_index(), r.world_origin(), r.world_direction(), r.t(), entry, t, q) && t >= r.t_min())
    {
        SpanAttributes a = { q };
        report_hit(t, 0, a);
    }
}

[shader("anyhit")]
void point_shadow_hit(inout Payload p, SpanAttributes a)
{
    ORR_OMM(point_shadow_hit);
    RayBuiltIns r = ray_builtins();
    any_hit_decides(point_any_hit(root.scene, p.words, r.instance_index(), r.primitive_index(), a.span));
}

// A medium proxy under a shadow ray: its box reports the ray's span inside it, at the span's start,
// and the any-hit takes Beer's law over the span, or marks a proxy with a volume for its march.
[shader("intersection")]
void box_medium_hit()
{
    ORR_OMM(box_medium_hit);
    RayBuiltIns r = ray_builtins();
    float2 span = box_medium(r.object_origin(), r.object_direction(), r.t());
    SpanAttributes a = { span };
    report_hit(clamp(span.x, r.t_min(), r.t()), 0, a);
}

[shader("anyhit")]
void proxy_shadow_hit(inout Payload p, SpanAttributes a)
{
    ORR_OMM(proxy_shadow_hit);
    any_hit_decides(proxy_any_hit(root.scene, p.words, ray_builtins().instance_index(), a.span));
}

[shader("callable")]
void sky(inout Payload p)
{
    ORR_OMM(sky);
    path_sky<Environment>(root, p.words);
}

[shader("miss")]
void miss_scatter(inout Payload p)
{
    ORR_OMM(miss_scatter);
    p.words = path_miss<Medium, Environment>(root, launch_index().x, p.words.y != 0);
}

[shader("miss")]
void miss_shadow(inout Payload p)
{
    ORR_OMM(miss_shadow);
    // Whatever traced the ray reads what reached its end from the payload.
    p.words.w |= SHADOW_MISSED;
}
