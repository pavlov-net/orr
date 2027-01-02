// The path tracer's stages: the raygens of a view's paths, of its background layer's, of its update
// paths, of its froxels' manifold walks and of the frame's caustic photons; the callables of a
// path's first vertex, the ones that start a path in the interiors around the eye or at a thin lens's
// point, the one that runs its vertex in an interior's medium, the one of the end step of a
// manifold walk, the one that takes what a path's ray meets in front of its hit, the one that
// marches the medium proxies with a volume a shadow ray passed, and those of the caustic photons'
// gather, a photon's start and its deposit; the hit shaders of a plain opaque surface and of a
// strand and of a splat, the any-hit shaders of a path's ray and of its shadow ray at a candidate that is not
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
import orr_scene.splats;
import orr_scene.view;
import orr_lighting.path;
import orr_lighting.path.common;
import orr_lighting.path.state;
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
    view_paths<Medium>(root);
}

[shader("closesthit")]
void surface_hit(inout Payload p, TriangleAttributes a, uniform HitData data)
{
    TriangleHit h = { a };
    path_hit<Surface, Medium, TriangleHit, SectionGiven>(root, launch_index().x, p.words, section_given(data.material), h);
    // Tells the raygen a shader took the hit.
    p.words.x = 0;
}

[shader("closesthit")]
void strand_hit(inout Payload p, TriangleAttributes a, uniform HitData data)
{
    BuiltInHit h = { a };
    path_hit<Surface, Medium, BuiltInHit, SectionGiven>(root, launch_index().x, p.words, section_given(data.material), h);
    // Tells the raygen a shader took the hit.
    p.words.x = 0;
}

[shader("raygeneration")]
void backgrounds()
{
    background_paths<Environment, Medium>(root);
}

[shader("raygeneration")]
void firsts()
{
    first_vertices(root);
}

[shader("raygeneration")]
void bounce_rays()
{
    if (UNIFORM_REORDER)
        trace_bounces<Medium>(root);
}

[shader("raygeneration")]
void bounce_ends()
{
    if (UNIFORM_REORDER)
        end_bounces(root);
}

[shader("raygeneration")]
void bounce_vertices()
{
    if (UNIFORM_REORDER)
        run_bounces(root);
}

[shader("raygeneration")]
void updates()
{
    update_paths(root);
}

[shader("raygeneration")]
void froxel_walks()
{
    path_froxel_walks(root);
}

[shader("raygeneration")]
void photons()
{
    photon_paths(root);
}

[shader("callable")]
void caster_photon(inout Payload p)
{
    float reach, started;
    p.words.x = path_photon_start<Medium>(root, launch_index().x, reach, started) ? 1 : 0;
    p.words.y = asuint(reach);
    p.words.z = asuint(started);
}

[shader("callable")]
void deposit(inout Payload p)
{
    p.words.x = asuint(path_deposit(root, launch_index().x, may2(MAY2_MANIFOLDS) && p.words.x != 0));
}

[shader("callable")]
void gather(inout Payload p)
{
    path_gather(root, launch_index().x);
}

[shader("callable")]
void first_vertex(inout Payload p)
{
    path_first<Medium>(root, launch_index().x, p.words);
}

[shader("callable")]
void eye_interior(inout Payload p)
{
    p.words.x = path_eye_interior<Surface>(root, launch_index().x, p.words.x != 0) ? 1 : 0;
}

[shader("callable")]
void eye_lens(inout Payload p)
{
    path_lens_interior<Surface>(root, launch_index().x);
}

[shader("callable")]
void medium_vertex(inout Payload p)
{
    path_medium_vertex<Medium>(root, launch_index().x, p.words);
}

[shader("miss")]
void manifold_walk(inout Payload p)
{
    path_manifold_walk(root, launch_index().x, p.words);
}

[shader("callable")]
void manifold_end(inout Payload p)
{
    path_manifold_end<Medium>(root, launch_index().x, p.words);
}

[shader("callable")]
void front(inout Payload p)
{
    p.words.x = path_front<Surface, Medium, Environment>(root, launch_index().x, asfloat(p.words.x), p.words.y, (p.words.z & 1) != 0, p.words.w, (p.words.z & 2) != 0) ? 1 : 0;
}

[shader("callable")]
void volume_march(inout ProxyMarch m)
{
    path_proxy_march(root, m);
}

[shader("anyhit")]
void cover_hit(inout Payload p, TriangleAttributes a, uniform HitData data)
{
    TriangleHit h = { a };
    any_hit_decides(path_any_hit<CoverageFeedback<Surface>>(root.scene, root.view, p.words, data, h));
}

[shader("anyhit")]
void shadow_hit(inout Payload p, TriangleAttributes a, uniform HitData data)
{
    TriangleHit h = { a };
    any_hit_decides(shadow_any_hit<CoverageFeedback<Surface>>(root.scene, root.view, p.words, data, h));
}

// A particle under a path ray whose mask takes particles, and a sphere or rect light's proxy where
// it takes lights: the ray marks its payload and goes on past it (`FRONT_MET`). A proxy's box reports
// where the ray meets its light.
[shader("anyhit")]
void front_met_hit(inout Payload p, TriangleAttributes a)
{
    path_front_met(p.words);
    ignore_hit();
}

[shader("intersection")]
void light_box_hit()
{
    RayBuiltIns r = intersection_builtins(root.scene.tlas);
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
    path_front_met(p.words);
    ignore_hit();
}

// A point of a point entry: its box reports where the ray meets its sphere, at the ray's nearest
// approach to its center, with its place in the disc facing the ray. A path ray marks its payload
// there (`light_met_hit`), and its layer leaves out a point around its hit; a shadow ray takes what
// the point lets through, and leaves out one around its end (`point_box`), which is its own: a
// shadow ray commits only a hit that blocks it whole, past which what it passes no longer counts.
[shader("intersection")]
void point_box_hit()
{
    RayBuiltIns r = intersection_builtins(root.scene.tlas);
    uint entry;
    float t;
    float2 q;
    if (point_box(root.scene, r.instance_index(), r.primitive_index(), r.world_origin(), r.world_direction(), positive_infinity(), false, entry, t, q) && t >= r.t_min() && t <= r.t())
    {
        SpanAttributes a = { q };
        report_hit(t, 0, a);
    }
}

[shader("intersection")]
void point_shadow_box_hit()
{
    RayBuiltIns r = intersection_builtins(root.scene.tlas);
    uint entry;
    float t;
    float2 q;
    if (point_box(root.scene, r.instance_index(), r.primitive_index(), r.world_origin(), r.world_direction(), r.t(), true, entry, t, q) && t >= r.t_min())
    {
        SpanAttributes a = { q };
        report_hit(t, 0, a);
    }
}

[shader("anyhit")]
void point_shadow_hit(inout Payload p, SpanAttributes a)
{
    RayBuiltIns r = ray_builtins();
    any_hit_decides(point_any_hit(root.scene, p.words, r.instance_index(), r.primitive_index(), a.span));
}

// A splat: its box reports where the ray meets it, where the ray stops there (`splat_stops`), or
// `splat_shows` for a lens's camera ray. Under a path ray its closest-hit takes its light; a shadow
// ray it stops is blocked.
[shader("intersection")]
void splat_box_hit()
{
    RayBuiltIns r = intersection_builtins(root.scene.tlas);
    float3 o = r.world_origin();
    float t;
    bool stops;
    float from;
    if (splats_flat(root, load_coherent(path_hot(root, launch_index().x)).w, o, from))
        stops = splat_shows(root.scene, root.view, r.instance_index(), r.primitive_index(), o, r.world_direction(), r.object_origin(), from, t);
    else
        stops = splat_stops(root.scene, root.view, r.instance_index(), r.primitive_index(), o, r.world_direction(), r.object_origin(), r.object_direction(), t);
    if (stops && t >= r.t_min() && t <= r.t())
    {
        SpanAttributes a = { float2(0.0) };
        report_hit(t, 0, a);
    }
}

[shader("closesthit")]
void splat_hit(inout Payload p, SpanAttributes a)
{
    path_splat<Medium>(root, launch_index().x, p.words, ray_builtins());
}

// A medium proxy under a shadow ray: its box reports the ray's span inside it, at the span's start,
// and the any-hit takes Beer's law over the span, or marks a proxy with a volume for its march.
[shader("intersection")]
void box_medium_hit()
{
    RayBuiltIns r = intersection_builtins(root.scene.tlas);
    float2 span = box_medium(r.object_origin(), r.object_direction(), r.t());
    SpanAttributes a = { span };
    report_hit(clamp(span.x, r.t_min(), r.t()), 0, a);
}

[shader("anyhit")]
void proxy_shadow_hit(inout Payload p, SpanAttributes a)
{
    any_hit_decides(proxy_any_hit(root.scene, p.words, ray_builtins().instance_index(), a.span));
}

[shader("callable")]
void sky(inout Payload p)
{
    path_sky<Environment>(root, p.words);
}

[shader("miss")]
void miss_scatter(inout Payload p)
{
    p.words = path_miss<Medium, Environment>(root, launch_index().x, p.words.y != 0);
}

[shader("miss")]
void miss_shadow(inout Payload p)
{
    // Whatever traced the ray reads what reached its end from the payload.
    p.words.w |= SHADOW_MISSED;
}
