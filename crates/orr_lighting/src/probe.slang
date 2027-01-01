// The lighting side of a pixel probe: the first path vertex the view's paths build from the
// G-buffer at one pixel and the ray origin it leaves from, through the functions the paths
// call; the pixel's camera ray traced against the scene's acceleration structure; and the
// first vertex's ray toward the sun with what blocks it.
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.abi;
import orr_shaders.trace;
import orr_scene.gbuffer;
import orr_scene.hit;
import orr_scene.surface;
import orr_scene.visibility;
import orr_lighting.media;
import orr_lighting.shadow;
import orr_lighting.path;
import orr_lighting.traced_debug;

extern struct Surface : ISurfaces = StandardSurface;

// `OriginProbeGpu.hit`.
static const uint ORIGIN_PROBE_SKY = 0;
static const uint ORIGIN_PROBE_COPY = 1;     // `instance` is a slot copy
static const uint ORIGIN_PROBE_PRODUCER = 2; // `instance` is a producer entry

/// The first vertex of a probed pixel's paths: what it hit, and how far its rays' origins sit
/// from it.
struct OriginProbeGpu
{
    uint hit;               ///< ORIGIN_PROBE_*
    uint policy;            ///< ORIGIN_*
    uint instance;          ///< GSurface.instance, or its producer entry
    uint material; ///< the material the first vertex shows
    float raster_error;     ///< m: the G-buffer's bound
    float traced_error;     ///< m: what the copy's traced cut holds
    float origin_error;     ///< m: the larger, which the first vertex offsets by
    float camera_distance;  ///< m
    float offset;           ///< m: from the vertex's position to its rays' origin
    float floor;            ///< m: the origin floor at the vertex's magnitude and scale
    uint sun;               ///< the scene has a directional light
    float sun_offset;       ///< m: from the vertex's position to its sun ray's origin
    float4 position;        ///< render space
    float4 normal;          ///< the shading normal, leaned toward the eye
    float4 geometric_normal; ///< the geometric normal
    float4 sun_direction;   ///< toward the sun, render space
    float4 camera_origin;   ///< where the pixel's camera ray starts, render space
    float4 camera_direction; ///< the pixel's camera ray's direction, render space
    TracedHit traced;       ///< the camera ray's closest hit of opaque and dielectric geometry
    TracedHit blocker;      ///< the sun ray's closest hit of opaque geometry
}

struct OriginProbeRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    GBufferGpu* gbuffer;
    OriginProbeGpu* out;
    uint pixel_x;
    uint pixel_y;
    uint64_t _pad;
}
ORR_ROOT(OriginProbeRoot);

[shader("compute")]
[numthreads(1, 1, 1)]
void probe(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    ViewConstants* v = root.view;
    uint2 pixel = uint2(root.pixel_x, root.pixel_y);
    OriginProbeGpu o = OriginProbeGpu();
    PathStart start = pinhole_start(v, root.gbuffer, pixel, true);
    o.camera_origin = float4(start.origin, 0.0);
    o.camera_direction = float4(start.dir, 0.0);
    o.traced = traced_hit<Surface>(s, v, start.origin, start.dir, positive_infinity(), MASK_CAMERA | MASK_DIELECTRIC);
    float3 sun;
    o.sun = sun_direction(s, sun) ? 1 : 0;
    o.sun_direction = float4(sun, 0.0);
    o.blocker.hit = 0;
    PathVertex x;
    if (gbuffer_vertex(s, v, root.gbuffer, pixel, x))
    {
        GSurface g = x.surface;
        uint entry;
        bool producer = hit_producer(s, g.instance, entry);
        o.hit = producer ? ORIGIN_PROBE_PRODUCER : ORIGIN_PROBE_COPY;
        o.policy = gsurface_origin(g);
        o.instance = producer ? entry : g.instance;
        o.material = g.material;
        o.raster_error = g.raster_error;
        o.traced_error = root.gbuffer.traced != 0 ? 0.0 : traced_error(s, g.instance);
        o.origin_error = vertex_surface_origin(x).error;
        o.camera_distance = eye_distance(v, x);
        o.offset = length(vertex_origin(x, g.normal) - g.position);
        float magnitude = max(abs(g.position.x), max(abs(g.position.y), abs(g.position.z)));
        float scale = max(magnitude, x.origin_scale);
        o.floor = o.policy == ORIGIN_STRAND ? strand_clearance(scale) : ray_clearance(scale);
        o.position = float4(g.position, 0.0);
        o.normal = float4(g.normal, 0.0);
        o.geometric_normal = float4(g.geometric_normal, 0.0);
        if (o.sun != 0)
        {
            float3 from = vertex_origin(x, sun);
            o.sun_offset = length(from - g.position);
            o.blocker = traced_hit<Surface>(s, v, from, sun, positive_infinity(), MASK_SHADOW);
        }
    }
    *root.out = o;
}
