// The traced-scene debug view: each pixel's camera ray traced against the scene's acceleration
// structure as the path rays meet it, shown by distance or normal, by how it disagrees with what
// the raster drew, by whether the drawn first vertex's ray toward the sun leaves the scene, as the
// edges of the structure's triangles or their surfaces in even white light, or by its clusters, its
// normals to the view or its base color.
#include "orr_root.h"
import orr_shaders.abi;
import orr_color.primaries;
import orr_shaders.math;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_shaders.trace;
import orr_scene.gbuffer;
import orr_scene.surface;
import orr_scene.visibility;
import orr_lighting.media;
import orr_lighting.shadow;
import orr_lighting.path;
import orr_lighting.traced_debug;

extern struct Surface : ISurfaces = StandardSurface;

// `TracedRoot.mode`.
[Host] static const uint TRACED_DISTANCE = 0;
[Host] static const uint TRACED_NORMAL = 1;
[Host] static const uint TRACED_DISAGREEMENT = 2;
[Host] static const uint TRACED_SUN = 3;
[Host] static const uint TRACED_WIREFRAME = 4;
[Host] static const uint TRACED_LIT = 5;
[Host] static const uint TRACED_CLUSTERS = 6;
[Host] static const uint TRACED_VIEW_NORMAL = 7;
[Host] static const uint TRACED_BASE_COLOR = 8;

struct TracedRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    GBufferGpu* gbuffer;
    WImage2D<float4> radiance;
    uint mode;              // TRACED_*
    uint width;
    uint height;
    uint64_t _pad;
}
ORR_ROOT(TracedRoot);

static const float3 SKY = float3(0.15, 0.3, 1.0);

// A gray that falls with distance over the scene's meters to kilometers.
float3 distance_gray(float t)
{
    return float3(1.0 - saturate(log2(1.0 + t) / 12.0));
}

// Pixels: half as wide as the wireframe's lines.
static const float WIRE_HALF = 0.5;
// The inradius in pixels from which on a triangle has whole lines, and the share of them that ones too
// small to tell apart keep.
static const float WIRE_WHOLE = 1.5;
static const float WIRE_LEAST = 0.15;
// The wireframe's camera rays per pixel, and the lit surfaces'.
static const uint WIRE_RAYS = 16;
static const uint LIT_RAYS = 4;
// The camera rays per pixel of what shows a hit's own surface.
static const uint SURFACE_RAYS = 4;
static const float3 LIT_BACKGROUND = float3(0.32, 0.35, 0.39);
// What the lit surfaces reflect, and how often their light does.
static const float LIT_ALBEDO = 0.75;
static const uint LIT_BOUNCES = 4;

// How much of a line lies over the triangle `corners`, relative to the eye, in direction `d`, which moves
// by `dx` and `dy` a pixel.
float wire(float3 corners[3], float3 d, float3 dx, float3 dy)
{
    float nearest = positive_infinity();
    float3 normal = cross(corners[1] - corners[0], corners[2] - corners[0]);
    float around = 0.0;
    for (uint i = 0; i < 3; i++)
    {
        float3 a = corners[i];
        float3 edge = corners[(i + 1) % 3] - a;
        around += length(edge);
        // The plane through the eye and the edge meets the image in the edge's line.
        float3 plane = cross(a, edge);
        nearest = min(nearest, abs(dot(plane, d)) / length(float2(dot(plane, dx), dot(plane, dy))));
    }
    // As far off as the triangle is along `d`, a pixel is this wide.
    float along = dot(normal, corners[0]) / dot(normal, d);
    float pixel = along * length(dx);
    float inradius = abs(dot(normal, normalize(d))) / (around * pixel);
    float whole = lerp(WIRE_LEAST, 1.0, saturate(inradius / WIRE_WHOLE));
    return whole * saturate(WIRE_HALF + 0.5 - nearest);
}

// The light a gray surface at `h`, met along `dir`, sends back of a white sky's, by one path.
float sky_light(SceneRoot* s, ViewConstants* v, TracedCorners h, float3 dir, inout Sampler u)
{
    float share = 1.0;
    for (uint bounce = 0; bounce < LIT_BOUNCES; bounce++)
    {
        share *= LIT_ALBEDO;
        float3 n = h.vertex.surface.geometric_normal;
        if (h.triangle)
            n = unit_direction(cross(h.corners[1] - h.corners[0], h.corners[2] - h.corners[0]));
        n = dot(n, dir) > 0.0 ? -n : n;
        float3 t0, t1;
        orthonormal_basis(n, t0, t1);
        float3 w = sample_cosine_hemisphere(u.next2());
        dir = w.x * t0 + w.y * t1 + w.z * n;
        h = traced_corners<Surface>(s, v, vertex_origin(h.vertex, dir), dir, true);
        if (!h.hit)
            return share;
    }
    return 0.0;
}

// The samples choose their own subpixel positions. Cancel the projection's jitter.
float2 sample_uv(ViewConstants* v, uint2 pixel, inout Sampler u)
{
    return (float2(pixel) + u.next2() + v.jitter) / float2(v.extent);
}

// The scene's triangles at `pixel` as the acceleration structure holds them: how much of the pixel
// their edges cover, or with `lit` their surfaces under a white sky.
float3 triangles(SceneRoot* s, ViewConstants* v, uint2 pixel, bool lit)
{
    uint rays = lit ? LIT_RAYS : WIRE_RAYS;
    Sampler u = Sampler(pixel, v.sample_index, v.seed);
    float2 texel = 1.0 / float2(v.extent);
    float3 sum = float3(0.0);
    for (uint k = 0; k < rays; k++)
    {
        float2 uv = sample_uv(v, pixel, u);
        float3 near = view_position(v, uv, 1.0);
        float3 d = render_direction(v, near);
        float3 dir = normalize(d);
        TracedCorners h = traced_corners<Surface>(s, v, render_from_view(v, near), dir, lit);
        if (lit)
        {
            sum += h.hit ? float3(sky_light(s, v, h, dir, u)) : LIT_BACKGROUND;
        }
        else if (h.triangle)
        {
            float3 dx = render_direction(v, view_position(v, uv + float2(texel.x, 0.0), 1.0) - near);
            float3 dy = render_direction(v, view_position(v, uv + float2(0.0, texel.y), 1.0) - near);
            float3 corners[3];
            for (uint i = 0; i < 3; i++)
                corners[i] = h.corners[i] - v.eye_render.xyz;
            sum += wire(corners, d, dx, dy);
        }
    }
    return sum / float(rays);
}

// A bright color of its own for each hash `h`, linear Rec. 2020.
float3 hash_color(uint h)
{
    float hue = pcg_float(h);
    float3 c = 0.5 + 0.5 * cos(2.0 * PI * (hue + float3(0.0, 1.0 / 3.0, 2.0 / 3.0)));
    return mul(REC709_TO_REC2020, c * lerp(0.35, 1.0, pcg_float(pcg(h))));
}

// What the surfaces met through `pixel` show with `mode`, over the lit surfaces' sky.
float3 surfaces(SceneRoot* s, ViewConstants* v, uint2 pixel, uint mode)
{
    Sampler u = Sampler(pixel, v.sample_index, v.seed);
    uint mask = mode == TRACED_BASE_COLOR ? MASK_OPAQUE : MASK_OPAQUE | MASK_DIELECTRIC;
    float3 sum = float3(0.0);
    for (uint k = 0; k < SURFACE_RAYS; k++)
    {
        float3 near = view_position(v, sample_uv(v, pixel, u), 1.0);
        float3 dir = normalize(render_direction(v, near));
        TracedSurface h = traced_surface<Surface>(s, v, render_from_view(v, near), dir, mask, mode == TRACED_CLUSTERS);
        if (!h.hit)
            sum += LIT_BACKGROUND;
        else if (mode == TRACED_CLUSTERS)
            sum += hash_color(h.cluster);
        else if (mode == TRACED_VIEW_NORMAL)
        {
            float3 n = view_from_relative(v, h.surface.normal);
            sum += mul(REC709_TO_REC2020, 0.5 * n + 0.5);
        }
        else
            sum += h.surface.bsdf.base_color;
    }
    return sum / float(SURFACE_RAYS);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void traced(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.width || id.y >= root.height)
        return;
    SceneRoot* s = root.scene;
    ViewConstants* v = root.view;
    uint2 pixel = id.xy;
    if (root.mode == TRACED_WIREFRAME || root.mode == TRACED_LIT)
    {
        root.radiance.store(pixel, float4(triangles(s, v, pixel, root.mode == TRACED_LIT), 1.0));
        return;
    }
    if (root.mode >= TRACED_CLUSTERS)
    {
        root.radiance.store(pixel, float4(surfaces(s, v, pixel, root.mode), 1.0));
        return;
    }
    PathStart start = pinhole_start(v, root.gbuffer, pixel, true);
    PathVertex x;
    bool drawn = gbuffer_vertex(s, v, root.gbuffer, pixel, x);
    float3 c;
    if (root.mode == TRACED_SUN)
    {
        float3 sun;
        if (!drawn || !sun_direction(s, sun))
            c = drawn ? float3(0.0) : SKY;
        else if (dot(x.surface.geometric_normal, sun) <= 0.0)
            c = float3(0.0, 0.0, 0.08);
        else
        {
            TracedHit b = traced_hit<Surface>(s, v, vertex_origin(x, sun), sun, positive_infinity(), MASK_SHADOW);
            c = b.hit != 0 ? float3(0.06, 0.0, 0.0) : float3(1.0) * (0.2 + 0.8 * dot(x.surface.geometric_normal, sun));
        }
    }
    else
    {
        TracedHit h = traced_hit<Surface>(s, v, start.origin, start.dir, positive_infinity(), MASK_OPAQUE | MASK_DIELECTRIC);
        if (root.mode == TRACED_DISTANCE)
            c = h.hit != 0 ? distance_gray(h.t) : SKY;
        else if (root.mode == TRACED_NORMAL)
            c = h.hit != 0 ? 0.5 + 0.5 * h.normal.xyz : SKY;
        else
        {
            // Red: the traced hit lies nearer than the drawn surface by more than the first
            // vertex's ray origin offset; green: farther; magenta: the traced ray leaves where
            // the G-buffer has a surface; cyan: it hits where the G-buffer has none.
            float drawn_t = drawn ? length(x.surface.position - start.origin) : 0.0;
            float tolerance = drawn ? length(vertex_origin(x, x.surface.normal) - x.surface.position) : 0.0;
            if (!drawn)
                c = h.hit != 0 ? float3(0.0, 1.0, 1.0) : float3(0.0);
            else if (h.hit == 0)
                c = float3(1.0, 0.0, 1.0);
            else if (h.t < drawn_t - tolerance)
                c = float3(1.0, 0.0, 0.0);
            else if (h.t > drawn_t + tolerance)
                c = float3(0.0, 1.0, 0.0);
            else
                c = 0.25 * distance_gray(h.t);
        }
    }
    root.radiance.store(pixel, float4(c, 1.0));
}
