// Layered test scenes for depth of field, point-sampled at pixel centers through a pinhole
// camera looking down -z: cards facing the camera at fixed distances and, in the water
// and floor scenes, a horizontal plane. `frame` writes the pinhole radiance (translucent layers
// composited) and the reverse-Z depth of the nearest opaque surface; `reference` averages
// `lens_samples` rays from points of the aperture through each pixel's point on the focal
// plane. `background_layer` stands in for lighting's background layer: on each pixel the
// mask marks, one lens ray per frame that starts past the mask's depth. With `layered` the depth
// is the first layer of half coverage or more, as lighting's dominant layer, and the front
// layer holds the nearest layer in front of it above 0.1 coverage and those layers' coverage.
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.abi;
import orr_shaders.random;

static const uint FOREGROUND = 0;
static const uint BACKGROUND = 1;
static const uint HIGHLIGHTS = 2;
static const uint WATER = 3;
static const uint FENCE = 4;
static const uint SHARP_PARTICLES = 5;
static const uint WIRES = 6;
static const uint FLOOR = 7;

struct Root
{
    float* reference;
    WImage2D<float4> radiance;
    WImage2D<float> depth;
    WImage2D<float2> motion;
    WImage2D<float> overlay_depth;
    WImage2D<float2> overlay_motion;
    WImage2D<float> overlay_weight;
    uint layered;
    uint width;
    uint height;
    uint scene;
    uint lens_samples;
    // tan of half the field of view.
    float tan_x;
    float tan_y;
    float near;
    // Meters.
    float focus;
    // Aperture radius on the lens plane, m.
    float lens_radius;
    uint blades;
    // Diaphragm curvature: 1 round, 0 a straight-edged polygon.
    float roundness;
    // The background layer's inputs: the mask, its lens radius (m), its focus distance and
    // the frame's sample index.
    TextureIndex mask;
    WImage2D<float4> background;
    float* layer_focus;
    float layer_radius;
    uint sample;
    // What `frame` and `background_layer` multiply radiance by, as lighting pre-exposes it.
    float pre_exposure;
    // Samples over each pixel's area in the radiance and the reference; 1 samples its center.
    uint pixel_samples;
    // What the depth, motion and front layer are sampled at, once a pixel offset by the jitter.
    uint render_width;
    uint render_height;
    float jitter_x;
    float jitter_y;
    // How far right the wires have moved, and how far since the last frame, in pixels.
    float shift;
    float speed;
    // Above 1, a pixel of the radiance holds its light in one frame in this many, and all of it, as a
    // light found by few of a frame's paths shows.
    uint rare;
    uint _pad0;
}
ORR_ROOT(Root);

struct Layer
{
    float3 color;
    float alpha;
}

Layer layer(float3 c, float a)
{
    Layer l;
    l.color = c;
    l.alpha = a;
    return l;
}

float3 checker(float2 x, float size, float3 a, float3 b)
{
    int2 c = int2(floor(x / size));
    return ((c.x + c.y) & 1) != 0 ? a : b;
}

// Surfaces per scene: cards at `distance(i)` meters, and the water plane.
uint surfaces()
{
    switch (root.scene)
    {
    case WATER:
        return 3;
    case FLOOR:
        return 1;
    default:
        return 2;
    }
}

bool is_plane(uint i)
{
    return root.scene == FLOOR || root.scene == WATER && i == 1;
}

float distance(uint i)
{
    switch (root.scene)
    {
    case FOREGROUND:
        return i == 0 ? 0.35 : 1.0;
    case BACKGROUND:
        return i == 0 ? 1.0 : 6.0;
    case HIGHLIGHTS:
        return i == 0 ? 5.0 : 40.0;
    case FENCE:
        return i == 0 ? 0.4 : 1.0;
    case SHARP_PARTICLES:
        return i == 0 ? 1.0 : 8.0;
    case WIRES:
        return i == 0 ? 1.0 : 20.0;
    default:
        return i == 0 ? 0.5 : 8.0;
    }
}

// The height of the scene's horizontal plane.
float plane_level()
{
    return root.scene == FLOOR ? -0.2 : -0.25;
}

// Where sample `i` of pixel `id` lies, as UV: its center, or R2 points over its area.
float2 pixel_uv(uint2 id, uint i)
{
    float2 o = root.pixel_samples > 1 ? frac(float(i % root.pixel_samples) * float2(0.7548776662, 0.5698402910)) : 0.5;
    return (float2(id) + o) / float2(root.width, root.height);
}

// The fence's period and bar share, in view angle: about 24 and 10 pixels.
static const float FENCE_PERIOD = 0.091;
static const float FENCE_DUTY = 0.4;

// Surface `i` at point `x` (view space), transparent where it has a hole.
Layer surface(uint i, float3 x)
{
    float2 p = x.xy;
    switch (root.scene)
    {
    case FOREGROUND:
        if (i == 0)
        {
            bool bar = abs(p.x + 0.04) < 0.022;
            bool disc = length(p - float2(0.07, 0.035)) < 0.03;
            return layer(bar ? float3(0.85, 0.35, 0.1) : float3(0.2, 0.55, 0.9), bar || disc ? 1.0 : 0.0);
        }
        return layer(checker(p, 0.04, float3(0.8, 0.78, 0.7), float3(0.15, 0.2, 0.3))
                         + 0.15 * float3(frac(p.x * 7.0), 0.0, frac(p.y * 5.0)),
                     1.0);
    case BACKGROUND:
        if (i == 0)
        {
            float r = length(p);
            float a = atan2(p.y, p.x);
            bool star = r < 0.11 * (0.65 + 0.35 * cos(5.0 * a));
            return layer(checker(p, 0.02, float3(0.9, 0.8, 0.2), float3(0.6, 0.15, 0.1)), star ? 1.0 : 0.0);
        }
        return layer(checker(p, 0.3, float3(0.7, 0.75, 0.8), float3(0.1, 0.25, 0.12))
                         * (0.6 + 0.4 * sin(p.y * 9.0)),
                     1.0);
    case HIGHLIGHTS:
    {
        // Patterns in view angle, so both layers are sized on screen.
        float2 a = p / distance(i);
        if (i == 0)
        {
            // Leaves: a lattice of discs, open between them.
            float2 cell = frac(a / 0.1) - 0.5;
            float2 cell2 = frac(a / 0.1 + float2(0.5, 0.31)) - 0.5;
            bool leaf = length(cell) < 0.3 || length(cell2 * float2(1.3, 0.8)) < 0.22;
            return layer(float3(0.05, 0.18, 0.04) * (1.0 + 0.5 * cell.x), leaf ? 1.0 : 0.0);
        }
        float2 cell = frac(a / 0.07 + 0.37 * floor(a.yx / 0.07)) - 0.5;
        float bright = length(cell) < 0.08 ? 40.0 : 0.0;
        return layer(float3(0.02, 0.025, 0.04) + bright * float3(1.0, 0.85, 0.6), 1.0);
    }
    case SHARP_PARTICLES:
    {
        if (i == 0)
        {
            // In focus, nearly opaque: discs with soft rims.
            float2 cell = frac(p / 0.12) - 0.5;
            float a = 0.9 * saturate(8.0 * (1.0 - length(cell) / 0.35));
            return layer(float3(0.9, 0.75, 0.3), a);
        }
        return layer(checker(p, 0.4, float3(0.75, 0.6, 0.45), float3(0.2, 0.3, 0.2)), 1.0);
    }
    case WIRES:
    {
        if (i == 0)
        {
            // In focus, near-vertical wires 24 pixels apart, a third to four pixels wide.
            float pixel = 2.0 * root.tan_x * root.focus / float(root.width);
            float a = (p.x + 0.13 * p.y) / pixel + 160.0 - root.shift;
            float wire = floor(a / 24.0);
            float width = 0.33 * pow(1.23, wire);
            return layer(0.02, abs(a - 24.0 * (wire + 0.5)) < 0.5 * width ? 1.0 : 0.0);
        }
        // Small lamps before panels.
        float2 a = p / distance(i);
        float2 cell = frac(a / 0.19) - 0.5;
        if (all(abs(cell) < 0.03))
            return layer(float3(20.0, 16.0, 10.0), 1.0);
        return layer(checker(a, 0.11, float3(0.9, 0.7, 0.3), float3(0.2, 0.3, 0.6)), 1.0);
    }
    case FLOOR:
        // Stripes away from the camera, about 5 pixels apart.
        return layer(0.5 + 0.4 * sin(p.x / -x.z * 550.0), 1.0);
    case FENCE:
    {
        // Bars in view angle, and behind each, in the pinhole image hidden, a warm stripe.
        float a = p.x / distance(i);
        bool behind = abs(frac(a / FENCE_PERIOD) - 0.5) < 0.5 * FENCE_DUTY;
        float shade = 0.75 + 0.25 * sin(p.y * 60.0);
        if (i == 0)
            return layer(float3(0.1, 0.09, 0.08) * shade, behind ? 1.0 : 0.0);
        if (behind)
            return layer(float3(1.6, 0.7, 0.15) * (0.8 + 0.2 * sin(p.y * 40.0)), 1.0);
        return layer(checker(p, 0.03, float3(0.15, 0.35, 0.8), float3(0.09, 0.21, 0.48)), 1.0);
    }
    default:
        if (i == 0)
        {
            // Particles: soft translucent discs.
            float2 cell = frac(p / 0.06) - 0.5;
            float a = 0.5 * saturate(1.0 - length(cell) / 0.3);
            return layer(float3(0.9, 0.85, 0.7), a);
        }
        if (i == 1)
            return layer(float3(0.04, 0.12, 0.16) + 0.04 * sin(x.z * 20.0), 0.7);
        return layer(checker(p, 0.4, float3(0.75, 0.6, 0.45), float3(0.2, 0.3, 0.2)), 1.0);
    }
}

// Ray parameter where the ray from `o` along `d` meets surface `i`, or -1; `d.z` is -1 at
// the focal distance.
float hit(uint i, float3 o, float3 d)
{
    if (is_plane(i))
    {
        if (d.y >= 0.0)
            return -1.0;
        float t = (plane_level() - o.y) / d.y;
        return -(o.z + t * d.z) > 0.0 ? t : -1.0;
    }
    return (distance(i) + o.z) / -d.z;
}

float3 sky(float3 d)
{
    float up = saturate(normalize(d).y * 0.5 + 0.5);
    return lerp(float3(0.5, 0.55, 0.6), float3(0.2, 0.35, 0.7), up);
}

struct Trace
{
    float3 color;
    // View distance of the nearest opaque surface; 0 for sky.
    float depth;
    // View distance of the first layer of half coverage or more; 0 for sky.
    float dominant;
    // View distance of the nearest layer above 0.1 coverage in front of `dominant`, 0 for none,
    // and the coverage of everything in front of `dominant`.
    float front;
    float coverage;
}

// Surfaces composited front to back along the ray, from ray parameter `start` on.
Trace trace(float3 o, float3 d, float start)
{
    Trace r;
    r.color = 0.0;
    r.depth = 0.0;
    r.dominant = 0.0;
    r.front = 0.0;
    r.coverage = 0.0;
    float transmit = 1.0;
    float last = start;
    for (uint step = 0; step < surfaces(); step++)
    {
        float best = 1e30;
        uint which = 0;
        for (uint i = 0; i < surfaces(); i++)
        {
            float t = hit(i, o, d);
            if (t > last && t < best)
            {
                best = t;
                which = i;
            }
        }
        if (best >= 1e30)
            break;
        last = best;
        float3 x = o + best * d;
        Layer l = surface(which, x);
        if (r.dominant == 0.0)
        {
            if (l.alpha >= 0.5)
                r.dominant = -x.z;
            else
            {
                r.coverage = 1.0 - (1.0 - r.coverage) * (1.0 - l.alpha);
                if (r.front == 0.0 && l.alpha > 0.1)
                    r.front = -x.z;
            }
        }
        r.color += transmit * l.alpha * l.color;
        transmit *= 1.0 - l.alpha;
        if (l.alpha >= 1.0)
        {
            r.depth = -x.z;
            return r;
        }
    }
    r.color += transmit * sky(d);
    return r;
}

// The focal-plane point seen at `uv`.
float3 focal_point(float2 uv)
{
    return root.focus * float3(root.tan_x * (2.0 * uv.x - 1.0), -root.tan_y * (2.0 * uv.y - 1.0), -1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void frame(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    float3 color = 0.0;
    for (uint i = 0; i < root.pixel_samples; i++)
        color += trace(0.0, focal_point(pixel_uv(id.xy, i)) / root.focus, 0.0).color;
    color *= root.pre_exposure / float(root.pixel_samples);
    if (root.rare > 1)
        color *= (hash_combine(wang_hash(id.x), id.y) + root.sample) % root.rare == 0 ? float(root.rare) : 0.0;
    root.radiance.store(id.xy, float4(color, 1.0));
    uint2 render_extent = uint2(root.render_width, root.render_height);
    if (any(id.xy >= render_extent))
        return;
    float2 uv = (float2(id.xy) + 0.5 - float2(root.jitter_x, root.jitter_y)) / float2(render_extent);
    Trace t = trace(0.0, focal_point(uv) / root.focus, 0.0);
    float depth = root.layered != 0 ? t.dominant : t.depth;
    root.depth.store(id.xy, depth > 0.0 ? root.near / depth : 0.0);
    bool moves = root.scene == WIRES && t.depth < 1.5 * distance(0);
    root.motion.store(id.xy, float2(moves ? -root.speed / float(root.width) : 0.0, 0.0));
    root.overlay_depth.store(id.xy, t.front > 0.0 ? root.near / t.front : 0.0);
    root.overlay_motion.store(id.xy, 0.0);
    root.overlay_weight.store(id.xy, t.front > 0.0 ? t.coverage : 0.0);
}

float aperture(float angle)
{
    if (root.blades < 3)
        return 1.0;
    float sector = 2.0 * PI / float(root.blades);
    float a = frac((angle - 0.5 * PI) / sector) - 0.5;
    return lerp(cos(0.5 * sector) / cos(a * sector), 1.0, root.roundness);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void reference(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    float3 sum = 0.0;
    uint taken = 0;
    for (uint i = 0; taken < root.lens_samples && i < 8 * root.lens_samples; i++)
    {
        // R2 points over the disc, kept inside the diaphragm.
        float2 u = frac(0.5 + float(i) * float2(0.7548776662, 0.5698402910));
        float r = sqrt(u.x);
        float angle = 2.0 * PI * u.y;
        if (r > aperture(angle))
            continue;
        // The pixel's points are spread over the lens's by a stride prime to their count.
        float3 f = focal_point(pixel_uv(id.xy, taken * 37));
        float3 o = float3(root.lens_radius * r * float2(cos(angle), sin(angle)), 0.0);
        sum += trace(o, (f - o) / root.focus, 0.0).color;
        taken++;
    }
    float3 c = sum / float(taken);
    float* out = root.reference + 4 * (id.y * root.width + id.x);
    out[0] = c.x;
    out[1] = c.y;
    out[2] = c.z;
    out[3] = 1.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void background_layer(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    float mask = root.mask.get<Texture2D<float>>().Load(int3(id.xy, 0));
    if (!(mask > 0.0))
    {
        root.background.store(id.xy, float4(0.0, 0.0, 0.0, -1.0));
        return;
    }
    float focus = *root.layer_focus;
    float3 f = focal_point(pixel_uv(id.xy, 0)) * (focus / root.focus);
    // R2 points over frames, rotated per pixel.
    uint h = (id.x * 1973u + id.y * 9277u) * 26699u;
    h = (h ^ (h >> 15)) * 2246822519u;
    float2 rotation = float2(h & 0xffff, h >> 16) / 65536.0;
    float2 u = frac(rotation + float(root.sample) * float2(0.7548776662, 0.5698402910));
    float r = sqrt(u.x);
    float angle = 2.0 * PI * u.y;
    float3 o = float3(root.layer_radius * r * float2(cos(angle), sin(angle)), 0.0);
    // The ray parameter is the view depth, so the ray starts at the mask's.
    Trace t = trace(o, (f - o) / focus, root.near / mask);
    root.background.store(id.xy, float4(t.color * root.pre_exposure, t.depth > 0.0 ? root.near / t.depth : 0.0));
}
