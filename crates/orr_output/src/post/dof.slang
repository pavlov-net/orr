// Depth of field: Abadie's DiaphragmDOF structure at half resolution with a deterministic
// full-resolution blend, as nothing temporal follows. Signed CoC radii are negative in front
// of the focal plane. One root serves every entry:
//
// - `lens`: the diaphragm table, the focus (manual or the median depth around the autofocus
//   point, smoothed) and the CoC scale into the per-view lens state.
// - `share`: over a source accumulated from jittered frames, the share of each pixel that is out
//   of focus. One frame's depth sample says what one point of the pixel shows, while the source
//   holds every surface in it. The share is accumulated as the source is where nothing moves,
//   and read off the colors around the pixel where something does.
// - `setup`: half-resolution color and CoC from each 2x2, keyed on the furthest depth.
// - `stabilize`: over an accumulated source, the half-resolution history with CoC-bilateral
//   rejection, and with ray hole filling lighting's background layer accumulated over frames.
// - `select`: highlights split off as sprites, the gather source, and per-tile foreground
//   CoC.
// - `reduce`: the gather source's mips, without the foreground, and the foreground's own.
// - `dilate`: foreground tiles grown by their reach.
// - `mark`: with ray hole filling, the render-resolution mask of the pixels near foreground, which
//   lighting traces past the foreground next frame.
// - `gather`: background rings, outermost first, and the foreground layer, with hole fill.
// - `splat`: the highlight sprites' discs summed into `splats`, one group a sprite.
// - `median_background`, `median_foreground`: 3x3 medians over an accumulated source, with the
//   sprites added.
// - `composite`: full resolution, writing `target` and, on the guide path, `guide`.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_shaders.packing;
import orr_color.luminance;
import orr_shaders.random;
import orr_scene.view;
import orr_output.exposure;
import orr_output.overlay_front;

// Half-resolution pixels across a CoC tile.
static const uint TILE = 8;
static const uint DIAPHRAGM_ENTRIES = 256;
static const uint SPLAT_GROUP = 64;
// The groups of a row of the splat dispatch, within what devices allow along an axis.
static const uint SPLAT_ROW = 1024;
// Half-resolution radius beyond which a sample in front of the focal plane joins the
// foreground layer.
static const float FOREGROUND_MIN = 1.0;
// A highlight scatters when its half-resolution radius is at least this, its luminance is
// SCATTER_RATIO times its neighborhood's and it exceeds it by SCATTER_EXCESS, exposed.
static const float SCATTER_MIN_RADIUS = 4.0;
static const float SCATTER_RATIO = 4.0;
static const float SCATTER_EXCESS = 1.0;
// Full-resolution radii over which the result moves from the full-resolution gather to the
// half-resolution layers.
static const float SLIGHT_LOW = 2.0;
static const float SLIGHT_HIGH = 4.0;
static const float HISTORY_WEIGHT = 0.9;
// The weight in `shares` of a depth sample at the pixel's center, once the pixel has held still for
// long, times the source pixels across a sample. Beside a bright background a small step of a
// pixel's share shows.
static const float SHARE_RATE = 0.03125;
// Per pixel a surface moves in a frame, how far `shares` leaves its history.
static const float SHARE_SPEED = 6.0;
// How far, in pixels, the CoC radius bends around a pixel that shows more than one surface. Across
// a plane it changes evenly.
static const float SHARE_BEND = 0.5;
// A pixel's history goes once samples in a row that find one surface have contradicted this much
// of the pixel, per source pixel across a sample. A thin surface that is still there falls between
// the samples for a while, the longer the less of the pixel it covers.
static const float SHARE_DOUBT = 6.0;
// What a history still holds of a surface that no sample finds any more is dropped below this much
// of the pixel. In front of a bright light even a hundredth of a pixel shows.
static const float SHARE_LEFT = 0.002;
// A pixel out of focus over a smaller share shows nothing of it.
static const float SHARE_NONE = 1e-3;
// A pixel out of focus over a smaller share counts as in focus at half resolution.
static const float SHARE_MIN = 0.1;
// Below this share of defocused color, half resolution looks for purer pixels around its 2x2.
static const float SHARE_PURE = 0.9;
// The background layer's accumulation holds at most this many samples per pixel, and is
// trusted over the guessed fill once it holds HOLE_TRUST.
static const float HOLE_SAMPLES = 32.0;
static const float HOLE_TRUST = 4.0;

struct LensState
{
    // Meters.
    float focus;
    // CoC radius in pixels = clamp(coc_scale - coc_slope * reverse-Z depth, +-root.max_radius).
    float coc_scale;
    float coc_slope;
    // Mean squared diaphragm radius: the aperture's area over the unit disc's.
    float area;
    uint initialized;
    // Last frame's `coc_scale` and `coc_slope`.
    float previous_scale;
    float previous_slope;
    uint _pad0;
}

struct Share
{
    // Two halves each, over the samples behind the focal plane and those in front of it: the
    // pixel's means of `fullness` and of `fullness` times the CoC radius. Where both of the
    // former are below `SHARE_NONE`, the second half of `behind` is the pixel's signed CoC radius
    // itself.
    uint behind;
    uint front;
    // Two halves: `share_change` around the pixel, at most 1, fading after it by `faded`, and
    // how much of the pixel was contradicted so far, for `SHARE_DOUBT`; -1 where the means are of
    // one frame's single surface.
    uint changes;
}

struct Sprite
{
    // The half-resolution pixel it lights from, and that pixel's signed CoC radius.
    int2 pixel;
    float coc;
    uint _pad0;
    // Energy of one half-resolution pixel.
    float3 color;
    uint _pad1;
}

struct Root
{
    ViewConstants* view;
    LensState* lens;
    // Diaphragm radius per direction in the lens plane, of DIAPHRAGM_ENTRIES around.
    float* diaphragm;
    Sprite* sprites;
    // Sprite count, then the splat dispatch's group counts.
    uint* scatter;
    // The RGB light sprites add to each half-resolution pixel of the background layer, then of the
    // foreground layer; 0 between frames.
    float* splats;
    // Per pixel of the source. Null where the source is one frame's, whose pixels each show the
    // surface of their depth sample.
    Share* shares;
    TextureIndex rr_depth;
    TextureIndex rr_motion;
    // Lighting's front layer; NONE without one.
    TextureIndex overlay_depth;
    TextureIndex overlay_motion;
    TextureIndex overlay_weight;
    TextureIndex source;
    WImage2D<float4> target;
    // R16F `guide_luminance(after - before)`; NONE after RR.
    WImage2D<float> guide;
    // Half resolution: setup, then the background gather, then the foreground layer.
    TextureIndex layer;
    WImage2D<float4> layer_store;
    // Last frame's stabilized image, then the foreground gather.
    TextureIndex history;
    WImage2D<float4> history_store;
    // This frame's stabilized image.
    TextureIndex stable;
    WImage2D<float4> stable_store;
    // The gather source and its mips; mip 0 ends as the background layer. From mip 1 on a texel is
    // `MipTexel::back`.
    TextureIndex chain;
    WImage2D<float4> chain0;
    WImage2D<float4> chain1;
    WImage2D<float4> chain2;
    WImage2D<float4> chain3;
    WImage2D<float4> chain4;
    // From the chain's mip 1 on: how much of each texel its color is of, next to nothing for a
    // surface in focus, which stays out of a background's blur, and the share of the texel that
    // isn't foreground.
    TextureIndex chain_weights;
    WImage2D<float2> chain_weights1;
    WImage2D<float2> chain_weights2;
    WImage2D<float2> chain_weights3;
    WImage2D<float2> chain_weights4;
    // From the chain's mip 1 on, the foreground of each texel: the mean over it of its color, 0
    // elsewhere, with A the share it covers, and of its CoC radius.
    TextureIndex fronts;
    TextureIndex front_radii;
    WImage2D<float4> fronts1;
    WImage2D<float4> fronts2;
    WImage2D<float4> fronts3;
    WImage2D<float4> fronts4;
    WImage2D<float> front_radii1;
    WImage2D<float> front_radii2;
    WImage2D<float> front_radii3;
    WImage2D<float> front_radii4;
    // Largest foreground radius per tile, then grown by its reach.
    TextureIndex tiles;
    WImage2D<float> tiles_store;
    TextureIndex dilated;
    WImage2D<float> dilated_store;
    // Lighting's background layer at the render extent, traced past the foreground from the
    // mask the previous frame wrote; NONE when there is none to use this frame.
    TextureIndex background;
    // R16F at the render extent: per pixel, the reverse-Z depth past which lighting starts its
    // lens ray next frame; 0 unmarked. NONE without ray hole filling.
    WImage2D<float> mask_store;
    // Half resolution, the background layer accumulated: RGB radiance, A its sample count.
    // Last frame's, then this frame's.
    TextureIndex holes_history;
    TextureIndex holes;
    WImage2D<float4> holes_store;
    SamplerIndex point;
    SamplerIndex linear;
    uint width;
    uint height;
    uint half_width;
    uint half_height;
    uint tiles_x;
    uint tiles_y;
    uint mips;
    uint rings;
    uint max_sprites;
    // m.
    float aperture_radius;
    float f_number;
    // Manual focus distance, m.
    float focus_distance;
    uint auto_focus;
    float focus_u;
    float focus_v;
    // Autofocus rate, 1/s.
    float focus_speed;
    uint reset;
    // The accumulated background layer restarts.
    uint hole_reset;
    uint blades;
    float round_at_f_number;
    // Largest CoC radius, pixels.
    float max_radius;
    // 1 when the frame's exposure pass ran before this one, so the slot this render writes
    // holds the frame's adapted exposure; 0 when the slot the last render wrote is the newest.
    uint after_exposure;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

uint2 half_extent()
{
    return uint2(root.half_width, root.half_height);
}

// Where `splats` holds half-resolution pixel `q` of the foreground or the background layer.
float* splats_at(int2 q, bool front)
{
    uint row = uint(q.y) + (front ? root.half_height : 0);
    return root.splats + 3 * (row * root.half_width + uint(q.x));
}

// Whether the source is one frame's, as noisy as its samples, for what comes after to average. A
// filter that isn't linear in it, such as a median or a clamp to its neighbors, loses the light that
// few of its samples find.
bool one_frame()
{
    return root.shares == nullptr;
}

// The render pixel whose jittered sample is nearest the center of pixel `p`.
int2 render_pixel(int2 p)
{
    ViewConstants* view = root.view;
    float2 at = (float2(p) + 0.5) * float2(view.extent) / float2(root.width, root.height);
    return clamp(int2(floor(at + view.jitter)), int2(0), int2(view.extent) - 1);
}

float coc_from_depth(float z)
{
    LensState* l = root.lens;
    return clamp(l.coc_scale - l.coc_slope * z, -root.max_radius, root.max_radius);
}

// The signed CoC radius of a render pixel whose layers have radii `dominant` and `front`, the
// front one covering `w` of it. The radius blends by `w` and the sign is the larger share's:
// blending across the focal plane would bring into focus a pixel neither of whose layers is.
float blended_coc(float dominant, float front, float w)
{
    float radius = lerp(abs(dominant), abs(front), w);
    return (w >= 0.5 ? front : dominant) < 0.0 ? -radius : radius;
}

// Full-resolution signed CoC radius at render pixel `pixel`.
float coc_of(int2 pixel)
{
    float dominant = coc_from_depth(root.rr_depth.get<Texture2D<float>>().Load(int3(pixel, 0)));
    float w = weight_at(root.overlay_weight, pixel);
    if (w <= 0.0)
        return dominant;
    float front = coc_from_depth(root.overlay_depth.get<Texture2D<float>>().Load(int3(pixel, 0)));
    return blended_coc(dominant, front, w);
}

// How far a surface of full-resolution CoC radius `coc` shows the half-resolution layers.
float fullness(float coc)
{
    return saturate((abs(coc) - SLIGHT_LOW) / (SLIGHT_HIGH - SLIGHT_LOW));
}

// A surface in a pixel: how much of the pixel it covers and its full-resolution signed CoC radius.
struct Defocused
{
    float share;
    float coc;
}

// What of a pixel is out of focus behind the focal plane, or in focus where nothing is out of it,
// and what is in front.
struct Sides
{
    Defocused behind;
    Defocused front;
}

// The surface whose samples have `mean` in one half of a `Share`; `side` is -1 in front.
Defocused surface_of(float2 mean, float side)
{
    Defocused d;
    d.share = 0.0;
    d.coc = 0.0;
    if (mean.x >= SHARE_NONE)
    {
        float radius = mean.y / mean.x;
        d.share = saturate(mean.x / max(fullness(radius), 1e-3));
        d.coc = side * radius;
    }
    return d;
}

// Of pixel `p`. One that shows a single surface has it whole in `behind`, wherever it lies.
Sides sides_at(int2 p)
{
    Sides d;
    if (one_frame())
    {
        d.behind.share = 1.0;
        d.behind.coc = coc_of(render_pixel(p));
        d.front.share = 0.0;
        d.front.coc = 0.0;
        return d;
    }
    Share* s = root.shares + (uint(p.y) * root.width + uint(p.x));
    float2 mean = unpack_half2x16(s.behind);
    d.behind = surface_of(mean, 1.0);
    d.front = surface_of(unpack_half2x16(s.front), -1.0);
    if (d.behind.share + d.front.share == 0.0)
    {
        d.behind.share = 1.0;
        d.behind.coc = mean.y;
    }
    return d;
}

// What of pixel `p` is out of focus, with the CoC radius of what it shows behind the focal plane or,
// where that is hardly any, in front, which the foreground layer covers. A pixel that shows one
// surface has share 1 and that surface's radius, in focus or not.
Defocused defocused_at(int2 p)
{
    Sides sides = sides_at(p);
    Defocused d;
    d.share = min(sides.behind.share + sides.front.share, 1.0);
    d.coc = sides.behind.share > SHARE_MIN || sides.front.share == 0.0 ? sides.behind.coc : sides.front.coc;
    return d;
}

// Whether the diaphragm's blades show, rather than a circle.
bool bladed()
{
    return root.blades >= 3 && root.f_number > root.round_at_f_number;
}

// The diaphragm's radius toward the lens-plane direction at `angle`, in turns, 1 at its widest.
float diaphragm_at(float angle)
{
    if (!bladed())
        return 1.0;
    float at = frac(angle) * float(DIAPHRAGM_ENTRIES);
    uint i = uint(at) % DIAPHRAGM_ENTRIES;
    float a = root.diaphragm[i];
    float b = root.diaphragm[(i + 1) % DIAPHRAGM_ENTRIES];
    return lerp(a, b, frac(at));
}

// `diaphragm_at` lens-plane direction `d`.
float diaphragm(float2 d)
{
    return !bladed() || all(d == 0.0) ? 1.0 : diaphragm_at(atan2(d.y, d.x) / TWO_PI);
}

// The lens-plane direction (y up) of the aperture point through which the pixel sees a
// sample at offset `o` (screen pixels, y down). In front of the focal plane the aperture's
// image is inverted.
float2 lens_direction(float2 o, bool foreground)
{
    return foreground ? float2(o.x, -o.y) : float2(-o.x, o.y);
}

// The share of a sample's energy one sample of a gather with ring spacing `spacing` takes,
// for a sample spread over a disc of `radius`.
float spread_weight(float radius, float spacing)
{
    float r = max(radius, 0.5 * spacing);
    return spacing * spacing / (4.0 * r * r * root.lens.area);
}

float coverage(float radius, float distance, float spacing)
{
    return saturate((radius - distance) / max(spacing, 1.0) + 0.5);
}

static groupshared float focus_distances[64];
static groupshared float focus_target;
static groupshared float areas[DIAPHRAGM_ENTRIES];

[shader("compute")]
[numthreads(256, 1, 1)]
void lens(uint3 id: SV_GroupThreadID)
{
    uint i = id.x;
    float angle = TWO_PI * float(i) / float(DIAPHRAGM_ENTRIES);
    float s = 1.0;
    if (bladed())
    {
        float sector = TWO_PI / float(root.blades);
        // A vertex points up; the edges bow out toward the circle as the f-number falls.
        float a = frac((angle - 0.5 * PI) / sector) - 0.5;
        float polygon = cos(0.5 * sector) / cos(a * sector);
        s = lerp(polygon, 1.0, saturate(root.round_at_f_number / root.f_number));
    }
    root.diaphragm[i] = s;
    areas[i] = s * s;

    ViewConstants* view = root.view;
    if (i < 64)
    {
        int2 center = int2(float2(root.focus_u, root.focus_v) * float2(view.extent));
        int2 p = clamp(center + int2(i % 8, i / 8) - 4, int2(0), int2(view.extent) - 1);
        float z = root.rr_depth.get<Texture2D<float>>().Load(int3(p, 0));
        focus_distances[i] = view.clip_from_view[2][3] / max(z, 1e-7);
    }
    GroupMemoryBarrierWithGroupSync();
    if (i < 64)
    {
        // The median: the sample with 32 below it, ties broken by index.
        float d = focus_distances[i];
        uint below = 0;
        for (uint j = 0; j < 64; j++)
        {
            float e = focus_distances[j];
            below += (e < d || (e == d && j < i)) ? 1 : 0;
        }
        if (below == 32)
            focus_target = d;
    }
    for (uint n = DIAPHRAGM_ENTRIES / 2; n > 0; n /= 2)
    {
        GroupMemoryBarrierWithGroupSync();
        if (i < n)
            areas[i] += areas[i + n];
    }
    GroupMemoryBarrierWithGroupSync();
    if (i != 0)
        return;

    LensState* l = root.lens;
    float focus = root.focus_distance;
    if (root.auto_focus != 0)
    {
        focus = focus_target;
        if (l.initialized != 0 && root.reset == 0)
            focus = lerp(l.focus, focus_target, 1.0 - exp(-root.focus_speed * view.delta_time));
    }
    float near = view.clip_from_view[2][3];
    // A point at infinity spreads over the aperture as seen from the focal plane.
    float scale = root.aperture_radius * 0.5 * float(root.height) * abs(view.clip_from_view[1][1]);
    l.focus = focus;
    l.previous_scale = l.coc_scale;
    l.previous_slope = l.coc_slope;
    l.coc_scale = scale / focus;
    l.coc_slope = scale / near;
    l.area = areas[0] / float(DIAPHRAGM_ENTRIES);
    l.initialized = 1;
    root.scatter[0] = 0;
}

// What a sample of CoC radius `coc` adds to the means of a `Share`: `behind`'s two, then `front`'s.
float4 share_of(float coc)
{
    float full = fullness(coc);
    float2 mean = float2(full, full * abs(coc));
    return coc < 0.0 ? float4(0.0, 0.0, mean) : float4(mean, 0.0, 0.0);
}

// `coc_of` render pixel `pixel` under last frame's lens.
float previous_coc(int2 pixel)
{
    LensState* l = root.lens;
    float z = root.rr_depth.get<Texture2D<float>>().Load(int3(pixel, 0));
    float coc = clamp(l.previous_scale - l.previous_slope * z, -root.max_radius, root.max_radius);
    float w = weight_at(root.overlay_weight, pixel);
    if (w <= 0.0)
        return coc;
    z = root.overlay_depth.get<Texture2D<float>>().Load(int3(pixel, 0));
    return blended_coc(coc, clamp(l.previous_scale - l.previous_slope * z, -root.max_radius, root.max_radius), w);
}

// How far the surface at render pixel `pixel` moved since last frame, in pixels of the source, or
// how far the lens changed its CoC radius `coc`, whose change counts less the larger it is.
float share_change(int2 pixel, float coc, bool refocused)
{
    float2 motion = blended_motion(root.rr_motion, root.overlay_motion, root.overlay_weight, pixel);
    float change = length(motion * float2(root.width, root.height));
    if (refocused)
        change = max(change, abs(coc - previous_coc(pixel)) / max(0.25 * abs(coc), 1.0));
    return change;
}

// What a `share_change` of `change` counts as a frame later, whose sample weighs `weight`. It halves
// while it drops the history, and then falls so that the history becomes a weighted mean of the
// frames since, the first of them, read off the colors, counting less.
float faded(float change, float weight)
{
    return SHARE_SPEED * change > 1.0 ? 0.5 * change : change / (1.0 + 0.5 * SHARE_SPEED * weight * change);
}

// The 3x3 texels of `t` around render pixel `pixel`, row by row, those past an edge taken at it.
// `t` can be larger than the render.
float[9] around(Texture2D<float> t, int2 pixel)
{
    uint2 size;
    t.GetDimensions(size.x, size.y);
    float v[9];
    for (int k = 0; k < 4; k++)
    {
        int2 o = int2(k & 1, k >> 1);
        float4 g = t.Gather(root.point.get(), float2(pixel + o) / float2(size));
        int at = 3 * o.y + o.x;
        v[at] = g.w;
        v[at + 1] = g.z;
        v[at + 3] = g.x;
        v[at + 4] = g.y;
    }
    bool2 at_last = pixel == int2(root.view.extent) - 1;
    for (int k = 0; k < 3; k++)
        v[3 * k + 2] = at_last.x ? v[3 * k + 1] : v[3 * k + 2];
    for (int k = 0; k < 3; k++)
        v[6 + k] = at_last.y ? v[3 + k] : v[6 + k];
    return v;
}

// `coc_of` the 3x3 samples around render pixel `pixel`.
float[9] cocs_around(int2 pixel)
{
    int2 last = int2(root.view.extent) - 1;
    float v[9] = around(root.rr_depth.get<Texture2D<float>>(), pixel);
    for (uint k = 0; k < 9; k++)
        v[k] = coc_from_depth(v[k]);
    if (root.overlay_weight.index == IMAGE_NONE)
        return v;
    float w[9] = around(root.overlay_weight.get<Texture2D<float>>(), pixel);
    for (uint k = 0; k < 9; k++)
    {
        if (w[k] <= 0.0)
            continue;
        int2 at = clamp(pixel + int2(k % 3, k / 3) - 1, int2(0), last);
        float front = coc_from_depth(root.overlay_depth.get<Texture2D<float>>().Load(int3(at, 0)));
        v[k] = blended_coc(v[k], front, w[k]);
    }
    return v;
}

// A pixel's means from this frame alone. The 3x3 samples of CoC radii `coc` split at a
// fullness of `middle` into two surfaces, with a CoC radius of `radius` behind the focal plane and in
// front of it. The samples' distances from the center of pixel `p` say roughly how much of the pixel
// the nearer to focus covers, and the pixel's color says it closer, by where it lies between the
// colors of the two. Sample 4 is `o` from the center and the others `scale` apart.
float4 split_by_color(float coc[9], int2 p, float2 o, float2 scale, float2 radius, float middle)
{
    Texture2D<float4> source = root.source.get<Texture2D<float4>>();
    int2 last = int2(root.width, root.height) - 1;
    // Per surface: the less out of focus, then the more.
    float4 share[2] = { float4(0.0), float4(0.0) };
    float3 color[2] = { float3(0.0), float3(0.0) };
    float count[2] = { 0.0, 0.0 };
    float weight[2] = { 0.0, 0.0 };
    float squares = 0.0;
    float3 center = 0.0;
    for (uint k = 0; k < 9; k++)
    {
        float4 one = share_of(coc[k]);
        one.yw = one.xz * radius;
        float2 step = float2(int2(k % 3, k / 3) - 1) * scale;
        float3 c = source.Load(int3(clamp(p + int2(round(step)), int2(0), last), 0)).rgb;
        if (k == 4)
            center = c;
        uint i = one.x + one.z < middle ? 0 : 1;
        share[i] += one;
        color[i] += c;
        count[i] += 1.0;
        weight[i] += exp(-dot(o + step, o + step));
        if (i == 1)
            squares += dot(c, c);
    }
    for (uint i = 0; i < 2; i++)
    {
        share[i] /= count[i];
        color[i] /= count[i];
    }
    float covered = weight[0] / (weight[0] + weight[1]);
    float3 axis = color[0] - color[1];
    float contrast = dot(axis, axis);
    if (contrast > 0.0)
    {
        // A background of several colors, such as the edge of a lamp, can look like a mix of the
        // two surfaces, so the more it varies the less its colors may say against the weights.
        float variance = squares / count[1] - dot(color[1], color[1]);
        float range = lerp(0.4, 0.1, saturate(variance / contrast));
        float by_color = saturate(dot(center - color[1], axis) / contrast);
        by_color = clamp(by_color, covered - range, covered + range);
        // Colors that hardly differ say little.
        float sure = smoothstep(0.01, 0.24, contrast / (dot(color[0], color[0]) + dot(color[1], color[1])));
        covered = lerp(covered, by_color, sure);
    }
    return lerp(share[1], share[0], covered);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void share(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    ViewConstants* view = root.view;
    int2 p = int2(id.xy);
    float2 scale = float2(root.width, root.height) / float2(view.extent);
    int2 pixel = render_pixel(p);
    // Where the pixel's sample lies, from its center.
    float2 o = (float2(pixel) + 0.5 - view.jitter) * scale - (float2(p) + 0.5);
    float coc[9] = cocs_around(pixel);
    float4 sum = 0.0;
    float lo = 1.0;
    float hi = 0.0;
    for (uint k = 0; k < 9; k++)
    {
        float4 one = share_of(coc[k]);
        sum += one;
        lo = min(lo, one.x + one.z);
        hi = max(hi, one.x + one.z);
    }
    float bend = 0.0;
    for (uint k = 0; k < 4; k++)
        bend = max(bend, abs(coc[k] + coc[8 - k] - 2.0 * coc[4]));
    bool mixed = bend > SHARE_BEND;
    float own = coc[4];
    // At the pixel's center, so that a slope holds still under the jitter.
    if (!mixed)
        own -= dot(0.5 * float2(coc[5] - coc[3], coc[7] - coc[1]), o / scale);
    float4 now = share_of(own);
    // The radius around the pixel, on each side of the focal plane: one sample's would change with
    // the jitter where surfaces on one side meet.
    float2 radius = sum.yw / max(sum.xz, 1e-6);
    if (mixed)
        now.yw = now.xz * radius;
    Share* s = root.shares + (id.y * root.width + id.x);
    float4 before = 0.0;
    if (root.reset == 0)
    {
        before = float4(unpack_half2x16(s.behind), unpack_half2x16(s.front));
        if (before.x < SHARE_NONE)
            before.xy = 0.0;
        if (before.z < SHARE_NONE)
            before.zw = 0.0;
    }
    LensState* l = root.lens;
    bool refocused = root.reset == 0 && (l.previous_scale != l.coc_scale || l.previous_slope != l.coc_slope);
    float change = share_change(pixel, coc[4], refocused);
    for (uint k = 0; (mixed || refocused) && k < 9; k++)
    {
        if (k != 4)
            change = max(change, share_change(clamp(pixel + int2(k % 3, k / 3) - 1, int2(0), int2(view.extent) - 1), coc[k], refocused));
    }
    // On a reset this frame is the first sample.
    float2 changes = root.reset == 0 ? unpack_half2x16(s.changes) : float2(1.0 / SHARE_SPEED, -1.0);
    float across = max(scale.x, scale.y);
    // While the history is short, the colors around say more than where the sample fell.
    bool by_color = mixed && hi - lo > 0.1 && SHARE_SPEED * max(2.0 * change, changes.x) > 0.2;
    if (by_color)
        now = split_by_color(coc, p, o, scale, radius, 0.5 * (lo + hi));
    float doubt = 0.0;
    // The history is the pixel's own, so it holds only while nothing in the pixel changes.
    float rate = 1.0;
    if (root.reset != 0)
        change = max(change, changes.x);
    else
    {
        float weight = by_color ? 1.0 : exp(-4.0 * dot(o, o));
        rate = SHARE_SPEED * change;
        change = max(change, faded(changes.x, weight));
        if (SHARE_SPEED * changes.x > 1.0)
            rate = max(rate, SHARE_SPEED * change);
        // One surface needs no mean. A history that says otherwise may be of one too thin for these
        // samples, or too far to the side. The least of the pixel that another surface covers in
        // that history:
        float other = before.x + before.z;
        float full = now.x + now.z;
        if (full > 0.0)
        {
            other = own < 0.0 ? before.x : before.z;
            float excess = (own < 0.0 ? before.z : before.x) - full;
            // A surface partly out of focus varies a little by itself.
            if (abs(excess) > (full < 1.0 ? 0.02 : SHARE_LEFT))
                other = max(other, excess > 0.0 ? excess / (1.0 - full) : -excess / full);
        }
        if (!mixed && changes.y >= 0.0 && other > SHARE_LEFT)
            doubt = changes.y + other;
        // Slow at first, as a thin surface may only have been missed.
        float doubted = doubt / (SHARE_DOUBT * across);
        doubted *= doubted * doubted;
        if (!mixed && (doubt == 0.0 || doubted > 1.0))
            rate = 1.0;
        change = max(change, min(doubted, 1.0) / SHARE_SPEED);
        // The radius of a surface that fills the samples is known, whatever its share, unless the
        // history's is of another.
        if (!mixed && full >= 1.0)
        {
            float2 history = own < 0.0 ? before.zw : before.xy;
            float mean_radius = history.y / max(history.x, 1e-6);
            history.y = history.x * lerp(mean_radius, abs(own), coc_likeness(mean_radius, abs(own)));
            before = own < 0.0 ? float4(before.xy, history) : float4(history, before.zw);
        }
        rate = min(max(max(rate, doubted), weight * max(SHARE_RATE * across, SHARE_SPEED * change)), 1.0);
    }
    if (!mixed && rate == 1.0)
        doubt = -1.0;
    float4 mean = root.reset == 0 ? lerp(before, now, rate) : now;
    // A sample out of focus met a surface that the source holds next to nothing of.
    if (max(mean.x, mean.z) < SHARE_NONE)
        mean = float4(0.0, fullness(own) > 0.1 ? 0.0 : own, 0.0, 0.0);
    s.behind = pack_half2x16(mean.xy);
    s.front = pack_half2x16(mean.zw);
    // A pixel's worth already drops the history, so more would only take longer to fade.
    s.changes = pack_half2x16(float2(min(change, 1.0), doubt));
}

// What a half-resolution pixel takes of a pixel: in the foreground, with `front`, what the pixel
// has in front of the focal plane, else what it has behind or, where that is hardly any, in focus.
Defocused part_of(Sides d, bool front)
{
    if (front)
        return d.front;
    if (d.behind.share <= SHARE_MIN)
    {
        d.behind.share = saturate(1.0 - d.behind.share - d.front.share);
        d.behind.coc = 0.0;
    }
    return d.behind;
}

// How far a CoC radius of `coc` counts as `key`.
float coc_likeness(float coc, float key)
{
    return saturate(1.0 - abs(coc - key) / max(1.0, 0.25 * abs(key)));
}

// The weight of a pixel's color in a half-resolution pixel of CoC radius `key` that takes `d` of it,
// steep in how much of the pixel has that radius; `share` is that much.
float setup_weight(Defocused d, float key, out float share)
{
    float like = coc_likeness(0.5 * d.coc, key);
    share = like > 0.0 ? d.share : 0.0;
    float s2 = d.share * d.share;
    return like * s2 * s2 * s2 * s2;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void setup(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= half_extent()))
        return;
    int2 last = int2(root.width, root.height) - 1;
    int2 base = 2 * int2(id.xy);
    Sides sides[4];
    // The foreground hides what is behind it, and a half-resolution pixel is in it whole or not at
    // all. Which one varies over the image along an edge, so that surfaces keep their width on
    // average.
    float covered = 0.0;
    for (uint k = 0; k < 4; k++)
    {
        sides[k] = sides_at(min(base + int2(k & 1, k >> 1), last));
        covered += sides[k].front.share > SHARE_MIN ? 0.25 * sides[k].front.share : 0.0;
    }
    bool front = covered > min(interleaved_gradient_noise(float2(id.xy)), 0.89);
    // The CoC grows with distance, so the largest is the furthest.
    float key = -1e30;
    Defocused parts[4];
    for (uint k = 0; k < 4; k++)
    {
        parts[k] = part_of(sides[k], front);
        if (parts[k].share > SHARE_MIN)
            key = max(key, 0.5 * parts[k].coc);
    }
    if (key == -1e30)
        key = 0.0;
    Texture2D<float4> source = root.source.get<Texture2D<float4>>();
    float3 sum = 0.0;
    float weights = 0.0;
    float purest = 0.0;
    for (uint k = 0; k < 4; k++)
    {
        float share;
        float w = setup_weight(parts[k], key, share);
        sum += w * source.Load(int3(min(base + int2(k & 1, k >> 1), last), 0)).rgb;
        weights += w;
        purest = max(purest, share);
    }
    // Every pixel holds some of a surface in focus, whose light must not blur into the layer.
    if (purest < SHARE_PURE)
    {
        for (uint k = 0; k < 16; k++)
        {
            int2 o = int2(k & 3, k >> 2) - 1;
            if (all(o >= 0) && all(o <= 1))
                continue;
            int2 p = clamp(base + o, int2(0), last);
            float share;
            float w = 0.15 * setup_weight(part_of(sides_at(p), front), key, share);
            sum += w * source.Load(int3(p, 0)).rgb;
            weights += w;
        }
    }
    root.layer_store.store(id.xy, float4(sum / weights, key));
    if (root.reset != 0)
    {
        for (uint layer = 0; layer < 2; layer++)
        {
            float* at = splats_at(int2(id.xy), layer != 0);
            at[0] = 0.0;
            at[1] = 0.0;
            at[2] = 0.0;
        }
    }
}

// This frame's pre-exposure over last frame's.
float exposure_change()
{
    ExposureState e = root.view.exposure[root.view.exposure_slot];
    return e.prev_pre_exposure > 0.0 ? e.pre_exposure / e.prev_pre_exposure : 1.0;
}

// The factor from the source's pre-exposed radiance to exposed values, 1.0 paper white: the
// newest adapted exposure over the pre-exposure.
float exposed_scale()
{
    ViewConstants* view = root.view;
    ExposureState* cur = view.exposure + view.exposure_slot;
    ExposureState* newest = view.exposure + (root.after_exposure != 0 ? view.exposure_next : view.exposure_newest);
    return exposure_from_ev100(newest.adapted_ev100) / cur.pre_exposure;
}

// The background layer's texels with data among the render texels under half-resolution
// pixel `q` (at most 2x2): their mean, RGB radiance and A reverse-Z depth, and their count.
float4 ray_background(int2 q, out float count)
{
    ViewConstants* view = root.view;
    float2 scale = float2(view.extent) / float2(root.width, root.height);
    int2 lo = int2(floor(float2(2 * q) * scale));
    int2 hi = min(min(int2(ceil(float2(2 * q + 2) * scale)) - 1, lo + 1), int2(view.extent) - 1);
    Texture2D<float4> layer = root.background.get<Texture2D<float4>>();
    float4 sum = 0.0;
    count = 0.0;
    for (int y = lo.y; y <= hi.y; y++)
    {
        for (int x = lo.x; x <= hi.x; x++)
        {
            float4 t = layer.Load(int3(x, y, 0));
            if (t.a >= 0.0)
            {
                sum += t;
                count += 1.0;
            }
        }
    }
    return count > 0.0 ? sum / count : 0.0;
}

// Where a still point at half-resolution pixel `q` and reverse-Z `depth` (0: at infinity)
// was last frame, as UV.
float2 previous_uv(int2 q, float depth)
{
    ViewConstants* v = root.view;
    float2 uv = (float2(q) + 0.5) / float2(half_extent());
    float w = depth > 0.0 ? 1.0 : 0.0;
    float3 p = depth > 0.0 ? view_position(v, uv, depth) : view_direction(v, uv);
    float3x4 r = v.view_from_world_rotation;
    float3 relative = mul(transpose(float3x3(r[0].xyz, r[1].xyz, r[2].xyz)), p) + w * v.eye_motion.xyz;
    float4 previous = mul(v.prev_clip_from_view, float4(mul(v.prev_view_from_world_rotation, float4(relative, 0.0)), w));
    // Unjittered on both sides, so a still camera reprojects `uv` onto itself.
    float4 current = mul(v.clip_from_view, float4(p, w));
    return uv + motion_between(previous, current);
}

// Lighting's background layer under `q` added to its accumulation, reprojected by the
// camera's motion at the layer's depth; pixels without data this frame restart.
void accumulate_holes(int2 q)
{
    if (root.holes_store.index == IMAGE_NONE)
        return;
    float n = 0.0;
    float4 ray = 0.0;
    if (root.background.index != IMAGE_NONE)
        ray = ray_background(q, n);
    if (n == 0.0)
    {
        root.holes_store.store(q, 0.0);
        return;
    }
    float4 last = 0.0;
    float2 uv = previous_uv(q, ray.a);
    if (root.hole_reset == 0 && all(uv >= 0.0) && all(uv <= 1.0))
    {
        last = root.holes_history.get<Texture2D<float4>>().SampleLevel(root.point.get(), uv, 0.0);
        last.rgb *= exposure_change();
    }
    float count = min(last.a + n, HOLE_SAMPLES);
    root.holes_store.store(q, float4(lerp(last.rgb, ray.rgb, n / count), count));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void stabilize(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= half_extent()))
        return;
    int2 q = int2(id.xy);
    accumulate_holes(q);
    Texture2D<float4> current = root.layer.get<Texture2D<float4>>();
    float4 c = current.Load(int3(q, 0));
    if (root.reset != 0 || one_frame())
    {
        root.stable_store.store(q, c);
        return;
    }
    int2 last = int2(half_extent()) - 1;
    float3 lo = c.rgb;
    float3 hi = c.rgb;
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            float3 n = current.Load(int3(clamp(q + int2(dx, dy), int2(0), last), 0)).rgb;
            lo = min(lo, n);
            hi = max(hi, n);
        }
    }
    int2 full = min(2 * q + 1, int2(root.width, root.height) - 1);
    float2 motion = blended_motion(root.rr_motion, root.overlay_motion, root.overlay_weight, render_pixel(full));
    float2 uv = (float2(q) + 0.5) / float2(half_extent()) + motion;
    if (any(uv < 0.0) || any(uv > 1.0))
    {
        root.stable_store.store(q, c);
        return;
    }
    float4 h = root.history.get<Texture2D<float4>>().SampleLevel(root.point.get(), uv, 0.0);
    h.rgb = clamp(h.rgb * exposure_change(), lo, hi);
    float w = HISTORY_WEIGHT * saturate(1.0 - abs(h.a - c.a) / (0.5 + 0.1 * abs(c.a)));
    root.stable_store.store(q, lerp(c, h, w));
}

static groupshared float tile_radii[TILE * TILE];

[shader("compute")]
[numthreads(TILE, TILE, 1)]
void select(uint3 id: SV_DispatchThreadID, uint3 local: SV_GroupThreadID, uint3 group: SV_GroupID)
{
    int2 q = int2(id.xy);
    bool inside = all(id.xy < half_extent());
    float radius = 0.0;
    if (inside)
    {
        Texture2D<float4> stable = root.stable.get<Texture2D<float4>>();
        float4 c = stable.Load(int3(q, 0));
        int2 last = int2(half_extent()) - 1;
        float3 kept = c.rgb;
        float exposed = exposed_scale();
        float l = exposed * guide_luminance(c.rgb);
        bool scatters = abs(c.a) >= SCATTER_MIN_RADIUS && l > SCATTER_EXCESS;
        float3 mean = 0.0;
        if (scatters)
        {
            // The ring two pixels out, so a highlight a few pixels wide stands out whole.
            for (int k = 0; k < 16; k++)
            {
                int2 o = k < 5 ? int2(k - 2, -2) : k < 10 ? int2(k - 7, 2) : k < 13 ? int2(-2, k - 11) : int2(2, k - 14);
                mean += stable.Load(int3(clamp(q + o, int2(0), last), 0)).rgb;
            }
            mean /= 16.0;
            float lm = exposed * guide_luminance(mean);
            scatters = l > SCATTER_RATIO * lm && l - lm > SCATTER_EXCESS;
        }
        if (scatters)
        {
            uint slot;
            InterlockedAdd(root.scatter[0], 1u, slot);
            if (slot < root.max_sprites)
            {
                Sprite s;
                s.pixel = q;
                s.coc = c.a;
                s._pad0 = 0;
                s.color = max(c.rgb - mean, 0.0);
                s._pad1 = 0;
                root.sprites[slot] = s;
                kept = c.rgb - s.color;
            }
        }
        root.chain0.store(q, float4(kept, c.a));
        radius = c.a < -FOREGROUND_MIN ? -c.a : 0.0;
    }
    uint i = local.y * TILE + local.x;
    tile_radii[i] = radius;
    for (uint n = TILE * TILE / 2; n > 0; n /= 2)
    {
        GroupMemoryBarrierWithGroupSync();
        if (i < n)
            tile_radii[i] = max(tile_radii[i], tile_radii[i + n]);
    }
    if (i == 0)
        root.tiles_store.store(group.xy, tile_radii[0]);
}

// The least a surface in focus weighs in the gather source's mips, so that what holds nothing else
// keeps its color.
static const float FOCUS_WEIGHT = 1.0 / 256.0;

// A texel of the gather source's mips, each part its mean over the texel, so that texels filter.
struct MipTexel
{
    // What lies behind the foreground: its color times `weight`, and its CoC radius over the largest
    // times the luminance of that color, so that light keeps the radius of the surface it is from
    // where the texel holds several.
    float4 back;
    // As `chain_weights` holds them.
    float weight;
    float open;
    // As `fronts` and `front_radii` hold it.
    float4 front;
    float front_radius;
}

static groupshared MipTexel reduced[16][16];

// The luminance that a CoC radius in `MipTexel::back` is times, for a color times `weight`.
float radius_luminance(float3 color, float weight)
{
    // Black keeps a radius too.
    return guide_luminance(color) + 1e-4 * weight;
}

// The texel of mip 0 whose `chain` is `c`.
MipTexel mip_zero(float4 c)
{
    bool front = c.a < -FOREGROUND_MIN;
    MipTexel m;
    m.open = front ? 0.0 : 1.0;
    m.weight = m.open * max(saturate(abs(c.a)), FOCUS_WEIGHT);
    float3 back = m.weight * c.rgb;
    m.back = float4(back, radius_luminance(back, m.weight) * c.a / root.max_radius);
    m.front = front ? float4(c.rgb, 1.0) : 0.0;
    m.front_radius = front ? -c.a : 0.0;
    return m;
}

// A coarser mip's texel over the 2x2 `c`.
MipTexel mip_texel(MipTexel c[4])
{
    MipTexel m;
    m.back = 0.25 * (c[0].back + c[1].back + c[2].back + c[3].back);
    m.weight = 0.25 * (c[0].weight + c[1].weight + c[2].weight + c[3].weight);
    m.open = 0.25 * (c[0].open + c[1].open + c[2].open + c[3].open);
    m.front = 0.25 * (c[0].front + c[1].front + c[2].front + c[3].front);
    m.front_radius = 0.25 * (c[0].front_radius + c[1].front_radius + c[2].front_radius + c[3].front_radius);
    return m;
}

// Writes mip `level` (1-4) at `texel`.
void store_mip(uint level, uint2 texel, MipTexel m)
{
    if (level >= root.mips || any(texel >= max(half_extent() >> level, 1)))
        return;
    switch (level)
    {
    case 1:
        root.chain1.store(texel, m.back);
        root.chain_weights1.store(texel, float2(m.weight, m.open));
        root.fronts1.store(texel, m.front);
        root.front_radii1.store(texel, m.front_radius);
        break;
    case 2:
        root.chain2.store(texel, m.back);
        root.chain_weights2.store(texel, float2(m.weight, m.open));
        root.fronts2.store(texel, m.front);
        root.front_radii2.store(texel, m.front_radius);
        break;
    case 3:
        root.chain3.store(texel, m.back);
        root.chain_weights3.store(texel, float2(m.weight, m.open));
        root.fronts3.store(texel, m.front);
        root.front_radii3.store(texel, m.front_radius);
        break;
    default:
        root.chain4.store(texel, m.back);
        root.chain_weights4.store(texel, float2(m.weight, m.open));
        root.fronts4.store(texel, m.front);
        root.front_radii4.store(texel, m.front_radius);
        break;
    }
}

// Mips 1-4 of 32x32 texels of mip 0 per group.
[shader("compute")]
[numthreads(16, 16, 1)]
void reduce(uint3 id: SV_DispatchThreadID, uint3 local: SV_GroupThreadID)
{
    if (all(id == 0))
    {
        uint sprites = min(root.scatter[0], root.max_sprites);
        root.scatter[1] = min(sprites, SPLAT_ROW);
        root.scatter[2] = (sprites + SPLAT_ROW - 1) / SPLAT_ROW;
        root.scatter[3] = 1;
    }
    Texture2D<float4> chain = root.chain.get<Texture2D<float4>>();
    int2 last = int2(half_extent()) - 1;
    MipTexel c[4];
    for (uint k = 0; k < 4; k++)
        c[k] = mip_zero(chain.Load(int3(min(2 * int2(id.xy) + int2(k & 1, k >> 1), last), 0)));
    MipTexel m = mip_texel(c);
    store_mip(1, id.xy, m);
    reduced[local.y][local.x] = m;
    for (uint level = 2; level <= 4; level++)
    {
        GroupMemoryBarrierWithGroupSync();
        uint step = 1u << (level - 1);
        bool writes = all(local.xy % step == 0);
        if (writes)
        {
            uint half_step = step >> 1;
            for (uint k = 0; k < 4; k++)
                c[k] = reduced[local.y + half_step * (k >> 1)][local.x + half_step * (k & 1)];
            m = mip_texel(c);
        }
        GroupMemoryBarrierWithGroupSync();
        if (!writes)
            continue;
        reduced[local.y][local.x] = m;
        store_mip(level, id.xy >> (level - 1), m);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void dilate(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.tiles_x || id.y >= root.tiles_y)
        return;
    Texture2D<float> tiles = root.tiles.get<Texture2D<float>>();
    int2 last = int2(root.tiles_x, root.tiles_y) - 1;
    float best = 0.0;
    // The filter of the mips goes half a ring past the blur.
    float grown = 1.0 + 0.5 / (float(root.rings) + 0.5);
    int reach = 1 + int(0.5 * root.max_radius * grown) / int(TILE);
    for (int dy = -reach; dy <= reach; dy++)
    {
        for (int dx = -reach; dx <= reach; dx++)
        {
            int2 t = int2(id.xy) + int2(dx, dy);
            if (any(t < 0) || any(t > last))
                continue;
            float r = tiles.Load(int3(t, 0));
            int ring = max(abs(dx), abs(dy));
            // A tile further out reaches this one only if its blur spans the gap.
            if (ring <= 1 || float((ring - 1) * int(TILE)) <= r * grown)
                best = max(best, r);
        }
    }
    root.dilated_store.store(id.xy, best);
}

// Marks the render pixels within a tile of a tile holding foreground with the reverse-Z depth
// at which the half-resolution CoC reaches -FOREGROUND_MIN: everything nearer is foreground.
[shader("compute")]
[numthreads(8, 8, 1)]
void mark(uint3 id: SV_DispatchThreadID)
{
    ViewConstants* view = root.view;
    if (any(id.xy >= view.extent))
        return;
    float2 at = (float2(id.xy) + 0.5) * float2(root.width, root.height) / float2(view.extent);
    int2 tile = int2(0.5 * at) / int(TILE);
    int2 last = int2(root.tiles_x, root.tiles_y) - 1;
    Texture2D<float> tiles = root.tiles.get<Texture2D<float>>();
    float radius = 0.0;
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
            radius = max(radius, tiles.Load(int3(clamp(tile + int2(dx, dy), int2(0), last), 0)));
    }
    LensState* l = root.lens;
    float start = (l.coc_scale + 2.0 * FOREGROUND_MIN) / l.coc_slope;
    root.mask_store.store(id.xy, radius > 0.0 ? start : 0.0);
}

struct Rings
{
    uint count;
    float spacing;
    float level;
}

// Rings covering `radius` half-resolution pixels. The samples of the last end at the radius, so
// that together they have the disc's area, and each reads the mip whose texels fit between the
// rings.
Rings rings_for(float radius)
{
    Rings r;
    r.count = radius < 0.5 ? 0 : clamp(uint(ceil(radius)), 1u, root.rings);
    r.spacing = r.count == 0 ? 1.0 : radius / (float(r.count) + 0.5);
    r.level = clamp(floor(log2(max(r.spacing, 1.0))), 0.0, float(root.mips - 1));
    return r;
}

// The UV of the point `o` from the center of half-resolution pixel `q`.
float2 half_uv(float2 q, float2 o)
{
    return (q + 0.5 + o) / float2(half_extent());
}

// The directions of a ring's samples, one after another around it.
struct RingWalk
{
    // Toward the sample, and the rotation to the next.
    float2 toward;
    float2 rotation;
    // The angle of `toward` and the step to the next, in turns.
    float angle;
    float step;

    [mutating]
    void next()
    {
        toward = float2(toward.x * rotation.x - toward.y * rotation.y, toward.x * rotation.y + toward.y * rotation.x);
        angle += step;
    }

    // The diaphragm's radius toward the point of the lens the sample is seen through, as
    // `lens_direction` turns it.
    float diaphragm(bool foreground)
    {
        return diaphragm_at(foreground ? -angle : 0.5 - angle);
    }
}

// Around ring `ring` of 8 samples per ring out, from `jitter` of a step in.
RingWalk ring_walk(uint ring, float jitter)
{
    RingWalk w;
    w.step = 1.0 / float(8 * ring);
    w.angle = jitter * w.step;
    w.toward = float2(cos(TWO_PI * w.angle), sin(TWO_PI * w.angle));
    w.rotation = float2(cos(TWO_PI * w.step), sin(TWO_PI * w.step));
    return w;
}

// What the foreground hides at `uv`: the accumulated background layer, and how far it is
// trusted over leaving the sample out.
float3 hidden(float2 uv, out float trust)
{
    trust = 0.0;
    if (root.holes.index == IMAGE_NONE)
        return 0.0;
    float4 h = root.holes.get<Texture2D<float4>>().SampleLevel(root.point.get(), uv, 0.0);
    trust = saturate(h.a / HOLE_TRUST);
    return h.rgb;
}

// What the gather source holds behind the foreground around a point.
struct BackSample
{
    float3 color;
    float coc;
    // As `chain_weights` holds them.
    float weight;
    float open;
}

BackSample back_sample(float2 uv, float level)
{
    BackSample b;
    if (level < 1.0)
    {
        float4 c = root.chain.get<Texture2D<float4>>().SampleLevel(root.point.get(), uv, 0.0);
        b.color = c.rgb;
        b.coc = c.a;
        b.open = c.a < -FOREGROUND_MIN ? 0.0 : 1.0;
        b.weight = b.open;
        return b;
    }
    float4 s = root.chain.get<Texture2D<float4>>().SampleLevel(root.linear.get(), uv, level);
    float2 w = root.chain_weights.get<Texture2D<float2>>().SampleLevel(root.linear.get(), uv, level - 1.0);
    b.weight = w.x;
    b.open = w.y;
    b.color = s.rgb / max(b.weight, 1e-6);
    b.coc = root.max_radius * s.a / max(radius_luminance(s.rgb, b.weight), 1e-9);
    return b;
}

// The background behind the pixel: rings from the outermost in, each nearer ring covering
// what the outer ones gathered by its coverage. The foreground is left out, or with ray hole
// filling replaced by what it hides, taken at the pixel's CoC.
float3 background(float2 q, float4 center, float jitter)
{
    float cc = center.a;
    Rings rings = rings_for(max(cc, 0.0));
    if (rings.count == 0)
        return center.rgb;
    // Read as the others, or something small and bright would show sharp in its own blur.
    BackSample middle = back_sample(half_uv(q, 0.0), rings.level);
    // Only what blurs as the pixel does, or far enough to be over it: a nearer surface in the mip's
    // texel can lie beside the pixel.
    float like = max(coc_likeness(middle.coc, cc), saturate(2.0 * middle.coc / rings.spacing - 1.0));
    middle.color = lerp(center.rgb, middle.color, like);
    middle.coc = lerp(cc, middle.coc, like);
    middle.weight = lerp(1.0, middle.weight, like);
    middle.open = lerp(1.0, middle.open, like);
    float3 color = 0.0;
    float total = 0.0;
    float coc = 0.0;
    for (uint ring = rings.count + 1; ring > 0; ring--)
    {
        uint k = ring - 1;
        uint n = k == 0 ? 1 : 8 * k;
        float3 sum = 0.0;
        float weights = 0.0;
        float cocs = 0.0;
        float distance = float(k) * rings.spacing;
        RingWalk walk = ring_walk(max(k, 1u), jitter);
        for (uint j = 0; j < n; j++, walk.next())
        {
            float2 uv = half_uv(q, distance * walk.toward);
            BackSample s = middle;
            if (k != 0)
                s = back_sample(uv, rings.level);
            if (root.holes.index != IMAGE_NONE && s.open < 1.0)
            {
                float trust;
                float3 h = hidden(uv, trust);
                trust *= 1.0 - s.open;
                float by_hidden = trust / max(s.weight + trust, 1e-6);
                s.color = lerp(s.color, h, by_hidden);
                s.coc = lerp(s.coc, cc, by_hidden);
                s.weight += trust;
            }
            if (s.weight <= 0.0)
                continue;
            // Behind the pixel's surface a sample shows only within the pixel's own blur.
            float c = coverage(min(s.coc, cc) * walk.diaphragm(false), distance, rings.spacing);
            float w = s.weight * c * spread_weight(max(s.coc, 0.0), rings.spacing);
            sum += w * s.color;
            weights += w;
            cocs += w * s.coc;
        }
        if (weights <= 0.0)
            continue;
        float3 ring_color = sum / weights;
        float ring_coc = cocs / weights;
        if (total <= 0.0)
        {
            color = ring_color;
            coc = ring_coc;
        }
        else
        {
            float3 merged = (color * total + sum) / (total + weights);
            // A nearer ring hides what lies behind it over its share of the aperture.
            float3 over = lerp(color, ring_color, saturate(weights));
            float occludes = saturate((coc - ring_coc) / max(rings.spacing, 1.0));
            color = lerp(merged, over, occludes);
            coc = (coc * total + cocs) / (total + weights);
        }
        total += weights;
    }
    return total > 0.0 ? color : center.rgb;
}

// What lies behind a foreground pixel, guessed from the background around it: what of it blurs over
// the pixel or, where hardly anything does, as beside a surface in focus, what is nearest.
float3 surrounding_fill(float2 q, float4 center, float jitter)
{
    Rings rings = rings_for(-center.a);
    float3 sum = 0.0;
    float weights = 0.0;
    for (uint k = 1; k <= rings.count; k++)
    {
        float distance = float(k) * rings.spacing;
        RingWalk walk = ring_walk(k, jitter);
        for (uint j = 0; j < 8 * k; j++, walk.next())
        {
            BackSample s = back_sample(half_uv(q, distance * walk.toward), rings.level);
            float blurs = coverage(s.coc * walk.diaphragm(false), distance, rings.spacing) * spread_weight(max(s.coc, 0.0), rings.spacing);
            float w = s.weight * blurs + s.open * 1e-3 / float(k * k);
            sum += w * s.color;
            weights += w;
        }
    }
    return weights > 0.0 ? sum / weights : center.rgb;
}

// The foreground around the point at `uv`: its color times the share it covers there, that share,
// and its mean CoC radius.
float4 front_sample(float2 uv, float level, out float radius)
{
    if (level < 1.0)
    {
        MipTexel m = mip_zero(root.chain.get<Texture2D<float4>>().SampleLevel(root.point.get(), uv, 0.0));
        radius = m.front_radius;
        return m.front;
    }
    float4 s = root.fronts.get<Texture2D<float4>>().SampleLevel(root.linear.get(), uv, level - 1.0);
    radius = s.a > 0.0 ? root.front_radii.get<Texture2D<float>>().SampleLevel(root.linear.get(), uv, level - 1.0) / s.a : 0.0;
    return s;
}

// The foreground layer, premultiplied, alpha its coverage of the pixel.
float4 foreground(float2 q, float radius, float jitter)
{
    if (radius < FOREGROUND_MIN)
        return 0.0;
    Rings rings = rings_for(radius);
    float r;
    float4 sum = front_sample(half_uv(q, 0.0), rings.level, r);
    sum *= spread_weight(r, rings.spacing);
    // What blurs less than the mip's texel is wide would show softer than it is.
    float coarse = saturate(2.0 * r / rings.spacing - 0.5);
    if (rings.level >= 1.0 && coarse < 1.0)
    {
        float4 fine = front_sample(half_uv(q, 0.0), 0.0, r);
        sum = lerp(spread_weight(r, rings.spacing) * fine, sum, coarse);
    }
    for (uint k = 1; k <= rings.count; k++)
    {
        float distance = float(k) * rings.spacing;
        RingWalk walk = ring_walk(k, jitter);
        for (uint j = 0; j < 8 * k; j++, walk.next())
        {
            float4 s = front_sample(half_uv(q, distance * walk.toward), rings.level, r);
            if (s.a <= 0.0)
                continue;
            float c = saturate((r * walk.diaphragm(true) - distance) / rings.spacing + 0.5);
            sum += c * spread_weight(r, rings.spacing) * s;
        }
    }
    return sum / max(sum.a, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gather(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= half_extent()))
        return;
    int2 q = int2(id.xy);
    float4 center = root.chain.get<Texture2D<float4>>().Load(int3(q, 0));
    float jitter = interleaved_gradient_noise(float2(q));
    float3 back;
    if (center.a < -FOREGROUND_MIN)
    {
        float trust;
        back = hidden((float2(q) + 0.5) / float2(half_extent()), trust);
        if (trust < 1.0)
            back = lerp(surrounding_fill(float2(q), center, jitter), back, trust);
    }
    else
        back = background(float2(q), center, jitter);
    float radius = root.dilated.get<Texture2D<float>>().Load(int3(q / int(TILE), 0));
    root.layer_store.store(q, float4(back, center.a));
    root.history_store.store(q, foreground(float2(q), radius, jitter));
}

// One highlight sprite per group: its energy spread over its disc in the layer it belongs to.
[shader("compute")]
[numthreads(SPLAT_GROUP, 1, 1)]
void splat(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID)
{
    uint index = group.y * SPLAT_ROW + group.x;
    if (index >= min(root.scatter[0], root.max_sprites))
        return;
    Sprite s = root.sprites[index];
    bool front = s.coc < -FOREGROUND_MIN;
    float disc = abs(s.coc);
    int reach = int(ceil(disc + 0.5)) - 1;
    uint side = uint(2 * reach + 1);
    float3 energy = s.color / (PI * disc * disc * root.lens.area);
    Texture2D<float4> stable = root.stable.get<Texture2D<float4>>();
    for (uint i = local.x; i < side * side; i += SPLAT_GROUP)
    {
        int2 o = int2(i % side, i / side) - reach;
        int2 q = s.pixel + o;
        if (any(q < 0) || any(q >= int2(half_extent())))
            continue;
        float radius = disc;
        if (!front)
        {
            float receiver = stable.Load(int3(q, 0)).a;
            // A surface nearer than the highlight hides it beyond its own blur; the foreground
            // layer covers the rest.
            if (receiver >= -FOREGROUND_MIN)
                radius = min(radius, max(receiver, 0.0));
        }
        float2 d = float2(o);
        float distance = length(d);
        if (coverage(radius, distance, 1.0) <= 0.0)
            continue;
        float c = coverage(radius * diaphragm(lens_direction(-d, front)), distance, 1.0);
        float* at = splats_at(q, front);
        atomic_add_f32(at, c * energy.r);
        atomic_add_f32(at + 1, c * energy.g);
        atomic_add_f32(at + 2, c * energy.b);
    }
}

// The sprites' light on half-resolution pixel `q` in one layer, taken out of `splats`.
float3 take_splats(int2 q, bool front)
{
    if (root.scatter[0] == 0)
        return 0.0;
    float* at = splats_at(q, front);
    float3 light = float3(at[0], at[1], at[2]);
    if (any(light != 0.0))
    {
        at[0] = 0.0;
        at[1] = 0.0;
        at[2] = 0.0;
    }
    return light;
}

void sort2(inout float4 a, inout float4 b)
{
    float4 lo = min(a, b);
    b = max(a, b);
    a = lo;
}

// The texel of the median's window `o` from `q`; `center`, the one at `q`, stands in for one
// whose `a` is more than `tolerance` from it.
float4 median_tap(Texture2D<float4> t, int2 q, int2 o, float4 center, float tolerance)
{
    float4 v = t.Load(int3(clamp(q + o, int2(0), int2(half_extent()) - 1), 0));
    return abs(v.a - center.a) > tolerance ? center : v;
}

float4 median3x3(Texture2D<float4> t, int2 q, float4 center, float tolerance)
{
    float4 v0 = median_tap(t, q, int2(-1, -1), center, tolerance);
    float4 v1 = median_tap(t, q, int2(0, -1), center, tolerance);
    float4 v2 = median_tap(t, q, int2(1, -1), center, tolerance);
    float4 v3 = median_tap(t, q, int2(-1, 0), center, tolerance);
    float4 v4 = center;
    float4 v5 = median_tap(t, q, int2(1, 0), center, tolerance);
    float4 v6 = median_tap(t, q, int2(-1, 1), center, tolerance);
    float4 v7 = median_tap(t, q, int2(0, 1), center, tolerance);
    float4 v8 = median_tap(t, q, int2(1, 1), center, tolerance);
    // Paeth's median-of-nine network, per channel.
    sort2(v1, v2); sort2(v4, v5); sort2(v7, v8);
    sort2(v0, v1); sort2(v3, v4); sort2(v6, v7);
    sort2(v1, v2); sort2(v4, v5); sort2(v7, v8);
    sort2(v0, v3); sort2(v5, v8); sort2(v4, v7);
    sort2(v3, v6); sort2(v1, v4); sort2(v2, v5);
    sort2(v4, v7); sort2(v4, v2); sort2(v6, v4);
    sort2(v4, v2);
    return v4;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void median_background(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= half_extent()))
        return;
    Texture2D<float4> layer = root.layer.get<Texture2D<float4>>();
    float4 center = layer.Load(int3(id.xy, 0));
    // Within one surface, by the CoC radius.
    float4 m = one_frame() ? center : median3x3(layer, int2(id.xy), center, max(1.0, 0.25 * abs(center.a)));
    m.rgb += take_splats(int2(id.xy), false);
    root.chain0.store(id.xy, m);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void median_foreground(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= half_extent()))
        return;
    Texture2D<float4> front = root.history.get<Texture2D<float4>>();
    float4 center = front.Load(int3(id.xy, 0));
    // Across the layer's coverage, which `a` holds.
    float4 m = one_frame() ? center : median3x3(front, int2(id.xy), center, 1.0);
    m.rgb += take_splats(int2(id.xy), true);
    root.layer_store.store(id.xy, m);
}

// A full-resolution gather's sum and weights.
struct Gathered
{
    float3 sum;
    float weights;

    // Adds pixel `at`, whose center or a point in it lies `distance` from a pixel of CoC radius
    // `cc`, one of samples `spacing` apart.
    [mutating]
    void add(int2 at, float distance, float cc, float spacing)
    {
        at = clamp(at, int2(0), int2(root.width, root.height) - 1);
        Defocused d = defocused_at(at);
        float cs = d.coc;
        float3 color = root.source.get<Texture2D<float4>>().Load(int3(at, 0)).rgb;
        if (cs < -2.0 * FOREGROUND_MIN)
        {
            // The foreground layer covers this sample; what it hides shows here.
            float trust;
            float3 h = hidden((float2(at) + 0.5) / float2(root.width, root.height), trust);
            color = lerp(color, h, trust);
            cs = lerp(cs, cc, trust);
        }
        // Ordered by signed CoC: a sample behind the pixel shows within the pixel's blur.
        float r = cs > cc ? min(abs(cs), abs(cc)) : abs(cs);
        float w = d.share * coverage(r, distance, spacing) * spread_weight(abs(cs), spacing);
        sum += w * color;
        weights += w;
    }
}

// The ring spacing whose samples each stand for one pixel's area.
static const float PIXEL_SPACING = 1.12838;

// A full-resolution gather of radius 0.5 to SLIGHT_HIGH, for blur too small for half
// resolution.
float3 slight(int2 p, float3 center, float cc)
{
    float radius = abs(cc);
    // A disc that ends within the 3x3 takes each pixel once. Past it, the samples of the second ring
    // end at the radius, as those of `rings_for` do.
    bool within = radius + 0.5 * PIXEL_SPACING < 2.0;
    float spacing = within ? PIXEL_SPACING : radius / 2.5;
    Gathered g;
    g.weights = spread_weight(radius, spacing);
    g.sum = center * g.weights;
    if (within)
    {
        for (uint k = 0; k < 9; k++)
        {
            int2 o = int2(k % 3, k / 3) - 1;
            if (k != 4)
                g.add(p + o, length(float2(o)), cc, spacing);
        }
        return g.sum / g.weights;
    }
    float jitter = interleaved_gradient_noise(float2(p));
    for (uint k = 1; k <= 2; k++)
    {
        float distance = float(k) * spacing;
        RingWalk walk = ring_walk(k, jitter);
        for (uint j = 0; j < 8 * k; j++, walk.next())
            g.add(int2(floor(float2(p) + 0.5 + distance * walk.toward)), distance, cc, spacing);
    }
    return g.sum / g.weights;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void composite(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    int2 p = int2(id.xy);
    Texture2D<float4> source = root.source.get<Texture2D<float4>>();
    float4 src = source.Load(int3(p, 0));
    Defocused d = defocused_at(p);
    float cc = d.coc;
    // What the part in focus adds to the pixel: the source less the rest, whose color is that of
    // the pixels around that hold only it.
    float3 focused = 0.0;
    if (d.share < 0.99)
    {
        int2 last_pixel = int2(root.width, root.height) - 1;
        float3 lo = src.rgb;
        float3 hi = src.rgb;
        float3 pure_lo = 1e30;
        float3 pure_hi = 0.0;
        // Behind the focal plane, then in front.
        float3 sums[2] = { float3(0.0), float3(0.0) };
        float cocs[2] = { 0.0, 0.0 };
        float weights[2] = { 0.0, 0.0 };
        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int2 q = clamp(p + int2(dx, dy), int2(0), last_pixel);
                float3 c = source.Load(int3(q, 0)).rgb;
                Defocused n = defocused_at(q);
                float s2 = n.share * n.share;
                float w = fullness(n.coc) * s2 * s2 * s2 * s2 * exp(-0.5 * float(dx * dx + dy * dy));
                uint side = n.coc < 0.0 ? 1 : 0;
                sums[side] += w * c;
                cocs[side] += w * n.coc;
                weights[side] += w;
                lo = min(lo, c);
                hi = max(hi, c);
                if (n.share >= SHARE_PURE && fullness(n.coc) > 0.0)
                {
                    pure_lo = min(pure_lo, c);
                    pure_hi = max(pure_hi, c);
                }
            }
        }
        uint side = weights[1] > weights[0] ? 1 : 0;
        if (weights[side] > 0.0)
        {
            float3 rest = sums[side] / weights[side];
            float in_focus = 1.0 - d.share;
            focused = in_focus * clamp((src.rgb - d.share * rest) / in_focus, lo, hi);
            // A thin wire's own color can lie outside the pixels'. What no color among the rest's
            // accounts for is the wire's.
            if (any(pure_lo > pure_hi))
            {
                pure_lo = rest;
                pure_hi = rest;
            }
            focused = clamp(focused, max(src.rgb - d.share * pure_hi, 0.0), max(src.rgb - d.share * pure_lo, 0.0));
            cc = cocs[side] / weights[side];
        }
        else
            focused = (1.0 - d.share) * src.rgb;
    }
    else
        d.share = 1.0;
    float radius = abs(cc);
    float2 h = (float2(p) + 0.5) * 0.5;
    int2 last = int2(half_extent()) - 1;

    float full = fullness(cc);
    float3 back = 0.0;
    if (full > 0.0)
    {
        // Bilinear taps of the background layer, weighed by CoC likeness to the pixel.
        Texture2D<float4> back_layer = root.chain.get<Texture2D<float4>>();
        float2 t = h - 0.5;
        int2 base = int2(floor(t));
        float2 f = t - float2(base);
        float weights = 0.0;
        float3 plain = 0.0;
        for (uint k = 0; k < 4; k++)
        {
            int2 o = int2(k & 1, k >> 1);
            float4 s = back_layer.Load(int3(clamp(base + o, int2(0), last), 0));
            float bilinear = (o.x != 0 ? f.x : 1.0 - f.x) * (o.y != 0 ? f.y : 1.0 - f.y);
            float like = coc_likeness(s.a, 0.5 * cc);
            back += bilinear * like * s.rgb;
            weights += bilinear * like;
            plain += bilinear * s.rgb;
        }
        back = weights > 1e-4 ? back / weights : plain;
    }
    // The foreground layer is premultiplied, so its bilinear taps blend coverage correctly.
    float4 front = root.layer.get<Texture2D<float4>>().SampleLevel(root.linear.get(), h / float2(half_extent()), 0.0);

    float3 near = src.rgb;
    if (full < 1.0 && radius > 0.5)
    {
        near = slight(p, src.rgb, cc);
        if (!one_frame())
        {
            // Held inside the stable half-resolution neighborhood, so the full-resolution gather
            // cannot flicker where the half-resolution one does not.
            Texture2D<float4> stable = root.stable.get<Texture2D<float4>>();
            int2 hq = clamp(int2(h), int2(0), last);
            float3 lo = 1e30;
            float3 hi = -1e30;
            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    float3 n = stable.Load(int3(clamp(hq + int2(dx, dy), int2(0), last), 0)).rgb;
                    lo = min(lo, n);
                    hi = max(hi, n);
                }
            }
            near = lerp(near, clamp(near, lo, hi), saturate(radius - 0.5));
        }
    }
    float3 backdrop = focused + d.share * lerp(near, back, full);
    float3 c = front.rgb + (1.0 - front.a) * backdrop;
    root.target.store(p, float4(c, src.a));
    if (root.guide.index != IMAGE_NONE)
        root.guide.store(p, guide_luminance(c) - guide_luminance(src.rgb));
}
