// Moving test scenes for motion blur, point-sampled at pixel centers unless `grid` asks for more:
// a spinning wheel over a static checkerboard, a camera pan past a near box with parallax, its
// textures fine or coarse, and translucent particles crossing a static checkerboard. `frame`
// writes the radiance, reverse-Z depth and motion (previous minus current UV, one frame back) at
// `time`, and the particles as the front layer over the surface;
// `reference` writes the radiance averaged over `subframes` times spread across the open
// shutter, centered on time 0.
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.abi;
import orr_shaders.turn;
import orr_scene.gbuffer;

static const uint WHEEL = 0;
static const uint PAN = 1;
// The pan with its textures seven times coarser: the box stripes repeat beyond two steps,
// so its motion is unambiguous, and they stay well above the pixel pitch through a lens.
static const uint COARSE_PAN = 2;
static const uint PARTICLES = 3;
// A spoked wheel in perspective under a still arch, over a ground that shows through it.
static const uint SPOKES = 4;

static const float FAR = 0.001;
static const float NEAR = 0.05;

struct Root
{
    float* reference;
    uint* turning;
    WImage2D<float4> radiance;
    WImage2D<float> depth;
    WImage2D<float2> motion;
    // NONE: `frame` writes neither this nor `turning`.
    WImage2D<uint4> turns;
    // NONE: `frame` writes no front layer.
    WImage2D<float> overlay_depth;
    WImage2D<float2> overlay_motion;
    WImage2D<float> overlay_weight;
    uint width;
    uint height;
    uint scene;
    uint subframes;
    float shutter;
    // Scales the motion written, not the scene.
    float motion_scale;
    // Frames, for `frame`.
    float time;
    // Pixels per unit of slope: the view's projection.
    float focal;
    // `frame` averages the color over this many points across and down each pixel, which moves
    // edges by fractions of a pixel. 1 samples the center.
    uint grid;
    // SPOKES, in view space, per frame: the wheel's axis times its turn and in w the pixels the ground
    // moves by, its axle, and what that moves by.
    float4 rate;
    float4 axle;
    float4 drift;
    // SPOKES: where the camera looks, pixels from the image's middle, and in zw what that moves by.
    float4 center;
}
ORR_ROOT(Root);

// Radians per frame.
static const float WHEEL_SPEED = 0.45;
// Pixels per frame.
static const float BACKGROUND_SPEED = 8.0;
static const float BOX_SPEED = 36.0;
static const float PARTICLE_SPEED = 36.0;
static const float PARTICLE_SPACING = 48.0;
static const float PARTICLE_RADIUS = 11.0;
static const float PARTICLE_OPACITY = 0.95;

struct Sample
{
    float3 color;
    float depth;
    // Screen position one frame earlier.
    float2 previous;
    uint4 turn;
}

float3 checker(float2 x)
{
    int2 c = int2(floor(x / 16.0));
    return ((c.x + c.y) & 1) != 0 ? float3(0.7, 0.68, 0.62) : float3(0.25, 0.27, 0.3);
}

Sample wheel(float2 x, float t)
{
    float2 c = 0.5 * float2(root.width, root.height);
    float r = 0.4 * float(root.height);
    float2 q = x - c;
    Sample s;
    s.turn = 0;
    if (length(q) >= r)
    {
        s.color = checker(x);
        s.depth = FAR;
        s.previous = x;
        return s;
    }
    float a = atan2(q.y, q.x) - WHEEL_SPEED * t;
    float spoke = frac(a * 8.0 / (2.0 * PI));
    s.color = spoke < 0.25 ? float3(0.95, 0.6, 0.15) : float3(0.08, 0.12, 0.3);
    if (length(q) < 0.15 * r)
        s.color = float3(0.5);
    s.depth = NEAR;
    float sn = sin(-WHEEL_SPEED);
    float cs = cos(-WHEEL_SPEED);
    s.previous = c + float2(cs * q.x - sn * q.y, sn * q.x + cs * q.y);
    return s;
}

Sample pan(float2 x, float t, float coarse)
{
    float w = float(root.width);
    float h = float(root.height);
    Sample s;
    s.turn = 0;
    float box = x.x - 0.5 * w + BOX_SPEED * t;
    if (abs(box) < 0.2 * w && abs(x.y - 0.5 * h) < 0.25 * h)
    {
        int stripe = int(floor(box / (6.0 * coarse)));
        s.color = (stripe & 1) != 0 ? float3(0.9, 0.2, 0.15) : float3(0.15, 0.8, 0.3);
        s.depth = NEAR;
        s.previous = x + float2(BOX_SPEED, 0.0);
        return s;
    }
    s.color = checker((x + float2(BACKGROUND_SPEED * t, 0.0)) / coarse);
    s.depth = FAR;
    s.previous = x + float2(BACKGROUND_SPEED, 0.0);
    return s;
}

static const float WHEEL_RADIUS = 0.312;

float2 center_at(float t)
{
    return 0.5 * float2(root.width, root.height) + root.center.xy + root.center.zw * t;
}

float2 screen_of(float3 x, float t)
{
    return center_at(t) + float2(x.x, -x.y) / -x.z * root.focal;
}

// The wheel: a tire with a light mark, a rim and five spokes. False in its gaps.
bool wheel_color(float2 q, out float3 color)
{
    color = 0.0;
    float r = length(q) / WHEEL_RADIUS;
    if (r > 1.0)
        return false;
    float a = frac(atan2(q.y, q.x) / TWO_PI);
    if (r > 0.72)
    {
        color = a < 0.04 && r < 0.92 ? float3(0.8) : float3(0.02);
        return true;
    }
    color = float3(0.75, 0.77, 0.8);
    float across = abs(frac(5.0 * a) - 0.5) * r;
    return r > 0.64 || r < 0.16 || across < 0.07;
}

Sample spokes(float2 x, float t)
{
    Sample s;
    float3 ray = float3((x - center_at(t)) / root.focal * float2(1.0, -1.0), -1.0);
    s.turn = 0;
    // The arch, in front of the tire's top.
    float3 arch = ray * 2.8 - float3(0.0, 0.0, -2.8);
    float2 from_axle = arch.xy - root.axle.xy * (2.8 / -root.axle.z);
    float around = length(from_axle);
    if (from_axle.y > 0.05 && around > 0.27 && around < 0.36)
    {
        s.color = float3(0.6, 0.05, 0.04);
        s.depth = 0.1 / 2.8;
        s.previous = x - root.center.zw;
        return s;
    }
    float3 n = normalize(root.rate.xyz);
    float3 center = root.axle.xyz + root.drift.xyz * t;
    float3 at = ray * (dot(n, center) / dot(n, ray));
    float3 arm = at - center;
    float3 u, v;
    orthonormal_basis(n, u, v);
    float3 local = turned_by(arm, root.rate.xyz, -t);
    if (wheel_color(float2(dot(local, u), dot(local, v)), s.color))
    {
        s.depth = 0.1 / -at.z;
        Turn turn = turn_about_pivot(arm, root.drift.xyz, root.rate.xyz);
        s.previous = screen_of(at + turn_offset(turn, -1.0), t - 1.0);
        turn.arm /= -at.z;
        turn.drift /= -at.z;
        s.turn = pack_turn(turn);
        return s;
    }
    float2 back = float2(root.rate.w, 0.0) - root.center.zw;
    s.color = checker(x + back * t);
    s.depth = FAR;
    s.previous = x + back;
    return s;
}

// The particle coverage at `x` at time `t`: soft discs on a grid moving along +x.
float particle(float2 x, float t)
{
    float2 p = float2(x.x - PARTICLE_SPEED * t, x.y);
    float2 cell = frac(p / PARTICLE_SPACING) - 0.5;
    float d = length(cell) * PARTICLE_SPACING / PARTICLE_RADIUS;
    return PARTICLE_OPACITY * saturate(4.0 * (1.0 - d));
}

Sample scene(float2 x, float t)
{
    if (root.scene == WHEEL)
        return wheel(x, t);
    if (root.scene == SPOKES)
        return spokes(x, t);
    if (root.scene == PARTICLES)
    {
        float a = particle(x, t);
        Sample s;
        s.turn = 0;
        float3 ground = lerp(float3(0.3, 0.32, 0.35), checker(x), 0.15);
        s.color = lerp(ground, float3(0.95, 0.75, 0.3), a);
        s.depth = FAR;
        s.previous = x;
        return s;
    }
    return pan(x, t, root.scene == COARSE_PAN ? 7.0 : 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void frame(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    float2 x = float2(id.xy) + 0.5;
    Sample s = scene(x, root.time);
    float2 extent = float2(root.width, root.height);
    float3 color = 0.0;
    for (uint i = 0; i < root.grid * root.grid; i++)
    {
        float2 at = (float2(i % root.grid, i / root.grid) + 0.5) / float(root.grid);
        color += scene(float2(id.xy) + at, root.time).color;
    }
    root.radiance.store(id.xy, float4(color / float(root.grid * root.grid), 1.0));
    root.depth.store(id.xy, s.depth);
    root.motion.store(id.xy, root.motion_scale * (s.previous - x) / extent);
    if (root.turns.index != IMAGE_NONE)
    {
        root.turns.store(id.xy, s.turn);
        if (turns(s.turn))
            mark_turn(root.turning, root.width, id.xy);
        else
            drop_turn(root.turning, root.width, id.xy);
    }
    if (root.overlay_weight.index == IMAGE_NONE)
        return;
    float a = root.scene == PARTICLES ? particle(x, root.time) : 0.0;
    bool front = a > 0.1;
    root.overlay_depth.store(id.xy, front ? NEAR : 0.0);
    root.overlay_motion.store(id.xy, front ? root.motion_scale * float2(-PARTICLE_SPEED, 0.0) / extent : 0.0);
    root.overlay_weight.store(id.xy, front ? a : 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void reference(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    float2 x = float2(id.xy) + 0.5;
    float3 sum = 0.0;
    for (uint i = 0; i < root.subframes; i++)
    {
        float t = root.shutter * ((float(i) + 0.5) / float(root.subframes) - 0.5);
        sum += scene(x, t).color;
    }
    float3 c = sum / float(root.subframes);
    float* out = root.reference + 4 * (id.y * root.width + id.x);
    out[0] = c.x;
    out[1] = c.y;
    out[2] = c.z;
    out[3] = 1.0;
}
