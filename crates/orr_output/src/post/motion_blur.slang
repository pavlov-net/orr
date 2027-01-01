// Motion blur: Jimenez's reconstruction filter with Guertin's relative depth compare and
// second sampling direction. Per-pixel blur is the half vector of the pixel's screen motion
// over the open shutter, centered on the pixel. `tile_rows` and `tile_max` take the largest half
// vector per TILE x TILE tile, `neighbors` the largest that can reach each tile and the spread of
// directions around it, and `gather` blurs `source` into `target`.
//
// Where a pixel's path bends (`turns`), no straight vector holds for its tile. `tile_max` keeps the
// tile's turning pixel of the longest path instead, `sweep` marks the tiles that path crosses with
// it, and in marked tiles `gather` looks, at moments spread over the open shutter, for the nearest
// surface that is at the pixel then: that of the turning body, the tile's longest straight motion
// or the pixel's own, each followed back along its path to where the image shows it.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.turn;
import orr_scene.gbuffer;
import orr_scene.view;
import orr_output.overlay_front;

static const uint TILE = 20;
// Relative depth difference over which a sample goes from behind to in front.
static const float SOFT_DEPTH = 0.05;
// Above this spread of directions in a tile's neighborhood, half the samples follow the
// pixel's own motion.
static const float SECOND_DIRECTION_VARIANCE = 0.3;
// `swept` holds the reach of a turning pixel's path, in pixels, above its tile's index.
static const uint SWEPT_TILE_BITS = 20;
static const uint SWEPT_MAX_REACH = (1 << (32 - SWEPT_TILE_BITS)) - 1;
// Tiles `sweep` marks along a path at most: past them, the marks part.
static const uint SWEEP_STEPS = 256;
// Pixels between a turning path's samples, which are up to this many times as many as a straight one's.
static const float TURN_SPACING = 4.0;
static const uint TURN_DENSITY = 2;
// How far off a turning body's arm to a point a pixel's own arm may be and the pixel still be the body's,
// as a share of it: what lies nearer or farther by a tenth has an arm in view depths off by as much.
static const float ARM_SHARE = 0.1;
// The least cosine between a turning body's axis and the view ray for which the body is followed in
// its plane of turning; below it, at one depth.
static const float PLANE_COSINE = 0.2;

struct Root
{
    // The render extent and jitter.
    ViewConstants* view;
    TextureIndex rr_depth;
    TextureIndex rr_motion;
    // Lighting's front layer; NONE without one.
    TextureIndex overlay_depth;
    TextureIndex overlay_motion;
    TextureIndex overlay_weight;
    // `GBufferGpu.turns` and `turning`; NONE and null without.
    TextureIndex turns;
    uint* turning;
    TextureIndex source;
    WImage2D<float4> target;
    // Largest half vector per tile and output row: (tiles x, height).
    TextureIndex tile_rows;
    WImage2D<float2> tile_rows_store;
    // Largest half vector per tile.
    TextureIndex tiles;
    WImage2D<float2> tiles_store;
    // Per tile: the largest half vector that reaches it, and the neighborhood's variance.
    TextureIndex neighbors;
    WImage2D<float4> neighbors_store;
    // Per tile and output row: the turning pixel of the longest path, x | y << 16, and its reach
    // in pixels plus 1, a float; 0 for none.
    TextureIndex turn_rows;
    WImage2D<uint2> turn_rows_store;
    // The same per tile.
    uint2* turn_tiles;
    // Per tile: the longest path that crosses it, SWEPT_*, and 0 for none.
    uint* swept;
    uint width;
    uint height;
    uint tiles_x;
    uint tiles_y;
    // Tiles searched each way for a half vector that reaches a tile.
    int reach;
    // Shutter over the presented-frame interval, times one half.
    float scale;
    // Pixels.
    float max_radius;
    uint pairs;
}
ORR_ROOT(Root);

// The render pixel whose jittered sample is nearest the center of output pixel `p`.
int2 render_pixel(int2 p)
{
    ViewConstants* view = root.view;
    float2 at = (float2(p) + 0.5) * float2(view.extent) / float2(root.width, root.height);
    return clamp(int2(floor(at + view.jitter)), int2(0), int2(view.extent) - 1);
}

// Output pixel `p`'s half vector in pixels, at most `max_radius` long.
float2 half_vector(int2 p)
{
    float2 motion = blended_motion(root.rr_motion, root.overlay_motion, root.overlay_weight, render_pixel(p));
    float2 v = -motion * float2(root.width, root.height) * root.scale;
    float l = length(v);
    return l > root.max_radius ? v * (root.max_radius / l) : v;
}

// Whether any pixel turns.
bool any_turns()
{
    return root.turns.index != IMAGE_NONE && root.turning[0] != 0;
}

// The packed turn of output pixel `p`, in a view that has `turns`; 0 where its path is straight.
uint4 packed_turn(int2 p)
{
    int2 r = render_pixel(p);
    if (!holds_turn(root.turning, root.view.extent.x, uint2(r)))
        return uint4(0);
    return root.turns.get<Texture2D<uint4>>().Load(int3(r, 0));
}

// Between output pixels and view space.
struct Lens
{
    float2 center;    // pixels
    float2 per_slope; // pixels per unit of view-space slope
    float2 zoom;      // what the image scales by per frame
    float2 shift;     // what `center` moves by per frame, view-space slope now

    __init()
    {
        ViewConstants* view = root.view;
        float4x4 now = view.clip_from_view;
        float4x4 before = view.prev_clip_from_view;
        float2 scale = float2(now[0][0], now[1][1]);
        float2 middle = float2(now[0][2], now[1][2]);
        float2 half_size = 0.5 * float2(root.width, root.height);
        center = half_size * (1.0 - middle);
        per_slope = half_size * scale;
        zoom = 1.0 - float2(before[0][0], before[1][1]) / scale;
        shift = (float2(before[0][2], before[1][2]) - middle) / scale;
    }

    // The view-space point at depth 1 seen at output position `x`, pixels, now.
    float3 seen(float2 x)
    {
        return float3((x - center) / per_slope, -1.0);
    }

    // The output position, pixels, of the view-space point `x` at `time`.
    float2 screen(float3 x, float time)
    {
        return center + (x.xy / max(-x.z, 1e-6) * (1.0 + zoom * time) + shift * time) * per_slope;
    }

    // The view-space point as deep as `x` that is seen at `time` where `x` is now.
    float3 seen_at(float3 x, float time)
    {
        return float3((x.xy + x.z * shift * time) / (1.0 + zoom * time), x.z);
    }
}

// How far output pixel `p`'s path takes it over the open shutter at most, pixels, turning by `t`.
float turn_reach(Lens lens, float2 p, Turn t)
{
    float3 x = lens.seen(p);
    // Past a half turn it comes back.
    float furthest = min(root.scale, PI / length(t.rate));
    float reach = max(distance(lens.screen(x + turn_offset(t, furthest), furthest), p),
                      distance(lens.screen(x + turn_offset(t, -furthest), -furthest), p));
    return reach + length((t.drift.xy + lens.shift) * lens.per_slope) * (root.scale - furthest);
}

// The larger, the nearer.
float depth_at(int2 p)
{
    return blended_depth(root.rr_depth, root.overlay_depth, root.overlay_weight, render_pixel(p));
}

// Proportional to view distance; finite at infinity.
float distance_at(int2 p)
{
    return 1.0 / max(depth_at(p), 1e-12);
}

float2 longer(float2 a, float2 b)
{
    return dot(b, b) > dot(a, a) ? b : a;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void tile_rows(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.tiles_x || id.y >= root.height)
        return;
    int x0 = int(id.x * TILE);
    int x1 = min(x0 + int(TILE), int(root.width));
    Lens lens = Lens();
    bool turning = any_turns();
    float2 best = 0.0;
    uint2 turn = 0;
    for (int x = x0; x < x1; x++)
    {
        int2 p = int2(x, id.y);
        uint4 packed = turning ? packed_turn(p) : uint4(0);
        if (turns(packed))
        {
            float reach = 1.0 + turn_reach(lens, float2(p) + 0.5, unpack_turn(packed));
            if (reach > asfloat(turn.y))
                turn = uint2(uint(p.x) | (uint(p.y) << 16), asuint(reach));
        }
        else
        {
            best = longer(best, half_vector(p));
        }
    }
    root.tile_rows_store.store(id.xy, best);
    if (turning)
        root.turn_rows_store.store(id.xy, turn);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void tile_max(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.tiles_x || id.y >= root.tiles_y)
        return;
    int y0 = int(id.y * TILE);
    int y1 = min(y0 + int(TILE), int(root.height));
    Texture2D<float2> rows = root.tile_rows.get<Texture2D<float2>>();
    float2 best = 0.0;
    for (int y = y0; y < y1; y++)
        best = longer(best, rows.Load(int3(id.x, y, 0)));
    root.tiles_store.store(id.xy, best);
    if (!any_turns())
        return;
    Texture2D<uint2> turn_rows = root.turn_rows.get<Texture2D<uint2>>();
    uint2 turn = 0;
    for (int y = y0; y < y1; y++)
    {
        uint2 row = turn_rows.Load(int3(id.x, y, 0));
        if (asfloat(row.y) > asfloat(turn.y))
            turn = row;
    }
    uint tile = id.y * root.tiles_x + id.x;
    root.turn_tiles[tile] = turn;
    root.swept[tile] = 0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void sweep(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.tiles_x || id.y >= root.tiles_y || root.turning[0] == 0)
        return;
    uint tile = id.y * root.tiles_x + id.x;
    uint2 longest = root.turn_tiles[tile];
    if (longest.y == 0)
        return;
    uint mark = (min(uint(asfloat(longest.y)), SWEPT_MAX_REACH) << SWEPT_TILE_BITS) | tile;
    int2 pixel = int2(longest.x & 0xffff, longest.x >> 16);
    Turn t = unpack_turn(packed_turn(pixel));
    float2 p = float2(pixel) + 0.5;
    Lens lens = Lens();
    float3 x = lens.seen(p);
    // One turn covers the circle; the drift goes on.
    float2 slope = lens.per_slope;
    float speed = length(t.rate) * length(t.arm) * max(abs(slope.x), abs(slope.y))
                + (length(t.drift.xy * slope) + length(lens.shift * slope));
    uint steps = clamp(uint(ceil(speed * root.scale / float(TILE))), 1, SWEEP_STEPS);
    int2 last = int2(root.tiles_x, root.tiles_y) - 1;
    for (int i = -int(steps); i <= int(steps); i++)
    {
        float time = root.scale * float(i) / float(steps);
        int2 at = int2(floor(lens.screen(x + turn_offset(t, time), time) / float(TILE)));
        // The tile's other pixels cross the tiles beside the path.
        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int2 near = at + int2(dx, dy);
                if (all(near >= 0) && all(near <= last))
                    InterlockedMax(root.swept[near.y * root.tiles_x + near.x], mark);
            }
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void neighbors(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.tiles_x || id.y >= root.tiles_y)
        return;
    Texture2D<float2> tiles = root.tiles.get<Texture2D<float2>>();
    int2 last = int2(root.tiles_x, root.tiles_y) - 1;
    float2 best = 0.0;
    // Blur is symmetric, so directions are compared as doubled angles.
    float2 axes = 0.0;
    float moving = 0.0;
    for (int dy = -root.reach; dy <= root.reach; dy++)
    {
        for (int dx = -root.reach; dx <= root.reach; dx++)
        {
            int2 t = int2(id.xy) + int2(dx, dy);
            if (any(t < 0) || any(t > last))
                continue;
            float2 v = tiles.Load(int3(t, 0));
            float l = length(v);
            int ring = max(abs(dx), abs(dy));
            // A tile further out reaches this one only if its blur spans the gap.
            if (ring <= 1 || float((ring - 1) * int(TILE)) <= l)
                best = longer(best, v);
            if (ring <= 1 && l > 0.5)
            {
                float2 d = v / l;
                axes += float2(d.x * d.x - d.y * d.y, 2.0 * d.x * d.y);
                moving += 1.0;
            }
        }
    }
    float variance = moving > 0.0 ? 1.0 - length(axes) / moving : 0.0;
    root.neighbors_store.store(id.xy, float4(best, variance, 0.0));
}

// Weights of a sample behind the center (blurred by the center's spread) and in front of it
// (blurred by its own).
float sample_weight(float center_distance, float sample_distance, float offset,
                    float center_spread, float sample_spread)
{
    float relative = (sample_distance - center_distance)
        / (SOFT_DEPTH * min(center_distance, sample_distance));
    float2 depth = saturate(0.5 + float2(0.5, -0.5) * relative);
    float2 spread = saturate(float2(center_spread, sample_spread) - offset + 1.0);
    return dot(depth, spread);
}

// Where a surface the image shows at pixel `p` is at `time` from there, pixels.
float2 path(Lens lens, int2 p, uint4 packed, float time)
{
    if (!turns(packed))
        return half_vector(p) * (time / root.scale);
    float2 at = float2(p) + 0.5;
    return lens.screen(lens.seen(at) + turn_offset(unpack_turn(packed), time), time) - at;
}

// A body around the pixel that is gathered: straight, moving by `v` over half the open shutter, or
// with `turning` on, turning. Points are in view space, where `x`, whose turn it is, has depth 1.
struct Body
{
    bool turning;
    float2 v;
    uint2 rate;       // `packed_rate`
    float3 axis;
    float speed;      // rad per frame
    float3 u;         // the basis of packed arms
    float3 w;
    float3 pivot;
    float3 drift;
    float3 at;        // the body's point at the pixel
}

Body turning_body(Lens lens, int2 from, float2 p, uint4 packed)
{
    Turn t = unpack_turn(packed);
    Body b;
    b.turning = true;
    b.v = 0.0;
    b.rate = packed_rate(packed);
    b.axis = unit_and_length(t.rate, b.speed);
    orthonormal_basis(b.axis, b.u, b.w);
    float3 x = lens.seen(float2(from) + 0.5);
    b.pivot = x - t.arm;
    b.drift = t.drift;
    float3 ray = lens.seen(p);
    // In the plane of turning through `x`, but where that is seen edge on.
    float facing = dot(b.axis, ray);
    float depth = dot(b.axis, x) / facing;
    b.at = abs(facing) > PLANE_COSINE * length(ray) && depth > 0.0 ? ray * depth : ray;
    return b;
}

Body straight_body(float2 v)
{
    Body b = Body();
    b.v = v;
    return b;
}

// Where the image shows what of `b` is at `p` at `time`; `arm` gets a turning body's arm to it, in units
// of its depth.
float2 source_of(Lens lens, Body b, float2 p, float time, out float3 arm)
{
    arm = 0.0;
    if (!b.turning)
        return p - b.v * (time / root.scale);
    // What the lens shows at `p` then lies along another ray.
    float3 at = lens.seen_at(b.at, time);
    float3 y = turn_source(b.pivot, b.drift, b.axis, b.speed, at, time, arm);
    float unit = 1.0 / max(-y.z, 1e-6);
    arm *= unit;
    return lens.center + y.xy * unit * lens.per_slope;
}

// Whether the surface shown at the source of `b` is at `p` at `time`; `q` gets its pixel.
bool arrives(Lens lens, Body b, float2 p, float time, out int2 q)
{
    float3 arm;
    float2 from = source_of(lens, b, p, time, arm);
    q = int2(floor(from));
    if (any(q < 0) || any(q >= int2(root.width, root.height)))
        return false;
    uint4 packed = packed_turn(q);
    if (b.turning && all(packed_rate(packed) == b.rate))
    {
        // The pixels of one rigid body turn by the same bits.
        float3 off = packed_arm(packed, b.u, b.w) - arm;
        if (dot(off, off) <= ARM_SHARE * ARM_SHARE * dot(arm, arm))
            return true;
    }
    float2 way = p - from;
    // Half a pixel for the pixel's center and one for the image's edges, and a share of the way for how
    // far paths part over it.
    return distance(path(lens, q, packed, time), way) <= 1.5 + 0.075 * length(way);
}

// Has `shown` hold the pixel that shows `b` where it is at `p` at `time` and nearer than what `shown`, if
// `found`, has there.
void show_nearer(Lens lens, Body b, float2 p, float time, inout bool found, inout int2 shown)
{
    int2 q;
    if (!arrives(lens, b, p, time, q) || (found && depth_at(q) <= depth_at(shown)))
        return;
    found = true;
    shown = q;
}

// The mean over the open shutter of what is at pixel `p`, by the turning pixel of tile `tile` and the
// longest straight half vector `vn` around it.
float3 gather_turning(int2 p, float jitter, uint tile, float2 vn)
{
    Texture2D<float4> source = root.source.get<Texture2D<float4>>();
    float2 x = float2(p) + 0.5;
    float zc = depth_at(p);
    Lens lens = Lens();
    uint longest = root.turn_tiles[tile].x;
    int2 from = int2(longest & 0xffff, longest >> 16);
    uint4 own = packed_turn(p);
    Body body = turns(own) ? turning_body(lens, p, x, own) : straight_body(half_vector(p));
    Body turning = turning_body(lens, from, x, packed_turn(from));
    Body passing = straight_body(vn);
    // Over at most a radian, which shows how fast it goes and whether it is the pixel's own body.
    float end = min(root.scale, 1.0 / turning.speed);
    float3 arm;
    float2 ahead = source_of(lens, turning, x, end, arm);
    float2 back = source_of(lens, turning, x, -end, arm);
    float reach = max(length(vn), 0.5 * distance(ahead, back) * root.scale / end);
    bool same = body.turning
        && distance(source_of(lens, body, x, end, arm), ahead) < 0.5
        && distance(source_of(lens, body, x, -end, arm), back) < 0.5;
    bool still = !body.turning && dot(body.v, body.v) < 0.25;
    bool straight = dot(vn, vn) > 0.25 && (body.turning || distance(vn, body.v) > 0.5);

    uint count = clamp(uint(2.0 * reach / TURN_SPACING), root.pairs, 2 * TURN_DENSITY * root.pairs);
    float3 sum = 0.0;
    // The moments at which the pixel's surface has moved off a still one behind it, and what that shows
    // along the path, the nearer the more: the pixel would show what is there, not what lies along it.
    float uncovered = 0.0;
    float3 behind = 0.0;
    float weights = 0.0;
    for (uint i = 0; i < count; i++)
    {
        float time = root.scale * (2.0 * (float(i) + jitter) / float(count) - 1.0);
        int2 shown = p;
        bool found = still || arrives(lens, body, x, time, shown);
        if (!same)
            show_nearer(lens, turning, x, time, found, shown);
        if (straight)
            show_nearer(lens, passing, x, time, found, shown);
        if (!found)
        {
            // What lies behind the pixel's surface shows where that has moved off.
            if (all(shown >= 0) && all(shown < int2(root.width, root.height)) && depth_at(shown) < zc)
            {
                float2 v = path(lens, shown, packed_turn(shown), root.scale);
                if (dot(v, v) < 1.0)
                {
                    float2 away = float2(shown) + 0.5 - x;
                    float w = 1.0 / (1.0 + dot(away, away));
                    uncovered += 1.0;
                    behind += w * source.Load(int3(shown, 0)).rgb;
                    weights += w;
                    continue;
                }
            }
            else
            {
                // Hidden now, so taken from the other half of the shutter.
                int2 q;
                shown = arrives(lens, body, x, -time, q) ? q : p;
            }
        }
        sum += source.Load(int3(shown, 0)).rgb;
    }
    if (uncovered > 0.0)
        sum += uncovered / weights * behind;
    return sum / float(count);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gather(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    int2 p = int2(id.xy);
    Texture2D<float4> source = root.source.get<Texture2D<float4>>();
    float4 center = source.Load(int3(p, 0));

    // A jittered tile lookup hides the tile grid.
    float j0 = interleaved_gradient_noise(float2(p));
    float j1 = interleaved_gradient_noise(float2(p) + 5.588238);
    float2 jitter = (float2(j0, j1) - 0.5) * (0.5 * float(TILE));
    int2 tile = clamp(int2(floor((float2(p) + 0.5 + jitter) / float(TILE))), int2(0),
                      int2(root.tiles_x, root.tiles_y) - 1);
    float4 n = root.neighbors.get<Texture2D<float4>>().Load(int3(tile, 0));
    float2 vn = n.xy;
    uint swept = any_turns() ? root.swept[tile.y * int(root.tiles_x) + tile.x] : 0;
    if (swept != 0)
    {
        float3 c = gather_turning(p, j0, swept & ((1 << SWEPT_TILE_BITS) - 1), vn);
        root.target.store(p, float4(c, center.a));
        return;
    }
    float ln = length(vn);
    if (ln < 0.5)
    {
        root.target.store(p, center);
        return;
    }
    float2 vc = half_vector(p);
    float lc = length(vc);
    float zc = distance_at(p);
    float2 wn = vn / ln;
    bool second = n.z > SECOND_DIRECTION_VARIANCE && lc > 0.5;
    float2 wc = second ? vc / lc : wn;

    int2 last = int2(root.width, root.height) - 1;
    float3 sum = 0.0;
    float weights = 0.0;
    for (uint i = 0; i < root.pairs; i++)
    {
        float2 w = (second && (i & 1) != 0) ? wc : wn;
        float offset = ln * (float(i) + j0) / float(root.pairs);
        int2 p0 = clamp(int2(floor(float2(p) + 0.5 + w * offset)), int2(0), last);
        int2 p1 = clamp(int2(floor(float2(p) + 0.5 - w * offset)), int2(0), last);
        float z0 = distance_at(p0);
        float z1 = distance_at(p1);
        float l0 = length(half_vector(p0));
        float l1 = length(half_vector(p1));
        float w0 = sample_weight(zc, z0, offset, lc, l0);
        float w1 = sample_weight(zc, z1, offset, lc, l1);
        // Background behind a faster sample on the other side takes that side's weight.
        bool2 mirror = bool2(z0 > z1, l1 > l0);
        w0 = all(mirror) ? w1 : w0;
        w1 = any(mirror) ? w1 : w0;
        sum += w0 * source.Load(int3(p0, 0)).rgb + w1 * source.Load(int3(p1, 0)).rgb;
        weights += w0 + w1;
    }
    float count = 2.0 * float(root.pairs);
    float3 c = sum / count + (1.0 - weights / count) * center.rgb;
    root.target.store(p, float4(c, center.a));
}
