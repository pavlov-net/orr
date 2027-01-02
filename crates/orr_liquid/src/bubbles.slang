// The gas in the liquid: bubbles that flaws of the glass make, that hang on it until they are big
// enough to leave, and that the stream drags under. Each grows, rises through the water's flow and
// stays at the surface for a moment. `emit` draws them as spheres.
#include "orr_root.h"
import orr_liquid.grid;
import orr_scene;
import orr_shaders.math;
import orr_shaders.random;

struct Root
{
    Liquid* liquid;
    SceneRoot* scene;
    uint producer;
    float frame;      // s since the last frame
    uint64_t _pad0;
}
ORR_ROOT_INLINE(Root);

// `Bubble.kind`.
static const uint NONE = 0;
static const uint HELD = 1;      // on the glass
static const uint RISING = 2;
static const uint FLOATING = 3;  // at the surface

// The shares of `Liquid.bubble_count`, in eighths, that come in rows from a flaw, that hang on the
// glass first, and that the stream drags under. A flaw's row has ROW bubbles.
static const uint ROWS = 3;
static const uint HANGING = 2;
static const uint ROW = 10;
// m/s that a bubble's radius grows by.
static const float GROWTH = 2.4e-4;
// The height over the glass's floor below which bubbles form, m.
static const float FLAWS = 0.07;

// The distance to the surface, no less than half a cell deep in water.
float depth_at(Liquid* l, float3 p)
{
    return value_at(l.surface, l.cells, (p - l.origin) / l.cell - 0.5);
}

bool is_deep(Liquid* l, float3 p)
{
    return l.near[cell_index(l, cell_at(l, p))] == DEEP;
}

// A place on the glass, even over its area.
float3 flaw(Liquid* l, uint seed)
{
    float flat = l.radius - l.floor_radius;
    float floor_area = 0.5 * flat * flat;
    float angle = TWO_PI * pcg_float(seed);
    float u = pcg_float(seed + 1);
    float r = l.radius;
    float y = lerp(l.floor_radius, FLAWS, u);
    if (pcg_float(seed + 2) * (floor_area + l.radius * FLAWS) < floor_area)
    {
        r = flat * sqrt(u);
        y = 0.0;
    }
    return float3(r * cos(angle), y, r * sin(angle));
}

// Puts a bubble where the stream takes air under, if particle `i` is there.
void drag_under(Liquid* l, uint i, uint seed, inout Bubble b)
{
    float3 p = l.sorted_positions[i];
    float3 u = l.sorted_velocities[i];
    float3 below = p - float3(0.0, 3.0 * l.cell, 0.0);
    if (u.y > -0.55 || depth_at(l, p) > -0.2 * l.cell || !is_deep(l, below))
        return;
    if (velocity_at(l, l.faces, below).y - u.y < 0.25)
        return;
    float size = pcg_float(seed);
    b.kind = RISING;
    b.position = p;
    b.velocity = u;
    b.radius = pcg_float(seed + 1) < 0.25 ? 4.5e-4 + 5e-4 * size * size : 0.6e-4 + 1.4e-4 * size;
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void live(uint3 id: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint i = linear_id(id);
    if (i >= l.bubble_count)
        return;
    Bubble b = l.bubbles[i];
    if (l.time == l.step)
        b = Bubble();
    uint eighth = l.bubble_count / 8;
    uint seed = pcg(pcg(i) ^ asuint(l.time));
    float3 up = -l.gravity / max(length(l.gravity), 1e-3);
    float h = l.cell;
    float dt = l.step;
    if (b.kind == NONE)
    {
        if (i < ROWS * eighth)
        {
            uint site = pcg(i / ROW);
            float rate = 4.0 * pow(6.0, pcg_float(site + 3));
            float clock = l.time * rate + pcg_float(site + 4);
            float3 p = flaw(l, site);
            float3 n = cavity_normal(l, p);
            if (floor(clock) != floor(clock - rate * dt) && uint(clock) % ROW == i % ROW && is_deep(l, p + n * h))
            {
                b.kind = RISING;
                b.position = p + n * 2e-4;
                b.radius = 3e-5;
            }
        }
        else if (i < (ROWS + HANGING) * eighth)
        {
            float3 p = flaw(l, seed);
            float3 n = cavity_normal(l, p);
            if (pcg_float(seed + 5) < 2.0 * dt && is_deep(l, p + n * h))
            {
                b.kind = HELD;
                b.position = p + n * 1e-5;
                b.radius = 1e-5;
                b.life = (0.25 + 0.35 * pcg_float(seed + 6)) * 1e-3;
            }
        }
        // Each bubble that isn't there looks at one of the stream's many particles.
        else if (pcg_float(seed + 5) < 5.0 * dt * float(l.particles) / float(3 * eighth))
            drag_under(l, min(uint(pcg_float(seed + 7) * float(l.particles)), l.particles - 1), seed, b);
    }
    else if (b.kind == HELD)
    {
        float3 n = cavity_normal(l, b.position);
        float more = GROWTH * (0.2 + 0.5 * pcg_float(pcg(i))) * dt;
        b.radius += more;
        b.position += n * more;
        float pull = length(velocity_at(l, l.faces, b.position + n * h)) / 0.12;
        if (!is_deep(l, b.position + n * h))
            b.kind = NONE;
        else if (b.radius > b.life / (1.0 + 0.8 * pull) && pcg_float(seed + 5) < 12.0 * dt)
            b.kind = RISING;
    }
    else
    {
        float3 u = velocity_at(l, l.faces, b.position);
        if (b.kind == RISING)
        {
            b.radius += GROWTH * dt;
            // How fast a bubble of this size rises (Clift, Grace and Weber 1978).
            float small = b.radius / 1.5e-4;
            float rise = small < 1.0 ? 0.03 * small * small : min(0.25, 0.067 * pow(b.radius / 3e-4, 1.15));
            b.velocity = lerp(u + up * rise, b.velocity, exp(-dt / 0.012));
            float2 shake = float2(pcg_float(seed + 5), pcg_float(seed + 6)) - 0.5;
            b.velocity.xz += shake * 0.5 * rise * sqrt(40.0 * dt);
            b.position += b.velocity * dt;
            if (depth_at(l, b.position) > -clamp(b.radius, 0.35 * h, 0.45 * h))
            {
                b.kind = FLOATING;
                b.life = 0.75 * pow(-log(max(1e-6, pcg_float(seed + 7))), 0.75) * (b.radius > 4.5e-4 ? 1.5 : 1.0);
            }
        }
        else
        {
            b.life -= dt;
            b.velocity = u;
            b.position += u * dt;
            float d = depth_at(l, b.position);
            float2 e = float2(0.5 * h, 0.0);
            float3 g = float3(depth_at(l, b.position + e.xyy) - depth_at(l, b.position - e.xyy),
                              depth_at(l, b.position + e.yxy) - depth_at(l, b.position - e.yxy),
                              depth_at(l, b.position + e.yyx) - depth_at(l, b.position - e.yyx));
            b.position -= safe_normalize(g, float3(0.0)) * 0.5 * (d + 0.25 * b.radius);
            if (b.life < 0.0 || d > 1.5 * h)
                b.kind = NONE;
        }
        float inside = cavity(l, b.position);
        if (b.position.y < l.rim && inside < b.radius)
            b.position += cavity_normal(l, b.position) * (b.radius - inside);
    }
    l.bubbles[i] = b;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void emit(uint3 id: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    if (id.x >= l.bubble_count)
        return;
    Bubble b = l.bubbles[id.x];
    if (b.kind == NONE)
        return;
    ProducerBatch batch = root.scene.batches[root.producer];
    uint first = alloc_vertices(batch, SPHERE_VERTICES);
    if (first == NO_ROOM)
        return;
    for (uint v = 0; v < SPHERE_VERTICES; v++)
    {
        // The poles come last.
        uint ring = v / SPHERE_SEGMENTS;
        float polar = PI * float(ring + 1) / float(SPHERE_RINGS);
        float around = TWO_PI * float(v % SPHERE_SEGMENTS) / float(SPHERE_SEGMENTS);
        float3 n = float3(sin(polar) * cos(around), cos(polar), sin(polar) * sin(around));
        if (v + 2 >= SPHERE_VERTICES)
            n = float3(0.0, v + 2 == SPHERE_VERTICES ? 1.0 : -1.0, 0.0);
        float3 p = b.position + n * b.radius;
        batch.positions[first + v] = p;
        batch.previous[first + v] = p - b.velocity * root.frame;
        batch.attrs[first + v] = producer_attributes(n, float2(0.0));
    }
    emit_template_cluster(batch, 0, first, 0, id.x);
}
