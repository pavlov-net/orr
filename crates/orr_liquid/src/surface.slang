// Where the liquid's surface is on its grid, and how curved.
#include "orr_root.h"
import orr_liquid.grid;

struct Root
{
    Liquid* liquid;
    uint64_t _pad0;
}
ORR_ROOT_INLINE(Root);

[shader("compute")]
[numthreads(4, 4, 4)]
void find(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    l.near[a] = NEAR_NONE;
    if (!is_inner(l, c))
        return;
    bool any_here = false;
    bool all_here = l.open[a].w >= MIN_OPEN;
    for (uint k = 0; k < 27 && !(any_here && !all_here); k++)
    {
        uint q = cell_index(l, c + uint3(k % 3, (k / 3) % 3, k / 9) - 1);
        if (particles_in(l, q) > 0)
            any_here = true;
        else if (l.open[q].w > 0.5)
            all_here = false;
    }
    if (any_here)
        l.near[a] = all_here ? DEEP : NEAR_SURFACE;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void distance(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    float h = l.cell;
    float open = l.open[a].w;
    float d = 2.0 * h;
    if (l.near[a] == DEEP)
        d = -0.5 * h;
    else if (l.near[a] == NEAR_SURFACE && open > 0.0)
    {
        d = particle_distance(l, cell_center(l, c), 2.0 * h, (0.62 * SPACING + 0.25) * h, 2.0 * h);
        // A cell at least half full is water, whatever the distance says.
        float full = float(particles_in(l, a)) / (PER_CELL * max(open, 1e-3));
        if (open >= MIN_OPEN && full > 0.5)
            d = min(d, -h * min(0.5, 0.1 * full));
    }
    l.surface[a] = d;
    l.scratch[a].x = d;
}

// Carries the surface into the glass.
[shader("compute")]
[numthreads(4, 4, 4)]
void wall(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    float3 p = cell_center(l, c);
    if (!is_inner(l, c) || l.near[a] == DEEP || p.y > l.rim)
        return;
    float inside = cavity(l, p);
    if (inside >= 0.25 * l.cell || inside < -2.5 * l.cell)
        return;
    float3 n = cavity_normal(l, p);
    float reach = wall_reach(inside, l.cell);
    float3 s = clamp((p + n * reach - l.origin) / l.cell - 0.5, float3(0.0), float3(l.cells) - 1.01);
    uint3 from = uint3(s);
    float3 f = s - float3(from);
    float v = 0.0;
    for (uint e = 0; e < 8; e++)
        v += corner_weight(f, corner(e)) * l.scratch[cell_index(l, from + corner(e))].x;
    l.surface[a] = wall_distance(l, v, reach, n);
}

// The mixed second difference of `d` along `s` and `t`.
float mixed(float* d, uint a, uint s, uint t)
{
    return 0.25 * (d[a + s + t] - d[a - s + t] - d[a + s - t] + d[a - s - t]);
}

// Curvature: the divergence of the distance's normal. The distance is not smoothed for it: that takes
// away the pull that flattens short waves and leaves the one that parts a stream into drops.
[shader("compute")]
[numthreads(4, 4, 4)]
void curve(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    float h = l.cell;
    float k = 0.0;
    if (all(c > 1) && all(c + 2 < l.cells) && l.near[a] != DEEP && abs(l.surface[a]) < 1.9 * h)
    {
        uint3 s = cell_steps(l);
        float* d = l.surface;
        float mid = d[a];
        float3 lo = float3(d[a - s.x], d[a - s.y], d[a - s.z]);
        float3 hi = float3(d[a + s.x], d[a + s.y], d[a + s.z]);
        float3 g = 0.5 * (hi - lo);
        float3 second = hi - 2.0 * mid + lo;
        float m = dot(g, g) + 1e-12;
        float sum = dot(g * g, second.yxx + second.zzy)
                    - 2.0 * (g.x * g.y * mixed(d, a, s.x, s.y) + g.x * g.z * mixed(d, a, s.x, s.z)
                             + g.y * g.z * mixed(d, a, s.y, s.z));
        k = clamp(sum / (m * sqrt(m) * h), -1.0 / h, 1.0 / h);
    }
    l.scratch[a].x = k;
}
