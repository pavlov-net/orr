// The liquid's particles: pouring new ones, sorting them by cell, and their velocities to the
// grid and back.
#include "orr_root.h"
import orr_liquid.grid;
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;

struct Root
{
    Liquid* liquid;
    uint first;        // `pour`: the first new particle; `extend`: 1 on the way back
    uint count;        // `pour`: how many
    float4 from;       // `pour`: the middle of the stream, and its radius, m
    float4 velocity;   // `pour`: of the stream, m/s
}
ORR_ROOT_INLINE(Root);

// Of `Liquid.sums`.
[Host] static const uint SUMS_LOW = 65536;
// How fast particles leave a cell for an empty one, cells/s.
static const float SPREAD = 10.0;
// The share of its own velocity that a particle keeps.
static const float FLIP = 0.95;

// The share of each face and cell that is open to water.
[shader("compute")]
[numthreads(4, 4, 4)]
void measure_glass(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    float3 p = cell_center(l, c);
    float h = l.cell;
    float4 open = float4(0.0);
    for (uint e = 0; e < 16; e++)
    {
        float2 s = ((float2(e % 4, e / 4) + 0.5) / 4.0 - 0.5) * h;
        open.x += is_open(l, p + float3(-0.5 * h, s.x, s.y)) ? 1.0 : 0.0;
        open.y += is_open(l, p + float3(s.x, -0.5 * h, s.y)) ? 1.0 : 0.0;
        open.z += is_open(l, p + float3(s.x, s.y, -0.5 * h)) ? 1.0 : 0.0;
        for (uint k = 0; k < 4; k++)
            open.w += is_open(l, p + float3(s.x, s.y, ((float(k) + 0.5) / 4.0 - 0.5) * h)) ? 0.25 : 0.0;
    }
    l.scratch[a] = open / 16.0;
    l.search[a] = float4(0.0);
    // Water cells read it of the cells beside them that never hold water too.
    l.x[a] = 0.0;
}

// Closes the faces of cells too small to hold water, which the pressure leaves out.
[shader("compute")]
[numthreads(4, 4, 4)]
void close_glass(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    uint3 steps = cell_steps(l);
    float4 open = l.scratch[a];
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
    {
        if (open.w < MIN_OPEN || c[k] == 0 || l.scratch[a - steps[k]].w < MIN_OPEN)
            open[k] = 0.0;
    }
    l.open[a] = open;
}

// Adds `count` particles over the length that the stream goes in a step.
[shader("compute")]
[numthreads(THREADS, 1, 1)]
void pour(uint3 id: SV_DispatchThreadID)
{
    uint i = linear_id(id);
    if (i >= root.count)
        return;
    Liquid* l = root.liquid;
    uint p = root.first + i;
    // Spread evenly over the stream, which random places would leave lumpy: the sequence of
    // Roberts 2018, "The Unreasonable Effectiveness of Quasirandom Sequences".
    float3 spread = unit_floats(p * uint4(3518319155u, 2882110345u, 2360945575u, 0u)).xyz;
    float r = root.from.w * sqrt(spread.x);
    float angle = TWO_PI * spread.y;
    float3 at = root.from.xyz + float3(r * cos(angle), 0.0, r * sin(angle));
    l.positions[p] = at + root.velocity.xyz * l.step * spread.z;
    l.velocities[p] = root.velocity.xyz;
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void clear(uint3 id: SV_DispatchThreadID)
{
    uint a = linear_id(id);
    Liquid* l = root.liquid;
    if (a >= l.cell_count)
        return;
    l.counts[a] = 0;
    for (uint k = 0; k < 6; k++)
        l.momenta[a * 6 + k] = 0;
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void count(uint3 id: SV_DispatchThreadID)
{
    uint i = linear_id(id);
    Liquid* l = root.liquid;
    if (i >= l.particles)
        return;
    uint rank;
    InterlockedAdd(l.counts[cell_index(l, cell_at(l, l.positions[i]))], 1u, rank);
    l.ranks[i] = rank;
}

// Each cell's first particle, by sums over 64 and over 4096 cells.
[shader("compute")]
[numthreads(64, 1, 1)]
void sum_low(uint3 id: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint total = 0;
    for (uint a = id.x * 64; a < min(id.x * 64 + 64, l.cell_count); a++)
        total += l.counts[a];
    if (id.x * 64 < l.cell_count)
        l.sums[SUMS_LOW + id.x] = total;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sum_high(uint3 id: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint lows = (l.cell_count + 63) / 64;
    uint total = 0;
    for (uint s = id.x * 64; s < min(id.x * 64 + 64, lows); s++)
        total += l.sums[SUMS_LOW + s];
    if (id.x * 64 < lows)
        l.sums[id.x] = total;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void scan_high()
{
    Liquid* l = root.liquid;
    uint total = 0;
    for (uint s = 0; s * 4096 < l.cell_count; s++)
    {
        uint n = l.sums[s];
        l.sums[s] = total;
        total += n;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scan_low(uint3 id: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint lows = (l.cell_count + 63) / 64;
    if (id.x * 64 >= lows)
        return;
    uint total = l.sums[id.x];
    for (uint s = id.x * 64; s < min(id.x * 64 + 64, lows); s++)
    {
        uint n = l.sums[SUMS_LOW + s];
        l.sums[SUMS_LOW + s] = total;
        total += n;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scan_cells(uint3 id: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    if (id.x * 64 >= l.cell_count)
        return;
    uint total = l.sums[SUMS_LOW + id.x];
    uint end = min(id.x * 64 + 64, l.cell_count);
    for (uint a = id.x * 64; a < end; a++)
    {
        l.starts[a] = total;
        total += l.counts[a];
    }
    if (end == l.cell_count)
        l.starts[end] = total;
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void sort(uint3 id: SV_DispatchThreadID)
{
    uint i = linear_id(id);
    Liquid* l = root.liquid;
    if (i >= l.particles)
        return;
    uint to = l.starts[cell_index(l, cell_at(l, l.positions[i]))] + l.ranks[i];
    l.sorted_positions[to] = l.positions[i];
    l.sorted_velocities[to] = l.velocities[i];
}

void add_to_faces(Liquid* l, uint axis, float3 at, float velocity)
{
    float3 s = clamp(at, float3(0.0), float3(l.cells) - 1.001);
    uint3 c = uint3(s);
    float3 f = s - float3(c);
    for (uint e = 0; e < 8; e++)
    {
        float w = corner_weight(f, corner(e));
        uint a = cell_index(l, c + corner(e)) * 6 + axis * 2;
        InterlockedAdd(l.momenta[a], int(w * velocity * SUM_STEPS));
        InterlockedAdd(l.momenta[a + 1], int(w * SUM_STEPS));
    }
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void to_grid(uint3 id: SV_DispatchThreadID)
{
    uint i = linear_id(id);
    Liquid* l = root.liquid;
    if (i >= l.particles)
        return;
    float3 s = (l.sorted_positions[i] - l.origin) / l.cell;
    float3 u = l.sorted_velocities[i];
    add_to_faces(l, 0, s - float3(0.0, 0.5, 0.5), u.x);
    add_to_faces(l, 1, s - float3(0.5, 0.0, 0.5), u.y);
    add_to_faces(l, 2, s - float3(0.5, 0.5, 0.0), u.z);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void average(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    float3 v = float3(0.0);
    uint known = 0;
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
    {
        int w = l.momenta[a * 6 + k * 2 + 1];
        if (w > 100)
        {
            v[k] = float(l.momenta[a * 6 + k * 2]) / float(w);
            known |= 1u << k;
        }
    }
    l.faces[a] = float4(v, float(known));
}

float4 extended(Liquid* l, float4* from, uint3 c)
{
    uint a = cell_index(l, c);
    float4 v = from[a];
    uint known = uint(v.w);
    if (known == 7 || !is_inner(l, c))
        return v;
    uint3 steps = cell_steps(l);
    float3 sum = float3(0.0);
    float3 n = float3(0.0);
    [ForceUnroll]
    for (uint e = 0; e < 6; e++)
    {
        float4 w = from[(e & 1) == 1 ? a + steps[e / 2] : a - steps[e / 2]];
        uint has = uint(w.w);
        float3 on = float3(has & 1, (has >> 1) & 1, (has >> 2) & 1);
        sum += w.xyz * on;
        n += on;
    }
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
    {
        if ((known & (1u << k)) == 0 && n[k] > 0.0)
        {
            v[k] = sum[k] / n[k];
            v.w += float(1u << k);
        }
    }
    return v;
}

// Carries the velocities one cell farther out, to `scratch` or on the way back.
[shader("compute")]
[numthreads(4, 4, 4)]
void extend(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    if (root.first == 0)
        l.scratch[a] = extended(l, l.faces, c);
    else
        l.faces[a] = extended(l, l.scratch, c);
}

// Keeps the velocities, and lets gravity and the glass pull for a step.
[shader("compute")]
[numthreads(4, 4, 4)]
void pull(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    float4 v = l.faces[a];
    l.old_faces[a] = v;
    float3 p = cell_center(l, c);
    if (p.y < l.rim && cavity(l, p) < l.cell)
        v.xyz /= 1.0 + l.drag * l.step / l.cell;
    l.faces[a] = float4(v.xyz + l.gravity * l.step, v.w);
}

// How full of particles cell `a` is for the room that water has in it, or `none` where that is
// little.
float fill(Liquid* l, uint a, float none)
{
    float room = l.open[a].w * water_share(l, a);
    return room < 0.5 ? none : float(particles_in(l, a)) / (PER_CELL * room);
}

// The change of `fill` over a cell along each axis, at `p`.
float3 fill_change(Liquid* l, float3 p)
{
    float3 s = (p - l.origin) / l.cell - 0.5;
    uint3 c = uint3(s);
    float3 f = s - float3(c);
    float own = fill(l, cell_index(l, cell_at(l, p)), 1.0);
    float3 change = float3(0.0);
    for (uint e = 0; e < 8; e++)
    {
        change += fill(l, cell_index(l, c + corner(e)), own) * corner_slope(f, corner(e));
    }
    return clamp(change, -1.0, 1.0);
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void move(uint3 id: SV_DispatchThreadID)
{
    uint i = linear_id(id);
    Liquid* l = root.liquid;
    if (i >= l.particles)
        return;
    float3 p = l.sorted_positions[i];
    float3 u = l.sorted_velocities[i];
    uint a = cell_index(l, cell_at(l, p));
    float3 to;
    // A drop on its own falls freely.
    if (l.near[a] == NEAR_SURFACE && l.surface[a] > 0.0 && particles_in(l, a) < 2)
    {
        u += l.gravity * l.step;
        to = p + u * l.step;
    }
    else
    {
        float3 v = velocity_at(l, l.faces, p);
        float3 gained = v - velocity_at(l, l.old_faces, p);
        u = lerp(v, u + gained, FLIP);
        // At the middle of the step by what the liquid here gains, and not by the velocities halfway
        // there: those belong to liquid ahead, and turn waves on a falling stream into lumps.
        to = p + (v + 0.5 * gained) * l.step;
        // The flow leaves particles in clumps in time, so they also spread out slowly.
        to -= fill_change(l, p) * SPREAD * l.cell * l.step;
    }
    // The wall goes on above the rim, as nothing simulates what leaves the glass.
    float inside = cavity(l, to);
    float least = 0.1 * SPACING * l.cell;
    if (inside < least)
    {
        float3 n = cavity_normal(l, to);
        to += n * (least - inside);
        u -= n * min(0.0, dot(u, n));
    }
    float3 edge = l.origin + 1.1 * l.cell;
    float3 far = l.origin + (float3(l.cells) - 1.1) * l.cell;
    l.positions[i] = clamp(to, edge, far);
    l.velocities[i] = u * min(1.0, 4.0 / max(length(u), 1e-6));
}
