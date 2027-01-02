// The pressure that keeps the liquid's volume: conjugate gradients, each step of which a multigrid
// cycle over red and black cells prepares (McAdams, Sifakis and Teran 2010, "A parallel multigrid
// Poisson solver for fluids simulation on large grids"). Air is at zero pressure at the surface
// itself (Gibou et al. 2002), less what surface tension adds.
#include "orr_root.h"
import orr_liquid.grid;
import orr_shaders.abi;

struct Root
{
    Liquid* liquid;
    uint level;
    uint color;      // `relax`: which half of the cells
    uint start;      // `relax`: 1 to start from 0
    uint stage;      // `multiply`, `combine`: which step of the solve
    // What a pressure of 1 Pa between two cells' middles adds to the divergence in a step, 1/s, and
    // the surface's tension, N/m.
    float scale;
    float surface_tension;
}
ORR_ROOT_INLINE(Root);

// `combine`'s stages.
[Host] static const uint STAGE_START = 0;
[Host] static const uint STAGE_ALPHA = 1;
[Host] static const uint STAGE_BETA = 2;
// The coarsest level's most cells.
[Host] static const uint BOTTOM = 1024;
// Cells of each of `Liquid.dots`.
[Host] static const uint DOT_CELLS = 1024;
// The share per second by which a cell with too many or too few particles nears the right number.
static const float EVENING = 12.0;

uint level_index(LiquidLevel v, uint3 c)
{
    return v.first + index_in(v.cells, c);
}

// Where the surface crosses from water cell `a` toward air cell `q`, and the pressure there.
float2 crossing(Liquid* l, uint a, uint q)
{
    float t = max(0.02, l.surface[a] / (l.surface[a] - l.surface[q]));
    return float2(t, root.surface_tension * lerp(l.scratch[a].x, l.scratch[q].x, t));
}

// Each water cell's equation.
[shader("compute")]
[numthreads(4, 4, 4)]
void build(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    l.links[a] = float4(0.0);
    l.b[a] = 0.0;
    if (!is_inner(l, c) || !is_water(l, a))
    {
        l.search[a].x = 0.0;
        return;
    }
    uint3 steps = cell_steps(l);
    float scale = root.scale;
    float diagonal = 0.0;
    float right = 0.0;
    float divergence = 0.0;
    float held = float(particles_in(l, a));
    float room = l.open[a].w * water_share(l, a);
    float3 link = float3(0.0);
    // Unrolled and without a branch: in a loop or a branch NVIDIA's driver reads wrong values here,
    // depending on what else the kernel does.
    [ForceUnroll]
    for (uint e = 0; e < 6; e++)
    {
        uint axis = e / 2;
        bool high = (e & 1) == 1;
        uint q = high ? a + steps[axis] : a - steps[axis];
        uint face = high ? q : a;
        held += float(particles_in(l, q));
        room += l.open[q].w * water_share(l, q);
        float w = l.open[face][axis];
        divergence += (high ? w : -w) * l.faces[face][axis];
        bool water = is_water(l, q);
        bool air = !water && l.surface[q] >= 0.0;
        float2 x = crossing(l, a, q);
        float share = water ? w : air ? w / x.x : 0.0;
        diagonal += share;
        right += air ? scale * share * x.y : 0.0;
        link[axis] = water && !high ? w * scale : link[axis];
    }
    // Cells with more or fewer particles than they have room for push them apart or draw them in.
    float excess = held / (PER_CELL * max(0.3, room)) - 1.0;
    right += EVENING * clamp(excess, -0.3, 1.5) * l.open[a].w;
    l.links[a] = float4(link, (diagonal > 0.0 ? diagonal : 1.0) * scale);
    l.b[a] = right - divergence / l.cell;
}

// The equations of the level above `level`, each cell of eight.
[shader("compute")]
[numthreads(4, 4, 4)]
void coarsen(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    LiquidLevel f = l.levels[root.level];
    LiquidLevel g = l.levels[root.level + 1];
    if (any(c >= g.cells))
        return;
    uint3 steps = steps_in(f.cells);
    float4 sum = float4(0.0);
    bool water = false;
    for (uint e = 0; e < 8; e++)
    {
        uint3 d = corner(e);
        uint3 q = 2 * c + d;
        uint a = level_index(f, q);
        float4 v = l.links[a];
        if (v.w <= 0.0)
            continue;
        water = true;
        float3 high = float3(0.0);
        [ForceUnroll]
        for (uint k = 0; k < 3; k++)
        {
            if (q[k] + 1 < f.cells[k])
                high[k] = l.links[a + steps[k]][k];
        }
        // What the cell has of the surface, and its links out of the eight, over twice the distance.
        sum.w += max(0.0, v.w - dot(v.xyz + high, float3(1.0)));
        sum.xyz += select(d == 0, 0.5 * v.xyz, float3(0.0));
        sum.w += 0.5 * dot(select(d == 1, high, v.xyz), float3(1.0));
    }
    if (water)
        sum.w = max(sum.w, 1e-9);
    l.links[level_index(g, c)] = water ? sum : float4(0.0);
}

// What the neighbors of cell `c`, at `a`, add to it.
float from_neighbors(Liquid* l, LiquidLevel v, uint3 c, uint a)
{
    uint3 steps = steps_in(v.cells);
    float4 link = l.links[a];
    float sum = 0.0;
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
    {
        if (c[k] > 0)
            sum += link[k] * l.x[a - steps[k]];
        if (c[k] + 1 < v.cells[k])
            sum += l.links[a + steps[k]][k] * l.x[a + steps[k]];
    }
    return sum;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void relax(uint3 id: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    LiquidLevel v = l.levels[root.level];
    uint3 c = uint3(id.x * 2 + ((root.color + id.y + id.z) & 1), id.yz);
    if (any(c >= v.cells))
        return;
    uint a = level_index(v, c);
    float diagonal = l.links[a].w;
    if (diagonal <= 0.0)
        return;
    float sum = root.start == 1 ? 0.0 : from_neighbors(l, v, c, a);
    l.x[a] = (l.b[a] + sum) / diagonal;
}

// Takes what `level` still lacks to the level above.
[shader("compute")]
[numthreads(4, 4, 4)]
void restrict(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    LiquidLevel f = l.levels[root.level];
    LiquidLevel g = l.levels[root.level + 1];
    if (any(c >= g.cells))
        return;
    float sum = 0.0;
    for (uint e = 0; e < 8; e++)
    {
        uint3 q = 2 * c + corner(e);
        uint a = level_index(f, q);
        float diagonal = l.links[a].w;
        if (diagonal > 0.0)
            sum += l.b[a] - diagonal * l.x[a] + from_neighbors(l, f, q, a);
    }
    uint to = level_index(g, c);
    l.b[to] = sum;
    l.x[to] = 0.0;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void prolong(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    LiquidLevel f = l.levels[root.level];
    if (any(c >= f.cells))
        return;
    uint a = level_index(f, c);
    if (l.links[a].w > 0.0)
        l.x[a] += l.x[level_index(l.levels[root.level + 1], c / 2)];
}

static groupshared float bottom_x[BOTTOM];
static groupshared float bottom_b[BOTTOM];
static groupshared float4 bottom_links[BOTTOM];

// Solves the coarsest level in one workgroup.
[shader("compute")]
[numthreads(256, 1, 1)]
void bottom(uint thread: SV_GroupIndex)
{
    Liquid* l = root.liquid;
    LiquidLevel v = l.levels[root.level];
    uint n = v.cells.x * v.cells.y * v.cells.z;
    uint3 steps = steps_in(v.cells);
    for (uint i = thread; i < n; i += 256)
    {
        bottom_x[i] = 0.0;
        bottom_b[i] = l.b[v.first + i];
        bottom_links[i] = l.links[v.first + i];
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint sweep = 0; sweep < 48; sweep++)
    {
        // The second half goes through the colors the other way round, to stay symmetric.
        uint color = (sweep & 1) ^ (sweep >= 24 ? 1 : 0);
        for (uint i = thread; i < n; i += 256)
        {
            uint3 c = uint3(i % v.cells.x, (i / v.cells.x) % v.cells.y, i / steps.z);
            float4 link = bottom_links[i];
            if (((c.x + c.y + c.z) & 1) != color || link.w <= 0.0)
                continue;
            float sum = bottom_b[i];
            [ForceUnroll]
            for (uint k = 0; k < 3; k++)
            {
                if (c[k] > 0)
                    sum += link[k] * bottom_x[i - steps[k]];
                if (c[k] + 1 < v.cells[k])
                    sum += bottom_links[i + steps[k]][k] * bottom_x[i + steps[k]];
            }
            bottom_x[i] = sum / link.w;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint i = thread; i < n; i += 256)
        l.x[v.first + i] = bottom_x[i];
}

// The pressure at STAGE_START, else the direction.
float picked(float4 v)
{
    return root.stage == STAGE_START ? v.x : v.z;
}

// The matrix times the direction, or at STAGE_START the residual of the last step's pressure, which
// like `advance`'s goes to the multigrid cycle too.
[shader("compute")]
[numthreads(4, 4, 4)]
void multiply(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    bool start = root.stage == STAGE_START;
    float4 link = l.links[a];
    float v = 0.0;
    if (link.w > 0.0)
    {
        uint3 steps = cell_steps(l);
        v = link.w * picked(l.search[a]);
        [ForceUnroll]
        for (uint k = 0; k < 3; k++)
            v -= link[k] * picked(l.search[a - steps[k]])
                 + l.links[a + steps[k]][k] * picked(l.search[a + steps[k]]);
    }
    if (start)
    {
        float residual = l.b[a] - v;
        l.search[a].y = residual;
        l.b[a] = residual;
    }
    else
        l.search[a].w = v;
}

static groupshared float2 partial[64];

// Direction . product and residual . cycle.
[shader("compute")]
[numthreads(64, 1, 1)]
void multiply_sum(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    Liquid* l = root.liquid;
    float2 sum = float2(0.0);
    for (uint k = 0; k < DOT_CELLS / 64; k++)
    {
        uint a = group.x * DOT_CELLS + thread * (DOT_CELLS / 64) + k;
        if (a < l.cell_count && l.links[a].w > 0.0)
        {
            float4 q = l.search[a];
            sum += float2(q.z * q.w, q.y * l.x[a]);
        }
    }
    partial[thread] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        float2 total = float2(0.0);
        for (uint k = 0; k < 64; k++)
            total += partial[k];
        l.dots[group.x] = total;
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void combine()
{
    Liquid* l = root.liquid;
    float2 sum = float2(0.0);
    for (uint k = 0; k * DOT_CELLS < l.cell_count; k++)
        sum += l.dots[k];
    float rz = l.solve[SOLVE_RZ];
    if (root.stage == STAGE_ALPHA)
    {
        l.solve[SOLVE_ALPHA] = sum.x > 0.0 ? rz / sum.x : 0.0;
        return;
    }
    l.solve[SOLVE_BETA] = root.stage == STAGE_BETA && rz > 0.0 ? sum.y / rz : 0.0;
    l.solve[SOLVE_RZ] = sum.y;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void advance(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    float4 q = l.search[a];
    float alpha = l.solve[SOLVE_ALPHA];
    float residual = q.y - alpha * q.w;
    l.search[a] = float4(q.x + alpha * q.z, residual, q.zw);
    l.b[a] = residual;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void turn(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    float z = l.links[a].w > 0.0 ? l.x[a] : 0.0;
    l.search[a].z = z + l.solve[SOLVE_BETA] * l.search[a].z;
}

// Takes the pressure's push from the velocities on the faces of water cells.
[shader("compute")]
[numthreads(4, 4, 4)]
void push(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = cell_index(l, c);
    float4 v = l.faces[a];
    float4 open = l.open[a];
    uint known = 0;
    uint3 steps = cell_steps(l);
    bool here = is_water(l, a);
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
    {
        if (any(c == 0) || open[k] <= 0.0)
            continue;
        uint q = a - steps[k];
        bool there = is_water(l, q);
        if (!here && !there)
            continue;
        float high = l.search[a].x;
        float low = l.search[q].x;
        if (here != there)
        {
            // One call for both sides: with one each, NVIDIA's driver reads no surface tension
            // where the water is below the face.
            float2 x = crossing(l, here ? a : q, here ? q : a);
            float inner = here ? high : low;
            float outer = inner + (x.y - inner) / x.x;
            high = here ? high : outer;
            low = here ? outer : low;
        }
        v[k] -= root.scale * l.cell * (high - low);
        known |= 1u << k;
    }
    l.faces[a] = float4(v.xyz, float(known));
}
