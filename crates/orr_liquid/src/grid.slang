// What the liquid's kernels share: its record, its grid and the glass that holds it.
//
// Water moves as particles, which keep its shape and speed, and a grid of cubic cells over them
// makes it incompressible: each step takes the particles' velocities to the faces of the cells,
// solves for the pressure that leaves no cell gaining or losing water, and gives the particles the
// change (PIC/FLIP: Zhu and Bridson 2005, "Animating Sand as a Fluid"). Everything is in the
// glass's own space, y up from the middle of its cavity's floor, where a moving glass is felt as a
// change of gravity.
//
// Loops over the axes unroll, here and in the other kernels: where a run-time index picks a
// component of a vector in memory, as in `l.open[a][k]`, NVIDIA's driver reads 0.
module grid;
import orr_shaders.abi;
import orr_shaders.math;

// Cells across a level of the pressure's grids, and its first cell in their arrays.
public struct LiquidLevel
{
    uint3 cells;
    uint first;
}

[Host] public static const uint MAX_LEVELS = 8;
// What is in a cell, by the cells around it.
public static const uint NEAR_NONE = 0;
public static const uint NEAR_SURFACE = 1;
public static const uint DEEP = 2;
// A cell less open than this holds no water.
public static const float MIN_OPEN = 0.06;
// Velocity sums are whole numbers of this fraction of a m/s.
public static const float SUM_STEPS = 1048576.0;

// Indices in `Liquid.solve`.
public static const uint SOLVE_RZ = 0;
public static const uint SOLVE_ALPHA = 1;
public static const uint SOLVE_BETA = 2;
[Host] public static const uint SOLVE_COUNT = 3;

// A sphere of gas.
public struct Bubble
{
    float3 position;   // m
    float radius;      // m
    float3 velocity;   // m/s
    uint kind;         // as in bubbles, 0: not there
    float life;        // the radius at which it leaves the glass, m, or how long it floats on, s
}

// The mesh of a bubble.
[Host] public static const uint SPHERE_RINGS = 6;
[Host] public static const uint SPHERE_SEGMENTS = 10;
[Host] public static const uint SPHERE_VERTICES = (SPHERE_RINGS - 1) * SPHERE_SEGMENTS + 2;

// Between particles at rest, in cells, and how many a full cell holds.
[Host] public static const float SPACING = 0.5;
public static const float PER_CELL = 1.0 / (SPACING * SPACING * SPACING);

public struct Liquid
{
    float3* positions;          // m
    float3* velocities;         // m/s
    float3* sorted_positions;   // by cell
    float3* sorted_velocities;
    uint* ranks;                // each particle's place among its cell's
    uint* counts;               // particles per cell
    uint* starts;               // each cell's first sorted particle, and one past the last cell's
    uint* sums;                 // the counts of 4096 cells each, then from SUMS_LOW of 64 each
    int* momenta;               // per cell, a sum of weight * velocity and one of weight per axis
    float4* faces;              // velocity on each cell's three low faces; w: bits of those that have one
    float4* old_faces;          // as the particles left it
    float4* open;               // the open share of the three low faces, then of the cell
    float* surface;             // distance to the surface, below 0 in water
    float4* scratch;            // x: the surface's distance before `wall`, then its curvature, 1/m
    uint* near;                 // NEAR_NONE, NEAR_SURFACE or DEEP
    float4* links;              // per level: to the three low neighbors, and the diagonal, 0 without water
    float* x;                   // per level
    float* b;                   // per level
    float4* search;             // pressure, residual, direction, and the matrix times the direction
    float2* dots;               // per DOT_CELLS cells
    float* solve;               // SOLVE_*
    float* fine;                // distance to the surface at half the spacing, two copies
    Bubble* bubbles;
    uint3 cells;
    uint cell_count;
    float3 origin;              // the grid's first corner
    float cell;                 // m
    uint particles;
    float wall;                 // the glass's thickness, m
    float step;                 // s
    float3 gravity;             // m/s², less the glass's acceleration
    float drag;                 // how fast the glass stops the liquid that slides along it, m/s
    float radius;               // of the glass's cavity
    float floor_radius;         // of the round between its wall and its floor
    float rim;                  // its height above the floor
    uint bubble_count;
    float time;                 // s at the end of this step
    LiquidLevel levels[MAX_LEVELS];
}

// How far `p` is inside of the glass's cavity, below 0 in the glass.
public float cavity(Liquid* l, float3 p)
{
    float r = length(p.xz);
    float2 past = float2(r - (l.radius - l.floor_radius), l.floor_radius - p.y);
    return l.floor_radius - (all(past > 0.0) ? length(past) : max(past.x, past.y));
}

// The direction in which `cavity` grows fastest: out of the glass.
public float3 cavity_normal(Liquid* l, float3 p)
{
    float2 e = float2(1e-4, 0.0);
    float3 n = float3(cavity(l, p + e.xyy) - cavity(l, p - e.xyy),
                      cavity(l, p + e.yxy) - cavity(l, p - e.yxy),
                      cavity(l, p + e.yyx) - cavity(l, p - e.yyx));
    return safe_normalize(n, float3(0.0));
}

public bool is_open(Liquid* l, float3 p)
{
    return p.y > l.rim || cavity(l, p) > 0.0;
}

// The index of `c` in an array over a grid of `n` cells.
public uint index_in(uint3 n, uint3 c)
{
    return c.x + n.x * (c.y + n.y * c.z);
}

// What to add to an index for its next neighbor along each axis.
public uint3 steps_in(uint3 n)
{
    return uint3(1, n.x, n.x * n.y);
}

public uint cell_index(Liquid* l, uint3 c)
{
    return index_in(l.cells, c);
}

public uint3 cell_steps(Liquid* l)
{
    return steps_in(l.cells);
}

public float3 cell_center(Liquid* l, uint3 c)
{
    return l.origin + (float3(c) + 0.5) * l.cell;
}

public uint3 cell_at(Liquid* l, float3 p)
{
    return uint3(clamp((p - l.origin) / l.cell, float3(0.0), float3(l.cells) - 1.0));
}

// Whether the cell has neighbors on all sides. Only those hold water.
public bool is_inner(Liquid* l, uint3 c)
{
    return all(c > 0) && all(c + 1 < l.cells);
}

public uint particles_in(Liquid* l, uint a)
{
    return l.counts[a];
}

public bool is_water(Liquid* l, uint a)
{
    return l.surface[a] < 0.0 && l.open[a].w >= MIN_OPEN;
}

public uint3 corner(uint e)
{
    return uint3(e & 1, (e >> 1) & 1, e >> 2);
}

// The share of corner `d` at `f` between the eight.
public float corner_weight(float3 f, uint3 d)
{
    float3 w = select(d == 1, f, 1.0 - f);
    return w.x * w.y * w.z;
}

// How that share grows along each axis.
public float3 corner_slope(float3 f, uint3 d)
{
    float3 w = select(d == 1, f, 1.0 - f);
    return select(d == 1, float3(1.0), float3(-1.0)) * float3(w.y * w.z, w.x * w.z, w.x * w.y);
}

// `values` over a grid of `n` cells, at `at` cells from the middle of its first.
public float value_at(float* values, uint3 n, float3 at)
{
    float3 s = clamp(at, float3(0.0), float3(n) - 1.01);
    uint3 c = uint3(s);
    float3 f = s - float3(c);
    float v = 0.0;
    for (uint e = 0; e < 8; e++)
        v += corner_weight(f, corner(e)) * values[index_in(n, c + corner(e))];
    return v;
}

float face_value(Liquid* l, float4* faces, float3 at, uint axis)
{
    float3 s = clamp(at, float3(0.0), float3(l.cells) - 1.001);
    uint3 c = uint3(s);
    float3 f = s - float3(c);
    float v = 0.0;
    for (uint e = 0; e < 8; e++)
        v += corner_weight(f, corner(e)) * faces[cell_index(l, c + corner(e))][axis];
    return v;
}

// The velocity at `p` of `faces`, one of the two in the record.
public float3 velocity_at(Liquid* l, float4* faces, float3 p)
{
    float3 s = (p - l.origin) / l.cell;
    return float3(face_value(l, faces, s - float3(0.0, 0.5, 0.5), 0),
                  face_value(l, faces, s - float3(0.5, 0.0, 0.5), 1),
                  face_value(l, faces, s - float3(0.5, 0.5, 0.0), 2));
}

// The distance from `p` to the surface around the particles within `reach` m, each of
// `radius` m (Zhu and Bridson 2005, 4); `none` where there are none.
public float particle_distance(Liquid* l, float3 p, float reach, float radius, float none)
{
    uint3 lo = cell_at(l, p - reach);
    uint3 hi = cell_at(l, p + reach);
    float total = 0.0;
    float3 mean = float3(0.0);
    for (uint z = lo.z; z <= hi.z; z++)
    {
        for (uint y = lo.y; y <= hi.y; y++)
        {
            uint end = l.starts[cell_index(l, uint3(hi.x, y, z)) + 1];
            for (uint i = l.starts[cell_index(l, uint3(lo.x, y, z))]; i < end; i++)
            {
                float3 d = l.sorted_positions[i] - p;
                float t = 1.0 - dot(d, d) / (reach * reach);
                if (t <= 0.0)
                    continue;
                float w = t * t * t;
                total += w;
                mean += d * w;
            }
        }
    }
    return total < 1e-5 ? none : min(length(mean / total) - radius, none);
}

// How far into the cavity from `p`, in or at the glass, the surface's distance is read for it, for
// samples `spacing` m apart, so that the water has no gaps along the glass.
public float wall_reach(float inside, float spacing)
{
    return max(0.0, -2.0 * inside) + 0.5 * spacing;
}

// The distance at a point in the glass whose mirror point `reach` m into the cavity has `v`: one
// that lets the surface meet the wall, whose normal is `n`, at 40 degrees.
public float wall_distance(Liquid* l, float v, float reach, float3 n)
{
    float near = max(0.0, 1.0 - abs(v) / (3.0 * l.cell));
    return v - reach * 0.766 * near * (1.0 - abs(n.y));
}

// The share of cell `a` under the surface, whose distance from particles this fits.
public float water_share(Liquid* l, uint a)
{
    return l.near[a] == DEEP ? 1.0 : clamp(0.39 - 1.54 * l.surface[a] / l.cell, 0.0, 1.0);
}

// Threads of a group of the kernels that run over a list, whose groups lie in rows of 64.
public static const uint THREADS = 256;

public uint linear_id(uint3 id)
{
    return id.x + id.y * THREADS * 64;
}
