// The liquid's surface as a mesh: its distance at half the cells' spacing, and over each block of
// those samples the net of faces between samples in water and in air (Gibson 1998, "Constrained
// Elastic Surface Nets"), as the producer's own clusters. The water reaches a little into the glass
// it touches, whose material holds there.
#include "orr_root.h"
import orr_liquid.grid;
import orr_scene;
import orr_shaders.math;

struct Root
{
    Liquid* liquid;
    SceneRoot* scene;
    uint8_t* triangles;      // three corners each
    uint* triangle_count;
    uint producer;
    uint max_triangles;
    uint back;               // 1: from the second copy of the distances to the first
    float frame;             // s since the last frame
}
ORR_ROOT_INLINE(Root);

// Samples across a block, whose faces' corners lie in the cubes of samples from one before it.
static const uint BLOCK = 4;
static const uint CUBES = BLOCK + 1;
static const uint SAMPLES = BLOCK + 2;
// How far the water goes into the glass, in cells, where that is no more than half of the glass.
static const float INTO_GLASS = 0.6;

uint3 sample_counts(Liquid* l)
{
    return 2 * l.cells;
}

uint sample_index(Liquid* l, uint3 c)
{
    return index_in(sample_counts(l), c);
}

float3 sample_place(Liquid* l, float3 c)
{
    return l.origin + (c + 0.5) * 0.5 * l.cell;
}

// One of the two copies.
float* samples(Liquid* l, uint copy)
{
    return l.fine + copy * 8 * l.cell_count;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void refine(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint near = l.near[cell_index(l, c / 2)];
    float h = l.cell;
    float d = near == DEEP ? -0.5 * h : 2.0 * h;
    float3 p = sample_place(l, float3(c));
    if (near == NEAR_SURFACE && (p.y > l.rim || cavity(l, p) > -h))
        d = particle_distance(l, p, 1.75 * h, (0.62 * SPACING + 0.14) * h, 2.0 * h);
    l.fine[sample_index(l, c)] = d;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void smooth(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint3 n = sample_counts(l);
    uint a = sample_index(l, c);
    float* from = samples(l, root.back);
    float* to = samples(l, 1 - root.back);
    float d = from[a];
    if (all(c > 0) && all(c + 1 < n))
    {
        uint3 steps = steps_in(n);
        float sum = 0.0;
        [ForceUnroll]
        for (uint k = 0; k < 3; k++)
            sum += from[a - steps[k]] + from[a + steps[k]];
        d = 0.4 * d + 0.1 * sum;
    }
    to[a] = d;
}

// Carries the surface into the glass and ends the water there.
[shader("compute")]
[numthreads(4, 4, 4)]
void wall(uint3 c: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint a = sample_index(l, c);
    float* from = samples(l, root.back);
    float* to = samples(l, 1 - root.back);
    float3 p = sample_place(l, float3(c));
    float d = from[a];
    float inside = cavity(l, p);
    if (p.y < l.rim && inside < 0.5 * l.cell && inside > -2.5 * l.cell)
    {
        float3 n = cavity_normal(l, p);
        float reach = 0.5 * l.cell - inside;
        float v = value_at(from, sample_counts(l), (p + n * reach - l.origin) / (0.5 * l.cell) - 0.5);
        d = max(wall_distance(l, v, reach, n), -inside - min(INTO_GLASS * l.cell, 0.5 * l.wall));
    }
    to[a] = d;
}

uint local_sample(uint3 c)
{
    return index_in(uint3(SAMPLES), c);
}

uint local_cube(uint3 c)
{
    return index_in(uint3(CUBES), c);
}

// The block's edges: one from each of its samples along each axis.
static const uint EDGES = 3 * BLOCK * BLOCK * BLOCK;

void block_edge(uint e, out uint3 from, out uint3 along)
{
    uint k = e % 3;
    uint s = e / 3;
    from = uint3(s % BLOCK, (s / BLOCK) % BLOCK, s / (BLOCK * BLOCK)) + 1;
    along = uint3(k == 0 ? 1 : 0, k == 1 ? 1 : 0, k == 2 ? 1 : 0);
}

// Writes the triangles of a block, a thread each.
[shader("compute")]
[numthreads(64, 1, 1)]
void emit(uint3 id: SV_DispatchThreadID)
{
    Liquid* l = root.liquid;
    uint3 blocks = sample_counts(l) / BLOCK;
    uint index = id.x + id.y * 64 * 256;
    if (index >= blocks.x * blocks.y * blocks.z)
        return;
    uint3 block = uint3(index % blocks.x, (index / blocks.x) % blocks.y, index / (blocks.x * blocks.y));
    // No surface comes near the grid's outermost samples.
    if (any(block == 0) || any(block + 1 == blocks))
        return;
    uint3 first = block * BLOCK - 1;
    float d[SAMPLES * SAMPLES * SAMPLES];
    uint wet = 0;
    for (uint z = 0; z < SAMPLES; z++)
    {
        for (uint y = 0; y < SAMPLES; y++)
        {
            for (uint x = 0; x < SAMPLES; x++)
            {
                float v = l.fine[sample_index(l, first + uint3(x, y, z))];
                d[local_sample(uint3(x, y, z))] = v;
                wet += v < 0.0 ? 1 : 0;
            }
        }
    }
    if (wet == 0 || wet == SAMPLES * SAMPLES * SAMPLES)
        return;

    // The faces that cross an edge from one of the block's samples, and the cubes they join.
    static const uint NO_VERTEX = 0xff;
    uint8_t vertex[CUBES * CUBES * CUBES];
    for (uint i = 0; i < CUBES * CUBES * CUBES; i++)
        vertex[i] = uint8_t(NO_VERTEX);
    uint vertices = 0;
    uint quads = 0;
    for (uint e = 0; e < EDGES; e++)
    {
        uint3 c;
        uint3 along;
        block_edge(e, c, along);
        if ((d[local_sample(c)] < 0.0) == (d[local_sample(c + along)] < 0.0))
            continue;
        quads++;
        for (uint q = 0; q < 4; q++)
        {
            uint at = local_cube(c - along.zxy * (q & 1) - along.yzx * (q >> 1));
            if (uint(vertex[at]) == NO_VERTEX)
                vertex[at] = uint8_t(vertices++);
        }
    }
    if (quads == 0)
        return;
    ProducerBatch b = root.scene.batches[root.producer];
    uint triangle;
    InterlockedAdd(*root.triangle_count, quads * 2, triangle);
    uint first_vertex = alloc_vertices(b, vertices);
    if (first_vertex == NO_ROOM || triangle + quads * 2 > root.max_triangles)
        return;

    for (uint i = 0; i < CUBES * CUBES * CUBES; i++)
    {
        if (uint(vertex[i]) == NO_VERTEX)
            continue;
        uint3 c = uint3(i % CUBES, (i / CUBES) % CUBES, i / (CUBES * CUBES));
        float v[8];
        for (uint e = 0; e < 8; e++)
            v[e] = d[local_sample(c + corner(e))];
        // The mean of where the surface crosses the cube's edges.
        float3 sum = float3(0.0);
        float n = 0.0;
        for (uint e = 0; e < 8; e++)
        {
            [ForceUnroll]
            for (uint k = 0; k < 3; k++)
            {
                uint o = e | (1u << k);
                if (o == e || (v[e] < 0.0) == (v[o] < 0.0))
                    continue;
                float3 q = float3(corner(e));
                q[k] = v[e] / (v[e] - v[o]);
                sum += q;
                n += 1.0;
            }
        }
        float3 f = sum / n;
        // The distance's gradient there.
        float3 g = float3(0.0);
        for (uint e = 0; e < 8; e++)
            g += v[e] * corner_slope(f, corner(e));
        float3 p = sample_place(l, float3(first + c) + f);
        uint to = first_vertex + uint(vertex[i]);
        b.positions[to] = p;
        b.previous[to] = p - velocity_at(l, l.faces, p) * root.frame;
        b.attrs[to] = producer_attributes(safe_normalize(g), float2(0.0));
    }

    uint8_t* corners = root.triangles + triangle * 3;
    uint n = 0;
    for (uint e = 0; e < EDGES; e++)
    {
        uint3 c;
        uint3 along;
        block_edge(e, c, along);
        bool inside = d[local_sample(c)] < 0.0;
        if (inside == (d[local_sample(c + along)] < 0.0))
            continue;
        // Counter-clockwise about the edge, seen from its air end.
        uint3 one = inside ? along.zxy : along.yzx;
        uint3 two = inside ? along.yzx : along.zxy;
        uint8_t q[4] = { vertex[local_cube(c)], vertex[local_cube(c - one)], vertex[local_cube(c - one - two)],
                         vertex[local_cube(c - two)] };
        uint order[6] = { 0, 1, 2, 0, 2, 3 };
        for (uint i = 0; i < 6; i++)
            corners[n++] = q[order[i]];
    }
    for (uint t = 0; t < quads * 2; t += MAX_CLUSTER_TRIANGLES)
        emit_direct_cluster(b, min(quads * 2 - t, MAX_CLUSTER_TRIANGLES), vertices, first_vertex,
                            corners + t * 3, 0, index);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void begin()
{
    *root.triangle_count = 0;
}
