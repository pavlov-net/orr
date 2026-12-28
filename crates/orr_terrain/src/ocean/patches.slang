// Emits the water's patches into a tessellated entry's patch batch: one thread per vertex of a
// block of cells, one workgroup per block. The blocks tile rings around the viewer's point, each
// ring's cells twice as wide as the last one's. A patch vertex lies over the rest surface by at
// least what a cell there bulges past a flat patch, so that no patch cuts below the surface its
// vertices are displaced onto and hides itself. Its uv is its chart point from the viewer's.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_scene.producer;
import orr_scene.tables;
import orr_terrain.ocean.waves;

struct Root
{
    SceneRoot* scene;
    OceanGpu* ocean;
    // Per block of a ring's cells: where it lies from the center, in half cells, its first vertex,
    // vertex count, first triangle and triangle count.
    PatchBlock* blocks;
    // Per vertex, its place in its block in half cells along x and z.
    uint8_t* vertices;
    // u8x3 per triangle, block-local.
    uint8_t* triangles;
    uint producer;
    // Of the first ring, then of every other one.
    uint inner_blocks;
    uint outer_blocks;
    // The first ring's, m.
    float cell;
    // How far a ring's inner border lies from the center, in its own cells.
    float hole;
    uint _pad;
}
ORR_ROOT(Root);

// A block of a ring's cells.
struct PatchBlock
{
    int x;
    int z;
    uint first_vertex;
    uint vertices;
    uint first_triangle;
    uint triangles;
}

static groupshared uint g_first;

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    ProducerBatch b = root.scene.patches[root.producer];
    uint i = group.x;
    bool inner = i < root.inner_blocks;
    uint ring = inner ? 0 : 1 + (i - root.inner_blocks) / root.outer_blocks;
    PatchBlock block = root.blocks[inner ? i : root.inner_blocks + (i - root.inner_blocks) % root.outer_blocks];
    if (thread == 0)
    {
        g_first = alloc_vertices(b, block.vertices);
        if (g_first != NO_ROOM)
            emit_direct_cluster(b, block.triangles, block.vertices, g_first, root.triangles + 3 * block.first_triangle, 0, ring);
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_first == NO_ROOM || thread >= block.vertices)
        return;
    OceanGpu* o = root.ocean;
    float half_cell = 0.5 * root.cell * float(1u << ring);
    uint8_t* v = root.vertices + 2 * (block.first_vertex + thread);
    float2 w = float2(int2(block.x, block.z) + int2(int(v[0]), int(v[1]))) * half_cell;
    float2 at = chart_from(o.center, o.curvature, w);
    ChartPoint r = chart_rest(o.center, o.curvature, at);
    // The width of the cells at the point, or more: the same from both rings on a border.
    float cell = max(max(abs(w.x), abs(w.y)) / root.hole, root.cell);
    float3 p = r.position + r.up * (0.5 * o.curvature * cell * cell);
    b.positions[g_first + thread] = p;
    b.attrs[g_first + thread] = producer_attributes(r.up, at);
    if (b.previous != nullptr)
        b.previous[g_first + thread] = mul(o.before, float4(p, 1.0));
}
