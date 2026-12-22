// Emits the water's patches into a tessellated entry's patch batch: one thread per ring copies
// the ring's vertices, placed around the center, and emits it with its own triangles. A patch
// vertex's uv is its position along x and z, which is where the displacement reads the ocean,
// and its previous position is its own: the surface point that rests there moved, not the patch.
#include "orr_root.h"
import orr_shaders.abi;
import orr_scene.producer;
import orr_scene.tables;

struct Root
{
    SceneRoot* scene;
    // Per vertex, its place from the center in cells along x and z.
    int2* vertices;
    // u8x3 per triangle, ring-local.
    uint8_t* triangles;
    // Per ring: first vertex, vertex count, first triangle, triangle count.
    uint4* rings;
    uint producer;
    uint count;
    // m
    float cell;
    float center_x;
    float center_z;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    ProducerBatch b = root.scene.patches[root.producer];
    uint4 ring = root.rings[id.x];
    uint first = alloc_vertices(b, ring.y);
    if (first == NO_ROOM)
        return;
    for (uint v = 0; v < ring.y; v++)
    {
        float2 xz = float2(root.center_x, root.center_z) + float2(root.vertices[ring.x + v]) * root.cell;
        float3 p = float3(xz.x, 0.0, xz.y);
        b.positions[first + v] = p;
        b.attrs[first + v] = producer_attributes(float3(0.0, 1.0, 0.0), xz);
        if (b.previous != nullptr)
            b.previous[first + v] = p;
    }
    emit_direct_cluster(b, ring.w, ring.y, first, root.triangles + 3 * ring.z, 0, id.x);
}
