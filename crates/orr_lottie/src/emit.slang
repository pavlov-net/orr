// Emits a frame's clusters into a producer's batch: a thread per cluster copies its vertices.
#include "orr_root.h"
import orr_shaders;
import orr_scene;

/// A corner of the frame's solids, in the space of the player's transform.
struct VertexGpu
{
    float3 position;
    float u;
    float3 previous; ///< where it was at the frame shown before
    float v;
    float3 normal;
    uint _pad0;
    float4 color;    ///< linear, with the opacity
}

struct ClusterGpu
{
    uint8_t* triangles;  ///< u8x3 corners each
    uint first_vertex;   ///< in `Root.vertices`
    uint16_t vertex_count;
    uint16_t tri_count;
}

struct Root
{
    SceneRoot* scene;
    VertexGpu* vertices;
    ClusterGpu* clusters;
    uint producer;       ///< its entry
    uint cluster_count;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.cluster_count)
        return;
    ProducerBatch b = root.scene.batches[root.producer];
    ClusterGpu c = root.clusters[id.x];
    uint count = uint(c.vertex_count);
    uint first = alloc_vertices(b, count);
    if (first == NO_ROOM)
        return;
    for (uint i = 0; i < count; i++)
    {
        VertexGpu v = root.vertices[c.first_vertex + i];
        b.positions[first + i] = v.position;
        b.previous[first + i] = v.previous;
        b.attrs[first + i] = producer_attributes(v.normal, float2(v.u, v.v));
        b.colors[first + i] = producer_color_word(v.color);
    }
    emit_direct_cluster(b, uint(c.tri_count), count, first, c.triangles, 0, id.x);
}
