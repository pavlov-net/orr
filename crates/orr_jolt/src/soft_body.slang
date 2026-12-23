// The surface of a soft body as the clusters of its producer entry, with normals that follow how it
// bends. One thread for each vertex; the first ones emit the clusters too.
#include "orr_root.h"
import orr_shaders.math;
import orr_scene;

struct SurfaceVertex
{
    uint vertex; // of the soft body
    float2 uv;
}

struct SurfaceCluster
{
    uint first_vertex;
    uint vertex_count;
    uint first_triangle;
    uint triangle_count;
}

struct Root
{
    SceneRoot* scene;
    float3* positions;         // the soft body's vertices, in the entry's space
    float3* previous;          // last frame
    SurfaceVertex* vertices;   // of the first cluster, then of the next
    SurfaceCluster* clusters;
    uint8_t* triangles;        // u8x3 per triangle, corners in its cluster
    uint* first_face;          // for each vertex of the soft body, and one more: into `faces`
    uint2* faces;              // the other two corners of each triangle at the vertex, in its winding
    uint producer;
    uint vertex_count;
    uint cluster_count;
    uint _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    ProducerBatch b = root.scene.batches[root.producer];
    // Nothing else emits into the entry, so its vertices start at 0.
    if (i == 0)
        alloc_vertices(b, root.vertex_count);
    if (i < root.cluster_count)
    {
        SurfaceCluster k = root.clusters[i];
        emit_direct_cluster(b, k.triangle_count, k.vertex_count, k.first_vertex,
                            root.triangles + 3 * k.first_triangle, 0, 0);
    }
    if (i >= root.vertex_count)
        return;
    SurfaceVertex v = root.vertices[i];
    float3 at = root.positions[v.vertex];
    float3 normal = float3(0.0);
    for (uint f = root.first_face[v.vertex]; f < root.first_face[v.vertex + 1]; f++)
    {
        uint2 others = root.faces[f];
        normal += cross(root.positions[others.x] - at, root.positions[others.y] - at);
    }
    b.positions[i] = at;
    b.previous[i] = root.previous[v.vertex];
    b.attrs[i] = producer_attributes(unit_direction(normal), v.uv);
}
