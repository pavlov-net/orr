// Changes an edit of a mesh with elements: `lift_rows` lifts its element rows
// `first..first + count` of `SceneRoot.elements` by `lift`; `lift_shape` lifts the vertices of
// each of its groups whose mesh is the one row `first` names, a private shape mesh, by `lift` in
// that mesh's space.
#include "orr_root.h"
import orr_pack.mesh;
import orr_scene.tables;

struct Root
{
    SceneRoot* scene;
    EditGroupGpu* groups;
    uint first;
    uint count;
    float lift;
    uint _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void lift_rows(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    root.scene.elements[root.first + id.x].placement[1][3] += root.lift;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void lift_shape(uint3 id: SV_DispatchThreadID)
{
    EditGroupGpu g = root.groups[id.x];
    if (g.mesh != root.scene.elements[root.first].mesh)
        return;
    MeshGpu* mesh = root.scene.meshes + g.mesh;
    uint8_t* page = (uint8_t*)mesh_page(root.scene, mesh, g.page);
    PageHeader h = load_page_header(page);
    float step = mesh.position_step;
    for (uint k = 0; k < g.cluster_count; k++)
    {
        Cluster c = load_cluster(page, g.first_cluster + k);
        for (uint i = 0; i < c.vertex_count; i++)
        {
            float3 p = load_position(page, h, c, i, step);
            store_position(page, h, c, i, p + float3(0.0, root.lift, 0.0), step);
        }
    }
}
