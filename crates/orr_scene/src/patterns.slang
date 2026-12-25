// The CLAS templates of the tessellation patterns: one thread per pattern and opacity
// writes its template build record, opaque templates first, over its vertices as the pattern lays
// them out on an equilateral triangle: a template's tree groups the triangles that lie together there.
#include "orr_root.h"
import orr_shaders.abi;
import orr_gpu.rtas;
import orr_scene.tessellation;

struct TemplatesRoot
{
    PatternTable* patterns;
    uint8_t* records;
    float3* positions;     // per vertex of the table's patterns, where its template has it
    uint* count;           // the build's record count
}
ORR_ROOT(TemplatesRoot);

[shader("compute")]
[numthreads(64, 1, 1)]
void templates(uint3 id: SV_DispatchThreadID)
{
    if (id.x == 0)
        *root.count = 2 * PATTERNS;
    if (id.x >= 2 * PATTERNS)
        return;
    PatternTable* table = root.patterns;
    PatternGpu p = table.patterns[id.x % PATTERNS];
    bool opaque = id.x < PATTERNS;
    float3* positions = root.positions + p.vertex_first;
    if (opaque)
    {
        uint3 q = pattern_factors(id.x);
        for (uint i = 0; i < p.vertex_count; i++)
        {
            float3 w = float3(pattern_weights(table.vertices[p.vertex_first + i], q)) / float(BARY_ONE);
            positions[i] = float3(w.y + 0.5 * w.z, 0.8660254 * w.z, 0.0);
        }
    }
    TemplateBuild r = TemplateBuild();
    r.cluster.cluster_id = 0;
    r.cluster.tri_count = p.tri_count;
    r.cluster.vertex_count = p.vertex_count;
    r.cluster.index_format = 1;
    r.cluster.base_geometry_and_flags = geometry_index_and_flags(0, GEOMETRY_NO_DUPLICATE_ANY_HIT | (opaque ? GEOMETRY_OPAQUE : 0));
    r.cluster.omm_index_format = 4;
    r.cluster.vertices = (uint64_t)positions;
    r.cluster.indices = (uint64_t)(table.triangles + 3 * p.tri_first);
    store((uint64_t)root.records, id.x, r);
}
