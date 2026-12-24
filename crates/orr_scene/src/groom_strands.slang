// Writes the strands of a groom's section into the batch of the strand entry that draws them, one
// thread per strand.
//
// `strands` writes what no pose changes, once after the entry is set: uvs, colors and segments.
// `points` writes positions and radii: once for strands at rest, every frame for others, with last
// frame's positions. The radii of strands that the consumer moves never change. Strands whose
// palette isn't written wait at rest, and nothing shows them. The entry's BLAS holds them there,
// since it is built once and then only updated.
#include "orr_root.h"
import orr_pack.groom;
import orr_shaders.abi;
import orr_shaders.math;
import orr_scene.producer;
import orr_scene.tables;
import orr_scene.visibility;

struct GroomRoot
{
    SceneRoot* scene;
    uint* strands;          // the section's: where each strand's vertices start in the groom
    StrandVertex* vertices; // the section's, as uvs, colors and skin
    float2* uvs;            // per vertex with `vertex_uv`, else per strand
    uint2* colors;          // null without
    uint2* skin;            // per vertex with `vertex_skin`, else per strand; null without
    float3* points;         // the section's, where the consumer has them; null without
    float3* previous;       // the same, last frame's
    uint entry;
    uint strand_count;
    uint vertex_count;
    uint vertex_uv;
    uint vertex_skin;
    uint palette_group;
    uint palette_first;
    uint joint_count;       // 0: without a palette
    uint fresh;             // the entry's first fill
    uint _pad0;
    uint64_t _pad1;
}
ORR_ROOT(GroomRoot);

[shader("compute")]
[numthreads(64, 1, 1)]
void strands(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    uint k = grid_index(group) * 64 + thread;
    if (k >= root.strand_count)
        return;
    ProducerBatch b = root.scene.batches[root.entry];
    uint first = root.strands[0];
    uint end = root.strands[k + 1] - first;
    for (uint v = root.strands[k] - first; v < end; v++)
    {
        b.attrs[v] = producer_attributes(float3(0.0, 1.0, 0.0), root.uvs[root.vertex_uv != 0 ? v : k]);
        if (root.colors != nullptr)
            b.colors[v] = root.colors[v];
        if (v + 1 < end)
        {
            b.segments[v - k] = v;
            b.segment_user[v - k] = k;
        }
    }
}

// The first thread also writes the counts.
[shader("compute")]
[numthreads(64, 1, 1)]
void points(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    uint k = grid_index(group) * 64 + thread;
    ProducerBatch b = root.scene.batches[root.entry];
    bool shown = palette_shown(root.scene, root.palette_group, root.palette_first, root.joint_count);
    if (k == 0)
    {
        *b.vertex_count = shown ? root.vertex_count : 0;
        *b.segment_count = shown ? root.vertex_count - root.strand_count : 0;
    }
    if (k >= root.strand_count || (!shown && root.fresh == 0))
        return;
    uint first = root.strands[0];
    uint start = root.strands[k] - first;
    uint end = root.strands[k + 1] - first;
    if (root.points != nullptr)
    {
        for (uint i = start; i < end; i++)
        {
            b.positions[i] = root.points[i];
            b.previous[i] = root.previous[i];
            if (root.fresh != 0)
                b.radii[i] = root.vertices[i].radius;
        }
        return;
    }
    if (root.joint_count == 0 || !shown)
    {
        for (uint i = start; i < end; i++)
        {
            StrandVertex v = root.vertices[i];
            b.positions[i] = v.position;
            b.radii[i] = v.radius;
        }
        return;
    }
    GroupGpu* palette = root.scene.groups + root.palette_group;
    // A palette last frame did not write takes this frame's for its motion.
    bool moved = palette_written(palette.previous, root.palette_first, root.joint_count);
    float3x4 now = float3x4(0.0);
    float3x4 before = float3x4(0.0);
    float widening = 1.0;
    for (uint i = start; i < end; i++)
    {
        if (i == start || root.vertex_skin != 0)
        {
            StrandInfluence s = strand_influence(root.skin, root.vertex_skin != 0 ? i : k);
            now = palette_blend(palette, root.palette_first, root.joint_count, s.joints, s.weights, false);
            before = moved ? palette_blend(palette, root.palette_first, root.joint_count, s.joints, s.weights, true) : now;
            // The mean scale of the pose, as the cook scales the widths of strands that hold still.
            float3x3 m = affine_linear(now);
            widening = sqrt((dot(m[0], m[0]) + dot(m[1], m[1]) + dot(m[2], m[2])) / 3.0);
        }
        StrandVertex v = root.vertices[i];
        float3 at = transform_point(now, v.position);
        float radius = v.radius * widening;
        // A coordinate that is no number would take segments out of the BLAS, which no update may do.
        bool posed = all(isfinite(at)) && isfinite(radius);
        b.positions[i] = posed ? at : v.position;
        b.radii[i] = posed ? radius : 0.0;
        b.previous[i] = transform_point(before, v.position);
    }
}
