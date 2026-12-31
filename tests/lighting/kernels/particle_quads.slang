// A particle producer: per listed particle (center xyz, half edge w) a square facing `eye`, two
// triangles over four corners, each corner of vertex color `color` where the batch has the stream,
// `per_cluster` squares in a row to a cluster of topology 0; or for a point entry, one point of
// radius w, of that vertex color.
#include "orr_root.h"
import orr_scene.producer;
import orr_scene.tables;

struct Root
{
    SceneRoot* scene;
    float4* particles;
    float4 eye;
    float4 color;
    uint producer;
    uint count;
    uint per_cluster;
    uint _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    ProducerBatch b = root.scene.batches[root.producer];
    if (b.points != 0)
    {
        float4 p = root.particles[id.x];
        if (alloc_vertices(b, 1) == NO_ROOM)
            return;
        // As listed, so that points that share a cluster lie where the list puts them.
        uint v = id.x;
        b.positions[v] = p.xyz;
        b.radii[v] = p.w;
        if (b.colors != nullptr)
            b.colors[v] = producer_color_word(root.color);
        return;
    }
    uint first = alloc_vertices(b, 4 * root.per_cluster);
    if (first == NO_ROOM)
        return;
    float2 corners[4] = { float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0) };
    for (uint i = 0; i < root.per_cluster; i++)
    {
        float4 p = root.particles[id.x * root.per_cluster + i];
        float3 to_eye = normalize(root.eye.xyz - p.xyz);
        float3 right = normalize(cross(abs(to_eye.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), to_eye));
        float3 up = cross(to_eye, right);
        for (uint k = 0; k < 4; k++)
        {
            uint v = first + 4 * i + k;
            float2 c = corners[k];
            b.positions[v] = p.xyz + (right * c.x + up * c.y) * p.w;
            b.attrs[v] = producer_attributes(to_eye, c * 0.5 + 0.5);
            if (b.colors != nullptr)
                b.colors[v] = producer_color_word(root.color);
        }
    }
    emit_template_cluster(b, 0, first, 0, id.x);
}
