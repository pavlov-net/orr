// A particle producer: per listed particle (center xyz, half edge w) one cluster of a square
// facing `eye`, emitted as topology 0 (two triangles over four corners), each corner of vertex
// color `color` where the batch has the stream; or for a point entry, one point of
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
    uint64_t _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    ProducerBatch b = root.scene.batches[root.producer];
    float4 p = root.particles[id.x];
    if (b.points != 0)
    {
        uint v = alloc_vertices(b, 1);
        if (v == NO_ROOM)
            return;
        b.positions[v] = p.xyz;
        b.radii[v] = p.w;
        if (b.colors != nullptr)
            b.colors[v] = producer_color_word(root.color);
        return;
    }
    uint first = alloc_vertices(b, 4);
    if (first == NO_ROOM)
        return;
    float3 to_eye = normalize(root.eye.xyz - p.xyz);
    float3 right = normalize(cross(abs(to_eye.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), to_eye));
    float3 up = cross(to_eye, right);
    float2 corners[4] = { float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0) };
    for (uint k = 0; k < 4; k++)
    {
        float2 c = corners[k];
        b.positions[first + k] = p.xyz + (right * c.x + up * c.y) * p.w;
        b.attrs[first + k] = producer_attributes(to_eye, c * 0.5 + 0.5);
        if (b.colors != nullptr)
            b.colors[first + k] = producer_color_word(root.color);
    }
    emit_template_cluster(b, 0, first, 0, id.x);
}
