#include "orr_root.h"

struct PatchVertex
{
    float3 position;
    float3 normal;
}

struct Root
{
    PatchVertex* vertices;
    uint side;
    float step;
}
ORR_ROOT(Root);

[ForwardDifferentiable]
float3 displaced(float2 uv)
{
    float3 base = float3(uv.x, 0.0, uv.y);
    float3 normal = normalize(float3(0.4 * (uv.x - 0.5), 1.0, -0.3 * (uv.y - 0.5)));
    float height = 0.05 * sin(9.0 * uv.x) * cos(7.0 * uv.y);
    return base + height * normal;
}

float3 patch_difference(float2 uv, float2 e, float3 center, float coordinate)
{
    if (coordinate >= root.step && coordinate <= 1.0 - root.step)
        return displaced(uv + e) - displaced(uv - e);
    float s = coordinate < root.step ? 1.0 : -1.0;
    return s * (4.0 * displaced(uv + s * e) - displaced(uv + 2.0 * s * e) - 3.0 * center);
}

float2 patch_uv(uint i)
{
    return float2(i % root.side, i / root.side) / float(root.side - 1);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void stencil(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= root.side * root.side)
        return;
    float2 uv = patch_uv(id.x);
    float3 center = displaced(uv);
    float3 du = patch_difference(uv, float2(root.step, 0.0), center, uv.x);
    float3 dv = patch_difference(uv, float2(0.0, root.step), center, uv.y);
    PatchVertex vertex = { center, normalize(cross(dv, du)) };
    root.vertices[id.x] = vertex;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void forward(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= root.side * root.side)
        return;
    float2 uv = patch_uv(id.x);
    var du = fwd_diff(displaced)(diffPair(uv, float2(1.0, 0.0)));
    float3 dv = fwd_diff(displaced)(diffPair(uv, float2(0.0, 1.0))).d;
    PatchVertex vertex = { du.p, normalize(cross(dv, du.d)) };
    root.vertices[id.x] = vertex;
}
