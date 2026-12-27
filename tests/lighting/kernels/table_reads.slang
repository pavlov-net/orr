// A frame's worth of reads of tables of many sizes.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.random;

struct Root
{
    float* out;
    half4* table;          // `side` cubed
    TextureIndex texture;
    SamplerIndex sampler;
    uint side;
    uint width;
    uint height;
    // Whether neighbors read neighboring places.
    uint coherent;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT_INLINE(Root);

float unit(uint h)
{
    return float(h >> 8) * (1.0 / 16777216.0);
}

bool outside(uint2 p)
{
    return any(p >= uint2(root.width, root.height));
}

void put(uint2 p, float v)
{
    root.out[p.y * root.width + p.x] = v;
}

float4 place(uint2 p)
{
    if (root.coherent != 0)
        return float4((float2(p) + 0.5) / float2(root.width, root.height), frac(float(p.x + p.y) * 0.0007), frac(float(p.x) * 0.0003 + float(p.y) * 0.0005));
    uint h = pcg(p.y * root.width + p.x);
    float4 u;
    for (int i = 0; i < 4; i++)
    {
        h = pcg(h);
        u[i] = unit(h);
    }
    return u;
}

[shader("compute")]
[numthreads(8, 4, 1)]
void table_none(uint3 id: SV_DispatchThreadID)
{
    if (!outside(id.xy))
        put(id.xy, dot(place(id.xy), float4(1.0)));
}

// One read the hardware filters.
[shader("compute")]
[numthreads(8, 4, 1)]
void table_2d(uint3 id: SV_DispatchThreadID)
{
    if (!outside(id.xy))
        put(id.xy, dot(root.texture.get<Texture2D<float4>>().SampleLevel(root.sampler.get(), place(id.xy).xy, 0.0), float4(1.0)));
}

[shader("compute")]
[numthreads(8, 4, 1)]
void table_3d(uint3 id: SV_DispatchThreadID)
{
    if (!outside(id.xy))
        put(id.xy, dot(root.texture.get<Texture3D<float4>>().SampleLevel(root.sampler.get(), place(id.xy).xyz, 0.0), float4(1.0)));
}

// A table of four inputs, its fourth in 8 layers stacked along the third: two reads.
[shader("compute")]
[numthreads(8, 4, 1)]
void table_4d(uint3 id: SV_DispatchThreadID)
{
    if (outside(id.xy))
        return;
    float4 u = place(id.xy);
    Texture3D<float4> t = root.texture.get<Texture3D<float4>>();
    float deep = float(root.side) / 8.0;
    float layer = u.w * 7.0;
    float at = floor(min(layer, 6.0));
    float z = (0.5 + u.z * (deep - 1.0)) / float(root.side);
    float4 a = t.SampleLevel(root.sampler.get(), float3(u.xy, z + at / 8.0), 0.0);
    float4 b = t.SampleLevel(root.sampler.get(), float3(u.xy, z + (at + 1.0) / 8.0), 0.0);
    put(id.xy, dot(lerp(a, b, layer - at), float4(1.0)));
}

// Eight loads from a buffer, mixed by hand.
[shader("compute")]
[numthreads(8, 4, 1)]
void table_buffer(uint3 id: SV_DispatchThreadID)
{
    if (outside(id.xy))
        return;
    uint n = root.side;
    float3 at = place(id.xy).xyz * float(n - 1);
    uint3 lo = min(uint3(at), n - 2);
    float3 t = at - float3(lo);
    float4 s = float4(0.0);
    [ForceUnroll]
    for (uint k = 0; k < 8; k++)
    {
        uint3 c = uint3(k & 1, k >> 1 & 1, k >> 2);
        float3 w = lerp(1.0 - t, t, float3(c));
        uint3 q = lo + c;
        s += w.x * w.y * w.z * float4(root.table[(q.z * n + q.y) * n + q.x]);
    }
    put(id.xy, dot(s, float4(1.0)));
}
