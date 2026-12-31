// Whether a mip of a layer of two textures of one shape reads the same.
#include "orr_root.h"
import orr_shaders.abi;

[Host] static const uint SHAPE_2D = 0;
[Host] static const uint SHAPE_ARRAY = 1;

struct Root
{
    uint* differs;          // written 1 where a texel does
    TextureIndex texture;
    TextureIndex want;
    SamplerIndex nearest;
    uint shape;             // SHAPE_2D, SHAPE_ARRAY or else a cube
    uint mip;
    uint layer;
    uint width;
    uint height;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

float4 texel(TextureIndex t, uint2 at)
{
    if (root.shape == SHAPE_2D)
        return t.get<Texture2D<float4>>().Load(int3(at, root.mip));
    if (root.shape == SHAPE_ARRAY)
        return t.get<Texture2DArray<float4>>().Load(int4(at, root.layer, root.mip));
    float2 p = 2.0 * (float2(at) + 0.5) / float2(root.width, root.height) - 1.0;
    float side = (root.layer & 1) == 0 ? 1.0 : -1.0;
    uint axis = root.layer / 2;
    float3 dir = axis == 0 ? float3(side, p) : axis == 1 ? float3(p.x, side, p.y) : float3(p, side);
    return t.get<TextureCube<float4>>().SampleLevel(root.nearest.get(), dir, root.mip);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < uint2(root.width, root.height)) && any(texel(root.texture, id.xy) != texel(root.want, id.xy)))
        *root.differs = 1;
}
