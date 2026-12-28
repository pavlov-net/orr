// A stand-in for a denoiser where there is none: the traced image under its transparency layer,
// dimmed.
#include "orr_root.h"
import orr_shaders.abi;

struct Root
{
    TextureIndex color;        // pre-exposed radiance
    TextureIndex transparency; // the premultiplied layer over it, or NONE
    RWImage2D<float4> output;
    float dim;
    uint width;
    uint height;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.width || id.y >= root.height)
        return;
    float3 color = root.color.get<Texture2D<float4>>().Load(int3(id.xy, 0)).rgb;
    if (root.transparency.index != IMAGE_NONE)
    {
        float4 layer = root.transparency.get<Texture2D<float4>>().Load(int3(id.xy, 0));
        color = layer.rgb + (1.0 - layer.a) * color;
    }
    root.output.get()[id.xy] = float4(color * root.dim, 1.0);
}
