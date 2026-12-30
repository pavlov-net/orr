// Lays a frame's transparency over its radiance, after a denoiser that takes none has brought that
// to output resolution.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.packing;

struct Root
{
    // Premultiplied color with coverage in alpha, at render resolution and jittered with it.
    TextureIndex overlay;
    RWImage2D<float4> radiance;
    uint render_width;
    uint render_height;
    uint output_width;
    uint output_height;
    // Render pixels: a pixel's sample is at its center minus this.
    float jitter_x;
    float jitter_y;
}
ORR_ROOT_INLINE(Root);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint2 p: SV_DispatchThreadID)
{
    uint2 render = uint2(root.render_width, root.render_height);
    uint2 output = uint2(root.output_width, root.output_height);
    if (any(p >= output))
        return;
    Texture2D<float4> overlay = root.overlay.get<Texture2D<float4>>();
    float2 scale = float2(render) / float2(output);
    float2 at = (float2(p) + 0.5) * scale + float2(root.jitter_x, root.jitter_y) - 0.5;
    float2 corner = floor(at);
    float2 w = at - corner;
    float4 over = 0.0;
    [ForceUnroll]
    for (uint i = 0; i < 4; ++i)
    {
        int2 o = int2(i & 1, i >> 1);
        float2 share = lerp(1.0 - w, w, float2(o));
        int2 texel = clamp(int2(corner) + o, 0, int2(render) - 1);
        over += overlay.Load(int3(texel, 0)) * (share.x * share.y);
    }
    RWTexture2D<float4> radiance = root.radiance.get();
    float3 color = over.rgb + radiance[p].rgb * (1.0 - over.a);
    radiance[p] = float4(quantize_half(color, 0.5), 1.0);
}
