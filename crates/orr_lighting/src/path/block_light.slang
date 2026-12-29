// Gives each block of pixels the light its full path took for all of them (LIGHT_WALKS_APART).
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.packing;
import orr_scene.view;
import orr_lighting.path;
import orr_lighting.path.common;

ORR_ROOT_INLINE(PathRoot);

// The full path's own pixel takes the light of the others, up to the HDR ceiling. What the ceiling
// leaves goes to the others in equal parts, so the block is as bright as if each had taken its own.
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    PathRoot r = root;
    uint2 block = id.xy;
    if (any(block >= path_blocks(r)))
        return;
    uint2 full = block_pixel(r, block);
    BlockLight kept = block_light(r, full);
    uint others = block_size(r, full) - 1;
    if ((all(kept.light == 0.0) && kept.background == 0.0) || others == 0)
        return;
    RWTexture2D<float4> radiance = r.radiance.get();
    float4 texel = radiance[full];
    float3 whole = texel.rgb + float(others) * kept.light;
    float3 held = apply_hdr_ceiling(whole);
    radiance[full] = float4(quantize_half(held, 0.5), texel.a);
    float3 left = (whole - held) / float(others);
    bool frosts = (r.dielectric_flags & DIELECTRIC_FROST) != 0;
    uint2 corner = block * r.block;
    uint2 end = min(corner + r.block, r.gbuffer.extent);
    for (uint y = corner.y; y < end.y; y++)
    {
        for (uint x = corner.x; x < end.x; x++)
        {
            uint2 pixel = uint2(x, y);
            if (all(pixel == full))
                continue;
            if (any(left != 0.0))
                add_radiance(r, pixel, left);
            if (frosts)
                layer_backgrounds(r.layers, r.gbuffer.extent)[y * r.gbuffer.extent.x + x] += kept.background;
        }
    }
}
