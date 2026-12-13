#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.packing;
import orr_color.luminance;
import orr_scene.view;
import orr_scene.gbuffer;
import orr_lighting.path;
import orr_lighting.path.common;
import orr_lighting.rays;
import orr_lighting.specialize;

export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(PathRoot);

// Adds the light of the view's split pixels' companions to their texels, an entry a thread
// (`CompanionList`): the thread of a pixel's first companion sums them all.
[shader("compute")]
[numthreads(RAY_GROUP, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (!may(MAY_DISPERSION))
        return;
    PathRoot r = root;
    CompanionList* list = r.launch.companions;
    uint item = list_index(group, lane);
    if (item >= list.resolve.count)
        return;
    uint word = list.entries[item].x;
    if (!companion_first(word))
        return;
    float3 lit = float3(0.0);
    for (uint i = 0; i < companion_count(word); i++)
        lit += unpack_signed9e5(list.entries[item + i].y);
    uint2 pixel = item_pixel(r, companion_item(word));
    RWTexture2D<float4> target = r.radiance.get<RWTexture2D<float4>>();
    float4 texel = target[pixel];
    texel.rgb = quantize_half(apply_hdr_ceiling(texel.rgb + lit), 0.5);
    target[pixel] = texel;
    // A pixel with no frosted-glass pass keeps its own luminance in the layer memory. A split
    // path's camera ray is never a thin lens's, which runs only in the reference.
    if (frost_pass(r))
    {
        float depth = traces_primary(r) ? 0.0 : r.gbuffer.depth.get<Texture2D<float>>().Load(int3(pixel, 0));
        if (!frosted_twice(r, pixel, depth > 0.0))
            r.layers[pixel.y * r.gbuffer.extent.x + pixel.x].background = guide_luminance(texel.rgb);
    }
}
