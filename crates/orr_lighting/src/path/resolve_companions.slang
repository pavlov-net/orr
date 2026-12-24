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
    float3 walked = float3(0.0);
    for (uint i = 0; i < companion_count(word); i++)
    {
        uint4 gathered = *companion_own(list, list.entries[item + i].y);
        lit += asfloat(gathered.xyz);
        walked += unpack_signed9e5(gathered.w);
    }
    uint2 pixel = item_pixel(r, companion_item(word));
    float3 texel = add_radiance(r, pixel, lit);
    // A pixel with no frosted-glass pass keeps its own luminance in the layer memory. A split
    // path's camera ray is never a thin lens's, which runs only in the reference.
    bool own = true;
    if (frost_pass(r))
    {
        float depth = traces_primary(r) ? 0.0 : r.gbuffer.depth.get<Texture2D<float>>().Load(int3(pixel, 0));
        own = !frosted_twice(r, pixel, depth > 0.0);
        if (own)
            r.layers[pixel.y * r.gbuffer.extent.x + pixel.x].background = guide_luminance(texel);
    }
    // A full path's companions take the light of manifold walks for the pixels it did.
    if (walks_for_block(r))
    {
        BlockLight kept = block_light(r, pixel);
        kept.light += walked;
        if (own)
            kept.background += guide_luminance(walked);
        store_block_light(r, pixel, kept);
    }
}
