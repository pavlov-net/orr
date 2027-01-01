// Depth and motion as an image warped by a distortion field shows them, for frame generation that
// takes no such field.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;

struct Root
{
    // RG is the UV offset from a presented pixel to its undistorted position, BA the reverse.
    TextureIndex field;
    TextureIndex depth;
    TextureIndex motion;
    WImage2D<float> warped_depth;
    WImage2D<float2> warped_motion;
    // Of the depth and the motion.
    uint width;
    uint height;
    uint _pad;
}
ORR_ROOT_INLINE(Root);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint2 p: SV_DispatchThreadID)
{
    uint2 extent = uint2(root.width, root.height);
    if (any(p >= extent))
        return;
    Texture2D<float4> field = root.field.get<Texture2D<float4>>();
    uint2 field_extent;
    field.GetDimensions(field_extent.x, field_extent.y);
    float2 shown = (float2(p) + 0.5) / float2(extent);
    float2 rendered = shown + load_bilinear(field, field_extent, shown * float2(field_extent)).xy;
    int3 texel = int3(clamp(int2(floor(rendered * float2(extent))), 0, int2(extent) - 1), 0);
    float2 before = rendered + root.motion.get<Texture2D<float2>>().Load(texel);
    before += load_bilinear(field, field_extent, before * float2(field_extent)).zw;
    root.warped_depth.store(p, root.depth.get<Texture2D<float>>().Load(texel));
    root.warped_motion.store(p, before - shown);
}
