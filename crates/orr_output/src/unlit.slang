// An unlit view's image: each pixel's base color from the G-buffer, at paper white, into the
// radiance in Rec.2020 and into the display-linear image in the display's primaries. The
// G-buffer is at the output extent.
#include "orr_root.h"
import orr_shaders.abi;
import orr_scene.gbuffer;
import orr_scene.material;
import orr_scene.view;
import orr_output.display;

struct Root
{
    ViewConstants* view;
    GBufferGpu* gbuffer;
    StorageImageIndex radiance;
    StorageImageIndex linear;
    uint width;
    uint height;
    // ENCODING_* of the display the linear image is composed to.
    uint encoding;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    GSurface s = load_gsurface(root.view, root.gbuffer, id.xy);
    float3 c = s.material == MATERIAL_NONE ? 0.0 : s.bsdf.base_color;
    root.radiance.get<RWTexture2D<float4>>()[id.xy] = float4(c, 1.0);
    root.linear.get<RWTexture2D<float4>>()[id.xy] = float4(display_from_rec2020(c, root.encoding), 1.0);
}
