// Accumulates a still view's radiance over frames, in a scene-referred hook or after the view: adds
// this frame's radiance, divided by its pre-exposure, into a per-pixel running sum.
#include "orr_root.h"
import orr_shaders.abi;
import orr_scene.view;

struct Root
{
    ViewConstants* view;
    float4* sum;               // one texel per pixel, rows of `width`; RGB
    // Null, or readback memory that the sum is copied into after this frame's add.
    float4* capture;
    // The hook's image: pre-exposed radiance, which becomes the mean; IMAGE_NONE after the view.
    RWImage2D<float4> image;
    TextureIndex radiance;     // the view's pre-exposed radiance; IMAGE_NONE in a hook
    uint width;
    uint height;
    uint frames;               // frames already in `sum`; 0 starts over
    uint _pad0;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.width || id.y >= root.height)
        return;
    ViewConstants v = *root.view;
    float exposure = v.exposure[v.exposure_slot].pre_exposure;
    float4 c;
    bool hooked = root.image.index != IMAGE_NONE;
    if (hooked)
        c = root.image.get()[id.xy];
    else
        c = root.radiance.get<Texture2D<float4>>().Load(int3(id.xy, 0));
    uint i = id.y * root.width + id.x;
    float3 sum = c.rgb / exposure + (root.frames == 0 ? float3(0.0) : root.sum[i].rgb);
    root.sum[i] = float4(sum, 0.0);
    if (root.capture != nullptr)
        root.capture[i] = float4(sum, 0.0);
    if (hooked)
        root.image.get()[id.xy] = float4(sum / float(root.frames + 1) * exposure, c.a);
}
