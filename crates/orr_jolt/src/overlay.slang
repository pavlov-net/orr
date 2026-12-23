// Puts the drawn debug geometry on a view's display-linear image, faint where the scene hides it.
#include "orr_root.h"
import orr_shaders.abi;
import orr_color.primaries;
import orr_color.transfer;
import orr_scene.view;

struct Overlay
{
    TextureIndex color;
    TextureIndex depth;
    TextureIndex scene_depth;
    TextureIndex source;
    WImage2D<float4> image;
    uint width;
    uint height;
    uint primaries; // PRIMARIES_*, the image's
    ViewConstants* view;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT_INLINE(Overlay);

static const float HIDDEN = 0.2;
// Cooked surfaces lie this close to the shapes made for them, as a part of their distance.
static const float SURFACE = 1.0 / 512.0;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    int2 at = int2(id.xy);
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    float4 color = root.color.get<Texture2D<float4>>().Load(int3(at, 0));
    if (color.a == 0.0)
        return;
    // Each pixel has the depth of the nearest sample of the scene, which may be off its center. The
    // farthest of the depths around it is behind any point of a surface at the pixel.
    Texture2D<float> scene = root.scene_depth.get<Texture2D<float>>();
    // At least half of the distance between two samples.
    int reach = int((root.height + 2 * root.view.extent.y - 1) / (2 * root.view.extent.y));
    int2 last = int2(root.width, root.height) - 1;
    float farthest = 1.0;
    for (int i = 0; i < 9; i++)
    {
        int2 step = int2(i % 3, i / 3) - 1;
        farthest = min(farthest, scene.Load(int3(clamp(at + step * reach, 0, last), 0)));
    }
    float depth = root.depth.get<Texture2D<float>>().Load(int3(at, 0));
    if (depth * (1.0 + SURFACE) < farthest)
        color.a *= HIDDEN;
    float3 linear = srgb_decode(color.rgb);
    if (root.primaries == PRIMARIES_REC2020)
        linear = mul(REC709_TO_REC2020, linear);
    float4 under = root.source.get<Texture2D<float4>>().Load(int3(at, 0));
    root.image.store(id.xy, float4(lerp(under.rgb, linear, color.a), under.a));
}
