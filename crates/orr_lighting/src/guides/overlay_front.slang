// A view's overlay front words: cleared before the frame's layer guides, resolved into
// its front depth, motion and weight after the transparency point.
#include "orr_root.h"
import orr_lighting.guides;
import orr_shaders.abi;
import orr_lighting.path;
import orr_scene.gbuffer;

ORR_ROOT(OverlayFrontRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void clear(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.width && id.y < root.height)
        root.words[id.y * root.width + id.x] = 0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void resolve(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.width || id.y >= root.height)
        return;
    uint64_t word = root.words[id.y * root.width + id.x];
    root.depth.store(id.xy, overlay_front_depth(word));
    root.motion.store(id.xy, overlay_front_motion(word));
    float layer = overlay_front_weight(word);
    float overlay = root.overlay.index != IMAGE_NONE ? root.overlay.get<Texture2D<float4>>().Load(int3(id.xy, 0)).a : 0.0;
    // Fragments move along their motion, not with the surface behind.
    if (word != 0 && layer == 0.0 && overlay >= 0.5 && root.turning != nullptr && root.turning[0] != 0)
        drop_turn(root.turning, root.width, id.xy);
    root.weight.store(id.xy, word != 0 ? layer + overlay - layer * overlay : 0.0);
}
