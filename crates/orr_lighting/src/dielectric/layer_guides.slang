// The layer guide dispatch: per pixel of the listed tiles, the first dielectric or presence
// layer before the opaque depth and its guide, and the tiles its frosted-glass term reads.
#include "orr_root.h"
import orr_lighting.path;
import orr_lighting.dielectric;
import orr_lighting.guides;
import orr_lighting.specialize;
import orr_scene.surface;

extern struct Surface : ISurfaces = StandardSurface;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(PathRoot);

// Two workgroups per listed tile, its upper and lower half.
[shader("compute")]
[numthreads(LAYER_GROUP_X, LAYER_GROUP_Y, 1)]
void main(uint3 group: SV_GroupID, uint3 id: SV_GroupThreadID, uint thread: SV_GroupIndex)
{
    uint2 pixel;
    uint frost = 0;
    if (layer_group_pixel(root, group, id.xy, pixel))
        frost = layer_guide_body<Surface>(root, pixel, thread);
    if (may(MAY_FROST))
        mark_blurred(root.layers, root.gbuffer.extent, pixel, frost);
}
