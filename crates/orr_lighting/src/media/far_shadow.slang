// The shadow rays of a view's far shadows: the share of each of their lights, and of the light the
// medium scattered before, that reaches each far shell of each froxel column.
#include "orr_root.h"
import orr_lighting.environment;
import orr_lighting.media;
import orr_scene.surface;
import orr_lighting.froxels;

extern struct Surface : ISurfaces = StandardSurface;
extern struct Medium : IMedium = NoMedium;
extern struct Environment : IEnvironment = EnvironmentMap;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT(FroxelRoot);

[shader("compute")]
[numthreads(8, 4, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < root.volume.grid.xy))
        far_trace<Surface, Medium, Environment>(root, id);
}
