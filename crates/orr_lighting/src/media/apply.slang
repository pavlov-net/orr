// Media apply: the froxels' in-scatter and transmittance and a march through the medium proxies
// the pixel's ray crosses, composed with every pixel's radiance.
#include "orr_root.h"
import orr_lighting.environment;
import orr_lighting.media;
import orr_scene.surface;
import orr_lighting.camera_media;

extern struct Surface : ISurfaces = StandardSurface;
extern struct Medium : IMedium = NoMedium;
extern struct Environment : IEnvironment = EnvironmentMap;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT(MediaApplyRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    media_apply<Surface, Medium, Environment, false>(root, id.xy);
}
