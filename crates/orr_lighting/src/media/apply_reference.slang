// Media apply of a reference view: the camera segment marched per pixel through the medium proxies
// and the smoke, composed with every pixel's radiance. A kernel of its own, so that no real-time
// view's holds the light sampling of its march.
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
    media_apply<Surface, Medium, Environment, true>(root, id.xy);
}
