// The path tracer's stages that shade a surface of any material, as none of its other kernels do:
// the callable of a debug view of a path's first vertex alone, whose G-buffer may hold any, and
// the one of the reference's gather of its map of caustic photons, which evaluates the BSDF a
// vertex of any kernel hands it. It exports no `BSDF_CLASS`.
#include "orr_root.h"
import orr_shaders.pipeline;
import orr_scene.surface;
import orr_lighting.path;
import orr_lighting.path.vertex;

extern struct Surface : ISurfaces = StandardSurface;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(PathRoot);

[shader("callable")]
void first_view(inout Payload p)
{
    path_first_view<Surface>(root, launch_index().x);
}

[shader("callable")]
void map_gather(inout MapGatherCall c)
{
    path_map_gather(root, launch_index().x, c);
}
