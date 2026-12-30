// A view's light past the scene's `near_range`: `main` writes the aerial-perspective LUT, each
// column's in-scatter and transmittance to the view's `ap_range`; `far_light_main` what each far
// shell sends, unshadowed; and `far_integrate_main` what geometry blocks of that along each froxel
// column, from what `far_shadow.slang` traced.
#include "orr_root.h"
import orr_lighting.environment;
import orr_lighting.media;
import orr_lighting.froxels;

extern struct Medium : IMedium = NoMedium;
extern struct Environment : IEnvironment = EnvironmentMap;

ORR_ROOT(FroxelRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    aerial_build<Medium>(root, id.xy);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void far_light_main(uint3 id: SV_DispatchThreadID)
{
    far_light<Medium, Environment>(root, id.xy);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void far_integrate_main(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < root.volume.grid.xy))
        far_integrate(root, id.xy);
}
