// Bakes the linked environment at the scene's first focus into lighting's map.
#include "orr_root.h"
import orr_lighting.environment;
// A linked environment may test the mask, whose constant is part of the kernel's interface.
import orr_lighting.specialize;

extern struct Environment : IEnvironment = EnvironmentMap;

ORR_ROOT(BakeRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID, uint lane: SV_GroupIndex, uint3 group: SV_GroupID)
{
    bake_environment<Environment>(root, id.xy, lane, group.y * (root.size / 8) + group.x);
}
