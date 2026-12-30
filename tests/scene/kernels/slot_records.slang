// What kernels read of the copies in the instance slots from `first` on.
#include "orr_root.h"
import orr_scene.tables;

struct Root
{
    SceneRoot* scene;
    InstanceGpu* out;
    uint first;
    uint count;
    uint64_t _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.count)
        root.out[id.x] = slot_record(root.scene, root.first + id.x);
}
