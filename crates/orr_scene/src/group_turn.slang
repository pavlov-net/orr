// Turns the buffers of the transform groups whose kernels write all their transforms each frame: the
// one that has been spare the longest takes this frame's.
#include "orr_root.h"
import orr_scene.tables;
import orr_scene.visibility;

struct Root
{
    GroupGpu* groups;
    uint* turned;  // the ids of the groups
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void turn(uint3 id: SV_DispatchThreadID)
{
    uint i = grid_thread(id);
    if (i >= root.count)
        return;
    GroupGpu* g = root.groups + root.turned[i];
    uint8_t* current = g.current;
    uint8_t* previous = g.previous;
    g.previous = current;
    if (g.before == nullptr)
    {
        g.current = previous;
        return;
    }
    g.current = g.before;
    g.before = previous;
}
