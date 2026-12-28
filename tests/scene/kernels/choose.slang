// Has each copy of a range show the next of its models, one further each frame.
#include "orr_root.h"
import orr_scene;

struct Root
{
    SceneRoot* scene;
    uint choices; // models each copy may show
    uint first;
    uint copies;
    uint frame;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.copies)
        choose_model(root.scene, root.first + id.x, (id.x + root.frame) % root.choices);
}
