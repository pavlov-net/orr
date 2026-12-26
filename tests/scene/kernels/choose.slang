// Has each copy of a range show the next of a list of models, one further each frame.
#include "orr_root.h"
import orr_scene;

struct Root
{
    SceneRoot* scene;
    uint* models;
    uint model_count;
    uint first;
    uint copies;
    uint frame;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.copies)
        choose_model(root.scene, root.first + id.x, root.models[(id.x + root.frame) % root.model_count]);
}
