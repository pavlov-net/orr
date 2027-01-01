// orr_lighting's dielectric interior list over a script of crossings: each step crosses
// material `m` from its front (`front` 1) or back and records the list, innermost last, the
// innermost entry other than the step's material, and whether the list hides the surface crossed.
#include "orr_root.h"
import orr_scene.hit;
import orr_lighting.interiors;

struct Crossing
{
    uint material;
    uint front;
}

struct Root
{
    Crossing* steps;
    uint4* lists;       // per step: entries 0-3, MATERIAL_NONE past the count
    uint* outside;      // per step
    uint* hidden;       // per step
    SceneRoot* scene;   // its materials alone
    uint count;
    uint _pad0;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    Interior list = Interior();
    for (uint i = 0; i < root.count; i++)
    {
        Crossing c = root.steps[i];
        root.hidden[i] = list.hides(root.scene, c.material) ? 1 : 0;
        list.cross(root.scene, c.material, c.front != 0);
        root.lists[i] = uint4(list.entries[0], list.entries[1], list.entries[2], list.entries[3]);
        root.outside[i] = list.outside(c.material, c.material);
    }
}
