// Sets the exposure slots a view reads next to one pre-exposure, standing in for the output's meter.
#include "orr_root.h"
import orr_scene.view;

struct Root
{
    ViewConstants* view;
    float pre_exposure;
    uint _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    uint slots[3] = { root.view.exposure_slot, root.view.exposure_newest, root.view.exposure_next };
    for (uint i = 0; i < 3; i++)
    {
        root.view.exposure[slots[i]].pre_exposure = root.pre_exposure;
        root.view.exposure[slots[i]].prev_pre_exposure = root.pre_exposure;
    }
}
