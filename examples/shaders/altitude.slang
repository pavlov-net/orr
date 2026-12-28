// The height of the terrain example's mountains at a point.
#include "orr_root.h"
import orr_examples.mountains;
import orr_shaders.abi;

struct Root
{
    Mountains* land;
    float* height; // m, from the land's origin
    float at_x;    // m: from there
    float at_z;    // m
    uint64_t _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    Mountains* m = root.land;
    root.height[0] = mountain_surface(float2(root.at_x, root.at_z) + float2(m.origin_x, m.origin_z), 0.05).x - float(m.origin_y);
}
