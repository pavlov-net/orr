// Experiment: a mask of one value for a denoiser that takes how fast to follow its input.
#include "orr_root.h"
import orr_shaders.abi;

struct Root
{
    RWImage2D<float4> mask;
    float value;
    uint width;
    uint height;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.width && id.y < root.height)
        root.mask.get()[id.xy] = float4(root.value, 0.0, 0.0, 0.0);
}
