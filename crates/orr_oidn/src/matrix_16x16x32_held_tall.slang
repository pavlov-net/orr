// `matrix_16x16x32_held.slang` with higher tiles, which are faster but take more shared memory.
#include "orr_root.h"
import orr_shaders.abi;
import orr_oidn.layers;
import orr_oidn.tensor;

[Host] static const uint HEIGHT = 8;
static const uint THREADS = 256;
#include "matrix_held.h"

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void block(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    run_block<HeldMatrices>(group.xy, t);
}
