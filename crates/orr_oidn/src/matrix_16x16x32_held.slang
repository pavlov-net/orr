// A block of the network with matrices of sums that the threads finish in place.
#include "orr_root.h"
import orr_shaders.abi;
import orr_oidn.layers;
import orr_oidn.tensor;

[Host] static const uint HEIGHT = 4;
static const uint THREADS = 128;
#include "matrix_held.h"

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void block(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    run_block<HeldMatrices>(group.xy, t);
}
