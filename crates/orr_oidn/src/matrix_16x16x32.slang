// A block of the network with the matrices of NVIDIA's devices.
#include "orr_root.h"
import orr_shaders.abi;
import orr_oidn.layers;
import orr_oidn.tensor;

#define SUM_ELEMENTS 256
#define LEAST_SUBGROUP 32
#include "matrix_shared.h"

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void block(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    run_block<Matrices<16, 16, 32>>(group.xy, t);
}
