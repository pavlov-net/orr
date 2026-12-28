// A block of the network with the matrices of Mesa's software driver.
#include "orr_root.h"
import orr_shaders.abi;
import orr_oidn.layers;
import orr_oidn.tensor;

#define SUM_ELEMENTS 64
#define LEAST_SUBGROUP 8
#include "matrix_shared.h"

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void block(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    run_block<Matrices<8, 8, 8>>(group.xy, t);
}
