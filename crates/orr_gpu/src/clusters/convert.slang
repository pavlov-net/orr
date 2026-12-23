// Writes a classic TLAS's instance records (`orr_gpu.rtas`'s ClassicInstance) as its backend
// builds them.
#include "orr_root.h"

import orr_shaders.abi;
import orr_gpu.clusters.batch;
import orr_gpu.clusters.instance;
import orr_gpu.clusters.object;

struct Root
{
    uint64_t records;
    uint64_t instances;
    uint64_t* table;
    uint count;
    uint pad;
}
ORR_ROOT_INLINE(Root);

[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    if (i >= root.count)
        return;
    uint* r = record(root.records, i, 64);
    Instance v;
    for (uint row = 0; row < 3; row++)
        for (uint c = 0; c < 4; c++)
            v.transform[row][c] = asfloat(r[4 * row + c]);
    v.custom = r[12] & 0xffffff;
    v.mask = r[12] >> 24;
    v.record = r[13] & 0xffffff;
    v.flags = (r[13] >> 24) & 0xf;
    v.blas = get64(r, 14);
    put_instance(root.instances, root.table, i, v);
}
