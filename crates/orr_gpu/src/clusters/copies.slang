// Copies ranges of memory, one group a range.
#include "orr_root.h"

import orr_gpu.clusters.batch;

struct Copy
{
    uint* from;
    uint* to;
    uint words;
    uint pad;
}

struct Root
{
    Copy* copies;
    uint count;
    uint pad;
}
ORR_ROOT_INLINE(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = record_of(group);
    if (i >= root.count)
        return;
    Copy c = root.copies[i];
    for (uint w = thread; w < c.words; w += 64)
        c.to[w] = c.from[w];
}
