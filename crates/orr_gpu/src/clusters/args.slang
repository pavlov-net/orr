// Starts a `Batch` of `*count` records, at most `max`.
#include "orr_root.h"

import orr_gpu.clusters.batch;

struct Root
{
    uint* count;
    Batch* batch;
    uint64_t* addresses;
    uint* sizes;
    uint64_t packed;
    uint mode;
    uint max;
    uint groups; // of each record
    uint pad;
    uint64_t pad1;
}
ORR_ROOT_INLINE(Root);

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    uint n = min(*root.count, root.max);
    Batch b;
    b.groups = uint3(min(n, GROUP_ROW), (n + GROUP_ROW - 1) / GROUP_ROW, root.groups);
    b.count = n;
    b.used = 0;
    b.mode = root.mode;
    b.addresses = root.addresses;
    b.sizes = root.sizes;
    b.packed = root.packed;
    *root.batch = b;
}
