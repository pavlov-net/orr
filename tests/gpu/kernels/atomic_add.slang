// f32 add through a pointer: every value lands in slot `i % slot_count`.
#include "orr_root.h"
import orr_shaders.atomic;

struct Root
{
    float* slots;
    float* values;
    uint count;
    uint slot_count;
    uint pad0;
    uint pad1;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.count)
        atomic_add_f32(root.slots + id.x % root.slot_count, root.values[id.x]);
}
