// `pixel_fill`'s kernels, in the order they run.
#include "orr_root.h"
import orr_lighting.pixel_fill;

ORR_ROOT_INLINE(FillRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void gather(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < blocks(root)))
        gather_body(root, id.xy);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void learn(uint3 id: SV_DispatchThreadID)
{
    learn_body(root, id.x);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fill(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < root.view.extent))
        fill_body(root, id.xy);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void learn_wide(uint3 id: SV_DispatchThreadID)
{
    learn_wide_body(root, id.x);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void widen(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < root.view.extent))
        widen_body(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void teach(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < root.view.extent))
        teach_body(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void keep(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < root.crop.zw))
        keep_body(root, id.xy);
}
