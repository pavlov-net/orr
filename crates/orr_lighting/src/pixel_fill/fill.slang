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
[numthreads(8, 4, 1)]
void tile(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < tiles_of(root)))
        tile_body(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fit(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < tiles_of(root)))
        fit_body(root, id.xy);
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
        fill_body<FILL_H, FILL_L>(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fill_tuned(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < root.view.extent))
        fill_tuned_body(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fill_64x2(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < root.view.extent))
        fill_body<64, 2>(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fill_64x3(uint3 id: SV_DispatchThreadID)
{
    if (all(id.xy < root.view.extent))
        fill_body<64, 3>(root, id.xy);
}

// One thread a block, which fills all its pixels.
[shader("compute")]
[numthreads(8, 4, 1)]
void fill_block_64x2(uint3 id: SV_DispatchThreadID)
{
    fill_block_body<2, 3, 10, 60, 64, 2, 40>(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fill_block_128x2(uint3 id: SV_DispatchThreadID)
{
    fill_block_body<2, 3, 10, 60, 128, 2, 40>(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fill_block_128x3(uint3 id: SV_DispatchThreadID)
{
    fill_block_body<2, 3, 10, 60, 128, 3, 40>(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fill_block_96x4(uint3 id: SV_DispatchThreadID)
{
    fill_block_body<2, 3, 10, 60, 96, 4, 40>(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fill_block_128x4(uint3 id: SV_DispatchThreadID)
{
    fill_block_body<2, 3, 10, 60, 128, 4, 40>(root, id.xy);
}

// From the 5 x 5 blocks around, and the same for blocks of 4 x 4 pixels.
[shader("compute")]
[numthreads(8, 4, 1)]
void fill_far_block_128x3(uint3 id: SV_DispatchThreadID)
{
    fill_block_body<2, 5, 26, 124, 128, 3, 104>(root, id.xy);
}

[shader("compute")]
[numthreads(8, 4, 1)]
void fill_far_block4_128x3(uint3 id: SV_DispatchThreadID)
{
    fill_block_body<4, 5, 26, 172, 128, 3, 416>(root, id.xy);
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
