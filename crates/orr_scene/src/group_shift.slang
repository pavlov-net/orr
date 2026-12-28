// Moves a transform group's previous transforms from its old anchor to its new one, so they
// keep their place in the world. All-zero entries stay hidden.
#include "orr_root.h"
import orr_shaders.math;
import orr_scene.visibility;

struct Root
{
    float3x4* entries;
    uint count;
    uint _pad0;
    int4 cells;    // the old anchor's cell less the new one's; w: log2 of the cell edge
    float4 from;   // xyz: the old anchor's offset in its cell
    float4 to;     // xyz: the new anchor's offset in its cell
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void shift(uint3 id: SV_DispatchThreadID)
{
    uint i = grid_thread(id);
    if (i >= root.count)
        return;
    float3x4 m = root.entries[i];
    if (all(m[0] == 0.0) && all(m[1] == 0.0) && all(m[2] == 0.0))
        return;
    // As `placement` places an entry.
    float3 t = rebased(affine_translation(m), root.cells.xyz, uint(root.cells.w), root.from.xyz, root.to.xyz);
    root.entries[i] = affine(affine_linear(m), t);
}
