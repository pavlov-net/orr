// Puts a tile that the CPU has read into its slot: one thread per height.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.packing;
import orr_terrain.ground.height_tiles;

struct Root
{
    HeightTiles* tiles;
    float4* rows; // the heights, m, and the slopes beside them as `HeightTiles.slopes` has them, by rows
    uint slot;
    uint _pad0;
    uint64_t _pad1;
}
ORR_ROOT(Root);

[Host] static const uint GROUP = 8; // heights a workgroup fills in, along a side

[shader("compute")]
[numthreads(GROUP, GROUP, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= TILE_ROW))
        return;
    HeightTiles t = *root.tiles;
    float4 at = root.rows[id.y * TILE_ROW + id.x];
    uint to = tile_index(root.slot, int2(id.xy) - int(TILE_RIM));
    t.heights[to] = at.x;
    t.slopes[to] = pack_half4x16(float4(at.yzw, 0.0));
}
