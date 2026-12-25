// Fills a height map in: `arrange` its finest level from rows of heights, `halve` each other one from
// the one before.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.ground.height_map;

struct Root
{
    HeightMap* map;
    float* rows; // m: the finest heights by rows, for `arrange`
    uint level;  // to fill in, for `halve`
    uint _pad0;
    uint64_t _pad1;
}
ORR_ROOT(Root);

[Host] static const uint GROUP = 8; // values a workgroup fills in, along a side

[shader("compute")]
[numthreads(GROUP, GROUP, 1)]
void arrange(uint3 id: SV_DispatchThreadID)
{
    HeightMap map = *root.map;
    if (all(id.xy < map.side))
        map.heights[map_index(map.side, 0, id.xy)] = root.rows[id.y * map.side + id.x];
}

[shader("compute")]
[numthreads(GROUP, GROUP, 1)]
void halve(uint3 id: SV_DispatchThreadID)
{
    HeightMap map = *root.map;
    if (any(id.xy >= map.side >> root.level))
        return;
    float sum = 0.0;
    for (uint k = 0; k < 4; k++)
        sum += map.heights[map_index(map.side, root.level - 1, 2 * id.xy + uint2(k & 1, k >> 1))];
    map.heights[map_index(map.side, root.level, id.xy)] = 0.25 * sum;
}
