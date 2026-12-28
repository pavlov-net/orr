// Fills a height map in: `arrange` its finest level from rows of heights, `slopes` the slopes of the
// surface they give, `halve` each other level from the one before.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.packing;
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
void slopes(uint3 id: SV_DispatchThreadID)
{
    HeightMap map = *root.map;
    if (any(id.xy >= map.side))
        return;
    MapPoint middle = { int2(id.xy), float2(0.5) };
    float2 slope = level_surface(map, middle, 0).yz * map.per_meter;
    map.slopes[map_index(map.side, 0, id.xy)] = pack_half4x16(float4(slope, dot(slope, slope), 0.0));
}

[shader("compute")]
[numthreads(GROUP, GROUP, 1)]
void halve(uint3 id: SV_DispatchThreadID)
{
    HeightMap map = *root.map;
    if (any(id.xy >= map.side >> root.level))
        return;
    float sum = 0.0;
    float4 slopes = float4(0.0);
    for (uint k = 0; k < 4; k++)
    {
        uint from = map_index(map.side, root.level - 1, 2 * id.xy + uint2(k & 1, k >> 1));
        sum += map.heights[from];
        slopes += unpack_half4x16(map.slopes[from]);
    }
    uint to = map_index(map.side, root.level, id.xy);
    map.heights[to] = 0.25 * sum;
    map.slopes[to] = pack_half4x16(0.25 * slopes);
}
