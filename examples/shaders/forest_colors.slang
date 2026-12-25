// Lays the colors of the nvidia-forest example's land out in levels.
#include "orr_root.h"
import orr_color.primaries;
import orr_color.transfer;
import orr_examples.forest_land;
import orr_shaders.abi;
import orr_shaders.packing;
import orr_terrain.ground.height_map;

struct Root
{
    ForestLand* land;
    uint* rows; // sRGB, by rows, for `arrange`
    uint level; // to fill in, for `halve`
    uint _pad0;
    uint64_t _pad1;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(8, 8, 1)]
void arrange(uint3 id: SV_DispatchThreadID)
{
    uint side = root.land.heights.side;
    float3 c = srgb_decode(unpack_unorm4x8(root.rows[id.y * side + id.x]).rgb);
    root.land.colors[map_index(side, 0, id.xy)] = pack_rgb9e5(max(mul(REC709_TO_REC2020, c), 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void halve(uint3 id: SV_DispatchThreadID)
{
    uint side = root.land.heights.side;
    if (any(id.xy >= side >> root.level))
        return;
    float3 sum = float3(0.0);
    for (uint k = 0; k < 4; k++)
        sum += unpack_rgb9e5(root.land.colors[map_index(side, root.level - 1, 2 * id.xy + uint2(k & 1, k >> 1))]);
    root.land.colors[map_index(side, root.level, id.xy)] = pack_rgb9e5(0.25 * sum);
}
