// Fills one of the ocean's height maps with the land under it, as high as it lies over the level the
// water rests at: one thread per height.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.ground.level_land;
import orr_terrain.ocean.waves;

struct Root
{
    uint64_t land; // what the land reads
    WImage2DArray<float> heights;
    uint level;    // the map to fill
    // In the land's space, x and z: the steps from a height to the next along the map's u and v, and the
    // map's corner, m.
    float4 along;
    float corner_x;
    float corner_z;
    float lift; // m: the height of the land's zero over the water's
    float step; // m: between heights
}
ORR_ROOT(Root);

[Host] static const uint GROUP = 8; // heights a workgroup fills in, along a side
// m: how high the land lies where there is none, deeper than any wave reaches.
static const float NO_LAND = -1e4;

[shader("compute")]
[numthreads(GROUP, GROUP, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    float2 at = float2(id.xy) + 0.5;
    float2 xz = float2(root.corner_x, root.corner_z) + at.x * root.along.xy + at.y * root.along.zw;
    float2 reach = 0.5 * (abs(root.along.xy) + abs(root.along.zw));
    float height = NO_LAND;
    if (Land.present(root.land, xz - reach, xz + reach))
        height = Land.height(root.land, xz, root.step).height + root.lift;
    root.heights.store(uint3(id.xy, root.level), height);
}
