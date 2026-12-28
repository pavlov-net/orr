// Lays the maps of the nvidia-forest example's land out in levels: what covers it, and its colors.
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
    // For `arrange`, by rows:
    uint* cells;  // the kind and its marks, and the densities of high, medium and low vegetation
    uint* colors; // sRGB
    uint level;   // to fill in, for `halve`
    uint _pad0;
}
ORR_ROOT(Root);

uint layer_of(uint cell)
{
    bool wet = (cell & CELL_WET) != 0;
    switch (cell & KIND_BITS)
    {
    case KIND_LOW_VEGETATION: return LAYER_LOW_VEGETATION;
    case KIND_MEDIUM_VEGETATION: return LAYER_MEDIUM_VEGETATION;
    case KIND_HIGH_VEGETATION: return LAYER_HIGH_VEGETATION;
    case KIND_ROAD: return wet ? LAYER_WET_PATH : (cell & CELL_DAMAGED) != 0 ? LAYER_BROKEN_PATH : LAYER_PATH;
    // What lies between rock that stands bare.
    case KIND_ROCK: return LAYER_DIRT;
    default: return wet ? LAYER_MUD : (cell & CELL_DIRTY) != 0 ? LAYER_DIRT : LAYER_PEBBLES;
    }
}

// The share of the blades that stand on cell `cell`.
float grown(uint cell)
{
    float low = float(cell >> 24) / 255.0;
    switch (cell & KIND_BITS)
    {
    case KIND_GROUND: return 0.75 * low;
    case KIND_LOW_VEGETATION: return low;
    case KIND_MEDIUM_VEGETATION: return 0.6 * low;
    case KIND_HIGH_VEGETATION: return 0.35 * low;
    default: return 0.0;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void arrange(uint3 id: SV_DispatchThreadID)
{
    uint side = root.land.heights.side;
    uint from = id.y * side + id.x;
    uint to = map_index(side, 0, id.xy);
    float3 c = srgb_decode(unpack_unorm4x8(root.colors[from]).rgb);
    root.land.colors[to] = pack_rgb9e5(max(mul(REC709_TO_REC2020, c), 0.0));
    uint cell = root.cells[from];
    ForestCell covered;
    covered.layers = uint2(layer_of(cell));
    covered.first = 1.0;
    covered.rock = (cell & KIND_BITS) == KIND_ROCK ? 1.0 : 0.0;
    covered.wet = (cell & CELL_WET) != 0 ? 1.0 : 0.0;
    covered.blades = grown(cell);
    root.land.cells[to] = covered.packed();
}

[shader("compute")]
[numthreads(8, 8, 1)]
void halve(uint3 id: SV_DispatchThreadID)
{
    uint side = root.land.heights.side;
    if (any(id.xy >= side >> root.level))
        return;
    float3 color = float3(0.0);
    ForestCell mean = ForestCell();
    float shares[FOREST_LAYERS];
    for (uint i = 0; i < FOREST_LAYERS; i++)
        shares[i] = 0.0;
    for (uint k = 0; k < 4; k++)
    {
        uint from = map_index(side, root.level - 1, 2 * id.xy + uint2(k & 1, k >> 1));
        color += 0.25 * unpack_rgb9e5(root.land.colors[from]);
        ForestCell c = ForestCell.of(root.land.cells[from]);
        shares[c.layers.x] += c.first;
        shares[c.layers.y] += 1.0 - c.first;
        mean.rock += 0.25 * c.rock;
        mean.wet += 0.25 * c.wet;
        mean.blades += 0.25 * c.blades;
    }
    uint first = 0;
    for (uint i = 1; i < FOREST_LAYERS; i++)
        first = shares[i] > shares[first] ? i : first;
    uint second = first == 0 ? 1 : 0;
    for (uint i = 0; i < FOREST_LAYERS; i++)
        second = i != first && shares[i] > shares[second] ? i : second;
    mean.layers = uint2(first, second);
    mean.first = shares[first] / (shares[first] + shares[second]);
    uint to = map_index(side, root.level, id.xy);
    root.land.colors[to] = pack_rgb9e5(color);
    root.land.cells[to] = mean.packed();
}
