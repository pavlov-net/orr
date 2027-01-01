// What a field's draw items draw of the blades of one tile.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.grass.blades;

struct Root
{
    Field* field;
    float3* areas; // by candidate, in width times height: drawn, what the ground takes as drawn, and grown
    int tile_x;    // its place on the world's lattice
    int tile_z;
    uint count;    // the tile's candidates
    uint _pad0;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    Field* f = root.field;
    int2 at = int2(root.tile_x, root.tile_z) - int2(f.tile_x, f.tile_z);
    uint tile = uint(at.y) * f.tiles + uint(at.x);
    float3 areas = float3(0.0);
    uint items = min(f.counts[FIELD_ITEMS], f.item_capacity);
    for (uint i = 0; i < items; i++)
    {
        uint item = f.items[i];
        if (item_tile(item) != tile || item_slice(item) != id.x / SLICE)
            continue;
        Blade b = blade_place(f, tile, id.x);
        // A coarse ribbon is wider to hold the same area.
        Rooted at = Rooted();
        float widen = blade_drawn(f, item & ~ITEM_COARSE, b, id.x, at, false, false);
        areas.x += widen * b.width * b.height * ((item & ITEM_TUFTS) != 0 ? TUFT_BLADE_AREA : 1.0);
    }
    Blade b = field_blade(f, tile, id.x);
    float share = band_drawn_share(field_bands(f), distance(field_eye(f), b.root));
    if (blade_stands(f, tile, b, id.x, 1.0))
        areas.yz = b.width * b.height * float2(share, 1.0);
    root.areas[id.x] = areas;
}
