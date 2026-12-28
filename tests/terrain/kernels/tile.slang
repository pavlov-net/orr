// The blades that stand on one tile of a field of grass.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.grass.blades;

struct Root
{
    Field* field;
    float4* blades; // by candidate: the root in the field's space and the height, 0 where none stands
    int tile_x;     // its place on the world's lattice
    int tile_z;
    uint count;     // the tile's candidates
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
    // The field's own kernel counts only the tiles that a view asks for.
    f.tile_ranks[tile] = tile_ranks(f, tile);
    Blade b = field_blade(f, tile, id.x);
    root.blades[id.x] = blade_stands(f, tile, b, id.x, 1.0) ? float4(b.root, b.height) : float4(0.0);
}
