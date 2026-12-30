// What a field's draw items keep of the site under their blades.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.grass.blades;

struct Root
{
    Field* field;
    uint4* items; // by draw item: its page, the candidates that holds, those that differ from the site, and how many items took a page of the frame before's
    uint count;
    uint _pad0;
    uint64_t _pad1;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    Field* f = root.field;
    uint item = f.items[id.x];
    uint page = f.roots.pages[id.x];
    uint known = page != NO_PAGE ? f.roots.known[page] : 0;
    uint held = 0;
    uint off = 0;
    for (uint lane = 0; lane < SLICE; lane++)
    {
        if ((known & (1u << (lane / WINDOW))) == 0)
            continue;
        held++;
        Rooted has = blade_rooted(f, blade_place(f, item_tile(item), item_slice(item) * SLICE + lane));
        Rooted kept = f.roots.rooted[page * SLICE + lane];
        if (has.height != kept.height || has.cover.scales != kept.cover.scales || has.cover.shares != kept.cover.shares)
            off++;
    }
    root.items[id.x] = uint4(page, held, off, f.counts[FIELD_TAKEN]);
}
