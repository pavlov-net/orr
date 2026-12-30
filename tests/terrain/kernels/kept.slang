// What a field's draw items keep of the site under their blades.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.grass.blades;

// m: how far apart two kernels may round the height of the ground at a blade's root.
static const float ROUNDING = 1e-4;

// What a draw item keeps.
struct Kept
{
    uint page;
    uint held;    // the candidates its page holds
    uint off;     // of those, the ones that differ from the site by more than ROUNDING
    float astray; // m: the most that the height of one does
    uint taken;   // how many items took a page this frame
}

struct Root
{
    Field* field;
    Kept* items; // by draw item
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
    Kept k = { page, 0, 0, 0.0, f.counts[FIELD_TAKEN] };
    for (uint lane = 0; lane < SLICE; lane++)
    {
        if ((known & (1u << (lane / WINDOW))) == 0)
            continue;
        k.held++;
        Rooted has = blade_rooted(f, blade_place(f, item_tile(item), item_slice(item) * SLICE + lane));
        Rooted kept = f.roots.rooted[page * SLICE + lane];
        float astray = abs(has.height - kept.height);
        k.astray = max(k.astray, astray);
        if (!(astray <= ROUNDING) || has.cover.scales != kept.cover.scales || has.cover.shares != kept.cover.shares)
            k.off++;
    }
    root.items[id.x] = k;
}
