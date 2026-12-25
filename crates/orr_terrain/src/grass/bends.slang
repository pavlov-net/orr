// Measures how far the ground stands off the planes of the patches that could cover it, and
// whether any grass grows there, a cell of ground per thread.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain.grass.blades;
import orr_terrain.grass.inputs;

// The side of a cell, m.
[Host]
static const uint BEND_CELL = 16;
// The levels of patches it measures for: those 2, 4, 8 and 16 m apart.
[Host]
static const uint BEND_LEVELS = 4;

/// What a cell of ground asks of the patches over it.
struct Ground
{
    float off[BEND_LEVELS]; ///< m: the farthest the ground about the cell's first corner stands off the planes of the patches of each level from the 2 m ones up
    float cover;            ///< the most the cover's density comes to in the cell
}

struct Root
{
    Field* field;
    float2* corners;        // of the cells to measure, in the field's space
    Ground* measured;
    uint count;
    uint _pad0;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    uint64_t site = root.field.site;
    float2 corner = root.corners[id.x];
    float side = float(BEND_CELL);
    Ground g = Ground();
    g.cover = Site.density_span(site, corner, corner + side).y;
    // Up to a cell away on every side, so that a level blended from cell to cell suits both.
    for (uint level = 0; level < BEND_LEVELS; level++)
    {
        float arm = float(1u << level);
        uint steps = BEND_CELL >> level;
        for (uint i = 0; i < steps * steps; i++)
        {
            float2 at = corner - side + arm * (2.0 * float2(i % steps, i / steps) + 1.0);
            if (Site.density_span(site, at - arm, at + arm).y <= 0.0)
                continue;
            float a = Site.height(site, at + float2(-arm, -arm));
            float b = Site.height(site, at + float2(arm, -arm));
            float c = Site.height(site, at + float2(-arm, arm));
            float d = Site.height(site, at + float2(arm, arm));
            float middle = Site.height(site, at) - 0.25 * (a + b + c + d);
            float corners = 0.25 * (a + d - b - c);
            g.off[level] = max(g.off[level], max(abs(middle), abs(corners)));
        }
    }
    root.measured[id.x] = g;
}
