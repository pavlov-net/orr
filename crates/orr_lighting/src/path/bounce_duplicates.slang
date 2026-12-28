// Bounced light reuse's duplication map (`bounce_reuse`; section 5 of the paper): how many pixels of
// the 17 x 17 around each keep its sample, by which the next frame trusts its reservoir less. Where
// one bright sample took over a neighborhood, fresh ones then soon replace it.
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_color.luminance;
import orr_scene.gbuffer;
import orr_scene.surface;
import orr_scene.view;
import orr_lighting.bounce_record;
import orr_lighting.bounce_reuse;
import orr_lighting.bsdf;
import orr_lighting.light_sampling;
import orr_lighting.shadow;
import orr_lighting.path;
import orr_lighting.restir;
import orr_lighting.specialize;

extern struct Surface : ISurfaces = StandardSurface;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(BounceReuseRoot);

static const uint GROUP = 8;
static const int REACH = 8;
static const uint SIDE = GROUP + 2 * uint(REACH);
// How quickly the cap falls with the share of duplicates, and the least it falls to.
static const float FALL = 0.1;
static const float LEAST_CAP = 1.0;

groupshared uint seeds[SIDE * SIDE];

[shader("compute")]
[numthreads(GROUP, GROUP, 1)]
void main(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID, uint3 lane: SV_GroupThreadID, uint slot: SV_GroupIndex)
{
    BounceReuseRoot r = root;
    int2 extent = int2(r.gbuffer.extent);
    int2 corner = int2(group.xy * GROUP) - REACH;
    for (uint i = slot; i < SIDE * SIDE; i += GROUP * GROUP)
    {
        int2 at = corner + int2(i % SIDE, i / SIDE);
        seeds[i] = all(at >= 0) && all(at < extent) ? r.seeds[at.y * int(r.width) + at.x] : 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(int2(id.xy) >= extent))
        return;
    uint own = seeds[(lane.y + REACH) * SIDE + lane.x + REACH];
    if (own == 0)
        return;
    uint count = 0;
    for (uint y = 0; y <= 2 * REACH; y++)
    {
        for (uint x = 0; x <= 2 * REACH; x++)
            count += seeds[(lane.y + y) * SIDE + lane.x + x] == own ? 1 : 0;
    }
    if (count <= 1)
        return;
    float share = float(count - 1) / float((2 * REACH + 1) * (2 * REACH + 1) - 1);
    BounceReservoir* kept = r.history + id.y * r.width + id.x;
    kept.confidence = min(kept.confidence, lerp(r.confidence_cap, LEAST_CAP, pow(share, FALL)));
}
