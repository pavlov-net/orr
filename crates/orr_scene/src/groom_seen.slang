// Which strand entries something sees, for the CPU, which moves the strands of posed grooms less
// often while nothing does (`REST_AFTER`). It runs once a frame, after the entries' builds and
// before the frame's rays.
//
// An entry is seen when a ray hit it since the kernel last ran, or when a view sees it
// (`hidden_from_views`). One without strands to show counts as seen, so a character that appears
// has its hair at once. The CPU has the answer a few frames later, and with it the sphere to look
// for the entry in before a view turns to it.
#include "orr_root.h"
import orr_shaders.math;
import orr_scene.hit;
import orr_scene.producer;
import orr_scene.tables;
import orr_scene.visibility;

// How much larger than the strands the box is that no view may see before they rest: room for a
// camera and a character that move while the answer is on its way.
static const float GROOM_SLACK = 3.0;

struct GroomSeenRoot
{
    SceneRoot* scene;
    SeenView* views;
    GroomSeenGpu* seen;    // per entry of the producer table
    uint view_count;
    uint _pad;
}
ORR_ROOT(GroomSeenRoot);

// What the look found of an entry.
struct GroomSeenGpu
{
    int3 cell;             // the cell `center` is relative to
    uint seen;             // 1: something sees it
    float3 center;         // of a sphere around the strands, GROOM_SLACK times as large
    float radius;          // m; 0 for none
}

[shader("compute")]
[numthreads(64, 1, 1)]
void look(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    uint e = grid_thread(id);
    if (e >= s.producer_capacity)
        return;
    ProducerGpu p = s.producers[e];
    ProducerStateGpu* st = s.producer_state + e;
    GroomSeenGpu found = GroomSeenGpu();
    float3 lo;
    float3 hi;
    if (p.strands != 0)
    {
        bool bounded = producer_bounds(*st, lo, hi);
        // Without a render to ask, anything may show it.
        bool hidden = !take_met(s, s.producer_base + e) && root.view_count != 0 && bounded
            && hidden_from_views(root.views, root.view_count, s.groups + p.group, p.group_index, false, lo, hi, float3(0.0), GROOM_SLACK);
        found.seen = hidden ? 0 : 1;
        Placement at;
        if (bounded && producer_render_placement(s, p, at))
        {
            found.cell = s.origin_cell.xyz;
            found.center = place(at, 0.5 * (lo + hi));
            found.radius = 0.5 * GROOM_SLACK * length(hi - lo) * at.scale;
        }
    }
    root.seen[e] = found;
}
