// Writes a cooked instance page's slots from its records once they are resident: each names what its
// prototype's copies share and takes its emissive list entries, but for what the application has set of
// its copy since the page was placed.
#include "orr_root.h"
import orr_pack.instance;
import orr_scene.tables;
import orr_scene.visibility;

// A prototype of a placed page: what each of its copies takes.
struct PagePrototypeGpu
{
    uint placed;            // `CopyGpu.placed`
    uint flags;             // `CopyGpu.flags`
    uint page_flags;        // `CopyGpu.page_flags`
    uint records;           // the page's records that name it
}

struct PageExpandRoot
{
    SceneRoot* scene;
    InstanceRecord* records;
    PagePrototypeGpu* prototypes;
    uint first_slot;
    uint count;
    uint prototype_count;
    uint exact_rows;        // rows of the page's exact table
    uint64_t _pad;
}
ORR_ROOT(PageExpandRoot);

[shader("compute")]
[numthreads(64, 1, 1)]
void expand(uint3 id: SV_DispatchThreadID)
{
    uint i = grid_thread(id);
    if (i >= root.count)
        return;
    InstanceRecord r = root.records[i];
    uint prototype = r.prototype;
    if (prototype >= root.prototype_count)
        return;
    if ((r.scale & INDEXED) != 0 && r.rot >= AXIS_ROTATIONS + root.exact_rows)
        return;
    PagePrototypeGpu p = root.prototypes[prototype];
    if (r.rank >= p.records)
        return;
    SceneRoot* s = root.scene;
    uint slot = root.first_slot + i;
    CopyGpu* c = s.copies + slot;
    c.placed = p.placed;
    c.group_index = i;
    if ((c.page_flags & PAGE_COPY_FLAGGED) == 0)
        c.flags = uint8_t(p.flags);
    c.page_flags = uint8_t((c.page_flags & PAGE_COPY_FLAGGED) | p.page_flags);
    c.own = r.rank;
    // The copies an aggregate stands in for sleep until it has them come in.
    if ((p.page_flags & PAGE_COPY_AGGREGATED) == 0)
        *block_work(s, slot / SLOT_BLOCK) = 2 * BLOCK_WORK;
    write_entries(s, slot);
}
