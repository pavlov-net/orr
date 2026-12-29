// Writes a cooked instance page's slots from its records once they are resident: each record
// takes its prototype's instance record and emissive list entries, but for what the application has
// set of its copy since the page was placed.
#include "orr_root.h"
import orr_pack.instance;
import orr_scene.lights;
import orr_scene.tables;
import orr_scene.visibility;

// A prototype of a placed page: what each of its copies takes.
struct PagePrototypeGpu
{
    InstanceGpu instance;   // `first_emissive` and `emissive_count` are the slot's own
    uint records;           // the page's records that name it
    uint3 _pad;
}

// The emissive list entries of a prototype's copies: `count` each from `first` past the page's
// first entry, in the order of their ranks.
struct PageEntriesGpu
{
    uint first;
    uint count;
}

struct PageExpandRoot
{
    SceneRoot* scene;
    InstanceRecord* records;
    PagePrototypeGpu* prototypes;
    PageEntriesGpu* entries; // per prototype
    uint first_slot;
    uint count;
    uint prototype_count;
    uint first_entry;       // the page's first instance entry of the emissive list
    uint exact_rows;        // rows of the page's exact table
    uint entries_only;      // 1: the slots are written, and take new entries alone
    uint _pad0;
    uint _pad1;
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
    PageEntriesGpu entries = root.entries[prototype];
    uint entry = root.first_entry + entries.first + r.rank * entries.count;
    uint first = entries.count != 0 ? entry : NO_EMISSIVE;
    if (root.entries_only != 0)
    {
        s.instances[slot].first_emissive = first;
        s.instances[slot].emissive_count = entries.count;
    }
    else
    {
        InstanceGpu placed = s.instances[slot];
        InstanceGpu inst = p.instance;
        if ((placed.page_flags & PAGE_COPY_FLAGGED) != 0)
            inst.flags = placed.flags;
        inst.debug_lod = placed.debug_lod;
        inst.group_index = i;
        inst.first_emissive = first;
        inst.emissive_count = entries.count;
        s.instances[slot] = inst;
        // The copies an aggregate stands in for sleep until it has them come in.
        if ((inst.page_flags & PAGE_COPY_AGGREGATED) == 0)
            *block_state(s, slot / SLOT_BLOCK) = BLOCK_AWAKE;
    }
    for (uint k = 0; k < entries.count; k++)
    {
        EmissiveGpu e = EmissiveGpu();
        e.kind = EMISSIVE_INSTANCE;
        e.source = slot;
        e.rank = k;
        e.set = NO_SET;
        s.emissive[entry + k] = e;
    }
}
