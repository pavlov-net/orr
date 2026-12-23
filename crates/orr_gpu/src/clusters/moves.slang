// Moves of CLAS and templates from Move records (`orr_gpu.rtas`), one group a record: `move`
// where no destination overlaps a source, else `stage`, which copies each object into scratch
// memory, then `land`.
#include "orr_root.h"

import orr_shaders.abi;
import orr_gpu.clusters.object;
import orr_gpu.clusters.batch;

struct Root
{
    uint64_t* sources;
    Batch* batch;
    uint64_t staging;   // the staged objects
    uint64_t* landings; // each object's destination
    uint* offsets;      // each object's place in `staging`, in ALIGN-byte blocks
    uint64_t pad;
}
ORR_ROOT_INLINE(Root);

static const uint THREADS = 64;

groupshared uint64_t destination;

void copy_words(uint* to, uint* from, uint thread)
{
    uint words = from[1] / 4;
    for (uint w = thread; w < words; w += THREADS)
        to[w] = from[w];
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void move(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = record_of(group);
    if (i >= root.batch.count)
        return;
    uint* from = (uint*)root.sources[i];
    if (thread == 0)
        destination = place(root.batch, i, from[1]);
    if (root.batch.mode == PLACE_NONE)
        return;
    GroupMemoryBarrierWithGroupSync();
    copy_words((uint*)destination, from, thread);
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void stage(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = record_of(group);
    if (i >= root.batch.count)
        return;
    uint* from = (uint*)root.sources[i];
    if (thread == 0)
    {
        // Packed results claim the same blocks of their range as of the staging memory.
        uint64_t at;
        if (root.batch.mode == PLACE_PACKED)
        {
            uint64_t landing = place(root.batch, i, from[1]);
            root.landings[i] = landing;
            at = landing - root.batch.packed;
        }
        else
        {
            root.landings[i] = place(root.batch, i, from[1]);
            at = claim(root.batch, from[1]);
        }
        root.offsets[i] = uint(at / ALIGN);
        destination = root.staging + at;
    }
    GroupMemoryBarrierWithGroupSync();
    copy_words((uint*)destination, from, thread);
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void land(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = record_of(group);
    if (i >= root.batch.count)
        return;
    uint* from = (uint*)(root.staging + uint64_t(root.offsets[i]) * ALIGN);
    copy_words((uint*)root.landings[i], from, thread);
}
