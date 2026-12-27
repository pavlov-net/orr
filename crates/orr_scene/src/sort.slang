// Sorts a list a kernel wrote by the words of its entries, the first word first. `sort_blocks`
// sorts each block of the list in place, and each `merge` turns the sorted runs of one list into
// longer ones in another. No two entries of a list are equal.
#include "orr_root.h"
import orr_shaders.abi;
import orr_scene.order;
import orr_scene.visibility;

struct SortRoot
{
    uint3* from;
    uint3* to;    // `merge`: where the longer runs go
    uint* count;  // the list's entries
    uint run;     // `merge`: the entries of a sorted run of `from`
    uint _pad;
}
ORR_ROOT(SortRoot);

// Whether `a` comes before `b`.
bool before(uint3 a, uint3 b)
{
    if (a.x != b.x)
        return a.x < b.x;
    return a.y != b.y ? a.y < b.y : a.z < b.z;
}

groupshared uint3 block[SORT_BLOCK];

// One workgroup per block, a thread per entry: its place in the block is the number of the block's
// entries that come before it.
[shader("compute")]
[numthreads(SORT_BLOCK, 1, 1)]
void sort_blocks(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    uint count = *root.count;
    uint first = grid_index(group) * SORT_BLOCK;
    uint n = first < count ? min(count - first, SORT_BLOCK) : 0;
    if (t < n)
        block[t] = root.from[first + t];
    GroupMemoryBarrierWithGroupSync();
    if (t >= n)
        return;
    uint3 e = block[t];
    uint earlier = 0;
    for (uint i = 0; i < n; i++)
        earlier += before(block[i], e) ? 1 : 0;
    root.from[first + earlier] = e;
}

// One thread per entry. Its place in the longer run is the number of entries of all the runs merged
// into it that come before it, its own among them. The searches go in step, so a thread waits for
// the entries it reads of all runs at once.
[shader("compute")]
[numthreads(SORT_BLOCK, 1, 1)]
void merge(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    static const uint WAYS = 1u << SORT_WAYS_LOG2;
    uint count = *root.count;
    uint i = grid_index(group) * SORT_BLOCK + t;
    if (i >= count)
        return;
    uint run = root.run;
    uint first = i & ~(WAYS * run - 1);
    uint3 e = root.from[i];
    uint earlier[WAYS];
    [ForceUnroll]
    for (uint w = 0; w < WAYS; w++)
        earlier[w] = 0;
    // Halves of the run down to one entry, and that one again for a run all before `e`.
    for (uint left = run; left > 0; left /= 2)
    {
        uint step = max(left / 2, 1);
        [ForceUnroll]
        for (uint w = 0; w < WAYS; w++)
        {
            uint last = first + w * run + earlier[w] + step - 1;
            if (before(root.from[last < count ? last : i], e))
                earlier[w] += step;
        }
    }
    uint place = first;
    [ForceUnroll]
    for (uint w = 0; w < WAYS; w++)
        place += earlier[w];
    root.to[place] = e;
}
