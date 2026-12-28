// The build of a partitioned TLAS's stand-in, a plain TLAS over all its instances. Its memory
// holds a header (object.slang), a translation per partition, the global one last, the last
// PtlasWrite of each instance, and what `put_instance` makes of it.
//
// Where a build takes its instance count from the GPU, it has only the instances that hold a BLAS, in
// their order (`count`, `total`, `place_live`), with the PTLAS instance each is in the instance
// table's place.
#include "orr_root.h"

import orr_shaders.abi;
import orr_gpu.rtas;
import orr_gpu.clusters.batch;
import orr_gpu.clusters.instance;
import orr_gpu.clusters.object;

struct Root
{
    uint64_t commands; // PtlasCommand records (`orr_gpu.rtas`)
    uint* count;
    uint* failures;    // the builds `check` and `check_writes` have rejected
    float4* translations;
    uint* writes;
    uint64_t instance_records;
    uint64_t* table;
    uint instances;
    uint partitions;
    uint max_ops;
    uint op; // the PTLAS_* `apply` applies
    uint* header;
    uint64_t structure;
    uint* counts; // the instances built, a dispatch per op, then per block and per group those before it
    uint* parts;  // TOTALS, then per partition whether the build changes it and its live instances
    uint64_t pad;
}
ORR_ROOT_INLINE(Root);

static const uint OPS = 3;
static const uint WRITE_WORDS = PTLAS_WRITE_STRIDE / 4;

// Before a debug build: more commands than the build allows, an unknown op or two commands of
// one op reject it all. The command count becomes 0.
[shader("compute")]
[numthreads(1, 1, 1)]
void check()
{
    uint n = *root.count;
    bool bad = n > root.max_ops;
    uint seen = 0;
    for (uint i = 0; i < min(n, root.max_ops); i++)
    {
        uint op = record(root.commands, i, PTLAS_COMMAND_STRIDE)[0];
        uint bit = 1u << min(op, 31u);
        bad = bad || op >= OPS || (seen & bit) != 0;
        seen |= bit;
    }
    if (bad)
    {
        *root.count = 0;
        InterlockedAdd(*root.failures, 1u);
    }
}

// After `check`: a write whose custom index needs more than 24 bits rejects the build.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void check_writes(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    for (uint c = 0; c < min(*root.count, root.max_ops); c++)
    {
        uint* command = record(root.commands, c, PTLAS_COMMAND_STRIDE);
        if (command[0] != PTLAS_WRITE || i >= command[1])
            continue;
        uint* r = record(get64(command, 2), i, command[4]);
        if ((r[18] >> 24) == 0)
            continue;
        uint before;
        InterlockedExchange(*root.count, 0u, before);
        if (before != 0)
            InterlockedAdd(*root.failures, 1u);
    }
}

// Forgets every instance and translation.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void clear(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    if (i < root.instances)
        for (uint w = 0; w < WRITE_WORDS; w++)
            root.writes[i * WRITE_WORDS + w] = 0;
    if (i <= root.partitions)
    {
        root.translations[i] = float4(0);
        if (i < TOTALS)
            root.parts[i] = 0;
        root.parts[TOTALS + 2 * i] = 0;
        root.parts[TOTALS + 2 * i + 1] = 0;
    }
}

// Words of `Root.parts` before the partitions': over all builds, the partitions changed, the live
// instances in those, the records applied, those that gave an instance a BLAS or took it, and the
// partitions that held an instance.
[Host] static const uint TOTALS = 5;

// Notes that instance record `r` changes, whose BLAS becomes `blas` in partition `to`.
void change(uint* r, uint64_t blas, uint to)
{
    uint64_t had = get64(r, 24);
    InterlockedAdd(root.parts[2], 1u);
    if ((had == 0) != (blas == 0))
        InterlockedAdd(root.parts[3], 1u);
    if (had != 0)
        root.parts[TOTALS + 2 * min(r[23], root.partitions)] = 1;
    if (blas != 0)
        root.parts[TOTALS + 2 * min(to, root.partitions)] = 1;
}

// Adds up what the build changed, and starts the partitions over.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void tally(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint p = item_of(group, thread);
    if (p > root.partitions)
        return;
    uint* part = root.parts + TOTALS + 2 * p;
    if (part[0] != 0)
    {
        InterlockedAdd(root.parts[0], 1u);
        InterlockedAdd(root.parts[1], part[1]);
    }
    if (part[1] != 0)
        InterlockedAdd(root.parts[4], 1u);
    part[0] = 0;
    part[1] = 0;
}

// Applies record `i` of the command of op `root.op`.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void apply(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    for (uint c = 0; c < min(*root.count, OPS); c++)
    {
        uint* command = record(root.commands, c, PTLAS_COMMAND_STRIDE);
        if (command[0] != root.op || i >= command[1])
            continue;
        uint* r = record(get64(command, 2), i, command[4]);
        if (root.op == PTLAS_WRITE)
        {
            if (r[22] < root.instances)
            {
                uint* write = root.writes + r[22] * WRITE_WORDS;
                change(write, get64(r, 24), r[23]);
                for (uint w = 0; w < WRITE_WORDS; w++)
                    write[w] = r[w];
            }
        }
        else if (root.op == PTLAS_UPDATE)
        {
            if (r[0] < root.instances)
            {
                uint* write = root.writes + r[0] * WRITE_WORDS;
                change(write, get64(r, 2), write[23]);
                write[20] = r[1];
                write[24] = r[2];
                write[25] = r[3];
            }
        }
        else
        {
            uint p = min(r[0], root.partitions);
            root.translations[p] = float4(asfloat(r[1]), asfloat(r[2]), asfloat(r[3]), 0);
            root.parts[TOTALS + 2 * p] = 1;
        }
    }
}

// The instance `i` makes from its last write `r` and its partition's translation.
Instance placed(uint* r)
{
    float4 translation = root.translations[min(r[23], root.partitions)];
    Instance v;
    v.transform = get_transform(r);
    for (uint row = 0; row < 3; row++)
        v.transform[row][3] += translation[row];
    v.custom = r[18] & 0xffffff;
    v.mask = r[19] & 0xff;
    v.record = r[20] & 0xffffff;
    v.flags = r[21] & 0xf;
    v.blas = get64(r, 24);
    return v;
}

// Makes instance `i` from its last write and its partition's translation, and writes the header.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void place(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    if (i == 0)
        put_tlas_header(root.header, root.structure, root.instance_records, root.table);
    if (i >= root.instances)
        return;
    put_instance(root.instance_records, root.table, i, placed(root.writes + i * WRITE_WORDS));
}

// Groups of ITEMS instances whose counts `count` and `total` add up at a time.
[Host] static const uint COUNT_BLOCK = 256;
// The blocks that hold any number of instances a PTLAS can have.
[Host] static const uint COUNT_BLOCKS = 1024;
// Words of `Root.counts` before the blocks'.
[Host] static const uint COUNTS_AT = 1 + 3 * OPS;

groupshared uint live[2];

// Marks which of a group's instances hold a BLAS; returns their rank among those, for one that does.
bool mark_live(uint i, uint thread, out uint rank)
{
    if (thread < 2)
        live[thread] = 0;
    GroupMemoryBarrierWithGroupSync();
    bool lives = false;
    if (i < root.instances)
    {
        uint* r = root.writes + i * WRITE_WORDS;
        lives = (r[24] | r[25]) != 0;
    }
    if (lives)
        InterlockedOr(live[thread >> 5], 1u << (thread & 31));
    GroupMemoryBarrierWithGroupSync();
    rank = countbits(live[thread >> 5] & ((1u << (thread & 31)) - 1)) + (thread >= 32 ? countbits(live[0]) : 0);
    return lives;
}

// The count of the instances that group `group` of ITEMS holds, and how many come before the block
// of COUNT_BLOCK groups `block`.
uint* group_count(uint group)
{
    return root.counts + COUNTS_AT + COUNT_BLOCKS + group;
}

uint* block_count(uint block)
{
    return root.counts + COUNTS_AT + block;
}

// Counts a group's live instances.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void count(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    uint rank;
    mark_live(i, thread, rank);
    if (thread == 0 && i < root.instances)
        *group_count(record_of(group)) = countbits(live[0]) + countbits(live[1]);
}

groupshared uint sums[COUNT_BLOCK];

// Turns a block's group counts into those before each group in the block, and leaves its count.
[shader("compute")]
[numthreads(COUNT_BLOCK, 1, 1)]
void add_groups(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint groups = (root.instances + ITEMS - 1) / ITEMS;
    uint block = record_of(group);
    uint g = block * COUNT_BLOCK + thread;
    uint n = g < groups ? *group_count(g) : 0;
    sums[thread] = n;
    for (uint step = 1; step < COUNT_BLOCK; step <<= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        uint before = thread >= step ? sums[thread - step] : 0;
        GroupMemoryBarrierWithGroupSync();
        sums[thread] += before;
    }
    GroupMemoryBarrierWithGroupSync();
    if (g < groups)
        *group_count(g) = sums[thread] - n;
    if (thread == 0 && g < groups)
        *block_count(block) = sums[COUNT_BLOCK - 1];
}

// Turns the blocks' counts into those before each block, and leaves the count of all instances built.
[shader("compute")]
[numthreads(1, 1, 1)]
void total()
{
    uint blocks = (root.instances + ITEMS * COUNT_BLOCK - 1) / (ITEMS * COUNT_BLOCK);
    uint sum = 0;
    for (uint b = 0; b < blocks; b++)
    {
        uint n = *block_count(b);
        *block_count(b) = sum;
        sum += n;
    }
    *root.counts = sum;
}

// `place` for the instances that hold a BLAS, one after the other.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void place_live(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    if (i == 0)
        put_tlas_header(root.header, root.structure, root.instance_records, root.table);
    uint rank;
    if (!mark_live(i, thread, rank))
        return;
    uint g = record_of(group);
    uint at = *block_count(g / COUNT_BLOCK) + *group_count(g) + rank;
    put_instance(root.instance_records, nullptr, at, placed(root.writes + i * WRITE_WORDS));
    ((uint*)root.table)[at] = i;
    InterlockedAdd(root.parts[TOTALS + 2 * min(root.writes[i * WRITE_WORDS + 23], root.partitions) + 1], 1u);
}

// Writes the dispatch of `apply` for each op, one thread per record its command has.
[shader("compute")]
[numthreads(1, 1, 1)]
void apply_grids()
{
    uint* grids = root.counts + 1;
    for (uint op = 0; op < OPS; op++)
    {
        uint n = 0;
        for (uint c = 0; c < min(*root.count, OPS); c++)
        {
            uint* command = record(root.commands, c, PTLAS_COMMAND_STRIDE);
            if (command[0] == op)
                n = command[1];
        }
        uint groups = (n + ITEMS - 1) / ITEMS;
        grids[3 * op] = min(groups, GROUP_ROW);
        grids[3 * op + 1] = (groups + GROUP_ROW - 1) / GROUP_ROW;
        grids[3 * op + 2] = 1;
    }
}
