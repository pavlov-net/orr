// The build of a partitioned TLAS's stand-in, a plain TLAS over all its instances. Its memory
// holds a header (object.slang), a translation per partition, the global one last, what it keeps of
// each instance (`keep`), and what `put_instance` makes of it.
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
    uint* kept; // PTLAS_KEPT_WORDS per instance
    uint64_t instance_records;
    uint64_t* table;
    uint instances;
    uint partitions;
    uint max_ops;
    uint op; // the PTLAS_* `apply` applies
    uint* header;
    uint64_t structure;
    uint* grids; // a dispatch of `apply` per op
}
ORR_ROOT_INLINE(Root);

[Host] static const uint OPS = 3;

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
        if (command[4] == PTLAS_NAMED_STRIDE ? (r[0] & PTLAS_BAD_NAME) == 0 : (r[18] >> 24) == 0)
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
        for (uint w = 0; w < PTLAS_KEPT_WORDS; w++)
            root.kept[i * PTLAS_KEPT_WORDS + w] = 0;
    if (i <= root.partitions)
        root.translations[i] = float4(0);
}

// Writes the dispatch of `apply` for each op, one thread per record its command has.
[shader("compute")]
[numthreads(1, 1, 1)]
void grids()
{
    for (uint op = 0; op < OPS; op++)
    {
        uint n = 0;
        for (uint c = 0; c < min(*root.count, OPS); c++)
        {
            uint* command = record(root.commands, c, PTLAS_COMMAND_STRIDE);
            if (command[0] == op)
                n = command[1];
        }
        ((uint[3]*)root.grids)[op] = grid(n);
    }
}

// Applies record `i` of the command of op `root.op`, unless it names an instance written in place.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void apply(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    for (uint c = 0; c < min(*root.count, OPS); c++)
    {
        uint* command = record(root.commands, c, PTLAS_COMMAND_STRIDE);
        if (command[0] != root.op || i >= command[1] || command[4] == PTLAS_NAMED_STRIDE)
            continue;
        uint* r = record(get64(command, 2), i, command[4]);
        if (root.op == PTLAS_WRITE)
        {
            PtlasWrite v = load_write(r);
            if (v.instance_index < root.instances)
                keep(root.kept + v.instance_index * PTLAS_KEPT_WORDS, v);
        }
        else if (root.op == PTLAS_UPDATE)
        {
            PtlasUpdate v = load_update(r);
            if (v.instance_index < root.instances)
                keep(root.kept + v.instance_index * PTLAS_KEPT_WORDS, v);
        }
        else
        {
            uint p = min(r[0], root.partitions);
            root.translations[p] = float4(asfloat(r[1]), asfloat(r[2]), asfloat(r[3]), 0);
        }
    }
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
    uint* kept = root.kept + i * PTLAS_KEPT_WORDS;
    float4 translation = root.translations[min(kept_partition(kept), root.partitions)];
    put_instance(root.instance_records, root.table, i, placed(kept, translation.xyz));
}
