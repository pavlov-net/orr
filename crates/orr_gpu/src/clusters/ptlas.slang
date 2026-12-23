// The build of a partitioned TLAS's stand-in, a plain TLAS over all its instances. Its memory
// holds a header (object.slang, then in word 4 its instances, in 5 its partitions, in 10-11 the
// address of its instances as the backend builds them, in 12-13 of its instance table, which Metal
// has none of, and in 14 the instances' stride), a translation per partition, the global one last,
// the last PtlasWrite of each instance, and what `put_instance` makes of it.
#include "orr_root.h"

import orr_shaders.abi;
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
    uint64_t pad;
}
ORR_ROOT_INLINE(Root);

static const uint COMMAND_BYTES = 24;
static const uint OPS = 3;
static const uint WRITE_WORDS = 26;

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
        uint op = record(root.commands, i, COMMAND_BYTES)[0];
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
        uint* command = record(root.commands, c, COMMAND_BYTES);
        if (command[0] != 0 || i >= command[1])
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
        root.translations[i] = float4(0);
}

// Applies record `i` of the command of op `root.op`.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void apply(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    for (uint c = 0; c < min(*root.count, OPS); c++)
    {
        uint* command = record(root.commands, c, COMMAND_BYTES);
        if (command[0] != root.op || i >= command[1])
            continue;
        uint* r = record(get64(command, 2), i, command[4]);
        if (root.op == 0)
        {
            if (r[22] < root.instances)
                for (uint w = 0; w < WRITE_WORDS; w++)
                    root.writes[r[22] * WRITE_WORDS + w] = r[w];
        }
        else if (root.op == 1)
        {
            if (r[0] < root.instances)
            {
                uint* write = root.writes + r[0] * WRITE_WORDS;
                write[20] = r[1];
                write[24] = r[2];
                write[25] = r[3];
            }
        }
        else
        {
            uint p = min(r[0], root.partitions);
            root.translations[p] = float4(asfloat(r[1]), asfloat(r[2]), asfloat(r[3]), 0);
        }
    }
}

// Makes instance `i` from its last write and its partition's translation.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void place(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    if (i >= root.instances)
        return;
    uint* r = root.writes + i * WRITE_WORDS;
    float4 translation = root.translations[min(r[23], root.partitions)];
    Instance v;
    for (uint row = 0; row < 3; row++)
    {
        for (uint c = 0; c < 4; c++)
            v.transform[row][c] = asfloat(r[4 * row + c]);
        v.transform[row][3] += translation[row];
    }
    v.custom = r[18] & 0xffffff;
    v.mask = r[19] & 0xff;
    v.record = r[20] & 0xffffff;
    v.flags = r[21] & 0xf;
    v.blas = get64(r, 24);
    put_instance(root.instance_records, root.table, i, v);
}
