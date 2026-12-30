// What lets a PTLAS's stand-in be updated in place rather than built each time: its structure is
// over entries, of which each instance with a BLAS has one. An update keeps the count of entries
// and slows rays down by how far entries move, so an instance that goes leaves its entry where it
// was, unseen, and one that comes takes a spare entry that waits near it. Every cell of space that
// held instances at the last build has some, and every wide cell some more.
//
// Where the instances that came find too few, or too many are far from where their entries were
// built, the entries are given out anew and another structure is built in the same frame
// (`decide`). Only the GPU knows then, and the CPU learns it from a report some frames later, so
// until it does the frames after build that structure again. The CPU asks for a build when enough
// instances have come and gone since the last.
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
    float4* translations; // `ptlas.slang`'s, as is `kept`
    uint* kept;
    uint* header;
    uint64_t records; // the entries' instances, then per entry a word of the instance table
    uint64_t* table;
    Counters* counters; // what `homes` and the functions after it find follows
    uint64_t nothing;   // the BLAS of an entry without an instance
    uint64_t structure; // the structure a build goes to
    uint64_t other;
    uint instances;
    uint partitions;
    uint room;   // entries at most
    uint op;     // the PTLAS_* whose records `settle` takes
    uint target; // which of the two structures `structure` is
    uint forced; // whether this frame builds whatever `decide` finds
    uint whole;  // whether a build takes `room` instances, those past the entries inactive
    uint frame;
    float cell; // m
    uint share; // instances per spare entry in a cell, twice as many in a wide one; 0: none are spare
}
ORR_ROOT_INLINE(Root);

// The first CLEARED_WORDS words are 0 after entries are given out.
struct Counters
{
    uint live;  // the entries whose instance has a BLAS, as of the last `place`
    uint far;   // those farther than FAR_CELLS from where they were built
    uint used;  // entries given out, spare ones included
    uint took;  // instances that took a spare entry
    uint apart; // of those, the ones that took it from no cell near them
    uint lost;  // instances without an entry
    uint cells; // cells in use, wide ones aside
    uint current;       // the structure traces take
    uint built[2];      // the entries each structure was built over
    uint frame;         // the last one that ran
    uint again;         // whether this frame gives out entries anew
    uint place_grid[3]; // dispatches of `place`, and of what gives out entries
    uint cells_grid[3];
    uint instances_grid[3];
}

static const uint CLEARED_WORDS = 7;
[Host] static const uint COUNTERS_BYTES = 256;

// Room for the cells in use, wide ones included, at most half full for a million instances.
[Host] static const uint CELLS = 1 << 17;
[Host] static const uint CELL_BYTES = 32;
// A wide cell's edge in cells.
static const float WIDE = 8;
static const uint WIDE_KEY = 1u << 31;
// Cells a search looks at.
static const uint PROBES = 32;
// The least spare entries in a cell and in a wide one.
static const uint LEAST = 1;
static const uint WIDE_LEAST = 2;
// Spare entries in no cell. Each one taken stretches a box over the scene.
static const uint APART = 64;
static const float FAR_CELLS = 2;
static const uint NONE = ~0u;

struct Cell
{
    uint key; // 0: unused
    uint count;
    uint next; // the first of its spare entries not taken
    uint end;
    float4 place; // of one of its instances
}

// The last one's spare entries are for any place.
Cell* cells()
{
    return (Cell*)((uint64_t)root.counters + COUNTERS_BYTES);
}

// Per entry, where its instance was when it took it.
float4* homes()
{
    return (float4*)(cells() + CELLS + 1);
}

// Per entry, its instance, or NONE.
uint* numbers()
{
    return (uint*)(homes() + root.room);
}

// Per instance, 1 more than its entry, or 0.
uint* entry_of()
{
    return numbers() + root.room;
}

float3 translation_of(uint* kept)
{
    return root.translations[min(kept_partition(kept), root.partitions)].xyz;
}

float3 place_of(uint* kept)
{
    return float3(asfloat(kept[3]), asfloat(kept[7]), asfloat(kept[11])) + translation_of(kept);
}

bool has_blas(uint* kept)
{
    return kept_blas(kept) != 0;
}

uint scramble(uint v)
{
    v = (v ^ (v >> 16)) * 0x45d9f3bu;
    v = (v ^ (v >> 16)) * 0x45d9f3bu;
    return v ^ (v >> 16);
}

// The key of the cell around `p`. Cells that share one by chance share their spare entries.
uint cell_key(float3 p, bool wide)
{
    int3 c = int3(floor(p / (wide ? root.cell * WIDE : root.cell)));
    uint h = scramble(uint(c.x) ^ scramble(uint(c.y) ^ scramble(uint(c.z))));
    return max(h & ~WIDE_KEY, 1u) | (wide ? WIDE_KEY : 0);
}

// The place of the cell of `key`, which `insert` makes where there is none; NONE without one.
uint cell_at(uint key, bool insert)
{
    for (uint p = 0; p < PROBES; p++)
    {
        uint c = (scramble(key) + p) % CELLS;
        uint held = cells()[c].key;
        if (held == 0)
        {
            if (!insert)
                return NONE;
            InterlockedCompareExchange(cells()[c].key, 0u, key, held);
            if (held == 0)
                return c;
        }
        if (held == key)
            return c;
    }
    return NONE;
}

// A spare entry for an instance at `p`, or NONE.
uint take(float3 p)
{
    for (uint k = 0; k < 3; k++)
    {
        uint c = k == 2 ? CELLS : cell_at(cell_key(p, k == 1), false);
        if (c == NONE || cells()[c].next >= cells()[c].end)
            continue;
        uint e;
        InterlockedAdd(cells()[c].next, 1u, e);
        if (e >= cells()[c].end)
            continue;
        InterlockedAdd(root.counters.took, 1u);
        if (k == 2)
            InterlockedAdd(root.counters.apart, 1u);
        return e;
    }
    return NONE;
}

// Before a frame's records: `place` takes the entries in use and counts them.
[shader("compute")]
[numthreads(1, 1, 1)]
void begin()
{
    Counters* c = root.counters;
    c.live = 0;
    c.far = 0;
    c.place_grid = grid(root.whole != 0 ? root.room : c.used);
}

// After `apply`: finds the instances that the records of op `root.op` gave a BLAS an entry near
// them.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void settle(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    for (uint c = 0; c < min(*root.count, PTLAS_TRANSLATE + 1); c++)
    {
        uint* command = record(root.commands, c, PTLAS_COMMAND_STRIDE);
        if (command[0] != root.op || i >= command[1])
            continue;
        bool whole = root.op == PTLAS_WRITE && command[4] != PTLAS_NAMED_STRIDE;
        uint n = record(get64(command, 2), i, command[4])[whole ? 22 : 0];
        uint* kept = root.kept + n * PTLAS_KEPT_WORDS;
        if (n >= root.instances || !has_blas(kept))
            continue;
        uint had = entry_of()[n];
        float3 p = place_of(kept);
        if (had != 0 && all(abs(homes()[had - 1].xyz - p) <= root.cell))
            continue;
        uint e = take(p);
        if (e == NONE)
        {
            // It can stay where it is, far off, but not without an entry.
            if (had == 0)
                InterlockedAdd(root.counters.lost, 1u);
            continue;
        }
        if (had != 0)
            numbers()[had - 1] = NONE;
        homes()[e] = float4(p, 0);
        numbers()[e] = n;
        entry_of()[n] = e + 1;
    }
}

// Makes entry `e`'s instance. One without an instance stays where it was, too small to matter, and
// no ray meets it.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void place(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint e = item_of(group, thread);
    if (e >= root.room)
        return;
    Instance v = {};
    bool used = e < root.counters.used;
    float3 home = used ? homes()[e].xyz : float3(0);
    uint n = used ? numbers()[e] : NONE;
    if (n != NONE)
    {
        uint* kept = root.kept + n * PTLAS_KEPT_WORDS;
        v = placed(kept, translation_of(kept));
        // A cluster BLAS without triangles has no structure.
        if (v.blas != 0 && (v.blas & CLASSIC_TAG) == 0 && get64((uint*)v.blas, 2) == 0)
            v.blas = 0;
    }
    if (v.blas != 0)
    {
        InterlockedAdd(root.counters.live, 1u);
        if (any(abs(place_of(root.kept + n * PTLAS_KEPT_WORDS) - home) > FAR_CELLS * root.cell))
            InterlockedAdd(root.counters.far, 1u);
    }
    else if (used || root.whole == 0)
    {
        v = {};
        for (uint k = 0; k < 3; k++)
        {
            v.transform[k][k] = root.cell / 65536;
            v.transform[k][3] = home[k];
        }
        v.blas = root.nothing | CLASSIC_TAG;
    }
    put_instance(root.records, root.table, e, v);
}

// Settles whether the entries are given out anew.
[shader("compute")]
[numthreads(1, 1, 1)]
void decide()
{
    Counters* c = root.counters;
    bool again = root.forced != 0 || c.current == root.target || c.lost != 0 || c.far + c.apart > APART;
    c.again = again ? 1 : 0;
    c.cells_grid = grid(again ? CELLS + 1 : 0);
    c.instances_grid = grid(again ? root.instances : 0);
    if (again)
        for (uint w = 0; w < CLEARED_WORDS; w++)
            ((uint*)c)[w] = 0;
}

[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void empty_cells(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    if (i <= CELLS)
        cells()[i] = {};
}

groupshared uint lives[ITEMS / 32];
groupshared uint first;

// Gives each instance with a BLAS an entry, a group's one after the other.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void enter(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint n = item_of(group, thread);
    uint word = thread / 32;
    uint bit = 1u << (thread & 31);
    if (thread < ITEMS / 32)
        lives[thread] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint* kept = root.kept + n * PTLAS_KEPT_WORDS;
    bool lives_here = n < root.instances && has_blas(kept);
    if (lives_here)
        InterlockedOr(lives[word], bit);
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        uint before = 0;
        uint count = countbits(lives[0]) + countbits(lives[1]);
        if (count != 0)
            InterlockedAdd(root.counters.used, count, before);
        first = before;
    }
    GroupMemoryBarrierWithGroupSync();
    if (n >= root.instances)
        return;
    entry_of()[n] = 0;
    if (!lives_here)
        return;
    uint e = first + countbits(lives[word] & (bit - 1)) + (word != 0 ? countbits(lives[0]) : 0);
    if (e >= root.room)
    {
        InterlockedAdd(root.counters.lost, 1u);
        return;
    }
    float3 p = place_of(kept);
    homes()[e] = float4(p, 0);
    numbers()[e] = n;
    entry_of()[n] = e + 1;
    for (uint wide = 0; wide < 2; wide++)
    {
        uint c = cell_at(cell_key(p, wide != 0), true);
        if (c == NONE)
            continue;
        uint before;
        InterlockedAdd(cells()[c].count, 1u, before);
        if (before == 0)
            cells()[c].place = float4(p, 0);
    }
}

// Gives cell `i` its spare entries.
[shader("compute")]
[numthreads(ITEMS, 1, 1)]
void spare(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = item_of(group, thread);
    if (i > CELLS || (i < CELLS && cells()[i].key == 0))
        return;
    Cell* c = cells() + i;
    bool wide = (c.key & WIDE_KEY) != 0;
    uint want = 0;
    if (root.share != 0)
        want = i == CELLS ? APART : wide ? c.count / (2 * root.share) + WIDE_LEAST : c.count / root.share + LEAST;
    if (i < CELLS && !wide)
        InterlockedAdd(root.counters.cells, 1u);
    uint at;
    InterlockedAdd(root.counters.used, want, at);
    at = min(at, root.room);
    c.next = at;
    c.end = min(at + want, root.room);
    for (uint e = at; e < c.end; e++)
    {
        homes()[e] = c.place;
        numbers()[e] = NONE;
    }
}

// Settles what the frame's builds take and which structure its traces do. The structure updated
// where that is another keeps its count, though what it then holds is never traced.
[shader("compute")]
[numthreads(1, 1, 1)]
void finish()
{
    Counters* c = root.counters;
    c.frame = root.frame;
    c.used = min(c.used, root.room);
    uint kept = 1 - root.target;
    if (c.again != 0)
        c.current = root.target;
    c.built[root.target] = c.again != 0 ? c.used : 0;
    uint n = root.whole != 0 ? root.room : max(c.used, root.forced != 0 ? 0 : c.built[kept]);
    c.place_grid = grid(c.again != 0 ? n : 0);
    put_tlas_header(root.header, c.current == root.target ? root.structure : root.other, root.records, root.table, numbers());
}
