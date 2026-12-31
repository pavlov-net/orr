// A scene's PTLAS work for one frame. `clear` resets the frame's marks, and on a new PTLAS the pool
// of run instances and the zone tree; `find_free` lists the stretches of the pool that no run holds;
// `want` decides each slot's operation (a write, a null write, a BLAS update, taking,
// rewriting or releasing runs, or nothing) from its record, its transform, its pose, its distance
// from the nearest focus, the cut the traversal gave it and what its PTLAS instances hold, charges
// a copy of a cell partition to the distance bucket of its partition, counts a copy of the zone
// tree's in its leaf and every node over it and asks the pool for the runs it takes;
// `zone_allocate` gives the zone tree's cut its partitions and `settle` puts each zone copy's work
// in its leaf's;
// `grant` grants the runs, the runs held before a rebuild first and then from the foci outward,
// while the pool has room; `cutoff` and `admit` spend the frame's budget of rebuilt instances
// bucket by bucket from the foci outward, mandatory work first; `emit` writes the admitted records
// and ages the rest; `translate` writes the cell partitions' translations and `commands` the
// build's one command per record type. `producer_want` and `producer_emit` do the same for
// producer entries: an entry's instance at `producer_base + id`, in the global partition, is
// rewritten as mandatory work every frame it builds, moves or the render origin moves, and
// null-written when it has nothing to trace. `proxy_write` writes the instances of the medium
// proxies set or cleared since the last build, and of every set one when the render origin moves,
// at `proxy_base + id` in the global partition, as mandatory work.
//
// A copy that can hold no run (`may_hold_runs`) is one instance in its cell partition, or in the
// global partition while it moves, where that has room, or when it is skinned. Copies that can hold
// runs, zone copies (the slot table names PARTITION_ZONE for them; with them copies whose places a
// kernel writes, the other copies of a page that holds one, and copies whose model has since lost
// its chain), are partitioned as Benthin et al. 2026 (section 9.2) partition plants, but for those
// without runs while the global partition has them as movers: every frame each counts the instances
// it takes, its own and its runs', in the leaf of a counter grid over the scene that holds its
// position; each node of a tree over the grid sums its children; the cut is the nodes holding at
// most ZONE_INSTANCES whose parent holds more, a leaf over it included; each node of the cut takes
// a partition from a fixed pool by its index, hashed with linear probing, and keeps it until it
// leaves the cut; every instance of a copy goes in the partition of the cut node over its leaf,
// placed relative to the node's corner. The leaves and nodes are cubes at fixed places in the world
// (a node at level k spans 2^k leaves on each axis), up to one that holds the whole grid, so a grid
// the CPU grows or moves keeps every node they share and its partition (`zone_regrid`). A copy lies
// up to its node's edge from its partition's anchor, and its rays clear the rounding of where it
// lies (`SceneRoot.zone_frames`). A flat scene's nodes hold one layer of leaves, the paper's
// quadtree. Their work is mandatory, as the paper rewrites every animated and newly placed instance
// each frame.
//
// The zone copies no node's partition holds, those outside the grid or under a node whose probe
// found no partition, take the spill partition, placed relative to the render origin. A partition
// holds any number of the scene's instances (`Ptlas::limits`), so each always finds room and a copy
// at rest stays where it is.
//
// What a copy traces beyond its own instance it holds in runs of pool instances (`HeldRun`): a
// traced copy whose cut holds shapes traces one instance per element of its mesh, its shape's BLAS
// placed by the element and, while posed, by its part's pose (`run_elements`); one inside its
// animation range whose cut has animated part clusters traces each animated part's BLAS posed by
// `pose[part]`, its own instance tracing the cut's body BLAS. It rewrites them all when the copy
// changes. When only its pose may have moved it rewrites those whose part has another pose than they
// hold (`SceneRoot.part_poses`), and of the parts that still move only the ones the views met
// (`part_seen`): the others stay behind (`RunStateGpu.behind`), as rays trace and shade them where
// they were written, and catch up once met or once they rest, which a copy the views met nothing of
// looks for every REST_LOOKS frames. All of it is mandatory work, charged for a pose alone where the
// run's last job wrote some instance (RUN_MOVED), since a pose its writer holds still writes none.
// While a copy fades between two chain steps its slot's instance traces the nearer and a far run the
// farther step's cached cut, then that step's elements, all written non-opaque so hits test the fade;
// when the fade ends at the far step the far run becomes the near one, its body instance null. A copy
// whose run the pool refuses traces its cut whole instead, at rest; one whose cut places elements the
// model that stands in for its own (`ModelGpu.stand_in`, RT_REFUSED), or where none does its mesh's
// first level that holds them in its clusters (`MeshGpu.whole_cut`).
//
// Runs come in the size classes the CPU derives from the scene's meshes, each the smallest class
// that holds what the copy's current cut traces, wherever the pool has as many free instances in a
// row (`grant`); those a run frees are free from the next frame. A copy whose run's class no longer
// fits what it traces asks for one of the class that does, and keeps its run, where that still
// holds what it traces, until the pool grants it.
//
// A slot tracing a cluster BLAS built this frame (RT_CUT_BUILT) holds memory the next frame's
// builds reuse, so every operation on it is mandatory and it takes an update every frame it
// keeps one. A posed copy of an edit builds its body and part BLAS that way (CUT_PARTS), and one
// of its whole cut at rest. An edit's copies trace the elements it chose in clusters of their
// gathered cut placed by each element (`EditGpu`) and its other elements on their runs; a copy
// whose run the pool refuses, or whose gathered cut is not built, traces the edit's rest cut,
// which holds them all.
//
// Chain work is mandatory, a chain replacing a step's model included, so ray tracing changes step
// and model in the frame the copy does. So is the write of a copy whose placement, model or flags
// changed since its instance was written, or whose instance a rebase moves, and the null write of
// one no ray meets any more: a view's camera rays would show it where it no longer is, and every hit
// resolves through its record as it is now. And so is the first write of a copy, which camera rays
// pass through until then: what it takes the place of, a page's aggregate or copies removed in the
// same frame, is gone already. What can wait is a copy crossing its ray range, one at rest leaving
// the global partition for its cell's, and an update to another cut.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_shaders.trace;
import orr_gpu.rtas;
import orr_scene.hit;
import orr_scene.runs;
import orr_scene.lights;
import orr_scene.producer;
import orr_scene.scene_may;
import orr_scene.visibility;

// The per-slot kernels are made with and without MAY2_ZONES and `section_masks`,
// and `write_runs` with and without the latter.
export static const bool PATH_SPECIALIZES = true;

// Whether a copy may hide sections, which rays trace through the BLAS built under its section mask
// (`MeshGpu.masks`): 0 in the kernels of a scene where none does.
#ifdef ORR_UNSPECIALIZED
static const uint section_masks = 1;
#else
[vk::constant_id(114)] const uint section_masks = 1;
#endif

bool hides_sections()
{
    return section_masks != 0;
}

[Host] static const uint PARTITION_NONE = 0xffffffff;
// A zone copy's entry in the slot table.
[Host] static const uint PARTITION_ZONE = 0xfffffffd;
[Host] static const uint DISTANCE_BUCKETS = 64;
// Rows of run demand per class: the distance buckets, then runs held before a rebuild, granted
// first so a rebuild keeps what its copies held where the pool still has room for it.
static const uint KEPT_ROW = DISTANCE_BUCKETS;
[Host] static const uint GRANT_ROWS = DISTANCE_BUCKETS + 1;
// Frames a cell copy's optional work waits at most: past them it is mandatory, so work the budget
// defers frame after frame is not starved.
static const uint DEFER_FRAMES = 30;
/// Frames a copy whose parts no view meets goes at most between two looks at whether they rest.
[Host] public static const uint REST_LOOKS = 16;

// The zone tree. ZONE_INSTANCES is the paper's T.
[Host] static const uint ZONE_INSTANCES = 1024;
static const uint ZONE_PROBE_REHASH = 32;
static const uint ZONE_PROBE_LIMIT = 1024;
// `PtlasGpu.zone_table` of a free zone partition.
static const uint ZONE_FREE = 0xffffffff;
// m: how far from a zone grid's corner copies count toward the next grid, whose arithmetic then stays
// in i32. A kernel may place them anywhere.
[Host] static const uint ZONE_REACH = 1 << 28;
// In place of a node's partition where it has none, and of the leaf of a copy outside the grid:
// the copies take the spill partition.
static const uint ZONE_NONE = 0xfffffffe;
// `ZoneGpu.flags`.
static const uint ZONE_OWNS = 1;           // a node of the cut, which holds its partition
static const uint ZONE_UPDATED = 2;        // it took its partition this frame

// `PtlasGpu.counters`. Those from COUNTERS_CLEARED on persist across the frames of a PTLAS.
[Host] static const uint COUNTER_WRITES = 0;
[Host] static const uint COUNTER_UPDATES = 1;
[Host] static const uint COUNTER_TRANSLATES = 2;
static const uint COUNTER_MANDATORY = 3;   // rebuilt instances of mandatory work
[Host] static const uint COUNTER_REBUILT = 4;     // rebuilt instances admitted, mandatory included
[Host] static const uint COUNTER_DEFERRED = 5;    // operations left for a later frame
[Host] static const uint COUNTER_MAX_AGE = 6;     // frames the oldest deferred operation has waited
[Host] static const uint COUNTER_DROPPED = 7;     // records past their array's capacity
static const uint COUNTER_CUTOFF = 8;      // the first bucket not admitted whole
static const uint COUNTER_REMAINING = 9;   // budget left for the cutoff bucket
static const uint COUNTER_CLAIMED = 10;    // budget the cutoff bucket has claimed
static const uint COUNTER_BELOW = 11;      // budget the buckets before the cutoff took
static const uint COUNTER_GLOBAL_CLAIMS = 12;
[Host] static const uint COUNTER_RUNS_REFUSED = 13; // runs not taken: no grant
[Host] static const uint COUNTER_POOL_REFUSED = 14; // pool instances the runs refused would have taken
[Host] static const uint COUNTER_POOL_BUMP = 15;  // pool instances before the pool's unlisted rest (POOL_BUMP)
[Host] static const uint COUNTER_ZONE_SPILLED = 16; // zone instances in the spill partition
[Host] static const uint COUNTER_ZONES_FAILED = 17; // nodes the probe found no zone partition for
[Host] static const uint COUNTER_STATES_REFUSED = 18; // copies that found no run state: the table was full
[Host] static const uint COUNTER_ZONE_PARTITIONS = 19; // zone partitions the cut holds
static const uint COUNTER_RUN_JOBS = 20;   // jobs in `run_jobs`
static const uint COUNTER_MOVERS = 21;     // copies that would sit in the global partition while they move
// The box of the zone copies' positions within ZONE_REACH of the zone grid's corner, m from it, as
// `ordered` floats; then the grid's corner as `ZoneGridGpu.cell` and `corner`.
[Host] static const uint COUNTER_BOX_LO = 22;
[Host] static const uint COUNTER_BOX_HI = 25;
[Host] static const uint COUNTER_ZONE_CELL = 28;
[Host] static const uint COUNTER_ZONE_ORIGIN = 31;
[Host] static const uint COUNTER_SMALL = 34;
static const uint COUNTERS_CLEARED = 35;
[Host] static const uint COUNTER_GLOBAL = 35;     // movers in the global partition
[Host] static const uint COUNTER_PARTS = 36;      // instances the held runs trace
static const uint COUNTER_PRODUCERS = 37;  // producer instances, all in the global partition
[Host] static const uint COUNTER_POOL_HELD = 38;  // pool instances the held runs take, by their classes' sizes
[Host] static const uint COUNTER_ZONED = 39;      // copies whose instance is in a zone partition or the spill partition
static const uint COUNTER_ZONE_SPILLED_LAST = 40; // COUNTER_ZONE_SPILLED of the frame before
// COUNTER_MOVERS of the frame before; of a new PTLAS more than its global partition takes.
static const uint COUNTER_MOVERS_LAST = 41;
[Host] static const uint COUNTER_STATES = 42;     // run states the copies hold
[Host] static const uint COUNTERS = 43;

// `PtlasRoot.flags`.
[Host] static const uint PTLAS_REBASE = 1;        // the render origin moved: mandatory work only
[Host] static const uint PTLAS_FIRST = 2;         // the first build: the persistent state starts at 0
// A new PTLAS of another layout replaces the last: every instance is written anew, as mandatory
// work, into the new instance indices, and the pool starts empty.
[Host] static const uint PTLAS_REBUILD = 4;
// The zone grid is new: every node starts out of the cut, and every zone partition free.
[Host] static const uint PTLAS_ZONES_ANEW = 8;
// The zone grid replaces the last over the same leaves: `zone_regrid` carries over the nodes they
// share.
[Host] static const uint PTLAS_ZONES_REGRID = 16;

// `PtlasGpu.pool_state`: the first pool instance of the pool's free rest, which no run holds and
// `find_free` does not look through, then what counts for one frame.
static const uint POOL_BUMP = 0;
static const uint POOL_TRANSLATES = 1;     // zone partition translations this frame writes
static const uint POOL_TAIL = 2;           // free pool instances right before POOL_BUMP, which `grant` moves back over them
[Host] static const uint MAX_CLASSES = 32;
// Per class: the free stretches `find_free` found, those of them `grant` has its own runs take,
// the cuts it makes for it in others, and the runs taken.
static const uint POOL_FOUND = 3;
static const uint POOL_OWN = POOL_FOUND + MAX_CLASSES;
static const uint POOL_CUTS = POOL_OWN + MAX_CLASSES;
static const uint POOL_TAKEN = POOL_CUTS + MAX_CLASSES;
[Host] static const uint POOL_STATE = POOL_TAKEN + MAX_CLASSES;
// Free stretches of a class a frame lists at most, and cuts it makes for one.
[Host] static const uint FREE_RUNS = 1 << 14;
[Host] static const uint RUN_CUTS = 128;
// Words of `PtlasGpu.part_free` a thread of `find_free` reads at most, about, for a free stretch:
// each read waits for the one before.
static const uint FREE_SPAN = 128;
// A run's class where no class holds it.
static const uint NO_CLASS = 0xff;

// `partition_state` bits.
static const uint PS_TOUCHED = 1;          // a write rebuilds the partition
static const uint PS_MANDATORY = 2;
static const uint PS_ADMITTED = 4;

// `PendingGpu.op`.
static const uint OP_NONE = 0;
static const uint OP_WRITE = 1;
static const uint OP_UPDATE = 2;
static const uint OP_NULL = 4;             // with OP_WRITE: disables the instance
static const uint OP_MANDATORY = 8;
static const uint OP_TAKE = 16;            // take a near run and write it
static const uint OP_RELEASE = 32;         // null-write the near run and release it
static const uint OP_POSE = 64;            // rewrite the near run
static const uint OP_SWAP = 128;           // release the near run and make the far run the near one
static const uint OP_PARTS = OP_TAKE | OP_RELEASE | OP_POSE | OP_SWAP;
static const uint OP_FAR_TAKE = 256;       // take a far run and write it
static const uint OP_FAR_WRITE = 512;      // rewrite the far run
static const uint OP_FAR_RELEASE = 1024;   // null-write the far run and release it
static const uint OP_FAR = OP_FAR_TAKE | OP_FAR_WRITE | OP_FAR_RELEASE;
static const uint OP_INTERIOR = 2048;      // the slot holds MASK_INTERIOR instances: their box goes into the scene's
static const uint OP_SEEN = 4096;          // with OP_POSE: only the pose moved, so instances the views missed keep theirs
static const uint OP_POSED = 8192;         // the near run holds the copy's posed parts after its elements
static const uint OP_KEPT = 16384;         // with OP_TAKE: the slot held a near run before the rebuild (KEPT_ROW)
static const uint OP_FAR_KEPT = 32768;     // with OP_FAR_TAKE: the slot held a far run before the rebuild
static const uint OP_ZONE = 65536;         // a copy of the zone tree, or one leaving it: `settle` completes it
// A copy of the zone tree: `partition` is the zone leaf it counted in and, after `settle`, its
// zone's partition.
static const uint OP_LEAF = 131072;

// A cell partition: the world cell its transforms are relative to and the copies it holds.
struct PartitionGpu
{
    int3 cell;
    uint count;
}

// A node of the zone tree: while it is in the cut, its zone partition, or ZONE_NONE where it found
// none in the pool or holds more than one takes.
struct ZoneGpu
{
    uint partition;
    uint flags;            // ZONE_*
}

// The index of place `c` in a box of `d` places, x first.
uint zone_index_of(uint3 c, uint3 d)
{
    return c.x + d.x * (c.y + d.y * c.z);
}

// The place of index `i` in a box of `d` places (`zone_index_of`).
uint3 zone_place_of(uint i, uint3 d)
{
    return uint3(i % d.x, (i / d.x) % d.y, i / (d.x * d.y));
}

// The grid of cubic leaves the zone tree stands on. A node at level k holds the leaves whose
// numbers shifted down by k are its, so the arithmetic shifts floor negative ones too. The nodes
// lie level by level from the leaves, each level's by `zone_index_of`.
struct ZoneGridGpu
{
    int3 cell;             // the world cell its corner is in
    uint top;              // the tree's top level
    int3 corner;           // m, its corner from `cell`'s, whole
    int edge;              // m, a leaf's edge, whole
    int3 base;             // its first leaf, as the tree numbers leaves
    uint nodes;            // the tree's, over every level
    uint3 dims;            // its leaves per axis
    uint _pad;

    // Nodes per axis at level `k` above the leaves.
    uint3 level_dims(uint k)
    {
        return uint3(((base + int3(dims) - 1) >> int(k)) - (base >> int(k)) + 1);
    }

    uint level_nodes(uint k)
    {
        uint3 d = level_dims(k);
        return d.x * d.y * d.z;
    }

    // The place among the nodes at level `k` of the one over leaf `leaf` of the grid.
    uint3 over(uint3 leaf, uint k)
    {
        return uint3(((base + int3(leaf)) >> int(k)) - (base >> int(k)));
    }

    // The level of node `n`, in `first` the level's first node and in `c` its place in the level.
    uint level_of(uint n, out uint first, out uint3 c)
    {
        uint k = 0;
        first = 0;
        for (uint nodes = level_nodes(0); n >= first + nodes; nodes = level_nodes(k))
        {
            first += nodes;
            k++;
        }
        c = zone_place_of(n - first, level_dims(k));
        return k;
    }
}

// The world point a zone partition's instances are placed relative to: the corner of the node
// that took it last.
struct ZoneAnchorGpu
{
    int3 cell;
    uint _pad0;
    float3 offset;         // m from `cell`'s corner, whole
    uint _pad1;
}

// A size class of runs, and the entries of `free_runs` for the free stretches that hold one of its
// runs and none of the next class.
struct PoolClassGpu
{
    uint size;
    uint free;
    uint room;
}

// `count` pool instances that no run holds, from `start` on.
struct FreeRunGpu
{
    uint start;
    uint count;
}

// Pool instances from `start` on that one class takes, a run after the other; its first is the
// class's `before`-th of the frame's cuts.
struct RunCutGpu
{
    uint start;
    uint before;
}

// A partition translation to write this frame.
struct TranslateJob
{
    float3 translation;
    uint partition;
}

// One slot's operation this frame.
struct PendingGpu
{
    uint op;               // OP_*
    uint partition;        // the partition written or updated, global_partition() for the global one; with OP_LEAF a zone leaf or ZONE_NONE
    uint64_t blas;         // the body BLAS with a near run, else the rest-pose BLAS
    uint64_t rest;         // the rest-pose BLAS
    uint2 key;
    uint size;             // instances the near run traces past its body
    // A byte each from the low one: the cut, the cut of the far run's body, and the classes of the
    // near and far runs taken, NO_CLASS where none is (`pending_cuts`). They share a word because
    // `want` storing the record a byte at a time is slower than in whole words.
    uint cuts;
}

// `PendingGpu.cuts` of its four fields.
uint pending_cuts(uint cut, uint far_cut, uint near_class, uint far_class)
{
    return cut | (far_cut << 8) | (near_class << 16) | (far_class << 24);
}

uint pending_cut(PendingGpu op)
{
    return op.cuts & 0xff;
}

uint pending_far_cut(PendingGpu op)
{
    return (op.cuts >> 8) & 0xff;
}

uint pending_near_class(PendingGpu op)
{
    return (op.cuts >> 16) & 0xff;
}

uint pending_far_class(PendingGpu op)
{
    return op.cuts >> 24;
}

// Up to JOB_INSTANCES instances of a run, which a workgroup of `write_runs` takes one to a thread.
struct RunJobGpu
{
    uint copy;             // the run's copy as `part_slots` names it; with JOB_NULL the partition the instances leave
    uint first;            // the first of them in the run; with JOB_NAME and JOB_NULL in the pool
    uint record;           // with JOB_WRITE and JOB_NULL: the first's record of the frame's writes
    uint size;             // how many, and what is done with them (JOB_*) from JOB_KIND_SHIFT
}
[Host] static const uint JOB_INSTANCES = 64;
static const uint JOB_KIND_SHIFT = 8;
static const uint JOB_NAME = 0;            // name their copy in `part_slots`
static const uint JOB_NULL = 1;            // null-write them
static const uint JOB_WRITE = 2;           // write them, null past the run's count
static const uint JOB_REPOSE = 3;          // write those the pose moved and the views met
static const uint JOB_BOUNDS = 4;          // write none

struct PtlasGpu
{
    PartitionGpu* partitions;
    uint* partition_state; // per cell partition, then the global partition, then the zone partitions and the spill partition
    uint* buckets;         // DISTANCE_BUCKETS costs in rebuilt instances
    uint* counters;        // COUNTER_*
    uint* instances;       // where the PTLAS keeps its instances, which `store` then writes in place
                           // and `PtlasRoot.writes` and `updates` only name; or null
    uint8_t* translates;   // the CPU's jobs, then the zone partitions'
    uint8_t* commands;
    uint* command_count;
    uint* pool_state;      // POOL_*
    PoolClassGpu* classes; // `class_count` entries, smallest first
    uint* part_free;       // a bit per pool instance: no run holds it
    FreeRunGpu* free_runs; // per class, from its `free` entry: the free stretches found this frame
    RunCutGpu* run_cuts;   // RUN_CUTS per class
    uint* demand;          // per class and row (GRANT_ROWS): the runs this frame asks for
    uint* granted;         // the runs `grant` grants of those
    uint* claimed;         // the runs copies have taken of those
    uint* zone_table;      // per zone partition: the node holding it, or ZONE_FREE
    ZoneAnchorGpu* zone_anchors; // per zone partition
    RunJobGpu* run_jobs;
    uint* run_args;        // the grid of `write_runs`
    uint zone_pool;        // zone partitions
    uint partition_count;  // cell partitions
    uint global_capacity;  // movers the global partition takes
    uint class_count;
}

struct PtlasRoot
{
    SceneRoot* scene;
    PtlasGpu* ptlas;
    uint8_t* writes;       // room for a record of every slot of the frame's awake blocks and of every
                           // instance that is no slot's
    uint8_t* updates;      // the last `update_capacity` records of `writes`' memory, filled from its end:
                           // an instance is written or updated in a frame, never both
    uint write_capacity;
    uint update_capacity;
    uint slots;            // slots to walk
    uint budget;           // rebuilt instances beyond mandatory work
    uint flags;            // PTLAS_*
    uint proxies;          // medium and light proxies set
    TranslateJob* translate_jobs;
    uint translate_count;
    uint proxy_job_count;
    uint* proxy_jobs;      // medium proxies whose instance this frame writes, and LIGHT_JOB | LightId
    PendingGpu* pending;   // per slot of the frame's awake blocks, by `awake_place`: its operation
    uint* slot_partition;  // per slot: its cell partition, PARTITION_ZONE or PARTITION_NONE
    uint64_t proxy_blas;   // the BLAS every medium and light proxy traces
    uint* last_pixels;     // per pool instance: SceneRoot.part_pixels of the previous frame
    // The zone tree, over a grid that the CPU sizes to the box of the zone copies' positions; a new
    // grid comes with PTLAS_ZONES_ANEW, or PTLAS_ZONES_REGRID.
    uint* zone_counts;     // per node: the instances its copies take this frame
    ZoneGpu* zones;        // per node
    ZoneGpu* zones_before; // with PTLAS_ZONES_REGRID: the last grid's nodes
    ZoneGridGpu* grid;     // of no node where the scene has no zone copy
    ZoneGridGpu* grid_before; // with PTLAS_ZONES_REGRID
    uint64_t _pad0;
}
ORR_ROOT(PtlasRoot);

uint global_partition()
{
    return root.ptlas.partition_count;
}

// Whether partition `p` is a zone partition or the spill partition.
bool zone_partition(uint p)
{
    return p > global_partition();
}

// The spill partition, which comes after the zone partitions.
uint spill_partition()
{
    return global_partition() + 1 + root.ptlas.zone_pool;
}

// The entry of `PtlasGpu.zone_table` and `zone_anchors` of zone partition `p`.
uint zone_slot(uint p)
{
    return p - global_partition() - 1;
}

// Gives zone partition `p` back to the pool.
void free_zone(PtlasGpu* t, uint p)
{
    uint was;
    InterlockedExchange(t.zone_table[zone_slot(p)], ZONE_FREE, was);
}

uint partition_cost(uint p)
{
    PtlasGpu* t = root.ptlas;
    if (p < t.partition_count)
        return t.partitions[p].count;
    if (p == spill_partition())
        return max(t.counters[COUNTER_ZONE_SPILLED_LAST], 1u);
    if (may2(MAY2_ZONES) && zone_partition(p))
    {
        uint node = t.zone_table[zone_slot(p)];
        return node != ZONE_FREE ? max(root.zone_counts[node], 1u) : 1;
    }
    return max(t.counters[COUNTER_GLOBAL] + t.counters[COUNTER_PRODUCERS] + root.proxies, 1u);
}

// Integer distance of world cell `cell` from the nearest focus's; 0 without a focus.
uint cell_bucket(int3 cell)
{
    SceneRoot* s = root.scene;
    if (s.focus_count == 0)
        return 0;
    uint nearest = DISTANCE_BUCKETS - 1;
    for (uint k = 0; k < s.focus_count; k++)
        nearest = min(nearest, uint(max_component(abs(cell - s.foci[k].cell.xyz))));
    return nearest;
}

// Integer cell distance of a cell partition from the nearest focus; 0 for the others, whose work
// is mandatory.
uint partition_bucket(uint p)
{
    PtlasGpu* t = root.ptlas;
    if (p >= t.partition_count)
        return 0;
    return cell_bucket(t.partitions[p].cell);
}

// The world point the instances of partition `p` are placed relative to, as a cell and `offset`
// in m from it: the render origin for the global partition and the spill partition, a cell
// partition's cell, and the corner of the node that holds a zone partition.
int3 partition_anchor(SceneRoot* s, PtlasGpu* t, uint p, out float3 offset)
{
    offset = float3(0.0);
    if (p == global_partition() || p == spill_partition())
        return s.origin_cell.xyz;
    if (p < global_partition())
        return t.partitions[p].cell;
    ZoneAnchorGpu a = t.zone_anchors[zone_slot(p)];
    offset = a.offset;
    return a.cell;
}

// The placement of entry `index` of group `g` relative to partition `p`'s anchor.
bool partition_placement(SceneRoot* s, PtlasGpu* t, GroupGpu* g, uint index, uint p, out Placement pl)
{
    float3 offset;
    int3 cell = partition_anchor(s, t, p, offset);
    return placement(g, false, index, cell, offset, uint(s.origin_cell.w), pl);
}

// The rays a copy of `mesh` with instance flags `flags` meets, from the sections it shows, as
// `PartGpu.sections`.
uint section_ray_mask(MeshGpu* mesh, uint shown, uint flags)
{
    uint mask = 0;
    if ((mesh.opaque_sections & shown) != 0)
        mask |= opaque_ray_mask(flags);
    if (layer_traced(flags) && (mesh.layer_sections & shown) != 0)
        mask |= MASK_DIELECTRIC;
    if (layer_traced(flags) && (mesh.dielectric_sections & shown) != 0)
        mask |= MASK_INTERIOR;
    return mask;
}

// What copy `inst` shows of its sections, bit per section below 32; only the first 16 hide.
uint shown_sections(InstanceGpu inst)
{
    return ~hidden_sections(inst);
}

uint mix(uint h, uint v)
{
    h ^= v;
    h *= 0x9e3779b1u;
    return h ^ (h >> 15);
}

// A hash of what a write puts in the PTLAS besides the BLAS: transform and the anchor it is
// relative to, model and shown sections, which set its mask.
uint2 instance_key(GroupGpu* g, InstanceGpu inst)
{
    float3x4 m = group_transform(g, inst.group_index);
    uint a = 0x811c9dc5u;
    uint b = 0x01000193u;
    for (uint k = 0; k < 3; k++)
    {
        a = mix(a, asuint(g.anchor_cell[k]));
        b = mix(b, asuint(g.anchor_offset[k]) + 0x632be5abu);
    }
    for (uint r = 0; r < 3; r++)
    {
        for (uint c = 0; c < 4; c++)
        {
            a = mix(a, asuint(m[r][c]));
            b = mix(b, asuint(m[r][c]) + 0x632be5abu);
        }
    }
    uint shown = shown_sections(inst);
    // The kinds of ray it meets are in its mask.
    a = mix(mix(a, inst.model), shown ^ (uint(inst.flags) << 24));
    b = mix(mix(b, inst.group), inst.model ^ (shown << 16));
    return uint2(a, b);
}

// Whether copy `index` of group `g` moved this frame. Without the transforms of the last one, the
// group's or those of the palette it hangs from, `rekeyed` tells: whether its key is another than
// it was last written with.
bool moved(GroupGpu* g, uint index, bool rekeyed)
{
    if (g.anew != 0 || (may2(MAY2_SKINNING) && group_palette(g).anew != 0))
        return rekeyed;
    if (g.frame == 0 && g.previous == g.current)
        return false;
    float3x4 a = group_transform(g, index);
    float3x4 b = previous_group_transform(g, index);
    return any(a[0] != b[0]) || any(a[1] != b[1]) || any(a[2] != b[2]);
}

// The BLAS of list `list` of a CUT_PARTS slot built this frame; 0 when it holds no cluster.
uint64_t part_list_blas(SceneRoot* s, SlotCutGpu* c, uint list)
{
    PartListGpu l = s.cut.part_lists[c.rt_parts + list];
    return l.count > 0 ? s.cut.job_blas[l.job] : 0;
}

// The sections copy `inst` of `model` hides, a bit each, as the scene counts its section masks.
uint section_mask(InstanceGpu inst, ModelGpu* model)
{
    return hidden_sections(inst) & ((1u << min(model.section_count, 16u)) - 1);
}

// The BLAS table of `mesh` under section mask `mask`, other than 0, found in its mask table,
// which ascends by mask; null where the table holds no such mask.
uint64_t* mask_blas(MeshGpu* mesh, uint mask)
{
    uint lo = 0;
    uint hi = mesh.mask_count;
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2;
        MaskGpu m = mesh.masks[mid];
        if (m.mask == mask)
            return m.blas;
        if (m.mask < mask)
            lo = mid + 1;
        else
            hi = mid;
    }
    return nullptr;
}

// The rest-pose and body BLAS of `cut` for the copy's section mask; false when the mask
// names a set whose BLAS are not built. A cut built by part holds its whole cut at rest in its
// last list, which a copy whose run the pool refuses traces.
bool cut_blas(SceneRoot* s, SlotCutGpu* c, MeshGpu* mesh, ModelGpu* model, InstanceGpu inst, uint cut, out uint64_t rest, out uint64_t body)
{
    if (cut == RT_CUT_BUILT)
    {
        bool parted = (c.flags & CUT_PARTS) != 0;
        rest = parted ? part_list_blas(s, c, 1 + mesh.animated_parts) : s.cut.job_blas[c.rt_job];
        body = parted ? part_list_blas(s, c, 0) : rest;
        return true;
    }
    RtCutGpu k = mesh.rt_cuts[cut];
    rest = k.blas;
    body = k.body;
    uint mask = section_mask(inst, model);
    if (!hides_sections() || mask == 0)
        return true;
    uint64_t* blas = mask_blas(mesh, mask);
    rest = blas != nullptr ? blas[cut] : 0;
    body = blas != nullptr ? blas[mesh.rt_cut_count + cut] : 0;
    return blas != nullptr;
}

// Whether the pose of a copy of record `inst` and run state `rs` may have moved instances of its near
// run since they were last written: this frame, or in one that left them behind.
bool pose_pending(SceneRoot* s, InstanceGpu inst, RunStateGpu* rs)
{
    GroupGpu* g = s.groups + inst.pose_group;
    return g.previous != g.current || g.anew != 0 || rs.behind != 0;
}

// Whether part `part` has another pose than `held`.
bool pose_moved(SceneRoot* s, InstanceGpu inst, MeshGpu* mesh, uint part, float3x4 held)
{
    float3x4 now;
    part_pose(s, inst, mesh, part, false, now);
    return any(now[0] != held[0]) || any(now[1] != held[1]) || any(now[2] != held[2]);
}

// Whether the views met instance `j` of near run `near` of a copy whose slot state's `pixels` is
// `pixels` in at least COVERAGE_PIXELS pixels last frame, or the raster drew some of the copy,
// whose pixels name no instance; always for copies of a `model` of other chains, whose hits count
// nothing.
bool part_seen(uint pixels, HeldRun near, ModelGpu* model, uint j)
{
    return (model.chain_flags & CHAIN_PIXELS) == 0 || (pixels & (PIXELS_DRAWN << 16)) != 0
        || root.last_pixels[(near.start & RUN_START) + j] >= COVERAGE_PIXELS;
}

// Whether the near run of a copy of `model` with slot state `st` must follow its pose: some
// instance of it was seen (`part_seen`, MARK_SEEN_LAST).
bool parts_seen(SlotStateGpu* st, ModelGpu* model)
{
    return (model.chain_flags & CHAIN_PIXELS) == 0 || (st.pixels & (PIXELS_DRAWN << 16)) != 0 || (st.marks & MARK_SEEN_LAST) != 0;
}

// Charges a write to partition `p` that rebuilds it (by its cost), once a frame, or once more where
// it turns mandatory.
void charge_write(uint p, bool mandatory)
{
    PtlasGpu* t = root.ptlas;
    mandatory = mandatory || (root.flags & PTLAS_REBUILD) != 0;
    uint must = mandatory ? PS_MANDATORY : 0;
    uint prev;
    InterlockedOr(t.partition_state[p], PS_TOUCHED | must, prev);
    if ((prev & PS_MANDATORY) != 0 || ((prev & PS_TOUCHED) != 0 && !mandatory))
        return;
    // One charged as optional before keeps that charge in its bucket too: counting it twice
    // only defers optional work.
    if (mandatory)
        InterlockedAdd(t.counters[COUNTER_MANDATORY], partition_cost(p));
    else
        InterlockedAdd(t.buckets[partition_bucket(p)], partition_cost(p));
}

// Charges the partition held run `r` is in where that is another than `partition`, which it goes to
// with its copy's instance and which the copy charges.
void charge_run(HeldRun r, uint partition)
{
    if (r.count != 0 && r.partition != partition)
        charge_write(r.partition, true);
}

// Partition `p` of these kernels as the PTLAS numbers it: the cell partitions, then the zone
// partitions and the spill partition, and the global partition apart.
uint ptlas_partition(uint p)
{
    return p == global_partition() ? PTLAS_GLOBAL_PARTITION : p < global_partition() ? p : p - 1;
}

// The first value of counter `i` in a frame.
uint counter_start(uint i)
{
    if (i >= COUNTER_BOX_LO && i < COUNTER_BOX_HI)
        return ordered(asfloat(0x7f800000u));
    if (i >= COUNTER_BOX_HI && i < COUNTER_ZONE_CELL)
        return ordered(asfloat(0xff800000u));
    if (i >= COUNTER_ZONE_CELL && i < COUNTER_ZONE_ORIGIN)
        return asuint(root.grid.cell[i - COUNTER_ZONE_CELL]);
    if (i >= COUNTER_ZONE_ORIGIN && i < COUNTERS_CLEARED)
        return asuint(root.grid.corner[i - COUNTER_ZONE_ORIGIN]);
    return i == COUNTER_MOVERS_LAST ? 0xffffffff : 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    SceneRoot* s = root.scene;
    bool anew = (root.flags & (PTLAS_FIRST | PTLAS_REBUILD)) != 0;
    uint i = grid_thread(id);
    if (i <= spill_partition())
        t.partition_state[i] = 0;
    if (i < DISTANCE_BUCKETS)
        t.buckets[i] = 0;
    if (i == COUNTER_ZONE_SPILLED && !anew)
        t.counters[COUNTER_ZONE_SPILLED_LAST] = t.counters[COUNTER_ZONE_SPILLED];
    if (i == COUNTER_MOVERS && !anew)
        t.counters[COUNTER_MOVERS_LAST] = t.counters[COUNTER_MOVERS];
    if (i < (anew ? COUNTERS : COUNTERS_CLEARED))
        t.counters[i] = counter_start(i);
    if (i < t.class_count * GRANT_ROWS)
    {
        t.demand[i] = 0;
        t.claimed[i] = 0;
    }
    if (i < s.part_capacity)
        s.part_pixels[i] = 0;
    if (i < root.grid.nodes)
        root.zone_counts[i] = 0;
    if (i < POOL_STATE && (anew || i != POOL_BUMP))
        t.pool_state[i] = 0;
    if (i < 6)
        s.interior[i < 3 ? i : i + 1] = ordered(asfloat(i < 3 ? 0x7f800000u : 0xff800000u));
    // A new grid starts with no node in the cut and every zone partition free; one that replaces
    // the last over the same leaves takes back the partitions of the nodes it keeps
    // (`zone_regrid`).
    bool fresh = anew || (root.flags & PTLAS_ZONES_ANEW) != 0;
    if (fresh && i < root.grid.nodes)
        root.zones[i] = ZoneGpu();
    if ((fresh || (root.flags & PTLAS_ZONES_REGRID) != 0) && i < t.zone_pool)
        t.zone_table[i] = ZONE_FREE;
    if (!anew)
        return;
    // A new PTLAS starts with the pool empty and no run seen.
    if (i < (s.part_capacity + 31) / 32)
        t.part_free[i] = ~0u;
    if (i < s.part_capacity)
        root.last_pixels[i] = 0;
    if (s.zone_frames != nullptr && i < s.part_base)
        s.zone_frames[i] = 0.0;
}

// The world point the instances of partition `p` are placed relative to, in render space.
float3 partition_shift(SceneRoot* s, PtlasGpu* t, uint p)
{
    float3 offset;
    int3 cell = partition_anchor(s, t, p, offset);
    return float3((cell - s.origin_cell.xyz) << uint(s.origin_cell.w)) + offset;
}

// Grows the scene's box of the instances that may show dielectric-class geometry (`interior`) by
// write `w` of an instance of `partition`, which lies relative to the partition's anchor, as its
// translation places it: by its box there, grown by the rounding of its render-space coordinates.
void merge_interior(SceneRoot* s, PtlasGpu* t, PtlasWrite w, uint partition)
{
    if (w.blas == 0 || (w.mask & MASK_INTERIOR) == 0)
        return;
    float3 shift = partition_shift(s, t, partition);
    float3 lo = float3(w.aabb_min[0], w.aabb_min[1], w.aabb_min[2]) + shift;
    float3 hi = float3(w.aabb_max[0], w.aabb_max[1], w.aabb_max[2]) + shift;
    float pad = F32_PRECISION * max(max_component(abs(lo)), max_component(abs(hi)));
    for (uint c = 0; c < 3; c++)
    {
        InterlockedMin(s.interior[c], ordered(lo[c] - pad));
        InterlockedMax(s.interior[4 + c], ordered(hi[c] + pad));
    }
}

// Grows the scene's box of the instances that may show dielectric-class geometry by those slot
// `slot` holds: its instance, as the write that put it in the PTLAS made it, and its runs that no
// job of the frame writes, a bit each in `written`, whose jobs grow it by the others. Their writes
// are mandatory (`want`), so this frame's tables give each instance as the PTLAS holds it.
void slot_interior(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st, uint slot, uint written)
{
    SlotPtlasGpu* pt = s.slot_ptlas + slot;
    if ((st.rt_flags & (RT_WRITTEN | RT_INTERIOR)) == (RT_WRITTEN | RT_INTERIOR))
    {
        InstanceGpu inst = traced_step_record(s, slot_record(s, slot), (st.rt_flags >> RT_STEP_SHIFT) & CHAIN_STEP_MASK);
        inst = held_record(s, inst, st.rt_flags);
        inst.flags = uint8_t(ranged_flags(inst.flags, st.rt_flags));
        merge_interior(s, t, copy_write(s, t, slot, pt.partition, inst, pt.blas), pt.partition);
    }
    RunStateGpu* rs = run_state(s, st.runs);
    for (uint which = 0; rs != nullptr && which < 2; which++)
    {
        HeldRun r = rs.runs[which];
        if ((r.flags & RUN_INTERIOR) != 0 && ((written >> which) & 1) == 0)
            push_run(t, JOB_BOUNDS, run_copy(slot, which), 0, r.count, 0);
    }
}

// The class of a run of `n` instances: the smallest that holds it, or NO_CLASS.
uint pool_class(uint n)
{
    PtlasGpu* t = root.ptlas;
    for (uint c = 0; c < t.class_count; c++)
    {
        if (t.classes[c].size >= n)
            return c;
    }
    return NO_CLASS;
}

// The class of run record `r`.
uint run_class(HeldRun r)
{
    return r.start >> RUN_CLASS_SHIFT;
}

// The instances run record `r` takes of the pool.
uint run_capacity(HeldRun r)
{
    return root.ptlas.classes[run_class(r)].size;
}

// Marks the `n` pool instances from `start` on as free, or with `free` false as held.
void mark_free(PtlasGpu* t, uint start, uint n, bool free)
{
    uint end = start + n;
    for (uint at = start; at < end;)
    {
        uint bit = at % 32;
        uint bits = min(32 - bit, end - at);
        if (bits == 32)
            t.part_free[at / 32] = free ? ~0u : 0;
        else if (free)
            InterlockedOr(t.part_free[at / 32], ((1u << bits) - 1) << bit);
        else
            InterlockedAnd(t.part_free[at / 32], ~(((1u << bits) - 1) << bit));
        at += bits;
    }
}

// The class of the largest runs `n` free instances hold, or NO_CLASS.
uint free_class(PtlasGpu* t, uint n)
{
    uint c = 0;
    while (c < t.class_count && t.classes[c].size <= n)
        c++;
    return c == 0 ? NO_CLASS : c - 1;
}

// The bits of word `w` of `part_free` before the first pool instance of the pool's free rest,
// `bump`.
uint free_word(PtlasGpu* t, uint w, uint bump)
{
    uint free = t.part_free[w];
    return bump >= 32 * (w + 1) ? free : free & ((1u << (bump % 32)) - 1);
}

// Per word of `part_free`: lists the free stretches of the pool that start in it by the largest
// class they hold, for `grant`, but for the one that ends at the pool's free rest and joins it
// (POOL_TAIL). A stretch ends every `span` words of the pool where all of them before are free, so
// none takes a thread long and each piece still holds a run of any class.
[shader("compute")]
[numthreads(64, 1, 1)]
void find_free(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    uint w = grid_thread(id);
    uint bump = t.pool_state[POOL_BUMP];
    uint words = (bump + 31) / 32;
    if (w >= words)
        return;
    uint span = max(FREE_SPAN, (t.classes[t.class_count - 1].size + 31) / 32);
    uint free = free_word(t, w, bump);
    bool follows = w > 0 && (t.part_free[w - 1] >> 31) != 0;
    uint starts = free & ~((free << 1) | uint(follows));
    if (follows && w % span == 0 && (free & 1) != 0)
    {
        uint v = w;
        while (v > w - span && t.part_free[v - 1] == ~0u)
            v--;
        if (v == w - span)
            starts |= 1;
    }
    while (starts != 0)
    {
        uint bit = firstbitlow(starts);
        starts &= starts - 1;
        uint start = 32 * w + bit;
        uint held = ~(free >> bit);
        uint count = held == 0 ? 32 : firstbitlow(held);
        for (uint v = w + 1; 32 * v == start + count && v < words; v++)
        {
            if (v % span == 0 && count >= 32 * span)
                break;
            uint next = free_word(t, v, bump);
            count += next == ~0u ? 32 : firstbitlow(~next);
        }
        if (start + count == bump)
        {
            t.pool_state[POOL_TAIL] = count;
            continue;
        }
        uint c = free_class(t, count);
        if (c == NO_CLASS)
            continue;
        uint at;
        InterlockedAdd(t.pool_state[POOL_FOUND + c], 1, at);
        if (at < t.classes[c].room)
            t.free_runs[t.classes[c].free + at] = { start, count };
    }
}

// The row of run demand a zone copy of record `base` asks in: KEPT_ROW for one that held a run of
// its kind before a rebuild (`kept`), else the distance bucket of its group's anchor cell.
uint grant_row(SceneRoot* s, InstanceGpu base, bool kept)
{
    return kept ? KEPT_ROW : cell_bucket(s.groups[base.group].anchor_cell);
}

// Asks the pool in row `row` for a run of `n` instances for the copy of run state `rs`. Its class.
// A copy without a state can hold no run: it counts as refused, so the pool grows with the table of
// states, and its class is NO_CLASS.
uint ask_run(RunStateGpu* rs, uint n, uint row)
{
    PtlasGpu* t = root.ptlas;
    uint c = pool_class(n);
    if (c == NO_CLASS)
        return NO_CLASS;
    if (rs == nullptr)
    {
        InterlockedAdd(t.counters[COUNTER_POOL_REFUSED], t.classes[c].size);
        return NO_CLASS;
    }
    InterlockedAdd(t.demand[c * GRANT_ROWS + row], 1);
    return c;
}

// Counts the `n` instances a zone copy of record `base` takes this frame in the leaf of the grid
// that holds its position and in every node over it, and grows the box of the zone copies'
// positions by it. The leaf's node; ZONE_NONE for a copy outside the grid.
uint count_zone_copy(SceneRoot* s, PtlasGpu* t, InstanceGpu base, uint n)
{
    ZoneGridGpu grid = *root.grid;
    Placement pl;
    placement(s.groups + base.group, false, base.group_index, grid.cell, float3(grid.corner), uint(s.origin_cell.w), pl);
    bool near = all(abs(pl.translation) < float(ZONE_REACH));
    float3 lo = WaveActiveMin(near ? pl.translation : float3(asfloat(0x7f800000u)));
    float3 hi = WaveActiveMax(near ? pl.translation : float3(asfloat(0xff800000u)));
    if (WaveIsFirstLane())
    {
        for (uint c = 0; c < 3; c++)
        {
            InterlockedMin(t.counters[COUNTER_BOX_LO + c], ordered(lo[c]));
            InterlockedMax(t.counters[COUNTER_BOX_HI + c], ordered(hi[c]));
        }
    }
    // A copy placed or moved outside the grid since the CPU sized it from that box spills until the
    // CPU fits a grid that holds it.
    int3 at = int3(floor(pl.translation / float(grid.edge)));
    if (!near || any(at < 0) || any(at >= int3(grid.dims)))
    {
        InterlockedAdd(t.counters[COUNTER_ZONE_SPILLED], n);
        return ZONE_NONE;
    }
    uint3 leaf = uint3(at);
    // Each copy adds to every node over its leaf: a dispatch per level that summed its children
    // would cost more in barriers than these atomics do.
    uint first = 0;
    for (uint k = 0; k <= grid.top; k++)
    {
        uint3 d = grid.level_dims(k);
        InterlockedAdd(root.zone_counts[first + zone_index_of(grid.over(leaf, k), d)], n);
        first += d.x * d.y * d.z;
    }
    return zone_index_of(leaf, grid.dims);
}

// The partition of the node of the cut over leaf `leaf`, a leaf a copy counted in, or ZONE_NONE
// where the node has none, and in `updated` whether the node took it this frame. Where no node
// below the top level is in the cut, the top one is.
uint zone_partition_of(uint3 leaf, out bool updated)
{
    ZoneGridGpu grid = *root.grid;
    ZoneGpu z = ZoneGpu();
    uint first = 0;
    for (uint k = 0; k <= grid.top && (z.flags & ZONE_OWNS) == 0; k++)
    {
        uint3 d = grid.level_dims(k);
        z = root.zones[first + zone_index_of(grid.over(leaf, k), d)];
        first += d.x * d.y * d.z;
    }
    updated = (z.flags & ZONE_UPDATED) != 0;
    return z.partition;
}

// Decides each slot's work this frame. A copy of the zone tree's counts the instances it takes in
// its leaf and leaves its partition to `settle`, which also charges the work of copies leaving the
// tree and of runs, all of it mandatory; a cell copy's is charged here.
[shader("compute")]
[numthreads(64, 1, 1)]
void want(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    uint slot;
    if (!awake_slot(s, id, root.slots, slot))
        return;
    PtlasGpu* t = root.ptlas;
    InstanceGpu base = slot_record(s, slot);
    SlotStateGpu* st = s.slot_state + slot;
    SlotPtlasGpu* pt = s.slot_ptlas + slot;
    RunStateGpu* rs = run_state(s, st.runs);
    bool stateless = (st.marks & MARK_REFUSED) != 0;
    if (stateless)
        InterlockedAdd(t.counters[COUNTER_STATES_REFUSED], 1);
    // A rebuild's PTLAS holds none of what the slot wrote before, and its pool none of its runs.
    bool kept = false;
    bool far_kept = false;
    if ((root.flags & PTLAS_REBUILD) != 0)
    {
        st.rt_flags &= ~(RT_WRITTEN | RT_GLOBAL | RT_INTERIOR | RT_REFUSED);
        pt.blas = 0;
        if (rs != nullptr)
        {
            kept = rs.runs[RUN_NEAR].count != 0;
            far_kept = rs.runs[RUN_FAR].count != 0;
            rs.runs[RUN_NEAR] = HeldRun();
            rs.runs[RUN_FAR] = HeldRun();
        }
    }
    uint near = chain_near(st);
    bool fading = st.fade != 0;
    InstanceGpu inst = traced_step_record(s, base, near);
    bool seen = (st.rt_flags & RT_SEEN) != 0;
    bool written = (st.rt_flags & RT_WRITTEN) != 0;
    HeldRun near_held = held_run(rs, RUN_NEAR);
    HeldRun far_held = held_run(rs, RUN_FAR);
    // A slot whose instances may show dielectric-class geometry writes them the frame it asks,
    // so the scene's box of those (`slot_interior`) holds them where the PTLAS does.
    bool interior = (st.rt_flags & RT_INTERIOR) != 0 || ((near_held.flags | far_held.flags) & RUN_INTERIOR) != 0;
    bool holds_runs = near_held.count != 0 || far_held.count != 0;
    // A fade that ended at the step its far run holds makes that run the near one.
    bool swap = far_held.count != 0 && run_step(far_held) == near;
    HeldRun held = swap ? far_held : near_held;
    if (swap)
        far_held = HeldRun();
    // The instance holds another chain step, model or fade state than the copy shows: a
    // chain can replace a step's model, and a model past step 0 shows other materials,
    // sections and no pose.
    InstanceGpu shown = held_record(s, inst, st.rt_flags);
    bool refused = may2(MAY2_ELEMENTS) && (st.rt_flags & RT_REFUSED) != 0;
    bool stepped = written && (((st.rt_flags >> RT_STEP_SHIFT) & CHAIN_STEP_MASK) != near || st.rt_model != shown.model);
    // A copy that shows another row of hit records (another material set) takes its contribution
    // now, so traces through the records never read another row's.
    bool rerun = written && !stepped && pt.run != copy_run(s, shown);
    // The BLAS of a mask no copy names any more go once this frame has completed.
    bool remask = written && !stepped && uint(st.rt_mask) != section_mask(shown, s.models + shown.model);
    bool restep = stepped || (written && ((st.rt_flags & RT_FADING) != 0) != fading) || rerun;
    bool has_focus = s.focus_count != 0;
    // Zone copies take the zone tree's partitions. `settle` decides their partition and charges
    // their work, and that of copies leaving the tree and of runs. Of them, copies that can hold
    // runs hold them.
    ModelGpu* own = s.models + base.model;
    bool zone = may2(MAY2_ZONES) && root.slot_partition[slot] == PARTITION_ZONE;
    bool holder = zone && may_hold_runs(base, own);
    bool zoned = may2(MAY2_ZONES) && (zone || holds_runs || (written && zone_partition(pt.partition)));
    // Work a cell copy's partition deferred for DEFER_FRAMES frames is mandatory.
    bool aged = st.rt_age >= DEFER_FRAMES;

    PendingGpu op = PendingGpu();
    op.partition = pt.partition;
    uint cut = st.rt_lod;
    bool active = ray_traced(inst.flags);
    GroupGpu* g = s.groups + inst.group;
    ModelGpu* model = s.models + inst.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    Placement pl = Placement();
    // A skinned copy traces the BLAS its skinning built this frame, in the global partition.
    bool skinned = (inst.flags & INSTANCE_SKINNED) != 0;
    uint64_t skinned_blas = skinned && inst.pose_index < s.skinned_capacity ? s.skin_state[inst.pose_index].blas : 0;
    active = active && (st.rt_flags & RT_STOOD_IN) == 0 && focus_placement(s, g, inst.group_index, 0, pl);
    active = active && (skinned || mesh.rt_cut_count > 0);
    uint cell = !active ? PARTITION_NONE : skinned ? global_partition() : root.slot_partition[slot];
    active = active && cell != PARTITION_NONE;
    bool met = active;

    uint stable = MOVER_FRAMES;
    bool in_range = false;
    bool small = false;
    uint64_t body = 0;
    bool parted_built = false;
    if (active)
    {
        op.key = instance_key(g, inst);
        if (seen && moved(g, inst.group_index, written && any(pt.key != op.key)))
            stable = 0;
        else if (written || holds_runs)
            stable = min(uint(st.stable_frames) + 1, 255u);
        float3 center = place(pl, 0.5 * (model.bounds_min + model.bounds_max));
        float radius = 0.5 * length(model.bounds_max - model.bounds_min) * pl.scale;
        float range = instance_rt_range(inst) * ((st.rt_flags & RT_IN_RANGE) != 0 ? RT_HYSTERESIS : 1.0);
        float2 distances = focus_distances(s, center, radius);
        in_range = !has_focus || distances.x <= range;
        small = rt_small(s, inst, radius, distances.y, (st.rt_flags & RT_IN_RANGE) != 0);
        in_range = in_range && !small;
        InterlockedAdd(t.counters[COUNTER_SMALL], small ? 1 : 0);
    }
    if (active && skinned)
    {
        active = skinned_blas != 0;
        // An update keeps the instance's explicit AABB, which only a bounded mesh's reach
        // covers in every pose; an unbounded one is rewritten with this frame's bounds.
        float3 lo, hi;
        if (!skinned_reach(s, inst, lo, hi))
            pt.key = uint2(0);
        cut = RT_CUT_BUILT;
        op.rest = skinned_blas;
        op.blas = skinned_blas;
    }
    else if (active)
    {
        SlotCutGpu* chosen = s.cut.slots + grid_thread(id);
        cut = chosen.rt_cut;
        bool ready = cut_blas(s, chosen, mesh, model, inst, cut, op.rest, body);
        parted_built = cut == RT_CUT_BUILT && (chosen.flags & CUT_PARTS) != 0;
        // A copy that holds runs may have all of its cut on its elements, its own instance holding
        // nothing.
        active = ready && (op.rest != 0 || parted_built || (holder && run_elements(mesh, cut) != 0));
        op.blas = op.rest;
    }
    active = active && copy_traced(mesh, inst.flags, in_range) && !(small && s.rt_min_pixels < 0.0);
    st.stable_frames = uint8_t(stable);
    st.rt_flags = (st.rt_flags & ~RT_IN_RANGE) | RT_SEEN | (in_range ? RT_IN_RANGE : 0);

    // A traced copy inside its animation range holds a near run while its cut has animated part
    // clusters and its section mask leaves some part shown, or while its cut holds shapes. A
    // body may be empty: all of the copy is then on its runs, and the slot's own instance holds
    // nothing.
    uint hidden = hidden_sections(inst);
    // What a BLAS built last frame holds is gone after this frame's builds.
    bool held_built = written && st.rt_lod == RT_CUT_BUILT;
    bool built = cut == RT_CUT_BUILT;
    uint elements = holder ? run_elements(mesh, cut) : 0;
    bool posed = holder && active && (st.rt_flags & RT_ANIMATED) != 0 && inst.pose_group != 0
        && (parted_built || elements != 0 || (!built && mesh.rt_cuts[cut].parts != nullptr))
        && (mesh.animated_sections & ~hidden) != 0;
    bool runs = posed || (holder && active && elements != 0);
    uint size = runs ? run_size(mesh, held_part_level(*st), cut, hidden, posed) : 0;

    // A copy the CPU took out of its cell partition, as a moved group's re-placement does,
    // leaves one that may be handed to another cell once this frame has completed.
    bool recelled = written && pt.partition < global_partition() && pt.partition != root.slot_partition[slot];
    // Any work of these is mandatory, whichever it is.
    bool must = zoned || held_built || remask || recelled || aged;

    // Whether rays would meet the slot's instance where or as the copy isn't, or miss the copy: a
    // rebase moves what the global partition holds, which is in render space.
    bool in_global = written && (st.rt_flags & RT_GLOBAL) != 0;
    bool wrong = !written || restep || any(pt.key != op.key) || (in_global && (root.flags & PTLAS_REBASE) != 0);
    // What no ray meets any more goes now, a removed slot's instances among it: the slot may be
    // handed out again.
    bool mandatory = must || interior || wrong || !met;
    if (!active)
    {
        if (written)
            op.op = OP_WRITE | OP_NULL;
        if (near_held.count != 0)
            op.op |= OP_RELEASE;
        if (rs != nullptr && rs.runs[RUN_FAR].count != 0)
            op.op |= OP_FAR_RELEASE;
        if (op.op != OP_NONE)
        {
            op.op |= mandatory ? OP_MANDATORY : 0;
            if (zoned)
                op.op |= OP_ZONE;
            else
                charge_write(op.partition, mandatory);
        }
        if (interior)
            op.op |= OP_INTERIOR;
        op.cuts = pending_cuts(cut, 0, NO_CLASS, NO_CLASS);
        root.pending[grid_thread(id)] = op;
        return;
    }

    uint target = cell;
    // A mover in the global partition leaves the instances at rest around it as built. Those of the
    // zone tree go there while it has room for every mover: their partitions follow them, so a crowd
    // too large for it is better sorted by place than partly there.
    if (!holder && !skinned && seen && stable < MOVER_FRAMES)
    {
        InterlockedAdd(t.counters[COUNTER_MOVERS], 1);
        if (!zone || t.counters[COUNTER_MOVERS_LAST] <= t.global_capacity)
        {
            uint claim = 0;
            if (!in_global)
                InterlockedAdd(t.counters[COUNTER_GLOBAL_CLAIMS], 1, claim);
            if (in_global || t.counters[COUNTER_GLOBAL] + claim < t.global_capacity)
                target = global_partition();
        }
    }
    bool in_tree = zone && target != global_partition();
    if (posed)
        op.blas = body;
    // An update cannot take an instance to or from an empty body. `emit_slot` writes a copy that
    // holds its stand-in once the pool grants its run.
    bool body_held = refused ? runs : parted_built ? op.blas != 0 && pt.blas != 0
                                  : (op.blas != 0) == (pt.blas != 0);
    bool ranged = in_range == ((st.rt_flags & RT_PAST_RANGE) == 0);
    bool same = !wrong && ranged && body_held;
    bool update = false;
    // The partition of a copy in the tree is `settle`'s to compare.
    if (!same || (!in_tree && pt.partition != target))
    {
        op.op = OP_WRITE | (mandatory ? OP_MANDATORY : 0);
        if (!zoned)
        {
            charge_write(target, mandatory);
            // The write takes the instance out of the partition it leaves.
            if (written && pt.partition != target)
                charge_write(pt.partition, mandatory);
        }
    }
    else if (pt.blas != op.blas || built)
    {
        update = true;
    }

    // The far run of a fading copy: of the class that holds the farther step's cut, taken when the
    // fade starts, rewritten with the slot's instance or a new cut, released when it ends elsewhere
    // than at its step.
    bool far = false;
    bool far_moved = false;
    uint far_cut = 0;
    uint far_count = 0;
    if (holder && fading)
    {
        uint far_step = chain_far(st);
        InstanceGpu far_record = traced_step_record(s, base, far_step);
        MeshGpu* far_mesh = s.meshes + s.models[far_record.model].mesh;
        far = far_mesh.rt_cut_count > 0;
        far_cut = far ? s.cut.slots[grid_thread(id)].far_cut : 0;
        far_count = far ? 1 + run_elements(far_mesh, far_cut) : 0;
        // A fade can turn to another far step, or its chain replace the far step's model, or
        // the far step's row of hit records change, while the near one stays.
        far_moved = (op.op & OP_WRITE) != 0 || far_cut != run_cut(far_held) || run_step(far_held) != far_step
            || far_record.model != far_held.model || copy_run(s, far_record) != far_held.run
            || far_count != far_held.count || (far_held.flags & RUN_STALE) != 0;
    }
    bool far_keep = far && far_held.count != 0 && run_class(far_held) == pool_class(far_count);
    bool far_release = far_held.count != 0 && !far;
    bool far_take = far && !far_keep;

    // The near run: of the class that holds what the copy's cut traces, rewritten every frame the
    // copy changes, and its pose where the views met some of it (`parts_seen`). A run of another
    // class asks for one of that class, and stays until the pool grants it where it still holds
    // what the copy traces.
    uint holding = run_body(held) + size;
    bool keep = runs && held.count != 0 && run_class(held) == pool_class(holding);
    bool release = held.count != 0 && !runs;
    bool take = runs && !keep;
    if (take || far_take)
    {
        rs = take_run_state(s, st);
        if (rs == nullptr && !stateless)
            InterlockedAdd(t.counters[COUNTER_STATES_REFUSED], 1);
    }
    uint near_class = NO_CLASS;
    if (take)
        near_class = ask_run(rs, size, grant_row(s, base, kept));
    op.size = size;
    bool reshaped = op.op != OP_NONE || update || swap || cut != run_cut(held) || held.count != holding
        || (held.flags & RUN_STALE) != 0 || (st.rt_flags & RT_RELEVEL) != 0 || posed != ((held.flags & RUN_POSED) != 0)
        || run_step(held) != near || held.model != inst.model || held.run != copy_run(s, inst);
    bool pending = posed && held.count != 0 && pose_pending(s, inst, rs);
    // A kernel's pose group changes buffers every frame, also where it holds the pose still.
    GroupGpu* poses = s.groups + inst.pose_group;
    bool looks = parts_seen(st, own) || poses.previous == poses.current || (s.frame_index + slot) % REST_LOOKS == 0;
    bool repose = runs && held.count != 0 && (reshaped || (pending && looks));
    // Until `emit` has the run written.
    if (pending)
        rs.behind = 1;
    op.op |= (take ? OP_TAKE | (kept ? OP_KEPT : 0) : 0) | (release ? OP_RELEASE : 0) | (swap ? OP_SWAP : 0)
        | (repose ? OP_POSE : 0) | (repose && !reshaped ? OP_SEEN : 0) | (posed ? OP_POSED : 0);
    if ((op.op & OP_PARTS) == 0 && update)
    {
        // The same cut at a new address is a rebuilt BLAS: mandatory.
        bool mandatory = must || cut == st.rt_lod;
        op.op |= OP_UPDATE | (mandatory ? OP_MANDATORY : 0);
        if (!zoned && mandatory)
            InterlockedAdd(t.counters[COUNTER_MANDATORY], 1);
        else if (!zoned)
            InterlockedAdd(t.buckets[partition_bucket(target)], 1);
    }

    uint far_class = NO_CLASS;
    if (far_take)
        far_class = ask_run(rs, far_count, grant_row(s, base, far_kept));
    op.op |= (far_take ? OP_FAR_TAKE | (far_kept ? OP_FAR_KEPT : 0) : 0) | (far_release ? OP_FAR_RELEASE : 0)
        | (far_held.count != 0 && !far_release && far_moved ? OP_FAR_WRITE : 0);
    op.cuts = pending_cuts(cut, far_cut, near_class, far_class);

    op.partition = target;
    if (in_tree)
    {
        uint n = 1 + (runs ? holding : 0) + far_count;
        op.partition = count_zone_copy(s, t, base, n);
        op.op |= OP_LEAF;
    }
    if (interior)
        op.op |= OP_INTERIOR;
    if (zoned)
        op.op |= OP_ZONE;
    root.pending[grid_thread(id)] = op;
}

// The corner of the node at level `k` whose place among its level's nodes is `c`, as a world cell
// and whole m from its corner.
int3 zone_corner_of(uint k, uint3 c, out float3 offset)
{
    int3 b = root.grid.base;
    // Leaves from the grid's corner to the node's, which may lie before the grid's first leaf.
    int3 leaves = ((((b >> int(k)) + int3(c)) << int(k)) - b);
    int3 m = root.grid.corner + leaves * root.grid.edge;
    uint cell_log2 = uint(root.scene.origin_cell.w);
    int3 cells = m >> int(cell_log2);
    offset = float3(m - (cells << int(cell_log2)));
    return root.grid.cell + cells;
}

// One thread per node of the zone tree: puts the node in the cut or takes it out. A node is in the
// cut where it holds instances, no more than ZONE_INSTANCES or it is a leaf, and its parent holds
// more, or where it is at the top level and holds no more. A node of the cut without a zone
// partition takes one from the pool by its index, hashed, with linear probing, and places it at its
// corner; one leaving the cut gives its partition back.
[shader("compute")]
[numthreads(64, 1, 1)]
void zone_allocate(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    SceneRoot* s = root.scene;
    ZoneGridGpu grid = *root.grid;
    uint n = grid_thread(id);
    if (n >= grid.nodes)
        return;
    uint first;
    uint3 c;
    uint k = grid.level_of(n, first, c);
    uint count = root.zone_counts[n];
    uint above = 0xffffffff;
    if (k < grid.top)
    {
        uint3 up = uint3((((grid.base >> int(k)) + int3(c)) >> 1) - (grid.base >> int(k + 1)));
        above = root.zone_counts[first + grid.level_nodes(k) + zone_index_of(up, grid.level_dims(k + 1))];
    }
    bool need = count > 0 && (count <= ZONE_INSTANCES || k == 0) && above > ZONE_INSTANCES;

    ZoneGpu z = root.zones[n];
    // Every node spills in a PTLAS the device's partitions leave no zone partition.
    bool holds = need && t.zone_pool > 0;
    bool held = (z.flags & ZONE_OWNS) != 0 && z.partition != ZONE_NONE;
    z.flags = need ? ZONE_OWNS : 0;
    if (held && !holds)
        free_zone(t, z.partition);
    if (!held || !holds)
    {
        z.partition = ZONE_NONE;
        if (holds)
        {
            uint h = wang_hash(n) % t.zone_pool;
            for (uint probe = 0;; probe++)
            {
                uint was;
                InterlockedCompareExchange(t.zone_table[h], ZONE_FREE, n, was);
                if (was == ZONE_FREE)
                {
                    z.partition = global_partition() + 1 + h;
                    z.flags |= ZONE_UPDATED;
                    ZoneAnchorGpu a = ZoneAnchorGpu();
                    a.cell = zone_corner_of(k, c, a.offset);
                    t.zone_anchors[h] = a;
                    break;
                }
                h = (probe % ZONE_PROBE_REHASH == ZONE_PROBE_REHASH - 1 ? wang_hash(h + probe) : h + 1) % t.zone_pool;
                if (probe >= ZONE_PROBE_LIMIT)
                {
                    InterlockedAdd(t.counters[COUNTER_ZONES_FAILED], 1);
                    break;
                }
            }
        }
    }

    if (z.partition != ZONE_NONE)
    {
        InterlockedAdd(t.counters[COUNTER_ZONE_PARTITIONS], 1);
        if ((z.flags & ZONE_UPDATED) != 0 || (root.flags & PTLAS_REBASE) != 0)
        {
            uint job;
            InterlockedAdd(t.pool_state[POOL_TRANSLATES], 1, job);
            PtlasTranslate j;
            j.translation = partition_shift(s, t, z.partition);
            j.partition = ptlas_partition(z.partition);
            store((uint64_t)t.translates, root.translate_count + job, j);
        }
    }
    else if (need)
    {
        InterlockedAdd(t.counters[COUNTER_ZONE_SPILLED], count);
    }
    root.zones[n] = z;
}

// One thread per node of a grid that replaces the last over the same leaves (PTLAS_ZONES_REGRID),
// after `clear` freed every zone partition: a node the last grid had too keeps its state, and the
// partition it holds with the anchor that partition has, so the copies in it stay as written.
[shader("compute")]
[numthreads(64, 1, 1)]
void zone_regrid(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    ZoneGridGpu grid = *root.grid;
    ZoneGridGpu before = *root.grid_before;
    uint n = grid_thread(id);
    if (n >= grid.nodes)
        return;
    uint first;
    uint3 c;
    uint k = grid.level_of(n, first, c);
    ZoneGpu z = ZoneGpu();
    if (k <= before.top)
    {
        int3 at = (grid.base >> int(k)) + int3(c) - (before.base >> int(k));
        uint3 d = before.level_dims(k);
        if (all(at >= 0) && all(uint3(at) < d))
        {
            uint first_before = 0;
            for (uint l = 0; l < k; l++)
                first_before += before.level_nodes(l);
            z = root.zones_before[first_before + zone_index_of(uint3(at), d)];
            z.flags &= ZONE_OWNS;
        }
    }
    if ((z.flags & ZONE_OWNS) != 0 && z.partition != ZONE_NONE)
        t.zone_table[zone_slot(z.partition)] = n;
    root.zones[n] = z;
}

// Gives each zone copy the partition of the node of the cut over its leaf, or the spill partition
// where that has none, and has every instance of it written into the partition it now takes where it
// holds another or the node took it this frame; charges the work of zone copies, of copies leaving
// the tree and of runs, all of it mandatory, by the partitions' costs, which the counts of the cut
// set.
[shader("compute")]
[numthreads(64, 1, 1)]
void settle(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    SceneRoot* s = root.scene;
    uint slot;
    PendingGpu* pending = root.pending + grid_thread(id);
    if (!awake_slot(s, id, root.slots, slot) || (pending.op & OP_ZONE) == 0)
        return;
    PendingGpu op = *pending;
    op.op &= ~OP_ZONE;
    SlotStateGpu* st = s.slot_state + slot;
    SlotPtlasGpu* pt = s.slot_ptlas + slot;
    RunStateGpu* rs = run_state(s, st.runs);
    HeldRun near_held = held_run(rs, RUN_NEAR);
    HeldRun far_held = held_run(rs, RUN_FAR);
    bool written = (st.rt_flags & RT_WRITTEN) != 0;
    if ((op.op & OP_LEAF) != 0)
    {
        bool updated = false;
        uint target = ZONE_NONE;
        if (op.partition != ZONE_NONE)
            target = zone_partition_of(zone_place_of(op.partition, root.grid.dims), updated);
        if (target == ZONE_NONE)
            target = spill_partition();
        // Instances placed relative to another anchor than the partition's are written anew: a
        // node's corner, and the render origin for the spill partition.
        bool anchored = updated || (target == spill_partition() && (root.flags & PTLAS_REBASE) != 0);
        if (written && (pt.partition != target || anchored))
            op.op = (op.op & ~OP_UPDATE) | OP_WRITE;
        HeldRun held = (op.op & OP_SWAP) != 0 ? far_held : near_held;
        if (held.count != 0 && (op.op & OP_RELEASE) == 0 && (held.partition != target || anchored))
            op.op = (op.op & ~OP_SEEN) | OP_POSE;
        if ((op.op & OP_SWAP) == 0 && far_held.count != 0 && (op.op & OP_FAR_RELEASE) == 0 && (far_held.partition != target || anchored))
            op.op |= OP_FAR_WRITE;
        op.partition = target;
    }
    // The pose matters only to a near run written this frame.
    if ((op.op & (OP_TAKE | OP_POSE)) == 0)
        op.op &= ~OP_POSED;
    if ((op.op & (OP_WRITE | OP_UPDATE | OP_PARTS | OP_FAR)) == 0)
        op.op &= OP_INTERIOR;
    else
        op.op |= OP_MANDATORY;
    uint charged = (op.op & OP_SEEN) != 0 && (near_held.flags & RUN_MOVED) == 0 ? op.op & ~OP_POSE : op.op;
    if ((charged & (OP_WRITE | OP_PARTS | OP_FAR)) != 0)
        charge_write(op.partition, true);
    else if ((op.op & OP_UPDATE) != 0)
        InterlockedAdd(t.counters[COUNTER_MANDATORY], 1);
    // Writes take instances out of the partitions they leave.
    if ((op.op & OP_WRITE) != 0 && written && pt.partition != op.partition)
        charge_write(pt.partition, true);
    if ((charged & OP_PARTS) != 0)
        charge_run(near_held, op.partition);
    if ((op.op & (OP_FAR | OP_SWAP)) != 0)
        charge_run(far_held, op.partition);
    *pending = op;
}

// One thread: grants the runs `want` asked for, those held before a rebuild first and then the
// nearest bucket first, and counts what the pool refuses. A class's runs take the free stretches
// that hold none of the next, one each; then they are cut from others, from the smallest that holds
// all a row still asks for or else the largest; then from the pool's free rest. Without a focus no
// copy is nearer than another, and those granted a run would keep it: where the pool hasn't room for
// all, only runs held before a rebuild are granted.
[shader("compute")]
[numthreads(1, 1, 1)]
void grant(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    uint capacity = root.scene.part_capacity;
    uint bump = t.pool_state[POOL_BUMP] - t.pool_state[POOL_TAIL];
    uint listed[MAX_CLASSES];
    uint own[MAX_CLASSES];
    uint cuts[MAX_CLASSES];
    uint cut_runs[MAX_CLASSES];
    for (uint c = 0; c < t.class_count; c++)
    {
        listed[c] = min(t.pool_state[POOL_FOUND + c], t.classes[c].room);
        own[c] = 0;
        cuts[c] = 0;
        cut_runs[c] = 0;
    }
    uint rows = GRANT_ROWS;
    if (root.scene.focus_count == 0)
    {
        uint wanted = t.counters[COUNTER_POOL_HELD];
        for (uint i = 0; i < t.class_count * GRANT_ROWS; i++)
            wanted += t.demand[i] * t.classes[i / GRANT_ROWS].size;
        if (wanted > capacity)
            rows = 1;
    }
    uint refused = 0;
    for (uint k = 0; k < GRANT_ROWS; k++)
    {
        uint b = k == 0 ? KEPT_ROW : k - 1;
        for (uint c = 0; c < t.class_count; c++)
        {
            uint at = c * GRANT_ROWS + b;
            uint size = t.classes[c].size;
            uint left = t.demand[at];
            if (k >= rows)
            {
                t.granted[at] = 0;
                refused += left * size;
                continue;
            }
            uint owned = min(left, listed[c] - own[c]);
            own[c] += owned;
            left -= owned;
            while (left > 0 && cuts[c] < RUN_CUTS)
            {
                uint asked = min(left, capacity / size) * size;
                uint from = NO_CLASS;
                for (uint o = c + 1; o < t.class_count && (from == NO_CLASS || t.classes[from].size < asked); o++)
                {
                    if (listed[o] > own[o])
                        from = o;
                }
                FreeRunGpu f = { bump, capacity - bump };
                if (from != NO_CLASS)
                {
                    listed[from]--;
                    f = t.free_runs[t.classes[from].free + listed[from]];
                }
                uint runs = min(left, f.count / size);
                if (runs == 0)
                    break;
                t.run_cuts[c * RUN_CUTS + cuts[c]] = { f.start, cut_runs[c] };
                cuts[c]++;
                cut_runs[c] += runs;
                left -= runs;
                f.start += runs * size;
                f.count -= runs * size;
                if (from == NO_CLASS)
                {
                    bump = f.start;
                    continue;
                }
                uint rest = free_class(t, f.count);
                if (rest != NO_CLASS && listed[rest] < t.classes[rest].room)
                {
                    t.free_runs[t.classes[rest].free + listed[rest]] = f;
                    listed[rest]++;
                }
            }
            t.granted[at] = t.demand[at] - left;
            refused += left * size;
        }
    }
    for (uint c = 0; c < t.class_count; c++)
    {
        t.pool_state[POOL_OWN + c] = own[c];
        t.pool_state[POOL_CUTS + c] = cuts[c];
    }
    t.pool_state[POOL_BUMP] = bump;
    t.counters[COUNTER_POOL_REFUSED] += refused;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void cutoff(uint3 id: SV_DispatchThreadID)
{
    uint* c = root.ptlas.counters;
    uint* buckets = root.ptlas.buckets;
    uint mandatory = c[COUNTER_MANDATORY];
    bool rebased = (root.flags & PTLAS_REBASE) != 0;
    uint remaining = rebased || root.budget <= mandatory ? 0 : root.budget - mandatory;
    uint below = 0;
    uint cut = DISTANCE_BUCKETS;
    for (uint b = 0; b < DISTANCE_BUCKETS; b++)
    {
        if (buckets[b] > remaining)
        {
            cut = b;
            break;
        }
        remaining -= buckets[b];
        below += buckets[b];
    }
    c[COUNTER_CUTOFF] = cut;
    c[COUNTER_REMAINING] = remaining;
    c[COUNTER_BELOW] = below;
    c[COUNTER_REBUILT] = mandatory + below;
}

// Whether the cutoff bucket can take `cost` more. When nothing before it was admitted, its
// first claim always is, so a bucket larger than the budget still makes progress.
bool claim(uint cost)
{
    uint* c = root.ptlas.counters;
    uint prev;
    InterlockedAdd(c[COUNTER_CLAIMED], cost, prev);
    bool first = prev == 0 && c[COUNTER_BELOW] == 0 && (root.flags & PTLAS_REBASE) == 0;
    bool fits = prev + cost <= c[COUNTER_REMAINING] || first;
    if (fits)
        InterlockedAdd(c[COUNTER_REBUILT], cost);
    return fits;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void admit(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    uint p = grid_thread(id);
    if (p > t.partition_count)
        return;
    uint state = t.partition_state[p];
    if ((state & PS_TOUCHED) == 0)
        return;
    uint b = partition_bucket(p);
    uint cut = t.counters[COUNTER_CUTOFF];
    bool admitted = (state & PS_MANDATORY) != 0 || b < cut || (b == cut && claim(partition_cost(p)));
    if (admitted)
        t.partition_state[p] = state | PS_ADMITTED;
}

// `count` consecutive records of a type's array from `index`; false past its capacity.
bool reserve(uint counter, uint capacity, uint count, out uint index)
{
    InterlockedAdd(root.ptlas.counters[counter], count, index);
    if (index + count > capacity)
    {
        InterlockedAdd(root.ptlas.counters[COUNTER_DROPPED], count);
        return false;
    }
    return true;
}

// Decompose a transform row into three signed grid directions. For x >= y >= z >= 0,
// (x,y,z) = (x-y)(1,0,0) + (y-z)(1,1,0) + z(1,1,1). The projections of each
// direction bound every cut, including after an address-only update.
float2 project_row(float2* intervals, float3 row, float offset)
{
    int3 code = select(row < 0, -int3(1,3,9), int3(1,3,9));
    float3 v = abs(row);
    if (v.x < v.y) { v.xy = v.yx; code.xy = code.yx; }
    if (v.y < v.z) { v.yz = v.zy; code.yz = code.zy; }
    if (v.x < v.y) { v.xy = v.yx; code.xy = code.yx; }
    int3 d = int3(code.x, code.x + code.y, code.x + code.y + code.z);
    precise float3 weight = v - float3(v.yz, 0);
    precise float2 b = float2(offset);
    float magnitude = abs(offset);
    [ForceUnroll]
    for (uint i = 0; i < 3; ++i)
    {
        float2 p = intervals[abs(d[i]) - 1];
        b += weight[i] * (d[i] < 0 ? -p.yx : p);
        magnitude += v[i] * max(abs(p.x), abs(p.y));
    }
    // Round outwards for the weight subtraction, products and accumulation.
    float error = magnitude * F32_PRECISION;
    return b + float2(-error, error);
}

// The write that takes instance `index` of `partition` out of the PTLAS.
PtlasWrite null_write(uint index, uint partition)
{
    PtlasWrite w = PtlasWrite();
    w.instance_index = index;
    w.partition = ptlas_partition(partition);
    return w;
}

// The write of an instance over `blas` placed by `pl` with mesh-space bounds `lo`..`hi`, whose
// hit records start at run `run`.
PtlasWrite instance_write(uint index, uint partition, Placement pl, float3 lo, float3 hi, uint64_t blas, uint custom_index, uint mask, uint run, float2* projections = nullptr)
{
    PtlasWrite w = null_write(index, partition);
    w.transform = float3x4(
        float4(pl.linear[0], pl.translation.x),
        float4(pl.linear[1], pl.translation.y),
        float4(pl.linear[2], pl.translation.z));
    if (projections != nullptr)
    {
        [ForceUnroll]
        for (uint i = 0; i < 3; ++i)
        {
            float2 b = project_row(projections, pl.linear[i], pl.translation[i]);
            w.aabb_min[i] = b.x;
            w.aabb_max[i] = b.y;
        }
    }
    else
    {
        float3 a = float3(1e30);
        float3 b = float3(-1e30);
        for (uint k = 0; k < 8; k++)
        {
            float3 corner = float3((k & 1) != 0 ? hi.x : lo.x, (k & 2) != 0 ? hi.y : lo.y, (k & 4) != 0 ? hi.z : lo.z);
            float3 p = place(pl, corner);
            a = min(a, p);
            b = max(b, p);
        }
        w.aabb_min = a;
        w.aabb_max = b;
    }
    w.blas = blas;
    w.custom_index = custom_index;
    w.mask = mask;
    w.hit_group = contribution(run);
    w.flags = INSTANCE_EXPLICIT_AABB;
    return w;
}

// Leaves `write_runs` the `n` instances from `first`, with `copy`, `first` and `record` as `kind`
// has them in `RunJobGpu`.
void push_run(PtlasGpu* t, uint kind, uint copy, uint first, uint n, uint record)
{
    uint jobs = (n + JOB_INSTANCES - 1) / JOB_INSTANCES;
    uint at;
    InterlockedAdd(t.counters[COUNTER_RUN_JOBS], jobs, at);
    for (uint k = 0; k < jobs; k++)
    {
        uint skipped = k * JOB_INSTANCES;
        RunJobGpu job;
        job.copy = copy;
        job.first = first + skipped;
        job.record = record + skipped;
        job.size = min(n - skipped, JOB_INSTANCES) | (kind << JOB_KIND_SHIFT);
        t.run_jobs[at + k] = job;
    }
}

// The copy of slot `slot` as `part_slots` names it for its run `which`.
uint run_copy(uint slot, uint which)
{
    return which == RUN_FAR ? slot | COPY_FAR : slot;
}

// Null-writes the `n` pool instances from `start` in `partition`; false when the frame has no
// room left for the writes.
bool null_parts(PtlasGpu* t, uint start, uint n, uint partition)
{
    uint index;
    if (!reserve(COUNTER_WRITES, root.write_capacity, n, index))
        return false;
    push_run(t, JOB_NULL, partition, start, n, index);
    return true;
}

// Null-writes run `r` and frees its pool instances for the runs of the next frame.
void release_run(PtlasGpu* t, HeldRun r)
{
    null_parts(t, r.start & RUN_START, r.count, r.partition);
    mark_free(t, r.start & RUN_START, run_capacity(r), true);
    InterlockedAdd(t.counters[COUNTER_PARTS], uint(-int(r.count)));
    InterlockedAdd(t.counters[COUNTER_POOL_HELD], uint(-int(run_capacity(r))));
}

// Releases run `which` of `rs` (`release_run`), which then holds none.
void drop_run(PtlasGpu* t, RunStateGpu* rs, uint which)
{
    release_run(t, rs.runs[which]);
    rs.runs[which] = HeldRun();
}

// Takes a run of class `c` in `r` for slot copy `copy` to trace `n` instances in `partition`, as
// the copy asked in row `row`: where `grant` granted one, in a free stretch of the class's own or
// else in the frame's cuts for it. False when refused, or where `c` is NO_CLASS: a copy that found
// no run state.
bool take_run(PtlasGpu* t, uint copy, uint row, uint c, uint n, uint partition, out HeldRun r)
{
    r = HeldRun();
    if (c == NO_CLASS)
        return false;
    uint before;
    InterlockedAdd(t.claimed[c * GRANT_ROWS + row], 1, before);
    if (before >= t.granted[c * GRANT_ROWS + row])
    {
        InterlockedAdd(t.counters[COUNTER_RUNS_REFUSED], 1);
        return false;
    }
    uint size = t.classes[c].size;
    uint taken;
    InterlockedAdd(t.pool_state[POOL_TAKEN + c], 1, taken);
    uint own = t.pool_state[POOL_OWN + c];
    uint start;
    if (taken < own)
        start = t.free_runs[t.classes[c].free + taken].start;
    else
    {
        taken -= own;
        // The last cut whose first run comes no later.
        uint lo = c * RUN_CUTS;
        uint hi = lo + t.pool_state[POOL_CUTS + c];
        while (hi - lo > 1)
        {
            uint mid = (lo + hi) / 2;
            if (t.run_cuts[mid].before <= taken)
                lo = mid;
            else
                hi = mid;
        }
        start = t.run_cuts[lo].start + (taken - t.run_cuts[lo].before) * size;
    }
    mark_free(t, start, size, false);
    push_run(t, JOB_NAME, copy, start, size, 0);
    r.start = start | (c << RUN_CLASS_SHIFT);
    r.count = n;
    r.partition = partition;
    r.flags = RUN_STALE;
    InterlockedAdd(t.counters[COUNTER_PARTS], n);
    InterlockedAdd(t.counters[COUNTER_POOL_HELD], size);
    return true;
}

// Takes run `which` of `rs`, null where the copy holds no run state, as `take_run` does. The run
// it held gives way to the one taken; where the pool refuses one, it stays while it has room for
// the `holding` instances the copy would trace in it, and goes otherwise. Whether one was taken.
bool retake_run(PtlasGpu* t, RunStateGpu* rs, uint which, uint slot, uint row, uint c, uint n, uint holding, uint partition)
{
    bool held = held_run(rs, which).count != 0;
    HeldRun r;
    if (take_run(t, run_copy(slot, which), row, c, n, partition, r))
    {
        if (held)
            release_run(t, rs.runs[which]);
        rs.runs[which] = r;
        return true;
    }
    if (held && holding > run_capacity(rs.runs[which]))
        drop_run(t, rs, which);
    return false;
}

// Has the near run of `rs` trace `n` instances, null-writing those it no longer does. A frame
// without room for those writes leaves it as it was, to resize on a later one.
void resize_run(PtlasGpu* t, RunStateGpu* rs, uint n)
{
    HeldRun r = rs.runs[RUN_NEAR];
    if (n < r.count && !null_parts(t, (r.start & RUN_START) + n, r.count - n, r.partition))
        return;
    InterlockedAdd(t.counters[COUNTER_PARTS], n - r.count);
    rs.runs[RUN_NEAR].count = n;
}

// The write of slot copy `inst` over `blas` as PTLAS instance `index` of `partition`, placed
// relative to the partition's anchor.
PtlasWrite copy_write(SceneRoot* s, PtlasGpu* t, uint index, uint partition, InstanceGpu inst, uint64_t blas)
{
    GroupGpu* g = s.groups + inst.group;
    Placement pl;
    partition_placement(s, t, g, inst.group_index, partition, pl);
    float3 lo, hi;
    if ((inst.flags & INSTANCE_SKINNED) == 0 || !skinned_reach(s, inst, lo, hi))
        copy_bounds(s, inst, lo, hi);
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    float2* projections = nullptr;
    if ((inst.flags & INSTANCE_SKINNED) == 0)
        projections = mesh.projections;
    return instance_write(index, partition, pl, lo, hi, blas, 0, section_ray_mask(mesh, shown_sections(inst), inst.flags), copy_run(s, inst), projections);
}

// Has run `which` of `rs`, of slot `slot`, trace chain step `step`, record `inst`, at `cut` in
// `partition`, a near one `posed` or not, and leaves its instances to `write_runs`: a near run's
// all, or with `seen` those the pose alone moves; a far run's, its step's body and elements,
// nulling what it held past them. Whether it did: a run the frame has no room to write stays as it
// was, stale.
bool write_run(SceneRoot* s, PtlasGpu* t, RunStateGpu* rs, uint which, uint slot, InstanceGpu inst, uint step, uint cut, bool posed, uint partition, bool seen)
{
    HeldRun r = rs.runs[which];
    bool far = which == RUN_FAR;
    uint elements = run_elements(s.meshes + s.models[inst.model].mesh, cut);
    uint n = far ? 1 + elements : r.count;
    uint writes = max(n, r.count);
    uint index = 0;
    if (!seen && !reserve(COUNTER_WRITES, root.write_capacity, writes, index))
    {
        rs.runs[which].flags |= RUN_STALE;
        return false;
    }
    InterlockedAdd(t.counters[COUNTER_PARTS], n - r.count);
    r.count = n;
    r.partition = partition;
    r.model = inst.model;
    r.run = copy_run(s, inst);
    // Its writes set RUN_INTERIOR; those of the pose alone leave the instances they skip as they
    // were.
    r.flags = (far ? RUN_BODY : r.flags & RUN_BODY) | (seen ? r.flags & RUN_INTERIOR : 0) | (posed ? RUN_POSED : 0)
        | (elements != 0 ? RUN_ELEMENTS : 0) | (step << RUN_STEP_SHIFT) | (cut << RUN_CUT_SHIFT);
    rs.runs[which] = r;
    // `write_runs` sets it again where it leaves some.
    if (!far)
        rs.behind = 0;
    push_run(t, seen ? JOB_REPOSE : JOB_WRITE, run_copy(slot, which), 0, writes, index);
    return true;
}

// The write of element `e` of `mesh` at cut `cut` into PTLAS instance `index` for a copy of
// record `inst` placed at `copy`, with its part's pose (`SceneRoot.part_poses`) where `posed`: the
// BLAS of its shape mesh's level for the cut (`element_level`) under the sections of the copy's
// sections `hidden` that the shape mesh's show, null where the copy is not `shown`, that BLAS is not
// built, the shape mesh's sections are all hidden or the pose hides it. Its hit records are those
// past the copy's row's own that show the shape mesh's sections (`orr_scene.runs`).
PtlasWrite element_write(SceneRoot* s, InstanceGpu inst, MeshGpu* mesh, uint cut, uint e, uint index, uint partition, bool shown, bool posed, uint hidden, Placement copy)
{
    PtlasWrite w = null_write(index, partition);
    // An edit's chosen elements trace in placed clusters of its cut.
    if (mesh.edit != nullptr && mesh.edit.chosen[e] != NO_ELEMENT)
        return w;
    ElementGpu el = mesh_element(s, mesh, e);
    MeshGpu* shape = s.meshes + el.mesh;
    uint* sections = mesh.shape_sections + el.sections;
    // Shape mesh sections ascend with the copy's sections they show, so only the first 16 can
    // show a hidden one.
    uint shape_hidden = 0;
    if (hides_sections() && hidden != 0)
    {
        for (uint k = 0; k < min(shape.section_count, 16); k++)
            shape_hidden |= sections[k] < 16 ? ((hidden >> sections[k]) & 1) << k : 0;
    }
    // A bit per section as `MeshGpu.opaque_sections` holds them: bit 16 for all past the 16th.
    uint all = shape.section_count > 16 ? 0x1ffffu : (1u << shape.section_count) - 1;
    uint64_t blas = shape_blas(shape, element_level(mesh, shape, cut, el), shape_hidden);
    Placement placed;
    ModelGpu* model = s.models + inst.model;
    float* b = shape.bounds;
    if (shown && blas != 0 && (all & ~shape_hidden) != 0 && element_placement(s, inst, mesh, el, posed, index - s.part_base, false, copy, placed))
        w = instance_write(index, partition, placed, float3(b[0], b[1], b[2]), float3(b[3], b[4], b[5]), blas, 0, section_ray_mask(shape, all & ~shape_hidden, inst.flags), copy_run(s, inst) + model.section_count + el.sections, shape.projections);
    return w;
}

// The rest-pose BLAS of level `level` of shape mesh `shape` with its sections `hidden` hidden:
// the level's own where none is, else its mask BLAS for them, 0 where those are not built.
uint64_t shape_blas(MeshGpu* shape, uint level, uint hidden)
{
    if (!hides_sections() || hidden == 0)
        return shape.rt_cuts[level].blas;
    uint64_t* blas = mask_blas(shape, hidden);
    return blas != nullptr ? blas[level] : 0;
}

// Whether near run `r` of a copy with slot state `st` and sections `hidden` hidden ends in an
// instance per part group, from `first_group` of its mesh's, rather than one per part.
bool run_grouped(SlotStateGpu* st, MeshGpu* mesh, HeldRun r, uint hidden, out uint first_group)
{
    uint groups;
    first_group = part_groups(mesh, held_part_level(*st), run_cut(r), hidden, groups);
    return groups == r.count - run_body(r) - held_elements(mesh, r.flags);
}

// The part whose pose instance `i` of near run `r` of a copy with slot state `st` and sections
// `hidden` hidden takes: its element's, its part group's first or its own; ELEMENT_BODY for one the
// pose leaves alone, its body or an element of the mesh's.
uint run_part(SceneRoot* s, SlotStateGpu* st, MeshGpu* mesh, HeldRun r, uint hidden, uint i)
{
    uint body = run_body(r);
    uint elements = held_elements(mesh, r.flags);
    if (i < body)
        return ELEMENT_BODY;
    if (i - body < elements)
        return mesh_element(s, mesh, i - body).part;
    uint j = i - body - elements;
    uint first_group;
    if (run_grouped(st, mesh, r, hidden, first_group))
        j = mesh.part_groups[first_group + j].part;
    return mesh.first_animated + j;
}

// Has pool instance `pool`, which a job of `kind` writes, hold this frame's pose of part `part`; one
// written none keeps what it holds.
void hold_pose(SceneRoot* s, InstanceGpu inst, MeshGpu* mesh, uint part, uint pool, uint kind)
{
    if (part == ELEMENT_BODY || kind == JOB_BOUNDS)
        return;
    HeldPoseGpu held;
    float3x4 before = float3x4(0.0);
    // A run written whole may hold other parts than before.
    if (kind == JOB_REPOSE)
    {
        HeldPoseGpu was = s.part_poses[pool];
        held.previous = was.pose;
        before = was.frame + 1 == s.frame_index ? was.previous : was.pose;
    }
    else
    {
        part_pose(s, inst, mesh, part, true, held.previous);
        part_pose(s, inst, mesh, part, FRAME_BEFORE, before);
    }
    part_pose(s, inst, mesh, part, false, held.pose);
    held.frame = s.frame_index;
    s.part_poses[pool] = held;
    if (s.part_poses_before != nullptr)
        s.part_poses_before[pool] = before;
}

// The write of instance `i` of run `r` of slot copy `copy`, as the run was last written: a far
// run's body its step's body, a near run's null; then each element's shape BLAS placed by the
// copy's transform, the element's placement and, where the run is posed, its part's pose; then each
// part's BLAS of the cut posed by the copy's transform and its pose. Null where the shape or part
// has no clusters at the cut, its sections are all hidden or its pose hides it, and past the run's
// count; non-opaque while the copy fades. A job of `kind` JOB_WRITE or JOB_REPOSE first has the
// instance hold the part's pose of this frame (`hold_pose`).
PtlasWrite run_write(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st, InstanceGpu base, uint copy, HeldRun r, uint i, uint kind)
{
    uint pool = (r.start & RUN_START) + i;
    PtlasWrite w = null_write(s.part_base + pool, r.partition);
    if (i >= r.count)
        return w;
    bool far = (copy & COPY_FAR) != 0;
    InstanceGpu inst = traced_step_record(s, base, run_step(r));
    inst.flags = uint8_t(ranged_flags(inst.flags, st.rt_flags));
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    uint cut = run_cut(r);
    uint body = run_body(r);
    uint elements = held_elements(mesh, r.flags);
    uint hidden = hidden_sections(inst);
    Placement placed;
    bool shown = partition_placement(s, t, s.groups + inst.group, inst.group_index, r.partition, placed);
    if (i < body)
    {
        if (far)
            w = copy_write(s, t, w.instance_index, r.partition, inst, mesh.rt_cuts[cut].blas);
    }
    else if (i - body < elements)
    {
        bool posed = (r.flags & RUN_POSED) != 0;
        if (posed)
            hold_pose(s, inst, mesh, mesh_element(s, mesh, i - body).part, pool, kind);
        w = element_write(s, inst, mesh, cut, i - body, w.instance_index, r.partition, shown, posed, hidden, placed);
    }
    else
    {
        uint j = i - body - elements;
        uint first_group;
        // A part group's parts take the pose of its first, as its part level poses them alike.
        PartGpu part = mesh.parts[j];
        uint posed_part = j;
        uint64_t blas;
        if (run_grouped(st, mesh, r, hidden, first_group))
        {
            PartGroupGpu group = mesh.part_groups[first_group + j];
            part.bounds_min = group.bounds_min;
            part.bounds_max = group.bounds_max;
            part.sections = group.sections;
            posed_part = group.part;
            blas = mesh.rt_cuts[cut].groups[first_group + j];
        }
        else if (cut == RT_CUT_BUILT)
            blas = part_list_blas(s, slot_cut(s, copy_slot(copy)), 1 + j);
        else
            blas = mesh.rt_cuts[cut].parts[j];
        posed_part += mesh.first_animated;
        hold_pose(s, inst, mesh, posed_part, pool, kind);
        float3x4 pose;
        if (shown && blas != 0 && (part.sections & ~hidden) != 0 && traced_pose(s, inst, mesh, posed_part, pool, false, pose))
            w = instance_write(w.instance_index, r.partition, placed_after(placed, pose), part.bounds_min, part.bounds_max, blas, 0, section_ray_mask(mesh, part.sections & ~hidden, inst.flags), copy_run(s, inst));
    }
    if ((far || st.fade != 0) && w.blas != 0)
        w.flags |= INSTANCE_FORCE_NO_OPAQUE;
    return w;
}

// Sizes `write_runs` to the jobs `emit` left it.
[shader("compute")]
[numthreads(1, 1, 1)]
void run_grid(uint3 id: SV_DispatchThreadID)
{
    write_grid(root.ptlas.run_args, root.ptlas.counters[COUNTER_RUN_JOBS]);
}

// A workgroup per job, a thread per instance. The instances of runs that may show dielectric-class
// geometry go into the scene's box of those, whether they are written or not.
[shader("compute")]
[numthreads(64, 1, 1)]
void write_runs(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    PtlasGpu* t = root.ptlas;
    uint at = grid_index(group);
    if (at >= t.counters[COUNTER_RUN_JOBS])
        return;
    RunJobGpu job = t.run_jobs[at];
    uint kind = job.size >> JOB_KIND_SHIFT;
    if (thread >= (job.size & ((1u << JOB_KIND_SHIFT) - 1)))
        return;
    uint i = job.first + thread;
    uint record = job.record + thread;
    if (kind == JOB_NAME)
    {
        s.part_slots[i] = job.copy;
        return;
    }
    if (kind == JOB_NULL)
    {
        store((uint64_t)root.writes, record, null_write(s.part_base + i, job.copy), t.instances);
        return;
    }
    uint slot = copy_slot(job.copy);
    SlotStateGpu* st = s.slot_state + slot;
    RunStateGpu* rs = run_state(s, st.runs);
    uint which = (job.copy & COPY_FAR) != 0 ? RUN_FAR : RUN_NEAR;
    HeldRun r = rs.runs[which];
    InstanceGpu base = slot_record(s, slot);
    bool written = kind == JOB_WRITE;
    if (kind == JOB_REPOSE)
    {
        InstanceGpu inst = traced_step_record(s, base, run_step(r));
        MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
        uint part = run_part(s, st, mesh, r, hidden_sections(inst), i);
        if (part != ELEMENT_BODY && pose_moved(s, inst, mesh, part, s.part_poses[(r.start & RUN_START) + i].pose))
        {
            // While it moves, a part not seen last frame stays behind. Once it rests it catches up, so
            // that the copy needs no more writes.
            float3x4 before;
            part_pose(s, inst, mesh, part, true, before);
            written = part_seen(st.pixels, r, s.models + base.model, i) || !pose_moved(s, inst, mesh, part, before);
            if (!written)
                rs.behind = 1;
        }
        if (written && !reserve(COUNTER_WRITES, root.write_capacity, 1, record))
        {
            InterlockedOr(rs.runs[which].flags, RUN_STALE);
            written = false;
        }
    }
    if (!written && (r.flags & RUN_INTERIOR) == 0)
        return;
    PtlasWrite w = run_write(s, t, st, base, job.copy, r, i, written ? kind : JOB_BOUNDS);
    if (written)
    {
        store((uint64_t)root.writes, record, w, t.instances);
        InterlockedOr(rs.runs[which].flags, RUN_MOVED);
    }
    if (w.blas == 0 || (w.mask & MASK_INTERIOR) == 0)
        return;
    InterlockedOr(rs.runs[which].flags, RUN_INTERIOR);
    merge_interior(s, t, w, r.partition);
}

// The cut and BLAS a copy of record `inst` whose near run the pool refused traces instead of
// `cut` with its run: `cut` at rest where it places no elements, else the finest cut always built
// of the model that stands in for the copy's, whose record `inst` becomes with RT_REFUSED in
// `refused`, or where none does the mesh's cut that holds them in its clusters.
uint whole_cut(SceneRoot* s, uint slot, inout InstanceGpu inst, uint cut, uint64_t rest, out uint64_t blas, out uint refused)
{
    ModelGpu* model = s.models + inst.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    blas = rest;
    refused = 0;
    if (run_elements(mesh, cut) == 0)
        return cut;
    uint whole = mesh.whole_cut;
    if (model.stand_in != NO_MODEL)
    {
        refused = RT_REFUSED;
        inst = held_record(s, inst, refused);
        model = s.models + inst.model;
        mesh = s.meshes + model.mesh;
        whole = mesh.fine_cuts;
    }
    uint64_t body;
    cut_blas(s, slot_cut(s, slot), mesh, model, inst, whole, blas, body);
    return whole;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void emit(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    uint slot;
    if (!awake_slot(s, id, root.slots, slot))
        return;
    PtlasGpu* t = root.ptlas;
    PendingGpu op = root.pending[grid_thread(id)];
    if (op.op == OP_NONE)
        return;
    SlotStateGpu* st = s.slot_state + slot;
    uint written = op.op == OP_INTERIOR ? 0 : emit_slot(s, t, st, slot, op);
    slot_interior(s, t, st, slot, written);
}

// Does operation `op` of slot `slot` (state `st`) where the budget admits it, and ages it
// otherwise. The runs it leaves `write_runs` to write, a bit each.
uint emit_slot(SceneRoot* s, PtlasGpu* t, SlotStateGpu* st, uint slot, PendingGpu op)
{
    SlotPtlasGpu* pt = s.slot_ptlas + slot;
    bool mandatory = (op.op & OP_MANDATORY) != 0;
    bool admitted;
    if (mandatory)
    {
        admitted = true;
    }
    else if ((op.op & OP_WRITE) != 0)
    {
        admitted = (t.partition_state[op.partition] & PS_ADMITTED) != 0;
    }
    else
    {
        uint b = partition_bucket(op.partition);
        uint cut = t.counters[COUNTER_CUTOFF];
        admitted = b < cut || (b == cut && claim(1));
    }
    if (!admitted)
    {
        st.rt_age = uint16_t(st.rt_age + 1);
        InterlockedAdd(t.counters[COUNTER_DEFERRED], 1);
        InterlockedMax(t.counters[COUNTER_MAX_AGE], uint(st.rt_age));
        return 0;
    }
    st.rt_age = 0;
    InstanceGpu base = slot_record(s, slot);
    uint near = chain_near(st);
    bool fading = st.fade != 0;
    InstanceGpu inst = traced_step_record(s, base, near);
    RunStateGpu* rs = run_state(s, st.runs);

    if ((op.op & OP_SWAP) != 0)
    {
        if (rs.runs[RUN_NEAR].count != 0)
            release_run(t, rs.runs[RUN_NEAR]);
        HeldRun r = rs.runs[RUN_FAR];
        rs.runs[RUN_NEAR] = r;
        rs.runs[RUN_FAR] = HeldRun();
        push_run(t, JOB_NAME, run_copy(slot, RUN_NEAR), r.start & RUN_START, run_capacity(r), 0);
    }
    if ((op.op & OP_RELEASE) != 0)
        drop_run(t, rs, RUN_NEAR);
    if ((op.op & OP_FAR_RELEASE) != 0)
        drop_run(t, rs, RUN_FAR);
    uint64_t blas = op.blas;
    uint cut = pending_cut(op);
    bool taken = (op.op & OP_TAKE) != 0
        && retake_run(t, rs, RUN_NEAR, slot, grant_row(s, base, (op.op & OP_KEPT) != 0), pending_near_class(op),
            op.size, run_body(held_run(rs, RUN_NEAR)) + op.size, op.partition);
    HeldRun near_run = held_run(rs, RUN_NEAR);
    bool held = near_run.count != 0;
    bool refused = (op.op & OP_TAKE) != 0 && !held;
    uint holding = run_body(near_run) + op.size;
    if (held && !taken && (op.op & OP_POSE) != 0 && holding != near_run.count)
        resize_run(t, rs, holding);
    // The record of what the slot's instance holds, which the run's instances keep to `inst`.
    InstanceGpu shown = inst;
    uint stand_in = 0;
    if (refused)
        cut = whole_cut(s, slot, shown, pending_cut(op), op.rest, blas, stand_in);
    else if (!held)
        blas = op.rest;
    bool written = (st.rt_flags & RT_WRITTEN) != 0;
    // An update cannot take an instance to or from an empty body, nor change its model.
    bool write = (op.op & OP_WRITE) != 0
        || (written && ((refused && (blas != 0) != (pt.blas != 0)) || stand_in != (st.rt_flags & RT_REFUSED)));

    if (!write)
    {
        uint index;
        bool rebuilt = cut == RT_CUT_BUILT;
        bool changed = blas != pt.blas || rebuilt;
        if (written && changed && reserve(COUNTER_UPDATES, root.update_capacity, 1, index))
        {
            PtlasUpdate u;
            u.blas = blas;
            u.instance_index = slot;
            u.hit_group = contribution(pt.run);
            store((uint64_t)root.updates, root.update_capacity - 1 - index, u, t.instances);
            pt.blas = blas;
            st.rt_lod = uint8_t(cut);
        }
        else if (!changed)
        {
            st.rt_lod = uint8_t(cut);
        }
    }
    else
    {
        uint index;
        if (!reserve(COUNTER_WRITES, root.write_capacity, 1, index))
            return 0;
        bool was_global = written && (st.rt_flags & RT_GLOBAL) != 0;
        bool was_zoned = written && zone_partition(pt.partition);
        bool disable = (op.op & OP_NULL) != 0;
        bool global = !disable && op.partition == global_partition();
        bool zoned = !disable && zone_partition(op.partition);
        // A null write zeroes the transform with the BLAS: an instance with a null BLAS still
        // counts toward its partition's instance limit, and one with a zero transform is in no
        // partition.
        PtlasWrite w = null_write(slot, op.partition);
        uint past = (st.rt_flags & RT_IN_RANGE) == 0 ? RT_PAST_RANGE : 0;
        if (!disable)
        {
            shown.flags = uint8_t(ranged_flags(shown.flags, past));
            w = copy_write(s, t, slot, op.partition, shown, blas);
            if (fading)
                w.flags |= INSTANCE_FORCE_NO_OPAQUE;
        }
        store((uint64_t)root.writes, index, w, t.instances);
        if (global != was_global)
            InterlockedAdd(t.counters[COUNTER_GLOBAL], global ? 1 : uint(-1));
        if (zoned != was_zoned)
            InterlockedAdd(t.counters[COUNTER_ZONED], zoned ? 1 : uint(-1));
        pt.blas = disable ? 0 : blas;
        st.rt_lod = uint8_t(cut);
        pt.partition = op.partition;
        pt.key = op.key;
        st.rt_model = shown.model;
        pt.run = copy_run(s, shown);
        st.rt_mask = uint16_t(section_mask(shown, s.models + shown.model));
        if (may2(MAY2_ZONES) && s.zone_frames != nullptr)
            s.zone_frames[slot] = (op.op & OP_LEAF) != 0 && !disable
                ? max_component(abs(float3(w.transform[0].w, w.transform[1].w, w.transform[2].w)))
                : 0.0;
        uint chain = disable ? 0 : (near << RT_STEP_SHIFT) | (fading ? RT_FADING : 0) | stand_in;
        st.rt_flags = (st.rt_flags & ~(RT_WRITTEN | RT_GLOBAL | RT_FADING | RT_INTERIOR | RT_REFUSED | RT_PAST_RANGE | (CHAIN_STEP_MASK << RT_STEP_SHIFT)))
            | (disable ? 0 : RT_WRITTEN) | (global ? RT_GLOBAL : 0) | (disable ? 0 : past) | chain | (!disable && w.blas != 0 && (w.mask & MASK_INTERIOR) != 0 ? RT_INTERIOR : 0);
    }
    uint runs = 0;
    if (held && (taken || (op.op & OP_POSE) != 0) && write_run(s, t, rs, RUN_NEAR, slot, inst, near, cut, (op.op & OP_POSED) != 0, op.partition, !taken && (op.op & OP_SEEN) != 0))
        runs |= 1u << RUN_NEAR;
    bool far_taken = false;
    if ((op.op & OP_FAR_TAKE) != 0)
    {
        InstanceGpu far = traced_step_record(s, base, chain_far(st));
        uint n = 1 + run_elements(s.meshes + s.models[far.model].mesh, pending_far_cut(op));
        far_taken = retake_run(t, rs, RUN_FAR, slot, grant_row(s, base, (op.op & OP_FAR_KEPT) != 0),
            pending_far_class(op), n, n, op.partition);
    }
    if ((far_taken || (op.op & OP_FAR_WRITE) != 0) && held_run(rs, RUN_FAR).count != 0
        && write_run(s, t, rs, RUN_FAR, slot, traced_step_record(s, base, chain_far(st)), chain_far(st), pending_far_cut(op), false, op.partition, false))
        runs |= 1u << RUN_FAR;
    // A removed copy's run state starts anew for the copy its slot is handed to.
    if (rs != nullptr && base.flags == 0 && rs.runs[RUN_NEAR].count == 0 && rs.runs[RUN_FAR].count == 0)
        *rs = RunStateGpu();
    return runs;
}

// `ProducerStateGpu.rt_flags` of this frame's decision.
static const uint PRODUCER_RT_WRITE = 4;
static const uint PRODUCER_RT_NULL = 8;
// Its instance may show dielectric-class geometry (MASK_INTERIOR).
static const uint PRODUCER_RT_INTERIOR = 16;

// What a producer instance is written with: transform and the anchor it is relative to, BLAS address,
// class and the first run of its hit records.
uint2 producer_key(GroupGpu* g, ProducerGpu p, uint64_t blas, uint run)
{
    float3x4 m = group_transform(g, p.group_index);
    uint a = 0x811c9dc5u;
    uint b = 0x01000193u;
    for (uint k = 0; k < 3; k++)
    {
        a = mix(a, asuint(g.anchor_cell[k]));
        b = mix(b, asuint(g.anchor_offset[k]) + 0x632be5abu);
    }
    for (uint r = 0; r < 3; r++)
    {
        for (uint c = 0; c < 4; c++)
        {
            a = mix(a, asuint(m[r][c]));
            b = mix(b, asuint(m[r][c]) + 0x632be5abu);
        }
    }
    a = mix(a, uint(blas));
    b = mix(b, uint(blas >> 32));
    return uint2(mix(mix(mix(a, p.class_id), p.group), run), mix(b, p.group_index ^ (p.class_id << 24)));
}

// The rays producer entry `p` meets: its class's, or the classes of its materials.
uint producer_ray_mask(SceneRoot* s, ProducerGpu p)
{
    uint mask = 0;
    if (p.opacity != PRODUCER_SECTIONS)
        mask = class_mask(p.class_id);
    else
    {
        for (uint i = 0; i < p.material_count; i++)
            mask |= class_mask(material_class(s.materials + p.materials[i]));
    }
    // Its opaque clusters meet the kinds of ray its flags leave them. The camera sees a drawn
    // entry as the consumer's hook draws it, not by the clusters other rays meet.
    uint opaque = mask & opaque_ray_mask(p.flags) & (p.drawn != 0 ? ~MASK_CAMERA : ~0u);
    uint others = (p.flags & INSTANCE_RAY) != 0 ? mask & ~MASK_OPAQUE_KINDS : 0;
    return opaque | others;
}

// One thread per producer entry: whether its instance is written or null-written this frame.
[shader("compute")]
[numthreads(64, 1, 1)]
void producer_want(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    uint e = grid_thread(id);
    if (e >= s.producer_capacity)
        return;
    ProducerGpu p = s.producers[e];
    ProducerStateGpu* st = s.producer_state + e;
    uint flags = st.rt_flags & ~(PRODUCER_RT_WRITE | PRODUCER_RT_NULL);
    if ((root.flags & PTLAS_REBUILD) != 0)
        flags &= ~(PRODUCER_RT_WRITTEN | PRODUCER_RT_INTERIOR);
    bool written = (flags & PRODUCER_RT_WRITTEN) != 0;
    Placement pl;
    float3 lo, hi;
    bool active = ray_traced(p.flags) && st.blas != 0 && producer_bounds(*st, lo, hi)
        && producer_render_placement(s, p, pl);
    if (active)
    {
        uint2 key = producer_key(s.groups + p.group, p, st.blas, producer_run(s, p));
        bool rebased = (root.flags & PTLAS_REBASE) != 0;
        if (!written || (flags & PRODUCER_RT_BUILT) != 0 || rebased || any(st.rt_key != key))
            flags |= PRODUCER_RT_WRITE;
    }
    else if (written)
    {
        flags |= PRODUCER_RT_NULL;
    }
    st.rt_flags = flags;
    if ((flags & (PRODUCER_RT_WRITE | PRODUCER_RT_NULL)) != 0)
        charge_write(global_partition(), true);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void producer_emit(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    PtlasGpu* t = root.ptlas;
    uint e = grid_thread(id);
    if (e >= s.producer_capacity)
        return;
    ProducerStateGpu* st = s.producer_state + e;
    uint flags = st.rt_flags;
    if ((flags & (PRODUCER_RT_WRITE | PRODUCER_RT_NULL)) == 0)
    {
        st.rt_flags = flags & ~PRODUCER_RT_BUILT;
        st.stable_frames = min(st.stable_frames + 1, 255);
        if ((flags & PRODUCER_RT_INTERIOR) != 0)
            merge_interior(s, t, producer_write(s, e, *st), global_partition());
        return;
    }
    uint index;
    if (!reserve(COUNTER_WRITES, root.write_capacity, 1, index))
        return;
    ProducerGpu p = s.producers[e];
    PtlasWrite w = PtlasWrite();
    w.instance_index = s.producer_base + e;
    w.partition = PTLAS_GLOBAL_PARTITION;
    bool write = (flags & PRODUCER_RT_WRITE) != 0;
    bool was = (flags & PRODUCER_RT_WRITTEN) != 0;
    bool same = write && was && (flags & PRODUCER_RT_BUILT) == 0;
    if (write)
    {
        w = producer_write(s, e, *st);
        uint2 key = producer_key(s.groups + p.group, p, st.blas, producer_run(s, p));
        same = same && all(st.rt_key == key);
        st.rt_key = key;
        merge_interior(s, t, w, global_partition());
    }
    store((uint64_t)root.writes, index, w, t.instances);
    if (write && !was)
        InterlockedAdd(t.counters[COUNTER_PRODUCERS], 1);
    if (!write && was)
        InterlockedAdd(t.counters[COUNTER_PRODUCERS], uint(-1));
    st.stable_frames = same ? min(st.stable_frames + 1, 255) : 0;
    st.rt_flags = write ? PRODUCER_RT_WRITTEN | ((w.mask & MASK_INTERIOR) != 0 ? PRODUCER_RT_INTERIOR : 0) : 0;
}

// The write of producer entry `e`'s instance in state `st`, in the global partition.
PtlasWrite producer_write(SceneRoot* s, uint e, ProducerStateGpu st)
{
    ProducerGpu p = s.producers[e];
    Placement pl;
    float3 lo, hi;
    producer_render_placement(s, p, pl);
    producer_bounds(st, lo, hi);
    return instance_write(s.producer_base + e, global_partition(), pl, lo, hi, st.blas, p.class_id, producer_ray_mask(s, p), producer_run(s, p));
}

// A proxy job naming light `job & ~LIGHT_JOB`.
[Host] static const uint LIGHT_JOB = 0x80000000;

// The placement of light `l`'s proxy: the proxy BLAS's cube [-1, 1]^3 around a `sphere_light`,
// or flat around a rect, a little larger so its box holds every point light sampling and hits
// test. A light surfaces cast no shadow from has none.
bool light_placement(LightGpu l, out Placement pl)
{
    pl = Placement();
    pl.translation = l.position;
    if ((l.flags & LIGHT_UNSHADOWED) != 0)
        return false;
    float r2;
    float3 radiance;
    if (sphere_light(l, r2, radiance))
    {
        float r = l.radius * 1.001;
        pl.linear = float3x3(r, 0.0, 0.0, 0.0, r, 0.0, 0.0, 0.0, r);
        pl.scale = r;
        return true;
    }
    if (l.kind != LIGHT_RECT)
        return false;
    float3 x = 0.5005 * l.edge_x;
    float3 y = 0.5005 * l.edge_y;
    float3 n = cross(l.edge_x, l.edge_y);
    float size = max(length(l.edge_x), length(l.edge_y));
    if (!(size > 0.0) || !(length(n) > 0.0))
        return false;
    float3 z = normalize(n) * (1e-3 * size);
    pl.linear = transpose(float3x3(x, y, z));
    pl.scale = max(length(x), length(y));
    return true;
}

// One thread per medium or light proxy job: its instance written over the proxy BLAS in
// render space, or null-written once it is cleared. Runs beside `want`, so its charge is in
// before the cutoff.
[shader("compute")]
[numthreads(64, 1, 1)]
void proxy_write(uint3 id: SV_DispatchThreadID)
{
    uint i = grid_thread(id);
    SceneRoot* s = root.scene;
    PtlasGpu* t = root.ptlas;
    if (i >= root.proxy_job_count)
        return;
    if (i == 0)
        charge_write(global_partition(), true);
    uint e = root.proxy_jobs[i];
    uint index;
    if (!reserve(COUNTER_WRITES, root.write_capacity, 1, index))
        return;
    PtlasWrite w = PtlasWrite();
    w.partition = PTLAS_GLOBAL_PARTITION;
    if ((e & LIGHT_JOB) != 0)
    {
        uint light = e & ~LIGHT_JOB;
        w.instance_index = s.light_base + light;
        Placement pl;
        if (light_placement(s.lights[light], pl))
            w = instance_write(w.instance_index, global_partition(), pl, float3(-1.0), float3(1.0), root.proxy_blas, CLASS_LIGHT, MASK_LIGHT, RUN_LIGHT);
        store((uint64_t)root.writes, index, w, t.instances);
        return;
    }
    MediumProxyGpu p = s.proxies[e];
    w.instance_index = s.proxy_base + e;
    if ((p.flags & PROXY_LIVE) != 0)
    {
        Placement pl;
        pl.linear = transpose(float3x3(p.axis_x, p.axis_y, p.axis_z));
        pl.translation = proxy_render_center(s, p);
        pl.scale = max(length(p.axis_x), max(length(p.axis_y), length(p.axis_z)));
        w = instance_write(w.instance_index, global_partition(), pl, float3(-1.0), float3(1.0), root.proxy_blas, CLASS_MEDIUM, MASK_MEDIUM, RUN_MEDIUM);
    }
    store((uint64_t)root.writes, index, w, t.instances);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void translate(uint3 id: SV_DispatchThreadID)
{
    uint i = grid_thread(id);
    PtlasGpu* t = root.ptlas;
    if (i >= root.translate_count)
        return;
    TranslateJob j = root.translate_jobs[i];
    PtlasTranslate r;
    r.translation = j.translation;
    r.partition = j.partition;
    store((uint64_t)t.translates, i, r);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void commands(uint3 id: SV_DispatchThreadID)
{
    PtlasGpu* t = root.ptlas;
    uint* c = t.counters;
    uint n = 0;
    c[COUNTER_POOL_BUMP] = t.pool_state[POOL_BUMP];
    uint* free = root.scene.run_state_free;
    c[COUNTER_STATES] = free[RUN_STATE_BUMP] - uint(max(int(free[RUN_STATE_TOP]), 0));
    uint writes = min(c[COUNTER_WRITES], root.write_capacity);
    uint updates = min(c[COUNTER_UPDATES], root.update_capacity);
    uint translates = root.translate_count + t.pool_state[POOL_TRANSLATES];
    c[COUNTER_TRANSLATES] = translates;
    PtlasCommand cmd;
    if (writes > 0)
    {
        cmd.args = (uint64_t)root.writes;
        cmd.op = PTLAS_WRITE;
        cmd.count = writes;
        store((uint64_t)t.commands, n++, cmd, t.instances);
    }
    if (updates > 0)
    {
        cmd.args = (uint64_t)root.updates + uint64_t(root.update_capacity - updates) * ptlas_stride(PTLAS_UPDATE, t.instances);
        cmd.op = PTLAS_UPDATE;
        cmd.count = updates;
        store((uint64_t)t.commands, n++, cmd, t.instances);
    }
    if (translates > 0)
    {
        cmd.args = (uint64_t)t.translates;
        cmd.op = PTLAS_TRANSLATE;
        cmd.count = translates;
        store((uint64_t)t.commands, n++, cmd, t.instances);
    }
    *t.command_count = n;
}
