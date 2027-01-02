/// A scene's cuts of the frame, as its DAG traversals write them: per instance slot, the
/// ray-tracing cut it traces (one of its mesh's cached cuts, or a cluster BLAS built this frame),
/// and where a view draws the scene the raster candidate cut (work items of up to 32 clusters of
/// one page each).
module cut;

import orr_shaders.abi;

// `SlotCutGpu.flags`.
[Host] public static const uint CUT_TRAVERSED = 2;     ///< the traversal gathered its ray-tracing cut
[Host] public static const uint CUT_DISTANT = 4;       ///< it traces its model's merged cut
[Host] public static const uint CUT_OWNER = 8;         ///< it builds the BLAS its equal cuts share
[Host] public static const uint CUT_PARTS = 16;        ///< its gathered cut builds a body BLAS, one per animated part and one of the whole cut at rest
[Host] public static const uint CUT_FELL_BACK = 32;    ///< it gathered a cut and traces its cached cut instead
public static const uint CUT_RESIDENT = 128;   ///< traces the shared finest resident cut
[Host] public static const uint CUT_STAGE_MERGED = 64; ///< its gathered cut walks its mesh's merged stage

/// `SlotCutGpu.rt_key` of a slot whose cut has no entry in the table of equal cuts.
public static const uint NO_KEY = 0xffffffff;

/// A copy keeps its ray-tracing range, and its cached cut, within this factor.
public static const float RT_HYSTERESIS = 1.15;

/// `SlotCutGpu.rt_cut` of a slot tracing a BLAS built this frame.
[Host] public static const uint RT_CUT_BUILT = 255;

/// Up to 32 clusters of one page of a slot's mesh: bit i of `mask` is cluster `first + i`.
public struct ClusterWork
{
    uint instance; ///< its instance slot
    uint page;     ///< mesh page index
    uint first;    ///< first cluster in the page
    uint mask;     ///< bit i: cluster `first + i`
    uint element;  ///< the element of the slot's mesh that places them, a shape's clusters; NO_ELEMENT for others
}

// `CutGpu.counters`.
public static const uint CUT_QUEUE = 0;              ///< two: items in each queue
public static const uint CUT_CANDIDATES = 2;          ///< raster candidate items asked for, past capacity too
public static const uint CUT_CANDIDATE_CLUSTERS = 3; ///< clusters in them
public static const uint CUT_SHEDDABLE = 4;           ///< nonzero when a coarser threshold would leave a gathered cluster out
public static const uint CUT_CLAS = 5;               ///< CLAS addresses handed to BLAS builds
public static const uint CUT_JOBS = 6;               ///< cluster BLAS built this frame
public static const uint CUT_NODES = 7;              ///< hierarchy nodes visited
public static const uint CUT_NODES_DROPPED = 8;       ///< nodes past the queue's capacity or the last pass
public static const uint CUT_CANDIDATES_DROPPED = 9; ///< candidate items past capacity
public static const uint CUT_CLAS_WANTED = 10;        ///< CLAS the cuts the gathers would build take, admitted or not; at most $2^{32} - 1$
public static const uint CUT_TRAVERSED_SLOTS = 11;   ///< slots whose ray-tracing cut was gathered
public static const uint CUT_CACHED = 12;            ///< of them, equal to a cached cut
public static const uint CUT_SHARED = 13;            ///< of them, sharing another slot's BLAS
[Host] public static const uint CUT_FALLBACK = 14;           ///< of them, past the first cut the tables do not hold: a cached cut
public static const uint CUT_MERGED = 15;            ///< slots tracing their model's merged cut
public static const uint CUT_REQUESTS = 16;          ///< pages and finer cuts wanted
public static const uint CUT_FEEDBACK = 17;          ///< of the wanted, those kept in `feedback`
public static const uint CUT_PART_LISTS = 18;        ///< entries of `part_lists` handed out
public static const uint CUT_FEEDBACK_BUCKET = 19;   ///< the error bucket `feedback` fills up in
public static const uint CUT_FEEDBACK_ROOM = 20;     ///< the requests of that bucket it keeps
public static const uint CUT_FEEDBACK_TAKEN = 21;    ///< the requests of that bucket seen so far
public static const uint CUT_QUEUE_PEAK = 22;         ///< the most items a pass of the ray-tracing cuts' walk was to hold, past capacity too
public static const uint CUT_HIDDEN_RULES = 23;       ///< clusters the hidden threshold decided in a cut
public static const uint CUT_JOBS_WANTED = 24;        ///< BLAS builds those cuts take, admitted or not; a parted cut's at most
public static const uint CUT_KEYS = 25;               ///< slots asking the table of equal cuts for an entry
[Host] public static const uint CUT_LOST = 26;               ///< gathering slots of a traversal that dropped nodes: a cached cut
[Host] public static const uint CUT_EMPTY = 27;             ///< gathering slots whose cut holds no cluster
public static const uint CUT_ADMITTED = 28;           ///< the first distance bucket whose cuts are not all built
public static const uint CUT_HIDDEN_TESTS = 29;      ///< group spheres tested against the views
public static const uint CUT_HIDDEN_LEAVES = 30;      ///< leaves the hidden threshold left out of a cut
public static const uint CUT_RASTER_QUEUE_PEAK = 31;  ///< the most items a pass of the raster candidates' walk was to hold, past capacity too
public static const uint CUT_LISTED = 32;            ///< slots in `CutGpu.listed`
public static const uint CUT_BLOCKS = 33;            ///< blocks of the scene's slots with room, BLOCK_TAKEN
public static const uint CUT_BLOCKS_ASKED = 34;      ///< blocks that would be with room for all
public static const uint CUT_BLOCKS_END = 35;        ///< one past the highest block the frame walked, BLOCK_END
[Host] public static const uint CUT_COUNTERS = 36;   ///< counters

/// The cuts' admission takes their keys a digit of ADMIT_BITS bits at a time, each digit's
/// values its buckets. The first digit is the top bits of a distance's f32 bits, which order
/// like the distances they hold.
public static const uint ADMIT_BITS = 14;
public static const uint ADMIT_BUCKETS = 1 << ADMIT_BITS;  ///< buckets per digit
/// the shift that takes a distance's first digit
[Host] public static const uint ADMIT_SHIFT = 31 - ADMIT_BITS;
/// The most digits a key has: 31 bits of distance and 32 of slot.
public static const uint ADMIT_LEVELS = 5;
/// `CutGpu.admit` past the buckets, which take four words each: per digit past the first, the
/// bucket the capacity ran out in, then the CLAS and BLAS builds of the cuts before that
/// bucket of the last digit taken, two words each.
public static const uint ADMIT_STOPS = 4 * ADMIT_BUCKETS;
/// `CutGpu.admit` after the stops: the digits taken
public static const uint ADMIT_TAKEN = ADMIT_STOPS + ADMIT_LEVELS - 1;
static const uint ADMIT_WORDS = ADMIT_TAKEN + 4;

/// One instance slot's cuts this frame.
public struct SlotCutGpu
{
    uint flags;    ///< CUT_*
    uint rt_cut;   ///< the cached cut it traces, or RT_CUT_BUILT
    uint rt_job;   ///< with RT_CUT_BUILT: the BLAS build it traces
    uint rt_count; ///< clusters in its gathered ray-tracing cut
    uint2 rt_hash; ///< order-free hash of those clusters
    uint rt_first; ///< CUT_OWNER: its first entry in `CutGpu.entries` and CLAS address in `clas`
    uint rt_fill;  ///< CUT_OWNER: entries written so far
    uint owner;    ///< where `CutGpu.slots` holds the cut whose BLAS it traces
    uint far_cut;  ///< while its copy fades: the cached cut of its far step
    uint rt_parts;          ///< CUT_PARTS with RT_CUT_BUILT: its body's entry in `part_lists`, each animated part's after it, then the whole cut's
    /// A gathering slot's: its cut's first entry in `keys` or NO_KEY; how far its model's bounds
    /// lie from the nearest focus, which orders admission; and the detail distance
    /// (`focus_distances`) and error scale `want_cut` takes should it trace a cached cut.
    uint rt_key;
    float rt_distance; ///< m from the nearest focus to its model's bounds
    float rt_detail;   ///< the detail distance of a cached cut
    float rt_scale;    ///< the error scale of a cached cut
    uint rt_error;          ///< CUT_OWNER with RT_CUT_BUILT: f32 bits of the largest self_error among its cut's clusters, m, mesh space
}

/// A hierarchy node one traversal pass visits for a slot, or before the first pass 64 of the elements
/// a copy draws: `node` the first of them, `flags` the copy's level.
public struct NodeItem
{
    uint slot;  ///< the instance slot
    uint node;  ///< the hierarchy node
    uint flags; ///< ITEM_* (`orr_scene.traverse`)
    uint part;  ///< the stage's part; 0 in a merged stage
}

/// One cluster BLAS built this frame: `count` CLAS addresses at `first` in `CutGpu.clas`.
/// `first` also starts the cut's entries in `CutGpu.entries`, unless it builds by part.
public struct BlasJob
{
    uint first; ///< its first CLAS address
    uint count; ///< its CLAS addresses
}

/// The clusters of a gathered cut that go to one BLAS of a CUT_PARTS slot: `count` CLAS addresses
/// at `first` in `CutGpu.clas`, built by `job` when any.
public struct PartListGpu
{
    uint first; ///< its first CLAS address
    uint count; ///< its CLAS addresses
    uint fill;  ///< addresses written so far
    uint job;   ///< the BLAS build of the list
}

/// A gathered ray-tracing cut in the frame's table of equal cuts, which every slot with its
/// digest takes: the cut of the slot that took it first, which the first of its slots builds.
public struct CutKey
{
    uint2 hash;    ///< order-free hash of its clusters
    uint count;    ///< its clusters
    uint mesh;     ///< its mesh
    uint digest;   ///< a mix of the cut's key; 0 empty
    uint owner;    ///< the first of the cut's slots
    uint rank;     ///< f32 bits of the least `SlotCutGpu.rt_distance` of the cut's slots
    uint collided; ///< nonzero when a slot of another cut has the digest
}

/// Error buckets of the requests `feedback` keeps: the top bits of an error's f32 bits, which
/// order like the errors they hold.
public static const uint FEEDBACK_BUCKETS = 4096;
public static const uint FEEDBACK_BUCKET_SHIFT = 19;  ///< the shift that takes an error's bucket

/// A page, node page or finer cut the traversal wanted, read back once the frame completes.
public struct FeedbackGpu
{
    uint entry;  ///< its mesh page table entry
    float error; ///< the largest of the pixels it would refine for a copy
}

/// Geometry shared by the static copies of a mesh and its cost beside their distinct cuts.
public struct ResidentCut
{
    uint owner;    ///< first slot with an uncached cut
    uint rank;     ///< nearest such slot's distance in f32 bits
    uint jobs;     ///< distinct uncached builds
    uint work;     ///< clusters in those builds
    uint excluded; ///< a copy that must keep its own cut could share a build
    uint clusters; ///< clusters in the finest resident cut
    uint2 hash;    ///< their order-free hash
}

/// The scene's cut tables, written by the traversal each frame it updates the scene.
public struct CutGpu
{
    SlotCutGpu* slots;       ///< per slot of the frame's awake blocks (`slot_cut`)
    uint* listed;            ///< the slots that gather a cut or trace their model's merged one, in no order
    uint3* entries;          ///< clusters of the cuts built this frame, `clas_capacity`: their cut's place in `slots`, the cluster's place in the cook's order, cluster id
    uint64_t* clas;          ///< CLAS addresses of the BLAS built this frame, `clas_capacity`
    /// Per CLAS address: the first of its BLAS, then its cluster's place in the cook's order and
    /// cluster id. `gather` writes the first list, and `sorted_list` is the one in order.
    uint3* order[2];
    BlasJob* jobs;           ///< the BLAS builds of the frame, `job_capacity`
    uint64_t* job_blas;      ///< the built BLAS addresses, by job
    CutKey* keys;            ///< `key_mask + 1` entries
    uint* model_cut;         ///< per model: the merged cut of its distant copies
    ResidentCut* resident;   ///< optional, per mesh
    uint* counters;          ///< CUT_*
    uint* args;              ///< dispatch grids of the passes
    uint8_t* records;        ///< cluster BLAS build records, by job
    PartListGpu* part_lists; ///< `job_capacity` entries
    /// What the traversal tells the loading side, per entry of the mesh page table
    /// (`MeshGpu.pages`, `node_pages`): the entries it read and those it wanted,
    /// a bit each, and the largest error each wanted entry would refine (f32 bits, 0 until
    /// wanted). The bitmaps clear each frame; an error clears where `feedback`'s `write` reads
    /// it, which keeps the wanted entries of the largest errors.
    uint* touched;
    uint* wanted;            ///< per entry, a bit: the traversal wanted it
    uint* wanted_errors;     ///< 32 per word of `wanted`
    uint* histogram;         ///< FEEDBACK_BUCKETS: the wanted entries by error bucket
    FeedbackGpu* feedback;   ///< `feedback_capacity` requests
    uint* admit;            ///< ADMIT_WORDS: per bucket of the key digit being taken, the CLAS and BLAS builds its cuts take, 64 bits each, low word first; then ADMIT_STOPS and ADMIT_TAKEN
    uint clas_capacity;      ///< entries of `entries` and `clas`
    uint job_capacity;       ///< also of `part_lists`
    uint key_mask;           ///< entries of `keys` minus 1, a power of two minus 1
    uint feedback_capacity;  ///< entries of `feedback`
    uint feedback_words;     ///< of `touched` and `wanted`
    uint _pad;               ///< padding
}
