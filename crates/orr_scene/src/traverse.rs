//! A scene's DAG traversal: once a frame, from the scene's focus set, it writes the ray-tracing
//! cut of each traced copy. In a frame whose views draw the scene in place of tracing their camera
//! rays, the first of them has it write the raster candidate cut they all cull ([`Cuts::draw`]).
//!
//! The `traverse` kernels walk each mesh's hierarchy one level a pass (multipass, no
//! persistent threads), entering a node while its projected error exceeds a cut's threshold
//! and applying the cluster rule at each leaf's group. Where no view saw a group's sphere in
//! its last render of the scene (outside its frustum or behind its HZB), the group's error goes
//! against a threshold [`crate::RendererDesc::culled_error_scale`] times coarser; a group's
//! sphere holds those of the groups its clusters come from, so the cut stays whole across the
//! change of threshold. While a group's streamed mesh page is
//! not resident, the clusters simplified from it stand in for its clusters, so a missing page
//! coarsens only what it holds, and the page is requested through the frame's feedback. A
//! streamed mesh page is resident only with the node pages over its groups' leaves, so a node
//! page that is not resident is requested likewise and leaves what lies below it to those
//! stand-ins. Ray-tracing cuts of distant copies are their model's merged
//! cut; the cuts of near copies are counted and hashed, matched against their mesh's cached
//! cuts, shared between copies with equal cuts, and otherwise built as cluster BLAS: those the
//! frame's capacity holds, taken nearest a focus first and among equally near ones by
//! instance slot, which a second walk of the built cuts fills in. Copies tracing a cached cut
//! of a streaming mesh, those past the capacity among them, ask for the finer cut that would
//! serve them; an edit's copies always gather, with what it touches held at level 0, split
//! into a BLAS for the body and one per animated part while they take their pose.
//!
//! A scene holds a candidate cut only while views draw it. The queues, the candidate cut and the
//! tables of the built cuts hold what the scene's copies can ask of them, or what its detail is
//! estimated to ask where that is less ([`crate::work`]), and past that grow to what completed
//! frames wanted: the tables and the arenas their BLAS build into within
//! [`crate::Budgets::rt_cut_memory`], all within the device memory there is. Only past what the
//! tables can hold do the gathered cuts' thresholds take a scale of their own, steered
//! ([`Detail`]) from the CLAS the cuts wanted against what the tables hold, so that the cuts
//! coarsen evenly rather than more copies fall back.

use orr_gpu::{
    Allocation, BlasLimits, ClusterVertexFormat, CommandList, Device, DispatchArgs, GpuAddress,
    GpuPtr, Hazards, KernelSet, MemoryKind, MemoryPriority, RtasFlags, RtasIo, RtasLimits,
    RtasMode, RtasOp, RtasOpDesc, SpecData, SpecEntry, Stages,
};

use crate::awake::Woken;
use crate::capacity::{Capacity, SHRINK_FRAMES};
use crate::detail::{Detail, Sample};
use crate::memory::{SlotFrames, UploadWindow};
use crate::order::{self, Sort, SortKernels};
use crate::pipelines::{PipelineId, Pipelines};
use crate::raster::{dispatch_grid, thread_grid, work_list};
use crate::shaders::cut;
use crate::shaders::feedback::{self, FeedbackRoot};
use crate::shaders::order::SORT_GRIDS;
use crate::shaders::ptlas::PendingGpu;
use crate::shaders::tables::SLOT_BLOCK;
use crate::shaders::traverse::{self, TraverseRoot};
use crate::shares::scene_malloc;
use crate::table::{Column, Landing};
use crate::work::Floors;
use crate::{
    BlasJob, ClusterWork, CutGpu, CutKey, FeedbackGpu, NodeItem, PartListGpu, ResidentCut, Result,
    SceneRoot, SeenView, SlotCutGpu,
};

/// `CutGpu.counters` entries (`cut.slang`), the BLAS build count after them.
const COUNTERS: usize = cut::CUT_COUNTERS as usize + 1;
const CUT_CANDIDATES: usize = 2;
const CUT_CANDIDATE_CLUSTERS: usize = 3;
const CUT_SHEDDABLE: usize = 4;
const CUT_CLAS: usize = 5;
const CUT_NODES: usize = 7;
const CUT_NODES_DROPPED: usize = 8;
const CUT_CANDIDATES_DROPPED: usize = 9;
const CUT_CLAS_WANTED: usize = 10;
const CUT_TRAVERSED: usize = 11;
const CUT_CACHED: usize = 12;
const CUT_SHARED: usize = 13;
const CUT_FALLBACK: usize = 14;
const CUT_MERGED: usize = 15;
const CUT_REQUESTS: usize = 16;
const CUT_FEEDBACK: usize = 17;
const CUT_QUEUE_PEAK: usize = 22;
const CUT_HIDDEN_RULES: usize = 23;
const CUT_JOBS_WANTED: usize = 24;
const CUT_KEYS: usize = 25;
const CUT_LOST: usize = 26;
const CUT_EMPTY: usize = 27;
const CUT_HIDDEN_TESTS: usize = 29;
const CUT_HIDDEN_LEAVES: usize = 30;
const CUT_RASTER_QUEUE_PEAK: usize = 31;
const CUT_BLOCKS: usize = 33;
const CUT_BLOCKS_ASKED: usize = 34;
const CUT_BLOCKS_END: usize = 35;
const CUT_BUILDS: u64 = cut::CUT_COUNTERS as u64;
/// `traverse.slang` args layout.
const ARGS_PASSES: u32 = 64;
const ARGS_GATHER: u64 = 3 * ARGS_PASSES as u64;
const ARGS_JOBS: u64 = ARGS_GATHER + 3;
const ARGS_ELEMENTS: u64 = ARGS_JOBS + 3;
const ARGS_LISTED: u64 = ARGS_ELEMENTS + 3;
const ARGS_ADMIT: u64 = ARGS_LISTED + 3;
const ARGS_SORT: u64 = ARGS_ADMIT + 6 * (ADMIT_LEVELS - 1);
const ARGS_TOTAL: u64 = ARGS_SORT + SORT_GRIDS as u64;
const TRAVERSE_ERRORS: u32 = 1;
const TRAVERSE_FILL: u32 = 2;
const TRAVERSE_RASTER: u32 = 4;
/// `cut.slang` `FEEDBACK_BUCKETS`, `ADMIT_LEVELS`, `ADMIT_BITS`, `ADMIT_BUCKETS` and
/// `ADMIT_WORDS`.
const FEEDBACK_BUCKETS: u32 = 4096;
const ADMIT_LEVELS: u64 = 5;
const ADMIT_BITS: u32 = 14;
const ADMIT_BUCKETS: u32 = 1 << ADMIT_BITS;
const ADMIT_WORDS: u32 = 4 * ADMIT_BUCKETS + 8;

/// Digits of an admission key in a scene of `slots` instance slots (`traverse.slang`
/// `admit_levels`): the admission takes a pass per digit.
fn admit_levels(slots: u32) -> u32 {
    let slot_bits = slots.saturating_sub(1).bit_width();
    (31 + slot_bits).div_ceil(ADMIT_BITS)
}
/// Passes of one traversal over a hierarchy whose depth is not known at mount.
pub(crate) const PAGED_DEPTH: u32 = 32;

/// Traversal figures of a frame, summed over its scenes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutStats {
    /// Raster candidate items (up to 32 clusters each), of the scenes a view drew: views that
    /// trace their camera rays take none.
    pub candidate_items: u32,
    /// Clusters in the raster candidate items.
    pub candidate_clusters: u32,
    /// Hierarchy nodes the passes visited.
    pub nodes: u32,
    /// Nodes and candidate items past their capacity, and nodes a hierarchy deeper than the
    /// passes left. The traversal queues and the candidate cut hold what the scene's copies
    /// can ask of them, so they drop only where that is more than the scene's detail is
    /// estimated to ask, in the frames before they have grown to what the frames want, and
    /// while device memory has no room for them.
    pub nodes_dropped: u32,
    /// Candidate items past their capacity, dropped as [`Self::nodes_dropped`] are.
    pub candidates_dropped: u32,
    /// Copies whose ray-tracing cut the traversal gathered.
    pub rt_gathered: u32,
    /// Of [`Self::rt_gathered`], those whose cut equals a cached cut.
    pub rt_cached: u32,
    /// Of [`Self::rt_gathered`], those sharing a BLAS another copy built.
    pub rt_shared: u32,
    /// Of the gathering copies, those tracing a cached cut because they are past the cuts nearest a
    /// focus that fit the tables of the frame's built cuts.
    pub rt_fallback: u32,
    /// Of the gathering copies, those tracing a cached cut because their scene's traversal
    /// dropped nodes that frame.
    pub rt_lost: u32,
    /// Of the gathering copies, those tracing a cached cut because theirs holds no cluster.
    pub rt_empty: u32,
    /// Cluster BLAS built this frame.
    pub rt_built: u32,
    /// The CLAS the BLAS built this frame reference.
    pub rt_built_clas: u32,
    /// The CLAS builds every cut the gathers would build takes, the admitted and the
    /// others, at most [`u32::MAX`].
    pub rt_wanted_clas: u32,
    /// As [`Self::rt_wanted_clas`], of BLAS builds; a cut that builds by part counts a BLAS
    /// per part.
    pub rt_wanted_blas: u32,
    /// The CLAS builds the tables of the built cuts hold, as the frame was recorded.
    pub rt_clas_capacity: u32,
    /// The BLAS builds the tables of the built cuts hold.
    pub rt_blas_capacity: u32,
    /// The device memory the tables of the built cuts and their arenas take, as the frame was
    /// recorded.
    pub rt_table_bytes: u64,
    /// Blocks of instance slots that take room in the tables of the awake blocks: those the
    /// frame's kernels walked and those of hidden copies on pages near by. A block sleeps while
    /// each of its slots is empty or holds a copy its page's aggregate stands in for. The slots
    /// walked alone in sleeping blocks, such as the aggregates', count as one block per 64.
    pub awake_blocks: u32,
    /// The blocks that would have taken room with enough for all.
    /// While it is the larger, some pages show their aggregate in place of their copies until the
    /// tables have grown.
    pub awake_blocks_asked: u32,
    /// Distant copies tracing their model's merged cut.
    pub rt_merged: u32,
    /// Pages, node pages and finer cuts requested.
    pub page_requests: u32,
    /// Of those requests, the ones past [`crate::Budgets::traversal_requests`] in a scene,
    /// of the smallest errors, which the loading side does not see that frame.
    pub requests_lost: u32,
    /// Group spheres tested against the views' last renders: those whose error lay between a
    /// cut's visible and hidden thresholds ([`crate::RendererDesc::culled_error_scale`]).
    pub hidden_tests: u32,
    /// Leaves that a hidden sphere's threshold kept out
    /// of a cut or decided in one.
    pub hidden_leaves: u32,
    /// The clusters of entered leaves that a hidden sphere's threshold decided.
    pub hidden_clusters: u32,
}

impl CutStats {
    fn add(&mut self, c: &[u32], ran: &RtSizes, bytes: u64) {
        self.candidate_items += c[CUT_CANDIDATES];
        self.candidate_clusters += c[CUT_CANDIDATE_CLUSTERS];
        self.nodes += c[CUT_NODES];
        self.nodes_dropped += c[CUT_NODES_DROPPED];
        self.candidates_dropped += c[CUT_CANDIDATES_DROPPED];
        self.rt_gathered += c[CUT_TRAVERSED];
        self.rt_cached += c[CUT_CACHED];
        self.rt_shared += c[CUT_SHARED];
        self.rt_fallback += c[CUT_FALLBACK];
        self.rt_lost += c[CUT_LOST];
        self.rt_empty += c[CUT_EMPTY];
        self.rt_built += c[CUT_BUILDS as usize];
        self.rt_built_clas += c[CUT_CLAS];
        self.rt_wanted_clas = self.rt_wanted_clas.saturating_add(c[CUT_CLAS_WANTED]);
        self.rt_wanted_blas = self.rt_wanted_blas.saturating_add(c[CUT_JOBS_WANTED]);
        self.rt_clas_capacity += ran.clas;
        self.rt_blas_capacity += ran.jobs;
        self.rt_table_bytes += bytes;
        self.rt_merged += c[CUT_MERGED];
        self.awake_blocks += c[CUT_BLOCKS];
        self.awake_blocks_asked += c[CUT_BLOCKS_ASKED];
        self.page_requests += c[CUT_REQUESTS];
        self.hidden_tests += c[CUT_HIDDEN_TESTS];
        self.hidden_leaves += c[CUT_HIDDEN_LEAVES];
        self.hidden_clusters += c[CUT_HIDDEN_RULES];
    }
}

/// What the traversals of a frame report by mesh page table entry: a bit per entry whose
/// node page, streamed mesh page or finer cut they read, and the entries they wanted with the
/// projected error in pixels each would refine.
#[derive(Debug, Default)]
pub(crate) struct PageFeedback {
    pub(crate) touched: Vec<u32>,
    pub(crate) wanted: Vec<(u32, f32)>,
}

pub(crate) struct CutPipelines {
    clear: PipelineId,
    init: PipelineId,
    list_args: PipelineId,
    raster_init: PipelineId,
    element_args: PipelineId,
    raster_elements: PipelineId,
    args: PipelineId,
    traverse: PipelineId,
    finish: PipelineId,
    assign: PipelineId,
    insert: PipelineId,
    rank: PipelineId,
    merging: Option<(PipelineId, PipelineId)>,
    own: PipelineId,
    select: PipelineId,
    refine: PipelineId,
    admit: PipelineId,
    link: PipelineId,
    fill_roots: PipelineId,
    split: PipelineId,
    place_lists: PipelineId,
    prepare: PipelineId,
    gather: PipelineId,
    sort: SortKernels,
    list_clas: PipelineId,
    jobs: PipelineId,
    count: PipelineId,
    feedback_select: PipelineId,
    write: PipelineId,
}

impl CutPipelines {
    pub(crate) fn new(
        device: &Device,
        kernels: &KernelSet,
        p: &mut Pipelines,
        sort: SortKernels,
        merge_resident: bool,
    ) -> Result<Self> {
        let bytes = u32::from(merge_resident).to_le_bytes();
        let mut c = |m, entry| {
            let spec = match entry {
                "clear" | "fill_roots" | "own" => SpecData {
                    entries: &[SpecEntry {
                        constant_id: 113,
                        offset: 0,
                        size: 4,
                    }],
                    bytes: &bytes,
                },
                _ => SpecData::default(),
            };
            p.create(device, kernels, m, entry, spec)
        };
        let (t, f) = (&traverse::MODULE, &feedback::MODULE);
        Ok(Self {
            clear: c(t, "clear")?,
            init: c(t, "init")?,
            list_args: c(t, "list_args")?,
            raster_init: c(t, "raster_init")?,
            element_args: c(t, "element_args")?,
            raster_elements: c(t, "raster_elements")?,
            args: c(t, "args")?,
            traverse: c(t, "traverse")?,
            finish: c(t, "finish")?,
            assign: c(t, "assign")?,
            insert: c(t, "insert")?,
            rank: c(t, "rank")?,
            merging: if merge_resident {
                Some((c(t, "measure")?, c(t, "resident_groups")?))
            } else {
                None
            },
            own: c(t, "own")?,
            select: c(t, "select")?,
            refine: c(t, "refine")?,
            admit: c(t, "admit")?,
            link: c(t, "link")?,
            fill_roots: c(t, "fill_roots")?,
            split: c(t, "split")?,
            place_lists: c(t, "place_lists")?,
            prepare: c(t, "prepare")?,
            gather: c(t, "gather")?,
            sort,
            list_clas: c(t, "list_clas")?,
            jobs: c(t, "jobs")?,
            count: c(f, "count")?,
            feedback_select: c(f, "select")?,
            write: c(f, "write")?,
        })
    }
}

/// Capacities of a scene's cut tables.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CutSizes {
    /// The bytes the tables of the built cuts and their arenas grow to at most, past what
    /// their floors take.
    pub(crate) rt_bytes: u64,
    /// Entries of the model table, which the merged cuts follow as it grows.
    pub(crate) models: u32,
    pub(crate) merge_resident: bool,
    /// Entries of the mesh page table, by which the feedback reports and which it follows as
    /// the table grows.
    pub(crate) entries: u32,
    /// Wanted entries the feedback keeps.
    pub(crate) requests: u32,
}

impl CutSizes {
    /// Words of the feedback's bitmaps.
    fn feedback_words(&self) -> u32 {
        self.entries.div_ceil(32)
    }

    /// Words a frame whose bitmaps took `words` reads back: counters, touched entries, then
    /// kept requests.
    fn readback_words(&self, words: u32) -> usize {
        COUNTERS + words as usize + 2 * self.requests as usize
    }
}

/// What the feedback keeps per entry of the mesh page table.
struct EntryBits {
    touched: Allocation<u32>,
    wanted: Allocation<u32>,
    /// Zero between frames: every frame clears the errors it set.
    errors: Allocation<u32>,
}

impl EntryBits {
    /// Bitmaps of `words` words and an error per bit.
    fn new(device: &Device, words: u32) -> Result<Self> {
        let dl = MemoryKind::DeviceLocal;
        let n = u64::from(words.max(1));
        Ok(Self {
            touched: device.gpu_malloc(dl, n, "touched page entries")?,
            wanted: device.gpu_malloc(dl, n, "wanted page entries")?,
            errors: device.gpu_malloc(dl, 32 * n, "wanted page errors")?,
        })
    }

    /// `gpu` naming these bitmaps of `words` words.
    fn name(&self, gpu: CutGpu, words: u32) -> CutGpu {
        CutGpu {
            touched: self.touched.gpu(),
            wanted: self.wanted.gpu(),
            wanted_errors: self.errors.gpu(),
            feedback_words: words,
            ..gpu
        }
    }
}

/// The readback of a frame whose bitmaps took `words` words.
fn readback(device: &Device, sizes: &CutSizes, words: u32) -> Result<Allocation<u32>> {
    Ok(device.gpu_malloc(
        MemoryKind::Readback,
        sizes.readback_words(words) as u64,
        "cut readback",
    )?)
}

/// The most of each built-cut table the kernels can name: CLAS and builds are indexed in 32
/// bits, and the table of equal cuts takes a power of two of twice the slots asking.
const RT_CLAS_LIMIT: u32 = u32::MAX;
const RT_BLAS_LIMIT: u32 = u32::MAX;
const RT_KEYS_LIMIT: u32 = 1 << 30;

/// Entries of the table of equal cuts that take `keys` slots: every slot finds one while at
/// most half are taken.
fn key_entries(keys: u32) -> u32 {
    (2 * keys.max(1)).next_power_of_two()
}

/// What the tables of the built cuts hold: CLAS, BLAS builds and entries of the table of
/// equal cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RtSizes {
    clas: u32,
    jobs: u32,
    keys: u32,
}

impl RtSizes {
    /// What tables at the floors `f` hold.
    fn of(f: &Floors) -> Self {
        Self {
            clas: f.rt_clas,
            jobs: f.rt_blas,
            keys: key_entries(f.rt_keys),
        }
    }

    /// Whether a frame can build a cut into them.
    fn builds(&self) -> bool {
        self.clas > 0 && self.jobs > 0
    }

    /// The merges that sort the CLAS of the built cuts. Plain structures take their clusters in
    /// the order of their ids, whatever the list's.
    fn merges(&self, device: &Device) -> u32 {
        if device.caps().kernels.cluster_structures {
            order::merges(self.clas)
        } else {
            0
        }
    }

    /// The frame's build. The admission keeps every cut within the CLAS, so one BLAS may take
    /// them all.
    fn blas_desc(&self) -> RtasOpDesc {
        RtasOpDesc {
            op: RtasOp::BuildClusterBlas,
            mode: RtasMode::Implicit,
            flags: RtasFlags::FAST_TRACE | RtasFlags::TRANSIENT,
            vertex_format: ClusterVertexFormat::F32x3,
            limits: RtasLimits::Blas(BlasLimits {
                max_args: self.jobs,
                max_clas_per_blas: self.clas,
                max_total_clas: self.clas,
            }),
        }
    }

    /// Bytes the budget holds: of the tables of the built cuts, and with `traced` of the two
    /// arenas and the scratch. The table of equal cuts, like the slots' records, takes a few
    /// words per copy that asks it, and stays out.
    fn budgeted(&self, device: &Device, traced: bool) -> u64 {
        let (clas, jobs) = (u64::from(self.clas), u64::from(self.jobs));
        let per_job = size_of::<BlasJob>() as u64
            + 8
            + 4
            + u64::from(device.rtas_args_stride(RtasOp::BuildClusterBlas))
            + size_of::<PartListGpu>() as u64;
        let lists = 2 + u64::from(self.merges(device) > 0);
        let tables = (size_of::<[u32; 3]>() as u64 * lists + 8) * clas + per_job * jobs;
        if !traced || !self.builds() {
            return tables;
        }
        let sizes = device.rtas_sizes(&self.blas_desc());
        tables + 2 * sizes.result_max.max(256) + sizes.scratch.max(256)
    }

    /// Bytes of all of it.
    fn bytes(&self, device: &Device, traced: bool) -> u64 {
        self.budgeted(device, traced) + u64::from(self.keys) * size_of::<CutKey>() as u64
    }

    /// `self` with the largest CLAS and builds from `held` toward it that the budget holds:
    /// lists that shrink take their new size, lists that grow the same share of their growth.
    fn within(&self, held: Self, budget: u64, device: &Device, traced: bool) -> Self {
        let toward = |t: f64| {
            let step = |h: u32, w: u32| {
                if w <= h {
                    w
                } else {
                    h + (f64::from(w - h) * t) as u32
                }
            };
            Self {
                clas: step(held.clas, self.clas),
                jobs: step(held.jobs, self.jobs),
                keys: self.keys,
            }
        };
        if self.budgeted(device, traced) <= budget {
            return *self;
        }
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if toward(mid).budgeted(device, traced) <= budget {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        toward(lo)
    }
}

/// The tables of the cuts a frame builds, and the arenas their BLAS build into.
struct RtTables {
    sizes: RtSizes,
    bytes: u64,
    entries: Allocation<[u32; 3]>,
    clas: Allocation<u64>,
    order: Allocation<[u32; 3]>,
    /// What the merges go to, for tables that take any.
    merged: Option<Allocation<[u32; 3]>>,
    merges: u32,
    jobs: Allocation<BlasJob>,
    job_blas: Allocation<u64>,
    job_sizes: Allocation<u32>,
    records: Allocation<u8>,
    part_lists: Allocation<PartListGpu>,
    keys: Allocation<CutKey>,
    /// Two arenas, made on devices that build cluster BLAS for tables that can hold a cut: a
    /// frame builds into one while the PTLAS may still reference the other.
    arenas: Option<([Allocation<u8>; 2], Allocation<u8>)>,
}

impl RtTables {
    fn new(device: &Device, sizes: RtSizes, traced: bool) -> Result<Self> {
        let normal = MemoryPriority::Normal;
        let n = |c: u32| u64::from(c.max(1));
        let (clas, jobs) = (n(sizes.clas), n(sizes.jobs));
        let arenas = if traced && sizes.builds() {
            let rtas = device.rtas_sizes(&sizes.blas_desc());
            let arena = || {
                scene_malloc(
                    device,
                    MemoryPriority::High,
                    rtas.result_max.max(256),
                    "cut BLAS",
                )
            };
            let scratch = scene_malloc(device, normal, rtas.scratch.max(256), "cut BLAS scratch")?;
            Some(([arena()?, arena()?], scratch))
        } else {
            None
        };
        Ok(Self {
            sizes,
            bytes: sizes.bytes(device, traced),
            entries: scene_malloc(device, normal, clas, "built cut clusters")?,
            clas: scene_malloc(device, normal, clas, "cut CLAS addresses")?,
            order: scene_malloc(device, normal, clas, "cut CLAS order")?,
            merged: (sizes.merges(device) > 0)
                .then(|| scene_malloc(device, normal, clas, "merged cut CLAS order"))
                .transpose()?,
            merges: sizes.merges(device),
            jobs: scene_malloc(device, normal, jobs, "cut BLAS jobs")?,
            job_blas: scene_malloc(device, normal, jobs, "cut BLAS addresses")?,
            job_sizes: scene_malloc(device, normal, jobs, "cut BLAS sizes")?,
            records: scene_malloc(
                device,
                normal,
                u64::from(device.rtas_args_stride(RtasOp::BuildClusterBlas)) * jobs,
                "cut BLAS records",
            )?,
            part_lists: scene_malloc(device, normal, jobs, "cut part lists")?,
            keys: scene_malloc(device, normal, u64::from(sizes.keys), "cut keys")?,
            arenas,
        })
    }

    /// `CutGpu.order`.
    fn order(&self) -> [GpuPtr<[u32; 3]>; 2] {
        [&self.order, self.merged.as_ref().unwrap_or(&self.order)].map(Allocation::gpu)
    }

    /// `gpu` naming these tables.
    fn name(&self, gpu: CutGpu) -> CutGpu {
        CutGpu {
            entries: self.entries.gpu(),
            clas: self.clas.gpu(),
            order: self.order(),
            jobs: self.jobs.gpu(),
            job_blas: self.job_blas.gpu(),
            keys: self.keys.gpu(),
            records: self.records.gpu(),
            part_lists: self.part_lists.gpu(),
            clas_capacity: self.sizes.clas,
            job_capacity: self.sizes.jobs,
            key_mask: self.sizes.keys - 1,
            ..gpu
        }
    }
}

/// What every frame writes of the instance slots of the scene's awake blocks before it reads it.
struct SlotTables {
    /// `CutGpu.slots`.
    cuts: Column<SlotCutGpu>,
    /// `CutGpu.listed`.
    listed: Column<u32>,
    /// `PtlasRoot.pending`, where the device traces.
    pending: Option<Column<PendingGpu>>,
}

impl SlotTables {
    fn new(device: &Device, blocks: u32, traced: bool) -> Result<Self> {
        let normal = MemoryPriority::Normal;
        let mut tables = Self {
            cuts: Column::new(device, normal, "slot cuts", false)?,
            listed: Column::new(device, normal, "listed slots", false)?,
            pending: traced
                .then(|| Column::new(device, normal, "PTLAS pending", false))
                .transpose()?,
        };
        tables.grow(device, blocks)?;
        Ok(tables)
    }

    /// Gives them room for `blocks` blocks, no fewer than they hold. Fails without device memory,
    /// changing nothing.
    fn grow(&mut self, device: &Device, blocks: u32) -> Result<()> {
        let slots = blocks * SLOT_BLOCK;
        let cuts = self.cuts.room(device, slots)?;
        let listed = self.listed.room(device, slots)?;
        let pending = (self.pending.as_ref())
            .map(|p| p.room(device, slots))
            .transpose()?;
        self.cuts.grow_with(device, cuts, slots, &mut []);
        self.listed.grow_with(device, listed, slots, &mut []);
        if let (Some(p), Some(room)) = (&self.pending, pending) {
            p.grow_with(device, room, slots, &mut []);
        }
        Ok(())
    }

    /// The blocks they have room for.
    fn blocks(&self) -> u32 {
        self.cuts.capacity() / SLOT_BLOCK
    }
}

/// The merged cuts of `models` models, which every frame's traversal clears before it writes.
fn merged_cuts(device: &Device, models: u32, resident: bool) -> Result<Allocation<u32>> {
    Ok(device.gpu_malloc(
        MemoryKind::DeviceLocal,
        u64::from(models.max(1))
            * if resident {
                1 + size_of::<ResidentCut>() as u64 / 4
            } else {
                1
            },
        "merged cuts",
    )?)
}

/// The record of the cut tables `gpu` names.
fn cut_record(device: &Device, gpu: CutGpu) -> Result<Allocation<CutGpu>> {
    let mut record = device.gpu_malloc::<CutGpu>(MemoryKind::Upload, 1, "cut tables")?;
    record.as_mut_slice().expect("upload is mapped")[0] = gpu;
    Ok(record)
}

/// The two queues of a walk, of `capacity` items each.
fn node_queues(device: &Device, capacity: u32) -> Result<Allocation<NodeItem>> {
    let n = 2 * u64::from(capacity.max(1));
    Ok(device.gpu_malloc(MemoryKind::DeviceLocal, n, "traversal queues")?)
}

/// A list the kernels write and the size it takes; without memory until [`Self::fit`].
struct List<T: 'static> {
    memory: Option<Allocation<T>>,
    capacity: Capacity,
}

impl<T: 'static> List<T> {
    fn new() -> Self {
        Self {
            memory: None,
            capacity: Capacity::new(u32::MAX),
        }
    }

    /// Takes the size the frames want, `floor` at least, of which `make` gives the memory, before
    /// `frame` records anything that reads the list ([`Capacity::refit`]).
    fn fit(
        &mut self,
        frame: u64,
        period: u64,
        floor: u32,
        make: impl FnOnce(u32) -> Result<Allocation<T>>,
    ) -> Result<()> {
        self.capacity.floor(floor);
        if let Some(memory) = self.capacity.refit(frame, period, make)? {
            self.memory = Some(memory);
        }
        Ok(())
    }

    /// Gives its memory back and keeps its size for the next [`Self::fit`].
    fn release(&mut self) {
        self.memory = None;
        self.capacity.release();
    }

    /// Its memory, null without any, and the entries it holds.
    fn gpu(&self) -> (GpuPtr<T>, u32) {
        let memory = self.memory.as_ref().map_or(GpuPtr::NULL, Allocation::gpu);
        (memory, self.capacity.held())
    }
}

/// What the walk of the raster candidates takes: the candidate cut it writes and its queues.
struct RasterCut {
    candidates: List<ClusterWork>,
    queues: List<NodeItem>,
    /// The last frame a view drew the scene; 0 for none.
    drawn: u64,
}

impl RasterCut {
    fn new() -> Self {
        Self {
            candidates: List::new(),
            queues: List::new(),
            drawn: 0,
        }
    }
}

/// Orders the kernels recorded before `list`'s next ones.
fn step(list: &mut CommandList<'_>) {
    list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
}

/// Records `size`, which writes `grid`, then `kernel` over it.
fn sized(
    list: &mut CommandList<'_>,
    p: &Pipelines,
    [size, kernel]: [PipelineId; 2],
    root: GpuPtr<TraverseRoot>,
    grid: GpuPtr<u32>,
) {
    list.dispatch(p.get(size), root, [1, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
    list.dispatch_indirect(p.get(kernel), root, grid.cast::<DispatchArgs>());
    step(list);
}

/// One scene's cut tables, made at its first update.
pub(crate) struct Cuts {
    sizes: CutSizes,
    /// What the kernels read, in `record`.
    gpu: CutGpu,
    record: Allocation<CutGpu>,
    /// The queues of the ray-tracing cuts' walk.
    queues: List<NodeItem>,
    raster: RasterCut,
    /// What the lists and the tables of the built cuts hold at least.
    floors: Floors,
    rt: RtTables,
    clas: Capacity,
    jobs: Capacity,
    keys: Capacity,
    /// The frames from which a growth of `rt` past its budget and one that found no memory
    /// may be tried again, and whether the CLAS `rt` holds fall short of what the frames want.
    rt_retry: u64,
    rt_memory_retry: u64,
    clas_short: bool,
    traced: bool,
    /// Per model, the merged cut its copies trace this frame.
    model_cut: Allocation<u32>,
    slot_tables: SlotTables,
    _blocks: Vec<Allocation<u8>>,
    counters: GpuPtr<u32>,
    args: GpuPtr<u32>,
    entry_bits: EntryBits,
    /// The errors of `entry_bits` hold what their memory held, or what a frame wrote and
    /// recorded no feedback to read: the next frame clears them all.
    errors_unset: bool,
    feedback: GpuPtr<FeedbackGpu>,
    /// Per frame in flight: counters, touched entries, then kept requests, as the frame that
    /// used the slot last sized them.
    readback: Vec<Allocation<u32>>,
    /// The frame that used each slot of `readback` last.
    written: SlotFrames,
    /// The arena of `RtTables::arenas` the next frame builds in, so that the frame before still
    /// traces the other.
    arena: usize,
    /// The scale of the gathered cuts' threshold over the configured one, which the memory
    /// scale serves first, and what each frame in flight ran with.
    gather: Detail,
    ran: Vec<Ran>,
}

/// What a frame's traversal ran with.
#[derive(Clone, Copy)]
struct Ran {
    /// The scale of the gathered cuts' threshold, and the part of it past the memory scale.
    scale: f32,
    rt_scale: f32,
    /// What the tables of the built cuts held, and their bytes.
    sizes: RtSizes,
    bytes: u64,
    /// Words of the feedback's bitmaps.
    words: u32,
    /// Whether a view drew the scene.
    drawn: bool,
    /// The root of the kernels that record the frame's feedback.
    feedback: GpuPtr<FeedbackRoot>,
}

/// What one frame's traversal of a scene reads.
pub(crate) struct CutInputs {
    pub(crate) scene: GpuPtr<SceneRoot>,
    /// The grid over the scene's awake blocks of slots.
    pub(crate) awake: GpuPtr<DispatchArgs>,
    /// The thresholds, each with `visible_scale` in it.
    pub(crate) raster_pixels: f32,
    pub(crate) rt_pixels: f32,
    /// The part of the mesh page pool's detail scale visible geometry takes.
    pub(crate) visible_scale: f32,
    /// The thresholds' scale over a group sphere no view saw, and for ray tracing over a copy
    /// no view drew.
    pub(crate) culled_scale: f32,
    /// The views' last renders of the scene, which the hidden test reads.
    pub(crate) views: GpuPtr<SeenView>,
    pub(crate) view_count: u32,
    pub(crate) merge_pixels: f32,
    pub(crate) slots: u32,
    /// Passes of the traversal: the deepest resident hierarchy's levels.
    pub(crate) passes: u32,
    /// A copy of an edit may gather one BLAS per animated part.
    pub(crate) parted_edits: bool,
    /// A mesh may place elements.
    pub(crate) elements: bool,
    pub(crate) frame: u64,
}

impl Cuts {
    /// The cut tables of a scene, their work lists at `floors`.
    pub(crate) fn new(device: &Device, sizes: CutSizes, fif: u32, floors: Floors) -> Result<Self> {
        let mut blocks = Vec::new();
        let mut block = |bytes: u64, name: &str| -> Result<GpuPtr<u8>> {
            let a = scene_malloc::<u8>(device, MemoryPriority::Normal, bytes.max(16), name)?;
            let gpu = a.gpu();
            blocks.push(a);
            Ok(gpu)
        };
        let held = |limit: u32, floor: u32| {
            let mut c = Capacity::new(limit);
            c.floor(floor);
            c.set(c.wanted());
            c
        };
        let mut queues = List::new();
        queues.fit(0, 0, floors.rt_queue, |n| node_queues(device, n))?;
        let traced = device.caps().cluster.max_partitions > 0;
        let slot_tables = SlotTables::new(device, 0, traced)?;
        let clas = held(RT_CLAS_LIMIT, floors.rt_clas);
        let jobs = held(RT_BLAS_LIMIT, floors.rt_blas);
        let mut keys = Capacity::new(RT_KEYS_LIMIT);
        keys.floor(floors.rt_keys);
        let rt_sizes = RtSizes {
            clas: clas.held(),
            jobs: jobs.held(),
            keys: key_entries(keys.wanted()),
        };
        let rt = RtTables::new(device, rt_sizes, traced)?;
        // The table of equal cuts holds an entry at least.
        keys.set(rt.sizes.keys / 2);
        let model_cut = merged_cuts(device, sizes.models, sizes.merge_resident)?;
        let counters = block(4 * COUNTERS as u64, "cut counters")?.cast();
        let args = block(4 * ARGS_TOTAL, "cut args")?.cast();
        let words = sizes.feedback_words();
        let entry_bits = EntryBits::new(device, words)?;
        let histogram = block(4 * u64::from(FEEDBACK_BUCKETS), "wanted page buckets")?.cast();
        let admit = block(4 * u64::from(ADMIT_WORDS), "cut admission buckets")?.cast();
        let feedback = block(
            u64::from(sizes.requests) * size_of::<FeedbackGpu>() as u64,
            "page requests",
        )?
        .cast();
        let gpu = CutGpu {
            slots: slot_tables.cuts.gpu(),
            listed: slot_tables.listed.gpu(),
            entries: GpuPtr::NULL,
            clas: GpuPtr::NULL,
            order: [GpuPtr::NULL; 2],
            jobs: GpuPtr::NULL,
            job_blas: GpuPtr::NULL,
            keys: GpuPtr::NULL,
            model_cut: model_cut.gpu(),
            resident: if sizes.merge_resident {
                model_cut.gpu().offset(u64::from(sizes.models)).cast()
            } else {
                GpuPtr::NULL
            },
            counters,
            args,
            records: GpuPtr::NULL,
            part_lists: GpuPtr::NULL,
            touched: GpuPtr::NULL,
            wanted: GpuPtr::NULL,
            wanted_errors: GpuPtr::NULL,
            histogram,
            feedback,
            admit,
            clas_capacity: 0,
            job_capacity: 0,
            key_mask: 0,
            feedback_capacity: sizes.requests,
            feedback_words: 0,
            _pad: 0,
        };
        let gpu = rt.name(entry_bits.name(gpu, words));
        let ran = Ran {
            scale: 1.0,
            rt_scale: 1.0,
            sizes: rt.sizes,
            bytes: rt.bytes,
            words,
            drawn: false,
            feedback: GpuPtr::NULL,
        };
        let readback = (0..fif)
            .map(|_| readback(device, &sizes, words))
            .collect::<Result<_>>()?;
        Ok(Self {
            sizes,
            gpu,
            record: cut_record(device, gpu)?,
            queues,
            raster: RasterCut::new(),
            floors,
            clas,
            jobs,
            keys,
            rt,
            rt_retry: 0,
            rt_memory_retry: 0,
            clas_short: false,
            traced,
            model_cut,
            slot_tables,
            _blocks: blocks,
            counters,
            args,
            entry_bits,
            errors_unset: true,
            feedback,
            readback,
            written: SlotFrames::new(fif),
            arena: 0,
            gather: Detail::new(),
            ran: vec![ran; fif as usize],
        })
    }

    /// The record of the cut tables, for the frame that reads them next.
    pub(crate) fn gpu(&self) -> GpuPtr<CutGpu> {
        self.record.gpu()
    }

    /// Reads `frame`, which has completed: adds its traversal figures to `stats` and what it
    /// read and wanted to `out`, takes what it wanted of the queues, the candidate cut and the
    /// tables of the built cuts, and returns the scale its gathered cuts ran at past its memory
    /// scale. None when it traversed nothing here.
    pub(crate) fn read(
        &mut self,
        frame: u64,
        stats: &mut CutStats,
        out: &mut PageFeedback,
    ) -> Option<f32> {
        let slot = self.written.get(frame)?;
        self.figures(slot, stats);
        self.feedback(slot, out);
        self.observe(slot);
        Some(self.ran[slot].rt_scale)
    }

    /// Takes what the frame that used readback slot `slot` wanted of the queues, the
    /// candidate cut and the tables of the built cuts.
    fn observe(&mut self, slot: usize) {
        let data = self.readback(slot);
        let (queue, raster_queue) = (data[CUT_QUEUE_PEAK], data[CUT_RASTER_QUEUE_PEAK]);
        let candidates = data[CUT_CANDIDATES];
        let sheddable = data[CUT_SHEDDABLE] != 0;
        let (clas, jobs, keys) = (data[CUT_CLAS_WANTED], data[CUT_JOBS_WANTED], data[CUT_KEYS]);
        self.queues.capacity.observe(queue);
        // A frame no view drew the scene in says nothing of what one that draws it wants.
        if self.ran[slot].drawn {
            self.raster.queues.capacity.observe(raster_queue);
            self.raster.candidates.capacity.observe(candidates);
        }
        self.keys.observe(keys);
        // A frame whose table of equal cuts took no cut shared none, so its builds say
        // nothing of what a frame that shares wants.
        if 2 * u64::from(keys) > u64::from(self.ran[slot].sizes.keys) {
            return;
        }
        self.clas.observe(clas);
        self.jobs.observe(jobs);
        // The cuts coarsen only against CLAS the tables cannot grow to hold; tables that can
        // grow let the scale relax.
        let capacity = if self.clas_short {
            u64::from(self.clas.held())
        } else {
            u64::MAX
        };
        self.gather.step(Sample {
            scale: self.ran[slot].scale,
            demand: u64::from(clas),
            capacity,
            sheddable,
            whole: false,
        });
    }

    /// The scale the gathered cuts of `frame` ran at past its memory scale, while its slot holds
    /// it; None when it traversed nothing here.
    pub(crate) fn rt_scale(&self, frame: u64) -> Option<f32> {
        Some(self.ran[self.written.get(frame)?].rt_scale)
    }

    /// Gives the merged cuts an entry for each of `models` entries of the model table, before
    /// the frame records anything that reads them.
    pub(crate) fn follow_models(&mut self, device: &Device, models: u32) -> Result<()> {
        if models <= self.sizes.models {
            return Ok(());
        }
        let model_cut = merged_cuts(device, models, self.sizes.merge_resident)?;
        let table = model_cut.gpu();
        let gpu = CutGpu {
            model_cut: table,
            resident: if self.sizes.merge_resident {
                table.offset(u64::from(models)).cast()
            } else {
                GpuPtr::NULL
            },
            ..self.gpu
        };
        self.record = cut_record(device, gpu)?;
        self.gpu = gpu;
        self.model_cut = model_cut;
        self.sizes.models = models;
        Ok(())
    }

    /// The awake blocks the tables of their slots have room for.
    pub(crate) fn blocks(&self) -> u32 {
        self.slot_tables.blocks()
    }

    /// `PtlasRoot.pending`.
    pub(crate) fn pending(&self) -> GpuPtr<PendingGpu> {
        (self.slot_tables.pending.as_ref()).map_or(GpuPtr::NULL, Column::gpu)
    }

    /// Gives the tables of the awake blocks' slots room for `blocks` blocks, before the frame
    /// records anything that reads them. Fails without device memory, changing nothing.
    pub(crate) fn fit_blocks(&mut self, device: &Device, blocks: u32) -> Result<()> {
        let mut record = cut_record(device, self.gpu)?;
        if blocks < self.slot_tables.blocks() {
            self.slot_tables = SlotTables::new(device, blocks, self.traced)?;
        } else {
            self.slot_tables.grow(device, blocks)?;
        }
        self.gpu.slots = self.slot_tables.cuts.gpu();
        self.gpu.listed = self.slot_tables.listed.gpu();
        record.as_mut_slice().expect("upload is mapped")[0] = self.gpu;
        self.record = record;
        Ok(())
    }

    /// Brings up the tables of the awake blocks' slots: see [`Column::land`].
    pub(crate) fn land(&self, to: &mut Landing<'_>) -> Result<()> {
        let t = &self.slot_tables;
        t.cuts.land(to)?;
        t.listed.land(to)?;
        t.pending.as_ref().map_or(Ok(()), |p| p.land(to))
    }

    /// The awake blocks of `frame`, which has completed; None when it traversed nothing here.
    pub(crate) fn awake(&self, frame: u64) -> Option<Woken> {
        let data = self.readback(self.written.get(frame)?);
        Some(Woken {
            awake: data[CUT_BLOCKS],
            asked: data[CUT_BLOCKS_ASKED],
            end: data[CUT_BLOCKS_END],
        })
    }

    /// Gives the feedback a bit and an error for each of `entries` entries of the mesh page
    /// table, before the frame records anything that reads them. Fails without device memory,
    /// changing nothing.
    pub(crate) fn follow_entries(&mut self, device: &Device, entries: u32) -> Result<()> {
        if entries <= self.sizes.entries {
            return Ok(());
        }
        let words = entries.div_ceil(32);
        let entry_bits = EntryBits::new(device, words)?;
        let gpu = entry_bits.name(self.gpu, words);
        self.record = cut_record(device, gpu)?;
        self.gpu = gpu;
        self.entry_bits = entry_bits;
        self.errors_unset = true;
        self.sizes.entries = entries;
        Ok(())
    }

    /// Resizes the ray-tracing cuts' queues and the tables of the built cuts to `floors` and to
    /// what the completed frames wanted past them, before `frame` records anything that reads them;
    /// the frames before keep the old ones, whose memory is freed after the work submitted so far,
    /// as is that of a raster cut no view has drawn for a long run of frames. The built cuts'
    /// tables take their floors and, past them, what fits their budget. Without device memory for
    /// new ones the old ones stay, the error is returned, and no resize of them is tried before
    /// `period` frames have passed; nor of the built cuts' tables after their budget held them
    /// back, unless their floors have risen past what they hold since, which the budget does not
    /// hold back.
    pub(crate) fn fit(
        &mut self,
        device: &Device,
        frame: u64,
        period: u64,
        floors: Floors,
    ) -> Result<()> {
        if floors != self.floors {
            self.floors = floors;
            self.clas.floor(floors.rt_clas);
            self.jobs.floor(floors.rt_blas);
            self.keys.floor(floors.rt_keys);
            let held = self.rt.sizes;
            if floors.rt_clas > held.clas || floors.rt_blas > held.jobs {
                self.rt_retry = 0;
            }
        }
        if frame > self.raster.drawn + u64::from(SHRINK_FRAMES) {
            self.raster.candidates.release();
            self.raster.queues.release();
        }
        let make = |n| node_queues(device, n);
        let queues = self.queues.fit(frame, period, floors.rt_queue, make);
        let tables = self.fit_rt(device, frame, period);
        queues.and(tables)
    }

    /// Gives the built cuts the tables the frames want, or what of them fits the budget.
    fn fit_rt(&mut self, device: &Device, frame: u64, period: u64) -> Result<()> {
        let held = self.rt.sizes;
        let wanted = RtSizes {
            clas: self.clas.wanted(),
            jobs: self.jobs.wanted(),
            keys: key_entries(self.keys.wanted()),
        };
        if wanted == held || frame < self.rt_retry.max(self.rt_memory_retry) {
            return Ok(());
        }
        // The floors take what they take; the budget holds what the tables grow by past them.
        let floor = RtSizes::of(&self.floors);
        let base = RtSizes {
            clas: held.clas.max(floor.clas),
            jobs: held.jobs.max(floor.jobs),
            keys: wanted.keys,
        };
        let budget = self.sizes.rt_bytes.max(base.budgeted(device, self.traced));
        let fit = wanted.within(base, budget, device, self.traced);
        if fit != wanted {
            self.rt_retry = frame + period;
        }
        self.clas_short = fit.clas < wanted.clas;
        if fit == held {
            return Ok(());
        }
        let rt = RtTables::new(device, fit, self.traced).inspect_err(|e| {
            if e.is_out_of_memory() {
                self.rt_memory_retry = frame + period;
                self.clas_short = held.clas < wanted.clas;
            }
        })?;
        let gpu = rt.name(self.gpu);
        self.record = cut_record(device, gpu)?;
        self.gpu = gpu;
        self.clas.set(rt.sizes.clas);
        self.jobs.set(rt.sizes.jobs);
        self.keys.set(rt.sizes.keys / 2);
        self.rt = rt;
        Ok(())
    }

    fn readback(&self, slot: usize) -> &[u32] {
        self.readback[slot].as_slice().expect("readback is mapped")
    }

    /// The traversal figures of the frame that used readback slot `slot`.
    fn figures(&self, slot: usize, stats: &mut CutStats) {
        let data = self.readback(slot);
        let ran = self.ran[slot];
        stats.add(&data[..COUNTERS], &ran.sizes, ran.bytes);
        stats.requests_lost += data[CUT_REQUESTS] - data[CUT_FEEDBACK];
    }

    /// Adds what the frame that used readback slot `slot` read and wanted to `out`.
    fn feedback(&self, slot: usize, out: &mut PageFeedback) {
        let data = self.readback(slot);
        let words = self.ran[slot].words as usize;
        let touched = &data[COUNTERS..][..words];
        if out.touched.len() < words {
            out.touched.resize(words, 0);
        }
        for (o, &w) in out.touched.iter_mut().zip(touched) {
            *o |= w;
        }
        let kept = data[CUT_FEEDBACK] as usize;
        let requests = &data[COUNTERS + words..][..2 * kept];
        out.wanted.extend(
            requests
                .as_chunks::<2>()
                .0
                .iter()
                .map(|r| (r[0], f32::from_bits(r[1]))),
        );
    }

    /// The root of the traversals of `f.frame`, which `self.ran` describes, with `flags`
    /// (`TRAVERSE_*`).
    fn root(&self, f: &CutInputs, flags: u32) -> TraverseRoot {
        let queues = if flags & TRAVERSE_RASTER != 0 {
            &self.raster.queues
        } else {
            &self.queues
        };
        let (queues, queue_capacity) = queues.gpu();
        let (candidates, candidate_capacity) = self.candidates();
        TraverseRoot {
            scene: f.scene,
            cut: self.record.gpu(),
            raster_pixels: f.raster_pixels,
            rt_pixels: f.rt_pixels,
            culled_scale: f.culled_scale,
            merge_pixels: f.merge_pixels,
            slots: f.slots,
            pass: 0,
            flags,
            models: self.sizes.models,
            gather_scale: self.ran[self.written.slot(f.frame)].rt_scale,
            view_count: f.view_count,
            views: f.views,
            queues,
            candidates,
            queue_capacity,
            candidate_capacity,
            _pad: 0,
        }
    }

    /// The [`Self::root`]s of the passes 0 to `last` of a traversal, allocated before any is
    /// recorded, so that a failure leaves no part of one in the frame.
    fn roots(
        &self,
        device: &Device,
        window: &UploadWindow,
        f: &CutInputs,
        flags: u32,
        last: u32,
    ) -> Result<Vec<GpuPtr<TraverseRoot>>> {
        let root = self.root(f, flags);
        (0..=last)
            .map(|pass| window.put_root(device, &TraverseRoot { pass, ..root }))
            .collect()
    }

    /// Records `passes` passes of a traversal from what its first queue holds, each with the one
    /// of `roots` of its number, and empties the queues.
    fn walk(
        &self,
        list: &mut CommandList<'_>,
        p: &Pipelines,
        k: &CutPipelines,
        passes: u32,
        roots: &[GpuPtr<TraverseRoot>],
    ) {
        let passes = passes.min(ARGS_PASSES);
        if passes == 0 {
            return;
        }
        for pass in 0..passes {
            let grid = self.args.offset(3 * u64::from(pass));
            sized(list, p, [k.args, k.traverse], roots[pass as usize], grid);
        }
        list.dispatch(p.get(k.finish), roots[passes as usize], [1, 1, 1]);
        step(list);
    }

    /// Whether a view has drawn the scene in `frame`, so that [`Self::candidates`] holds its cut.
    pub(crate) fn drawn(&self, frame: u64) -> bool {
        self.raster.drawn == frame
    }

    /// The raster candidate cut and the items it holds at most.
    pub(crate) fn candidates(&self) -> (GpuPtr<ClusterWork>, u32) {
        self.raster.candidates.gpu()
    }

    /// Gives the raster candidate cut and its walk's queues the sizes the frames want, before the
    /// first view that draws the scene in `frame` has it written ([`Self::draw`]). Without device
    /// memory for them they stay as they are, with nothing at first, the error is returned, and
    /// none is tried before `period` frames have passed.
    pub(crate) fn fit_raster(&mut self, device: &Device, frame: u64, period: u64) -> Result<()> {
        let RasterCut {
            candidates, queues, ..
        } = &mut self.raster;
        let queues = queues.fit(frame, period, self.floors.raster_queue, |n| {
            node_queues(device, n)
        });
        let candidates = candidates.fit(frame, period, self.floors.candidates, |n| {
            work_list(device, n, "candidate cut")
        });
        queues.and(candidates)
    }

    /// Records the raster candidate cut of `f.frame`, whose ray-tracing cuts are recorded.
    pub(crate) fn draw(
        &mut self,
        device: &Device,
        window: &UploadWindow,
        list: &mut CommandList<'_>,
        p: &Pipelines,
        k: &CutPipelines,
        f: &CutInputs,
    ) -> Result<()> {
        let roots = self.roots(device, window, f, TRAVERSE_RASTER, f.passes)?;
        let r0 = roots[0];
        list.begin_pass("raster candidates", false);
        list.dispatch_indirect(p.get(k.raster_init), r0, f.awake);
        step(list);
        if f.elements {
            let grid = self.args.offset(ARGS_ELEMENTS);
            sized(list, p, [k.element_args, k.raster_elements], r0, grid);
        }
        self.walk(list, p, k, f.passes, &roots);
        list.end_pass();
        self.raster.drawn = f.frame;
        self.ran[self.written.slot(f.frame)].drawn = true;
        Ok(())
    }

    /// Records the frame's traversal for the ray-tracing cuts and their cluster BLAS builds.
    pub(crate) fn record(
        &mut self,
        device: &Device,
        window: &UploadWindow,
        list: &mut CommandList<'_>,
        p: &Pipelines,
        k: &CutPipelines,
        f: &CutInputs,
    ) -> Result<()> {
        let flags = if self.errors_unset {
            TRAVERSE_ERRORS
        } else {
            0
        };
        let words = self.sizes.feedback_words();
        let slot = self.written.slot(f.frame);
        // The frame that used the slot before has completed and been read.
        if self.ran[slot].words != words {
            self.readback[slot] = readback(device, &self.sizes, words)?;
        }
        let rt_scale = (self.gather.scale() / f.visible_scale).max(1.0);
        self.ran[slot] = Ran {
            scale: f.visible_scale * rt_scale,
            rt_scale,
            sizes: self.rt.sizes,
            bytes: self.rt.bytes,
            words,
            drawn: false,
            feedback: window.put_root(
                device,
                &FeedbackRoot {
                    cut: self.record.gpu(),
                    _pad: 0,
                },
            )?,
        };
        let levels = admit_levels(f.slots);
        let count = self.roots(device, window, f, flags, f.passes.max(levels))?;
        let fill = self.roots(device, window, f, flags | TRAVERSE_FILL, f.passes)?;
        let r0 = count[0];
        list.begin_pass("traverse", false);
        let errors = if self.errors_unset { 32 * words } else { 0 };
        let cleared = self
            .rt
            .sizes
            .keys
            .max(self.sizes.models)
            .max(COUNTERS as u32)
            .max(words)
            .max(errors)
            .max(FEEDBACK_BUCKETS)
            .max(4 * ADMIT_BUCKETS);
        list.dispatch(p.get(k.clear), r0, thread_grid(cleared));
        step(list);
        list.dispatch_indirect(p.get(k.init), r0, f.awake);
        step(list);
        let args = self.args;
        list.dispatch(p.get(k.list_args), r0, [1, 1, 1]);
        self.walk(list, p, k, f.passes, &count);
        list.end_pass();
        list.begin_pass("admit cuts", false);
        let listed = args.offset(ARGS_LISTED).cast::<DispatchArgs>();
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        for kernel in [k.assign, k.insert, k.rank] {
            list.dispatch_indirect(p.get(kernel), r0, listed);
            step(list);
        }
        let grid = dispatch_grid(self.sizes.models.max(1));
        if let Some((measure, resident)) = k.merging {
            list.dispatch_indirect(p.get(measure), r0, listed);
            step(list);
            list.dispatch(p.get(resident), r0, grid);
            step(list);
        }
        list.dispatch_indirect(p.get(k.own), r0, listed);
        step(list);
        list.dispatch(p.get(k.select), r0, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        // The later digits' passes run by grids `select` sizes: empty unless the digit before
        // left them cuts to order.
        for level in 1..levels {
            let r = count[level as usize];
            let grids = args.offset(ARGS_ADMIT + 6 * u64::from(level - 1));
            list.dispatch_indirect(p.get(k.refine), r, grids.cast());
            step(list);
            list.dispatch_indirect(p.get(k.select), r, grids.offset(3).cast());
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        }
        for kernel in [k.admit, k.link] {
            list.dispatch_indirect(p.get(kernel), r0, listed);
            step(list);
        }
        list.end_pass();
        list.begin_pass("fill cuts", false);
        let filled = fill[0];
        if let Some((_, resident)) = k.merging {
            list.dispatch(p.get(resident), filled, grid);
            step(list);
        }
        list.dispatch_indirect(p.get(k.fill_roots), filled, listed);
        step(list);
        self.walk(list, p, k, f.passes, &fill);
        list.dispatch(p.get(k.prepare), r0, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        let gather = args.offset(ARGS_GATHER).cast::<DispatchArgs>();
        if f.parted_edits {
            list.dispatch_indirect(p.get(k.split), r0, gather);
            step(list);
            list.dispatch_indirect(p.get(k.place_lists), r0, listed);
            step(list);
            list.dispatch(p.get(k.prepare), r0, [1, 1, 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        }
        list.dispatch_indirect(p.get(k.gather), r0, gather);
        step(list);
        if device.caps().kernels.cluster_structures {
            let order = Sort {
                lists: self.rt.order(),
                count: self.counters.offset(CUT_CLAS as u64),
                grids: args.offset(ARGS_SORT).cast(),
                merges: self.rt.merges,
            };
            k.sort.record(device, window, list, p, &[order])?;
        }
        list.dispatch_indirect(p.get(k.list_clas), r0, gather);
        let jobs = args.offset(ARGS_JOBS).cast::<DispatchArgs>();
        list.dispatch_indirect(p.get(k.jobs), r0, jobs);
        list.end_pass();
        list.begin_pass("build cuts", false);
        if let Some((arenas, scratch)) = &self.rt.arenas {
            let arena = &arenas[self.arena];
            let rt = &self.rt;
            list.barrier(Stages::COMPUTE, Stages::AS_BUILD, Hazards::empty());
            list.rtas_execute(
                &rt.sizes.blas_desc(),
                &RtasIo {
                    args: rt.records.gpu().address(),
                    count: self.counters.offset(CUT_BUILDS),
                    dst_implicit: arena.gpu().address(),
                    dst_addresses: rt.job_blas.gpu(),
                    dst_sizes: rt.job_sizes.gpu(),
                    scratch: scratch.gpu().address(),
                    src: GpuAddress(0),
                },
            );
        }
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        list.end_pass();
        self.written.set(f.frame);
        Ok(())
    }

    /// Takes what [`Self::record`] and [`Self::land`] recorded as run: its list was submitted.
    pub(crate) fn submitted(&mut self) {
        self.arena ^= 1;
        self.errors_unset = true;
        let t = &self.slot_tables;
        t.cuts.submitted();
        t.listed.submitted();
        t.pending.iter().for_each(Column::submitted);
    }

    /// Takes what [`Self::record_feedback`] recorded as run: its list was submitted.
    pub(crate) fn fed_back(&mut self) {
        self.errors_unset = false;
    }

    /// Records what `frame`'s traversals ask of the loading side and copies their figures back,
    /// after the last view that may draw the scene.
    pub(crate) fn record_feedback(
        &self,
        list: &mut CommandList<'_>,
        p: &Pipelines,
        k: &CutPipelines,
        frame: u64,
    ) {
        let slot = self.written.slot(frame);
        let Ran {
            words,
            feedback: root,
            ..
        } = self.ran[slot];
        let groups = [words.div_ceil(64).max(1), 1, 1];
        list.begin_pass("cut feedback", false);
        list.dispatch(p.get(k.count), root, groups);
        step(list);
        list.dispatch(p.get(k.feedback_select), root, [1, 1, 1]);
        step(list);
        list.dispatch(p.get(k.write), root, groups);
        let at = self.readback[slot].gpu();
        let words = u64::from(words);
        list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        list.copy(at.cast(), self.counters.cast(), 4 * COUNTERS as u64);
        if words > 0 {
            list.copy(
                at.offset(COUNTERS as u64).cast(),
                self.entry_bits.touched.gpu().cast(),
                4 * words,
            );
        }
        if self.sizes.requests > 0 {
            list.copy(
                at.offset(COUNTERS as u64 + words).cast(),
                self.feedback.cast(),
                u64::from(self.sizes.requests) * size_of::<FeedbackGpu>() as u64,
            );
        }
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        list.end_pass();
    }
}
