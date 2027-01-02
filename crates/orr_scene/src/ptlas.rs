//! A scene's partitioned TLAS: instance index = slot, pool instances from `part_base`, producer
//! entries from `producer_base`. Copies take cell partitions per transform-group anchor cell, at
//! most `partition_instances` copies to a partition; movers sit in the global partition until their
//! transform has rested for 30 frames. What a copy traces beyond its own instance (its elements,
//! its posed parts, the farther step of a fade) it holds in runs of pool instances. Copies that can
//! hold runs, and those whose places a kernel writes, take the partitions of a zone tree instead,
//! as Benthin et al. 2026 partition plants: the GPU counts their instances in a grid of cubic
//! leaves over the box of their positions, which the CPU sizes from where it places them and the
//! box the frames read back, and gives each node of the tree's cut a partition of a fixed pool,
//! placed relative to the node's corner. Zone copies without such a partition in a frame take the
//! spill partition. The `ptlas` kernels decide each frame's writes, null writes, BLAS updates, runs
//! and zone partitions on the GPU and spend the frame's budget of rebuilt instances from the foci
//! outward, mandatory work first. Producer entries, medium proxies (from `proxy_base`) and light
//! proxies (from `light_base`) sit in the global partition and their writes are mandatory; the
//! PTLAS reserves an instance for each entry of the three tables up to the highest in use.
//!
//! The PTLAS holds what the copies placed take: a slot for each handed out, the cell partitions
//! they fill, a pool of run instances in size classes from the scene's meshes, sized by what the
//! frames' runs ask of it, and the zone partitions for those instances and the zone copies. When
//! those change, the next update makes a PTLAS of the new layout, whose first build writes every
//! instance anew as mandatory work and starts the pool empty.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use orr_gpu::{
    Allocation, ClusterVertexFormat, CommandList, Device, DispatchArgs, GpuAddress, GpuPtr,
    Hazards, MemoryKind, MemoryPriority, PtlasArgs, PtlasLimits, RtasFlags, RtasIo, RtasLimits,
    RtasMode, RtasOp, RtasOpDesc, SpecData, SpecEntry, Stages, Tlas, partition_translation,
};
use orr_math::{DVec3, I64Vec3, IVec3, UVec3, Vec3};
use orr_pack::instance::{POSITION_BITS, morton};
use orr_pack::{Aabb, AffineRows};
use rustc_hash::FxHashMap;

use crate::awake::GIVE_BACK_FRAMES;
use crate::features::SURFACE_MAY;
use crate::memory::{SlotFrames, TableFill, UploadWindow};
use crate::pipelines::{PipelineId, Pipelines};
use crate::raster::thread_grid;
use crate::scene::SceneDesc;
use crate::shaders::ptlas::{
    self as kernels, COUNTERS, DISTANCE_BUCKETS, FreeRunGpu, GRANT_ROWS, LIGHT_JOB, MAX_CLASSES,
    PartitionGpu, PendingGpu, PoolClassGpu, PtlasGpu, PtlasRoot, RunCutGpu, RunJobGpu,
    TranslateJob, ZONE_INSTANCES, ZoneAnchorGpu, ZoneGpu, ZoneGridGpu,
};
use crate::shaders::tables::{RUN_STATE_STACK, SLOT_BLOCK};
use crate::shares::scene_malloc;
use crate::table::{Column, Landing, TableRoom, grown, with_quarter};
use crate::upload::Record;
use crate::{Error, HeldPoseGpu, Result, RunStateGpu, SceneFeatures, SceneId};

/// m: the edge of a zone grid's leaf, about the 100 m² the paper's grid cells cover. A grid's
/// leaves are this times a power of two.
const ZONE_EDGE: i64 = 10;
/// Leaves a zone grid holds at most.
const ZONE_LEAVES: f64 = (1 << 18) as f64;
/// The number a zone grid whose leaves are `ZONE_EDGE` wide gives the leaf at the center of the box
/// of the zone copies it is first made for, halved for each doubling of the edge: its nearest
/// multiple of 2^k lies about 2^k / 3 away at every level k, so the tree's node boundaries cut the
/// copies' box no more than its extent needs, wherever it lies in the world.
const ZONE_CENTER: i64 = 0x0555_5555;
/// m: how far a zone grid's leaves lie from leaf 0 at most while it keeps its numbering, so one
/// node holds them all and the grid's arithmetic stays in i32.
const ZONE_NUMBERS: i64 = 1 << 30;
/// The rounding of a zone copy's position relative to the length of the coordinates it is summed
/// from: that of four f32 operations.
const ZONE_ROUNDING: f64 = 2.0 * f32::EPSILON as f64;
/// Pool instances a scene holds at most: a run packs its first into 24 bits.
const MAX_PARTS: u32 = 1 << 24;
/// Run states a scene's table has room for before frames find it short, where its copies that can
/// hold runs may need as many.
const FIRST_RUN_STATES: u32 = 1 << 12;
/// Pool instances a scene's first PTLAS has room for at most: about the runs of a large forest seen
/// for the first time.
const FIRST_PARTS: u32 = 1 << 17;
/// Ray-tracing figures of a frame, summed over its scenes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtStats {
    /// PTLAS instance writes, null writes included.
    pub writes: u32,
    /// PTLAS BLAS updates.
    pub updates: u32,
    /// PTLAS partition translations written.
    pub translations: u32,
    /// The clamp's unit: instances in the partitions a change may write to, plus updates.
    pub rebuilt: u32,
    /// Operations left for a later frame.
    pub deferred: u32,
    /// Frames the oldest deferred operation has waited.
    pub max_age: u32,
    /// Records past their array's capacity.
    pub dropped: u32,
    /// Instances in global partitions.
    pub global: u32,
    /// Cell partitions holding copies.
    pub partitions: u32,
    /// Zone partitions holding the copies that can hold runs and those a kernel places.
    pub zone_partitions: u32,
    /// Instances of those copies in the spill partition instead: of copies outside the zone grid and
    /// of nodes that found no zone partition.
    pub zone_spilled: u32,
    /// Device bytes of the PTLAS and the arrays its builds read, scratch excluded.
    pub bytes: u64,
    /// Instances the runs copies hold trace.
    pub parts: u32,
    /// Runs the pool refused: copies that traced their stand-in or their cut whole instead, or no
    /// farther step.
    pub parts_refused: u32,
    /// Copies that hold the state of runs and poses: those posed, and those at rest that trace
    /// elements or a farther step of a fade.
    pub run_states: u32,
    /// Copies that found no room for that state, which trace as those the pool refused a run.
    pub run_states_refused: u32,
}

/// One scene's PTLAS figures of a completed frame.
pub(crate) struct PtlasFigures {
    frame: u64,
    counters: Counters,
    partitions: u32,
    bytes: u64,
}

/// `PtlasGpu.counters` as a frame left them, by `COUNTER_*`.
type Counters = [u32; COUNTERS as usize];

impl PtlasFigures {
    fn counter(&self, which: u32) -> u32 {
        self.counters[which as usize]
    }

    /// The three counters from `first`.
    fn counters3(&self, first: u32) -> [u32; 3] {
        [0, 1, 2].map(|k| self.counter(first + k))
    }
}

impl RtStats {
    pub(crate) fn add(&mut self, f: &PtlasFigures) {
        self.writes += f.counter(kernels::COUNTER_WRITES);
        self.updates += f.counter(kernels::COUNTER_UPDATES);
        self.translations += f.counter(kernels::COUNTER_TRANSLATES);
        self.rebuilt += f.counter(kernels::COUNTER_REBUILT);
        self.deferred += f.counter(kernels::COUNTER_DEFERRED);
        self.max_age = self.max_age.max(f.counter(kernels::COUNTER_MAX_AGE));
        self.dropped += f.counter(kernels::COUNTER_DROPPED);
        self.global += f.counter(kernels::COUNTER_GLOBAL);
        self.parts += f.counter(kernels::COUNTER_PARTS);
        self.parts_refused += f.counter(kernels::COUNTER_RUNS_REFUSED);
        self.run_states += f.counter(kernels::COUNTER_STATES);
        self.run_states_refused += f.counter(kernels::COUNTER_STATES_REFUSED);
        self.partitions += f.partitions;
        self.zone_partitions += f.counter(kernels::COUNTER_ZONE_PARTITIONS);
        self.zone_spilled += f.counter(kernels::COUNTER_ZONE_SPILLED);
        self.bytes += f.bytes;
    }
}

/// The `ptlas` pipelines; `want` and `emit` by whether the scene may hold zone copies
/// ([`SceneFeatures::ZONES`]), then by whether a copy hides sections
/// ([`SceneFeatures::SECTION_MASKS`]).
pub(crate) struct PtlasPipelines {
    clear: PipelineId,
    find_free: PipelineId,
    want: [[PipelineId; 2]; 2],
    zone_allocate: PipelineId,
    zone_regrid: PipelineId,
    settle: PipelineId,
    grant: PipelineId,
    cutoff: PipelineId,
    admit: PipelineId,
    emit: [[PipelineId; 2]; 2],
    run_grid: PipelineId,
    /// By whether a copy hides sections.
    write_runs: [PipelineId; 2],
    producer_want: PipelineId,
    producer_emit: PipelineId,
    proxy_write: PipelineId,
    translate: PipelineId,
    commands: PipelineId,
}

impl PtlasPipelines {
    pub(crate) fn new(
        device: &Device,
        kernels: &orr_gpu::KernelSet,
        p: &mut Pipelines,
    ) -> Result<Self> {
        let m = &crate::shaders::ptlas::MODULE;
        // `path_may2`, then `ptlas.slang`'s `section_masks`.
        let entries = [
            SURFACE_MAY[0],
            SpecEntry {
                constant_id: 114,
                offset: 4,
                size: 4,
            },
        ];
        let mut masked = |entry, without: SceneFeatures| -> Result<[PipelineId; 2]> {
            let mut made = |section_masks: u32| {
                let mut bytes = [0; 8];
                bytes[..4].copy_from_slice(&without.ruled_out()[..4]);
                bytes[4..].copy_from_slice(&section_masks.to_le_bytes());
                let spec = SpecData {
                    entries: &entries,
                    bytes: &bytes,
                };
                p.create(device, kernels, m, entry, spec)
            };
            Ok([made(0)?, made(1)?])
        };
        let mut per_slot = |entry| -> Result<[[PipelineId; 2]; 2]> {
            Ok([
                masked(entry, SceneFeatures::ZONES)?,
                masked(entry, SceneFeatures::NONE)?,
            ])
        };
        let (want, emit) = (per_slot("want")?, per_slot("emit")?);
        let write_runs = masked("write_runs", SceneFeatures::NONE)?;
        let mut c = |entry| p.create(device, kernels, m, entry, SpecData::default());
        Ok(Self {
            clear: c("clear")?,
            find_free: c("find_free")?,
            want,
            zone_allocate: c("zone_allocate")?,
            zone_regrid: c("zone_regrid")?,
            settle: c("settle")?,
            grant: c("grant")?,
            cutoff: c("cutoff")?,
            admit: c("admit")?,
            emit,
            run_grid: c("run_grid")?,
            write_runs,
            producer_want: c("producer_want")?,
            producer_emit: c("producer_emit")?,
            proxy_write: c("proxy_write")?,
            translate: c("translate")?,
            commands: c("commands")?,
        })
    }
}

/// Where a slot's copy sits in the PTLAS, as the kernels read it from the slot table: the cell
/// partition of its number, or one of the constants.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Pod, Zeroable)]
pub(crate) struct SlotHome(u32);

impl SlotHome {
    /// No copy is placed in the slot.
    const NONE: Self = Self(kernels::PARTITION_NONE);
    /// A skinned copy's slot, which sits in the global partition.
    const SKINNED: Self = Self(kernels::PARTITION_NONE - 1);
    /// A zone copy's slot, which the zone tree places.
    pub(crate) const ZONE: Self = Self(kernels::PARTITION_ZONE);

    /// The word of the slot table.
    pub(crate) fn word(self) -> u32 {
        self.0
    }

    /// Its cell partition, where it sits in one.
    fn cell(self) -> Option<u32> {
        (![Self::NONE, Self::SKINNED, Self::ZONE].contains(&self)).then_some(self.0)
    }
}

struct PartitionCpu {
    cell: IVec3,
    /// The copies it holds.
    count: u32,
}

/// The PTLAS and the arrays its builds and its pool read for one layout of the instance
/// indices, made at the scene's first traced frame and again when the layout changes.
struct Storage {
    limits: PtlasLimits,
    layout: Layout,
    /// The pool's size classes.
    classes: Vec<u32>,
    /// The partition table its record names. Partitions given back and grown again make
    /// another table that the same limits can describe.
    partitions: GpuPtr<PartitionGpu>,
    /// The producer entries and the medium proxies it reserves, which the instances of the
    /// medium proxies and of the light proxies come after. Room one of the three gives another
    /// leaves the limits as they are.
    reserved: [u32; 2],
    tlas: Allocation<u8>,
    /// Whether kernels write the PTLAS's instances where it keeps them
    /// ([`Device::ptlas_instances`]).
    in_place: bool,
    record: Allocation<PtlasGpu>,
    _class_table: Allocation<PoolClassGpu>,
    _blocks: Vec<Allocation<u8>>,
    /// Device bytes of the PTLAS, its arrays and its tables.
    bytes: u64,
    commands: GpuPtr<u8>,
    command_count: GpuPtr<u32>,
    counters: GpuPtr<u32>,
    part_slots: GpuPtr<u32>,
    run_args: GpuPtr<DispatchArgs>,
    /// `SceneRoot::zone_frames`.
    zone_frames: GpuPtr<f32>,
    /// `SceneRoot::met`, of `met_words` words.
    met: GpuPtr<u32>,
    met_words: u32,
    /// Two halves of `layout.parts` entries: this frame's and the last frame's, in turn.
    part_pixels: GpuPtr<u32>,
    part_poses: GpuPtr<HeldPoseGpu>,
    /// `SceneRoot::part_poses_before`, from [`Ptlas::part_poses_before`] on.
    part_poses_before: Option<Allocation<AffineRows>>,
    /// The frame whose build, once submitted, first filled it.
    built: Option<u64>,
    /// The first frame built with a pool of its size and classes, in it or in a storage it
    /// replaced.
    pooled: Option<u64>,
}

/// The records of the instances a frame writes and updates (`PtlasRoot.writes`), for each of which
/// a build reads one.
struct WriteList {
    memory: Column<u32>,
    shape: ListShape,
}

/// What a [`WriteList`] has room for.
#[derive(Clone, Copy, PartialEq)]
struct ListShape {
    /// The slots, those of the awake blocks, and the instances that are no slot's.
    slots: u32,
    others: u32,
    /// Words a write and an update take.
    strides: [u32; 2],
}

impl WriteList {
    fn writes(&self) -> u32 {
        self.shape.slots + self.shape.others
    }

    /// `PtlasRoot.updates`: they fill the memory from its end.
    fn updates(&self) -> GpuPtr<u32> {
        let update = self.shape.strides[1];
        let end = self.memory.capacity() / update;
        self.memory.entry((end - self.shape.slots) * update)
    }
}

/// The memory a [`WriteList`] takes.
pub(crate) struct ListRoom {
    /// The list it is for, where that is a new one.
    list: Option<Column<u32>>,
    room: Option<TableRoom<u32>>,
    words: u32,
    shape: ListShape,
}

/// The size classes of runs for runs of `sizes` instances: at most [`MAX_CLASSES`], the largest
/// size among them, chosen so the runs waste the least of their classes' room in proportion to
/// their size, each size counted once.
pub(crate) fn run_classes(sizes: &BTreeSet<u32>) -> Vec<u32> {
    classes_of(sizes, MAX_CLASSES as usize)
}

/// [`run_classes`] in at most `most` classes.
fn classes_of(sizes: &BTreeSet<u32>, most: usize) -> Vec<u32> {
    let sizes: Vec<u32> = sizes.iter().copied().filter(|&n| n > 0).collect();
    if sizes.len() <= most {
        return sizes;
    }
    let n = sizes.len();
    // waste(i, j): sizes i..=j in a class of sizes[j].
    let mut inverse = vec![0.0; n + 1];
    for (i, &s) in sizes.iter().enumerate() {
        inverse[i + 1] = inverse[i] + 1.0 / f64::from(s);
    }
    let waste = |i: usize, j: usize| -> f64 {
        f64::from(sizes[j]) * (inverse[j + 1] - inverse[i]) - (j - i + 1) as f64
    };
    // best[k][j]: the least waste of sizes 0..=j in k + 1 classes, the last of size sizes[j].
    let mut best = vec![vec![f64::INFINITY; n]; most];
    let mut from = vec![vec![0usize; n]; most];
    best[0] = (0..n).map(|j| waste(0, j)).collect();
    for k in 1..most {
        for j in k..n {
            for i in k - 1..j {
                let w = best[k - 1][i] + waste(i + 1, j);
                if w < best[k][j] {
                    best[k][j] = w;
                    from[k][j] = i;
                }
            }
        }
    }
    let mut out = Vec::with_capacity(most);
    let mut j = n - 1;
    for k in (0..most).rev() {
        out.push(sizes[j]);
        if k == 0 {
            break;
        }
        j = from[k][j];
    }
    out.reverse();
    out
}

/// What one taker holds of the device's partitions: the entries in use, and those reserved
/// for it, which a build counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Share {
    used: u32,
    reserved: u32,
}

impl Share {
    /// What is in use alone.
    fn exact(self) -> Self {
        Self {
            used: self.used,
            reserved: self.used,
        }
    }
}

/// Instances per zone partition the pool of them is made for, a 16th of what one holds.
const ZONE_COPIES: u64 = ZONE_INSTANCES as u64 / 16;

/// The takers of [`Budget::take`]: a cell partition takes one of the device's partitions, a
/// skinned copy, a medium proxy, a light proxy and a producer entry one each as an instance of the
/// global partition, and zone copies the spill partition together. The pool of the zone copies' runs
/// and the tree's partitions take what they leave ([`Budget::zones`]).
const PARTITIONS: usize = 0;
const SKINNED: usize = 1;
const PROXIES: usize = 2;
const LIGHTS: usize = 3;
const PRODUCERS: usize = 4;
const ZONED: usize = 5;
const TAKERS: usize = 6;

/// The partitions a device's PTLAS holds, cell partitions and instances of the global
/// partition together, and what a scene's PTLAS takes of them beside its shares: the copies
/// its global partition takes.
#[derive(Clone, Copy)]
struct Budget {
    /// 0 on a device without a PTLAS, which builds none and bounds nothing.
    max: u32,
    copies: u32,
    /// The instances a PTLAS of the device holds.
    instances: u32,
}

impl Budget {
    fn of(device: &Device, copies: u32) -> Self {
        let caps = &device.caps().cluster;
        Self {
            max: caps.max_partitions,
            copies,
            instances: caps.max_instances,
        }
    }

    /// What skinned copies, medium proxies, light proxies and producer entries start with, each:
    /// [`ENTRIES_AHEAD`], or a quarter of what the device leaves beside the copies of the global
    /// partition.
    fn ahead(self) -> Share {
        let left = self.max.saturating_sub(self.copies);
        Share {
            used: 0,
            reserved: (left / 4).min(ENTRIES_AHEAD),
        }
    }

    /// The device's partitions a PTLAS of `counts` takes, as [`Ptlas::limits`] counts them, the zone
    /// partitions aside.
    fn total(self, [partitions, skinned, proxies, lights, producers, zoned]: [u32; TAKERS]) -> u64 {
        let copies = u64::from(self.copies) + u64::from(skinned);
        let entries = u64::from(producers) + u64::from(proxies) + u64::from(lights);
        u64::from(partitions) + copies + entries + u64::from(zoned > 0)
    }

    /// What the device leaves beside `shares`.
    fn left(self, shares: [Share; TAKERS]) -> u64 {
        // `take` keeps the reservations within the device's partitions, which the copies the
        // global partition takes whatever the scene holds can pass on their own.
        u64::from(self.max).saturating_sub(self.total(shares.map(|s| s.reserved)))
    }

    /// The instances the device's PTLAS holds beside the entries `shares` reserves.
    fn slots(self, shares: [Share; TAKERS]) -> u32 {
        let entries = [PROXIES, LIGHTS, PRODUCERS].map(|i| u64::from(shares[i].reserved));
        u64::from(self.instances).saturating_sub(entries.iter().sum()) as u32
    }

    /// The most pool instances the zone partitions that fit beside `shares` are made for, with the
    /// zone copies in use, and that the device's PTLAS holds beside `slots` slots.
    fn pool(self, shares: [Share; TAKERS], slots: u32) -> u32 {
        let copies = u64::from(shares[ZONED].used).div_ceil(ZONE_COPIES);
        let left = self.left(shares).saturating_sub(copies + 1);
        let room = self.slots(shares).saturating_sub(slots);
        (left * ZONE_COPIES).min(room.into()) as u32
    }

    /// The zone partitions, of the `zones` wanted, that fit beside `shares`.
    fn zones(self, shares: [Share; TAKERS], zones: u32) -> u32 {
        u64::from(zones).min(self.left(shares)) as u32
    }

    /// `shares` with `used` entries of taker `which` in use. One that needs more than is
    /// reserved for it takes twice what it had reserved, or what it needs, of what the device
    /// leaves beside the other reservations; when it needs more than they leave, the others
    /// give back what they hold beyond their use. Fails when the device cannot hold what is
    /// in use.
    fn take(self, shares: [Share; TAKERS], which: usize, used: u32) -> Result<[Share; TAKERS]> {
        let mut out = shares;
        let held = shares[which].reserved;
        out[which].used = used;
        if used <= held {
            return Ok(out);
        }
        let wanted = used.max(held.saturating_mul(2));
        if self.max == 0 {
            out[which].reserved = wanted;
            return Ok(out);
        }
        let max = u64::from(self.max);
        if self.total(out.map(|s| s.used)) > max {
            return Err(Error::Capacity {
                what: "PTLAS partitions and global instances",
                capacity: self.max,
            });
        }
        out[which].reserved = used;
        if self.total(out.map(|s| s.reserved)) > max {
            for (i, share) in out.iter_mut().enumerate() {
                if i != which {
                    *share = share.exact();
                }
            }
        }
        let left = max - self.total(out.map(|s| s.reserved));
        out[which].reserved = used + u64::from(wanted - used).min(left) as u32;
        Ok(out)
    }
}

/// What a PTLAS takes of the device's partitions once it holds a proxy or a producer entry
/// more, or nothing where it holds that already.
pub(crate) struct Room(Option<[Share; TAKERS]>);

/// The entries of a table that hold an instance in the global partition.
#[derive(Default)]
struct Live {
    /// Per entry up to the highest that holds one, whether it does.
    set: Vec<bool>,
    count: u32,
}

impl Live {
    /// Marks entry `id` as holding an instance or not; returns whether it held one, or None
    /// for an entry past the highest that does, which is left without one.
    fn set(&mut self, id: u32, live: bool) -> Option<bool> {
        let at = id as usize;
        if live && at >= self.set.len() {
            self.set.resize(at + 1, false);
        }
        let was = std::mem::replace(self.set.get_mut(at)?, live);
        self.count = self.count + u32::from(live) - u32::from(was);
        let last = self.set.iter().rposition(|&l| l);
        self.set.truncate(last.map_or_default(|i| i + 1));
        Some(was)
    }

    /// One past the highest entry that holds an instance.
    fn end(&self) -> u32 {
        self.set.len() as u32
    }

    /// The entries that hold an instance.
    fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.end()).filter(|&i| self.set[i as usize])
    }
}

/// How the instance indices of the scene's PTLAS lie, its slots, then its pool instances, then its
/// producer entries, the medium proxies it reserves and the light proxies it reserves, and the
/// partitions it holds after its cell partitions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) slots: u32,
    pub(crate) parts: u32,
    /// Zone partitions.
    zones: u32,
    /// 1 with the spill partition, else 0.
    spill: u32,
}

/// How much coarser the plants are taken than their budgets ask: while the pool of run instances is
/// nearly full or refuses runs, pixel chains measure copies as farther off and meshes with elements
/// take coarser cuts, so they take coarser steps, part levels and run-free cuts, and recover once
/// it has room. The pool grows to what the copies' runs ask of it, up to
/// [`crate::SceneDesc::part_instances`]; only there do its refusals steer.
#[derive(Clone, Copy, Debug)]
struct Throttle {
    /// What pixel chains' measures divide by, `LEAST` to 1.
    factor: f32,
    /// Figures read since a refused run last pulled the factor in.
    since_refusal: u32,
}

impl Throttle {
    /// The pool fill above which the factor falls, in proportion to how far into the rest.
    const HIGH: f32 = 0.97;
    /// The fill below which it recovers.
    const LOW: f32 = 0.95;
    const LEAST: f32 = 0.5;
    /// The most a frame's fill pulls it in, and how much a refused run does.
    const STEP: f32 = 0.02;
    const REFUSED_STEP: f32 = 0.03;
    /// How much it recovers a frame.
    const RECOVERY: f32 = 0.002;
    /// Frames from a refusal to the figures that show its effect.
    const LATENCY: u32 = 2;

    /// Steers by a frame's part instances `held` of `capacity` and the runs it `refused`.
    fn steer(&mut self, held: u32, capacity: u32, refused: u32) {
        self.since_refusal = self.since_refusal.saturating_add(1);
        let fill = held as f32 / capacity.max(1) as f32;
        let mut f = self.factor;
        if fill > Self::HIGH {
            f *= 1.0 - Self::STEP * ((fill - Self::HIGH) / (1.0 - Self::HIGH)).min(1.0);
        }
        if refused > 0 && self.since_refusal >= Self::LATENCY {
            f *= 1.0 - Self::REFUSED_STEP;
            self.since_refusal = 0;
        }
        if fill < Self::LOW {
            f = (f + Self::RECOVERY).min(1.0);
        }
        self.factor = f.clamp(Self::LEAST, 1.0);
    }
}

/// The slots a PTLAS that grows has room for at least beside those handed out, where the scene's slot
/// tables hold as many.
const SLOTS_AHEAD: u32 = 1024;

/// The skinned copies, proxies and producer entries, of each kind, that a PTLAS has room for before
/// the scene holds any, so the first few of a kind take no new PTLAS.
const ENTRIES_AHEAD: u32 = 64;

/// Figures in a row whose runs fit in half the pool before it shrinks.
const SHRINK_FIGURES: u32 = 120;

/// The pool shrinks only where that takes at least one in this many of the PTLAS's instances: the
/// smaller PTLAS is built beside the one it replaces, whose slots it holds again.
const SHRINK_SHARE: u32 = 8;

/// The pool size for `n` instances asked of it: a quarter more, so the runs of copies coming
/// into view find room.
fn pool_for(n: u32, cap: u32) -> u32 {
    with_quarter(n).min(cap)
}

/// One scene's PTLAS state.
pub(crate) struct Ptlas {
    /// The layout of the next build.
    layout: Layout,
    /// The pool's size classes, smallest first ([`run_classes`]).
    classes: Vec<u32>,
    /// The pool size the frames' runs ask for.
    pool: u32,
    /// The most pool instances the device leaves room for ([`Budget::pool`]), as of the last build.
    pool_room: u32,
    /// Figures in a row that would have the pool shrink.
    shrinking: u32,
    /// Which half of the storage's `part_pixels` the next frame's hits count in, or this one's
    /// until it is submitted.
    half: u32,
    throttle: Throttle,
    max_per_partition: u32,
    pub(crate) partition_sah: bool,
    /// Producer entries up to the highest held, which the global partition holds.
    producers: Share,
    /// Medium proxies up to the highest set, which the global partition holds.
    proxies: Share,
    /// Lights up to the highest that has a proxy, which the global partition holds.
    lights: Share,
    /// Copies the global partition takes; producer entries and proxies come on top.
    global_copies: u32,
    /// Copies of skinned meshes, which sit in the global partition.
    skinned: Share,
    /// The medium proxies set.
    proxy_live: Live,
    /// Medium proxies set or cleared since the last build submitted, and lights as `LIGHT_JOB` | LightId.
    proxy_dirty: BTreeSet<u32>,
    /// The lights that have a proxy: a sphere of non-zero radius or a rect.
    light_live: Live,
    partitions: Vec<PartitionCpu>,
    free: Vec<u32>,
    /// The partition of each cell that takes its next copies.
    open: FxHashMap<IVec3, u32>,
    slot_partition: Vec<SlotHome>,
    /// Partitions whose record changed since the last frame submitted.
    changed: BTreeSet<u32>,
    /// Partitions given a cell since the last build submitted: their translation is written.
    assigned: BTreeSet<u32>,
    /// Partitions emptied in a frame, free once it has completed.
    emptied: Vec<(u64, u32)>,
    /// The slots the frame's kernels walk: every copy is below it, and those a few frames ago that
    /// have gone since ([`crate::awake::Awake::walked`]).
    pub(crate) slots_end: u32,
    /// The updates in a row for which a PTLAS under a quarter of its size would have done.
    spare: u32,
    /// [`crate::SceneDesc::part_instances`], at most [`MAX_PARTS`].
    part_cap: u32,
    partition_table: Allocation<PartitionGpu>,
    /// Per slot, its [`SlotHome`] as the PTLAS kernels read it.
    pub(crate) slot_table: Column<u32>,
    /// Counters copied back, one block per frame in flight, and the frame each block holds;
    /// made with the first storage.
    readback: Option<(Allocation<Counters>, SlotFrames)>,
    storage: Option<Storage>,
    /// The writes and updates a frame's build takes, made with the first storage.
    list: Option<WriteList>,
    /// The next build replaces the storage of a build before: it writes every instance anew,
    /// as mandatory work.
    rebuild: bool,
    /// Slots of zone copies, which take no cell partition.
    zoned: Share,
    /// Of zone copies, and of those that can hold runs.
    zones: Presence,
    runs: Presence,
    /// Zone partitions the frames asked for: more where a node's probe found none free.
    zone_pool: u32,
    /// Nodes of the cut the last frame read back, those that found no zone partition included.
    zone_cut: u32,
    /// The box of the zone copies' positions the last frame read back: the world cell it is
    /// relative to, and its corners, m from that cell's corner.
    zone_box: Option<(IVec3, Vec3, Vec3)>,
    /// Where the CPU placed zone copies: per range of slots from its first, its count and the box
    /// that holds their positions, or a whole cell ([`ZoneRegion`]).
    zone_regions: BTreeMap<u32, (u32, ZoneRegion)>,
    grid: Option<ZoneGrid>,
    /// The grid the last frame recorded, where this frame's replaces it over the same leaves:
    /// `zone_regrid` reads its nodes.
    grid_before: Option<ZoneGrid>,
    /// The run states of the copies that can hold runs, their free stack (`RUN_STATE_*`) and the
    /// entries given back in a frame.
    run_states: Column<RunStateGpu>,
    run_state_free: Column<u32>,
    run_state_released: Column<u32>,
    /// The room the last frame read back asks of the run state table, a quarter more than its copies
    /// need, where they come within an eighth of filling it; else 0.
    run_state_room: u32,
    /// The first frame that may grow the run state table again after one found no memory for it.
    run_states_retry: u64,
}

/// Whether the PTLAS may hold instances of copies of a kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Presence {
    None,
    /// The scene has such copies.
    Some,
    /// It has had none from this frame on, whose figures may still read back their instances.
    Leaving(u64),
    /// This frame left none of their instances in the PTLAS. The next gives back what they held.
    Left(u64),
}

impl Presence {
    /// Follows whether the scene has `any` such copies in `frame`.
    fn follow(&mut self, any: bool, frame: u64) {
        if any {
            *self = Self::Some;
        } else if *self == Self::Some {
            *self = Self::Leaving(frame);
        }
    }

    /// Takes in how many of their instances `frame` left in the PTLAS.
    fn read(&mut self, frame: u64, instances: u32) {
        match *self {
            Self::Leaving(from) if instances == 0 && frame >= from => *self = Self::Left(frame),
            Self::Left(last) if frame > last => *self = Self::None,
            _ => {}
        }
    }
}

/// Where the CPU placed a range of zone copies: a box m from world cell `cell`'s corner, or the
/// whole cell where it has none; kept until the box of zone copies a frame that held them read
/// back arrives, `recorded` naming the first frame recorded after it was placed.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ZoneRegion {
    cell: IVec3,
    bounds: Option<(Vec3, Vec3)>,
    recorded: Option<u64>,
}

impl ZoneRegion {
    /// The box in world space, m, of where the kernels, which add in f32, may find its copies.
    fn world(self, cell_log2: u32) -> (DVec3, DVec3) {
        let size = (1u64 << cell_log2) as f64;
        let corner = self.cell.as_dvec3() * size;
        let (lo, hi) = self.bounds.map_or_else(
            || (DVec3::ZERO, DVec3::splat(size)),
            |(lo, hi)| (lo.as_dvec3(), hi.as_dvec3()),
        );
        let slack = lo.abs().max(hi.abs()) * ZONE_ROUNDING;
        (corner + lo - slack, corner + hi + slack)
    }
}

/// How the zone tree numbers its leaves: cubes of `ZONE_EDGE << edge_log2` m, leaf 0 at world
/// leaf `origin` (world leaf n spanning n to n + 1 times the edge from the world's origin). A
/// node at level k holds the leaves whose numbers shifted down by k are its, so every grid with
/// the same numbering has the same nodes where they overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ZoneNumbering {
    origin: I64Vec3,
    edge_log2: u32,
}

impl ZoneNumbering {
    /// m: a leaf's edge.
    fn edge(self) -> i64 {
        ZONE_EDGE << self.edge_log2
    }

    /// The numbers of the leaves the world box `lo`..`hi` (m) reaches.
    fn leaves(self, lo: DVec3, hi: DVec3) -> (I64Vec3, I64Vec3) {
        let edge = self.edge() as f64;
        let leaf = |p: DVec3| (p / edge).floor().as_i64vec3() - self.origin;
        (leaf(lo), leaf(hi))
    }
}

/// The leaves of a box, numbered from `lo` to `hi` on each axis, both held: more than an integer
/// counts where fine leaves cover copies far apart.
fn leaf_count(lo: I64Vec3, hi: I64Vec3) -> f64 {
    (hi - lo + 1).as_dvec3().element_product()
}

/// Where the zone tree's grid lies: the leaves numbered `base` to `base + dims - 1` on each axis
/// by `numbering`, and the nodes over them up to level `top` ([`zone_top`]); its corner, leaf
/// `base`'s, `corner` whole m from world cell `cell`'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ZoneShape {
    numbering: ZoneNumbering,
    base: IVec3,
    dims: UVec3,
    top: u32,
    cell: IVec3,
    corner: IVec3,
    nodes: u32,
}

/// The zone tree's grid and its nodes' arrays.
struct ZoneGrid {
    shape: ZoneShape,
    counts: Allocation<u32>,
    zones: Allocation<ZoneGpu>,
    /// No build has read it, and it replaces no grid with the same numbering: its nodes start
    /// out of the cut and the zone partitions free.
    fresh: bool,
}

/// Nodes per axis at level `k` of a grid of `dims` leaves from leaf `base`: `ptlas.slang`'s
/// `ZoneGridGpu.level_dims`.
fn zone_dims(base: IVec3, dims: UVec3, k: u32) -> UVec3 {
    let k = k as i32;
    (((base + dims.as_ivec3() - 1) >> k) - (base >> k) + 1).as_uvec3()
}

/// The top level of a grid of `dims` leaves from leaf `base`: the lowest at which one node holds
/// all of it, the root of the paper's tree, or the last where its leaves lie on both sides of
/// leaf 0.
fn zone_top(base: IVec3, dims: UVec3) -> u32 {
    let last = i32::BITS - 1;
    (0..last)
        .find(|&k| zone_dims(base, dims, k) == UVec3::ONE)
        .unwrap_or(last)
}

impl ZoneShape {
    /// The grid of the leaves `lo` to `hi` numbered by `numbering`, in a world of cells of
    /// `2^cell_log2` m.
    fn new(numbering: ZoneNumbering, lo: I64Vec3, hi: I64Vec3, cell_log2: u32) -> Self {
        let base = lo.as_ivec3();
        let dims = (hi - lo + 1).as_uvec3();
        let edge = numbering.edge();
        let top = zone_top(base, dims);
        let nodes = (0..=top)
            .map(|k| zone_dims(base, dims, k).element_product())
            .sum();
        // The corner in whole m from the world's origin, then from its cell's corner.
        let m = (numbering.origin + lo) * edge;
        let cell = m >> i64::from(cell_log2);
        let corner = m - (cell << i64::from(cell_log2));
        Self {
            numbering,
            base,
            dims,
            top,
            cell: cell.as_ivec3(),
            corner: corner.as_ivec3(),
            nodes,
        }
    }

    /// As the kernels read it.
    fn gpu(&self) -> ZoneGridGpu {
        ZoneGridGpu {
            cell: self.cell.to_array(),
            top: self.top,
            corner: self.corner.to_array(),
            edge: self.numbering.edge() as i32,
            base: self.base.to_array(),
            nodes: self.nodes,
            dims: self.dims.to_array(),
            _pad: 0,
        }
    }

    /// Whether it holds the leaves `lo` to `hi` of its numbering, and no more than 8 times as
    /// many as a grid fitted to them would with its room to grow ([`with_room`]).
    fn fits(&self, lo: I64Vec3, hi: I64Vec3) -> bool {
        let base = self.base.as_i64vec3();
        let end = base + self.dims.as_i64vec3() - 1;
        let (rlo, rhi) = with_room(lo, hi);
        lo.cmpge(base).all()
            && hi.cmple(end).all()
            && leaf_count(base, end) <= 8.0 * leaf_count(rlo, rhi)
    }

    /// The grid for zone copies in the world box `lo`..`hi` (m) where `now` is the scene's,
    /// and whether it keeps `now`'s numbering; None where `now` serves.
    fn fit(now: Option<&Self>, lo: DVec3, hi: DVec3, cell_log2: u32) -> Option<(Self, bool)> {
        let edge_log2 = zone_edge_log2(lo, hi, now.map(|g| g.numbering.edge_log2));
        let kept = now.map(|g| g.numbering).filter(|n| {
            let (l, h) = n.leaves(lo, hi);
            let (l, h) = with_room(l, h);
            n.edge_log2 == edge_log2
                && l.cmpge(I64Vec3::ZERO).all()
                && h.cmplt(I64Vec3::splat(ZONE_NUMBERS / n.edge())).all()
        });
        let numbering = kept.unwrap_or_else(|| {
            let world = ZoneNumbering {
                origin: I64Vec3::ZERO,
                edge_log2,
            };
            let (l, h) = world.leaves(lo, hi);
            ZoneNumbering {
                origin: (l + h) / 2 - (ZONE_CENTER >> edge_log2),
                edge_log2,
            }
        });
        let kept = now.is_some_and(|g| g.numbering == numbering);
        let (l, h) = numbering.leaves(lo, hi);
        if kept && now.is_some_and(|g| g.fits(l, h)) {
            return None;
        }
        let (l, h) = with_room(l, h);
        Some((Self::new(numbering, l, h, cell_log2), kept))
    }
}

impl ZoneGrid {
    fn new(device: &Device, shape: ZoneShape, fresh: bool) -> Result<Self> {
        let normal = MemoryPriority::Normal;
        let nodes = u64::from(shape.nodes);
        Ok(Self {
            shape,
            counts: scene_malloc(device, normal, nodes, "zone counts")?,
            zones: scene_malloc(device, normal, nodes, "zone nodes")?,
            fresh,
        })
    }
}

/// The leaves `lo` to `hi` and a quarter of their extent more on each side, which a grid made
/// for them holds so copies placed or moved just past them take no new grid.
fn with_room(lo: I64Vec3, hi: I64Vec3) -> (I64Vec3, I64Vec3) {
    let room = (hi - lo + 1) / 4;
    (lo - room, hi + room)
}

/// The edge, as `ZONE_EDGE << edge_log2`, of a grid over the world box `lo`..`hi` (m) with its
/// room to grow: the finest whose leaves number at most [`ZONE_LEAVES`], or `now` where that is
/// coarser and the next finer edge would take more than half as many, so a box near the bound
/// does not change the edge, and with it every node, back and forth.
fn zone_edge_log2(lo: DVec3, hi: DVec3, now: Option<u32>) -> u32 {
    let leaves = |edge_log2| {
        let n = ZoneNumbering {
            origin: I64Vec3::ZERO,
            edge_log2,
        };
        let (l, h) = n.leaves(lo, hi);
        let (l, h) = with_room(l, h);
        leaf_count(l, h)
    };
    let finest = (0..)
        .find(|&e| leaves(e) <= ZONE_LEAVES)
        .expect("an edge holds any box");
    match now {
        Some(e) if e > finest && leaves(e - 1) > ZONE_LEAVES / 2.0 => e,
        _ => finest,
    }
}

/// The float `ptlas.slang`'s `ordered` took to `u`.
fn unordered(u: u32) -> f32 {
    f32::from_bits(if u & 0x8000_0000 != 0 {
        u & 0x7fff_ffff
    } else {
        !u
    })
}

impl Ptlas {
    pub(crate) fn new(device: &Device, desc: &SceneDesc) -> Result<Self> {
        let dl = MemoryKind::DeviceLocal;
        let ahead = Budget::of(device, desc.global_instances).ahead();
        let run_state_free = Column::new(device, MemoryPriority::Normal, "free run states", true)?;
        // The words before the stack, with which kernels find the table full.
        run_state_free.reserve(device, RUN_STATE_STACK)?;
        Ok(Self {
            layout: Layout::default(),
            classes: Vec::new(),
            pool: 0,
            pool_room: MAX_PARTS,
            shrinking: 0,
            half: 0,
            throttle: Throttle {
                factor: 1.0,
                since_refusal: u32::MAX,
            },
            max_per_partition: desc.partition_instances,
            partition_sah: desc.partition_sah,
            producers: ahead,
            proxies: ahead,
            lights: ahead,
            global_copies: desc.global_instances,
            skinned: ahead,
            proxy_live: Live::default(),
            proxy_dirty: BTreeSet::new(),
            light_live: Live::default(),
            partitions: Vec::new(),
            free: Vec::new(),
            open: FxHashMap::default(),
            slot_partition: Vec::new(),
            changed: BTreeSet::new(),
            assigned: BTreeSet::new(),
            emptied: Vec::new(),
            slots_end: 0,
            spare: 0,
            part_cap: desc.part_instances.map_or(MAX_PARTS, |n| n.min(MAX_PARTS)),
            partition_table: device.gpu_malloc(dl, 1, "partitions")?,
            slot_table: Column::new(device, MemoryPriority::Normal, "slot partitions", false)?,
            readback: None,
            storage: None,
            list: None,
            rebuild: false,
            zoned: Share::default(),
            zones: Presence::None,
            runs: Presence::None,
            zone_pool: 0,
            zone_cut: 0,
            zone_box: None,
            zone_regions: BTreeMap::new(),
            grid: None,
            grid_before: None,
            run_states: Column::new(device, MemoryPriority::Normal, "run states", true)?,
            run_state_free,
            run_state_released: Column::new(
                device,
                MemoryPriority::Normal,
                "released run states",
                true,
            )?,
            run_state_room: 0,
            run_states_retry: 0,
        })
    }

    /// Follows the scene's zone copies in `frame`, whose spill partition goes with the last of
    /// them. Before its first PTLAS, has the pool start with room for the largest run of each of
    /// its `run_copies` copies that can hold runs, [`FIRST_PARTS`] at most, so that the runs of its
    /// first frames need no second PTLAS beside the first. Gives the run state table the room the
    /// frames ask for ([`Self::steer`]), or before that room for a quarter more than its
    /// `run_copies`, [`FIRST_RUN_STATES`] at most. A copy that finds none traces at rest until the
    /// table has room. Fails without device memory, leaving the table as it was for `period`
    /// frames.
    pub(crate) fn follow_copies(
        &mut self,
        device: &Device,
        run_copies: u32,
        frame: u64,
        period: u64,
    ) -> Result<()> {
        if self.zoned.used == 0 {
            self.zoned.reserved = 0;
        }
        self.zones.follow(self.zoned.used > 0, frame);
        self.runs.follow(run_copies > 0, frame);
        if self.storage.is_none() {
            let largest = self.classes.last().copied().unwrap_or(0);
            let runs = run_copies.saturating_mul(largest);
            self.pool = runs.min(FIRST_PARTS).min(self.part_cap);
        }
        let held = self.run_states.capacity();
        let first = with_quarter(run_copies).min(FIRST_RUN_STATES);
        let first = if first > held {
            grown("run states", held, first - held, FIRST_RUN_STATES)?
        } else {
            0
        };
        let limit = self.run_states.limit();
        let limit = limit.min(self.run_state_free.limit() - RUN_STATE_STACK);
        let capacity = first.max(self.run_state_room.min(limit));
        if capacity <= held || frame < self.run_states_retry {
            return Ok(());
        }
        let room = || -> Result<_> {
            Ok((
                self.run_states.room(device, capacity)?,
                self.run_state_free
                    .room(device, RUN_STATE_STACK + capacity)?,
                self.run_state_released.room(device, capacity)?,
            ))
        };
        let (states, free, released) = room().inspect_err(|e| {
            if e.is_out_of_memory() {
                self.run_states_retry = frame + period;
            }
        })?;
        self.run_states.grow(states, capacity);
        self.run_state_free.grow(free, RUN_STATE_STACK + capacity);
        self.run_state_released.grow(released, capacity);
        Ok(())
    }

    /// Whether the scene has a zone tree, so the kernels that sort its copies there run
    /// ([`SceneFeatures::ZONES`]): wherever copies may hold runs, and where a kernel places some.
    pub(crate) fn has_zones(&self) -> bool {
        self.zoned.used > 0 || self.zones != Presence::None
    }

    /// Whether copies may hold runs, so the kernels that write them and give and take back their
    /// states run.
    pub(crate) fn holds_runs(&self) -> bool {
        self.runs != Presence::None
    }

    /// The run state table, its free stack, the entries given back in a frame, and the table's
    /// capacity, as `SceneRoot` names them.
    pub(crate) fn run_state_tables(&self) -> (GpuPtr<RunStateGpu>, GpuPtr<u32>, GpuPtr<u32>, u32) {
        (
            self.run_states.gpu(),
            self.run_state_free.gpu(),
            self.run_state_released.gpu(),
            self.run_states.capacity(),
        )
    }

    /// Brings up the tables that have grown: see [`Column::land`].
    pub(crate) fn land(&self, to: &mut Landing<'_>) -> Result<()> {
        self.slot_table.land(to)?;
        self.run_states.land(to)?;
        self.run_state_free.land(to)?;
        self.run_state_released.land(to)?;
        self.list.as_ref().map_or(Ok(()), |l| l.memory.land(to))
    }

    /// What each table of `scene`, whose PTLAS this is, holds here.
    pub(crate) fn table_fills(&self, scene: Option<SceneId>) -> [TableFill; 4] {
        [
            self.slot_table.fill(scene),
            self.run_states.fill(scene),
            self.run_state_free.fill(scene),
            self.run_state_released.fill(scene),
        ]
    }

    fn tables_submitted(&self) {
        self.slot_table.submitted();
        self.run_states.submitted();
        self.run_state_free.submitted();
        self.run_state_released.submitted();
        self.list.iter().for_each(|l| l.memory.submitted());
    }

    /// The PTLAS limits of `layout` with `partitions` cell partitions. One zone partition, or the
    /// spill partition, may come to hold every slot and the whole pool.
    fn limits(&self, layout: Layout, partitions: u32) -> PtlasLimits {
        let zoned = layout.spill * (layout.slots + layout.parts);
        let entries = self.producers.reserved + self.proxies.reserved + self.lights.reserved;
        PtlasLimits {
            instances: layout.slots + layout.parts + entries,
            partitions: partitions + layout.zones + layout.spill,
            max_per_partition: self.max_per_partition.max(zoned),
            global_instances: self.global_copies + self.skinned.reserved + entries,
            max_ops: 3,
            translation: true,
        }
    }

    /// The slots the device's PTLAS holds beside the entries in use.
    pub(crate) fn slot_limit(&self, device: &Device) -> u32 {
        self.budget(device).slots(self.shares().map(Share::exact))
    }

    /// Takes `room`, from the slot table's [`Column::room`] for `slots` slots, and gives the
    /// slots' partitions as many, as [`Column::grow_with`] does.
    pub(crate) fn grow_slots(
        &mut self,
        device: &Device,
        room: Option<TableRoom<u32>>,
        slots: u32,
        records: &mut [Record],
    ) {
        self.slot_table.grow_with(device, room, slots, records);
        self.slot_partition.resize(slots as usize, SlotHome::NONE);
    }

    /// The layout of the frame's build, once [`Self::tlas`] has sized it.
    pub(crate) fn layout(&self) -> Layout {
        self.layout
    }

    /// Has the pool hold runs in `classes` ([`run_classes`]); a change takes a new PTLAS.
    pub(crate) fn set_classes(&mut self, classes: &[u32]) {
        if self.classes != classes {
            self.classes = classes.to_vec();
        }
    }

    /// Where the pool names the copy each pool instance's run holds.
    pub(crate) fn part_slots(&self) -> GpuPtr<u32> {
        self.storage.as_ref().map_or(GpuPtr::NULL, |s| s.part_slots)
    }

    /// Where the pool keeps the pose each pool instance was last written with.
    pub(crate) fn part_poses(&self) -> GpuPtr<HeldPoseGpu> {
        self.storage.as_ref().map_or(GpuPtr::NULL, |s| s.part_poses)
    }

    /// Where the pool keeps the pose before those of [`Self::part_poses`], which motion blur reads;
    /// null without a pool. Fails without device memory.
    pub(crate) fn part_poses_before(&mut self, device: &Device) -> Result<GpuPtr<AffineRows>> {
        let Some(s) = self.storage.as_mut().filter(|s| s.layout.parts > 0) else {
            return Ok(GpuPtr::NULL);
        };
        if let Some(a) = &s.part_poses_before {
            return Ok(a.gpu());
        }
        let parts = u64::from(s.layout.parts);
        let a = scene_malloc(device, MemoryPriority::Normal, parts, "pool poses before")?;
        s.bytes += a.size();
        Ok(s.part_poses_before.insert(a).gpu())
    }

    /// Where rays mark the instances they hit; null before a build has cleared it.
    pub(crate) fn met(&self) -> GpuPtr<u8> {
        self.storage
            .as_ref()
            .filter(|s| s.built.is_some())
            .map_or(GpuPtr::NULL, |s| s.met.cast())
    }

    /// How far the PTLAS places each zone copy from its partition's anchor.
    pub(crate) fn zone_frames(&self) -> GpuPtr<f32> {
        self.storage
            .as_ref()
            .map_or(GpuPtr::NULL, |s| s.zone_frames)
    }

    /// Where this frame's hits count the pixels they meet each pool instance in.
    pub(crate) fn part_pixels(&self) -> GpuPtr<u32> {
        self.pixels(self.half)
    }

    /// Half `half` of the storage's pixel counts.
    fn pixels(&self, half: u32) -> GpuPtr<u32> {
        self.storage.as_ref().map_or(GpuPtr::NULL, |s| {
            s.part_pixels.offset(u64::from(half * s.layout.parts))
        })
    }

    /// What the PTLAS takes of the device's partitions: its cell partitions, of which those up
    /// to the last that is not free are in use, its skinned copies, its medium proxies, its
    /// light proxies, its producer entries and its zone copies.
    fn shares(&self) -> [Share; TAKERS] {
        let mut free = vec![false; self.partitions.len()];
        for &p in &self.free {
            free[p as usize] = true;
        }
        let unused = free.iter().rev().take_while(|&&f| f).count();
        let partitions = Share {
            used: (self.partitions.len() - unused) as u32,
            reserved: self.partitions.len() as u32,
        };
        self.with_partitions(partitions)
    }

    fn with_partitions(&self, partitions: Share) -> [Share; TAKERS] {
        [
            partitions,
            self.skinned,
            self.proxies,
            self.lights,
            self.producers,
            self.zoned,
        ]
    }

    /// The device's limit and what the PTLAS takes of it whatever the scene holds.
    fn budget(&self, device: &Device) -> Budget {
        Budget::of(device, self.global_copies)
    }

    /// Takes the shares of `shares` beside the cell partitions', and gives back the cell partitions
    /// past the ones `shares` keeps, which are free.
    fn keep(&mut self, shares: [Share; TAKERS]) {
        let [partitions, skinned, proxies, lights, producers, zoned] = shares;
        self.skinned = skinned;
        self.proxies = proxies;
        self.lights = lights;
        self.producers = producers;
        self.zoned = zoned;
        let kept = partitions.reserved;
        if (kept as usize) < self.partitions.len() {
            self.partitions.truncate(kept as usize);
            self.free.retain(|&p| p < kept);
            // A partition given back has no record or translation left to write.
            self.changed.split_off(&kept);
            self.assigned.split_off(&kept);
        }
    }

    /// Counts `count` more skinned copies in use in the global partition. Fails, changing
    /// nothing, when the device's PTLAS cannot take them beside what else is in use.
    pub(crate) fn hold_skinned(&mut self, device: &Device, count: u32) -> Result<()> {
        let used = self
            .skinned
            .used
            .checked_add(count)
            .ok_or(Error::Capacity {
                what: "skinned copies",
                capacity: u32::MAX,
            })?;
        if used <= self.skinned.reserved {
            self.skinned.used = used;
            return Ok(());
        }
        let shares = self.budget(device).take(self.shares(), SKINNED, used)?;
        self.keep(shares);
        Ok(())
    }

    /// Counts `count` skinned copies no longer in use.
    pub(crate) fn release_skinned(&mut self, count: u32) {
        self.skinned.used -= count;
    }

    /// The room [`Self::set_proxy`] needs to set medium proxy `id`, an entry of the scene's
    /// proxy table: the global partition counts the proxies up to the highest set. Changes
    /// nothing, and fails when the device's PTLAS cannot take them beside what else is in use;
    /// [`Self::take_room`] takes the room while the PTLAS is as it was.
    pub(crate) fn proxy_room(&self, device: &Device, id: u32) -> Result<Room> {
        self.entry_room(device, PROXIES, self.proxies, id)
    }

    /// The room [`Self::set_light`] needs to give light `id`, an entry of the scene's light
    /// table, a proxy: the global partition counts the lights up to the highest that has one.
    /// As [`Self::proxy_room`].
    pub(crate) fn light_room(&self, device: &Device, id: u32) -> Result<Room> {
        self.entry_room(device, LIGHTS, self.lights, id)
    }

    /// The room the scene needs to hold producer entry `id`, an entry of its producer table:
    /// the global partition counts the entries up to the highest held. As [`Self::proxy_room`];
    /// [`Self::set_producers`] then says what is held.
    pub(crate) fn producer_room(&self, device: &Device, id: u32) -> Result<Room> {
        self.entry_room(device, PRODUCERS, self.producers, id)
    }

    /// Counts the producer entries below `end`, one past the highest held, as in use. Those it
    /// takes have their room from [`Self::producer_room`].
    pub(crate) fn set_producers(&mut self, end: u32) {
        self.producers.used = end;
    }

    /// The producer entries the layout of the next build holds: medium proxies come after
    /// them.
    pub(crate) fn producer_entries(&self) -> u32 {
        self.producers.reserved
    }

    /// The room for the entries up to `id` of taker `which`, which holds `held`.
    fn entry_room(&self, device: &Device, which: usize, held: Share, id: u32) -> Result<Room> {
        if id < held.reserved {
            return Ok(Room(None));
        }
        let mut shares = self.budget(device).take(self.shares(), which, id + 1)?;
        // The entry is in use once it is set.
        shares[which].used = held.used;
        Ok(Room(Some(shares)))
    }

    /// Takes `room`, from [`Self::proxy_room`] or [`Self::light_room`].
    pub(crate) fn take_room(&mut self, room: Room) {
        if let Room(Some(shares)) = room {
            self.keep(shares);
        }
    }

    /// Marks medium proxy `id` set or cleared; its instance is written at the next build. A
    /// set has its room from [`Self::proxy_room`].
    pub(crate) fn set_proxy(&mut self, id: u32, live: bool) {
        // An id past the highest set holds no proxy to clear.
        if self.proxy_live.set(id, live).is_some() {
            self.proxy_dirty.insert(id);
        }
        self.proxies.used = self.proxy_live.end();
    }

    /// The medium proxies the layout of the next build holds: light proxies come after them.
    pub(crate) fn proxy_entries(&self) -> u32 {
        self.proxies.reserved
    }

    /// Makes `n` cell partitions free. Short of them, the partitions grow to twice as many, or
    /// to as many as that takes, within what the device's PTLAS holds: geometric growth keeps
    /// the builds that grow them few. The next update writes the new table whole; the frames
    /// before read the old.
    fn free_partitions(&mut self, device: &Device, n: u32, spatial: bool) -> Result<()> {
        let free = self.free.len() as u32;
        if free >= n {
            return Ok(());
        }
        let had = self.partitions.len() as u32;
        let needed = had.checked_add(n - free).ok_or(Error::Capacity {
            what: "PTLAS cell partitions",
            capacity: u32::MAX,
        })?;
        let budget = self.budget(device);
        let mut shares = budget.take(self.shares(), PARTITIONS, needed)?;
        if spatial && budget.max != 0 && n > 1 {
            let room = u64::from(budget.max) - budget.total(shares.map(|s| s.reserved));
            shares[PARTITIONS].reserved += (room as u32).min(n);
        }
        let grown = shares[PARTITIONS].reserved;
        self.partition_table = scene_malloc(
            device,
            MemoryPriority::Normal,
            u64::from(grown),
            "partitions",
        )?;
        self.keep(shares);
        self.changed.extend(0..had);
        self.partitions.extend((had..grown).map(|_| PartitionCpu {
            cell: IVec3::ZERO,
            count: 0,
        }));
        // Taken lowest first, as the partitions were.
        let mut added: Vec<u32> = (had..grown).rev().collect();
        added.append(&mut self.free);
        self.free = added;
        Ok(())
    }

    /// Makes room for `count` more zone copies. Fails, changing nothing, when the device's PTLAS
    /// cannot take them beside what else is in use.
    fn reserve_zoned(&mut self, device: &Device, count: u32) -> Result<()> {
        let used = self.zoned.used.checked_add(count).ok_or(Error::Capacity {
            what: "zone copies",
            capacity: u32::MAX,
        })?;
        if used > self.zoned.reserved {
            let mut shares = self.budget(device).take(self.shares(), ZONED, used)?;
            shares[ZONED].used = self.zoned.used;
            self.keep(shares);
        }
        Ok(())
    }

    /// Makes room for [`Self::zone`] of `slots`, so it cannot fail.
    pub(crate) fn reserve_zone(
        &mut self,
        device: &Device,
        slots: impl Iterator<Item = u32>,
    ) -> Result<()> {
        let count = slots.filter(|&s| self.placed(s)).count();
        self.reserve_zoned(device, count as u32)
    }

    /// Makes room for [`Self::place`] of `count` copies in `cell`, zone copies if `zone`, so it
    /// cannot fail.
    pub(crate) fn reserve_place(
        &mut self,
        device: &Device,
        count: u32,
        cell: IVec3,
        zone: bool,
    ) -> Result<()> {
        if zone {
            return self.reserve_zoned(device, count);
        }
        let per = self.max_per_partition.max(1);
        let open = self.open.get(&cell).map_or_default(|&p| {
            self.max_per_partition
                .saturating_sub(self.partitions[p as usize].count)
        });
        let rest = count.saturating_sub(open);
        self.free_partitions(device, rest.div_ceil(per), self.partition_sah && per > 1)
    }

    /// Makes room for [`Self::place_runs`] of `runs`, zone copies if `zone`, so it cannot fail.
    pub(crate) fn reserve_runs(&mut self, device: &Device, runs: &[u32], zone: bool) -> Result<()> {
        if zone {
            return self.reserve_zoned(device, runs.iter().sum());
        }
        let per = self.max_per_partition.max(1);
        let n = runs.iter().map(|r| r.div_ceil(per)).sum();
        self.free_partitions(device, n, false)
    }

    /// Puts `count` copies from slot `first` into partitions of `cell`, or into the zone tree if
    /// `zone`. The frame puts initial CPU placements in spatial order.
    pub(crate) fn place(&mut self, first: u32, count: u32, cell: IVec3, zone: bool) {
        self.slots_end = self.slots_end.max(first + count);
        if zone {
            let region = ZoneRegion {
                cell,
                bounds: None,
                recorded: None,
            };
            self.place_zone(first, count, region);
            return;
        }
        let mut slots = first..first + count;
        while !slots.is_empty() {
            slots.start += self.place_some(slots.clone(), cell);
        }
    }

    /// Puts `count` copies from slot `first` into the zone tree, placed in `region`.
    fn place_zone(&mut self, first: u32, count: u32, region: ZoneRegion) {
        self.slot_partition[first as usize..(first + count) as usize].fill(SlotHome::ZONE);
        self.zoned.used += count;
        self.add_region(first, count, region);
    }

    fn add_region(&mut self, first: u32, count: u32, region: ZoneRegion) {
        if count == 0 {
            return;
        }
        if let Some((&from, (n, r))) = self.zone_regions.range_mut(..first).next_back()
            && from + *n == first
            && *r == region
        {
            *n += count;
            return;
        }
        self.zone_regions.insert(first, (count, region));
    }

    /// Takes `bounds`, m from `cell`'s corner, as the box that holds the positions of the zone
    /// copies of slots `first..first + count`, where no frame has read theirs back yet.
    pub(crate) fn bound_zone(&mut self, first: u32, count: u32, cell: IVec3, bounds: (Vec3, Vec3)) {
        for (from, n, region) in self.forget_regions(first, count) {
            let region = ZoneRegion {
                cell,
                bounds: Some(bounds),
                ..region
            };
            self.add_region(from, n, region);
        }
    }

    /// Forgets where the CPU placed the zone copies of slots `first..first + count`, and gives what
    /// it forgot as (first, count, region).
    fn forget_regions(&mut self, first: u32, count: u32) -> Vec<(u32, u32, ZoneRegion)> {
        let end = first + count;
        let mut forgotten = Vec::new();
        let overlapping: Vec<u32> = (self.zone_regions.range(..end).rev())
            .take_while(|&(&from, &(n, _))| from + n > first)
            .map(|(&from, _)| from)
            .collect();
        for from in overlapping {
            let (n, region) = self.zone_regions.remove(&from).expect("listed above");
            if from < first {
                self.zone_regions.insert(from, (first - from, region));
            }
            if from + n > end {
                self.zone_regions.insert(end, (from + n - end, region));
            }
            let start = from.max(first);
            forgotten.push((start, (from + n).min(end) - start, region));
        }
        forgotten
    }

    pub(crate) fn assignments(&self, first: u32, count: u32) -> &[u32] {
        bytemuck::cast_slice(&self.slot_partition[first as usize..(first + count) as usize])
    }

    /// Whether slot `slot` sits in a cell partition.
    pub(crate) fn placed(&self, slot: u32) -> bool {
        self.slot_partition[slot as usize].cell().is_some()
    }

    /// A partition shared with earlier placements keeps its occupants.
    pub(crate) fn group_spatially(
        &mut self,
        cell: IVec3,
        device: &Device,
        points: &mut Vec<(u32, Aabb)>,
    ) {
        let per = self.max_per_partition.max(1) as usize;
        if !self.partition_sah {
            spatial_order(&mut self.slot_partition, points);
            return;
        }
        if per == 1 || points.len() <= per {
            return;
        }
        let mut counts = FxHashMap::<_, u32>::default();
        let partition = |homes: &[SlotHome], slot: u32| {
            homes[slot as usize]
                .cell()
                .expect("a grouped slot sits in a cell partition")
        };
        for &(slot, _) in points.iter() {
            *counts
                .entry(partition(&self.slot_partition, slot))
                .or_default() += 1;
        }
        counts.retain(|&id, n| self.partitions[id as usize].count == *n);
        if counts.len() < 2 {
            return;
        }
        points.retain(|&(slot, _)| counts.contains_key(&partition(&self.slot_partition, slot)));
        let mut ids: Vec<_> = counts.into_keys().collect();
        ids.sort_unstable();
        let used = (self.partitions.len() - self.free.len()) as u32;
        let counts = self
            .with_partitions(Share {
                used,
                reserved: used,
            })
            .map(|s| s.reserved);
        let budget = self.budget(device);
        let spare = (u64::from(budget.max) - budget.total(counts)) as usize;
        // Consume only existing slack. Keep room to move all the active partitions.
        let leaves = spatial_leaves(
            points,
            per,
            ids.len(),
            self.free.len().min(spare.saturating_sub(used as usize) / 2),
        );
        while ids.len() < leaves.len() {
            let id = self.free.pop().unwrap();
            self.assigned.insert(id);
            ids.push(id);
        }
        for (id, range) in ids.iter().copied().zip(leaves) {
            let count = range.len() as u32;
            self.partitions[id as usize] = PartitionCpu { cell, count };
            self.changed.insert(id);
            for &(slot, _) in &points[range] {
                self.slot_partition[slot as usize] = SlotHome(id);
            }
        }
        let open = ids
            .into_iter()
            .chain(self.open.get(&cell).copied())
            .min_by_key(|&p| self.partitions[p as usize].count)
            .unwrap();
        self.open.insert(cell, open);
    }

    /// Puts the copies of the first of `slots` into a partition of `cell`, as many as it has room
    /// for, and gives their number.
    fn place_some(&mut self, slots: std::ops::Range<u32>, cell: IVec3) -> u32 {
        let per = self.max_per_partition.max(1);
        let open = self
            .open
            .get(&cell)
            .copied()
            .filter(|&p| self.partitions[p as usize].count < per);
        let p = open.unwrap_or_else(|| {
            self.free
                .pop()
                .expect("reserve_place made the partitions free")
        });
        let part = &mut self.partitions[p as usize];
        if part.count == 0 {
            part.cell = cell;
            self.assigned.insert(p);
        }
        let count = (slots.len() as u32).min(per - part.count);
        part.count += count;
        self.open.insert(cell, p);
        self.changed.insert(p);
        self.slot_partition[slots.start as usize..][..count as usize].fill(SlotHome(p));
        count
    }

    /// Whether slot `slot` sits in a cell partition, or would were there room: not a skinned
    /// copy's or a zone copy's.
    pub(crate) fn in_cells(&self, slot: u32) -> bool {
        ![SlotHome::SKINNED, SlotHome::ZONE].contains(&self.slot_partition[slot as usize])
    }

    /// Makes room for [`Self::replace`] of `slots` into `cell`, so it cannot fail.
    pub(crate) fn reserve_replace(
        &mut self,
        device: &Device,
        slots: &mut [u32],
        cell: IVec3,
    ) -> Result<()> {
        // Keep spatial neighbors together when their anchor crosses a cell boundary.
        slots.sort_unstable_by_key(|&slot| (self.slot_partition[slot as usize].word(), slot));
        // The partitions `place_some` would open, taking them in order.
        let max = self.max_per_partition.max(1);
        let room = self.open.get(&cell).map_or(0, |&p| {
            max.saturating_sub(self.partitions[p as usize].count)
        });
        let needed = (slots.len() as u32).saturating_sub(room).div_ceil(max);
        self.free_partitions(device, needed, false)
    }

    /// Moves `slots`, each in [`Self::in_cells`], into partitions of `cell` in `frame`, in
    /// the order [`Self::reserve_replace`] prepared.
    pub(crate) fn replace(&mut self, slots: &[u32], cell: IVec3, frame: u64) {
        for &slot in slots {
            self.remove(slot, 1, frame);
            self.place_some(slot..slot + 1, cell);
        }
    }

    /// Places a cooked page's slots: `runs` consecutive slot counts from `first`, each run a
    /// partition of its own in `cell`, split where it would pass the partition limit, or all in
    /// the zone tree if `zone`, the page's copies lying in `bounds`, m from `cell`'s corner.
    pub(crate) fn place_runs(
        &mut self,
        first: u32,
        runs: &[u32],
        cell: IVec3,
        bounds: (Vec3, Vec3),
        zone: bool,
    ) {
        let total: u32 = runs.iter().sum();
        self.slots_end = self.slots_end.max(first + total);
        if zone {
            let region = ZoneRegion {
                cell,
                bounds: Some(bounds),
                recorded: None,
            };
            self.place_zone(first, total, region);
            return;
        }
        let mut slot = first;
        for &run in runs {
            let mut left = run;
            while left > 0 {
                let n = left.min(self.max_per_partition.max(1));
                left -= n;
                let p = self
                    .free
                    .pop()
                    .expect("reserve_runs made the partitions free");
                let part = &mut self.partitions[p as usize];
                part.cell = cell;
                part.count = n;
                self.assigned.insert(p);
                self.changed.insert(p);
                for s in slot..slot + n {
                    self.slot_partition[s as usize] = SlotHome(p);
                }
                slot += n;
            }
        }
    }

    /// Moves the copies of `slots` that sit in cell partitions into the zone tree in `frame`, as
    /// for copies of a model that came to hold runs, and gives the runs of consecutive slots
    /// moved, as (first, count). [`Self::reserve_zone`] made the room.
    pub(crate) fn zone(&mut self, slots: impl Iterator<Item = u32>, frame: u64) -> Vec<(u32, u32)> {
        let mut moved: Vec<(u32, u32)> = Vec::new();
        for slot in slots {
            let Some(p) = self.slot_partition[slot as usize].cell() else {
                continue;
            };
            let cell = self.partitions[p as usize].cell;
            self.remove(slot, 1, frame);
            let region = ZoneRegion {
                cell,
                bounds: None,
                recorded: None,
            };
            self.place_zone(slot, 1, region);
            match moved.last_mut() {
                Some((first, n)) if *first + *n == slot => *n += 1,
                _ => moved.push((slot, 1)),
            }
        }
        moved
    }

    /// Takes slots `first..first + count` for skinned copies, which the PTLAS kernels write
    /// into the global partition; the GPU slot table holds no partition for them.
    pub(crate) fn place_skinned(&mut self, first: u32, count: u32) {
        self.slots_end = self.slots_end.max(first + count);
        self.slot_partition[first as usize..(first + count) as usize].fill(SlotHome::SKINNED);
    }

    /// Takes slots `first..first + count` out of their partitions in `frame`.
    pub(crate) fn remove(&mut self, first: u32, count: u32, frame: u64) {
        self.forget_regions(first, count);
        for slot in first..first + count {
            let home = std::mem::replace(&mut self.slot_partition[slot as usize], SlotHome::NONE);
            if home == SlotHome::ZONE {
                self.zoned.used -= 1;
            }
            let Some(p) = home.cell() else {
                continue;
            };
            let part = &mut self.partitions[p as usize];
            part.count -= 1;
            self.changed.insert(p);
            if part.count == 0 {
                if self.open.get(&part.cell) == Some(&p) {
                    self.open.remove(&part.cell);
                }
                self.emptied.push((frame, p));
            }
        }
    }

    /// Marks the partitions of the slots changed, as for slots emptied in place.
    pub(crate) fn touch(&mut self, first: u32, count: u32) {
        for slot in first..first + count {
            self.changed
                .extend(self.slot_partition[slot as usize].cell());
        }
    }

    /// Marks light `id` as having a proxy or not; its instance is written at the next build.
    /// A light given one has its room from [`Self::light_room`].
    pub(crate) fn set_light(&mut self, id: u32, live: bool) {
        let was = self.light_live.set(id, live);
        if live || was == Some(true) {
            self.proxy_dirty.insert(LIGHT_JOB | id);
        }
        self.lights.used = self.light_live.end();
    }

    /// Whether a medium proxy is set.
    pub(crate) fn has_medium_proxies(&self) -> bool {
        self.proxy_live.count > 0
    }

    /// Whether a medium or light proxy is set or awaits its null write.
    pub(crate) fn has_proxy_work(&self) -> bool {
        self.proxy_live.count > 0 || self.light_live.count > 0 || !self.proxy_dirty.is_empty()
    }

    /// Frees the partitions emptied in frames at or before `completed`.
    pub(crate) fn retire(&mut self, completed: u64) {
        let partitions = &self.partitions;
        let free = &mut self.free;
        self.emptied.retain(|&(frame, p)| {
            let done = frame <= completed;
            // A partition refilled before its frame completed stays in use.
            if done && partitions[p as usize].count == 0 {
                free.push(p);
            }
            !done
        });
    }

    /// The layout the copies placed so far take: room for every slot handed out, the pool the
    /// frames' runs ask for within its cap and what the device leaves, the zone partitions for the
    /// zone copies and the pool, and the spill partition. The first slots take a 64th more than they
    /// must, for the last copies of a scene that loads, slots that grow a quarter more, or what the
    /// scene's slot tables hold up to [`SLOTS_AHEAD`], and zone partitions that grow twice what they
    /// held, so the builds that grow them stay few. Also whether what either would take anew is
    /// under a quarter of it, to which it goes if it `shrinks`. Fails when the device's PTLAS cannot
    /// hold the slots handed out and the entries in use.
    fn wanted(&mut self, budget: Budget, shrinks: bool) -> Result<(Layout, bool)> {
        let mut layout = self.layout;
        let mut shares = self.shares();
        if self.slots_end > budget.slots(shares) {
            for i in [PROXIES, LIGHTS, PRODUCERS] {
                shares[i] = shares[i].exact();
            }
            self.keep(shares);
        }
        let slots = budget.slots(shares);
        if self.slots_end > slots {
            return Err(Error::Capacity {
                what: "PTLAS instances",
                capacity: budget.instances,
            });
        }
        layout.slots = layout.slots.min(slots);
        let held = self.slot_partition.len() as u32 - self.slots_end;
        let more = match layout.slots {
            0 => self.slots_end / 64,
            _ => (self.slots_end / 4).max(held.min(SLOTS_AHEAD)),
        };
        let wanted = self.slots_end.saturating_add(more);
        let mut spare = layout.slots / 4 > wanted;
        if self.slots_end > layout.slots || (shrinks && spare) {
            layout.slots = wanted.min(slots);
        }
        if !self.has_zones() {
            let layout = Layout {
                slots: layout.slots,
                ..Layout::default()
            };
            return Ok((layout, spare));
        }
        self.pool_room = budget.pool(shares, layout.slots);
        layout.parts = if self.classes.is_empty() {
            0
        } else {
            self.pool.min(self.part_cap).min(self.pool_room)
        };
        let instances = u64::from(self.zoned.used) + u64::from(layout.parts);
        let needed = instances.div_ceil(ZONE_COPIES).max(1) as u32;
        // Twice the nodes the last cut read back held, so a probe finds a free zone partition
        // within a few steps, as it still does up to three quarters full.
        let wanted = needed
            .max(self.zone_pool)
            .max(self.zone_cut.saturating_mul(2));
        let full = self.zone_cut > layout.zones / 4 * 3;
        // Half the instances per partition leaves room too: a few copies more take no new PTLAS.
        let few = needed / 2 > layout.zones || layout.zones == 0;
        if few || self.zone_pool > layout.zones || full {
            layout.zones = wanted.max(layout.zones.saturating_mul(2));
        } else if layout.zones / 4 > wanted {
            spare = true;
            if shrinks {
                layout.zones = wanted;
            }
        }
        layout.zones = budget.zones(shares, layout.zones);
        layout.spill = (shares[ZONED].reserved > 0).into();
        Ok((layout, spare))
    }

    /// The scene's TLAS for the frame about to record. Its storage is made the first time a
    /// slot has been handed out or a producer entry or proxy is set, and made again, for the
    /// frame's build to fill anew, when what the scene holds has outgrown its layout or its cell
    /// partitions, its pool's classes or size change, or its entries' instances move. It is made
    /// smaller where memory allows, or given back by a scene that holds nothing, only after
    /// [`GIVE_BACK_FRAMES`] updates, so that a scene that empties and fills again keeps it.
    pub(crate) fn tlas(
        &mut self,
        device: &Device,
        fif: u32,
        producers: bool,
    ) -> Result<Option<Tlas>> {
        if device.caps().cluster.max_partitions == 0 {
            // Without a TLAS too, an instance index past the slots is a producer entry's.
            self.layout.slots = self.slot_partition.len() as u32;
            return Ok(None);
        }
        let empty = self.slots_end == 0
            && !producers
            && self.proxy_live.count == 0
            && self.light_live.count == 0;
        let shrinks = self.spare >= GIVE_BACK_FRAMES;
        if empty && (shrinks || self.storage.is_none()) {
            if let Some(s) = self.storage.take() {
                self.rebuild |= s.built.is_some();
                self.list = None;
                self.layout = Layout::default();
            }
            self.spare = 0;
            return Ok(None);
        }
        let budget = self.budget(device);
        let (layout, spare) = self.wanted(budget, shrinks)?;
        self.spare = if (empty || spare) && !shrinks {
            self.spare + 1
        } else {
            0
        };
        let limits = self.limits(layout, self.partitions.len() as u32);
        let partitions = self.partition_table.gpu();
        let reserved = [self.producers.reserved, self.proxies.reserved];
        let fits = |s: &Storage| {
            s.limits == limits
                && s.layout == layout
                && s.classes == self.classes
                && s.partitions == partitions
                && s.reserved == reserved
        };
        if !self.storage.as_ref().is_some_and(fits) {
            // A build has filled a storage, this one or one it replaced that no build has
            // since: the slots' state holds what it wrote, which the next build drops. Before
            // any build there is nothing to drop.
            let filled = self.storage.as_ref().is_some_and(|s| s.built.is_some()) || self.rebuild;
            let same_pool =
                |s: &&Storage| s.layout.parts == layout.parts && s.classes == self.classes;
            let pooled = self.storage.as_ref().filter(same_pool);
            let pooled = pooled.and_then(|s| s.pooled);
            let mut storage = match self.create(device, limits, layout) {
                // The one it has does for as long again.
                Err(e) if shrinks && e.is_out_of_memory() => {
                    return self.tlas(device, fif, producers);
                }
                made => made?,
            };
            storage.pooled = pooled;
            self.rebuild = filled;
            self.storage = Some(storage);
            self.layout = layout;
        }
        if self.readback.is_none() {
            let blocks = device.gpu_malloc(MemoryKind::Readback, u64::from(fif), "PTLAS stats")?;
            self.readback = Some((blocks, SlotFrames::new(fif)));
        }
        let s = self.storage.as_ref().expect("made above");
        Ok(Some(Tlas(s.tlas.gpu().address().0)))
    }

    /// Gives the frame's writes and updates room for every slot of `blocks` awake blocks and every
    /// instance that is no slot's, once the scene has a PTLAS. Fails without device memory, changing
    /// nothing.
    pub(crate) fn fit_list(&mut self, device: &Device, blocks: u32) -> Result<()> {
        if let Some(room) = self.list_room(device, blocks)? {
            self.take_list(device, room);
        }
        Ok(())
    }

    /// The memory that [`Self::fit_list`] takes for `blocks`, for [`Self::take_list`]: none where
    /// the list has the room it should have.
    pub(crate) fn list_room(&self, device: &Device, blocks: u32) -> Result<Option<ListRoom>> {
        let Some(s) = &self.storage else {
            return Ok(None);
        };
        let slots = blocks * SLOT_BLOCK;
        let others = s.limits.instances - s.layout.slots;
        let strides = if s.in_place {
            [device.ptlas_named_stride(); 2]
        } else {
            [PtlasArgs::Write, PtlasArgs::Update].map(|a| device.ptlas_args_stride(a))
        }
        .map(|bytes| bytes / 4);
        let shape = ListShape {
            slots,
            others,
            strides,
        };
        if self.list.as_ref().is_some_and(|l| l.shape == shape) {
            return Ok(None);
        }
        let [write, update] = strides.map(u64::from);
        let words = (write * (u64::from(slots) + u64::from(others))).next_multiple_of(update);
        let name = "PTLAS writes and updates";
        let words = u32::try_from(words).map_err(|_| Error::Capacity {
            what: name,
            capacity: u32::MAX,
        })?;
        let held = (self.list.as_ref()).filter(|l| l.memory.capacity() <= words);
        let (room, list) = match held {
            Some(l) => (l.memory.room(device, words)?, None),
            None => {
                let memory = Column::new(device, MemoryPriority::Normal, name, false)?;
                (memory.room(device, words)?, Some(memory))
            }
        };
        Ok(Some(ListRoom {
            list,
            room,
            words,
            shape,
        }))
    }

    /// Gives the list `room`, from [`Self::list_room`].
    pub(crate) fn take_list(&mut self, device: &Device, room: ListRoom) {
        let held = self.list.take().map(|l| l.memory);
        let memory = (room.list.or(held)).expect("room is for the list held or for its own");
        memory.grow_with(device, room.room, room.words, &mut []);
        self.list = Some(WriteList {
            memory,
            shape: room.shape,
        });
    }

    fn create(&self, device: &Device, limits: PtlasLimits, layout: Layout) -> Result<Storage> {
        let desc = desc(limits);
        let sizes = device.rtas_sizes(&desc);
        let mut blocks = Vec::new();
        let mut block = |bytes: u64, name: &str| -> Result<GpuPtr<u8>> {
            let a = scene_malloc::<u8>(device, MemoryPriority::Normal, bytes.max(16), name)?;
            let gpu = a.gpu();
            blocks.push(a);
            Ok(gpu)
        };
        let words = |block: &mut dyn FnMut(u64, &str) -> Result<GpuPtr<u8>>,
                     n: u64,
                     name: &str|
         -> Result<GpuPtr<u32>> { Ok(block(4 * n, name)?.cast()) };
        let partitions = u64::from(limits.partitions);
        let cells = u64::from(limits.partitions - layout.zones - layout.spill);
        let parts = u64::from(layout.parts);
        let zones = u64::from(layout.zones);
        let stride = |a| u64::from(device.ptlas_args_stride(a));
        let tlas = scene_malloc::<u8>(device, MemoryPriority::High, sizes.result_max, "PTLAS")?;
        let own = device.ptlas_instances(&desc, tlas.gpu().address());
        let translates = block(
            stride(PtlasArgs::Translate) * partitions,
            "PTLAS translations",
        )?;
        let commands = block(
            u64::from(device.rtas_args_stride(RtasOp::Ptlas)) * 3,
            "PTLAS commands",
        )?;
        let command_count = words(&mut block, 1, "PTLAS command count")?;
        let state = words(&mut block, cells + zones + 2, "partition state")?;
        let buckets = words(&mut block, u64::from(DISTANCE_BUCKETS), "PTLAS buckets")?;
        let counters = words(&mut block, u64::from(COUNTERS), "PTLAS counters")?;
        let pool_state = words(&mut block, u64::from(kernels::POOL_STATE), "pool state")?;
        // A stretch listed for a class holds one of its runs, so the pool bounds how many there are.
        let mut free = 0;
        let classes: Vec<PoolClassGpu> = self
            .classes
            .iter()
            .map(|&size| {
                let room = (layout.parts / size).min(kernels::FREE_RUNS);
                let c = PoolClassGpu { size, free, room };
                free += room;
                c
            })
            .collect();
        let mut class_table = device.gpu_malloc::<PoolClassGpu>(
            MemoryKind::Upload,
            classes.len().max(1) as u64,
            "pool classes",
        )?;
        class_table.as_mut_slice().expect("upload is mapped")[..classes.len()]
            .copy_from_slice(&classes);
        let part_free = words(&mut block, parts.div_ceil(32), "pool free marks")?;
        let free_runs = size_of::<FreeRunGpu>() as u64 * u64::from(free);
        let free_runs = block(free_runs, "pool free runs")?.cast();
        let cuts = classes.len() as u64 * u64::from(kernels::RUN_CUTS);
        let run_cuts = block(size_of::<RunCutGpu>() as u64 * cuts, "pool cuts")?.cast();
        let per_bucket = self.classes.len() as u64 * u64::from(GRANT_ROWS);
        let demand = words(&mut block, per_bucket, "run demand")?;
        let granted = words(&mut block, per_bucket, "runs granted")?;
        let claimed = words(&mut block, per_bucket, "runs claimed")?;
        let zone_table = words(&mut block, zones, "zone partition table")?;
        let zone_anchors = block(
            size_of::<ZoneAnchorGpu>() as u64 * zones,
            "zone partition anchors",
        )?
        .cast();
        let zone_frames = if layout.spill > 0 {
            words(&mut block, u64::from(layout.slots), "zone copies' frames")?.cast()
        } else {
            GpuPtr::NULL
        };
        let part_slots = words(&mut block, parts, "pool slots")?;
        let part_pixels = words(&mut block, 2 * parts, "pool pixels")?;
        let part_poses = block(size_of::<HeldPoseGpu>() as u64 * parts, "pool poses")?.cast();
        // In a frame a slot's near and far runs each may go and be taken, a run's instances are
        // named and written at most once each, and what is left over of each of the three stretches
        // a resized run is named, written and nulled in takes a job.
        let runs = (self.classes.first())
            .map_or(0, |&least| parts / u64::from(least))
            .min(4 * u64::from(layout.slots));
        let jobs = 2 * parts.div_ceil(u64::from(kernels::JOB_INSTANCES)) + 3 * runs;
        let run_jobs = block(size_of::<RunJobGpu>() as u64 * jobs, "run jobs")?.cast();
        let run_args = words(&mut block, 3, "run job grid")?;
        let met_words = limits.instances.div_ceil(4);
        let met = words(&mut block, u64::from(met_words), "instances hit")?;
        let record = PtlasGpu {
            partitions: self.partition_table.gpu(),
            partition_state: state,
            buckets,
            counters,
            instances: own.unwrap_or(GpuPtr::NULL),
            translates,
            commands,
            command_count,
            pool_state,
            classes: class_table.gpu(),
            part_free,
            free_runs,
            run_cuts,
            demand,
            granted,
            claimed,
            zone_table,
            zone_anchors,
            run_jobs,
            run_args,
            met,
            zone_pool: layout.zones,
            partition_count: cells as u32,
            global_capacity: self.global_copies,
            class_count: classes.len() as u32,
            met_words,
            _pad: 0,
        };
        let mut gpu = device.gpu_malloc::<PtlasGpu>(MemoryKind::Upload, 1, "PTLAS tables")?;
        gpu.as_mut_slice().expect("upload is mapped")[0] = record;
        let bytes = [tlas.size()]
            .into_iter()
            .chain(blocks.iter().map(Allocation::size))
            .sum();
        Ok(Storage {
            limits,
            layout,
            classes: self.classes.clone(),
            partitions: record.partitions,
            reserved: [self.producers.reserved, self.proxies.reserved],
            tlas,
            in_place: own.is_some(),
            bytes,
            record: gpu,
            _class_table: class_table,
            _blocks: blocks,
            commands,
            command_count,
            counters,
            part_slots,
            run_args: run_args.cast(),
            zone_frames,
            met,
            met_words,
            part_pixels,
            part_poses,
            part_poses_before: None,
            built: None,
            pooled: None,
        })
    }

    /// Scratch bytes a build of the frame's PTLAS needs.
    pub(crate) fn scratch_bytes(&self, device: &Device) -> u64 {
        self.storage
            .as_ref()
            .map_or_default(|s| device.rtas_sizes(&desc(s.limits)).scratch)
    }

    /// Scatter records of the partitions changed since the last frame submitted.
    pub(crate) fn partition_records(
        &self,
        device: &Device,
        window: &UploadWindow,
        seq: &AtomicU64,
    ) -> Result<Vec<Record>> {
        self.changed
            .iter()
            .map(|&p| {
                let part = &self.partitions[p as usize];
                let value = PartitionGpu {
                    cell: part.cell.to_array(),
                    count: part.count,
                };
                let src = window.put(device, &value)?;
                let dst = self.partition_table.gpu().offset(u64::from(p));
                Ok(Record::values(
                    seq.fetch_add(1, Ordering::Relaxed),
                    dst,
                    src,
                    1,
                ))
            })
            .collect()
    }

    /// The figures of `frame`, which has completed; None when it built nothing here.
    pub(crate) fn figures(&self, frame: u64) -> Option<PtlasFigures> {
        let s = self.storage.as_ref()?;
        let (blocks, written) = self.readback.as_ref()?;
        let c = &blocks.as_slice().expect("readback is mapped")[written.get(frame)?];
        let slots = 4 * u64::from(self.slot_table.capacity());
        let list = (self.list.as_ref()).map_or(0, |l| 4 * u64::from(l.memory.capacity()));
        let tables = self.partition_table.size() + slots + list;
        Some(PtlasFigures {
            frame,
            counters: *c,
            partitions: (self.partitions.len() - self.free.len()) as u32,
            bytes: s.bytes + tables,
        })
    }

    /// Sizes the pool by what a completed frame's runs asked of it (`figures`): it grows to what
    /// they took and were refused, and shrinks to what they hold and were refused once that has
    /// stayed under half the pool for [`SHRINK_FIGURES`] figures in a row and takes enough of the
    /// PTLAS ([`SHRINK_SHARE`]). Steers the adaptive budget by the pool instances held of the
    /// pool's cap, or of the room the device leaves it, and, once the pool is there, the runs
    /// refused. Grows the zone partitions where a node found none free, and the run state table
    /// before its copies fill it; keeps the box of the zone copies' positions for the next grid.
    /// Only the frames of the PTLAS the scene has now size its zone partitions, and only those with
    /// the pool it has now size that: others in flight when it was made, or when the pool was last
    /// told to shrink, count what the one before held and refused.
    pub(crate) fn steer(&mut self, figures: &PtlasFigures) {
        let at = |first| Vec3::from_array(figures.counters3(first).map(unordered));
        let (lo, hi) = (at(kernels::COUNTER_BOX_LO), at(kernels::COUNTER_BOX_HI));
        // The box holds the copies placed before the frame was recorded, wherever they are now.
        self.zone_regions
            .retain(|_, (_, r)| r.recorded.is_none_or(|at| at > figures.frame));
        self.zone_box = lo.cmple(hi).all().then(|| {
            let whole = |first| IVec3::from_array(figures.counters3(first).map(|c| c as i32));
            let cell = whole(kernels::COUNTER_ZONE_CELL);
            let corner = whole(kernels::COUNTER_ZONE_ORIGIN);
            (cell, corner.as_vec3() + lo, corner.as_vec3() + hi)
        });
        let since = |first: Option<u64>| first.is_some_and(|first| figures.frame >= first);
        let shrunk = self.pool < self.layout.parts;
        let own_zones = !shrunk && since(self.storage.as_ref().and_then(|s| s.built));
        let own_pool = !shrunk && since(self.storage.as_ref().and_then(|s| s.pooled));
        let failed = figures.counter(kernels::COUNTER_ZONES_FAILED);
        if own_zones && failed > 0 {
            self.zone_pool = self.zone_pool.max(self.layout.zones.saturating_mul(2));
        }
        self.zone_cut = figures
            .counter(kernels::COUNTER_ZONE_PARTITIONS)
            .saturating_add(failed);
        let states_refused = figures.counter(kernels::COUNTER_STATES_REFUSED);
        let states = figures.counter(kernels::COUNTER_STATES);
        let states = states.saturating_add(states_refused);
        self.run_state_room = if states.saturating_add(states / 8) > self.run_states.capacity() {
            with_quarter(states)
        } else {
            0
        };
        let parts = figures.counter(kernels::COUNTER_PARTS);
        self.runs.read(figures.frame, parts);
        let zoned = figures.counter(kernels::COUNTER_ZONED);
        self.zones.read(figures.frame, parts.saturating_add(zoned));
        if !own_pool {
            return;
        }
        let cap = self.part_cap.min(self.pool_room);
        let held = figures.counter(kernels::COUNTER_POOL_HELD);
        let refused = figures.counter(kernels::COUNTER_POOL_REFUSED);
        let wanted = figures
            .counter(kernels::COUNTER_POOL_BUMP)
            .saturating_add(refused);
        if wanted > self.pool {
            self.pool = pool_for(wanted, cap);
        }
        let asked = held.saturating_add(refused);
        let needed = pool_for(asked, cap);
        let instances = self.layout.slots + self.layout.parts;
        let less = self.pool.saturating_sub(needed);
        self.shrinking = if asked < self.pool / 2 && less >= instances / SHRINK_SHARE {
            self.shrinking + 1
        } else {
            0
        };
        if self.shrinking >= SHRINK_FIGURES {
            self.pool = needed;
            self.shrinking = 0;
        }
        let refused = if self.layout.parts >= cap {
            figures.counter(kernels::COUNTER_RUNS_REFUSED)
        } else {
            0
        };
        self.throttle.steer(held, cap, refused);
    }

    /// What pixel chains' measures and the cut limits of meshes with elements divide by
    /// (`SceneRoot::part_throttle`).
    pub(crate) fn throttle(&self) -> f32 {
        self.throttle.factor
    }

    /// Records this frame's PTLAS work after the scene's tables and transforms are final.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        device: &Device,
        window: &UploadWindow,
        list: &mut CommandList<'_>,
        p: &Pipelines,
        k: &PtlasPipelines,
        f: &FrameInputs,
        scratch: GpuAddress,
    ) -> Result<()> {
        let last_pixels = self.pixels(self.half ^ 1);
        if self.storage.is_none() {
            return Ok(());
        }
        // Zone copies take the zone tree's partitions, over a grid that covers their positions.
        let zones = self.has_zones();
        if zones {
            self.fit_grid(device, f)?;
        }
        for (_, r) in self.zone_regions.values_mut() {
            r.recorded.get_or_insert(f.frame);
        }
        let records = self.list.as_ref().expect("made with the storage");
        let (writes, updates) = (records.memory.gpu().cast(), records.updates().cast());
        let (write_capacity, update_capacity) = (records.writes(), records.shape.slots);
        let s = self.storage.as_ref().expect("checked above");
        let (limits, layout, built, in_place, ptlas, tlas) = (
            s.limits,
            s.layout,
            s.built.is_some(),
            s.in_place,
            s.record.gpu(),
            s.tlas.gpu(),
        );
        if !built {
            log::debug!(
                "frame {} builds a new PTLAS: {} instances, {} of them the pool's, in {} \
                 partitions, {} MiB with its tables",
                f.frame,
                limits.instances,
                layout.parts,
                limits.partitions,
                s.bytes >> 20
            );
        }
        let (commands, command_count, counters) = (s.commands, s.command_count, s.counters);
        let run_args = s.run_args;
        let cells = limits.partitions - layout.zones - layout.spill;
        let classes = s.classes.len() as u32;
        // A new storage takes every partition's translation and every set proxy, as a rebase
        // does.
        let anew = f.rebased || !built;
        let mut jobs: Vec<TranslateJob> = if anew {
            (0..cells)
                .filter(|&i| self.partitions[i as usize].count > 0)
                .collect::<Vec<_>>()
        } else {
            self.assigned.iter().copied().collect()
        }
        .into_iter()
        .map(|i| TranslateJob {
            translation: partition_translation(
                self.partitions[i as usize].cell.to_array(),
                f.origin_cell.to_array(),
                f.cell_log2,
            ),
            partition: i,
        })
        .collect();
        if !built {
            // The spill partition stays at the render origin.
            let first = cells + layout.zones;
            jobs.extend((first..first + layout.spill).map(|partition| TranslateJob {
                translation: [0.0; 3],
                partition,
            }));
        }
        let translate_jobs = if jobs.is_empty() {
            GpuPtr::NULL
        } else {
            let (src, out) = window.slice::<TranslateJob>(device, jobs.len() as u32)?;
            out.copy_from_slice(&jobs);
            src
        };
        // A proxy cleared past the ones the layout holds has no instance there to disable.
        let held = [self.proxies.reserved, self.lights.reserved];
        let mut proxies: Vec<u32> = (self.proxy_dirty.iter().copied())
            .filter(|&job| job & !LIGHT_JOB < held[usize::from(job & LIGHT_JOB != 0)])
            .collect();
        if anew {
            proxies.extend(self.proxy_live.ids());
            proxies.extend(self.light_live.ids().map(|i| LIGHT_JOB | i));
            proxies.sort_unstable();
            proxies.dedup();
        }
        let proxy_jobs = if proxies.is_empty() {
            GpuPtr::NULL
        } else {
            let (src, out) = window.slice::<u32>(device, proxies.len() as u32)?;
            out.copy_from_slice(&proxies);
            src
        };
        let grid = self.grid.as_ref().filter(|_| zones);
        // A grid that replaces the last with the same numbering keeps the nodes they share, which
        // a new PTLAS starts without.
        let before = self.grid_before.as_ref().filter(|_| zones && built);
        let flags = if f.rebased { kernels::PTLAS_REBASE } else { 0 }
            | if grid.is_some_and(|g| g.fresh) {
                kernels::PTLAS_ZONES_ANEW
            } else if before.is_some() {
                kernels::PTLAS_ZONES_REGRID
            } else {
                0
            }
            | match (built, self.rebuild) {
                (true, _) => 0,
                (false, false) => kernels::PTLAS_FIRST,
                (false, true) => kernels::PTLAS_REBUILD,
            };
        let root = PtlasRoot {
            scene: f.scene,
            ptlas,
            writes,
            updates,
            write_capacity,
            update_capacity,
            slots: self.slots_end,
            budget: f.budget,
            flags,
            proxies: self.proxy_live.count + self.light_live.count,
            translate_jobs,
            translate_count: jobs.len() as u32,
            proxy_job_count: proxies.len() as u32,
            proxy_jobs,
            pending: f.pending,
            slot_partition: self.slot_table.gpu(),
            proxy_blas: f.proxy_blas.0,
            last_pixels,
            zone_counts: grid.map_or(GpuPtr::NULL, |g| g.counts.gpu()),
            zones: grid.map_or(GpuPtr::NULL, |g| g.zones.gpu()),
            zones_before: before.map_or(GpuPtr::NULL, |g| g.zones.gpu()),
            grid: window.put(
                device,
                &grid.map_or_else(Zeroable::zeroed, |g| g.shape.gpu()),
            )?,
            grid_before: match before {
                Some(g) => window.put(device, &g.shape.gpu())?,
                None => GpuPtr::NULL,
            },
            _pad0: 0,
        };
        let nodes = grid.map_or(0, |g| g.shape.nodes);
        let root = window.put_root(device, &root)?;
        let groups = |n: u32| thread_grid(n);
        let step = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let owners = cells + 1;
        let cleared = [
            cells + layout.zones + 2,
            DISTANCE_BUCKETS,
            COUNTERS,
            kernels::POOL_STATE,
            classes * GRANT_ROWS,
            layout.parts,
            nodes,
            if zones && !built { layout.slots } else { 0 },
            if built { 0 } else { s.met_words },
        ]
        .into_iter()
        .max()
        .unwrap_or_default();
        list.begin_pass("ptlas", false);
        let tlas = tlas.address();
        if in_place && !built {
            list.clear_ptlas(&desc(limits), tlas);
        }
        list.dispatch(p.get(k.clear), root, groups(cleared));
        step(list);
        if before.is_some() {
            list.dispatch(p.get(k.zone_regrid), root, groups(nodes));
            step(list);
        }
        let made = |by: &[[PipelineId; 2]; 2]| by[usize::from(zones)][usize::from(f.masked)];
        let (want, emit) = (made(&k.want), made(&k.emit));
        list.dispatch_indirect(p.get(want), root, f.awake);
        if f.producers > 0 {
            list.dispatch(p.get(k.producer_want), root, groups(f.producers));
        }
        if !proxies.is_empty() {
            list.dispatch(p.get(k.proxy_write), root, groups(proxies.len() as u32));
        }
        if classes > 0 {
            let words = layout.parts.div_ceil(32);
            list.dispatch(p.get(k.find_free), root, groups(words));
        }
        step(list);
        if classes > 0 {
            list.dispatch(p.get(k.grant), root, [1, 1, 1]);
        }
        if zones {
            list.dispatch(p.get(k.zone_allocate), root, groups(nodes));
            step(list);
            list.dispatch_indirect(p.get(k.settle), root, f.awake);
            step(list);
        }
        list.dispatch(p.get(k.cutoff), root, [1, 1, 1]);
        step(list);
        list.dispatch(p.get(k.admit), root, groups(owners));
        step(list);
        list.dispatch_indirect(p.get(emit), root, f.awake);
        if f.producers > 0 {
            list.dispatch(p.get(k.producer_emit), root, groups(f.producers));
        }
        if !jobs.is_empty() {
            list.dispatch(p.get(k.translate), root, groups(jobs.len() as u32));
        }
        step(list);
        if self.holds_runs() {
            list.dispatch(p.get(k.run_grid), root, [1, 1, 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
            let write_runs = k.write_runs[usize::from(f.masked)];
            list.dispatch_indirect(p.get(write_runs), root, run_args);
            step(list);
        }
        list.dispatch(p.get(k.commands), root, [1, 1, 1]);
        list.barrier(
            Stages::COMPUTE,
            Stages::AS_BUILD | Stages::TRANSFER,
            Hazards::empty(),
        );
        list.rtas_execute(
            &desc(limits),
            &RtasIo {
                args: commands.address(),
                count: command_count,
                dst_implicit: tlas,
                dst_addresses: GpuPtr::NULL,
                dst_sizes: GpuPtr::NULL,
                scratch,
                src: if built || in_place {
                    tlas
                } else {
                    GpuAddress(0)
                },
            },
        );
        let (blocks, written) = self.readback.as_mut().expect("made with the storage");
        let at = blocks.gpu().offset(written.slot(f.frame) as u64);
        list.copy(at.cast(), counters.cast(), u64::from(4 * COUNTERS));
        written.set(f.frame);
        list.end_pass();
        Ok(())
    }

    /// Takes what `frame`'s update wrote and its build, if it recorded one, as done: its list was
    /// submitted. The next frame writes and builds what one that never was did.
    pub(crate) fn submitted(&mut self, frame: u64) {
        self.tables_submitted();
        self.changed.clear();
        let built = |(_, written): &(_, SlotFrames)| written.get(frame).is_some();
        if !self.readback.as_ref().is_some_and(built) {
            return;
        }
        self.half ^= 1;
        self.assigned.clear();
        self.proxy_dirty.clear();
        let zones = self.has_zones();
        if let Some(s) = self.storage.as_mut() {
            s.built.get_or_insert(frame);
            s.pooled.get_or_insert(frame);
        }
        if let Some(g) = self.grid.as_mut().filter(|_| zones) {
            g.fresh = false;
        }
        // The GPU frees the grid replaced once the frame's work is done.
        self.grid_before = None;
        self.rebuild = false;
    }

    /// Makes the zone grid where the scene has none, and again where the zone copies have left it
    /// or fill too little of it: over where the CPU placed them and the box of their positions the
    /// last frame read back, so none is placed outside it before a frame has read it back. A grid
    /// that keeps the leaves' numbering keeps the nodes it shares with the last one recorded.
    fn fit_grid(&mut self, device: &Device, f: &FrameInputs) -> Result<()> {
        let size = (1u64 << f.cell_log2) as f64;
        let placed = self
            .zone_regions
            .values()
            .map(|(_, r)| r.world(f.cell_log2));
        let seen = self.zone_box.map(|(cell, lo, hi)| {
            let corner = cell.as_dvec3() * size;
            (corner + lo.as_dvec3(), corner + hi.as_dvec3())
        });
        let target = placed
            .chain(seen)
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
        // With no zone copy placed there is nothing to cover; a first grid covers the render
        // origin's cell's corner.
        let Some((lo, hi)) = target.or_else(|| {
            let p = f.origin_cell.as_dvec3() * size;
            self.grid.is_none().then_some((p, p))
        }) else {
            return Ok(());
        };
        // The kernels find a copy's leaf from its position relative to the grid's corner in f32.
        let slack = DVec3::splat((hi - lo).max_element() * ZONE_ROUNDING);
        let now = self.grid.as_ref().map(|g| &g.shape);
        let Some((shape, kept)) = ZoneShape::fit(now, lo - slack, hi + slack, f.cell_log2) else {
            return Ok(());
        };
        let fresh = !kept || self.grid.as_ref().is_some_and(|g| g.fresh);
        let grid = ZoneGrid::new(device, shape, fresh)?;
        let replaced = self.grid.replace(grid);
        // A grid no frame recorded holds no node to carry over, and leaves the one before it.
        if fresh {
            self.grid_before = None;
        } else if self.grid_before.is_none() {
            self.grid_before = replaced;
        }
        Ok(())
    }
}

/// What one frame's PTLAS work reads from the frame.
pub(crate) struct FrameInputs {
    pub(crate) scene: GpuPtr<crate::SceneRoot>,
    /// The grid over the scene's awake blocks of slots.
    pub(crate) awake: GpuPtr<DispatchArgs>,
    /// `PtlasRoot.pending`.
    pub(crate) pending: GpuPtr<PendingGpu>,
    pub(crate) origin_cell: IVec3,
    pub(crate) cell_log2: u32,
    pub(crate) rebased: bool,
    /// Entries of the scene's producer table.
    pub(crate) producers: u32,
    pub(crate) budget: u32,
    /// Some copy hides sections ([`SceneFeatures::SECTION_MASKS`]).
    pub(crate) masked: bool,
    /// The BLAS medium and light proxies trace; 0 while the scene has none.
    pub(crate) proxy_blas: GpuAddress,
    pub(crate) frame: u64,
}

fn desc(limits: PtlasLimits) -> RtasOpDesc {
    RtasOpDesc {
        op: RtasOp::Ptlas,
        mode: RtasMode::Implicit,
        flags: RtasFlags::FAST_TRACE,
        vertex_format: ClusterVertexFormat::F32x3,
        limits: RtasLimits::Ptlas(limits),
    }
}
fn spatial_order(assignments: &mut [SlotHome], points: &[(u32, Aabb)]) {
    let partition = |&(slot, _): &(u32, Aabb)| assignments[slot as usize];
    if points.iter().all(|p| partition(p) == partition(&points[0])) {
        return;
    }
    let mut lo = Vec3::from(points[0].1.min);
    let mut hi = lo;
    for &(_, p) in points {
        lo = lo.min(p.min.into());
        hi = hi.max(p.min.into());
    }
    let edge = (hi - lo).max_element();
    if edge == 0.0 {
        return;
    }
    let mut ids: Vec<_> = points.iter().map(partition).collect();
    ids.sort_unstable();
    let mut order: Vec<_> = points
        .iter()
        .map(|&(slot, p)| {
            let grid = (Vec3::from(p.min) - lo) / edge * ((1 << POSITION_BITS) - 1) as f32;
            (morton(grid.to_array().map(|v| v as u32)), slot)
        })
        .collect();
    order.sort_unstable();
    for ((_, slot), id) in order.into_iter().zip(ids) {
        assignments[slot as usize] = id;
    }
}

fn spatial_leaves(
    points: &mut [(u32, Aabb)],
    per: usize,
    existing: usize,
    spare: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut room = spare + existing - points.len().div_ceil(per);
    let mut work = std::collections::BinaryHeap::from([(points.len(), 0)]);
    let mut left_cost = Vec::new();
    while let Some(&(n, start)) = work.peek() {
        if n <= per && work.len() >= existing {
            break;
        }
        work.pop();
        let group = &mut points[start..start + n];
        let center = |b: &Aabb| (Vec3::from(b.min) + Vec3::from(b.max)) * 0.5;
        let mut centers = Aabb::EMPTY;
        for (_, b) in group.iter() {
            centers.extend(center(b).to_array());
        }
        let extent = Vec3::from(centers.max) - Vec3::from(centers.min);
        let axis = extent.max_position();
        group.sort_unstable_by(|(i, a), (j, b)| {
            center(a)[axis].total_cmp(&center(b)[axis]).then(i.cmp(j))
        });
        let mut bounds = Aabb::EMPTY;
        left_cost.clear();
        for (i, (_, b)) in group.iter().enumerate() {
            bounds.union(b);
            left_cost.push(area(bounds) * (i + 1) as f64);
        }
        // The children together can require one more partition than the parent.
        // Charge it here so every other pending split can still meet the hard limit.
        let extra = |i: usize| i.div_ceil(per) + (n - i).div_ceil(per) - n.div_ceil(per);
        let mut best = None;
        bounds = Aabb::EMPTY;
        for i in (1..n).rev() {
            bounds.union(&group[i].1);
            if extra(i) <= room {
                let cost = left_cost[i - 1] + area(bounds) * (n - i) as f64;
                let candidate = (cost, i.abs_diff(n - i), i);
                if best.is_none_or(|b| candidate < b) {
                    best = Some(candidate);
                }
            }
        }
        let i = best.expect("a split on a partition boundary always fits").2;
        room -= extra(i);
        work.push((i, start));
        work.push((n - i, start + i));
    }
    let mut leaves: Vec<_> = work
        .into_iter()
        .map(|(n, start)| start..start + n)
        .collect();
    leaves.sort_unstable_by_key(|r| r.start);
    leaves
}

fn area(b: Aabb) -> f64 {
    let [x, y, z] = (Vec3::from(b.max).as_dvec3() - Vec3::from(b.min).as_dvec3()).to_array();
    x * y + x * z + y * z
}
#[cfg(test)]
mod tests {
    use super::*;

    /// A grid grown for copies that spread keeps its numbering: every leaf the two grids share
    /// has the same world corner in both, which `zone_regrid` relies on to keep the nodes and the
    /// partitions they hold. Far from the world's origin the corner stays whole m, and one node
    /// holds the grid.
    #[test]
    fn a_grown_zone_grid_keeps_its_nodes_where_they_were() {
        const CELL_LOG2: u32 = 8;
        let far = DVec3::new(3.0e6, -20.0, -7.5e5);
        let (first, kept) =
            ZoneShape::fit(None, far, far + DVec3::new(300.0, 30.0, 200.0), CELL_LOG2).unwrap();
        assert!(!kept);
        let wider = (
            far - DVec3::new(100.0, 0.0, 100.0),
            far + DVec3::new(500.0, 30.0, 400.0),
        );
        let (grown, kept) = ZoneShape::fit(Some(&first), wider.0, wider.1, CELL_LOG2).unwrap();
        assert!(kept, "{first:?} -> {grown:?}");
        let world = |s: &ZoneShape, leaf: I64Vec3| {
            let corner = s.cell.as_i64vec3() * (1 << CELL_LOG2) + s.corner.as_i64vec3();
            corner + (leaf - s.base.as_i64vec3()) * s.numbering.edge()
        };
        let lo = first.base.as_i64vec3().max(grown.base.as_i64vec3());
        let hi = (first.base + first.dims.as_ivec3()).min(grown.base + grown.dims.as_ivec3());
        assert!(lo.cmplt(hi.as_i64vec3()).all());
        for leaf in [lo, hi.as_i64vec3() - 1] {
            assert_eq!(world(&first, leaf), world(&grown, leaf), "leaf {leaf}");
        }
        for s in [first, grown] {
            let (l, h) = s.numbering.leaves(far, far);
            let (base, end) = (
                s.base.as_i64vec3(),
                (s.base + s.dims.as_ivec3()).as_i64vec3(),
            );
            assert!(
                l.cmpge(base).all() && h.cmplt(end).all(),
                "the grid holds the copies"
            );
            assert!(s.corner.cmpge(IVec3::ZERO).all() && s.corner.cmplt(IVec3::splat(256)).all());
            assert_eq!(zone_dims(s.base, s.dims, s.top), UVec3::ONE);
        }
        assert_eq!(
            ZoneShape::fit(Some(&grown), wider.0, wider.1, CELL_LOG2),
            None
        );
    }

    /// A grid over copies as far apart as the kernels count them holds no more leaves than any
    /// other, and its kernels' arithmetic stays in i32.
    #[test]
    fn a_zone_grid_covers_copies_as_far_apart_as_they_count() {
        let reach = DVec3::splat(kernels::ZONE_REACH.into());
        let (grid, _) = ZoneShape::fit(None, -reach, reach, 8).unwrap();
        assert!(f64::from(grid.dims.element_product()) <= ZONE_LEAVES);
        let across = grid.dims.as_i64vec3() * grid.numbering.edge();
        assert!(across.max_element() < i32::MAX.into(), "{across} m");
    }

    /// Whatever fits a device, the PTLAS stays within its partitions and instances, and a pool has a
    /// zone partition.
    #[test]
    fn zone_copies_stay_within_the_devices_partitions() {
        for (max, cells, slots) in [
            (18, 0, 1),
            (18, 0, 40_000),
            (200, 100, 40_000),
            (5_000, 2_000, 3_000_000),
            (1 << 24, 2_000, 3_000_000),
            (1 << 24, 2_000, 1 << 24),
        ] {
            let budget = Budget {
                max,
                copies: 16,
                instances: 1 << 24,
            };
            let shares = [Share::default(); TAKERS];
            let shares = budget.take(shares, PARTITIONS, cells).unwrap();
            let shares = budget.take(shares, ZONED, slots.min(1000)).unwrap();
            let room = budget.pool(shares, slots);
            assert!(slots + room <= budget.instances);
            let zones = budget.zones(shares, 1 << 24);
            assert!(16 + shares[PARTITIONS].reserved + zones < max);
            assert!(
                room == 0 || zones > 0,
                "{max}: no zone partition for a pool"
            );
        }
        let shares = [Share::default(); TAKERS];
        let full = Budget {
            max: 16,
            copies: 16,
            instances: u32::MAX,
        };
        assert!(full.take(shares, ZONED, 1).is_err());
    }

    /// The classes waste no more, in proportion to each size, than any other choice of as many
    /// classes that holds every size.
    #[test]
    fn run_classes_waste_the_least() {
        let waste = |sizes: &[u32], classes: &[u32]| -> f64 {
            sizes
                .iter()
                .map(|&s| {
                    let c = classes.iter().find(|&&c| c >= s).expect("a class holds it");
                    f64::from(*c) / f64::from(s) - 1.0
                })
                .sum()
        };
        let mut seed = 7u64;
        for _ in 0..50 {
            let sizes: BTreeSet<u32> = (0..10)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    1 + (seed >> 33) as u32 % 200
                })
                .collect();
            let list: Vec<u32> = sizes.iter().copied().collect();
            let got = classes_of(&sizes, 3);
            assert_eq!(got.last(), list.last());
            let largest = list.len() - 1;
            let mut least = f64::INFINITY;
            for a in 0..largest {
                for b in a + 1..largest {
                    least = least.min(waste(&list, &[list[a], list[b], list[largest]]));
                }
            }
            let w = waste(&list, &got);
            assert!(
                w <= least + 1e-9,
                "{got:?} wastes {w}, {least} at best, of {list:?}"
            );
        }
    }

    #[test]
    fn spatial_split_can_spend_a_partition_to_separate_an_outlier() {
        let mut points = [0., 1., 2., 3., 4., 100.].map(|x| {
            (
                x as u32,
                Aabb {
                    min: [x, 0., 0.],
                    max: [x + 1., 1., 1.],
                },
            )
        });
        assert_eq!(spatial_leaves(&mut points, 3, 2, 1), [0..2, 2..5, 5..6]);
        assert_eq!(spatial_leaves(&mut points, 3, 2, 0), [0..3, 3..6]);
    }

    /// Skinned copies and cell partitions that fit a device together are taken in either
    /// order: the one that doubled past its use gives the room back when the other needs it.
    #[test]
    fn what_fits_the_devices_partitions_is_taken_in_any_order() {
        let budget = Budget {
            max: 65_536,
            copies: 4096,
            instances: u32::MAX,
        };
        let grow = |mut shares: [Share; TAKERS], which: usize, to: u32| {
            let mut used = shares[which].used;
            while used < to {
                used = to.min(used.max(1) * 2);
                shares = budget.take(shares, which, used).unwrap();
            }
            shares
        };
        // 512 producer entries are in use throughout.
        let mut none = [Share::default(); TAKERS];
        none[PRODUCERS] = Share {
            used: 512,
            reserved: 512,
        };
        let skinned = grow(none, SKINNED, 12_001);
        assert_eq!(skinned[SKINNED].reserved, 16_384);
        // The partitions fit beside the skinned copies in use, not beside those reserved.
        let both = budget.take(skinned, PARTITIONS, 45_000).unwrap();
        let exact = |used| Share {
            used,
            reserved: used,
        };
        let all = [45_000, 12_001, 0, 0, 512, 0];
        assert_eq!(both, all.map(exact));
        let other = grow(grow(none, PARTITIONS, 45_000), SKINNED, 12_001);
        for shares in [both, other] {
            assert_eq!(shares.map(|s| s.used), all);
            assert!(budget.total(shares.map(|s| s.reserved)) <= 65_536);
        }
        // One skinned copy, medium proxy, light proxy or producer entry more than the device
        // leaves beside what is in use.
        let left = 65_536 - budget.total(both.map(|s| s.used));
        let most = 12_001 + left as u32;
        assert!(budget.take(both, SKINNED, most).is_ok());
        assert!(budget.take(both, SKINNED, most + 1).is_err());
        assert!(budget.take(both, PROXIES, left as u32 + 1).is_err());
        assert!(budget.take(both, LIGHTS, left as u32 + 1).is_err());
        assert!(budget.take(both, PRODUCERS, 512 + left as u32).is_ok());
        assert!(budget.take(both, PRODUCERS, 512 + left as u32 + 1).is_err());
    }
}
