//! Caustics: what photons start from each frame, built in the scene pass; the scene's
//! real-time grid of what they deposit and its resolve; and a reference view's photon map.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, DispatchArgs, GpuPtr, Hazards, MemoryKind,
    PipelineJobs, Stages,
};
use orr_scene::{ClusterBlocks, LightTables, SceneRoot};

use crate::scene::{FRAME_SLOTS, Retired, Ring, SceneKernels, device_local};
use crate::shaders::caustics::AIM_CELLS;
use crate::shaders::caustics::{casters, resolve};
use crate::shaders::orr_scene::visibility::GRID_X;
use crate::shaders::types::{
    CausticStatsGpu, CausticsGpu, EmissiveSelection, EyeInterior, LightSetGpu, ListBlock,
    PhotonGpu, PhotonSourceGpu, RayList,
};
use crate::view::PHOTON_SLOTS;
use crate::world_cache::Turn;
use crate::{Error, KernelSet, job};

/// Counters the caustics keep on the GPU (`caustics`' `CAUSTIC_COUNTERS`).
const COUNTERS: u64 = 14;

/// `caustics`' `CAUSTICS_GRID` and `CAUSTICS_MAP`.
const CAUSTICS_GRID: u32 = 0;
const CAUSTICS_MAP: u32 = 1;

/// Threads per resolve workgroup and workgroups per dispatch row (`caustics/resolve`).
const RESOLVE_GROUP: u64 = 256;
const RESOLVE_ROW: u64 = 4096;

/// Threads per workgroup of the aim cells' kernels (`caustics/casters`' `AIM_GROUP`).
const AIM_GROUP: u32 = 256;

/// The grid of `groups` workgroups or more, in whole rows (`write_grid` in `visibility.slang`).
pub(crate) fn dispatch_grid(groups: u32) -> [u32; 3] {
    [groups.min(GRID_X), groups.div_ceil(GRID_X), 1]
}

/// Largest [`CausticSettings::capacity_log2`]: 1216 MiB of cells.
pub const MAX_CAUSTIC_CAPACITY_LOG2: u32 = 24;

/// Most photons a frame starts: rows of 4096 in one dispatch.
pub const MAX_PHOTONS: u32 = 4096 * 65535;

/// Caustics a scene's views share: photons each frame from its lights toward its caster surfaces
/// (smooth or slightly rough dielectrics and metals the cook ranks as casters, and producer
/// clusters of casting materials), deposited in a hash grid of
/// 2^[`capacity_log2`](Self::capacity_log2) cells of 76 B on voxels whose edge doubles with each
/// level, from 2^[`base_cell_log2`](Self::base_cell_log2) m within [`lod_scale`](Self::lod_scale) m
/// of the nearest focus of the scene's set; while the grid runs full the levels start coarser
/// ([`CausticStats::finest`]). Each cell keeps a running mean of the frames' irradiance.
///
/// Photons aim at the casters whose light the view sees: each caster cluster, of a producer or of a
/// copy's caster section, takes a share by its area, its distance from the nearest focus and the
/// light that a photon started from its voxel, whose edge is a share of that distance, brought to
/// the cells of the grid the view read in the last frames. About a tenth of the photons go by area
/// and distance alone, and every photon carries its flux over the density its caster was drawn at,
/// so the caustics converge to the same light however they aim. A frame starts as many photons as
/// it takes for [`cell_photons`](Self::cell_photons) to deposit in each occupied cell the view
/// read, by the share of the last frames' that deposited where it read: at most
/// [`photons`](Self::photons), and at least a sixteenth of them, which find caustics coming into
/// view.
///
/// The GPU skips the photons of most frames while the lights, the copies and what the photons meet
/// rest and the cells the view reads have settled: every eighth frame still starts them, which finds
/// a change that nothing else shows. The frames between leave the grid as it is.
///
/// At more frames a second than [`update_rate`](crate::WorldCacheSettings::update_rate), photons
/// start only in the frame after one that updates the world cache: as often as it updates, and in
/// another frame, so that the two don't add up in one. While lights or casters change, whose
/// caustics would trail behind, they start in every frame but those that update it after one that
/// didn't; surfaces that move otherwise, such as water, don't count. The first after a camera cut
/// start at once.
///
/// A scene holds the grid while it may hold a caster ([`orr_scene::SceneFeatures::CASTERS`]) and
/// `photons` is above 0. The scene pass that first finds both makes it, empty. The
/// pass that finds either gone gives it up with what its cells held: nothing deposits any more, so
/// the light they would lose over [`cell_lifetime`](Self::cell_lifetime) frames leaves at once, as
/// in a scene that never had a caster.
///
/// Through [`crate::SceneLighting::set_settings`], `photons`,
/// [`max_temporal_samples`](Self::max_temporal_samples), `cell_lifetime` and
/// [`jitter`](Self::jitter) take effect at the next frame and keep the grid. A new
/// `capacity_log2` reallocates it, and that or a new
/// `base_cell_log2` or `lod_scale` clears it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CausticSettings {
    /// The most photons a frame starts, at most [`MAX_PHOTONS`]; 0 turns caustics off, which
    /// leaves the light they carry to BSDF rays.
    pub photons: u32,
    /// The photons a frame aims to deposit in each occupied cell of the grid the view read in
    /// the last frames, above 0.
    pub cell_photons: f32,
    /// 3 to [`MAX_CAUSTIC_CAPACITY_LOG2`].
    pub capacity_log2: u32,
    /// Base voxel size as a power of two, meters.
    pub base_cell_log2: i32,
    /// The level of a point is $\log_2$ of its distance to the nearest focus over this, in m, at
    /// least twenty-four base cells, so every photon in a cell a point reads deposited there; a
    /// caster's share of the photons falls with the square of its distance from the nearest
    /// focus over it.
    pub lod_scale: f32,
    /// Frames without a deposit before a cell is evicted, at most 255: long enough that a cell's
    /// running mean has let go of its last deposit by then, which eviction otherwise takes from
    /// the light the cell gives. A cell that photons rarely reach stays longer while it keeps a long
    /// history.
    pub cell_lifetime: u32,
    /// Frames of history a cell keeps. Cells whose light is changing keep fewer, the more of what they
    /// measure from frame to frame is the change and not their photons' noise. While the lights and
    /// copies rest, cells that a photon reaches only now and then keep up to 128, and where nothing
    /// that photons meet moves either, the others up to 240.
    pub max_temporal_samples: f32,
    /// The share of a cell's edge each read's point jitters across, in [0, 1]: 1 blends
    /// neighboring cells over frames, 0 reads the cell holding the point.
    pub jitter: f32,
}

impl Default for CausticSettings {
    fn default() -> Self {
        Self {
            photons: 1 << 16,
            cell_photons: 16.0,
            capacity_log2: 20,
            base_cell_log2: -8,
            lod_scale: 2.0,
            cell_lifetime: 32,
            max_temporal_samples: 16.0,
            jitter: 1.0,
        }
    }
}

/// The caustics after one frame's resolve.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct CausticStats {
    /// Photons started from caster entries, as [`CausticSettings::cell_photons`] asks; 0 in a frame
    /// whose photons did not run, which leaves the rest as the slot's last frame whose did.
    pub started: u32,
    /// Photons that deposited.
    pub deposits: u32,
    /// Deposits whose cell's probe was full, so they were dropped.
    pub overflows: u32,
    /// Cells holding a key after the resolve.
    pub occupied: u32,
    /// Cells the resolve evicted.
    pub evicted: u32,
    /// Flux per fixed-point step of the frame's deposits.
    pub quantum: f32,
    /// The finest level the frame's reads and deposits took, whatever level a point's distance
    /// gives it: one coarser while more than half the grid is occupied, one finer again below
    /// 8%, each move held for longer than a cell's lifetime.
    pub finest: u32,
    /// Photons that deposited in a cell the view read in the last frames.
    pub seen: u32,
    /// Occupied cells the view read in the last frames.
    pub read: u32,
    /// Those of them a read first found too few frames ago to tell what they need, which ask
    /// for their share of every photon.
    pub fresh: u32,
}

pub(crate) fn check_settings(s: &CausticSettings) -> Result<(), Error> {
    if !(3..=MAX_CAUSTIC_CAPACITY_LOG2).contains(&s.capacity_log2) {
        return Err(Error::Settings("caustics capacity_log2 must lie in 3..=24"));
    }
    if s.photons > MAX_PHOTONS {
        return Err(Error::Settings(
            "caustics photons must be at most MAX_PHOTONS",
        ));
    }
    if !(s.cell_photons > 0.0 && s.cell_photons.is_finite()) {
        return Err(Error::Settings(
            "caustics cell_photons must be above 0 and finite",
        ));
    }
    if !(0.0..=1.0).contains(&s.jitter) {
        return Err(Error::Settings("caustics jitter must lie in [0, 1]"));
    }
    if s.cell_lifetime > 255 {
        return Err(Error::Settings(
            "caustics cell_lifetime must be at most 255",
        ));
    }
    // A point reads level-L cells from level L - 1 on, at least lod_scale x 2^(L - 1) from the
    // focus. A cell of edge base x 2^L is a column one edge square across its bucket's axis,
    // and along it the points whose tangent planes cross the center line in one voxel lie
    // within two edges either side of it, for any normal whose bucket it is, so the photons in
    // the cell a point reads, jittered across it, lie within (sqrt(27) + sqrt(1/2)) x base x 2^L
    // of it. Above 4 x (sqrt(27) + sqrt(1/2)) = 23.6 base cells they lie at level L - 2 or
    // coarser, whose deposits reach level L.
    if s.lod_scale.is_nan() || s.lod_scale < 24.0 * 2f32.powi(s.base_cell_log2) {
        return Err(Error::Settings(
            "caustics lod_scale must be at least twenty-four base cells",
        ));
    }
    Ok(())
}

pub(crate) struct CausticPipelines {
    aim: ComputePipeline,
    aim_sweep: ComputePipeline,
    pool: ComputePipeline,
    lists_weigh: ComputePipeline,
    lists_place: ComputePipeline,
    lists_finish: ComputePipeline,
    weigh: ComputePipeline,
    interiors: ComputePipeline,
    clear: ComputePipeline,
    heads: ComputePipeline,
    begin: ComputePipeline,
    resolve: ComputePipeline,
    sweep: ComputePipeline,
    finish: ComputePipeline,
}

impl CausticPipelines {
    pub(crate) fn new(jobs: &PipelineJobs, kernels: &KernelSet) -> Result<Self, Error> {
        Ok(Self {
            aim: job(jobs, kernels, &casters::MODULE, "aim")?,
            aim_sweep: job(jobs, kernels, &casters::MODULE, "aim_sweep")?,
            pool: job(jobs, kernels, &casters::MODULE, "pool")?,
            lists_weigh: job(jobs, kernels, &casters::MODULE, "lists_weigh")?,
            lists_place: job(jobs, kernels, &casters::MODULE, "lists_place")?,
            lists_finish: job(jobs, kernels, &casters::MODULE, "lists_finish")?,
            weigh: job(jobs, kernels, &casters::MODULE, "weigh")?,
            interiors: job(jobs, kernels, &casters::MODULE, "interiors")?,
            clear: job(jobs, kernels, &resolve::MODULE, "clear")?,
            heads: job(jobs, kernels, &resolve::MODULE, "heads")?,
            begin: job(jobs, kernels, &resolve::MODULE, "begin")?,
            resolve: job(jobs, kernels, &resolve::MODULE, "resolve")?,
            sweep: job(jobs, kernels, &resolve::MODULE, "sweep")?,
            finish: job(jobs, kernels, &resolve::MODULE, "finish")?,
        })
    }
}

/// The workgroups of a dispatch over `count` threads of the resolve's group size.
fn resolve_grid(count: u64) -> [u32; 3] {
    let groups = count.div_ceil(RESOLVE_GROUP);
    [
        groups.min(RESOLVE_ROW) as u32,
        groups.div_ceil(RESOLVE_ROW) as u32,
        1,
    ]
}

/// One scene's caustics: the photon source and the real-time grid.
pub(crate) struct Caustics {
    settings: CausticSettings,
    kernels: Arc<SceneKernels>,
    counters: Allocation<u32>,
    readback: Allocation<CausticStatsGpu>,
    source: Allocation<PhotonSourceGpu>,
    launches: Allocation<RayList>,
    /// Held while the scene passes find a caster with photons on.
    grid: Option<Grid>,
    /// The caster lists' CDFs and each position's aim cell: `producer_room` positions for the
    /// producers' lists, then `list_room` for the copies'. None without the grid.
    pool: Pool,
    producer_room: u32,
    list_room: u32,
    /// The caster lists' clusters in blocks, with room for the light tables of a scene pass
    /// that recorded the caustics.
    blocks: Blocks,
    /// For the scene's light tables at the last scene pass.
    per: PerEntry,
    roots: Ring<CausticsGpu>,
    caster_roots: Ring<casters::Root>,
    resolve_roots: Ring<resolve::Root>,
    clear: bool,
    /// The last scene pass emptied the grid.
    cleared: bool,
    /// Set by a view that starts over elsewhere, for the next frame's photons to run.
    cut: AtomicBool,
    /// Frame slots whose scene pass recorded the photon source.
    recorded: [bool; FRAME_SLOTS],
}

/// The cells of a scene's real-time grid, and the aim cells its photons start by.
struct Grid {
    checks: Allocation<u32>,
    accumulated: Allocation<[u32; 4]>,
    resolved: Allocation<[u32; 2]>,
    cell_photons: Allocation<f32>,
    history: Allocation<f32>,
    recent: Allocation<[u32; 2]>,
    noise: Allocation<[u32; 2]>,
    reads: Allocation<u32>,
    first_reads: Allocation<u32>,
    aim_checks: Allocation<u32>,
    aim: Allocation<[u32; 4]>,
}

/// Per position of the caster lists: its CDF and its cluster's aim cell.
struct Pool {
    cdf: Allocation<u32>,
    cells: Allocation<u32>,
}

impl Pool {
    fn new(device: &Device, clusters: u32) -> Result<Self, Error> {
        let n = u64::from(clusters);
        Ok(Self {
            cdf: device_local(device, n, "caster list cdf")?,
            cells: device_local(device, n, "caster list aim cells")?,
        })
    }
}

/// The most pool positions the copies' caster lists take, 128 MiB of CDF and aim cells: a
/// copy's list that finds no room keeps its cooked CDF (`casters`' `pool`).
const MAX_LIST_POSITIONS: u32 = 1 << 24;

/// The caster lists' clusters in blocks, and what each block adds to its entry's masses.
struct Blocks {
    lists: ClusterBlocks<ListBlock>,
    masses: Allocation<[f32; 2]>,
}

impl Blocks {
    /// Room for `entries` lists of `clusters` clusters between them.
    fn new(device: &Device, entries: u32, clusters: u32) -> Result<Self, Error> {
        let lists = ClusterBlocks::new(device, entries, clusters, "caster list blocks")?;
        let masses = device_local(device, lists.block_count(), "caster list block masses")?;
        Ok(Self { lists, masses })
    }
}

/// The memory a scene pass takes for the caustics before anything of the pass changes.
pub(crate) struct Room {
    per: Option<PerEntry>,
    pool: Option<(Pool, u32, u32)>,
    blocks: Option<Blocks>,
    grid: Option<Grid>,
}

/// What a scene's caustics hold per emissive list entry and per feedback id, for light tables
/// `tables`.
pub(crate) struct PerEntry {
    tables: LightTables,
    selections: Allocation<EmissiveSelection>,
    cdf: Allocation<f32>,
    weights: Allocation<f32>,
    firsts: Allocation<u32>,
    masses: Allocation<[f32; 2]>,
    interiors: Allocation<EyeInterior>,
}

/// Feedback ids of light tables `tables`: every light, every emissive list entry, then the
/// environment.
pub(crate) fn feedback_ids(tables: LightTables) -> u64 {
    u64::from(tables.lights) + u64::from(tables.entries) + 1
}

impl PerEntry {
    fn new(device: &Device, tables: LightTables) -> Result<Self, Error> {
        let entries = u64::from(tables.entries);
        Ok(Self {
            tables,
            selections: device_local(device, entries, "caster lists")?,
            cdf: device_local(device, entries, "caster cdf")?,
            weights: device_local(device, entries, "caster weights")?,
            firsts: device_local(device, entries, "caster list firsts")?,
            masses: device_local(device, entries, "caster masses")?,
            interiors: device_local(device, feedback_ids(tables), "light interiors")?,
        })
    }
}

impl Grid {
    fn new(device: &Device, settings: &CausticSettings) -> Result<Self, Error> {
        let capacity = 1u64 << settings.capacity_log2;
        Ok(Self {
            checks: device_local(device, capacity, "caustic grid checks")?,
            accumulated: device_local(device, 2 * capacity, "caustic grid deposits")?,
            resolved: device_local(device, capacity, "caustic grid irradiance")?,
            cell_photons: device_local(device, capacity, "caustic grid photons")?,
            history: device_local(device, capacity, "caustic grid history")?,
            recent: device_local(device, capacity, "caustic grid recent means")?,
            noise: device_local(device, capacity, "caustic grid noise")?,
            reads: device_local(device, capacity, "caustic grid reads")?,
            first_reads: device_local(device, capacity, "caustic grid first reads")?,
            aim_checks: device_local(device, u64::from(AIM_CELLS), "caustic aim checks")?,
            aim: device_local(device, u64::from(AIM_CELLS), "caustic aim cells")?,
        })
    }
}

impl Caustics {
    pub(crate) fn new(
        device: &Device,
        kernels: &Arc<SceneKernels>,
        settings: &CausticSettings,
    ) -> Result<Self, Error> {
        check_settings(settings)?;
        Ok(Self {
            settings: *settings,
            kernels: Arc::clone(kernels),
            counters: device_local(device, COUNTERS, "caustic counters")?,
            readback: device.gpu_malloc(
                MemoryKind::Readback,
                FRAME_SLOTS as u64,
                "caustic stats readback",
            )?,
            source: device_local(device, 1, "photon source")?,
            launches: device_local(
                device,
                u64::from(MAX_PHOTONS.div_ceil(PHOTON_SLOTS)),
                "photon launches",
            )?,
            grid: None,
            pool: Pool::new(device, 0)?,
            producer_room: 0,
            list_room: 0,
            blocks: Blocks::new(device, 0, 0)?,
            per: PerEntry::new(device, LightTables::default())?,
            roots: Ring::new(device, "caustic roots")?,
            caster_roots: Ring::new(device, "caster roots")?,
            resolve_roots: Ring::new(device, "caustic resolve roots")?,
            clear: true,
            cleared: false,
            cut: AtomicBool::new(false),
            recorded: [false; FRAME_SLOTS],
        })
    }

    /// Takes `settings`. A new size makes a held grid anew; that and new cells or a new focus
    /// falloff clear the grid and the casters' yields at the next scene pass. A new photon
    /// count, photons per cell, history, lifetime or jitter keeps them.
    pub(crate) fn set_settings(
        &mut self,
        device: &Device,
        settings: &CausticSettings,
    ) -> Result<(), Error> {
        check_settings(settings)?;
        let old = self.settings;
        if settings.capacity_log2 != old.capacity_log2 {
            if self.grid.is_some() {
                self.grid = Some(Grid::new(device, settings)?);
            }
            self.recorded = [false; FRAME_SLOTS];
            self.clear = true;
        }
        if settings.base_cell_log2 != old.base_cell_log2 || settings.lod_scale != old.lod_scale {
            self.clear = true;
        }
        self.settings = *settings;
        Ok(())
    }

    /// Empties every cell and forgets the casters' yields at the next scene pass.
    pub(crate) fn clear(&mut self) {
        self.clear = true;
    }

    /// Takes back the last [`Self::record`], into slot `slot`, whose frame was never submitted.
    pub(crate) fn lost(&mut self, slot: usize) {
        self.recorded[slot] = false;
        self.clear |= self.cleared;
        self.cut();
    }

    /// Whether a scene pass that finds a caster where `casters` records the caustics.
    fn casts(&self, casters: bool) -> bool {
        casters && self.settings.photons > 0
    }

    /// The memory the caustics lack for a scene pass over light tables `tables` into frame slot
    /// `slot`, for [`Self::follow`] to take once nothing else can fail: what they hold per entry
    /// and per feedback id where `grown`, the caster lists where they are to hold more clusters,
    /// and the grid where the scene has come to hold `casters`. While the scene pass records the
    /// caustics the lists hold every cluster the producers can emit, and for the copies' lists
    /// as many as the slot's last frame asked for, growing by powers of two up to
    /// MAX_LIST_POSITIONS; nothing otherwise, since only that pass writes them. Fails without
    /// device memory.
    pub(crate) fn room(
        &self,
        device: &Device,
        tables: LightTables,
        grown: bool,
        casters: bool,
        slot: usize,
    ) -> Result<Room, Error> {
        let per = grown.then(|| PerEntry::new(device, tables)).transpose()?;
        let casts = self.casts(casters);
        let producer_room = if casts { tables.producer_clusters } else { 0 };
        // The slot's last frame has completed, so its readback holds what its pool asked for.
        let wanted = if self.recorded[slot] {
            self.readback.as_slice().expect("mapped")[slot].list_wanted
        } else {
            0
        };
        let list_room = if !casts {
            0
        } else if wanted > self.list_room {
            wanted
                .checked_next_power_of_two()
                .map_or(MAX_LIST_POSITIONS, |n| n.min(MAX_LIST_POSITIONS))
                .max(self.list_room)
        } else {
            self.list_room
        }
        .min(u32::MAX - producer_room);
        let rooms = (producer_room, list_room);
        let pool = (rooms != (self.producer_room, self.list_room))
            .then(|| Pool::new(device, producer_room + list_room))
            .transpose()?;
        let positions = producer_room + list_room;
        let blocks = (casts && !self.blocks.lists.holds(tables.entries, positions))
            .then(|| Blocks::new(device, tables.entries, positions))
            .transpose()?;
        let grid = (self.casts(casters) && self.grid.is_none())
            .then(|| Grid::new(device, &self.settings))
            .transpose()?;
        Ok(Room {
            per,
            pool: pool.map(|pool| (pool, producer_room, list_room)),
            blocks,
            grid,
        })
    }

    /// Takes `room`, from [`Self::room`] with the same `casters`, in the scene pass of `frame`,
    /// and gives up the grid where the scene holds no caster: what the frames in flight read,
    /// of it, of what the caustics held per entry and of the caster lists `room` replaces, goes
    /// to `retired`.
    pub(crate) fn follow(&mut self, room: Room, casters: bool, frame: u64, retired: &mut Retired) {
        if let Some((pool, producer_room, list_room)) = room.pool {
            retired.push(frame, std::mem::replace(&mut self.pool, pool));
            self.producer_room = producer_room;
            self.list_room = list_room;
        }
        if let Some(blocks) = room.blocks {
            retired.push(frame, std::mem::replace(&mut self.blocks, blocks));
        }
        if let Some(grid) = room.grid {
            self.grid = Some(grid);
            self.clear = true;
        }
        if !self.casts(casters)
            && let Some(grid) = self.grid.take()
        {
            retired.push(frame, grid);
        }
        if let Some(per) = room.per {
            retired.push(frame, std::mem::replace(&mut self.per, per));
        }
    }

    /// Records slot `slot`'s photon source after the light set's selection and starts the
    /// grid's frame `frame`, focused on `focus`. `turn` is the frame's among
    /// those that update the world cache. Records nothing without the grid.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        list: &mut CommandList<'_>,
        slot: usize,
        frame: u64,
        scene: GpuPtr<SceneRoot>,
        set: GpuPtr<LightSetGpu>,
        focus: [f32; 3],
        turn: Turn,
    ) {
        let s = self.settings;
        self.recorded[slot] = self.grid.is_some();
        self.cleared = self.grid.is_some() && std::mem::take(&mut self.clear);
        let Some(grid) = &self.grid else {
            return;
        };
        let capacity = 1u64 << s.capacity_log2;
        let [resolve_x, resolve_y, _] = resolve_grid(capacity);
        let per = &self.per;
        self.roots.write(
            slot,
            CausticsGpu {
                source: self.source.gpu(),
                checks: grid.checks.gpu(),
                accumulated: grid.accumulated.gpu(),
                resolved: grid.resolved.gpu(),
                photons: grid.cell_photons.gpu(),
                history: grid.history.gpu(),
                recent: grid.recent.gpu(),
                noise: grid.noise.gpu(),
                reads: grid.reads.gpu(),
                first_reads: grid.first_reads.gpu(),
                counters: self.counters.gpu(),
                map: GpuPtr::NULL,
                heads: GpuPtr::NULL,
                focus,
                lod_scale: s.lod_scale,
                capacity_mask: (capacity - 1) as u32,
                base_cell_log2: s.base_cell_log2,
                mode: CAUSTICS_GRID,
                map_capacity: 0,
                offset: [0.0; 3],
                radius: 0.0,
                photon_count: s.photons,
                jitter: s.jitter,
                frame: frame as u32,
                _pad1: 0,
            },
        );
        let casters = self.caster_roots.write(
            slot,
            casters::Root {
                scene,
                set,
                source: self.source.gpu(),
                entries: per.selections.gpu(),
                cdf: per.cdf.gpu(),
                weights: per.weights.gpu(),
                firsts: per.firsts.gpu(),
                masses: per.masses.gpu(),
                blocks: self.blocks.lists.records(),
                block_masses: self.blocks.masses.gpu(),
                pool: self.pool.cdf.gpu(),
                pool_cells: self.pool.cells.gpu(),
                interiors: per.interiors.gpu(),
                aim_checks: grid.aim_checks.gpu(),
                aim: grid.aim.gpu(),
                launches: self.launches.gpu(),
                photons: s.photons,
                cell_photons: s.cell_photons,
                producer_room: self.producer_room,
                list_room: self.list_room,
                launch_slots: PHOTON_SLOTS,
                launch_count: s.photons.div_ceil(PHOTON_SLOTS),
                resolve_x,
                resolve_y,
                cut: u32::from(self.cut.swap(false, Ordering::Relaxed)),
                rests: match turn {
                    Turn::Follows => 0,
                    Turn::Between => 1,
                    Turn::Resumes => 2,
                },
                _pad1: 0,
                _pad2: 0,
                focus: [focus[0], focus[1], focus[2], s.lod_scale],
                clear: u32::from(self.cleared),
                base_cell_log2: s.base_cell_log2,
                block_layout: self.blocks.lists.layout(),
            },
        );
        let grid = self.resolve_roots.write(
            slot,
            resolve::Root {
                caustics: self.roots.at(slot),
                stats: self.readback.gpu().offset(slot as u64),
                capacity: capacity as u32,
                cell_lifetime: s.cell_lifetime,
                max_temporal_samples: s.max_temporal_samples,
                clear: u32::from(self.cleared),
            },
        );
        let p = &self.kernels.caustics;
        list.dispatch(&p.aim, casters, [AIM_CELLS / AIM_GROUP, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&p.aim_sweep, casters, [AIM_CELLS / AIM_GROUP, 1, 1]);
        list.dispatch(&p.pool, casters, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        let entries = per.tables.entries;
        if entries > 0 {
            let groups = self.blocks.lists.groups();
            list.dispatch_indirect(&p.lists_weigh, casters, groups);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch(&p.lists_place, casters, dispatch_grid(entries));
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch_indirect(&p.lists_finish, casters, groups);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        list.dispatch(&p.weigh, casters, [1, 1, 1]);
        let ids = feedback_ids(per.tables);
        list.dispatch(&p.interiors, casters, [ids.div_ceil(64) as u32, 1, 1]);
        if self.cleared {
            list.dispatch(&p.clear, grid, resolve_grid(capacity));
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&p.begin, grid, [1, 1, 1]);
    }

    /// Has the next frame's photons run: a view starts over, where the grid may hold no light yet.
    pub(crate) fn cut(&self) {
        self.cut.store(true, Ordering::Relaxed);
    }

    /// The extents of the launches of the grid's photons, each of [`PHOTON_SLOTS`] at most.
    pub(crate) fn launches(&self) -> GpuPtr<RayList> {
        self.launches.gpu()
    }

    /// The most photons a frame starts, 0 with caustics off.
    pub(crate) fn photons(&self) -> u32 {
        self.settings.photons
    }

    /// The grid as slot `slot`'s frame reads it, after its scene pass; null where that pass
    /// recorded no caustics.
    pub(crate) fn root(&self, slot: usize) -> GpuPtr<CausticsGpu> {
        if self.recorded[slot] {
            self.roots.at(slot)
        } else {
            GpuPtr::NULL
        }
    }

    /// Records slot `slot`'s resolve after its photons, before any path gathers.
    pub(crate) fn record_resolve(&self, list: &mut CommandList<'_>, slot: usize) {
        if !self.recorded[slot] {
            return;
        }
        let root = self.resolve_roots.at(slot);
        let words = self.source.gpu().cast::<u32>();
        let resolves = std::mem::offset_of!(PhotonSourceGpu, resolves) as u64 / 4;
        let cells: GpuPtr<DispatchArgs> = words.offset(resolves).cast();
        list.dispatch_indirect(&self.kernels.caustics.resolve, root, cells);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch_indirect(&self.kernels.caustics.sweep, root, cells);
        list.dispatch(&self.kernels.caustics.finish, root, [1, 1, 1]);
    }

    /// The statistics of slot `slot`'s frame; none where its scene pass recorded no caustics.
    pub(crate) fn stats(&self, slot: usize) -> CausticStats {
        if !self.recorded[slot] {
            return CausticStats::default();
        }
        let s = self.readback.as_slice().unwrap()[slot];
        CausticStats {
            started: s.started,
            deposits: s.deposits,
            overflows: s.overflows,
            occupied: s.occupied,
            evicted: s.evicted,
            quantum: s.quantum,
            finest: s.finest,
            seen: s.seen,
            read: s.read,
            fresh: s.fresh,
        }
    }

    /// Writes slot `slot`'s root of a reference view's `map` for this frame's `photons` and
    /// records the emptying of its lists before them.
    pub(crate) fn record_map(
        &self,
        list: &mut CommandList<'_>,
        map: &mut PhotonMap,
        slot: usize,
        photons: u32,
        offset: [f32; 3],
    ) -> GpuPtr<CausticsGpu> {
        let heads = 1u64 << map.heads_log2;
        let radius = map.radius();
        let root = map.roots.write(
            slot,
            CausticsGpu {
                source: self.source.gpu(),
                checks: GpuPtr::NULL,
                accumulated: GpuPtr::NULL,
                resolved: GpuPtr::NULL,
                photons: GpuPtr::NULL,
                history: GpuPtr::NULL,
                recent: GpuPtr::NULL,
                noise: GpuPtr::NULL,
                reads: GpuPtr::NULL,
                first_reads: GpuPtr::NULL,
                counters: map.counters.gpu(),
                map: map.photons.gpu(),
                heads: map.heads.gpu(),
                focus: [0.0; 3],
                lod_scale: self.settings.lod_scale,
                capacity_mask: (heads - 1) as u32,
                base_cell_log2: 0,
                mode: CAUSTICS_MAP,
                map_capacity: map.capacity,
                offset: offset.map(|o| o * 2.0 * radius),
                radius,
                photon_count: photons,
                jitter: 0.0,
                frame: 0,
                _pad1: 0,
            },
        );
        let clear = map.resolve_roots.write(
            slot,
            resolve::Root {
                caustics: root,
                stats: GpuPtr::NULL,
                capacity: heads as u32,
                cell_lifetime: 0,
                max_temporal_samples: 0.0,
                clear: 0,
            },
        );
        list.dispatch(&self.kernels.caustics.heads, clear, resolve_grid(heads));
        root
    }
}

/// A reference view's photon map: one frame's photons in lists on a hash of cells two radii
/// wide, and the radius, which shrinks each frame as progressive photon mapping's from
/// `ReferenceSettings::photon_radius`.
pub(crate) struct PhotonMap {
    photons: Allocation<PhotonGpu>,
    heads: Allocation<u32>,
    counters: Allocation<u32>,
    roots: Ring<CausticsGpu>,
    resolve_roots: Ring<resolve::Root>,
    capacity: u32,
    heads_log2: u32,
    /// The squared radius of the next frame, $\mathrm{m^2}$, and the frames before it.
    radius2: f64,
    frames: u32,
}

/// Progressive photon mapping's $\alpha$: each frame keeps this share of the photons a disc of
/// the last radius would hold.
const PROGRESSIVE_ALPHA: f64 = 2.0 / 3.0;

impl PhotonMap {
    /// A map for `photons` photons a frame, room for two deposits each: a photon deposits where
    /// it ends and at each chain vertex with diffuse lobes on its way. A deposit past the room
    /// counts in [`crate::LightingStats::photon_overflows`].
    pub(crate) fn new(device: &Device, photons: u32) -> Result<Self, Error> {
        let capacity = photons.saturating_mul(2).max(1);
        let heads_log2 = capacity.next_power_of_two().trailing_zeros();
        Ok(Self {
            photons: device_local(device, u64::from(capacity), "photon map")?,
            heads: device_local(device, 1u64 << heads_log2, "photon map lists")?,
            counters: device_local(device, COUNTERS, "photon map counters")?,
            roots: Ring::new(device, "photon map roots")?,
            resolve_roots: Ring::new(device, "photon map clear roots")?,
            capacity,
            heads_log2,
            radius2: 0.0,
            frames: 0,
        })
    }

    /// Whether the map was made for `photons` photons a frame.
    pub(crate) fn holds(&self, photons: u32) -> bool {
        self.capacity == photons.saturating_mul(2).max(1)
    }

    /// Starts the next frame: from `radius` m after a reset, else shrinking the last radius.
    pub(crate) fn advance(&mut self, reset: bool, radius: f32) {
        if reset || self.frames == 0 {
            self.radius2 = f64::from(radius) * f64::from(radius);
            self.frames = 0;
        } else {
            let i = f64::from(self.frames - 1);
            self.radius2 *= (i + PROGRESSIVE_ALPHA) / (i + 1.0);
        }
        self.frames += 1;
    }

    fn radius(&self) -> f32 {
        self.radius2.sqrt() as f32
    }
}
