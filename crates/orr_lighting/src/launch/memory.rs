//! The slots of a source's paths in the pipeline and their records, as `path/state.slang`
//! lays them out: [`PATH_HOT_WORDS`] words of every slot and a record by the source, which the
//! launch's header (`LaunchHeader`) places.

use orr_gpu::{Allocation, CommandList, Device, GpuPtr, Hazards, MemoryKind, Stages};

use crate::Error;
use crate::scene::FRAME_SLOTS;
use crate::shaders::types::{CompanionList, LaunchHeader, RayList};
use crate::shaders::{
    path::state::{
        PATH_CHAIN_WORDS, PATH_HOT_WORDS, PATH_PHOTON_RECORD_WORDS, PATH_SPARSE_VIEW_RECORD_WORDS,
        PATH_SPECTRAL_WORDS, PATH_UPDATE_RECORD_WORDS, PATH_VIEW_RECORD_WORDS, SNAPSHOT_WORDS,
        SPARSE_FEED_WORDS, SPARSE_FEEDS,
    },
    path::{COMPANION_LAUNCHES, PATH_BOUNCE_LAUNCHES, PATH_BOUNCE_WORDS, SPARSE_BLOCK},
};

/// Paths of a source one launch runs at most, which bounds the memory a view's paths keep: a
/// source with more runs them in slices.
const MAX_SLOTS: u32 = 1 << 20;

/// [`MAX_SLOTS`] of a view's paths whose bounces run in launches of their own, which every slice
/// repeats.
const MAX_BOUNCE_SLOTS: u32 = 1 << 21;

/// What a source's paths keep beside their slots' hot words: the words of a slot's record, and
/// those of the cells that the full paths of so many blocks feed under sparse paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotLayout {
    record_words: u32,
    blocks: u32,
}

impl SlotLayout {
    /// The slots of a view's paths, which keep the cells they feed under sparse paths, whose
    /// full paths are those of `blocks` blocks: 0 where it runs none.
    pub(crate) fn view(blocks: u32) -> Self {
        Self {
            record_words: if blocks > 0 {
                PATH_SPARSE_VIEW_RECORD_WORDS
            } else {
                PATH_VIEW_RECORD_WORDS
            },
            blocks,
        }
    }

    /// The slots of its update paths.
    pub(crate) fn update() -> Self {
        Self {
            record_words: PATH_UPDATE_RECORD_WORDS,
            blocks: 0,
        }
    }

    /// The slots of a frame's caustic photons.
    pub(crate) fn photon() -> Self {
        Self {
            record_words: PATH_PHOTON_RECORD_WORDS,
            blocks: 0,
        }
    }

    /// The words of a slot: its hot words and its record.
    fn slot_words(self) -> u64 {
        u64::from(PATH_HOT_WORDS) + u64::from(self.record_words)
    }
}

/// The slots of a slice of one source's paths in the pipeline and their records.
pub(crate) struct SourceMemory {
    pub(super) slots: u32,
    layout: SlotLayout,
    pub(super) header: Allocation<LaunchHeader>,
    _hot: Allocation<[u32; 4]>,
    cold: Option<Allocation<[u32; 4]>>,
    manifold: Option<Allocation<[u32; 4]>>,
    chain: Option<Allocation<[u32; 4]>>,
    spectral: Option<Allocation<[u32; 4]>>,
    debug: Option<Allocation<[u32; 4]>>,
    bounces: Option<Bounces>,
    companions: Option<Companions>,
    _records: Allocation<[u32; 4]>,
    _feeds: Option<Allocation<[u32; 4]>>,
}

/// The bounces of a view's paths (`path_bounce`), and the lists of the paths that go on past them.
struct Bounces {
    words: Allocation<[u32; 4]>,
    /// [`PATH_BOUNCE_LAUNCHES`] [`RayList`]s, then two words a slot (`bounce_slots`).
    list: Allocation<[u32; 4]>,
}

/// The list of a view's companion wavelengths (`CompanionList`): the list itself, an empty one
/// a frame copies over it before its paths, the entries and the heroes' snapshots, which grow to
/// what frames ask for. Per frame slot, `asked` holds the snapshots the slot's last frame asked
/// for, 0 before one does.
struct Companions {
    name: String,
    list: Allocation<CompanionList>,
    empty: Allocation<CompanionList>,
    entries: Allocation<[u32; 2]>,
    capacity: u32,
    slots: u32,
    _snapshots: Allocation<[u32; 4]>,
    snapshot_capacity: u32,
    /// Snapshots a frame can use at most: one a path, and no more than the list can hold heroes
    /// (each lists one entry at least). Lowered to what it holds where growing fails.
    most: u32,
    asked: Allocation<u32>,
}

pub(crate) struct CompanionDispatches {
    pub(crate) header: GpuPtr<LaunchHeader>,
    pub(crate) slots: u32,
    pub(crate) extents: GpuPtr<RayList>,
    pub(crate) launches: u32,
    pub(crate) resolve: GpuPtr<RayList>,
}

impl SourceMemory {
    /// The slots of `items` paths, as many as a launch runs at most, laid out as `layout`, with
    /// their cold and manifold words where their strides are nonzero, their chain words
    /// (`PATH_CHAIN_WORDS`) where `chain` does, their spectral words (`PathSpectral`) where
    /// `spectral` does, their debug word where `debug` does and their bounce where `bounces` does.
    pub(crate) fn new(
        device: &Device,
        items: u32,
        layout: SlotLayout,
        parts: SlotParts,
        name: &str,
    ) -> Result<Self, Error> {
        let SlotParts {
            cold_words,
            manifold_words,
            chain,
            spectral,
            debug,
            bounces,
            companions,
        } = parts;
        let slots = slots(items, bounces);
        let n = u64::from(slots);
        let words = |count: u32, what: &str| {
            device.gpu_malloc::<[u32; 4]>(
                MemoryKind::DeviceLocal,
                u64::from(count) * n,
                &format!("{name} {what}"),
            )
        };
        let hot = words(PATH_HOT_WORDS, "paths")?;
        let cold = (cold_words != 0)
            .then(|| words(cold_words, "path interiors"))
            .transpose()?;
        let manifold = (manifold_words != 0)
            .then(|| words(manifold_words, "path manifold walks"))
            .transpose()?;
        let chain = chain
            .then(|| words(PATH_CHAIN_WORDS, "path chains"))
            .transpose()?;
        let spectral = spectral
            .then(|| words(PATH_SPECTRAL_WORDS, "path wavelengths"))
            .transpose()?;
        let debug = debug.then(|| words(1, "path debug views")).transpose()?;
        let bounces = bounces
            .then(|| {
                let lists = u64::from(PATH_BOUNCE_LAUNCHES) * size_of::<RayList>() as u64;
                let list = lists + 2 * n * size_of::<u32>() as u64;
                let name = format!("{name} bounce lists");
                Ok::<_, Error>(Bounces {
                    words: words(PATH_BOUNCE_WORDS, "path bounces")?,
                    list: device.gpu_malloc(MemoryKind::DeviceLocal, list.div_ceil(16), &name)?,
                })
            })
            .transpose()?;
        let records = words(layout.record_words, "path records")?;
        let feeds = (layout.blocks != 0)
            .then(|| {
                device.gpu_malloc::<[u32; 4]>(
                    MemoryKind::DeviceLocal,
                    u64::from(layout.blocks) * u64::from(SPARSE_FEEDS * SPARSE_FEED_WORDS),
                    &format!("{name} path feeds"),
                )
            })
            .transpose()?;
        let companions = companions
            .then(|| Companions::new(device, items, slots, name))
            .transpose()?;
        let mut header = device.gpu_malloc::<LaunchHeader>(MemoryKind::Upload, 1, name)?;
        header.as_mut_slice().expect("mapped")[0] = LaunchHeader {
            hot: hot.gpu(),
            cold: cold.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
            manifold: manifold.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
            records: records.gpu(),
            chain: chain.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
            spectral: spectral.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
            debug: debug.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
            companions: companions.as_ref().map_or(GpuPtr::NULL, |c| c.list.gpu()),
            bounces: bounces.as_ref().map_or(GpuPtr::NULL, |b| b.words.gpu()),
            bounce_list: bounces
                .as_ref()
                .map_or(GpuPtr::NULL, |b| b.list.gpu().cast()),
            feeds: feeds.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
        };
        Ok(Self {
            slots,
            layout,
            header,
            _hot: hot,
            cold,
            manifold,
            chain,
            spectral,
            debug,
            bounces,
            companions,
            _records: records,
            _feeds: feeds,
        })
    }

    /// Empties its companions' list for the paths of a frame in frame slot `slot`, where it
    /// keeps one, ordered before launches that read or append to it: the extents of the launches
    /// over them, how many there are and the dispatch of their resolve. The snapshots
    /// first grow to what the slot's last frame asked for (`read_back_companions`).
    pub(crate) fn clear_companions(
        &mut self,
        device: &Device,
        list: &mut CommandList<'_>,
        slot: usize,
    ) -> Option<CompanionDispatches> {
        let c = self.companions.as_mut()?;
        c.grow(device, slot);
        // After the frame before read back what it asked for.
        list.barrier(
            Stages::RAY | Stages::COMPUTE | Stages::TRANSFER,
            Stages::TRANSFER,
            Hazards::empty(),
        );
        list.copy(
            c.list.gpu().cast(),
            c.empty.gpu().cast(),
            size_of::<CompanionList>() as u64,
        );
        list.barrier(
            Stages::TRANSFER,
            Stages::RAY | Stages::COMPUTE,
            Hazards::DRAW_ARGUMENTS,
        );
        let resolve = std::mem::offset_of!(CompanionList, resolve) as u64;
        let extents = std::mem::offset_of!(CompanionList, extents) as u64;
        Some(CompanionDispatches {
            header: self.header.gpu(),
            slots: self.slots,
            extents: c.list.gpu().cast::<u8>().offset(extents).cast(),
            launches: companion_capacity(c.snapshot_capacity, self.slots).div_ceil(self.slots),
            resolve: c.list.gpu().cast::<u8>().offset(resolve).cast(),
        })
    }

    /// Reads back the snapshots the companions' heroes asked for in a frame in frame slot `slot`,
    /// after its companions' launches, for the slot's next frame to grow them to.
    pub(crate) fn read_back_companions(&self, list: &mut CommandList<'_>, slot: usize) {
        let Some(c) = self.companions.as_ref() else {
            return;
        };
        list.barrier(Stages::RAY, Stages::TRANSFER, Hazards::empty());
        let count = std::mem::offset_of!(CompanionList, snapshot_count) as u64;
        list.copy(
            c.asked.gpu().offset(slot as u64).cast(),
            c.list.gpu().cast::<u8>().offset(count).cast(),
            size_of::<u32>() as u64,
        );
        list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    }

    /// The extents of the launches over the paths that go on past each of their first
    /// [`PATH_BOUNCE_LAUNCHES`] bounces, where the slots keep theirs.
    pub(super) fn bounce_launches(&self) -> Option<GpuPtr<RayList>> {
        self.bounces.as_ref().map(|b| b.list.gpu().cast())
    }

    /// Its launch header, which places its slots.
    pub(crate) fn header(&self) -> GpuPtr<LaunchHeader> {
        self.header.gpu()
    }

    /// The paths a launch of its slots runs at most.
    pub(crate) fn slots(&self) -> u32 {
        self.slots
    }

    /// Whether it holds the slots [`Self::new`] makes of `items` paths laid out as `layout` with
    /// `parts`; slots that keep a companion list also serve launches that need none.
    pub(crate) fn fits(&self, items: u32, layout: SlotLayout, parts: SlotParts) -> bool {
        let held = self.parts();
        let listed = self
            .companions
            .as_ref()
            .is_none_or(|c| c.capacity == companion_capacity(items, self.slots));
        listed
            && self.slots == slots(items, parts.bounces)
            && self.layout == layout
            && (held == parts
                || held
                    == SlotParts {
                        companions: true,
                        ..parts
                    })
    }

    fn parts(&self) -> SlotParts {
        SlotParts {
            cold_words: self
                .cold
                .as_ref()
                .map_or(0, |a| (a.len() / u64::from(self.slots)) as u32),
            manifold_words: self
                .manifold
                .as_ref()
                .map_or(0, |a| (a.len() / u64::from(self.slots)) as u32),
            chain: self.chain.is_some(),
            spectral: self.spectral.is_some(),
            debug: self.debug.is_some(),
            bounces: self.bounces.is_some(),
            companions: self.companions.is_some(),
        }
    }
}

impl Companions {
    /// The list of the companions of `items` paths that may split into four wavelengths, three
    /// entries a path, in launches of `slots`, at most COMPANION_LAUNCHES, with snapshots for a
    /// sixty-fourth of them until frames ask for more. A path that splits where the list or the
    /// snapshots are full goes on alone.
    fn new(device: &Device, items: u32, slots: u32, name: &str) -> Result<Self, Error> {
        let capacity = companion_capacity(items, slots);
        let entries = device.gpu_malloc::<[u32; 2]>(
            MemoryKind::DeviceLocal,
            u64::from(capacity),
            &format!("{name} companions"),
        )?;
        let list = device.gpu_malloc::<CompanionList>(
            MemoryKind::DeviceLocal,
            1,
            &format!("{name} companion list"),
        )?;
        let mut asked = device.gpu_malloc::<u32>(
            MemoryKind::Readback,
            FRAME_SLOTS as u64,
            &format!("{name} companion snapshots asked"),
        )?;
        asked.as_mut_slice().expect("mapped").fill(0);
        // Some to start with, so a view's first frames split before what they ask for lands.
        let most = items.min(capacity);
        let start = (items / 64).max(1).next_power_of_two().min(most);
        let snapshots = snapshot_pool(device, start, name)?;
        let empty = empty_list(
            device,
            capacity,
            slots,
            entries.gpu(),
            &snapshots,
            start,
            name,
        )?;
        Ok(Self {
            name: name.to_owned(),
            list,
            empty,
            entries,
            capacity,
            slots,
            _snapshots: snapshots,
            snapshot_capacity: start,
            most,
            asked,
        })
    }

    /// Grows the snapshots to what `slot`'s last frame asked for, rounded up to a power of two,
    /// before a frame in `slot` records anything that reads them: that frame has completed. The
    /// frames in flight hold the snapshots and the empty list they replace until they complete.
    fn grow(&mut self, device: &Device, slot: usize) {
        // Heroes count where the list is full too, so it may ask for more than it can use.
        let asked = self.asked.as_slice().expect("mapped")[slot].min(self.most);
        if asked <= self.snapshot_capacity {
            return;
        }
        let mut want = asked
            .checked_next_power_of_two()
            .map_or(self.most, |n| n.min(self.most));
        // Where the memory fails it tries what was asked, then halves, and never asks for as many
        // again; paths past what it holds go on alone.
        while want > self.snapshot_capacity {
            match self.resize(device, want) {
                Ok(()) => return,
                Err(e) => {
                    log::warn!("{}: no room for {want} companion snapshots: {e}", self.name);
                    self.most = want - 1;
                    want = if want > asked { asked } else { want / 2 };
                }
            }
        }
    }

    /// Replaces the snapshots with `capacity` of them, and the empty list with one that holds
    /// them.
    fn resize(&mut self, device: &Device, capacity: u32) -> Result<(), Error> {
        let snapshots = snapshot_pool(device, capacity, &self.name)?;
        self.empty = empty_list(
            device,
            self.capacity,
            self.slots,
            self.entries.gpu(),
            &snapshots,
            capacity,
            &self.name,
        )?;
        self._snapshots = snapshots;
        self.snapshot_capacity = capacity;
        Ok(())
    }
}

/// Device memory for `capacity` heroes' snapshots.
fn snapshot_pool(
    device: &Device,
    capacity: u32,
    name: &str,
) -> Result<Allocation<[u32; 4]>, Error> {
    Ok(device.gpu_malloc::<[u32; 4]>(
        MemoryKind::DeviceLocal,
        u64::from(SNAPSHOT_WORDS) * u64::from(capacity),
        &format!("{name} companion snapshots"),
    )?)
}

/// The empty companion list a frame starts from: `capacity` entries at `entries`, in launches of
/// `slots`, and `snapshot_capacity` snapshots at `snapshots`.
fn empty_list(
    device: &Device,
    capacity: u32,
    slots: u32,
    entries: GpuPtr<[u32; 2]>,
    snapshots: &Allocation<[u32; 4]>,
    snapshot_capacity: u32,
    name: &str,
) -> Result<Allocation<CompanionList>, Error> {
    let mut empty = device.gpu_malloc::<CompanionList>(
        MemoryKind::Upload,
        1,
        &format!("{name} empty companion list"),
    )?;
    let none = RayList {
        groups_x: 0,
        groups_y: 1,
        groups_z: 1,
        count: 0,
    };
    empty.as_mut_slice().expect("mapped")[0] = CompanionList {
        count: 0,
        capacity,
        slots,
        snapshot_count: 0,
        extents: [none; COMPANION_LAUNCHES as usize],
        resolve: none,
        entries,
        snapshots: snapshots.gpu(),
        snapshot_capacity,
        _pad: 0,
    };
    Ok(empty)
}

/// The parts a slot holds beside its hot words and its record: its cold words, which paths that
/// may meet a layer, an interior or a walk keep; the words of manifold next-event estimation, which
/// paths that a directional light may reach through the surfaces of solid glass keep; the chain
/// words, which paths that may gather caustic photons keep; the spectral words, which paths that
/// may split by wavelength keep; the debug word, which paths whose pipeline may show a debug
/// view keep; their bounces, which a view's paths whose bounces run in launches of their
/// own keep; and the list of companion wavelengths, which a view's real-time paths that may split
/// keep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotParts {
    pub(crate) cold_words: u32,
    pub(crate) manifold_words: u32,
    pub(crate) chain: bool,
    pub(crate) spectral: bool,
    pub(crate) debug: bool,
    pub(crate) bounces: bool,
    pub(crate) companions: bool,
}

/// Entries of the companion list of `items` paths in launches of `slots`: three a path, in at most
/// COMPANION_LAUNCHES launches.
fn companion_capacity(items: u32, slots: u32) -> u32 {
    let most = u64::from(COMPANION_LAUNCHES) * u64::from(slots);
    u32::try_from((3 * u64::from(items)).min(most)).unwrap_or(u32::MAX)
}

fn slots(items: u32, bounces: bool) -> u32 {
    items.clamp(1, if bounces { MAX_BOUNCE_SLOTS } else { MAX_SLOTS })
}

/// The blocks of a view of `extent` pixels whose full paths run under sparse paths.
pub(crate) fn sparse_blocks(extent: [u32; 2]) -> u32 {
    let [columns, rows] = extent.map(|e| e.div_ceil(SPARSE_BLOCK));
    columns * rows
}

/// What a view's paths keep in the pipeline: its own paths' slots and its update paths', each made
/// at the first frame that runs them.
#[derive(Default)]
pub(crate) struct LaunchMemory {
    view: Option<SourceMemory>,
    update: Option<SourceMemory>,
}

impl LaunchMemory {
    /// Slots for a slice of a view of `extent` pixels with `parts`, whose paths run sparse paths
    /// where `sparse`, made again where those it holds do not fit.
    pub(crate) fn view(
        &mut self,
        device: &Device,
        extent: [u32; 2],
        parts: SlotParts,
        sparse: bool,
    ) -> Result<&mut SourceMemory, Error> {
        fitted(
            &mut self.view,
            device,
            extent[0] * extent[1],
            SlotLayout::view(if sparse { sparse_blocks(extent) } else { 0 }),
            parts,
            "launched view",
        )
    }

    /// Slots for a slice of a view's `update` update paths with `parts`, made again where those it
    /// holds do not fit.
    pub(crate) fn update(
        &mut self,
        device: &Device,
        update: u32,
        parts: SlotParts,
    ) -> Result<&SourceMemory, Error> {
        fitted(
            &mut self.update,
            device,
            update,
            SlotLayout::update(),
            parts,
            "launched update",
        )
        .map(|m| &*m)
    }

    /// Reads back what the view's companions asked for in a frame in frame slot `slot`
    /// (`SourceMemory::read_back_companions`).
    pub(crate) fn read_back_companions(&self, list: &mut CommandList<'_>, slot: usize) {
        if let Some(view) = self.view.as_ref() {
            view.read_back_companions(list, slot);
        }
    }

    /// Whether a frame launched the view's paths.
    pub(crate) fn launched(&self) -> bool {
        self.view.is_some()
    }
}

/// The slots `memory` holds, made again for `items` paths laid out as `layout` with `parts` where
/// they do not fit.
fn fitted<'a>(
    memory: &'a mut Option<SourceMemory>,
    device: &Device,
    items: u32,
    layout: SlotLayout,
    parts: SlotParts,
    name: &str,
) -> Result<&'a mut SourceMemory, Error> {
    if !memory
        .as_ref()
        .is_some_and(|m| m.fits(items, layout, parts))
    {
        *memory = None;
        let made = SourceMemory::new(device, items, layout, parts, name)?;
        log::debug!(
            "{name}: {} slots of {} bytes",
            made.slots,
            16 * made.layout.slot_words()
        );
        *memory = Some(made);
    }
    Ok(memory.as_mut().expect("made above"))
}
