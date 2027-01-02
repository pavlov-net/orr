//! The slots of a source's paths in the pipeline and their records, as `path/state.slang`
//! lays them out: [`PATH_HOT_WORDS`] words of every slot and a record by the source, which the
//! launch's header (`LaunchHeader`) places.

use std::sync::Arc;

use bytemuck::Zeroable;
use orr_gpu::{Allocation, CommandList, Device, GpuPtr, Hazards, MemoryKind, Stages};

use crate::Error;
use crate::scene::FRAME_SLOTS;
use crate::scratch::Range;
use crate::shaders::types::{CompanionList, LaunchHeader, RayList, ReplayList};
use crate::shaders::{
    learned_light::LEARNED_BLOCK,
    path::state::{
        PATH_CHAIN_WORDS, PATH_FULL_RECORD_WORDS, PATH_HOT_WORDS, PATH_PHOTON_RECORD_WORDS,
        PATH_SPARSE_VIEW_RECORD_WORDS, PATH_SPECTRAL_WORDS, PATH_UPDATE_RECORD_WORDS,
        PATH_VIEW_RECORD_WORDS, SNAPSHOT_WORDS, SPARSE_FEED_WORDS, SPARSE_FEEDS,
    },
    path::{COMPANION_LAUNCHES, PATH_BOUNCE_LAUNCHES, PATH_BOUNCE_WORDS, PATH_PACKED_WORDS},
};

/// Bytes the slots of a source's paths take at most. A source whose paths need more runs them in
/// slices, each of which waits for the last paths of the one before it.
const MAX_SLOT_BYTES: u64 = 1 << 30;

/// Paths one launch runs at most of a view's whose bounces run in launches of their own, which
/// every slice repeats.
const MAX_BOUNCE_SLOTS: u64 = 1 << 21;

/// The side in pixels of the blocks that each run one full path of a view (`LIGHT_FULL_PATHS`)
/// under sparse paths, as ORCA has them.
const PATH_BLOCK: u32 = 4;

/// That of the blocks whose full path takes the light through solid glass for all their pixels
/// (`LIGHT_WALKS_APART`). A block shows that light in one pixel, and ray reconstruction shows the
/// pixels of larger blocks as dots.
const PATH_BLOCK_APART: u32 = 2;

/// The side in pixels of the blocks of a view that each run one full path, which takes the light
/// through solid glass for them where `apart`; those of learned light where the view is `learned`.
pub(crate) fn path_block(apart: bool, learned: bool) -> u32 {
    if learned {
        LEARNED_BLOCK
    } else if apart {
        PATH_BLOCK_APART
    } else {
        PATH_BLOCK
    }
}

/// How a source's slots are laid out beside what [`SlotParts`] says: the words of a slot's record,
/// the blocks whose full paths keep light for the rest of them (`BlockLight`), and for the others of
/// their pixels' paths, the list of those that run again, which the full paths' slots hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotLayout {
    record_words: u32,
    blocks: u32,
    /// The paths of a block's pixels but its full one.
    others: u32,
    replays: GpuPtr<ReplayList>,
}

impl SlotLayout {
    /// The slots of a view's paths, whose pipeline may run `sparse` paths, which keep the cell they
    /// feed, and which list those that run again in `replays`.
    pub(crate) fn view(sparse: bool, replays: GpuPtr<ReplayList>) -> Self {
        Self {
            replays,
            ..Self::of(if sparse {
                PATH_SPARSE_VIEW_RECORD_WORDS
            } else {
                PATH_VIEW_RECORD_WORDS
            })
        }
    }

    /// The slots of a view's full paths, which keep the cells they feed where their pipeline may
    /// run `sparse` paths, and the light of `blocks` blocks of `block` pixels a side.
    pub(crate) fn full(sparse: bool, blocks: u32, block: u32) -> Self {
        let feeds = if sparse {
            SPARSE_FEEDS * SPARSE_FEED_WORDS
        } else {
            0
        };
        Self {
            blocks,
            others: block * block - 1,
            ..Self::of(PATH_FULL_RECORD_WORDS + feeds)
        }
    }

    /// The slots of its update paths.
    pub(crate) fn update() -> Self {
        Self::of(PATH_UPDATE_RECORD_WORDS)
    }

    /// The slots of a frame's caustic photons.
    pub(crate) fn photon() -> Self {
        Self::of(PATH_PHOTON_RECORD_WORDS)
    }

    fn of(record_words: u32) -> Self {
        Self {
            record_words,
            blocks: 0,
            others: 0,
            replays: GpuPtr::NULL,
        }
    }
}

/// The slots of a slice of one source's paths in the pipeline and their records.
pub(crate) struct SourceMemory {
    pub(super) slots: u32,
    layout: SlotLayout,
    parts: SlotParts,
    pub(super) header: Allocation<LaunchHeader>,
    words: Arc<[Range]>,
    /// Where launches run the paths that others left, the lists of those ([`SlotParts::lists_paths`]):
    /// [`PATH_BOUNCE_LAUNCHES`] [`RayList`]s, then two words a slot (`bounce_slots`).
    bounce_list: Option<Allocation<[u32; 4]>>,
    companions: Option<Companions>,
    _block_light: Option<Allocation<[u32; 2]>>,
    replays: Option<Replays>,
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

/// The list of the paths of a view that run again (`ReplayList`), and an empty one a frame copies
/// over it before its paths, with the extents of its `launches`. The pixels it lists lie past them.
struct Replays {
    list: Allocation<[u32; 4]>,
    empty: Allocation<[u32; 4]>,
    extents: GpuPtr<RayList>,
    launches: u32,
}

/// Launches over a list the GPU fills, `launches` of `slots` paths each, over the slots of `header`,
/// as wide as the first word of each of `extents` says.
#[derive(Clone, Copy)]
pub(crate) struct ListedLaunches {
    pub(crate) header: GpuPtr<LaunchHeader>,
    pub(crate) slots: u32,
    pub(crate) extents: GpuPtr<RayList>,
    pub(crate) launches: u32,
}

/// The launches over a view's companions and the dispatch of their resolve.
pub(crate) struct CompanionDispatches {
    pub(crate) launches: ListedLaunches,
    pub(crate) resolve: GpuPtr<RayList>,
}

impl SourceMemory {
    /// The slots of `items` paths, as many as a launch runs at most, laid out as `layout`, with
    /// what `parts` says beside them, their words in `words`, ranges of [`range_bytes`].
    pub(crate) fn new(
        device: &Device,
        words: &Arc<[Range]>,
        items: u32,
        layout: SlotLayout,
        parts: SlotParts,
        name: &str,
    ) -> Result<Self, Error> {
        let slots = slots(items, layout, parts);
        let bounce_list = parts
            .lists_paths()
            .then(|| {
                let lists = u64::from(PATH_BOUNCE_LAUNCHES) * size_of::<RayList>() as u64;
                let list = lists + 2 * u64::from(slots) * size_of::<u32>() as u64;
                device.gpu_malloc(
                    MemoryKind::DeviceLocal,
                    list.div_ceil(SLOT_WORD),
                    &format!("{name} bounce lists"),
                )
            })
            .transpose()?;
        let block_light = (layout.blocks != 0)
            .then(|| {
                device.gpu_malloc::<[u32; 2]>(
                    MemoryKind::DeviceLocal,
                    u64::from(layout.blocks),
                    &format!("{name} block light"),
                )
            })
            .transpose()?;
        // Every path of a block but its full one may run again.
        let replays = (layout.blocks != 0)
            .then(|| Replays::new(device, layout.others * layout.blocks, slots, name))
            .transpose()?;
        let companions = parts
            .companions
            .then(|| Companions::new(device, items, slots, name))
            .transpose()?;
        let header = LaunchHeader {
            companions: companions.as_ref().map_or(GpuPtr::NULL, |c| c.list.gpu()),
            bounce_list: bounce_list
                .as_ref()
                .map_or(GpuPtr::NULL, |l| l.gpu().cast()),
            block_light: block_light.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
            replays: replays
                .as_ref()
                .map_or(layout.replays, |r| r.list.gpu().cast()),
            ..LaunchHeader::zeroed()
        };
        Ok(Self {
            slots,
            layout,
            parts,
            header: placed_header(device, header, words, name)?,
            words: Arc::clone(words),
            bounce_list,
            companions,
            _block_light: block_light,
            replays,
        })
    }

    /// Moves its slots to `words`.
    fn follow(&mut self, device: &Device, words: &Arc<[Range]>, name: &str) -> Result<(), Error> {
        if *words != self.words {
            let header = self.header.as_slice().expect("mapped")[0];
            // Frames before may still read theirs.
            self.header = placed_header(device, header, words, name)?;
            self.words = Arc::clone(words);
        }
        Ok(())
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
            launches: ListedLaunches {
                header: self.header.gpu(),
                slots: self.slots,
                extents: c.list.gpu().cast::<u8>().offset(extents).cast(),
                launches: companion_capacity(c.snapshot_capacity, self.slots).div_ceil(self.slots),
            },
            resolve: c.list.gpu().cast::<u8>().offset(resolve).cast(),
        })
    }

    /// Empties its list of the paths that run again, where it keeps one, ordered before the launches
    /// that append to it: the launches over the list.
    fn clear_replays(&self, list: &mut CommandList<'_>) -> Option<ListedLaunches> {
        let r = self.replays.as_ref()?;
        list.barrier(Stages::RAY, Stages::TRANSFER, Hazards::empty());
        list.copy(r.list.gpu().cast(), r.empty.gpu().cast(), r.empty.size());
        list.barrier(Stages::TRANSFER, Stages::RAY, Hazards::DRAW_ARGUMENTS);
        Some(ListedLaunches {
            header: self.header.gpu(),
            slots: self.slots,
            extents: r.extents,
            launches: r.launches,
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
    /// [`PATH_BOUNCE_LAUNCHES`] launches, where the slots keep theirs.
    pub(super) fn bounce_launches(&self) -> Option<GpuPtr<RayList>> {
        self.bounce_list.as_ref().map(|l| l.gpu().cast())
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
        let held = self.parts;
        let listed = self
            .companions
            .as_ref()
            .is_none_or(|c| c.capacity == companion_capacity(items, self.slots));
        listed
            && self.slots == slots(items, layout, parts)
            && self.layout == layout
            && (held == parts
                || held
                    == SlotParts {
                        companions: true,
                        ..parts
                    })
    }
}

/// Bytes of a word of a slot.
const SLOT_WORD: u64 = 16;

/// The words of each part of a slot laid out as `layout` with `parts`, 0 for a part it does not
/// hold, in the order [`placed_header`] takes them.
fn slot_words(layout: SlotLayout, parts: SlotParts) -> [u32; 8] {
    let only = |held: bool, words: u32| if held { words } else { 0 };
    [
        PATH_HOT_WORDS,
        parts.cold_words,
        parts.manifold_words,
        only(parts.chain, PATH_CHAIN_WORDS),
        only(parts.spectral, PATH_SPECTRAL_WORDS),
        only(parts.debug, 1),
        only(parts.bounces, PATH_BOUNCE_WORDS) + only(parts.packs, PATH_PACKED_WORDS),
        layout.record_words,
    ]
}

/// The bytes of each of [`slot_words`] for the slots of a slice of `items` paths laid out as
/// `layout` with `parts`.
pub(crate) fn range_bytes(items: u32, layout: SlotLayout, parts: SlotParts) -> [u64; 8] {
    let slots = u64::from(slots(items, layout, parts));
    slot_words(layout, parts).map(|words| u64::from(words) * slots * SLOT_WORD)
}

/// [`range_bytes`] of the slots [`LaunchMemory::view`] makes.
pub(crate) fn view_slot_bytes(extent: [u32; 2], parts: SlotParts, sparse: bool) -> [u64; 8] {
    let layout = SlotLayout::view(sparse, GpuPtr::NULL);
    range_bytes(extent[0] * extent[1], layout, parts)
}

/// [`range_bytes`] of the slots [`LaunchMemory::full`] makes.
pub(crate) fn full_slot_bytes(
    extent: [u32; 2],
    block: u32,
    parts: SlotParts,
    sparse: bool,
) -> [u64; 8] {
    let paths = full_paths(extent, block);
    range_bytes(paths, SlotLayout::full(sparse, 0, block), parts)
}

/// `header` over the slots whose words lie in `words`, a range of each of [`slot_words`].
fn placed_header(
    device: &Device,
    header: LaunchHeader,
    words: &[Range],
    name: &str,
) -> Result<Allocation<LaunchHeader>, Error> {
    let [
        hot,
        cold,
        manifold,
        chain,
        spectral,
        debug,
        bounces,
        records,
    ] = words
    else {
        unreachable!("a range per part");
    };
    let mut placed = device.gpu_malloc(MemoryKind::Upload, 1, name)?;
    placed.as_mut_slice().expect("mapped")[0] = LaunchHeader {
        hot: hot.gpu(),
        cold: cold.gpu(),
        manifold: manifold.gpu(),
        records: records.gpu(),
        chain: chain.gpu(),
        spectral: spectral.gpu(),
        debug: debug.gpu(),
        bounces: bounces.gpu(),
        ..header
    };
    Ok(placed)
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

impl Replays {
    /// Room for `items` paths in launches of `slots`: the list's struct, the extents of its launches
    /// and its pixels, one after another.
    fn new(device: &Device, items: u32, slots: u32, name: &str) -> Result<Self, Error> {
        let launches = items.div_ceil(slots);
        let head = (size_of::<ReplayList>() as u64).div_ceil(16);
        let cleared = head + u64::from(launches);
        let list = device.gpu_malloc::<[u32; 4]>(
            MemoryKind::DeviceLocal,
            cleared + u64::from(items).div_ceil(4),
            &format!("{name} replays"),
        )?;
        let mut empty = device.gpu_malloc::<[u32; 4]>(
            MemoryKind::Upload,
            cleared,
            &format!("{name} empty replays"),
        )?;
        let words = empty.as_mut_slice().expect("mapped");
        words.fill([0, 1, 1, 0]);
        let none = ReplayList {
            count: 0,
            slots,
            extents: list.gpu().offset(head).cast(),
            pixels: list.gpu().offset(cleared).cast(),
        };
        bytemuck::cast_slice_mut(words)[..size_of::<ReplayList>()]
            .copy_from_slice(bytemuck::bytes_of(&none));
        Ok(Self {
            extents: none.extents,
            list,
            empty,
            launches,
        })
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
/// own keep; the word that a view's paths keep where one launch may leave them for
/// another; and the list of companion wavelengths, which a view's real-time paths that may split
/// keep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotParts {
    pub(crate) cold_words: u32,
    pub(crate) manifold_words: u32,
    pub(crate) chain: bool,
    pub(crate) spectral: bool,
    pub(crate) debug: bool,
    pub(crate) bounces: bool,
    pub(crate) packs: bool,
    pub(crate) companions: bool,
}

impl SlotParts {
    /// Whether launches over lists of the paths that go on run them.
    fn lists_paths(self) -> bool {
        self.bounces || self.packs
    }
}

/// Entries of the companion list of `items` paths in launches of `slots`: three a path, in at most
/// COMPANION_LAUNCHES launches.
fn companion_capacity(items: u32, slots: u32) -> u32 {
    let most = u64::from(COMPANION_LAUNCHES) * u64::from(slots);
    u32::try_from((3 * u64::from(items)).min(most)).unwrap_or(u32::MAX)
}

/// The bytes of a slot laid out as `layout` with `parts`.
fn slot_bytes(layout: SlotLayout, parts: SlotParts) -> u64 {
    let words = slot_words(layout, parts);
    SLOT_WORD * words.iter().map(|n| u64::from(*n)).sum::<u64>()
}

/// The slots of a launch of `items` paths laid out as `layout` with `parts`.
fn slots(items: u32, layout: SlotLayout, parts: SlotParts) -> u32 {
    let most = MAX_SLOT_BYTES / slot_bytes(layout, parts);
    let most = if parts.bounces {
        most.min(MAX_BOUNCE_SLOTS)
    } else {
        most
    };
    u64::from(items).clamp(1, most) as u32
}

/// The full paths of a view of `extent` pixels, one of each block `block` pixels on a side
/// (`LIGHT_FULL_PATHS`).
pub(crate) fn full_paths(extent: [u32; 2], block: u32) -> u32 {
    let [columns, rows] = extent.map(|e| e.div_ceil(block));
    columns * rows
}

/// What a view's paths keep in the pipeline: the slots of its own paths, of its full paths where a
/// launch of their own runs them, of its update paths and of the caustic photons that run in it,
/// each made at the first frame that runs them.
#[derive(Default)]
pub(crate) struct LaunchMemory {
    view: Option<SourceMemory>,
    full: Option<SourceMemory>,
    update: Option<SourceMemory>,
    photons: Option<SourceMemory>,
}

impl LaunchMemory {
    /// Slots in `words`, ranges of [`view_slot_bytes`], for a slice of a view of `extent` pixels
    /// with `parts`, whose pipeline may run sparse paths where `sparse`, made again where those it
    /// holds do not fit. Its paths list those that run again with its full ones, which are made
    /// before it.
    pub(crate) fn view(
        &mut self,
        device: &Device,
        words: &Arc<[Range]>,
        extent: [u32; 2],
        parts: SlotParts,
        sparse: bool,
    ) -> Result<&mut SourceMemory, Error> {
        let replays = self
            .full
            .as_ref()
            .and_then(|full| full.replays.as_ref())
            .map_or(GpuPtr::NULL, |r| r.list.gpu().cast());
        fitted(
            &mut self.view,
            device,
            words,
            extent[0] * extent[1],
            SlotLayout::view(sparse, replays),
            parts,
            "launched view",
        )
    }

    /// As [`Self::view`], for its full paths, one of each `block` x `block` pixels, in ranges of
    /// [`full_slot_bytes`]. They keep the light through solid glass for their blocks where they take
    /// it `apart`. Those of a view's background layer, a path a pixel, take the same slots after
    /// them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn full(
        &mut self,
        device: &Device,
        words: &Arc<[Range]>,
        extent: [u32; 2],
        block: u32,
        apart: bool,
        parts: SlotParts,
        sparse: bool,
    ) -> Result<&mut SourceMemory, Error> {
        let paths = full_paths(extent, block);
        let blocks = if apart { paths } else { 0 };
        fitted(
            &mut self.full,
            device,
            words,
            paths,
            SlotLayout::full(sparse, blocks, block),
            parts,
            "launched full",
        )
    }

    /// Empties the list of the view's paths that run again, where its full paths hold one
    /// ([`Self::full`]).
    pub(crate) fn clear_replays(&self, list: &mut CommandList<'_>) -> Option<ListedLaunches> {
        self.full.as_ref()?.clear_replays(list)
    }

    /// Frees the slots of its full paths, where no frame runs any.
    pub(crate) fn drop_full(&mut self) {
        self.full = None;
    }

    /// The slots of a view's own paths and then of its full ones, as [`Self::view`] and
    /// [`Self::full`] last made them.
    pub(crate) fn of_view(&mut self) -> impl Iterator<Item = &mut SourceMemory> {
        [&mut self.view, &mut self.full].into_iter().flatten()
    }

    /// Slots in `words`, ranges of [`range_bytes`] of as many paths or more, for a slice of a view's
    /// `update` update paths with `parts`, made again where those it holds do not fit.
    pub(crate) fn update(
        &mut self,
        device: &Device,
        words: &Arc<[Range]>,
        update: u32,
        parts: SlotParts,
    ) -> Result<&SourceMemory, Error> {
        fitted(
            &mut self.update,
            device,
            words,
            update,
            SlotLayout::update(),
            parts,
            "launched update",
        )
        .map(|m| &*m)
    }

    /// As [`Self::update`], for a launch of `photons` caustic photons.
    pub(crate) fn photons(
        &mut self,
        device: &Device,
        words: &Arc<[Range]>,
        photons: u32,
        parts: SlotParts,
    ) -> Result<&SourceMemory, Error> {
        fitted(
            &mut self.photons,
            device,
            words,
            photons,
            SlotLayout::photon(),
            parts,
            "launched photons",
        )
        .map(|m| &*m)
    }

    /// Reads back what the companions of the view's paths and of its full ones asked for in a frame
    /// in frame slot `slot` (`SourceMemory::read_back_companions`).
    pub(crate) fn read_back_companions(&self, list: &mut CommandList<'_>, slot: usize) {
        for memory in [&self.view, &self.full].into_iter().flatten() {
            memory.read_back_companions(list, slot);
        }
    }

    /// Whether a frame launched the view's paths.
    pub(crate) fn launched(&self) -> bool {
        self.view.is_some()
    }
}

/// The slots `memory` holds, moved to `words`, and made again for `items` paths laid out as `layout`
/// with `parts` where they do not fit.
fn fitted<'a>(
    memory: &'a mut Option<SourceMemory>,
    device: &Device,
    words: &Arc<[Range]>,
    items: u32,
    layout: SlotLayout,
    parts: SlotParts,
    name: &str,
) -> Result<&'a mut SourceMemory, Error> {
    let needs = range_bytes(items, layout, parts);
    debug_assert!(
        words.iter().zip(needs).all(|(w, needed)| w.bytes >= needed),
        "{name}: ranges too short for {needs:?}"
    );
    if !memory
        .as_ref()
        .is_some_and(|m| m.fits(items, layout, parts))
    {
        *memory = None;
        let made = SourceMemory::new(device, words, items, layout, parts, name)?;
        log::debug!(
            "{name}: {} slots of {} bytes",
            made.slots,
            slot_bytes(layout, parts)
        );
        *memory = Some(made);
    }
    let memory = memory.as_mut().expect("made above");
    memory.follow(device, words, name)?;
    Ok(memory)
}
