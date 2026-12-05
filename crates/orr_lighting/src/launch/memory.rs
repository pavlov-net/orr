//! The slots of a source's paths in the pipeline and their records, as `path/state.slang`
//! lays them out: [`PATH_HOT_WORDS`] words of every slot and a record by the source, which the
//! launch's header (`LaunchHeader`) places.

use orr_scene::orr_gpu::{Allocation, CommandList, Device, GpuPtr, Hazards, MemoryKind, Stages};

use crate::Error;
use crate::scene::FRAME_SLOTS;
use crate::shaders::consts::{
    COMPANION_LAUNCHES, PATH_COLD_WORDS, PATH_HOT_WORDS, PATH_MANIFOLD_WORDS,
    PATH_PHOTON_RECORD_WORDS, PATH_SPECTRAL_WORDS, PATH_UPDATE_RECORD_WORDS,
    PATH_VIEW_RECORD_WORDS, SNAPSHOT_WORDS,
};
use crate::shaders::types::{CompanionList, LaunchHeader, RayList};

/// Paths of a source one launch runs at most, which bounds the memory a view's paths keep: a
/// source with more runs them in slices.
const MAX_SLOTS: u32 = 1 << 20;

/// What a slot of a source's paths keeps beside its hot words: its record's words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotLayout {
    record_words: u32,
}

impl SlotLayout {
    /// The slots of a view's paths.
    pub(crate) fn view() -> Self {
        Self {
            record_words: PATH_VIEW_RECORD_WORDS,
        }
    }

    /// The slots of its update paths.
    pub(crate) fn update() -> Self {
        Self {
            record_words: PATH_UPDATE_RECORD_WORDS,
        }
    }

    /// The slots of a frame's caustic photons.
    pub(crate) fn photon() -> Self {
        Self {
            record_words: PATH_PHOTON_RECORD_WORDS,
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
    companions: Option<Companions>,
    _records: Allocation<[u32; 4]>,
}

/// The list of a view's companion wavelengths (`CompanionList`): the list itself, an empty one
/// a frame copies over it before its paths, the entries and the heroes' snapshots, none until a
/// frame asks for them. Per frame slot, `asked` holds the snapshots the frame before the slot's
/// last asked for, where `recorded` says its last frame copied them there.
struct Companions {
    list: Allocation<CompanionList>,
    empty: Allocation<CompanionList>,
    entries: Allocation<[u32; 2]>,
    capacity: u32,
    slots: u32,
    _snapshots: Option<Allocation<[u32; 4]>>,
    snapshot_capacity: u32,
    /// Heroes a frame has at most: one a path.
    heroes: u32,
    asked: Allocation<u32>,
    recorded: [bool; FRAME_SLOTS],
    /// Whether a frame has emptied the list, which then holds what that frame asked for.
    emptied: bool,
}

impl SourceMemory {
    /// The slots of `items` paths, at most [`MAX_SLOTS`], laid out as `layout`, with their cold
    /// words where `cold` holds, their manifold words where `manifold` does, their chain word
    /// (`PathChain`) where `chain` does, their spectral words (`PathSpectral`) where `spectral`
    /// does and their debug word where `debug` does.
    pub(crate) fn new(
        device: &Device,
        items: u32,
        layout: SlotLayout,
        parts: SlotParts,
        name: &str,
    ) -> Result<Self, Error> {
        let SlotParts {
            cold,
            manifold,
            chain,
            spectral,
            debug,
            companions,
        } = parts;
        let slots = slots(items);
        let n = u64::from(slots);
        let words = |count: u32, what: &str| {
            device.gpu_malloc::<[u32; 4]>(
                MemoryKind::DeviceLocal,
                u64::from(count) * n,
                &format!("{name} {what}"),
            )
        };
        let hot = words(PATH_HOT_WORDS, "paths")?;
        let cold = cold
            .then(|| words(PATH_COLD_WORDS, "path interiors"))
            .transpose()?;
        let manifold = manifold
            .then(|| words(PATH_MANIFOLD_WORDS, "path manifold walks"))
            .transpose()?;
        let chain = chain.then(|| words(1, "path chains")).transpose()?;
        let spectral = spectral
            .then(|| words(PATH_SPECTRAL_WORDS, "path wavelengths"))
            .transpose()?;
        let debug = debug.then(|| words(1, "path debug views")).transpose()?;
        let records = words(layout.record_words, "path records")?;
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
            companions,
            _records: records,
        })
    }

    /// Empties its companions' list for the paths of a frame in frame slot `slot`, where it
    /// keeps one, ordered before launches that read or append to it: the extents of the launches
    /// over them and how many there are. Fails without device memory for the snapshots the
    /// frames before asked for.
    fn clear_companions(
        &mut self,
        device: &Device,
        list: &mut CommandList<'_>,
        slot: usize,
    ) -> Result<Option<(GpuPtr<RayList>, u32)>, Error> {
        let Some(c) = self.companions.as_mut() else {
            return Ok(None);
        };
        c.grow(device, slot)?;
        list.barrier(Stages::RAY, Stages::TRANSFER, Hazards::empty());
        // The list holds what the frame before asked for until it is emptied.
        if c.emptied {
            let count = std::mem::offset_of!(CompanionList, snapshot_count) as u64;
            list.copy(
                c.asked.gpu().offset(slot as u64).cast(),
                c.list.gpu().cast::<u8>().offset(count).cast(),
                size_of::<u32>() as u64,
            );
            list.barrier(Stages::TRANSFER, Stages::TRANSFER, Hazards::empty());
        }
        c.recorded[slot] = c.emptied;
        list.copy(
            c.list.gpu().cast(),
            c.empty.gpu().cast(),
            size_of::<CompanionList>() as u64,
        );
        c.emptied = true;
        list.barrier(Stages::TRANSFER, Stages::RAY, Hazards::empty());
        let extents = std::mem::offset_of!(CompanionList, extents) as u64;
        Ok(Some((
            c.list.gpu().cast::<u8>().offset(extents).cast(),
            c.capacity.div_ceil(self.slots),
        )))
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
            && self.slots == slots(items)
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
            cold: self.cold.is_some(),
            manifold: self.manifold.is_some(),
            chain: self.chain.is_some(),
            spectral: self.spectral.is_some(),
            debug: self.debug.is_some(),
            companions: self.companions.is_some(),
        }
    }
}

impl Companions {
    /// The list of the companions of `items` paths that may split into four wavelengths, three
    /// entries a path, in launches of `slots`, at most COMPANION_LAUNCHES, with no snapshots yet.
    /// A path that splits where the list or the snapshots are full goes on alone.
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
        let asked = device.gpu_malloc::<u32>(
            MemoryKind::Readback,
            FRAME_SLOTS as u64,
            &format!("{name} companion snapshots asked"),
        )?;
        let empty = empty_list(device, capacity, slots, entries.gpu(), None, 0)?;
        Ok(Self {
            list,
            empty,
            entries,
            capacity,
            slots,
            _snapshots: None,
            snapshot_capacity: 0,
            heroes: items,
            asked,
            recorded: [false; FRAME_SLOTS],
            emptied: false,
        })
    }

    /// Grows the snapshots to what the frame before `slot`'s last asked for, rounded up to a
    /// power of two, before a frame in `slot` records anything that reads them. The frames in
    /// flight hold the snapshots and the empty list they replace until they complete.
    fn grow(&mut self, device: &Device, slot: usize) -> Result<(), Error> {
        // The slot's last frame has completed, so its copy of what was asked has landed.
        if !self.recorded[slot] {
            return Ok(());
        }
        let asked = self.asked.as_slice().expect("mapped")[slot];
        if asked <= self.snapshot_capacity {
            return Ok(());
        }
        let capacity = asked
            .checked_next_power_of_two()
            .map_or(self.heroes, |n| n.min(self.heroes));
        let snapshots = device.gpu_malloc::<[u32; 4]>(
            MemoryKind::DeviceLocal,
            u64::from(SNAPSHOT_WORDS) * u64::from(capacity),
            "companion snapshots",
        )?;
        self.empty = empty_list(
            device,
            self.capacity,
            self.slots,
            self.entries.gpu(),
            Some(&snapshots),
            capacity,
        )?;
        self._snapshots = Some(snapshots);
        self.snapshot_capacity = capacity;
        Ok(())
    }
}

/// The empty companion list a frame starts from: `capacity` entries at `entries`, in launches of
/// `slots`, and `snapshot_capacity` snapshots at `snapshots`.
fn empty_list(
    device: &Device,
    capacity: u32,
    slots: u32,
    entries: GpuPtr<[u32; 2]>,
    snapshots: Option<&Allocation<[u32; 4]>>,
    snapshot_capacity: u32,
) -> Result<Allocation<CompanionList>, Error> {
    let mut empty =
        device.gpu_malloc::<CompanionList>(MemoryKind::Upload, 1, "empty companion list")?;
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
        entries,
        snapshots: snapshots.map_or(GpuPtr::NULL, Allocation::gpu),
        snapshot_capacity,
        _pad: 0,
    };
    Ok(empty)
}

/// The parts a slot holds beside its hot words and its record: its cold words, which paths that
/// may meet a layer, an interior or a walk keep; the words of manifold next-event estimation, which
/// paths that a directional light may reach through the surfaces of solid glass keep; the chain
/// word, which paths that may gather caustic photons keep; the spectral words, which paths that
/// may split by wavelength keep; and the debug word, which paths whose pipeline may show a debug
/// view keep; and the list of companion wavelengths, which a view's real-time paths that may split
/// keep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotParts {
    pub(crate) cold: bool,
    pub(crate) manifold: bool,
    pub(crate) chain: bool,
    pub(crate) spectral: bool,
    pub(crate) debug: bool,
    pub(crate) companions: bool,
}

/// Entries of the companion list of `items` paths in launches of `slots`: three a path, in at most
/// COMPANION_LAUNCHES launches.
fn companion_capacity(items: u32, slots: u32) -> u32 {
    let most = u64::from(COMPANION_LAUNCHES) * u64::from(slots);
    u32::try_from((3 * u64::from(items)).min(most)).unwrap_or(u32::MAX)
}

fn slots(items: u32) -> u32 {
    items.clamp(1, MAX_SLOTS)
}

/// What a view's paths keep in the pipeline: its own paths' slots and its update paths', each made
/// at the first frame that runs them.
#[derive(Default)]
pub(crate) struct LaunchMemory {
    view: Option<SourceMemory>,
    update: Option<SourceMemory>,
}

impl LaunchMemory {
    /// Slots for a slice of a view of `pixels` pixels with `parts`, made again where those it holds
    /// do not fit.
    pub(crate) fn view(
        &mut self,
        device: &Device,
        pixels: u32,
        parts: SlotParts,
    ) -> Result<&SourceMemory, Error> {
        fitted(
            &mut self.view,
            device,
            pixels,
            SlotLayout::view(),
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
    }

    /// Empties the view's companion list for the paths of a frame in frame slot `slot`, where its
    /// slots keep one (`SourceMemory::clear_companions`).
    pub(crate) fn clear_companions(
        &mut self,
        device: &Device,
        list: &mut CommandList<'_>,
        slot: usize,
    ) -> Result<Option<(GpuPtr<RayList>, u32)>, Error> {
        match self.view.as_mut() {
            Some(view) => view.clear_companions(device, list, slot),
            None => Ok(None),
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
) -> Result<&'a SourceMemory, Error> {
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
    Ok(memory.as_ref().expect("made above"))
}
