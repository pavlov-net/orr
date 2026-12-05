//! The slots of a source's paths in the pipeline and their records, as `path/state.slang`
//! lays them out: [`PATH_HOT_WORDS`] words of every slot and a record by the source, which the
//! launch's header (`LaunchHeader`) places.

use orr_scene::orr_gpu::{Allocation, CommandList, Device, GpuPtr, Hazards, MemoryKind, Stages};

use crate::Error;
use crate::shaders::consts::{
    COMPANION_LAUNCHES, PATH_COLD_WORDS, PATH_HOT_WORDS, PATH_MANIFOLD_WORDS,
    PATH_PHOTON_RECORD_WORDS, PATH_SPECTRAL_WORDS, PATH_UPDATE_RECORD_WORDS,
    PATH_VIEW_RECORD_WORDS,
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
/// a frame copies over it before its paths, and the entries.
struct Companions {
    list: Allocation<CompanionList>,
    empty: Allocation<CompanionList>,
    _entries: Allocation<[u32; 2]>,
    capacity: u32,
    launches: u32,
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

    /// Empties its companions' list for a frame's paths, where it keeps one, ordered before
    /// launches that read or append to it. A launch over them takes its extents from the list
    /// ([`Self::companion_extents`]).
    pub(crate) fn clear_companions(&self, list: &mut CommandList<'_>) {
        if let Some(c) = &self.companions {
            list.barrier(Stages::RAY, Stages::TRANSFER, Hazards::empty());
            list.copy(
                c.list.gpu().cast(),
                c.empty.gpu().cast(),
                size_of::<CompanionList>() as u64,
            );
            list.barrier(Stages::TRANSFER, Stages::RAY, Hazards::empty());
        }
    }

    /// The extents of the launches over its companions and how many there are, where it keeps
    /// them.
    pub(crate) fn companion_extents(&self) -> Option<(GpuPtr<RayList>, u32)> {
        self.companions.as_ref().map(|c| {
            let extents = std::mem::offset_of!(CompanionList, extents) as u64;
            (c.list.gpu().cast::<u8>().offset(extents).cast(), c.launches)
        })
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
    /// entries a path, in launches of `slots`, at most COMPANION_LAUNCHES. A path that splits
    /// where the list is full goes on alone.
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
            _pad: 0,
            extents: [none; COMPANION_LAUNCHES as usize],
            entries: entries.gpu(),
        };
        Ok(Self {
            list,
            empty,
            _entries: entries,
            capacity,
            launches: capacity.div_ceil(slots),
        })
    }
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
