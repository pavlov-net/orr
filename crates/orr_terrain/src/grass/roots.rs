//! What a field keeps of its site's answers from frame to frame.

use orr::gpu::{Allocation, Device, MemoryKind};
use orr_math::{DVec3, IVec2};

use super::settings::Capacity;
use crate::Result;
use crate::gpu::{Field, Rooted, TileItems};
use crate::shaders::grass::blades::SLICE;

/// What the kept answers hold for: they are asked again when any of it but the turn and the
/// window changes.
#[derive(Clone, Copy)]
pub(super) struct Turn {
    /// Counts the frames recorded.
    turn: u32,
    /// The window's first tile.
    pub(super) first: IVec2,
    pub(super) origin: DVec3,
    pub(super) palettes: usize,
    pub(super) site_version: u64,
}

impl Turn {
    pub(super) fn new(first: IVec2, origin: DVec3, palettes: usize, site_version: u64) -> Self {
        Self {
            turn: 1,
            first,
            origin,
            palettes,
            site_version,
        }
    }

    fn holds(&self, now: &Self) -> bool {
        self.origin == now.origin
            && self.palettes == now.palettes
            && self.site_version == now.site_version
    }
}

/// The site's answers under the blades of the last frame's draw items, in pages of an item each.
/// An item that the last frame had too keeps its page, and pages without one go to the new.
pub(super) struct Roots {
    /// Two each, by turn: this frame's and the last one's.
    tile_items: Allocation<TileItems>,
    pages: Allocation<u32>,
    rooted: Allocation<Rooted>,
    known: Allocation<u32>,
    turns: Allocation<u32>,
    free: Allocation<u32>,
    /// Mapped, so that it starts at 0, which no frame has for its turn.
    last_turn: Allocation<u32>,
    page_count: u32,
    tiles: u64,
    items: u64,
    /// The frame written, until it is recorded.
    written: Option<Turn>,
    recorded: Option<Turn>,
}

impl Roots {
    /// Room for `blades` answers of a field of `tiles` tiles, and no more than its items can use.
    pub(super) fn new(gpu: &Device, tiles: u32, capacity: Capacity, blades: u32) -> Result<Self> {
        let page_count = (blades / SLICE).min(capacity.items);
        let (tiles, items) = (u64::from(tiles), u64::from(capacity.items.max(1)));
        let pages = u64::from(page_count.max(1));
        let words = |n, name| gpu.gpu_malloc::<u32>(MemoryKind::DeviceLocal, n, name);
        let mut last_turn = gpu.gpu_malloc(MemoryKind::Readback, 1, "grass last turn")?;
        last_turn
            .as_mut_slice()
            .expect("readback memory is mapped")
            .fill(0);
        Ok(Self {
            tile_items: gpu.gpu_malloc(MemoryKind::DeviceLocal, 2 * tiles, "grass tile items")?,
            pages: words(2 * items, "grass item pages")?,
            rooted: gpu.gpu_malloc(
                MemoryKind::DeviceLocal,
                if page_count > 0 {
                    pages * u64::from(SLICE)
                } else {
                    1
                },
                "grass roots",
            )?,
            known: words(pages, "grass known windows")?,
            turns: words(pages, "grass page turns")?,
            free: words(pages, "grass free pages")?,
            last_turn,
            page_count,
            tiles,
            items,
            written: None,
            recorded: None,
        })
    }

    pub(super) fn page_count(&self) -> u32 {
        self.page_count
    }

    /// Fills in what the kernels of the frame `now` read of them.
    pub(super) fn write(&mut self, now: Turn, field: &mut Field) {
        let last = self.recorded;
        let turn = last.map_or(1, |l| l.turn.wrapping_add(1));
        let kept = last.filter(|l| l.holds(&now));
        self.written = Some(Turn { turn, ..now });
        let half = u64::from(turn & 1);
        field.tile_items = self.tile_items.gpu().offset(half * self.tiles);
        field.tile_items_before = self.tile_items.gpu().offset((1 - half) * self.tiles);
        field.pages = self.pages.gpu().offset(half * self.items);
        field.pages_before = self.pages.gpu().offset((1 - half) * self.items);
        field.rooted = self.rooted.gpu();
        field.page_known = self.known.gpu();
        field.page_turns = self.turns.gpu();
        field.free_pages = self.free.gpu();
        field.last_turn = self.last_turn.gpu();
        field.page_count = self.page_count;
        field.turn = turn;
        field.keeps = kept.is_some().into();
        let before = kept.map_or(IVec2::ZERO, |l| l.first);
        [field.before_x, field.before_z] = before.to_array();
    }

    /// The kernels of the frame last written are in its command list.
    pub(super) fn record(&mut self) {
        self.recorded = self.written.take();
    }

    pub(super) fn bytes(&self) -> u64 {
        size_of::<TileItems>() as u64 * self.tile_items.len()
            + size_of::<Rooted>() as u64 * self.rooted.len()
            + 4 * (self.pages.len() + self.known.len() + self.turns.len() + self.free.len())
    }
}
