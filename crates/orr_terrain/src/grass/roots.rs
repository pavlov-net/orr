//! What a field keeps of its site's answers from frame to frame.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use orr::gpu::{Allocation, CommandList, Device, MemoryKind};
use orr_math::{DVec3, IVec2};

use super::settings::Capacity;
use crate::Result;
use crate::gpu::{self, Rooted, TileItems};
use crate::shaders::grass::blades::SLICE;

/// What the site's answers hold for: another asks for them again.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Answers {
    pub(super) origin: DVec3,
    pub(super) palettes: usize,
    pub(super) site_version: u64,
}

/// The site's answers under the blades of the last frame's draw items, in pages of an item each.
/// An item that the last frame had too keeps its page, and pages without one go to the new.
pub(super) struct Roots {
    /// Two halves each, by turn: this frame's and the last one's.
    tile_items: Allocation<TileItems>,
    pages: Allocation<u32>,
    rooted: Allocation<Rooted>,
    known: Allocation<u32>,
    turns: Allocation<u32>,
    free: Allocation<u32>,
    page_count: u32,
    /// Counts the frames recorded.
    turn: u32,
    /// The first tile and the answers of the frame written, until it is recorded.
    written: Option<(IVec2, Answers)>,
    recorded: Option<(IVec2, Answers)>,
    /// Set where the GPU never ran the frame recorded.
    lost: Arc<AtomicBool>,
}

impl Roots {
    /// Room for `blades` answers of a field of `tiles` tiles, and no more than its items can use.
    pub(super) fn new(gpu: &Device, tiles: u32, capacity: Capacity, blades: u32) -> Result<Self> {
        let page_count = (blades / SLICE).min(capacity.items);
        let pages = u64::from(page_count.max(1));
        let words = |n, name| gpu.gpu_malloc::<u32>(MemoryKind::DeviceLocal, n, name);
        Ok(Self {
            tile_items: gpu.gpu_malloc(
                MemoryKind::DeviceLocal,
                2 * u64::from(tiles),
                "grass tile items",
            )?,
            pages: words(2 * u64::from(capacity.items.max(1)), "grass item pages")?,
            rooted: gpu.gpu_malloc(
                MemoryKind::DeviceLocal,
                pages * u64::from(SLICE),
                "grass roots",
            )?,
            known: words(pages, "grass known windows")?,
            turns: words(pages, "grass page turns")?,
            free: words(pages, "grass free pages")?,
            page_count,
            turn: 0,
            written: None,
            recorded: None,
            lost: Arc::default(),
        })
    }

    pub(super) fn page_count(&self) -> u32 {
        self.page_count
    }

    /// What the kernels of a frame read of them whose first tile is `first`.
    pub(super) fn write(&mut self, first: IVec2, answers: Answers) -> gpu::Roots {
        if self.lost.swap(false, Ordering::Relaxed) {
            self.recorded = None;
        }
        self.written = Some((first, answers));
        let turn = self.turn.wrapping_add(1);
        let half = u64::from(turn & 1);
        let (tiles, items) = (self.tile_items.len() / 2, self.pages.len() / 2);
        let (before, was) = self.recorded.unzip();
        let [before_x, before_z] = before.unwrap_or_default().to_array();
        gpu::Roots {
            tile_items: self.tile_items.gpu().offset(half * tiles),
            tile_items_before: self.tile_items.gpu().offset((1 - half) * tiles),
            pages: self.pages.gpu().offset(half * items),
            pages_before: self.pages.gpu().offset((1 - half) * items),
            rooted: self.rooted.gpu(),
            known: self.known.gpu(),
            turns: self.turns.gpu(),
            free: self.free.gpu(),
            page_count: self.page_count,
            turn,
            keeps: (self.page_count > 0 && was == Some(answers)).into(),
            before_x,
            before_z,
            _pad0: 0,
        }
    }

    /// The kernels of the frame last written are in `list`.
    pub(super) fn record(&mut self, list: &mut CommandList<'_>) {
        self.turn = self.turn.wrapping_add(1);
        self.recorded = self.written.take();
        list.when_lost(&self.lost);
    }

    pub(super) fn bytes(&self) -> u64 {
        self.tile_items.size()
            + self.rooted.size()
            + self.pages.size()
            + self.known.size()
            + self.turns.size()
            + self.free.size()
    }
}
