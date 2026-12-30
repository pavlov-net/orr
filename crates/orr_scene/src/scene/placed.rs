//! What copies placed alike share, an entry of the scene's `placed` table each.

use orr_gpu::Device;
use rustc_hash::FxHashMap;

use super::{CopyKey, NO_MATERIAL_SET, SetKey, Shown};
use crate::table::Table;
use crate::{ModelId, PlacedGpu, Result};

/// What the copies of an entry share.
#[derive(Clone, Copy)]
pub(crate) struct Placed {
    pub(crate) record: PlacedGpu,
    pub(crate) shown: Shown,
    /// With a material base, the set its run shows.
    pub(crate) set: u8,
}

impl Placed {
    /// What an empty slot shares with others.
    fn none() -> Self {
        Self {
            record: bytemuck::Zeroable::zeroed(),
            shown: Shown::Nothing,
            set: 0,
        }
    }

    /// What tells it from others; its run follows from its set row.
    fn key(&self) -> Key {
        let record = PlacedGpu {
            run: 0,
            ..self.record
        };
        (bytemuck::cast(record), self.shown, self.set)
    }

    /// The one model its copies show.
    pub(super) fn model(&self) -> Option<ModelId> {
        match self.shown {
            Shown::Model(model) => Some(model),
            Shown::Nothing | Shown::OneOf(_) => None,
        }
    }

    /// The groups its copies read their transforms and their poses or palettes from; 0 for none.
    pub(super) fn groups(&self) -> [u32; 2] {
        [self.record.group, self.record.pose_group]
    }

    /// What its copies count as.
    pub(super) fn copy(&self) -> CopyKey {
        (self.shown, self.posed())
    }

    /// Whether its copies take a pose or a palette.
    pub(super) fn posed(&self) -> bool {
        self.record.pose_group != 0
    }

    /// The set row its copies show, which their entry holds, if any.
    pub(super) fn row(&self) -> Option<SetKey> {
        let model = self.model()?;
        let base = self.record.material_base;
        (base != NO_MATERIAL_SET).then_some((model, base, self.set))
    }

    /// The sections that the copies of a page's prototype hide.
    pub(super) fn page_mask(&self) -> u16 {
        (self.record.shared >> 16) as u16
    }

    /// The emissive list entries of the copies in slots `first..first + count`, placed by hand.
    pub(super) fn entries(&self, first: u32, count: u32) -> (u32, u32) {
        let each = self.record.emissive_count;
        let start = self.record.first_emissive;
        (start.wrapping_add(first.wrapping_mul(each)), count * each)
    }

    /// Has the copy in slot `first` take its `each` entries of the emissive list from `entry` on, and
    /// the slots after it those that follow.
    pub(super) fn take_entries(&mut self, first: u32, entry: u32, each: u32) {
        self.record.emissive_count = each;
        self.record.first_emissive = if each > 0 {
            entry.wrapping_sub(first.wrapping_mul(each))
        } else {
            0
        };
    }
}

type Key = ([u32; size_of::<PlacedGpu>() / 4], Shown, u8);

/// The entries of the `placed` table that copies hold.
pub(crate) struct PlacedRows {
    /// By entry, what it holds and how many copies hold it. The first is [`Placed::none()`].
    rows: Vec<(Placed, u32)>,
    /// By what they share, the entries of copies placed by hand.
    entries: FxHashMap<Key, u32>,
    /// Entries to write at the next update.
    fresh: Vec<u32>,
    /// Entries that the last copy left in a frame, free once that frame has completed.
    left: Vec<(u64, u32)>,
}

impl PlacedRows {
    /// None but the one of empty slots, the first of `table`, which reads as zero.
    pub(super) fn new(device: &Device, table: &Table<PlacedGpu>) -> Result<Self> {
        let none = table.alloc(device, 1)?;
        debug_assert_eq!(none, 0, "the table is new");
        Ok(Self {
            rows: vec![(Placed::none(), 1)],
            entries: FxHashMap::default(),
            fresh: Vec::new(),
            left: Vec::new(),
        })
    }

    pub(super) fn get(&self, entry: u32) -> &Placed {
        &self.rows[entry as usize].0
    }

    /// A new entry for `count` copies that share `placed`, which copies placed `by_hand` find again.
    pub(super) fn add(
        &mut self,
        device: &Device,
        table: &Table<PlacedGpu>,
        placed: Placed,
        count: u32,
        by_hand: bool,
    ) -> Result<u32> {
        let entry = table.alloc(device, 1)?;
        if self.rows.len() <= entry as usize {
            self.rows.resize(entry as usize + 1, (Placed::none(), 0));
        }
        self.rows[entry as usize] = (placed, count);
        self.fresh.push(entry);
        if by_hand {
            self.entries.insert(placed.key(), entry);
        }
        Ok(entry)
    }

    /// The entry of the copies placed by hand that share `placed`, if there are any, which `count`
    /// more then hold.
    pub(super) fn share(&mut self, placed: &Placed, count: u32) -> Option<u32> {
        let entry = *self.entries.get(&placed.key())?;
        self.rows[entry as usize].1 += count;
        Some(entry)
    }

    /// Counts `count` copies of `entry` gone in `frame`. What they shared, where they were the last.
    pub(super) fn leave(&mut self, entry: u32, count: u32, frame: u64) -> Option<Placed> {
        let (placed, held) = &mut self.rows[entry as usize];
        *held -= count;
        if *held > 0 {
            return None;
        }
        let key = placed.key();
        if self.entries.get(&key) == Some(&entry) {
            self.entries.remove(&key);
        }
        self.left.push((frame, entry));
        Some(*placed)
    }

    /// Changes the emissive list entries of the copies of `entry`, from [`Self::add`].
    pub(super) fn move_entries(&mut self, entry: u32, first: u32, each: u32) {
        self.rows[entry as usize].0.take_entries(0, first, each);
        self.fresh.push(entry);
    }

    /// The entries to write, in order, a run each.
    pub(crate) fn fresh(&mut self) -> Vec<(u32, Vec<PlacedGpu>)> {
        self.fresh.sort_unstable();
        self.fresh.dedup();
        let runs = self.fresh.chunk_by(|a, b| a + 1 == *b);
        runs.map(|run| (run[0], run.iter().map(|&e| self.get(e).record).collect()))
            .collect()
    }

    /// The update that wrote [`Self::fresh`] was submitted.
    pub(super) fn submitted(&mut self) {
        self.fresh = Vec::new();
    }

    /// Frees the entries left in frames at or before `completed`.
    pub(crate) fn retire(&mut self, table: &Table<PlacedGpu>, completed: u64) {
        self.left.retain(|&(frame, entry)| {
            let done = frame <= completed;
            if done {
                table.free(entry, 1);
            }
            !done
        });
    }
}
