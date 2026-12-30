//! Device tables that grow with what they hold.
//!
//! Records name the entries they write by address, and kernels reach a table through the scene
//! root each frame. A grow takes a new allocation at once, so the ids it hands out and the
//! records written after it name the new one. The frame's upload then moves the table: the
//! entries the GPU holds copy to the new allocation before the scatter, and the frame's
//! records into an old one follow their entries. Frames recorded before the move read the old
//! allocation, which is freed once the submit that moved the table has completed. The next
//! frame moves the table again where that one was never submitted.

use std::ops::Range;
use std::sync::Mutex;

use bytemuck::Pod;
use orr_gpu::{Allocation, Device, GpuPtr, MemoryKind, MemoryPriority};

use crate::memory::RangeAllocator;
use crate::shares::scene_malloc;
use crate::upload::Record;
use crate::{Error, Result};

/// A copy the frame's upload makes before its scatter: destination, source and bytes.
pub(crate) type TableCopy = (GpuPtr<u8>, GpuPtr<u8>, u64);

/// The entries a table of `capacity` grows to for `count` more: twice what it holds at least,
/// so the entries it copies across its grows stay within twice what it ends up holding, and
/// `limit` at most. Fails when `limit` holds no `count` more.
pub(crate) fn grown(what: &'static str, capacity: u32, count: u32, limit: u32) -> Result<u32> {
    grown_by(what, capacity, count, limit, capacity)
}

/// `n` and a quarter more.
pub(crate) fn with_quarter(n: u32) -> u32 {
    n.saturating_add(n / 4)
}

/// The most entries that [`grown_large`] doubles a table at.
const LARGE: u32 = 1 << 16;

/// As [`grown`], for a table that may hold millions of entries: past [`LARGE`] it grows by as
/// many, or by a quarter where that is more, which leaves less of it empty and copies up to four
/// times what it ends up holding. [`Column::grow_with`] frees what it outgrows within a frame.
pub(crate) fn grown_large(
    what: &'static str,
    capacity: u32,
    count: u32,
    limit: u32,
) -> Result<u32> {
    let step = capacity.min(LARGE).max(capacity / 4);
    grown_by(what, capacity, count, limit, step)
}

/// `capacity` and `count` more, or `step` more where that is more and `limit` holds it.
fn grown_by(what: &'static str, capacity: u32, count: u32, limit: u32, step: u32) -> Result<u32> {
    let wanted = capacity
        .checked_add(count)
        .filter(|&n| n <= limit)
        .ok_or(Error::Capacity {
            what,
            capacity: limit,
        })?;
    Ok(wanted.max(capacity.saturating_add(step).min(limit)))
}

/// The entries a table of `capacity` grows to for `count` more, as [`grown`] says, and what
/// `make` makes for them. Where memory has no room for that, it grows by an eighth beyond what it
/// needs, or to that alone.
pub(crate) fn grow<R>(
    what: &'static str,
    capacity: u32,
    count: u32,
    limit: u32,
    make: impl FnMut(u32) -> Result<R>,
) -> Result<(u32, R)> {
    let entries = grown(what, capacity, count, limit)?;
    grow_within_memory(entries, capacity, count, make)
}

/// As [`grow`], but to the entries that [`grown_large`] says.
pub(crate) fn grow_large<R>(
    what: &'static str,
    capacity: u32,
    count: u32,
    limit: u32,
    make: impl FnMut(u32) -> Result<R>,
) -> Result<(u32, R)> {
    let entries = grown_large(what, capacity, count, limit)?;
    grow_within_memory(entries, capacity, count, make)
}

/// `entries`, or fewer as [`grow`] says, and what `make` makes for them.
fn grow_within_memory<R>(
    entries: u32,
    capacity: u32,
    count: u32,
    mut make: impl FnMut(u32) -> Result<R>,
) -> Result<(u32, R)> {
    let needed = capacity + count;
    for entries in [entries, entries.min(needed.saturating_add(capacity / 8))] {
        if entries <= needed {
            break;
        }
        match make(entries) {
            Err(e) if e.is_out_of_memory() => {}
            made => return Ok((entries, made?)),
        }
    }
    Ok((needed, make(needed)?))
}

/// The entries a table of `capacity`, which holds no entry `id`, grows to for it, as [`grown`]
/// says. Fails when `limit` holds no entry `id`.
pub(crate) fn grown_to_hold(what: &'static str, capacity: u32, id: u32, limit: u32) -> Result<u32> {
    // The entries up to the highest id of an empty table pass 32 bits.
    let more = (id - capacity).checked_add(1).ok_or(Error::Capacity {
        what,
        capacity: limit,
    })?;
    grown(what, capacity, more, limit)
}

/// 32-bit words of one `T`.
fn entry_words<T>() -> u32 {
    (size_of::<T>() / 4) as u32
}

/// Bytes of `n` entries of `T`.
fn bytes<T>(n: u32) -> u64 {
    u64::from(n) * size_of::<T>() as u64
}

/// The addresses of the first `n` entries of `a`.
fn span<T>(a: &Allocation<T>, n: u32) -> Range<u64> {
    let start = a.gpu().address().0;
    start..start + bytes::<T>(n)
}

/// Has the `records` that write into one of the spans `old` write as far into the memory at `to`.
fn follow(records: &mut [Record], old: &[Range<u64>], to: u64) {
    for r in records {
        if let Some(span) = old.iter().find(|span| span.contains(&r.dst)) {
            r.dst = to + (r.dst - span.start);
        }
    }
}

/// The device memory of a table of `T`, whose owner names the entries.
pub(crate) struct Column<T: 'static> {
    name: &'static str,
    priority: MemoryPriority,
    /// The entries a grow adds read as zero until a record writes them.
    zeroed: bool,
    state: Mutex<State<T>>,
}

struct State<T: 'static> {
    /// Where records write entries from now on.
    current: Allocation<T>,
    capacity: u32,
    /// Whether a command list may use `current`: an upload has moved the table there, or it is the
    /// table's first.
    used: bool,
    /// Allocations grown past, oldest first, with their entries: the GPU holds the first's,
    /// and a frame's upload moves them to `current`.
    passed: Vec<(Allocation<T>, u32)>,
    /// How many of `passed` the last upload moved from, until it is submitted.
    moved: usize,
}

impl<T: Pod> Column<T> {
    /// An empty table: an allocation of one entry for the root to name until it grows.
    pub(crate) fn new(
        device: &Device,
        priority: MemoryPriority,
        name: &'static str,
        zeroed: bool,
    ) -> Result<Self> {
        Ok(Self {
            name,
            priority,
            zeroed,
            state: Mutex::new(State {
                current: device.gpu_malloc_with_priority(
                    MemoryKind::DeviceLocal,
                    priority,
                    1,
                    name,
                )?,
                capacity: 0,
                used: true,
                passed: Vec::new(),
                moved: 0,
            }),
        })
    }

    /// Where entry 0 is written and read from the next upload on.
    pub(crate) fn gpu(&self) -> GpuPtr<T> {
        self.state.lock().unwrap().current.gpu()
    }

    /// Where entry `id` is written from now on.
    pub(crate) fn entry(&self, id: u32) -> GpuPtr<T> {
        self.gpu().offset(u64::from(id))
    }

    /// Entries the table holds room for.
    pub(crate) fn capacity(&self) -> u32 {
        self.state.lock().unwrap().capacity
    }

    /// The most entries the table can hold: the scatter counts the words of a record, such as
    /// the one that zeroes the entries a grow adds, and offsets the words of one that writes a
    /// field of each entry, in 32 bits.
    pub(crate) fn limit(&self) -> u32 {
        u32::MAX / entry_words::<T>()
    }

    /// The memory [`Self::grow`] takes for a table of `capacity` entries, at most
    /// [`Self::limit`]: none when the table holds as many. Fails without device memory.
    pub(crate) fn room(&self, device: &Device, capacity: u32) -> Result<Option<Allocation<T>>> {
        if capacity <= self.capacity() {
            return Ok(None);
        }
        Ok(Some(scene_malloc(
            device,
            self.priority,
            u64::from(capacity),
            self.name,
        )?))
    }

    /// Makes `room`, from [`Self::room`] for `capacity` entries, the table.
    pub(crate) fn grow(&self, room: Option<Allocation<T>>, capacity: u32) {
        let Some(next) = room else {
            return;
        };
        let s = &mut *self.state.lock().unwrap();
        let old = std::mem::replace(&mut s.current, next);
        s.passed.push((old, s.capacity));
        s.capacity = capacity;
        s.used = false;
    }

    /// As [`Self::grow`], given all the `records` that write the table's entries since an upload
    /// last moved it. Where no upload has moved the table to the old allocation, they write the new
    /// one from now on and the old one is freed at once: a table that grows many times in a frame
    /// holds no more than its last two allocations and the one the GPU reads.
    pub(crate) fn grow_with(
        &self,
        device: &Device,
        room: Option<Allocation<T>>,
        capacity: u32,
        records: &mut [Record],
    ) {
        let Some(next) = room else {
            return;
        };
        let s = &mut *self.state.lock().unwrap();
        let old = std::mem::replace(&mut s.current, next);
        let entries = std::mem::replace(&mut s.capacity, capacity);
        if std::mem::replace(&mut s.used, false) {
            s.passed.push((old, entries));
        } else {
            follow(records, &[span(&old, entries)], s.current.gpu().address().0);
            device.gpu_free_unused(old);
        }
    }

    /// Gives the table room for `capacity` entries, at most [`Self::limit`], when it holds
    /// less. Fails without device memory, leaving the table as it was.
    pub(crate) fn reserve(&self, device: &Device, capacity: u32) -> Result<()> {
        let room = self.room(device, capacity)?;
        self.grow(room, capacity);
        Ok(())
    }

    /// Moves the table in the frame's upload when it has grown since the last: the copy of the
    /// entries the GPU holds goes to `copies`, and `records` that write into an allocation
    /// grown past write the same entries of the current one.
    pub(crate) fn land(&self, copies: &mut Vec<TableCopy>, records: &mut Vec<Record>) {
        let s = &mut *self.state.lock().unwrap();
        let Some(&(ref held, entries)) = s.passed.first() else {
            return;
        };
        let to = s.current.gpu().address().0;
        if entries > 0 {
            copies.push((
                s.current.gpu().cast(),
                held.gpu().cast(),
                bytes::<T>(entries),
            ));
        }
        let old: Vec<Range<u64>> = s.passed.iter().map(|&(ref a, n)| span(a, n)).collect();
        follow(records, &old, to);
        if self.zeroed {
            // Sequence 0 applies before every write.
            records.push(Record::fill(
                0,
                to + bytes::<T>(entries),
                (s.capacity - entries) * entry_words::<T>(),
                0,
            ));
        }
        s.moved = s.passed.len();
        s.used = true;
    }

    /// The upload that [`Self::land`] moved the table in was submitted.
    pub(crate) fn submitted(&self) {
        let s = &mut *self.state.lock().unwrap();
        s.passed.drain(..std::mem::take(&mut s.moved));
    }
}

/// A device table of `T` indexed by the ids it hands out.
pub(crate) struct Table<T: 'static> {
    name: &'static str,
    /// The ids it hands out are below it.
    limit: u32,
    ids: Mutex<RangeAllocator>,
    column: Column<T>,
}

impl<T: Pod> Table<T> {
    pub(crate) fn new(
        device: &Device,
        priority: MemoryPriority,
        name: &'static str,
    ) -> Result<Self> {
        Self::below(device, priority, name, u32::MAX)
    }

    /// A table whose ids stay below `limit`.
    pub(crate) fn below(
        device: &Device,
        priority: MemoryPriority,
        name: &'static str,
        limit: u32,
    ) -> Result<Self> {
        let column = Column::new(device, priority, name, false)?;
        Ok(Self {
            name,
            limit: limit.min(column.limit()),
            ids: Mutex::new(RangeAllocator::new(0)),
            column,
        })
    }

    /// The table, its entries that a grow adds reading as zero until a record writes them.
    pub(crate) fn zeroed(mut self) -> Self {
        self.column.zeroed = true;
        self
    }

    /// Where entry 0 is written and read from the next upload on.
    pub(crate) fn gpu(&self) -> GpuPtr<T> {
        self.column.gpu()
    }

    /// Where entry `id` is written from now on.
    pub(crate) fn entry(&self, id: u32) -> GpuPtr<T> {
        self.column.entry(id)
    }

    /// Entries the table holds room for.
    pub(crate) fn capacity(&self) -> u32 {
        self.column.capacity()
    }

    /// The first of `count` consecutive free ids. Without a free run that long the table grows
    /// as [`grow`] says. Fails past the table's limit or without device memory for the grown
    /// table, leaving the table as it was.
    pub(crate) fn alloc(&self, device: &Device, count: u32) -> Result<u32> {
        // A run of no ids takes none, and its start names no entry.
        if count == 0 {
            return Ok(0);
        }
        let ids = &mut *self.ids.lock().unwrap();
        if let Some(id) = ids.alloc(count) {
            return Ok(id);
        }
        let capacity = self.column.capacity();
        let column = &self.column;
        let (grown, room) = grow(self.name, capacity, count, self.limit, |entries| {
            column.room(device, entries)
        })?;
        column.grow(room, grown);
        ids.grow(capacity, grown);
        Ok(ids
            .alloc(count)
            .expect("the grown table has a free run of `count`"))
    }

    /// Returns `count` ids from `start` for reuse.
    pub(crate) fn free(&self, start: u32, count: u32) {
        self.ids.lock().unwrap().free(start, count);
    }

    /// As [`Column::land`].
    pub(crate) fn land(&self, copies: &mut Vec<TableCopy>, records: &mut Vec<Record>) {
        self.column.land(copies, records);
    }

    /// As [`Column::submitted`].
    pub(crate) fn submitted(&self) {
        self.column.submitted();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_grows_to_twice_its_entries_or_what_it_needs_within_its_limit_and_memory() {
        let g = |capacity, count, limit| grown("entries", capacity, count, limit).ok();
        assert_eq!(g(0, 3, u32::MAX), Some(3));
        assert_eq!(g(4, 1, u32::MAX), Some(8));
        assert_eq!(g(4, 10, u32::MAX), Some(14));
        // Twice the entries would pass the limit, which holds what is needed.
        assert_eq!(g(6, 1, 10), Some(10));
        assert_eq!(g(6, 4, 10), Some(10));
        assert_eq!(g(6, 5, 10), None);
        assert_eq!(g(u32::MAX - 1, 1, u32::MAX), Some(u32::MAX));
        assert_eq!(g(u32::MAX - 1, 2, u32::MAX), None);
        let short = |room| {
            grow("entries", 100, 7, 150, |n| match n <= room {
                true => Ok(()),
                false => Err(orr_gpu::Error::no_memory("test", "t", 0, MemoryKind::Upload).into()),
            })
        };
        assert_eq!(short(150).unwrap().0, 150);
        assert_eq!(short(149).unwrap().0, 119);
        assert_eq!(short(118).unwrap().0, 107);
        assert!(short(106).is_err());
        let h = |capacity, id, limit| grown_to_hold("entries", capacity, id, limit).ok();
        assert_eq!(h(0, 5, u32::MAX), Some(6));
        assert_eq!(h(6, 6, u32::MAX), Some(12));
        assert_eq!(h(6, 10, 10), None);
        assert_eq!(h(0, u32::MAX, u32::MAX), None);
    }

    #[test]
    fn a_large_table_grows_by_a_quarter() {
        let g = |capacity, count| grown_large("entries", capacity, count, 20 * LARGE).ok();
        assert_eq!(g(4, 1), Some(8));
        assert_eq!(g(LARGE, 1), Some(2 * LARGE));
        assert_eq!(g(2 * LARGE, 1), Some(3 * LARGE));
        assert_eq!(g(8 * LARGE, 1), Some(10 * LARGE));
        assert_eq!(g(8 * LARGE, 3 * LARGE), Some(11 * LARGE));
        assert_eq!(g(18 * LARGE, 1), Some(20 * LARGE));
        assert_eq!(g(20 * LARGE, 1), None);
    }
}
