//! Device tables that grow with what they hold.
//!
//! Records name the entries they write by address, and kernels reach a table through the scene
//! root each frame. A grow takes a new allocation at once, so the ids it hands out and the
//! records written after it name the new one. The frame's upload then moves the table: the
//! entries the GPU holds copy to the new allocation before the scatter, and the frame's
//! records into an old one follow their entries. Frames recorded before the move read the old
//! allocation, which is freed once the submit that moved the table has completed. The next
//! frame moves the table again where that one was never submitted.
//!
//! A large table lies in an address range reserved once and grows in place: a grow takes memory for
//! the pages it adds, and the frame's upload binds them ahead of its submit.

use std::ops::Range;
use std::sync::Mutex;

use bytemuck::Pod;
use orr_gpu::{
    Allocation, Device, GpuPtr, MemoryKind, MemoryPriority, PageBind, QueueKind, SparseAllocation,
    SparseBinds, TimelinePoint,
};

use crate::memory::{RangeAllocator, TableFill};
use crate::shares::scene_malloc;
use crate::upload::Record;
use crate::{Error, Result, SceneId};

/// A copy the frame's upload makes before its scatter: destination, source and bytes.
pub(crate) type TableCopy = (GpuPtr<u8>, GpuPtr<u8>, u64);

/// What the frame's upload does for the tables that grew since the last.
pub(crate) struct Landing<'a> {
    pub(crate) device: &'a Device,
    /// Made before `records` are scattered.
    pub(crate) copies: Vec<TableCopy>,
    pub(crate) records: &'a mut Vec<Record>,
    /// The binds of the pages the tables took, which the frame waits for.
    pub(crate) binds: Vec<TimelinePoint>,
}

/// Queues `binds` on the render queue where it takes binds, ahead of the frame's work: the loading
/// queue may be behind a long build the frame does not wait for. It may wait for the binds of the
/// loading queue all the same, where the driver runs those of every queue in one order.
fn bind_for_frame(
    device: &Device,
    binds: &SparseBinds<'_>,
) -> Result<TimelinePoint, orr_gpu::Error> {
    if device.binds_sparse_on(QueueKind::Render) {
        device.bind_sparse_on(QueueKind::Render, binds)
    } else {
        device.bind_sparse(binds)
    }
}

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

/// The most entries of a table in an allocation of its own; one of more lies in a range.
const LARGE: u32 = 1 << 16;

/// Bytes of the range a table's first grow past [`LARGE`] reserves: a buffer of any device holds as
/// many. A table that outgrows its range moves to one of twice its entries.
const RANGE: u64 = 1 << 30;

/// As [`grown`], for a table that may hold millions of entries: past [`LARGE`], from where it grows
/// in place, it takes as many more, or a sixteenth where that is more.
pub(crate) fn grown_large(
    what: &'static str,
    capacity: u32,
    count: u32,
    limit: u32,
) -> Result<u32> {
    let step = capacity.min(LARGE).max(capacity / 16);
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

/// The addresses of the first `n` entries of `m`.
fn span<T>(m: &Memory<T>, n: u32) -> Range<u64> {
    let start = m.gpu().address().0;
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

/// Where a table lies.
enum Memory<T: 'static> {
    /// One of [`LARGE`] entries at most.
    Whole(Allocation<T>),
    Paged(Paged<T>),
}

/// An address range whose first pages have memory.
struct Paged<T: 'static> {
    range: SparseAllocation<T>,
    /// What each grow took, in the order of its pages.
    pages: Vec<Allocation<u8>>,
    /// How many of `pages` are bound.
    bound: usize,
}

impl<T> Paged<T> {
    /// Bytes of the pages with memory.
    fn held(&self) -> u64 {
        self.pages.iter().map(Allocation::size).sum()
    }
}

impl<T: Pod> Paged<T> {
    /// A range for `entries` entries, a table's first [`RANGE`] bytes at least.
    fn new(device: &Device, entries: u32, name: &str) -> Result<Self> {
        let count = (2 * u64::from(entries)).max(RANGE / size_of::<T>() as u64);
        Ok(Self {
            range: device.gpu_malloc_sparse(count, name)?,
            pages: Vec::new(),
            bound: 0,
        })
    }

    /// Memory for the pages that `entries` entries take beyond those that have it, or none.
    fn more(
        &self,
        device: &Device,
        priority: MemoryPriority,
        entries: u32,
        name: &str,
    ) -> Result<Option<Allocation<u8>>> {
        let wanted = bytes::<T>(entries).next_multiple_of(self.range.page_size);
        let more = wanted.saturating_sub(self.held());
        (more > 0)
            .then(|| scene_malloc(device, priority, more, name))
            .transpose()
            .map_err(Into::into)
    }

    /// Binds the pages that grows took since the last bind. The frame waits for the point.
    fn bind(&mut self, device: &Device) -> Result<Option<TimelinePoint>> {
        let page = self.range.page_size;
        let mut first = 0;
        let mut runs = Vec::new();
        for (i, a) in self.pages.iter().enumerate() {
            let count = a.size() / page;
            if i >= self.bound {
                runs.push(PageBind {
                    first_page: first,
                    count,
                    memory: Some((a, 0)),
                });
            }
            first += count;
        }
        if runs.is_empty() {
            return Ok(None);
        }
        let mut binds = SparseBinds::new();
        let point = bind_for_frame(device, binds.pages(&self.range, &runs)?)?;
        self.bound = self.pages.len();
        Ok(Some(point))
    }
}

impl<T> Memory<T> {
    fn gpu(&self) -> GpuPtr<T> {
        match self {
            Self::Whole(a) => a.gpu(),
            Self::Paged(p) => p.range.gpu,
        }
    }

    /// Bytes of its device memory.
    fn held(&self) -> u64 {
        match self {
            Self::Whole(a) => a.size(),
            Self::Paged(p) => p.held(),
        }
    }

    /// Frees it now: no command list may use it.
    fn free_unused(self, device: &Device) {
        match self {
            Self::Whole(a) => device.gpu_free_unused(a),
            Self::Paged(p) => (p.pages.into_iter()).for_each(|a| device.gpu_free_unused(a)),
        }
    }
}

/// The memory a table grows into.
pub(crate) struct TableRoom<T: 'static>(Taken<T>);

enum Taken<T: 'static> {
    /// Where the table moves.
    New(Memory<T>),
    /// The pages that follow those of its range, none where these have room.
    Pages(Option<Allocation<u8>>),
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
    current: Memory<T>,
    capacity: u32,
    /// The entries the GPU's table holds, which are the first of these, or those of the first of
    /// `passed`.
    held: u32,
    /// Whether a command list may use `current`: an upload has moved the table there, or it is the
    /// table's first.
    used: bool,
    /// Allocations grown past, oldest first, with their entries: the GPU holds the first's,
    /// and a frame's upload moves them to `current`.
    passed: Vec<(Memory<T>, u32)>,
    /// How many of `passed` the last upload moved from and the entries it left the table with, until
    /// it is submitted.
    moved: Option<(usize, u32)>,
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
                current: Memory::Whole(device.gpu_malloc_with_priority(
                    MemoryKind::DeviceLocal,
                    priority,
                    1,
                    name,
                )?),
                capacity: 0,
                held: 0,
                used: true,
                passed: Vec::new(),
                moved: None,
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

    /// What the table of `scene`, or of every scene, holds.
    pub(crate) fn fill(&self, scene: Option<SceneId>) -> TableFill {
        let s = self.state.lock().unwrap();
        let passed: u64 = s.passed.iter().map(|(m, _)| m.held()).sum();
        TableFill {
            name: self.name,
            scene,
            entries: s.capacity,
            bytes: s.current.held() + passed,
        }
    }

    /// The most entries the table can hold: the scatter counts the words of a record, such as
    /// the one that zeroes the entries a grow adds, and offsets the words of one that writes a
    /// field of each entry, in 32 bits.
    pub(crate) fn limit(&self) -> u32 {
        u32::MAX / entry_words::<T>()
    }

    /// The memory [`Self::grow`] takes for a table of `capacity` entries, at most
    /// [`Self::limit`]: none when the table holds as many. Fails without device memory.
    pub(crate) fn room(&self, device: &Device, capacity: u32) -> Result<Option<TableRoom<T>>> {
        let s = self.state.lock().unwrap();
        if capacity <= s.capacity {
            return Ok(None);
        }
        let (priority, name) = (self.priority, self.name);
        let taken = match &s.current {
            Memory::Paged(p) if bytes::<T>(capacity) <= p.range.size => {
                Taken::Pages(p.more(device, priority, capacity, name)?)
            }
            _ if capacity <= LARGE => {
                let count = u64::from(capacity);
                Taken::New(Memory::Whole(scene_malloc(device, priority, count, name)?))
            }
            _ => {
                let mut p = Paged::new(device, capacity, name)?;
                p.pages.extend(p.more(device, priority, capacity, name)?);
                Taken::New(Memory::Paged(p))
            }
        };
        Ok(Some(TableRoom(taken)))
    }

    /// Makes `room`, from [`Self::room`] for `capacity` entries, the table.
    pub(crate) fn grow(&self, room: Option<TableRoom<T>>, capacity: u32) {
        let s = &mut *self.state.lock().unwrap();
        if let Some((old, entries)) = s.take(room, capacity) {
            s.passed.push((old, entries));
            s.used = false;
        }
    }

    /// As [`Self::grow`], given all the `records` that write the table's entries since an upload
    /// last moved it. Where no upload has moved the table to the old allocation, they write the new
    /// one from now on and the old one is freed at once: a table that grows many times in a frame
    /// holds no more than its last two allocations and the one the GPU reads.
    pub(crate) fn grow_with(
        &self,
        device: &Device,
        room: Option<TableRoom<T>>,
        capacity: u32,
        records: &mut [Record],
    ) {
        let s = &mut *self.state.lock().unwrap();
        let Some((old, entries)) = s.take(room, capacity) else {
            return;
        };
        if std::mem::replace(&mut s.used, false) {
            s.passed.push((old, entries));
        } else {
            follow(records, &[span(&old, entries)], s.current.gpu().address().0);
            old.free_unused(device);
        }
    }

    /// Gives the table room for `capacity` entries, at most [`Self::limit`], when it holds
    /// less. Fails without device memory, leaving the table as it was.
    pub(crate) fn reserve(&self, device: &Device, capacity: u32) -> Result<()> {
        let room = self.room(device, capacity)?;
        self.grow(room, capacity);
        Ok(())
    }

    /// Brings the table up in the frame's upload when it has grown since the last. Pages it took
    /// bind. Where it moved, the entries the GPU holds are copied, and `Landing::records` that write
    /// into memory grown past write the same entries of the current one. Fails where the binds do.
    pub(crate) fn land(&self, to: &mut Landing<'_>) -> Result<()> {
        let s = &mut *self.state.lock().unwrap();
        s.used = true;
        if let Memory::Paged(p) = &mut s.current {
            to.binds.extend(p.bind(to.device)?);
        }
        if s.capacity == s.held {
            return Ok(());
        }
        let at = s.current.gpu();
        if let Some((held, _)) = s.passed.first()
            && s.held > 0
        {
            to.copies
                .push((at.cast(), held.gpu().cast(), bytes::<T>(s.held)));
        }
        let old: Vec<Range<u64>> = s.passed.iter().map(|&(ref m, n)| span(m, n)).collect();
        let at = at.address().0;
        follow(to.records, &old, at);
        if self.zeroed {
            // Sequence 0 applies before every write.
            to.records.push(Record::fill(
                0,
                at + bytes::<T>(s.held),
                (s.capacity - s.held) * entry_words::<T>(),
                0,
            ));
        }
        s.moved = Some((s.passed.len(), s.capacity));
        Ok(())
    }

    /// The upload that [`Self::land`] brought the table up in was submitted.
    pub(crate) fn submitted(&self) {
        let s = &mut *self.state.lock().unwrap();
        if let Some((passed, entries)) = s.moved.take() {
            s.passed.drain(..passed);
            s.held = entries;
        }
    }
}

impl<T> State<T> {
    /// Gives the table `room` for `capacity` entries: the memory it leaves, with its entries, where
    /// it moves.
    fn take(&mut self, room: Option<TableRoom<T>>, capacity: u32) -> Option<(Memory<T>, u32)> {
        let TableRoom(taken) = room?;
        let entries = std::mem::replace(&mut self.capacity, capacity);
        match (taken, &mut self.current) {
            (Taken::New(next), current) => Some((std::mem::replace(current, next), entries)),
            (Taken::Pages(more), Memory::Paged(p)) => {
                p.pages.extend(more);
                None
            }
            (Taken::Pages(_), Memory::Whole(_)) => unreachable!("pages of a table in a range"),
        }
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

    /// As [`Column::fill`].
    pub(crate) fn fill(&self, scene: Option<SceneId>) -> TableFill {
        self.column.fill(scene)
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
    pub(crate) fn land(&self, to: &mut Landing<'_>) -> Result<()> {
        self.column.land(to)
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
    fn a_large_table_grows_by_a_sixteenth() {
        let g = |capacity, count| grown_large("entries", capacity, count, 40 * LARGE).ok();
        assert_eq!(g(4, 1), Some(8));
        assert_eq!(g(LARGE, 1), Some(2 * LARGE));
        assert_eq!(g(2 * LARGE, 1), Some(3 * LARGE));
        assert_eq!(g(32 * LARGE, 1), Some(34 * LARGE));
        assert_eq!(g(32 * LARGE, 3 * LARGE), Some(35 * LARGE));
        assert_eq!(g(39 * LARGE, 1), Some(40 * LARGE));
        assert_eq!(g(40 * LARGE, 1), None);
    }
}
