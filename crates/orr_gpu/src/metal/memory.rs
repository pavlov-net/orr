use std::alloc::{AllocError, Layout};
use std::cell::RefCell;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};

use bytemuck::Pod;
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCPUCacheMode, MTLDevice, MTLHazardTrackingMode, MTLHeap, MTLHeapDescriptor,
    MTLResidencySet, MTLResource, MTLResourceCPUCacheModeShift, MTLResourceOptions, MTLSharedEvent,
    MTLStorageMode,
};
use orr_memory::{Arena, HeapAllocation, HeapPool};

use super::device::{Device, Shared};
use super::sparse::SPARSE_PAGE;
use super::{Buffer, Obj, Release, lock};
use crate::memory::Charge;
use crate::workspace::Progress;
use crate::{
    Error, GpuAddress, GpuPtr, HeapReport, MemoryBreakdown, MemoryKind, MemoryPriority,
    MemoryReport, PoolUsage, TimelinePoint,
};

/// Every allocation starts at a multiple of this many bytes.
const MALLOC_ALIGN: u64 = 256;

/// Bytes of each heap a pool shares between allocations.
const HEAP_BYTES: u64 = 64 << 20;

/// DeviceLocal allocations start at a multiple of this many bytes, a GPU page, which covers
/// the placement alignment Metal asks of textures (up to 2 KiB) and acceleration structures
/// (1 KiB), so either can be placed at the start of an allocation sized for it.
const DEVICE_LOCAL_ALIGN: u64 = 16 << 10;

/// DeviceLocal allocations this large start and end on a sparse page, so sparse pages can be
/// bound to them too.
const PLACEMENT_MIN_BYTES: u64 = 64 << 10;

/// The heap pools `gpu_malloc` places buffers in, indexed by [`MemoryKind`]: shared storage for
/// Upload, Readback and Staging, private storage that takes sparse pages for DeviceLocal.
pub(super) fn heap_pools(
    device: &Obj<ProtocolObject<dyn MTLDevice>>,
) -> [HeapPool; MemoryKind::ALL.len()] {
    MemoryKind::ALL.map(|kind| {
        let desc = MTLHeapDescriptor::new();
        desc.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        desc.setCpuCacheMode(cache_mode(kind));
        if kind == MemoryKind::DeviceLocal {
            desc.setStorageMode(MTLStorageMode::Private);
            desc.setMaxCompatiblePlacementSparsePageSize(SPARSE_PAGE);
        } else {
            desc.setStorageMode(MTLStorageMode::Shared);
        }
        HeapPool::new(device.0.clone(), desc, HEAP_BYTES, &format!("orr {kind:?}"))
    })
}

/// Upload memory is write-combined, as Vulkan's resizable BAR memory is: the CPU only writes it.
fn cache_mode(kind: MemoryKind) -> MTLCPUCacheMode {
    if kind == MemoryKind::Upload {
        MTLCPUCacheMode::WriteCombined
    } else {
        MTLCPUCacheMode::DefaultCache
    }
}

/// The options of a buffer in one of `kind`'s heaps, whose storage and CPU cache modes they
/// must match.
fn options(kind: MemoryKind) -> MTLResourceOptions {
    let storage = match kind {
        MemoryKind::DeviceLocal => MTLResourceOptions::StorageModePrivate,
        MemoryKind::Upload | MemoryKind::Readback | MemoryKind::Staging => {
            MTLResourceOptions::StorageModeShared
        }
    };
    let cache = MTLResourceOptions(cache_mode(kind).0 << MTLResourceCPUCacheModeShift);
    storage | cache | MTLResourceOptions::HazardTrackingModeUntracked
}

/// The Metal objects behind an allocation: a buffer placed in a range of a pool's heap.
pub(super) struct RawBuffer {
    pub(super) kind: MemoryKind,
    pub(super) buffer: Obj<Buffer>,
    memory: HeapAllocation,
    charge: Charge,
}

impl RawBuffer {
    /// The heap of a DeviceLocal allocation and where the allocation starts in it, for
    /// textures, sparse pages and acceleration structures placed in the allocation.
    pub(super) fn placement(&self) -> Option<(&ProtocolObject<dyn MTLHeap>, u64)> {
        (self.kind == MemoryKind::DeviceLocal).then(|| (self.memory.heap(), self.memory.offset()))
    }
}

/// GPU memory from [`Device::gpu_malloc`]: `count` values of `T` at [`Allocation::gpu`],
/// mapped on the CPU for [`MemoryKind::Upload`], [`MemoryKind::Readback`] and
/// [`MemoryKind::Staging`].
///
/// Dropping it frees the memory once the GPU is done with the work submitted before the
/// drop and with the command lists open at it; [`Device::gpu_free`] names the point
/// instead.
pub struct Allocation<T: 'static> {
    gpu: GpuPtr<T>,
    cpu: Option<NonNull<T>>,
    size: u64,
    raw: ManuallyDrop<RawBuffer>,
    shared: Arc<Shared>,
    _type: PhantomData<T>,
}

// SAFETY: the allocation owns its memory; the mapping is reached only through `&self` and
// `&mut self` methods whose rules follow `T`'s.
unsafe impl<T: Send> Send for Allocation<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for Allocation<T> {}

impl<T> Allocation<T> {
    pub(super) fn raw(&self) -> &RawBuffer {
        &self.raw
    }

    /// Gives up ownership without freeing anything: the device, the address of the first byte and
    /// the buffer.
    fn into_raw(self) -> (Arc<Shared>, u64, RawBuffer) {
        let mut this = ManuallyDrop::new(self);
        // SAFETY: `this` is never used or dropped again; the buffer is taken once and the Arc
        // moved out once, here.
        let (raw, shared) = unsafe {
            (
                ManuallyDrop::take(&mut this.raw),
                std::ptr::read(&raw const this.shared),
            )
        };
        (shared, this.gpu.address().0, raw)
    }

    /// The device address of the first value.
    pub fn gpu(&self) -> GpuPtr<T> {
        self.gpu
    }

    /// Bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    pub(crate) fn kind(&self) -> MemoryKind {
        self.raw.kind
    }

    /// Frees it once the GPU has come to `after`.
    pub(crate) fn free_at(self, after: Progress) {
        let (shared, start, raw) = self.into_raw();
        shared.defer_at(after, release(&shared, start, raw));
    }

    /// The mapped first value, for host-visible kinds. See the Vulkan backend's documentation
    /// for the rules of access.
    pub fn mapped_ptr(&self) -> Option<NonNull<T>> {
        self.cpu
    }

    /// Number of `T` values.
    pub fn len(&self) -> u64 {
        self.size / size_of::<T>().max(1) as u64
    }

    /// Whether it holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
}

impl<T: Pod> Allocation<T> {
    /// The mapped values, for host-visible kinds. Reading values the GPU writes is valid once
    /// the submit that wrote them has completed.
    pub fn as_slice(&self) -> Option<&[T]> {
        let ptr = self.cpu?;
        // SAFETY: the mapping holds `len()` values, aligned for `T` (asserted at creation),
        // for the allocation's lifetime; `size` is private and fixed; `T` is valid for any
        // bit pattern.
        Some(unsafe { std::slice::from_raw_parts(ptr.as_ptr(), self.len() as usize) })
    }

    /// The mapped values for writing, for host-visible kinds.
    pub fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        let ptr = self.cpu?;
        // SAFETY: as above; `&mut self` makes the slice unique on the CPU.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), self.len() as usize) })
    }
}

impl<T> Drop for Allocation<T> {
    fn drop(&mut self) {
        // SAFETY: taken once, here, and never used again.
        let raw = unsafe { ManuallyDrop::take(&mut self.raw) };
        let start = self.gpu.address().0;
        self.shared.defer(release(&self.shared, start, raw));
    }
}

/// The release of a freed buffer, whose heap of its own counts as freeing until it runs.
fn release(shared: &Shared, start: u64, raw: RawBuffer) -> Release {
    if raw.memory.own_heap() {
        shared
            .freeing
            .fetch_add(raw.memory.size(), Ordering::Relaxed);
    }
    Box::new(move |shared| {
        if raw.memory.own_heap() {
            shared
                .freeing
                .fetch_sub(raw.memory.size(), Ordering::Relaxed);
        }
        release_buffer(shared, start, raw);
    })
}

/// Takes a freed buffer out of the address map, then gives its range back to its pool.
fn release_buffer(shared: &Shared, start: u64, raw: RawBuffer) {
    lock(&shared.buffers).remove(start);
    let RawBuffer {
        kind,
        buffer,
        memory,
        charge,
    } = raw;
    let size = buffer.length() as u64;
    shared.forget_clusters(start, start + size);
    drop(buffer);
    shared.free_range(kind, memory);
    shared.ledger.release(charge);
}

impl Device {
    /// `count` values of `T` in `kind` memory at normal priority.
    pub fn gpu_malloc<T>(
        &self,
        kind: MemoryKind,
        count: u64,
        name: &str,
    ) -> Result<Allocation<T>, Error> {
        self.gpu_malloc_with_priority(kind, MemoryPriority::Normal, count, name)
    }

    /// `count` values of `T` in `kind` memory. Metal ignores `priority`.
    pub fn gpu_malloc_with_priority<T>(
        &self,
        kind: MemoryKind,
        priority: MemoryPriority,
        count: u64,
        name: &str,
    ) -> Result<Allocation<T>, Error> {
        let _ = priority;
        malloc(&self.shared, kind, count, name, false)
    }

    /// As [`Device::gpu_malloc_with_priority`], in a heap of its own, released once it is
    /// freed.
    pub fn gpu_malloc_block<T>(
        &self,
        kind: MemoryKind,
        priority: MemoryPriority,
        count: u64,
        name: &str,
    ) -> Result<Allocation<T>, Error> {
        let _ = priority;
        malloc(&self.shared, kind, count, name, true)
    }

    /// Memory for work that needs it only while the GPU runs it.
    pub fn workspace(&self) -> crate::Workspace {
        crate::Workspace::new(&self.shared, &self.clusters.blocks, None)
    }

    /// Has the memory that workspaces gave back and that the GPU is done with go back to the system,
    /// which the device keeps for the next ones; returns whether there was any. From then on
    /// [`HeapReport::freeing`] counts it. An allocation that finds no memory does so itself.
    pub fn reclaim_workspaces(&self) -> bool {
        self.clusters.blocks.reclaim(&self.shared)
    }

    /// Frees `a` once `after` has completed.
    pub fn gpu_free<T>(&self, a: Allocation<T>, after: TimelinePoint) {
        a.free_at(Progress::at(after));
    }

    /// Frees `a` now. No command list, submitted or still recorded, may use it.
    pub fn gpu_free_unused<T>(&self, a: Allocation<T>) {
        let (shared, start, raw) = a.into_raw();
        autoreleasepool(|_| release_buffer(&shared, start, raw));
    }

    /// Memory use: live `gpu_malloc` memory per kind, and memory as one heap, unified, with
    /// the working set Metal recommends as its budget and what the device has allocated as
    /// its usage.
    pub fn memory_report(&self) -> MemoryReport {
        let s = &self.shared;
        let kinds = s.ledger.kinds();
        // The working set Metal recommends, against what the device has allocated.
        let budget = s.device.recommendedMaxWorkingSetSize();
        MemoryReport {
            kinds,
            heaps: vec![HeapReport {
                size: budget,
                device_local: true,
                block_bytes: s.heaps.iter().map(|p| lock(p).heap_bytes()).sum::<u64>()
                    + lock(&s.own_textures).bytes,
                budget,
                usage: s.device.currentAllocatedSize() as u64,
                freeing: s.freeing.load(Ordering::Relaxed),
            }],
            kind_heaps: [0; MemoryKind::ALL.len()],
            device_allocations: s.device_allocations.load(Ordering::Relaxed),
        }
    }

    /// Live allocations per label and the heaps of each heap pool; slower than
    /// [`Device::memory_report`], for reading on demand.
    pub fn memory_breakdown(&self) -> MemoryBreakdown {
        let s = &self.shared;
        let mut pools: Vec<PoolUsage> = MemoryKind::ALL
            .iter()
            .map(|&kind| {
                let p = lock(&s.heaps[kind.index()]).stats();
                PoolUsage {
                    name: format!("orr {kind:?}").into(),
                    heap: 0,
                    blocks: u64::from(p.heaps),
                    block_bytes: p.heap_bytes,
                    allocations: u64::from(p.ranges),
                    allocation_bytes: p.range_bytes,
                }
            })
            .collect();
        let live = pools.iter().map(|p| p.blocks).sum();
        let own = *lock(&s.own_textures);
        pools.push(PoolUsage {
            name: "orr textures".into(),
            heap: 0,
            blocks: own.allocations,
            block_bytes: own.bytes,
            allocations: own.allocations,
            allocation_bytes: own.bytes,
        });
        MemoryBreakdown {
            labels: s.ledger.labels(),
            device_allocations: live,
            pools,
            heaps: self.memory_report().heaps,
            max_device_allocations: u64::from(s.caps.limits.max_memory_allocations),
        }
    }

    /// `count` arenas of `bytes` each in `kind` memory, Upload or Readback.
    pub fn create_host_arenas(
        &self,
        kind: MemoryKind,
        count: u32,
        bytes: u64,
        name: &str,
    ) -> Result<HostArenas, Error> {
        if kind == MemoryKind::DeviceLocal {
            return Err(Error::Invalid(format!(
                "{name}: host arenas take Upload or Readback memory"
            )));
        }
        let ring = Ring::new(&self.shared, kind, count, bytes, name)?;
        Ok(HostArenas { ring })
    }

    /// `count` arenas of `bytes` each in DeviceLocal memory.
    pub fn create_device_arenas(
        &self,
        count: u32,
        bytes: u64,
        name: &str,
    ) -> Result<DeviceArenas, Error> {
        let ring = Ring::new(&self.shared, MemoryKind::DeviceLocal, count, bytes, name)?;
        Ok(DeviceArenas { ring })
    }
}

/// `count` values of `T` in `kind` memory of `shared`'s device, in a heap of their own with
/// `own`.
pub(super) fn malloc<T>(
    shared: &Arc<Shared>,
    kind: MemoryKind,
    count: u64,
    name: &str,
    own: bool,
) -> Result<Allocation<T>, Error> {
    let size = count
        .checked_mul(size_of::<T>() as u64)
        .filter(|&s| s > 0)
        .ok_or_else(|| {
            Error::Invalid(format!(
                "{name}: {count} values of {} bytes",
                size_of::<T>()
            ))
        })?;
    let create = || shared.create_buffer(kind, size, name, name, own);
    let created = create().or_else(|e| {
        if shared.reclaims(&e) {
            create()
        } else {
            Err(e)
        }
    });
    let raw = created?;
    let cpu = (kind != MemoryKind::DeviceLocal).then(|| raw.buffer.contents().cast::<T>());
    if let Some(p) = cpu {
        assert!(
            p.is_aligned(),
            "{name}: mapping is not aligned for its values"
        );
    }
    let address = raw.buffer.gpuAddress();
    Ok(Allocation {
        // SAFETY: the address is the start of `size` bytes owned by the allocation.
        gpu: unsafe { GpuPtr::from_address(GpuAddress(address)) },
        cpu,
        size,
        raw: ManuallyDrop::new(raw),
        shared: Arc::clone(shared),
        _type: PhantomData,
    })
}

impl Shared {
    /// The buffer holding `bytes` bytes at `address`, and the offset into it. Panics for an
    /// address outside live memory, where the caller is known, rather than faulting the GPU.
    #[track_caller]
    pub(crate) fn locate(&self, address: GpuAddress, bytes: u64) -> (Obj<Buffer>, u64) {
        let Some(found) = lock(&self.buffers).find(address.0, bytes) else {
            panic!(
                "{bytes} bytes at {:#x} are not inside one gpu_malloc allocation",
                address.0
            );
        };
        found
    }

    /// Whether, `e` being for want of memory, freeing what the GPU is done with made some.
    fn reclaims(&self, e: &Error) -> bool {
        matches!(e, Error::OutOfMemory { .. }) && self.free_unused()
    }

    /// Frees at once all memory that the GPU is done with, what workspaces have given back included;
    /// returns whether there was any.
    pub(super) fn free_unused(&self) -> bool {
        if let Some(c) = self.clusters.get().and_then(Weak::upgrade) {
            c.blocks.reclaim(self);
        }
        self.collect()
    }

    /// [`Device::gpu_malloc`].
    pub(crate) fn allocate<T>(
        self: &Arc<Self>,
        kind: MemoryKind,
        count: u64,
        name: &str,
    ) -> Result<Allocation<T>, Error> {
        malloc(self, kind, count, name, false)
    }

    /// A buffer of `size` bytes of `kind` memory, placed in one of the kind's heaps, resident,
    /// in the address map and counted under `label`; with `own` in a heap of its own.
    pub(super) fn create_buffer(
        &self,
        kind: MemoryKind,
        size: u64,
        name: &str,
        label: &str,
        own: bool,
    ) -> Result<RawBuffer, Error> {
        let no_memory = |call| Error::no_memory(call, name, size, kind);
        if size > self.device.maxBufferLength() as u64 {
            return Err(no_memory("maxBufferLength"));
        }
        let options = options(kind);
        let mut size = size.next_multiple_of(MALLOC_ALIGN);
        let sa = self
            .device
            .heapBufferSizeAndAlignWithLength_options(size as usize, options);
        let mut align = (sa.align as u64).max(MALLOC_ALIGN);
        let mut bytes = sa.size as u64;
        if kind == MemoryKind::DeviceLocal {
            align = align.max(DEVICE_LOCAL_ALIGN);
            // The rest of the last page is no use to another allocation. Left free, it makes the
            // free range after it look larger than what fits there once aligned, and finding room
            // tries every such range.
            bytes = bytes.next_multiple_of(align);
        }
        if kind == MemoryKind::DeviceLocal && size >= PLACEMENT_MIN_BYTES {
            let page = self.sparse_page_bytes();
            align = align.max(page);
            size = size.next_multiple_of(page);
            bytes = bytes.max(size).next_multiple_of(page);
        }
        let layout = Layout::from_size_align(bytes as usize, align as usize).map_err(|_| {
            Error::Invalid(format!(
                "{name}: {bytes} bytes aligned to {align} exceed the address space"
            ))
        })?;
        let mut pool = lock(&self.heaps[kind.index()]);
        let placed = if own {
            pool.allocate_own(layout).map(|a| (a, true))
        } else {
            pool.allocate(layout)
        };
        let (memory, new_heap) = placed.map_err(|_| no_memory("newHeapWithDescriptor"))?;
        if new_heap {
            // Under the pool's lock: once it is free, another thread can place a buffer in the
            // heap and submit work that uses it.
            let mut r = lock(&self.residency);
            r.set.addAllocation(ProtocolObject::from_ref(memory.heap()));
            r.dirty = true;
            self.device_allocations.fetch_add(1, Ordering::Relaxed);
        }
        drop(pool);
        // SAFETY: the buffer lies in the range the pool placed, which no other resource uses.
        let buffer = unsafe {
            memory.heap().newBufferWithLength_options_offset(
                size as usize,
                options,
                memory.offset() as usize,
            )
        };
        let Some(buffer) = buffer else {
            self.free_range(kind, memory);
            // The range is already the heap's: no memory is missing, the placement is wrong.
            return Err(Error::Metal {
                call: "newBufferWithLength:options:offset:",
                message: format!("{name}: {size} bytes of {kind:?} memory"),
            });
        };
        buffer.setLabel(Some(&NSString::from_str(name)));
        let charge = (self.ledger).charge(label, kind, memory.size(), memory.own_heap());
        let raw = RawBuffer {
            kind,
            buffer: Obj(buffer),
            memory,
            charge,
        };
        lock(&self.buffers).insert(raw.buffer.gpuAddress(), size, raw.buffer.clone());
        Ok(raw)
    }

    /// Gives `memory` back to `kind`'s pool, and takes a heap the pool releases out of the
    /// residency set.
    fn free_range(&self, kind: MemoryKind, memory: HeapAllocation) {
        let released = lock(&self.heaps[kind.index()]).free(memory);
        if let Some(heap) = released {
            let mut r = lock(&self.residency);
            r.set.removeAllocation(ProtocolObject::from_ref(&*heap));
            r.dirty = true;
        }
    }

    /// Bytes of a sparse page, where placed resources start in DeviceLocal heaps.
    pub(super) fn sparse_page_bytes(&self) -> u64 {
        self.device
            .sparseTileSizeInBytesForSparsePageSize(SPARSE_PAGE) as u64
    }

    /// Waits until `point` has completed.
    fn wait(&self, point: TimelinePoint) -> Result<(), Error> {
        if self
            .event(point.timeline)
            .waitUntilSignaledValue_timeoutMS(point.value, u64::MAX)
        {
            Ok(())
        } else {
            Err(Error::Timeout)
        }
    }
}

/// The buffers behind [`HostArenas`] and [`DeviceArenas`]: a ring of linear arenas, one per
/// frame in flight on the render queue, or one per loading batch in flight on the loading
/// queue. Allocation bumps the current arena; `reset` closes it at a timeline point and moves
/// to the next arena once the point that closed that one has completed.
struct Ring {
    blocks: Vec<Block>,
    current: usize,
    /// The current arena, over mapped addresses for host arenas and device addresses for
    /// device arenas.
    arena: RefCell<Arena>,
    name: Box<str>,
    shared: Arc<Shared>,
}

struct Block {
    raw: RawBuffer,
    address: u64,
    mapped: Option<NonNull<u8>>,
    size: u64,
    /// The point given to the `reset` that closed the arena.
    done: Option<TimelinePoint>,
}

// SAFETY: the blocks and their mappings belong to the ring alone.
unsafe impl Send for Ring {}

impl Block {
    fn mapped_addr(&self) -> usize {
        self.mapped.unwrap().addr().get()
    }

    /// The arena's base: the mapped address when mapped, else the device address.
    fn base(&self) -> u64 {
        self.mapped.map_or(self.address, |p| p.addr().get() as u64)
    }
}

impl Ring {
    fn new(
        shared: &Arc<Shared>,
        kind: MemoryKind,
        count: u32,
        bytes: u64,
        name: &str,
    ) -> Result<Self, Error> {
        if count == 0 || bytes == 0 {
            return Err(Error::Invalid(format!(
                "{name}: {count} transient arenas of {bytes} bytes"
            )));
        }
        // From the first block on, so that dropping it frees those made before one that fails.
        let mut ring = Self {
            blocks: Vec::with_capacity(count as usize),
            current: 0,
            arena: RefCell::new(Arena::new(0, bytes)),
            name: name.into(),
            shared: Arc::clone(shared),
        };
        for i in 0..count {
            let raw = shared.create_buffer(kind, bytes, &format!("{name} {i}"), name, false)?;
            let mapped = (kind != MemoryKind::DeviceLocal)
                .then(|| NonNull::new(raw.buffer.contents().as_ptr().cast::<u8>()))
                .flatten();
            let address = raw.buffer.gpuAddress();
            ring.blocks.push(Block {
                raw,
                address,
                mapped,
                size: bytes,
                done: None,
            });
        }
        if let Some(b) = ring.blocks.iter().find(|b| {
            !b.base()
                .wrapping_sub(b.address)
                .is_multiple_of(MALLOC_ALIGN)
        }) {
            return Err(Error::Invalid(format!(
                "{name}: mapping {:#x} is not aligned like address {:#x}",
                b.base(),
                b.address
            )));
        }
        ring.start(0);
        Ok(ring)
    }

    /// Makes block `i` the current arena, empty.
    fn start(&mut self, i: usize) {
        let arena = self.arena.get_mut();
        *arena = Arena::new(self.blocks[i].base(), arena.size());
        self.current = i;
    }

    /// The current block and the offset of `layout` in it.
    fn bump(&self, layout: Layout) -> Result<(&Block, u64), AllocError> {
        let mut arena = self.arena.borrow_mut();
        let start = arena.allocate(layout)?;
        Ok((&self.blocks[self.current], start - arena.base()))
    }

    fn reset(&mut self, after: TimelinePoint) -> Result<(), Error> {
        self.blocks[self.current].done = Some(after);
        let next = (self.current + 1) % self.blocks.len();
        if let Some(done) = self.blocks[next].done {
            self.shared.wait(done)?;
            self.blocks[next].done = None;
        }
        self.start(next);
        Ok(())
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        for b in self.blocks.drain(..) {
            self.shared.defer(release(&self.shared, b.address, b.raw));
        }
    }
}

/// Short-lived host-visible memory, Upload or Readback, for the CPU to fill or read: a ring
/// of linear arenas, one per frame in flight on the render queue or one per loading batch in
/// flight on the loading queue.
///
/// The ring is a `std` [`Allocator`](std::alloc::Allocator), so containers can live in it
/// through `&HostArenas`, as in `Vec::new_in(&arenas)`. Allocation bumps a pointer in the
/// current arena and deallocation does nothing: the memory comes back only once the GPU is
/// done with it, when the ring returns to the arena through [`HostArenas::reset`]. `reset`
/// takes `&mut self`, so it ends every block allocated before it, and no container borrowing
/// the ring outlives it. The GPU may use the memory until the point given to the `reset`
/// that closed the arena has completed.
///
/// One thread owns the ring. Dropping it frees the blocks once the GPU is done with the
/// work submitted before the drop and with the command lists open at it.
pub struct HostArenas {
    ring: Ring,
}

// SAFETY: blocks lie in the mapping of the current arena, disjoint from every other block
// allocated since the last `reset`. Only `reset` returns the ring to an arena, and it takes
// `&mut self`, which the trait counts as invalidating the blocks; the mappings last until the
// ring drops. The ring touches a block only to copy or zero it in `grow` and `shrink`, and
// no call holds the arena's `RefCell` borrow across another.
unsafe impl std::alloc::Allocator for HostArenas {
    /// `layout.size()` bytes from the current arena at a multiple of `layout.align()`; up to
    /// 256 bytes of alignment the device address is aligned the same. Fails when the arena
    /// has no room left.
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let (ptr, _) = self.place(layout)?;
        Ok(NonNull::slice_from_raw_parts(ptr, layout.size()))
    }

    /// Does nothing. The memory comes back once the GPU is done with it, after a
    /// [`HostArenas::reset`].
    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}

    /// In place when `ptr` is the last block allocated and the arena has room.
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if self.resize_last(ptr, old.size(), new) {
            return Ok(NonNull::slice_from_raw_parts(ptr, new.size()));
        }
        self.moved(ptr, old, new)
    }

    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: the caller's contract for `grow_zeroed` is the one for `grow`.
        let block = unsafe { self.grow(ptr, old, new)? };
        // SAFETY: the bytes past `old.size()` lie in the block.
        unsafe {
            let tail = block.cast::<u8>().add(old.size());
            tail.write_bytes(0, new.size() - old.size());
        }
        Ok(block)
    }

    /// In place when `ptr` meets the new alignment; the last block allocated gives its tail
    /// back to the arena.
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if !ptr.addr().get().is_multiple_of(new.align()) {
            return self.moved(ptr, old, new);
        }
        self.resize_last(ptr, old.size(), new);
        Ok(NonNull::slice_from_raw_parts(ptr, new.size()))
    }
}

impl HostArenas {
    /// Resizes the block at `ptr` of `size` bytes to `layout` in place, if it is the last
    /// block allocated, the arena has room and `ptr` meets `layout.align()`.
    fn resize_last(&self, ptr: NonNull<u8>, size: usize, layout: Layout) -> bool {
        let start = ptr.addr().get() as u64;
        let mut arena = self.ring.arena.borrow_mut();
        arena.resize_last(start, size as u64, layout).is_ok()
    }

    /// A new block for `new` holding the start of `old`'s block at `ptr`.
    fn moved(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let (to, _) = self.place(new)?;
        // SAFETY: `ptr` holds `old.size()` bytes and the new block `new.size()`, and blocks
        // allocated since the last reset are disjoint.
        unsafe { ptr.copy_to_nonoverlapping(to, old.size().min(new.size())) };
        Ok(NonNull::slice_from_raw_parts(to, new.size()))
    }

    /// The mapped and device addresses of `layout` in the current arena.
    fn place(&self, layout: Layout) -> Result<(NonNull<u8>, u64), AllocError> {
        let (block, offset) = self.ring.bump(layout)?;
        // SAFETY: the range lies in the block's mapping.
        let ptr = unsafe { block.mapped.unwrap().add(offset as usize) };
        Ok((ptr, block.address + offset))
    }

    /// The device address of `ptr`. Panics if `ptr` is not in the arenas; the end of an
    /// arena counts, where an empty allocation can land.
    pub fn gpu_ptr<T>(&self, ptr: NonNull<T>) -> GpuPtr<T> {
        let addr = ptr.addr().get();
        let blocks = &self.ring.blocks;
        // Two blocks can be adjacent in the mapping; a pointer at the start of one is in it,
        // not at the end of the other.
        let block = blocks
            .iter()
            .find(|b| (b.mapped_addr()..b.mapped_addr() + b.size as usize).contains(&addr))
            .or_else(|| {
                blocks
                    .iter()
                    .find(|b| b.mapped_addr() + b.size as usize == addr)
            })
            .unwrap_or_else(|| panic!("{}: {ptr:p} is not in the arenas", self.ring.name));
        let offset = (addr - block.mapped_addr()) as u64;
        // SAFETY: the address lies in or at the end of the block.
        unsafe { GpuPtr::from_address(GpuAddress(block.address + offset)) }
    }

    /// Copies `values` into the current arena, at a multiple of 16 and of `T`'s alignment.
    pub fn upload<T: Pod>(&self, values: &[T]) -> Result<GpuPtr<T>, AllocError> {
        let layout = Layout::for_value(values)
            .align_to(16)
            .map_err(|_| AllocError)?;
        let (ptr, gpu) = self.place(layout)?;
        let ptr = ptr.cast::<T>();
        assert!(
            ptr.is_aligned(),
            "{}: upload is not aligned",
            self.ring.name
        );
        // SAFETY: the range was just allocated for `values.len()` values, aligned (asserted
        // above), and nothing else uses it.
        unsafe {
            ptr.copy_from_nonoverlapping(NonNull::from(values).cast(), values.len());
        }
        // SAFETY: the range lies in the block.
        Ok(unsafe { GpuPtr::from_address(GpuAddress(gpu)) })
    }

    /// Closes the current arena: the work signaling `after` is the last to use it. Moves to
    /// the next arena, first waiting for the point that closed it.
    pub fn reset(&mut self, after: TimelinePoint) -> Result<(), Error> {
        self.ring.reset(after)
    }
}

/// Short-lived DeviceLocal memory for scratch and other data the GPU writes and reads within
/// a frame or a loading batch: a ring of linear arenas, as [`HostArenas`]. Nothing is freed
/// one by one; [`DeviceArenas::reset`] closes the current arena.
///
/// One thread owns the ring. Dropping it frees the blocks once the GPU is done with the
/// work submitted before the drop and with the command lists open at it.
pub struct DeviceArenas {
    ring: Ring,
}

impl DeviceArenas {
    /// `layout.size()` bytes from the current arena, at a device address that is a multiple
    /// of `layout.align()` and of 16. Fails when the arena has no room left.
    pub fn allocate(&self, layout: Layout) -> Result<GpuPtr<u8>, AllocError> {
        let layout = layout.align_to(16).map_err(|_| AllocError)?;
        let (block, offset) = self.ring.bump(layout)?;
        // SAFETY: the range lies in the block.
        Ok(unsafe { GpuPtr::from_address(GpuAddress(block.address + offset)) })
    }

    /// Closes the current arena: the work signaling `after` is the last to use it. Moves to
    /// the next arena, first waiting for the point that closed it.
    pub fn reset(&mut self, after: TimelinePoint) -> Result<(), Error> {
        self.ring.reset(after)
    }
}
