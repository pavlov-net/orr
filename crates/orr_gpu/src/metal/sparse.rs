//! Sparse resources: buffer address ranges and textures whose pages and tiles take memory
//! by binds on a queue.
//!
//! Both are Metal 4 placement sparse resources with 64 KiB pages. A bind maps their tiles to
//! a DeviceLocal block's placement heap at a page-aligned offset, through the loading
//! queue's mapping updates.

use std::ptr::NonNull;
use std::sync::Arc;

use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTL4CommandQueue, MTL4UpdateSparseBufferMappingOperation,
    MTL4UpdateSparseTextureMappingOperation, MTLAllocation, MTLBuffer, MTLDevice, MTLHeap,
    MTLOrigin, MTLRegion, MTLResidencySet, MTLResource, MTLResourceOptions, MTLSize,
    MTLSparsePageSize, MTLSparseTextureMappingMode, MTLTexture,
};

use super::device::{Device, Shared};
use super::memory::Allocation;
use super::texture::Texture;
use super::{Obj, lock};
use crate::{Error, GpuAddress, GpuPtr, PageBind, QueueKind, TileBind, TimelinePoint};

/// The page size of every sparse resource, and the largest a DeviceLocal heap takes.
pub(super) const SPARSE_PAGE: MTLSparsePageSize = MTLSparsePageSize::Size64;

/// A device address range of `max_count` values of `T` with no memory until
/// [`Device::bind_sparse`] binds its pages. The address never changes. Dropping it destroys
/// it once the GPU is done with the work submitted before the drop and with the command
/// lists open at it; the memory bound to it stays the caller's.
pub struct SparseAllocation<T: 'static> {
    /// The device address of the first value.
    pub gpu: GpuPtr<T>,
    /// Bytes, a whole number of pages.
    pub size: u64,
    /// Bytes per page.
    pub page_size: u64,
    buffer: Obj<ProtocolObject<dyn MTLBuffer>>,
    shared: Arc<Shared>,
}

impl<T> SparseAllocation<T> {
    /// How many pages the range holds.
    pub fn pages(&self) -> u64 {
        self.size / self.page_size
    }
}

impl<T> Drop for SparseAllocation<T> {
    fn drop(&mut self) {
        let buffer = self.buffer.clone();
        let start = self.gpu.address().0;
        let end = start + self.size;
        self.shared.defer(Box::new(move |shared| {
            lock(&shared.buffers).remove(start);
            shared.forget_clusters(start, end);
            let mut r = lock(&shared.residency);
            r.set.removeAllocation(ProtocolObject::from_ref(&*buffer));
            r.dirty = true;
        }));
    }
}

/// One mapping update: a resource, the heap it maps to (none to unmap) and the operation.
#[derive(Clone)]
enum Update {
    Buffer(
        Obj<ProtocolObject<dyn MTLBuffer>>,
        Option<Obj<ProtocolObject<dyn MTLHeap>>>,
        MTL4UpdateSparseBufferMappingOperation,
    ),
    Texture(
        Obj<ProtocolObject<dyn MTLTexture>>,
        Option<Obj<ProtocolObject<dyn MTLHeap>>>,
        MTL4UpdateSparseTextureMappingOperation,
    ),
}

/// Binds and unbinds collected for one [`Device::bind_sparse`] call. One entry per run or
/// tile: cost follows entries. The resources named outlive the batch.
#[derive(Default)]
pub struct SparseBinds<'a> {
    updates: Vec<Update>,
    _resources: std::marker::PhantomData<&'a ()>,
}

type Heap = ProtocolObject<dyn MTLHeap>;

/// The heap and the offset in pages of a bind of `bytes` bytes, once the block and
/// alignment check; no heap to unbind.
fn bound_memory(
    memory: Option<(&Allocation<u8>, u64)>,
    bytes: u64,
    page: u64,
) -> Result<(Option<Obj<Heap>>, usize), Error> {
    let Some((block, offset)) = memory else {
        return Ok((None, 0));
    };
    // Only DeviceLocal blocks have a heap; pages count from the heap's start.
    match block.raw().placement() {
        Some((heap, start))
            if (start + offset).is_multiple_of(page) && offset + bytes <= block.size() =>
        {
            Ok((
                Some(Obj(objc2::Message::retain(heap))),
                ((start + offset) / page) as usize,
            ))
        }
        placement => Err(Error::Invalid(format!(
            "{bytes} bytes at offset {offset} (alignment {page}) of a {} block of {} bytes",
            if placement.is_some() {
                "DeviceLocal"
            } else {
                "host-visible"
            },
            block.size()
        ))),
    }
}

fn mode(bind: bool) -> MTLSparseTextureMappingMode {
    if bind {
        MTLSparseTextureMappingMode::Map
    } else {
        MTLSparseTextureMappingMode::Unmap
    }
}

impl<'a> SparseBinds<'a> {
    /// No binds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds or unbinds runs of pages of `a`.
    pub fn pages<T>(
        &mut self,
        a: &'a SparseAllocation<T>,
        runs: &[PageBind<'_>],
    ) -> Result<&mut Self, Error> {
        for r in runs {
            if r.first_page + r.count > a.pages() {
                return Err(Error::Invalid(format!(
                    "pages {}..{} of a {}-page range",
                    r.first_page,
                    r.first_page + r.count,
                    a.pages()
                )));
            }
            let (heap, heap_offset) = bound_memory(r.memory, r.count * a.page_size, a.page_size)?;
            let op = MTL4UpdateSparseBufferMappingOperation {
                mode: mode(heap.is_some()),
                bufferRange: NSRange::new(r.first_page as usize, r.count as usize),
                heapOffset: heap_offset,
            };
            self.updates
                .push(Update::Buffer(a.buffer.clone(), heap, op));
        }
        Ok(self)
    }

    /// Binds or unbinds tiles of the sparse texture `t`.
    pub fn tiles(&mut self, t: &'a Texture, tiles: &[TileBind<'_>]) -> Result<&mut Self, Error> {
        let layout = sparse_of(t)?;
        let desc = t.desc();
        for b in tiles {
            let [nx, ny] = layout.tiles(desc, b.mip);
            if b.mip >= layout.tail_first_mip
                || b.layer >= desc.layers
                || b.tile[0] >= nx
                || b.tile[1] >= ny
            {
                return Err(Error::Invalid(format!(
                    "tile {:?} of mip {} layer {}: the mip has {nx}x{ny} tiles, the texture {} layers and its tail from mip {}",
                    b.tile, b.mip, b.layer, desc.layers, layout.tail_first_mip
                )));
            }
            let (heap, heap_offset) = bound_memory(b.memory, layout.tile_bytes, layout.tile_bytes)?;
            let op = MTL4UpdateSparseTextureMappingOperation {
                mode: mode(heap.is_some()),
                textureRegion: MTLRegion {
                    origin: MTLOrigin {
                        x: b.tile[0] as usize,
                        y: b.tile[1] as usize,
                        z: 0,
                    },
                    size: MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                },
                textureLevel: b.mip as usize,
                textureSlice: b.layer as usize,
                heapOffset: heap_offset,
            };
            self.updates.push(Update::Texture(t.raw.clone(), heap, op));
        }
        Ok(self)
    }

    /// Binds or unbinds the mip tail of `layer` of the sparse texture `t`:
    /// [`SparseLayout::tail_bytes`] of a DeviceLocal block at a tile-aligned offset. Every
    /// layer has its own tail. Metal tiles the mips before its own tail, which may start
    /// after the layout's: their tiles take the first pages, Metal's tail the rest.
    ///
    /// [`SparseLayout::tail_bytes`]: crate::SparseLayout::tail_bytes
    pub fn tail(
        &mut self,
        t: &'a Texture,
        layer: u32,
        memory: Option<(&Allocation<u8>, u64)>,
    ) -> Result<&mut Self, Error> {
        let layout = sparse_of(t)?;
        let metal = t.metal_tail().expect("a sparse texture");
        let tails = layout.tails(t.desc());
        if layer >= tails {
            return Err(Error::Invalid(format!(
                "mip tail of layer {layer}: the texture has {tails} tails"
            )));
        }
        let (heap, heap_offset) = bound_memory(memory, layout.tail_bytes, layout.tile_bytes)?;
        let mut push =
            |texture: &Obj<ProtocolObject<dyn MTLTexture>>, level, size: [u32; 2], page| {
                let op = MTL4UpdateSparseTextureMappingOperation {
                    mode: mode(heap.is_some()),
                    textureRegion: MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: size[0] as usize,
                            height: size[1] as usize,
                            depth: 1,
                        },
                    },
                    textureLevel: level as usize,
                    textureSlice: layer as usize,
                    heapOffset: heap_offset + page as usize,
                };
                self.updates
                    .push(Update::Texture(texture.clone(), heap.clone(), op));
            };
        let mut page = 0;
        for mip in layout.tail_first_mip..metal.first_mip {
            let [x, y] = layout.tiles(t.desc(), mip);
            push(&t.raw, mip, [x, y], page);
            page += x * y;
        }
        if metal.bytes > 0 {
            let pages = (metal.bytes / layout.tile_bytes) as u32;
            push(&t.raw, metal.first_mip, [pages, 1], page);
        }
        if let Some(twin) = &metal.twin {
            for &(mip, size, page) in &twin.binds {
                push(&twin.raw, mip, size, page);
            }
        }
        Ok(self)
    }
}

fn sparse_of(t: &Texture) -> Result<&crate::SparseLayout, Error> {
    t.sparse_layout()
        .ok_or_else(|| Error::Invalid(format!("{:?} is not a sparse texture", t.desc())))
}

impl Device {
    /// Reserves an address range for `max_count` values of `T`, rounded up to whole pages.
    /// It holds the same data as any `gpu_malloc` block once its pages are bound.
    pub fn gpu_malloc_sparse<T>(
        &self,
        max_count: u64,
        name: &str,
    ) -> Result<SparseAllocation<T>, Error> {
        let shared = &self.shared;
        let bytes = max_count
            .checked_mul(size_of::<T>() as u64)
            .filter(|&s| s > 0)
            .ok_or_else(|| Error::Invalid(format!("{name}: {max_count} values")))?;
        let page = shared
            .device
            .sparseTileSizeInBytesForSparsePageSize(SPARSE_PAGE) as u64;
        let size = bytes.next_multiple_of(page);
        let options = MTLResourceOptions::StorageModePrivate
            | MTLResourceOptions::HazardTrackingModeUntracked;
        // SAFETY: a whole number of pages of private memory.
        let buffer = unsafe {
            shared
                .device
                .newBufferWithLength_options_placementSparsePageSize(
                    size as usize,
                    options,
                    SPARSE_PAGE,
                )
        }
        .ok_or_else(|| {
            let call = "newBufferWithLength:placementSparsePageSize:";
            Error::no_memory(call, name, size, crate::MemoryKind::DeviceLocal)
        })?;
        buffer.setLabel(Some(&NSString::from_str(name)));
        let address = buffer.gpuAddress();
        {
            let mut r = lock(&shared.residency);
            let allocation: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*buffer);
            r.set.addAllocation(allocation);
            r.dirty = true;
        }
        let buffer = Obj(buffer);
        lock(&shared.buffers).insert(address, size, buffer.clone());
        Ok(SparseAllocation {
            // SAFETY: the range belongs to the allocation.
            gpu: unsafe { GpuPtr::from_address(GpuAddress(address)) },
            size,
            page_size: page,
            buffer,
            shared: Arc::clone(shared),
        })
    }

    /// Queues `binds` after those of the calls before it, on [`QueueKind::Bind`], where they wait
    /// for no other work; without that queue, after what was submitted to the render queue. What
    /// uses the pages and tiles waits for the returned point; what used them before has completed.
    /// Bound memory must outlive its binding.
    pub fn bind_sparse(&self, binds: &SparseBinds<'_>) -> Result<TimelinePoint, Error> {
        let kind = match self.queue(QueueKind::Bind) {
            Some(_) => QueueKind::Bind,
            None => QueueKind::Render,
        };
        self.bind_sparse_on(kind, binds)
    }

    /// Whether the queue of `kind` exists; every queue takes sparse binds.
    pub fn binds_sparse_on(&self, kind: QueueKind) -> bool {
        self.queue(kind).is_some()
    }

    /// As [`Device::bind_sparse_on`]; no thread waits behind another's binds here, so it
    /// always binds.
    pub fn try_bind_sparse_on(
        &self,
        kind: QueueKind,
        binds: &SparseBinds<'_>,
    ) -> Result<Option<TimelinePoint>, Error> {
        self.bind_sparse_on(kind, binds).map(Some)
    }

    /// As [`Device::bind_sparse`], on the queue of `kind`: the binds take effect between the
    /// work submitted to that queue before and after them, so a bind that changes the memory
    /// of pages or tiles in use goes on the queue whose work reads them.
    pub fn bind_sparse_on(
        &self,
        kind: QueueKind,
        binds: &SparseBinds<'_>,
    ) -> Result<TimelinePoint, Error> {
        let queue = self.queue(kind).expect("a queue of that kind");
        // Owned, since the queue may apply them after a submit still on its step thread.
        let updates = binds.updates.clone();
        Ok(queue.update_mappings(move |raw| {
            for u in &updates {
                // SAFETY: each operation names tiles inside its resource and, when mapping,
                // pages inside the heap (checked as the batch was collected); the resources
                // and heaps outlive the batch.
                unsafe {
                    match u {
                        Update::Buffer(buffer, heap, op) => raw
                            .updateBufferMappings_heap_operations_count(
                                buffer,
                                heap.as_deref(),
                                NonNull::from(op),
                                1,
                            ),
                        Update::Texture(texture, heap, op) => raw
                            .updateTextureMappings_heap_operations_count(
                                texture,
                                heap.as_deref(),
                                NonNull::from(op),
                                1,
                            ),
                    }
                }
            }
        }))
    }

    /// [`Device::bind_sparse`] of runs of pages of one range.
    pub fn bind_sparse_pages<T>(
        &self,
        a: &SparseAllocation<T>,
        runs: &[PageBind<'_>],
    ) -> Result<TimelinePoint, Error> {
        let mut binds = SparseBinds::new();
        binds.pages(a, runs)?;
        self.bind_sparse(&binds)
    }
}
