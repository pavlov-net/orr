//! Sparse resources: buffer address ranges and textures whose pages and tiles take memory
//! by binds on a queue.

use std::sync::Arc;

use lye::vk;

use super::device::{Device, Shared};
use super::garbage::Item;
use super::memory::{Allocation, buffer_info};
use super::texture::{SparseTail, Texture, vk_extent, vk_offset};
use crate::{
    Error, GpuAddress, GpuPtr, MemoryKind, PageBind, QueueKind, SparseLayout, TileBind,
    TimelinePoint,
};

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
    buffer: vk::Buffer,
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
        self.shared.defer_after_submitted(Item::SparseBuffer {
            buffer: self.buffer,
            address: self.gpu.address().0,
            size: self.size,
        });
    }
}

/// Binds and unbinds collected for one [`Device::bind_sparse`] call. One entry per run or
/// tile: cost follows entries. The resources named outlive the batch.
#[derive(Default)]
pub struct SparseBinds<'a> {
    buffers: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)>,
    opaque: Vec<(vk::Image, Vec<vk::SparseMemoryBind>)>,
    images: Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)>,
    _resources: std::marker::PhantomData<&'a ()>,
}

/// The memory and offset of a bind of `bytes` bytes, once the block and alignment check.
fn bound_memory(
    memory: Option<(&Allocation<u8>, u64)>,
    bytes: u64,
    align: u64,
) -> Result<(vk::DeviceMemory, u64), Error> {
    let Some((block, offset)) = memory else {
        return Ok((vk::DeviceMemory::null(), 0));
    };
    if block.kind() != MemoryKind::DeviceLocal
        || !offset.is_multiple_of(align)
        || offset + bytes > block.size()
    {
        return Err(Error::Invalid(format!(
            "{bytes} bytes at offset {offset} (alignment {align}) of a {:?} block of {} bytes",
            block.kind(),
            block.size()
        )));
    }
    Ok(block.raw().memory_at(offset))
}

fn sparse_of(t: &Texture) -> Result<&(SparseLayout, SparseTail), Error> {
    t.sparse
        .as_ref()
        .ok_or_else(|| Error::Invalid(format!("{:?} is not a sparse texture", t.desc())))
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
        let mut binds = Vec::with_capacity(runs.len());
        for r in runs {
            if r.first_page + r.count > a.pages() {
                return Err(Error::Invalid(format!(
                    "pages {}..{} of a {}-page range",
                    r.first_page,
                    r.first_page + r.count,
                    a.pages()
                )));
            }
            let (memory, memory_offset) =
                bound_memory(r.memory, r.count * a.page_size, a.page_size)?;
            binds.push(vk::SparseMemoryBind {
                resource_offset: r.first_page * a.page_size,
                size: r.count * a.page_size,
                memory,
                memory_offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            });
        }
        // Vulkan takes no resource with zero binds.
        if !binds.is_empty() {
            self.buffers.push((a.buffer, binds));
        }
        Ok(self)
    }

    /// Binds or unbinds tiles of the sparse texture `t`.
    pub fn tiles(&mut self, t: &'a Texture, tiles: &[TileBind<'_>]) -> Result<&mut Self, Error> {
        let (layout, _) = sparse_of(t)?;
        let desc = t.desc();
        let mut binds = Vec::with_capacity(tiles.len());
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
            let (memory, memory_offset) =
                bound_memory(b.memory, layout.tile_bytes, layout.tile_bytes)?;
            let region = layout.tile_region(desc, b.mip, b.layer, b.tile);
            binds.push(vk::SparseImageMemoryBind {
                subresource: vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: b.mip,
                    array_layer: b.layer,
                },
                offset: vk_offset(&region),
                extent: vk_extent(&region),
                memory,
                memory_offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            });
        }
        if !binds.is_empty() {
            self.images.push((t.image, binds));
        }
        Ok(self)
    }

    /// Binds or unbinds the mip tail of `layer` of the sparse texture `t` (layer 0 only with
    /// [`SparseLayout::single_tail`]): [`SparseLayout::tail_bytes`] of a DeviceLocal block at
    /// a tile-aligned offset.
    pub fn tail(
        &mut self,
        t: &'a Texture,
        layer: u32,
        memory: Option<(&Allocation<u8>, u64)>,
    ) -> Result<&mut Self, Error> {
        let (layout, tail) = sparse_of(t)?;
        let tails = layout.tails(t.desc());
        if layer >= tails {
            return Err(Error::Invalid(format!(
                "mip tail of layer {layer}: the texture has {tails} tails"
            )));
        }
        let (memory, memory_offset) = bound_memory(memory, tail.size, layout.tile_bytes)?;
        let bind = vk::SparseMemoryBind {
            resource_offset: tail.offset + u64::from(layer) * tail.stride,
            size: tail.size,
            memory,
            memory_offset,
            flags: vk::SparseMemoryBindFlags::empty(),
        };
        self.opaque.push((t.image, vec![bind]));
        Ok(self)
    }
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
        let mut usage = vk::BufferUsageFlags2CreateInfo::default().usage(shared.buffer_usage);
        let mut info = buffer_info(bytes, &shared.families, &mut usage)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        let d = &shared.device;
        let mut req = vk::MemoryRequirements2::default();
        // SAFETY: valid create info.
        unsafe {
            d.get_device_buffer_memory_requirements(
                &vk::DeviceBufferMemoryRequirements::default().create_info(&info),
                &mut req,
            );
        }
        // Vulkan's standard page, where the device's is smaller.
        let page = req.memory_requirements.alignment.max(64 << 10);
        let ty = shared.memory.of(MemoryKind::DeviceLocal);
        if req.memory_requirements.memory_type_bits & (1 << ty) == 0 {
            return Err(Error::Invalid(format!(
                "{name}: sparse buffers cannot take DeviceLocal memory (type {ty})"
            )));
        }
        let size = bytes.next_multiple_of(page);
        if size > shared.caps.limits.max_buffer_bytes {
            let kind = MemoryKind::DeviceLocal;
            return Err(Error::no_memory("maxBufferSize", name, size, kind));
        }
        info = info.size(size);
        // SAFETY: valid create info; sparse binding and residency are required features.
        let buffer =
            unsafe { d.create_buffer(&info, None) }.map_err(Error::vk("vkCreateBuffer"))?;
        // SAFETY: sparse buffers have an address before any page is bound.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        super::debug::name_object(&shared.debug_fn, buffer, name);
        shared.register_range(address, size, buffer, name);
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
        let kind = [QueueKind::Bind, QueueKind::Render, QueueKind::Loading]
            .into_iter()
            .find(|&k| self.binds_sparse_on(k))
            .expect("a queue that binds sparse memory");
        self.bind_sparse_on(kind, binds)
    }

    /// Whether the queue of `kind` exists and takes sparse binds.
    pub fn binds_sparse_on(&self, kind: QueueKind) -> bool {
        self.queue(kind).is_some_and(super::Queue::binds_sparse)
    }

    /// As [`Device::bind_sparse`], on the queue of `kind`, which takes sparse binds
    /// ([`Device::binds_sparse_on`]): the binds take effect between the work submitted to
    /// that queue before and after them, so a bind that changes the memory of pages or tiles
    /// in use goes on the queue whose work reads them.
    pub fn bind_sparse_on(
        &self,
        kind: QueueKind,
        binds: &SparseBinds<'_>,
    ) -> Result<TimelinePoint, Error> {
        let bound = self.queue_binds(kind, binds, true)?;
        Ok(bound.expect("a bind that waits its turn"))
    }

    /// As [`Device::bind_sparse_on`], unless another thread is binding sparse memory: then it
    /// queues nothing and returns `None`, for a thread that must not wait behind another's
    /// binds.
    pub fn try_bind_sparse_on(
        &self,
        kind: QueueKind,
        binds: &SparseBinds<'_>,
    ) -> Result<Option<TimelinePoint>, Error> {
        self.queue_binds(kind, binds, false)
    }

    fn queue_binds(
        &self,
        kind: QueueKind,
        binds: &SparseBinds<'_>,
        wait: bool,
    ) -> Result<Option<TimelinePoint>, Error> {
        let buffers: Vec<_> = binds
            .buffers
            .iter()
            .map(|(b, v)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*b)
                    .binds(v)
            })
            .collect();
        let opaque: Vec<_> = binds
            .opaque
            .iter()
            .map(|(i, v)| {
                vk::SparseImageOpaqueMemoryBindInfo::default()
                    .image(*i)
                    .binds(v)
            })
            .collect();
        let images: Vec<_> = binds
            .images
            .iter()
            .map(|(i, v)| vk::SparseImageMemoryBindInfo::default().image(*i).binds(v))
            .collect();
        let queue = self.queue(kind).expect("a queue that binds sparse memory");
        queue.bind_sparse(&buffers, &opaque, &images, wait)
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
