use std::alloc::{AllocError, Layout};
use std::ptr;

use crate::sys;

/// Places ranges inside a space of `size` units that the caller owns: a buffer, a heap of
/// slots, a file. It touches no memory and needs no device.
pub struct VirtualBlock {
    raw: sys::VmaVirtualBlock,
}

// SAFETY: the block is plain bookkeeping owned by this value; `&mut self` serializes changes.
unsafe impl Send for VirtualBlock {}
// SAFETY: `&self` methods only read statistics.
unsafe impl Sync for VirtualBlock {}

/// A range of a [`VirtualBlock`], given back with [`VirtualBlock::deallocate`].
#[derive(Debug)]
pub struct VirtualAllocation {
    /// Where the range starts, in units from the block's start.
    pub offset: u64,
    /// The range's length in units.
    pub size: u64,
    raw: sys::VmaVirtualAllocation,
    block: sys::VmaVirtualBlock,
}

// SAFETY: the handle is an opaque key into its block.
unsafe impl Send for VirtualAllocation {}
// SAFETY: as above.
unsafe impl Sync for VirtualAllocation {}

/// What a [`VirtualBlock`] holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtualStats {
    /// Live ranges.
    pub allocations: u32,
    /// Units in live ranges.
    pub allocation_bytes: u64,
}

impl VirtualBlock {
    /// A block of `size` units, whose ranges go to the best free fit (TLSF). Panics if `size` is
    /// 0; fails only when the host is out of memory.
    pub fn new(size: u64) -> Result<Self, AllocError> {
        assert!(size > 0, "a virtual block of 0 units");
        let info = sys::VmaVirtualBlockCreateInfo {
            size,
            ..Default::default()
        };
        let mut raw = ptr::null_mut();
        // SAFETY: valid create info and out pointer.
        if unsafe { sys::vmaCreateVirtualBlock(&raw const info, &raw mut raw) } != sys::VK_SUCCESS {
            return Err(AllocError);
        }
        Ok(Self { raw })
    }

    /// A range of `layout.size()` units at a multiple of `layout.align()`. Fails when no free
    /// range fits or the size is 0.
    pub fn allocate(&mut self, layout: Layout) -> Result<VirtualAllocation, AllocError> {
        if layout.size() == 0 {
            return Err(AllocError);
        }
        let info = sys::VmaVirtualAllocationCreateInfo {
            size: layout.size() as u64,
            alignment: layout.align() as u64,
            ..Default::default()
        };
        let mut raw = ptr::null_mut();
        let mut offset = 0;
        // SAFETY: a live block, valid create info and out pointers.
        let r = unsafe {
            sys::vmaVirtualAllocate(self.raw, &raw const info, &raw mut raw, &raw mut offset)
        };
        if r != sys::VK_SUCCESS {
            return Err(AllocError);
        }
        Ok(VirtualAllocation {
            offset,
            size: info.size,
            raw,
            block: self.raw,
        })
    }

    /// Frees `a` now. Panics if `a` came from another block.
    pub fn deallocate(&mut self, a: VirtualAllocation) {
        assert!(
            a.block == self.raw,
            "a range freed into a block that does not hold it"
        );
        // SAFETY: `a` is a live range of this block, given back once.
        unsafe { sys::vmaVirtualFree(self.raw, a.raw) };
    }

    /// What the block holds now.
    pub fn stats(&self) -> VirtualStats {
        let mut s = sys::VmaStatistics::default();
        // SAFETY: a live block and out-pointer.
        unsafe { sys::vmaGetVirtualBlockStatistics(self.raw, &raw mut s) };
        VirtualStats {
            allocations: s.allocationCount,
            allocation_bytes: s.allocationBytes,
        }
    }
}

impl Drop for VirtualBlock {
    fn drop(&mut self) {
        // SAFETY: a live block, cleared so no range outlives it, destroyed once.
        unsafe {
            sys::vmaClearVirtualBlock(self.raw);
            sys::vmaDestroyVirtualBlock(self.raw);
        }
    }
}
