//! GPU memory allocators for orr, built on
//! [Vulkan Memory Allocator (VMA)](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator)
//! and [Metal placement heaps](https://developer.apple.com/documentation/metal/mtlheap).
//!
//! Applications using `orr` or `orr_gpu` normally allocate through `orr_gpu`'s
//! `Device::gpu_malloc`, `Device::workspace` and `DeviceArenas` rather than calling `orr_memory`
//! directly. Use this crate directly when building custom sub-allocators or GPU backends.
//!
//! # Allocators
//!
//! - [`Allocator`] sub-allocates buffers and images from large `VkDeviceMemory` blocks through
//!   VMA. Each [`Pool`] holds one memory type at one priority and never falls back to another
//!   type, so lifetimes (resident, streaming, transient) and priority classes stay in separate
//!   blocks. Allocations never move because GPU data holds device addresses. Unavailable on
//!   Apple targets, which have no Vulkan.
//! - `HeapPool` does the same on Metal by sub-allocating placement heaps of one descriptor
//!   (Apple targets only).
//! - [`VirtualBlock`] places ranges ([`VirtualAllocation`], [`VirtualStats`]) inside any address
//!   space the caller owns, using VMA's virtual allocator. Needs no GPU device.
//! - [`Arena`] bump-allocates device-address ranges and frees them all in one step.
//!
//! # Layouts and errors
//!
//! Size and alignment requests take [`std::alloc::Layout`] and fail with
//! [`std::alloc::AllocError`] when out of room, matching `std`'s allocators. Calls that reach
//! Vulkan fail with [`Error`], carrying the Vulkan result code.
//!
//! # Diagnostics and leak reporting
//!
//! Live allocations remaining when an [`Allocator`] drops are logged at error level under
//! [`LOG_TARGET`]: one record with the allocator's name and the map of its pools and every live
//! allocation, by name and size, then VMA's own lines (written to stderr if unhandled). The logger
//! is flushed after them. Ranges left in a [`VirtualBlock`] are freed silently with it.
//! With debug assertions enabled, failed VMA assertions log and abort. Because logging can run
//! inside VMA calls, loggers must not call back into an [`Allocator`] or [`VirtualBlock`] (and
//! panicking inside one aborts).

// The crate docs link the Vulkan allocator, which Apple targets lack.
#![cfg_attr(target_vendor = "apple", allow(rustdoc::broken_intra_doc_links))]

mod arena;
mod sys;
mod virtual_block;

pub use arena::Arena;
pub use virtual_block::{VirtualAllocation, VirtualBlock, VirtualStats};
pub use vulkan_memory_allocator_sys::LOG_TARGET;

cfg_select! {
    target_vendor = "apple" => {
        mod heap;

        pub use heap::{HeapAllocation, HeapPool, HeapPoolStats};
    }
    _ => {
        mod allocator;

        pub use allocator::{
            Allocation, AllocationFlags, Allocator, AllocatorDesc, HeapBudget, Pool, PoolDesc,
            PoolStats,
        };

        use lye::vk;

        /// A failure.
        #[derive(Debug, thiserror::Error)]
        pub enum Error {
            /// A VMA or Vulkan call failed.
            #[error("{call} failed: {result}")]
            Vulkan {
                /// The function that failed.
                call: &'static str,
                /// What it returned.
                result: vk::Result,
            },
        }

        /// A result with orr_memory's [`Error`].
        pub type Result<T, E = Error> = std::result::Result<T, E>;

        fn check(call: &'static str, result: sys::VkResult) -> Result<()> {
            match vk::Result::from_raw(result) {
                vk::Result::SUCCESS => Ok(()),
                result => Err(Error::Vulkan { call, result }),
            }
        }
    }
}
