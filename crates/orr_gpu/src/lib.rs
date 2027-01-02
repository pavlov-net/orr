//! orr's GPU interface, following the
//! [No Graphics API](https://www.sebastianaaltonen.com/blog/no-graphics-api) model: one device
//! with GPU memory reached by address, a texture heap, compute, vertex, mesh and ray tracing
//! pipelines whose only parameter is a root, stage barriers and timeline submits.
//! [Vulkan](https://www.vulkan.org/) is the backend on every target but Apple's, which use
//! [Metal 4](https://developer.apple.com/documentation/metal); both have the same API. [`Caps`]
//! and [`Limits`] say what a device offers beyond what orr requires.
//!
//! # Devices and queues
//!
//! [`Device::new`] opens a device from a [`DeviceDesc`], with a Render queue and the others its
//! [`QueueRequest`] asks for; [`Device::queue`] returns each [`Queue`]. A queue has one owner
//! thread that submits; any thread records its own [`CommandList`]s from
//! [`Queue::command_list`] and sends them to the owner for [`Queue::submit`]. A submit returns a
//! [`TimelinePoint`] that completes when its lists have run; other submits wait on it, and
//! [`Queue::wait`] blocks the CPU on it. Within a list, [`CommandList::barrier`] orders work
//! between [`Stages`] for the [`Hazards`] named. A dropped resource is freed once the GPU is done
//! with the work submitted before the drop; [`Device::gpu_free`] takes the point to wait for.
//!
//! # Memory and roots
//!
//! [`Device::gpu_malloc`] (backed by [`orr_memory`]) returns an [`Allocation`] of one
//! [`MemoryKind`], reached by GPU address ([`Allocation::gpu`] gives its [`GpuPtr`]); there are
//! no buffer objects. [`Device::workspace`] hands out memory that GPU work needs only while it runs,
//! and [`DeviceArenas`] device-only ranges per frame.
//! Shaders read everything through a root: [`CommandList::dispatch`], [`CommandList::draw`] and
//! [`CommandList::draw_mesh_tasks`] push the [`GpuPtr`] of a root struct in GPU memory, and
//! [`CommandList::trace_rays`] and [`CommandList::dispatch_inline`] push the struct itself, for
//! kernels that declare `ORR_ROOT_INLINE`. Buffers are pointers inside the root, and
//! acceleration structures are [`Tlas`] addresses.
//!
//! # Textures and the heap
//!
//! [`Device::create_texture`] makes a [`Texture`] from a [`TextureDesc`]. Shaders reach textures
//! and samplers through heap slots: [`ImageSlots::sampled`] and [`ImageSlots::storage`] put a view
//! in a slot and return its [`TextureIndex`] or [`StorageImageIndex`], which name it until the
//! [`ImageSlots`] drops, and [`Device::sampler`] returns a [`SamplerIndex`]. Textures stay in one
//! layout for their whole life; [`CommandList::discard`] starts one. A [`Swapchain`] presents
//! frames to a window.
//!
//! # Pipelines
//!
//! Kernels come from [`orr_shaders`] as [`ShaderModule`]s. [`Device::create_compute_pipeline`],
//! [`Device::create_vertex_pipeline`], [`Device::create_mesh_pipeline`] and
//! [`Device::create_ray_pipeline`] build [`ComputePipeline`], [`VertexPipeline`],
//! [`MeshPipeline`] and [`RayPipeline`]. A Vulkan driver keeps the pipelines a program compiled
//! for its next run; on Metal [`DeviceDesc::pipeline_store`] does.
//!
//! # Ray tracing
//!
//! [`Device::create_classic_as`] builds a [`ClassicAs`]: a bottom-level structure over triangles,
//! linear swept spheres or boxes, or a top-level one over instances.
//! [`CommandList::rtas_execute`] runs cluster and partitioned operations ([`RtasOp`]) whose
//! records, in [`rtas`], are written on the GPU; cluster triangles can take opacity from a
//! [`Micromap`]. On Metal, and on Vulkan devices without NVIDIA's extensions for them, plain
//! structures stand in for both.
//!
//! # Debugging
//!
//! [`DeviceDesc::validation`] turns on API validation, [`DeviceDesc::diagnostics`] records what
//! a lost device was doing ([`DiagnosticsReport`]), and [`DeviceDesc::from_env`] takes both from
//! the environment. [`Device::memory_report`] tells where memory goes, and [`profile`] marks spans
//! for a profiler. [`interop`] gives the raw backend objects to SDKs that need them.
//!
//! On Vulkan, memory still allocated as a device ends is reported to [`log`] at error level, with
//! the target [`LEAK_LOG_TARGET`]. Records of that target can come from inside the allocator, with
//! its locks held, so a logger that takes them must neither make nor free a GPU resource as it does,
//! and a panic in it aborts the process.
//!
//! # Feature flags
//!
//! - `compile-kernels` — compiles missing Slang kernel code on demand using `orr_shaders/build`
//!   instead of failing with `KernelError::Missing`.
//! - `tracy` — enables Tracy profiling spans across orr crates.
//! - `nsight-perf` — enables per-pass NVIDIA Nsight Perf hardware counters (Vulkan only).

mod accel;
mod caps;
mod clusters;
mod command;
mod compile;
mod coopvec;
#[cfg(feature = "nsight-perf")]
mod counters;
mod device;
mod diagnostics;
mod error;
mod format;
mod generated;
mod later;
mod memory;
#[cfg(any(target_vendor = "apple", test))]
#[path = "metal/nesting.rs"]
mod nesting;
mod present;
pub mod profile;
mod queue;
mod raster;
mod ray;
pub mod rtas;
mod rtas_ops;
mod slots;
mod specialize;
mod steps;
mod sync;
mod texture;
mod workspace;

#[cfg(all(feature = "nsight-perf", target_vendor = "apple"))]
compile_error!("the nsight-perf feature needs the Vulkan backend; Apple targets have none");

cfg_select! {
    target_vendor = "apple" => {
        mod metal;
        use metal as backend;
    }
    _ => {
        mod vulkan;
        use vulkan as backend;
    }
}

/// Raw Vulkan handles, for SDKs that work on them.
#[cfg(not(target_vendor = "apple"))]
pub mod interop {
    pub use crate::vulkan::{
        Features, ImageHandles, RawCommandBuffer, RawDevice, buffer_handle, defer_after_submitted,
        image_handles, lye, raw_device,
    };
}

/// Raw Metal objects, for SDKs that encode into orr's command buffers.
#[cfg(target_vendor = "apple")]
pub mod interop {
    pub use crate::metal::{RawDevice, defer_after_submitted, raw_device, texture_handle};
    pub use {objc2, objc2_metal};
}

/// Bytes between kernel roots placed side by side in one allocation. Roots are read as uniform
/// buffers, whose address must be a multiple of `minUniformBufferOffsetAlignment`, and 256 is
/// the largest value Vulkan allows; allocations start at a multiple of it.
pub const ROOT_ALIGN: u64 = 256;

pub use accel::{
    ClassicBuild, ClassicDesc, ClassicGeometry, ClassicInstance, ClassicKind, InstanceFlags,
    LssEndCaps, MicromapDesc, MicromapTriangle, MicromapUsage, OmmFormat,
};
pub use caps::{
    Caps, ComponentType, CooperativeMatrixCombination, CooperativeVectorCombination, Limits,
};
pub use command::{DecompressRegion, DispatchArgs, MemoryCopy, MeshArgs, TextureCopy};
pub use compile::{
    CodeStatistics, CompileCost, CompileRecord, PipelineKind, PipelineReport, RayShader, StageEntry,
};
pub use coopvec::{MATRIX_ALIGN, MatrixConversion, MatrixFormat, MatrixLayout};
#[cfg(feature = "nsight-perf")]
pub use counters::{
    CounterDesc, CounterFrame, CounterMetric, DEFAULT_COUNTER_METRICS, MAX_COUNTER_PASSES,
    PassCounters,
};
pub use device::{DeviceDesc, Validation, trim_pipeline_store};
pub use diagnostics::{
    Checkpoint, DeviceFault, DiagnosticsReport, FaultAccess, FaultAddress, QueueProgress,
};
#[cfg(not(target_vendor = "apple"))]
pub use error::VkResult;
pub use error::{Error, Refused};
pub use format::Format;
pub use generated::{Generated, Sequence, SetKind};
pub use later::{JobStage, PipelineJob, PipelineJobs};
pub use memory::{
    HeapReport, LabelUsage, MemoryBreakdown, MemoryKind, MemoryPriority, MemoryReport, MemoryUsage,
    PoolUsage,
};
pub use orr_memory::LOG_TARGET as LEAK_LOG_TARGET;
pub use orr_shaders::abi::{
    FIRST_FREE_IMAGE_SLOT, GpuAddress, GpuPtr, LIGHTING_TABLE_SLOT, LIGHTING_TABLE_SLOTS,
    MAX_INLINE_ROOT_BYTES, SamplerIndex, SpecData, SpecEntry, StorageImageIndex, TextureIndex,
    Tlas,
};
pub use orr_shaders::{
    Code, DEFAULT_ENVIRONMENT, DEFAULT_LAND, DEFAULT_MEDIUM, DEFAULT_SITE, DebugInfo, EntryPoint,
    KernelError, KernelSet, LinkPoint, ShaderModule, Stage, Variant, add_store, check_data,
    set_kernel_store, trim_kernel_store,
};
pub use present::{
    HdrMetadata, LatencyMarker, LatencyTimings, OutputFormat, PresentMode, Refresh, SwapchainDesc,
};
pub use queue::{GpuBusy, PassResult, PipelineStats, QueueKind, QueueRequest};
pub use raster::{
    Blend, BlendEquation, BlendFactor, BlendOp, ClearColor, ClearTarget, ColorAttachment,
    ColorLoad, ColorMask, ColorTarget, Cull, DepthAttachment, DepthBias, DepthLoad, DepthTarget,
    Fill, FrontFace, MeshPipelineDesc, PrimitiveTopology, RasterState, Rendering, StoreOp,
    VertexPipelineDesc,
};
pub use ray::{
    Call, CompileThreads, HitGroup, HitTable, RayPipelineDesc, RayPipelineFlags, RaygenRecord,
    Reach, ShaderRecord,
};
pub use rtas::partition_translation;
pub use rtas_ops::{
    BlasLimits, ClusterCaps, ClusterLimits, ClusterVertexFormat, MoveKind, MoveLimits, PtlasArgs,
    PtlasLimits, RtasFlags, RtasIo, RtasLimits, RtasMode, RtasOp, RtasOpDesc, RtasSizes,
};
pub use specialize::{called_records, handed_instructions};
pub use sync::{Hazards, Stages, TimelinePoint};
pub use texture::{
    AddressMode, CompareOp, Filter, ImageSlot, ImageSlots, PageBind, SamplerDesc, SparseLayout,
    TextureDesc, TextureKind, TextureLayers, TextureMemory, TextureRegion, TextureUsage, TileBind,
    ViewDesc, ViewKind,
};
#[cfg(all(feature = "nsight-perf", not(target_vendor = "apple")))]
pub use vulkan::CounterSession;
pub use workspace::Workspace;

pub use backend::{
    Allocation, ClassicAs, CommandList, ComputePipeline, Device, DeviceArenas, DeviceHooks,
    Diagnostics, ExecutionSet, HostTimeline, ImportedMemory, LowLatency, MeshPipeline, Micromap,
    Queue, RayPipeline, ShaderStage, SparseAllocation, SparseBinds, Swapchain, SwapchainFrame,
    Texture, VertexPipeline, WindowExtent,
};

mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}
