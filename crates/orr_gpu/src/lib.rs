//! orr's GPU interface: one device with GPU memory reached by address, a texture heap,
//! compute, vertex, mesh and ray tracing pipelines whose only parameter is a root, stage barriers and
//! timeline submits.
//!
//! Shaders read everything through the root: [`CommandList::dispatch`] and
//! [`CommandList::draw`] and [`CommandList::draw_mesh_tasks`] push the [`GpuPtr`] of a root struct in GPU memory, and
//! [`CommandList::trace_rays`] and [`CommandList::dispatch_inline`] push the struct itself, for
//! kernels that declare `ORR_ROOT_INLINE`;
//! buffers are pointers inside it, textures and samplers are heap slots ([`TextureIndex`],
//! [`StorageImageIndex`], [`SamplerIndex`]) and acceleration structures are [`Tlas`]
//! addresses. Textures stay in one layout for their whole life; [`CommandList::discard`]
//! starts one.
//!
//! Each [`Queue`] has one owner thread that submits; any thread records its own
//! [`CommandList`]s and sends them to the owner.

mod accel;
mod cache_file;
mod caps;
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
mod memory;
mod present;
pub mod profile;
mod queue;
mod raster;
mod ray;
pub mod rtas;
mod specialize;
mod sync;
mod texture;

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
    LssEndCaps, LssIndexing, MicromapDesc, MicromapTriangle, MicromapUsage, OmmFormat,
};
pub use cache_file::PipelineCacheReport;
pub use caps::{Caps, ComponentType, CooperativeVectorCombination, Limits};
pub use command::{DecompressRegion, DispatchArgs, MemoryCopy, MeshArgs, TextureCopy};
pub use compile::{
    CodeStatistics, CompileCost, CompileRecord, PipelineKind, RayShader, StageEntry,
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
pub use error::Error;
#[cfg(not(target_vendor = "apple"))]
pub use error::VkResult;
pub use format::Format;
pub use generated::{Generated, Sequence, SetKind};
pub use memory::{
    HeapReport, LabelUsage, MemoryBreakdown, MemoryKind, MemoryPriority, MemoryReport, MemoryUsage,
    PoolUsage,
};
pub use orr_shaders::abi::*;
pub use orr_shaders::{
    Code, DEFAULT_ENVIRONMENT, DEFAULT_MEDIUM, DebugInfo, EntryPoint, KernelError, KernelSet,
    ShaderModule, Stage, Variant,
};
pub use present::{
    HdrMetadata, LatencyMarker, LatencyTimings, OutputFormat, PresentMode, Refresh, SwapchainDesc,
};
pub use queue::{PassResult, PipelineStats, QueueKind, QueueRequest};
pub use raster::{
    Blend, BlendEquation, BlendFactor, BlendOp, ClearColor, ClearTarget, ColorAttachment,
    ColorLoad, ColorMask, ColorTarget, Cull, DepthAttachment, DepthBias, DepthLoad, DepthTarget,
    Fill, FrontFace, MeshPipelineDesc, PrimitiveTopology, RasterState, Rendering, StoreOp,
    VertexPipelineDesc,
};
pub use ray::{
    CompileThreads, HitGroup, HitTable, RayPipelineDesc, RayPipelineFlags, ShaderRecord,
};
pub use rtas::{
    BlasLimits, ClusterCaps, ClusterLimits, ClusterVertexFormat, MoveKind, MoveLimits, PtlasArgs,
    PtlasLimits, RtasFlags, RtasIo, RtasLimits, RtasMode, RtasOp, RtasOpDesc, RtasSizes,
    partition_translation,
};
pub use specialize::handed_instructions;
pub use sync::{Hazards, Stages, TimelinePoint};
pub use texture::{
    AddressMode, CompareOp, Filter, PageBind, SamplerDesc, SparseLayout, TextureDesc, TextureKind,
    TextureLayers, TextureMemory, TextureRegion, TextureUsage, TileBind, ViewDesc, ViewKind,
};
#[cfg(all(feature = "nsight-perf", not(target_vendor = "apple")))]
pub use vulkan::CounterSession;

pub use backend::{
    Allocation, ClassicAs, CommandList, ComputePipeline, Device, DeviceArenas, DeviceHooks,
    Diagnostics, ExecutionSet, HostArenas, HostTimeline, ImportedMemory, LowLatency, MeshPipeline,
    Micromap, Queue, RayPipeline, ShaderStage, SparseAllocation, SparseBinds, Swapchain,
    SwapchainFrame, Texture, VertexPipeline, WindowExtent,
};

#[cfg(not(target_vendor = "apple"))]
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}
