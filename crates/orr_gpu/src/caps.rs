/// What the device offers beyond orr's required set, and its limits.
#[derive(Clone, Debug)]
pub struct Caps {
    /// The kernel code the device's pipelines run: the variant [`crate::DeviceDesc::kernels`]
    /// asks for, without micromaps, cooperative vectors or asserts where the device lacks
    /// [`Self::omm`], [`Self::cooperative_vector`] or [`Self::shader_abort`].
    pub kernels: orr_shaders::Variant,
    /// The device's name as the driver reports it.
    pub device_name: String,
    /// The device is a CPU, as Mesa's lavapipe is: a kernel's first dispatch also compiles it, for
    /// minutes where it is large.
    pub cpu: bool,
    /// Driver name and version as the driver reports them.
    pub driver: String,
    /// Host-visible device-local memory covers VRAM, so [`crate::MemoryKind::Upload`] is
    /// device-local. Without it Upload is host memory.
    pub rebar: bool,
    /// Every memory heap is device-local, as on unified memory, so
    /// [`crate::MemoryKind::Staging`] is too: the GPU reads data the CPU writes there in
    /// place, with no copy into [`crate::MemoryKind::DeviceLocal`] memory. A discrete device
    /// has host memory of its own, which Staging takes.
    pub staging_device_local: bool,
    /// Host image copy into [`crate::TextureUsage::HOST_COPY`] textures (`hostImageCopy`).
    /// Only with [`Self::rebar`]: host-copy textures take [`crate::MemoryKind::Upload`] memory.
    pub host_image_copy: bool,
    /// GDeflate 1.0 memory decompression ([`crate::CommandList::decompress`]).
    pub memory_decompression: bool,
    /// Loads from files straight into buffers and textures, decompressing Metal IO files on
    /// the way ([`crate::Device::open_io_file`], [`crate::CommandList::load_from_file`]):
    /// Metal's fast resource loading.
    pub file_loads: bool,
    /// [`crate::Device::import_host_memory`] imports host memory the GPU then reads and
    /// writes in place (`VK_EXT_external_memory_host`), in units of
    /// [`Limits::host_import_align`].
    pub host_memory_import: bool,
    /// [`crate::CommandList::set_occupancy`] sets the occupancy priority of dispatches
    /// (`VK_NV_compute_occupancy_priority`); without it the call does nothing.
    pub occupancy_priority: bool,
    /// Device-generated commands (`VK_EXT_device_generated_commands`): execution sets of
    /// compute or mesh pipelines ([`crate::Device::create_compute_set`],
    /// [`crate::Device::create_mesh_set`]) run per GPU-written sequence by
    /// [`crate::CommandList::execute_generated`].
    pub generated_commands: bool,
    /// Ray tracing pipelines (`VK_KHR_ray_tracing_pipeline`; on Metal, Apple9 GPUs' intersection
    /// function buffers under `orr_shaders.pipeline`'s compute form): [`crate::Device::create_ray_pipeline`], [`crate::CommandList::trace_rays`] and
    /// its indirect form.
    pub ray_dispatch: bool,
    /// The device reorders invocations where a shader asks: in hardware on Vulkan
    /// (`VK_EXT_ray_tracing_invocation_reorder`), by a sort across each threadgroup of a launch on
    /// Metal. Without it a reorder is a no-op. False without [`Self::ray_dispatch`].
    pub reorder: bool,
    /// Linear swept spheres (`VK_NV_ray_tracing_linear_swept_spheres`, or Metal's round linear
    /// curves): [`crate::ClassicGeometry::Lss`] BLAS, which share TLAS and PTLAS with cluster and
    /// triangle BLAS. Their hits commit with a status that is neither triangle nor
    /// procedural, and report cluster id -1.
    pub lss: bool,
    /// Opacity micromaps (`VK_KHR_opacity_micromap` with device address commands, or Metal's
    /// emulation of them), when the kernel variant asks for them ([`Self::kernels`]). Code
    /// without micromaps alpha-tests in the candidate loop.
    pub omm: bool,
    /// Device address commands (`VK_KHR_device_address_commands`).
    pub device_address_commands: bool,
    /// Copies whose regions the GPU writes (`VK_KHR_copy_memory_indirect`):
    /// [`crate::CommandList::copy_indirect`] and
    /// [`crate::CommandList::copy_to_texture_indirect`], on the render, compute and loading
    /// queues.
    pub indirect_copy: bool,
    /// `GENERAL` is guaranteed optimal for every use (`VK_KHR_unified_image_layouts`).
    pub unified_image_layouts: bool,
    /// Allocations carry their [`crate::MemoryPriority`] (`VK_EXT_memory_priority`), and with
    /// `VK_EXT_pageable_device_local_memory` the OS pages low-priority device-local memory
    /// out first when VRAM runs short. Without it every allocation has the same priority.
    pub memory_priority: bool,
    /// Shader `abort` (`VK_KHR_shader_abort`); enabled in debug builds only. The message of
    /// an abort that loses the device is in [`crate::DiagnosticsReport::abort`].
    pub shader_abort: bool,
    /// Device fault reports (`VK_KHR_device_fault` or `VK_EXT_device_fault`) in device-lost
    /// reports.
    pub device_fault: bool,
    /// Passes and labels write GPU breadcrumbs (`VK_AMD_buffer_marker`), so reports tell which
    /// began and ended; with [`crate::Diagnostics::Checkpoints`] or
    /// [`crate::Diagnostics::Aftermath`].
    pub breadcrumbs: bool,
    /// Nsight Aftermath writes crash dumps ([`crate::Diagnostics::Aftermath`]).
    pub aftermath: bool,
    /// Cooperative-vector type combinations; empty without cooperative vectors or replicated
    /// composites.
    pub cooperative_vector: Vec<CooperativeVectorCombination>,
    /// The cooperative matrices compute shaders multiply (`VK_KHR_cooperative_matrix`); empty
    /// without them.
    pub cooperative_matrix: Vec<CooperativeMatrixCombination>,
    /// 8-bit float shader types (`shaderFloat8`).
    pub shader_float8: bool,
    /// Passes that ask for statistics count shader invocations
    /// ([`crate::PassResult::stats`]).
    pub pass_statistics: bool,
    /// Pass timings carry CPU-clock spans.
    pub calibrated_timestamps: bool,
    /// Counter sessions ([`crate::Queue::start_counters`]) collect Nsight Perf SDK counters
    /// per pass: the device asked for them ([`crate::DeviceDesc::perf_counters`]), loaded the
    /// SDK, and the GPU and driver support its range profiler.
    #[cfg(feature = "nsight-perf")]
    pub perf_counters: bool,
    /// Submits can carry frame boundaries for capture tools.
    pub frame_boundary: bool,
    /// Pipeline creation logs, at debug level, every statistic the driver reports for the pipeline.
    pub pipeline_executable_info: bool,
    /// Conservative rasterization (`VK_EXT_conservative_rasterization`) for
    /// [`crate::RasterState::conservative`].
    pub conservative_raster: bool,
    /// `VK_NV_ray_tracing_validation` checks acceleration-structure builds and traces; the
    /// driver offers it when `NV_ALLOW_RAYTRACING_VALIDATION=1` is set in the environment.
    pub ray_tracing_validation: bool,
    /// Present ids and waits (`VK_KHR_present_id2`, `VK_KHR_present_wait2`):
    /// [`crate::Swapchain::wait_presented`] works. Devices without the Present queue have
    /// none of the present items.
    pub present_wait: bool,
    /// Reflex (`VK_NV_low_latency2`): [`crate::Swapchain::latency`] returns a handle.
    pub low_latency: bool,
    /// Metered present batches (`VK_NV_present_metering`; on Metal, minimum-duration presents).
    pub present_metering: bool,
    /// Swapchain refresh timing (`VK_EXT_present_timing`): [`crate::Swapchain::refresh`]
    /// can report a variable refresh rate.
    pub present_timing: bool,
    /// HDR mastering metadata (`VK_EXT_hdr_metadata`).
    pub hdr_metadata: bool,
    /// Cluster and partitioned acceleration-structure facts.
    pub cluster: crate::ClusterCaps,
    /// Device limits.
    pub limits: Limits,
}

impl Caps {
    /// How long to wait for work the device should finish before it counts as stuck.
    pub fn patience(&self) -> std::time::Duration {
        std::time::Duration::from_secs(if self.cpu { 3600 } else { 10 })
    }
}

/// Device limits orr's callers size against.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Image slots the resource heap can hold.
    pub max_image_slots: u32,
    /// Sampler slots the sampler heap can hold.
    pub max_sampler_slots: u32,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period_ns: f32,
    /// Bytes of workgroup-shared memory a compute shader may declare.
    pub max_shared_bytes: u32,
    /// The fewest invocations of a subgroup.
    pub min_subgroup_size: u32,
    /// The most invocations of a subgroup.
    pub max_subgroup_size: u32,
    /// The largest width and height of a 2D texture.
    pub max_image_extent_2d: u32,
    /// The largest width and height of a cube's faces.
    pub max_image_extent_cube: u32,
    /// The most layers of a texture.
    pub max_image_layers: u32,
    /// Color targets one mesh pipeline can write.
    pub max_color_targets: u32,
    /// Workgroups one mesh draw may launch in all, of its task stage or, without one, its
    /// mesh stage: the smaller of `maxTaskWorkGroupTotalCount` and `maxMeshWorkGroupTotalCount`.
    pub max_mesh_draw_groups: u32,
    /// Bytes of a hit group's handle, which starts every hit record; 0 without
    /// [`Caps::ray_dispatch`], as are the ray tracing limits after it.
    pub ray_handle_bytes: u32,
    /// The alignment of a binding table's record stride.
    pub ray_handle_align: u32,
    /// The alignment of a binding table region's start.
    pub ray_table_align: u32,
    /// The largest record stride of a binding table.
    pub max_ray_record_stride: u32,
    /// The deepest [`crate::RayPipelineDesc::max_recursion`].
    pub max_ray_recursion: u32,
    /// Size of the heap behind [`crate::MemoryKind::Upload`].
    pub upload_bytes: u64,
    /// Bytes all sparse memory may take addresses for at once (`sparseAddressSpaceSize`); Metal
    /// sets no limit and reports `u64::MAX`.
    pub sparse_bytes: u64,
    /// Bytes of the largest buffer (`maxBufferSize`), a sparse one included; Metal names no limit
    /// for those and reports `u64::MAX`.
    pub max_buffer_bytes: u64,
    /// Device memory allocations (`VkDeviceMemory`) that may exist at once
    /// (`maxMemoryAllocationCount`); Metal sets no limit on its heaps and reports `u32::MAX`.
    pub max_memory_allocations: u32,
    /// Regions one [`crate::CommandList::decompress`] may list; 0 without
    /// [`Caps::memory_decompression`].
    pub max_decompress_regions: u32,
    /// The alignment of the start and length of an import of host memory: the larger of
    /// `minImportedHostPointerAlignment` and the memory alignment the import's buffer asks;
    /// 0 without [`Caps::host_memory_import`].
    pub host_import_align: u64,
    /// Pipelines one execution set may hold; 0 without [`Caps::generated_commands`].
    pub max_generated_pipelines: u32,
    /// Sequences one [`crate::CommandList::execute_generated`] may run; 0 without
    /// [`Caps::generated_commands`].
    pub max_generated_sequences: u32,
}

/// A component type of a cooperative-vector or cooperative-matrix operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ComponentType {
    /// 16-bit float.
    F16,
    /// 32-bit float.
    F32,
    /// 64-bit float.
    F64,
    /// 8-bit signed integer.
    I8,
    /// 16-bit signed integer.
    I16,
    /// 32-bit signed integer.
    I32,
    /// 64-bit signed integer.
    I64,
    /// 8-bit unsigned integer.
    U8,
    /// 16-bit unsigned integer.
    U16,
    /// 32-bit unsigned integer.
    U32,
    /// 64-bit unsigned integer.
    U64,
    /// 8-bit float, 4 exponent bits.
    E4m3,
    /// 8-bit float, 5 exponent bits.
    E5m2,
    /// A type this crate does not name.
    Other(i32),
}

/// The sizes and component types of one supported matrix multiply and add, `a * b + c`, that a
/// subgroup's invocations run together (`VkCooperativeMatrixPropertiesKHR`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CooperativeMatrixCombination {
    /// Rows of `a`, `c` and the result (M).
    pub rows: u32,
    /// Columns of `b`, `c` and the result (N).
    pub columns: u32,
    /// Columns of `a` and rows of `b` (K).
    pub inner: u32,
    /// The type of `a`'s components.
    pub a: ComponentType,
    /// The type of `b`'s components.
    pub b: ComponentType,
    /// The type of `c`'s components.
    pub c: ComponentType,
    /// The type of the result's components.
    pub result: ComponentType,
    /// The sums saturate.
    pub saturating: bool,
}

/// One supported cooperative-vector matrix-multiply type combination
/// (`VkCooperativeVectorPropertiesNV`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CooperativeVectorCombination {
    /// The type of the input vector's components in the shader.
    pub input: ComponentType,
    /// The type the input is converted to before the multiply.
    pub input_interpretation: ComponentType,
    /// The type of the matrix in memory.
    pub matrix_interpretation: ComponentType,
    /// The type of the bias vector in memory.
    pub bias_interpretation: ComponentType,
    /// The type of the result's components.
    pub result: ComponentType,
    /// The matrix may be read transposed.
    pub transpose: bool,
}
