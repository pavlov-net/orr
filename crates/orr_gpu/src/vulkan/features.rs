//! The required device features and extensions and the optional ones that become `Caps`
//! flags.

use std::any::Any;
use std::ffi::{CStr, c_void};

use lye::vk;

use super::diagnostics::Diagnostics;
use super::interop::{DeviceHooks, Features};
use crate::{DeviceDesc, Error, Validation};

const REQUIRED_EXTENSIONS: &[&CStr] = &[
    lye::ext::descriptor_heap::NAME,
    lye::khr::shader_untyped_pointers::NAME,
    lye::khr::acceleration_structure::NAME,
    lye::khr::deferred_host_operations::NAME,
    lye::khr::ray_query::NAME,
    lye::khr::ray_tracing_position_fetch::NAME,
    lye::ext::mesh_shader::NAME,
    lye::ext::memory_budget::NAME,
    lye::khr::maintenance8::NAME,
    lye::khr::shader_maximal_reconvergence::NAME,
    lye::khr::shader_quad_control::NAME,
];

/// The two names of surface and swapchain maintenance, preferred first, as the instance's
/// extension and the device's that needs it. Both have the same structs. Devices that present
/// (`QueueRequest::present`) require one pair: loaders such as Ubuntu 24.04's hide the KHR one of
/// the instance's, and AMD's Windows driver has no EXT ones.
pub(super) const SURFACE_MAINTENANCE: [(&CStr, &CStr); 2] = [
    (
        lye::ext::surface_maintenance1::NAME,
        lye::ext::swapchain_maintenance1::NAME,
    ),
    (
        lye::khr::surface_maintenance1::NAME,
        lye::khr::swapchain_maintenance1::NAME,
    ),
];

/// Instance extensions of devices that present, beside [`SURFACE_MAINTENANCE`] and those of the
/// window systems ([`super::surface`]).
pub(super) const SURFACE_INSTANCE_EXTENSIONS: &[&CStr] = &[
    lye::khr::surface::NAME,
    lye::khr::get_surface_capabilities2::NAME,
    lye::ext::swapchain_colorspace::NAME,
];

/// Optional extensions Nsight Graphics captures do not support; [`Diagnostics::Capture`]
/// leaves them off.
const CAPTURE_UNSUPPORTED: &[&CStr] = &[
    lye::khr::device_address_commands::NAME,
    lye::khr::device_fault::NAME,
    lye::khr::opacity_micromap::NAME,
    lye::khr::shader_abort::NAME,
    lye::khr::shader_constant_data::NAME,
];

/// Spec version of `VK_NV_cluster_acceleration_structure` with OMM in clusters.
const CLUSTER_SPEC_VERSION: u32 = 4;

/// Optional extensions found on the device.
#[derive(Default, Clone, Copy)]
pub(super) struct Optional {
    /// `VK_NV_cluster_acceleration_structure`, `VK_NV_partitioned_acceleration_structure` and
    /// `VK_EXT_ray_tracing_invocation_reorder`, whose hit objects the code of ray tracing pipelines
    /// takes. Where one is off, [`crate::clusters`] stands in for the first two and
    /// [`super::portable`] for the last.
    pub(super) clusters: bool,
    pub(super) ray_dispatch: bool,
    /// `VK_NV_ray_tracing_linear_swept_spheres`, only beside `clusters`.
    pub(super) lss: bool,
    pub(super) omm: bool,
    /// `VK_KHR_shader_relaxed_extended_instruction`, which code with `-g2` debug info can need.
    pub(super) relaxed_extended: bool,
    /// `shaderBufferFloat32AtomicAdd`, only for code that uses it.
    pub(super) float_atomic_add: bool,
    /// Pass statistics count task and mesh shader invocations (`meshShaderQueries`).
    pub(super) mesh_queries: bool,
    pub(super) device_address_commands: bool,
    pub(super) indirect_copy: bool,
    pub(super) unified_image_layouts: bool,
    pub(super) memory_priority: bool,
    /// `VK_EXT_pageable_device_local_memory`, only beside `memory_priority`.
    pub(super) pageable_memory: bool,
    pub(super) shader_abort: bool,
    pub(super) cooperative_vector: bool,
    pub(super) cooperative_vector_training: bool,
    pub(super) cooperative_matrix: bool,
    pub(super) shader_float8: bool,
    pub(super) memory_decompression: bool,
    /// `VK_EXT_external_memory_host`.
    pub(super) host_memory: bool,
    pub(super) calibrated_timestamps: bool,
    pub(super) frame_boundary: bool,
    pub(super) executable_info: bool,
    pub(super) host_image_copy: bool,
    pub(super) conservative_raster: bool,
    pub(super) occupancy_priority: bool,
    pub(super) generated_commands: bool,
    pub(super) ray_tracing_validation: bool,
    /// `VK_NV_device_diagnostic_checkpoints`.
    pub(super) checkpoints: bool,
    /// `VK_NV_device_diagnostics_config`, configured for Aftermath.
    pub(super) aftermath: bool,
    /// `VK_AMD_buffer_marker`, for the breadcrumb buffer.
    pub(super) buffer_marker: bool,
    /// `VK_KHR_device_fault`.
    pub(super) device_fault: bool,
    /// `VK_EXT_device_fault`, where the KHR extension is off.
    pub(super) device_fault_ext: bool,
    /// The device presents: swapchain and swapchain_maintenance1 are enabled.
    pub(super) surface: bool,
    pub(super) present_wait: bool,
    pub(super) low_latency: bool,
    pub(super) present_metering: bool,
    pub(super) present_timing: bool,
    pub(super) hdr_metadata: bool,
}

/// Exposed only when `NV_ALLOW_RAYTRACING_VALIDATION=1` is set before instance creation.
const RAY_TRACING_VALIDATION: &CStr = c"VK_NV_ray_tracing_validation";

/// Every feature struct orr reads or enables, chained through raw pointers.
#[derive(Default)]
pub(crate) struct FeatureChain {
    core: vk::PhysicalDeviceFeatures2<'static>,
    v11: vk::PhysicalDeviceVulkan11Features<'static>,
    v12: vk::PhysicalDeviceVulkan12Features<'static>,
    v13: vk::PhysicalDeviceVulkan13Features<'static>,
    v14: vk::PhysicalDeviceVulkan14Features<'static>,
    heap: vk::PhysicalDeviceDescriptorHeapFeaturesEXT<'static>,
    untyped: vk::PhysicalDeviceShaderUntypedPointersFeaturesKHR<'static>,
    accel: vk::PhysicalDeviceAccelerationStructureFeaturesKHR<'static>,
    ray_query: vk::PhysicalDeviceRayQueryFeaturesKHR<'static>,
    position_fetch: vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'static>,
    mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT<'static>,
    ray_pipeline: vk::PhysicalDeviceRayTracingPipelineFeaturesKHR<'static>,
    reorder: vk::PhysicalDeviceRayTracingInvocationReorderFeaturesEXT<'static>,
    lss: vk::PhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV<'static>,
    cluster: vk::PhysicalDeviceClusterAccelerationStructureFeaturesNV<'static>,
    ptlas: vk::PhysicalDevicePartitionedAccelerationStructureFeaturesNV<'static>,
    maintenance8: vk::PhysicalDeviceMaintenance8FeaturesKHR<'static>,
    reconvergence: vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'static>,
    atomic_float: vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT<'static>,
    quad_control: vk::PhysicalDeviceShaderQuadControlFeaturesKHR<'static>,
    relaxed_extended: vk::PhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR<'static>,
    omm: vk::PhysicalDeviceOpacityMicromapFeaturesKHR<'static>,
    address_commands: vk::PhysicalDeviceDeviceAddressCommandsFeaturesKHR<'static>,
    indirect_copy: vk::PhysicalDeviceCopyMemoryIndirectFeaturesKHR<'static>,
    unified: vk::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR<'static>,
    abort: vk::PhysicalDeviceShaderAbortFeaturesKHR<'static>,
    constant_data: vk::PhysicalDeviceShaderConstantDataFeaturesKHR<'static>,
    coop: vk::PhysicalDeviceCooperativeVectorFeaturesNV<'static>,
    matrix: vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'static>,
    replicated: vk::PhysicalDeviceShaderReplicatedCompositesFeaturesEXT<'static>,
    float8: vk::PhysicalDeviceShaderFloat8FeaturesEXT<'static>,
    decompression: vk::PhysicalDeviceMemoryDecompressionFeaturesEXT<'static>,
    frame_boundary: vk::PhysicalDeviceFrameBoundaryFeaturesEXT<'static>,
    occupancy: vk::PhysicalDeviceComputeOccupancyPriorityFeaturesNV<'static>,
    generated: vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT<'static>,
    executable: vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR<'static>,
    rt_validation: vk::PhysicalDeviceRayTracingValidationFeaturesNV<'static>,
    swapchain_maintenance: vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR<'static>,
    present_id2: vk::PhysicalDevicePresentId2FeaturesKHR<'static>,
    present_wait2: vk::PhysicalDevicePresentWait2FeaturesKHR<'static>,
    present_metering: vk::PhysicalDevicePresentMeteringFeaturesNV<'static>,
    present_timing: vk::PhysicalDevicePresentTimingFeaturesEXT<'static>,
    fault: vk::PhysicalDeviceFaultFeaturesKHR<'static>,
    fault_ext: vk::PhysicalDeviceFaultFeaturesEXT<'static>,
    priority: vk::PhysicalDeviceMemoryPriorityFeaturesEXT<'static>,
    pageable: vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT<'static>,
    /// Device creation only.
    diagnostics_config: vk::DeviceDiagnosticsConfigCreateInfoNV<'static>,
}

impl FeatureChain {
    /// Links the structs the device supports into one chain headed by `core`; `create` adds
    /// the device-creation-only structs. The chain points into `self`, so `self` must not
    /// move while it is in use.
    fn link(&mut self, opt: &Optional, create: bool) {
        let mut chain: Vec<*mut vk::BaseOutStructure<'static>> = Vec::new();
        fn ptr<T>(s: &mut T) -> *mut vk::BaseOutStructure<'static> {
            std::ptr::from_mut(s).cast()
        }
        chain.extend([
            ptr(&mut self.core),
            ptr(&mut self.v11),
            ptr(&mut self.v12),
            ptr(&mut self.v13),
            ptr(&mut self.v14),
            ptr(&mut self.heap),
            ptr(&mut self.untyped),
            ptr(&mut self.accel),
            ptr(&mut self.ray_query),
            ptr(&mut self.position_fetch),
            ptr(&mut self.mesh),
            ptr(&mut self.maintenance8),
            ptr(&mut self.reconvergence),
            ptr(&mut self.quad_control),
        ]);
        if opt.float_atomic_add {
            chain.push(ptr(&mut self.atomic_float));
        }
        if opt.relaxed_extended {
            chain.push(ptr(&mut self.relaxed_extended));
        }
        if opt.clusters {
            chain.push(ptr(&mut self.cluster));
            chain.push(ptr(&mut self.ptlas));
            chain.push(ptr(&mut self.reorder));
        }
        if opt.ray_dispatch {
            chain.push(ptr(&mut self.ray_pipeline));
        }
        if opt.lss {
            chain.push(ptr(&mut self.lss));
        }
        if opt.omm {
            chain.push(ptr(&mut self.omm));
        }
        if opt.device_address_commands {
            chain.push(ptr(&mut self.address_commands));
        }
        if opt.indirect_copy {
            chain.push(ptr(&mut self.indirect_copy));
        }
        if opt.unified_image_layouts {
            chain.push(ptr(&mut self.unified));
        }
        if opt.shader_abort {
            chain.push(ptr(&mut self.abort));
            chain.push(ptr(&mut self.constant_data));
        }
        if opt.cooperative_vector {
            chain.push(ptr(&mut self.coop));
            chain.push(ptr(&mut self.replicated));
        }
        if opt.cooperative_matrix {
            chain.push(ptr(&mut self.matrix));
        }
        if opt.shader_float8 {
            chain.push(ptr(&mut self.float8));
        }
        if opt.memory_decompression {
            chain.push(ptr(&mut self.decompression));
        }
        if opt.frame_boundary {
            chain.push(ptr(&mut self.frame_boundary));
        }
        if opt.occupancy_priority {
            chain.push(ptr(&mut self.occupancy));
        }
        if opt.generated_commands {
            chain.push(ptr(&mut self.generated));
        }
        if opt.executable_info {
            chain.push(ptr(&mut self.executable));
        }
        if opt.ray_tracing_validation {
            chain.push(ptr(&mut self.rt_validation));
        }
        if opt.surface {
            chain.push(ptr(&mut self.swapchain_maintenance));
        }
        if opt.present_wait {
            chain.push(ptr(&mut self.present_id2));
            chain.push(ptr(&mut self.present_wait2));
        }
        if opt.present_metering {
            chain.push(ptr(&mut self.present_metering));
        }
        if opt.present_timing {
            chain.push(ptr(&mut self.present_timing));
        }
        if opt.device_fault {
            chain.push(ptr(&mut self.fault));
        }
        if opt.device_fault_ext {
            chain.push(ptr(&mut self.fault_ext));
        }
        if opt.memory_priority {
            chain.push(ptr(&mut self.priority));
        }
        if opt.pageable_memory {
            chain.push(ptr(&mut self.pageable));
        }
        if create && opt.aftermath {
            chain.push(ptr(&mut self.diagnostics_config));
        }
        for pair in chain.windows(2) {
            // SAFETY: every pointer is a live field of `self` whose header is a
            // `VkBaseOutStructure`.
            unsafe { (*pair[0]).p_next = pair[1] };
        }
        // SAFETY: as above.
        unsafe { (**chain.last().unwrap()).p_next = std::ptr::null_mut() };
    }

    pub(super) fn head(&mut self) -> *mut c_void {
        std::ptr::from_mut(&mut self.core).cast()
    }

    /// The structs of the chain, in order.
    ///
    /// # Safety
    ///
    /// The chain is linked and its pointers are live.
    unsafe fn links(&mut self) -> Vec<*mut vk::BaseOutStructure<'static>> {
        let mut out = Vec::new();
        let mut p = self.head().cast::<vk::BaseOutStructure<'static>>();
        while !p.is_null() {
            out.push(p);
            // SAFETY: forwarded from the caller.
            p = unsafe { (*p).p_next };
        }
        out
    }

    /// Lets each of `hooks` set feature bits and add structs, which are chained after orr's. The
    /// returned boxes hold the added structs and must outlive device creation.
    pub(super) fn hook(
        &mut self,
        hooks: &[&dyn DeviceHooks],
        adapter: vk::PhysicalDevice,
    ) -> Vec<Box<dyn Any>> {
        // SAFETY: `select` linked the chain.
        let links = unsafe { self.links() };
        let chained = links
            .iter()
            // SAFETY: every link is a live struct of the chain.
            .map(|&p| unsafe { (*p).s_type })
            .collect();
        let mut features = Features {
            core: &mut self.core.features,
            vulkan_1_1: &mut self.v11,
            vulkan_1_2: &mut self.v12,
            vulkan_1_3: &mut self.v13,
            vulkan_1_4: &mut self.v14,
            chained,
            extra: Vec::new(),
        };
        for hooks in hooks {
            hooks.device_features(adapter, &mut features);
        }
        let mut extra = features.extra;
        // SAFETY: as above; hooks leave `p_next` alone (`DeviceHooks::device_features`).
        let mut tail = *unsafe { self.links() }.last().unwrap();
        for b in &mut extra {
            let s = std::ptr::from_mut::<dyn Any>(&mut **b).cast::<vk::BaseOutStructure<'static>>();
            // SAFETY: `tail` is the chain's last struct and `s` a pushed struct, whose type
            // `Features::push` bounds to device-creation structs with a Vulkan header.
            unsafe {
                (*s).p_next = std::ptr::null_mut();
                (*tail).p_next = s;
            }
            tail = s;
        }
        extra
    }
}

/// What a physical device offers orr: the extensions to enable and the features to turn on.
pub(super) struct Selection {
    pub(super) extensions: Vec<&'static CStr>,
    /// Every extension the device offers.
    offered: Vec<vk::ExtensionProperties>,
    pub(super) optional: Optional,
    /// Boxed so the chain's pointers stay valid.
    pub(super) enable: Box<FeatureChain>,
}

impl Selection {
    pub(super) fn offers(&self, name: &CStr) -> bool {
        has(&self.offered, name).is_some()
    }
}

pub(super) fn has(list: &[vk::ExtensionProperties], name: &CStr) -> Option<u32> {
    list.iter()
        .find(|e| e.extension_name_as_c_str() == Ok(name))
        .map(|e| e.spec_version)
}

/// Checks `physical` against orr's required set and what `desc` asks for, and picks the
/// optional items it offers, leaving out the optional extensions `desc` skips. The error
/// names the first missing item. `surface_extensions` are the instance's.
pub(super) fn select(
    instance: &lye::Instance,
    surface_extensions: &[&CStr],
    physical: vk::PhysicalDevice,
    desc: &DeviceDesc<'_>,
    kernels: orr_shaders::Variant,
) -> Result<Selection, String> {
    let skip = desc.skip_extensions;
    let surface = desc.queues.present;
    let diagnostics = desc.diagnostics;
    // SAFETY: `physical` came from this instance.
    let list = unsafe { instance.enumerate_device_extension_properties(physical, None) }
        .map_err(|e| format!("extension list ({e})"))?;
    let surface_names = if surface {
        let (_, maintenance) = SURFACE_MAINTENANCE
            .iter()
            .find(|(of_instance, name)| {
                surface_extensions.contains(of_instance) && has(&list, name).is_some()
            })
            .ok_or("surface_maintenance1 and swapchain_maintenance1, both VK_EXT or both VK_KHR")?;
        &[lye::khr::swapchain::NAME, maintenance][..]
    } else {
        &[]
    };
    for name in REQUIRED_EXTENSIONS.iter().chain(surface_names) {
        if has(&list, name).is_none() {
            return Err(name.to_string_lossy().into_owned());
        }
    }

    let capture = matches!(diagnostics, Diagnostics::Capture);
    let aftermath = matches!(diagnostics, Diagnostics::Aftermath { .. });
    let breadcrumbs = matches!(
        diagnostics,
        Diagnostics::Checkpoints | Diagnostics::Aftermath { .. }
    );
    let present = |n: &CStr| {
        has(&list, n).is_some()
            && !skip.contains(&n)
            && !(capture && CAPTURE_UNSUPPORTED.contains(&n))
    };
    let device_fault = present(lye::khr::device_fault::NAME);
    let cluster = has(&list, lye::nv::cluster_acceleration_structure::NAME).unwrap_or(0);
    let mut opt = Optional {
        clusters: kernels.cluster_structures
            && cluster >= CLUSTER_SPEC_VERSION
            && present(lye::nv::cluster_acceleration_structure::NAME)
            && present(lye::nv::partitioned_acceleration_structure::NAME)
            && present(lye::ext::ray_tracing_invocation_reorder::NAME)
            && present(lye::khr::ray_tracing_pipeline::NAME),
        ray_dispatch: present(lye::khr::ray_tracing_pipeline::NAME),
        lss: !desc.skip_lss
            && present(lye::nv::ray_tracing_linear_swept_spheres::NAME)
            && present(lye::khr::ray_tracing_pipeline::NAME),
        omm: present(lye::khr::opacity_micromap::NAME),
        relaxed_extended: present(lye::khr::shader_relaxed_extended_instruction::NAME),
        float_atomic_add: kernels.float_atomic_add && present(lye::ext::shader_atomic_float::NAME),
        mesh_queries: false,
        device_address_commands: present(lye::khr::device_address_commands::NAME),
        indirect_copy: present(lye::khr::copy_memory_indirect::NAME),
        unified_image_layouts: present(lye::khr::unified_image_layouts::NAME),
        memory_priority: present(lye::ext::memory_priority::NAME),
        pageable_memory: present(lye::ext::pageable_device_local_memory::NAME),
        // shader_abort requires device_fault and shader_constant_data enabled with it.
        shader_abort: cfg!(debug_assertions)
            && present(lye::khr::shader_abort::NAME)
            && device_fault
            && present(lye::khr::shader_constant_data::NAME),
        cooperative_vector: present(lye::nv::cooperative_vector::NAME)
            && present(lye::ext::shader_replicated_composites::NAME),
        cooperative_vector_training: false,
        cooperative_matrix: present(lye::khr::cooperative_matrix::NAME),
        shader_float8: present(lye::ext::shader_float8::NAME),
        memory_decompression: present(lye::ext::memory_decompression::NAME),
        host_memory: present(lye::ext::external_memory_host::NAME),
        calibrated_timestamps: present(lye::khr::calibrated_timestamps::NAME),
        frame_boundary: present(lye::ext::frame_boundary::NAME),
        executable_info: present(lye::khr::pipeline_executable_properties::NAME),
        host_image_copy: false,
        conservative_raster: present(lye::ext::conservative_rasterization::NAME),
        occupancy_priority: present(lye::nv::compute_occupancy_priority::NAME),
        // GPU-assisted validation can't instrument indirect-bindable pipelines, and shuts itself
        // off at the first one.
        generated_commands: desc.validation != Validation::Full
            && present(lye::ext::device_generated_commands::NAME),
        // Aftermath hides the extension.
        ray_tracing_validation: !aftermath && present(RAY_TRACING_VALIDATION),
        checkpoints: breadcrumbs && present(lye::nv::device_diagnostic_checkpoints::NAME),
        aftermath: aftermath
            && present(lye::nv::device_diagnostic_checkpoints::NAME)
            && present(lye::nv::device_diagnostics_config::NAME),
        buffer_marker: breadcrumbs && present(lye::amd::buffer_marker::NAME),
        device_fault,
        device_fault_ext: !device_fault && present(lye::ext::device_fault::NAME),
        surface,
        present_wait: surface
            && present(lye::khr::present_id2::NAME)
            && present(lye::khr::present_wait2::NAME),
        low_latency: surface && present(lye::nv::low_latency2::NAME),
        present_metering: surface && present(lye::nv::present_metering::NAME),
        // Present timing requires calibrated timestamps enabled with it.
        present_timing: surface
            && present(lye::ext::present_timing::NAME)
            && present(lye::khr::calibrated_timestamps::NAME),
        hdr_metadata: surface && present(lye::ext::hdr_metadata::NAME),
    };

    let mut q = Box::<FeatureChain>::default();
    q.link(&opt, false);
    // SAFETY: the chain holds only structs of extensions the device lists.
    unsafe {
        instance.get_physical_device_features2(physical, &mut q.core);
    };

    let c = &q.core.features;
    let required: [(&str, vk::Bool32); 75] = [
        ("shaderInt64", c.shader_int64),
        // Slang declares the Geometry capability for SV_PrimitiveID in mesh and pixel stages.
        ("geometryShader", c.geometry_shader),
        ("fillModeNonSolid", c.fill_mode_non_solid),
        ("depthBiasClamp", c.depth_bias_clamp),
        ("shaderInt16", c.shader_int16),
        ("samplerAnisotropy", c.sampler_anisotropy),
        ("pipelineStatisticsQuery", c.pipeline_statistics_query),
        ("multiDrawIndirect", c.multi_draw_indirect),
        ("fragmentStoresAndAtomics", c.fragment_stores_and_atomics),
        (
            "shaderStorageImageReadWithoutFormat",
            c.shader_storage_image_read_without_format,
        ),
        (
            "shaderStorageImageWriteWithoutFormat",
            c.shader_storage_image_write_without_format,
        ),
        ("sparseBinding", c.sparse_binding),
        ("sparseResidencyBuffer", c.sparse_residency_buffer),
        ("sparseResidencyImage2D", c.sparse_residency_image2_d),
        ("shaderResourceMinLod", c.shader_resource_min_lod),
        (
            "storageBuffer16BitAccess",
            q.v11.storage_buffer16_bit_access,
        ),
        ("bufferDeviceAddress", q.v12.buffer_device_address),
        ("scalarBlockLayout", q.v12.scalar_block_layout),
        (
            "uniformBufferStandardLayout",
            q.v12.uniform_buffer_standard_layout,
        ),
        ("timelineSemaphore", q.v12.timeline_semaphore),
        ("vulkanMemoryModel", q.v12.vulkan_memory_model),
        (
            "vulkanMemoryModelDeviceScope",
            q.v12.vulkan_memory_model_device_scope,
        ),
        ("shaderFloat16", q.v12.shader_float16),
        ("shaderInt8", q.v12.shader_int8),
        ("storageBuffer8BitAccess", q.v12.storage_buffer8_bit_access),
        ("drawIndirectCount", q.v12.draw_indirect_count),
        (
            "shaderBufferInt64Atomics",
            q.v12.shader_buffer_int64_atomics,
        ),
        ("hostQueryReset", q.v12.host_query_reset),
        ("synchronization2", q.v13.synchronization2),
        (
            "pipelineCreationCacheControl",
            q.v13.pipeline_creation_cache_control,
        ),
        ("dynamicRendering", q.v13.dynamic_rendering),
        ("maintenance4", q.v13.maintenance4),
        ("shaderIntegerDotProduct", q.v13.shader_integer_dot_product),
        ("maintenance5", q.v14.maintenance5),
        ("descriptorHeap", q.heap.descriptor_heap),
        ("shaderUntypedPointers", q.untyped.shader_untyped_pointers),
        ("accelerationStructure", q.accel.acceleration_structure),
        ("rayQuery", q.ray_query.ray_query),
        (
            "rayTracingPositionFetch",
            q.position_fetch.ray_tracing_position_fetch,
        ),
        ("taskShader", q.mesh.task_shader),
        ("meshShader", q.mesh.mesh_shader),
        // Without it OpSRem and OpSMod of a negative operand are poison (Vulkan SPIR-V
        // environment, "Precision and Operation of SPIR-V Instructions").
        ("maintenance8", q.maintenance8.maintenance8),
        // The software raster declares MaximallyReconvergesKHR: its shuffles read other lanes
        // after branches that split its lanes and subgroups.
        (
            "shaderMaximalReconvergence",
            q.reconvergence.shader_maximal_reconvergence,
        ),
        ("shaderImageGatherExtended", c.shader_image_gather_extended),
        (
            "shaderStorageImageExtendedFormats",
            c.shader_storage_image_extended_formats,
        ),
        ("shaderDrawParameters", q.v11.shader_draw_parameters),
        (
            "uniformAndStorageBuffer16BitAccess",
            q.v11.uniform_and_storage_buffer16_bit_access,
        ),
        (
            "shaderSubgroupExtendedTypes",
            q.v12.shader_subgroup_extended_types,
        ),
        (
            "uniformAndStorageBuffer8BitAccess",
            q.v12.uniform_and_storage_buffer8_bit_access,
        ),
        (
            "subgroupBroadcastDynamicId",
            q.v12.subgroup_broadcast_dynamic_id,
        ),
        ("samplerFilterMinmax", q.v12.sampler_filter_minmax),
        (
            "shaderDemoteToHelperInvocation",
            q.v13.shader_demote_to_helper_invocation,
        ),
        (
            "shaderTerminateInvocation",
            q.v13.shader_terminate_invocation,
        ),
        ("subgroupSizeControl", q.v13.subgroup_size_control),
        ("computeFullSubgroups", q.v13.compute_full_subgroups),
        (
            "shaderZeroInitializeWorkgroupMemory",
            q.v13.shader_zero_initialize_workgroup_memory,
        ),
        ("shaderSubgroupRotate", q.v14.shader_subgroup_rotate),
        (
            "shaderSubgroupRotateClustered",
            q.v14.shader_subgroup_rotate_clustered,
        ),
        ("shaderFloatControls2", q.v14.shader_float_controls2),
        ("shaderExpectAssume", q.v14.shader_expect_assume),
        ("shaderQuadControl", q.quad_control.shader_quad_control),
        ("textureCompressionBC", c.texture_compression_bc),
        ("imageCubeArray", c.image_cube_array),
        ("sparseResidencyImage3D", c.sparse_residency_image3_d),
        ("sparseResidencyAliased", c.sparse_residency_aliased),
        ("shaderClipDistance", c.shader_clip_distance),
        ("shaderCullDistance", c.shader_cull_distance),
        ("depthClamp", c.depth_clamp),
        ("multiViewport", c.multi_viewport),
        ("storagePushConstant16", q.v11.storage_push_constant16),
        ("storagePushConstant8", q.v12.storage_push_constant8),
        ("shaderOutputLayer", q.v12.shader_output_layer),
        (
            "shaderOutputViewportIndex",
            q.v12.shader_output_viewport_index,
        ),
        (
            "samplerMirrorClampToEdge",
            q.v12.sampler_mirror_clamp_to_edge,
        ),
        ("indexTypeUint8", q.v14.index_type_uint8),
    ];
    if let Some((name, _)) = required.iter().find(|(_, v)| *v == vk::FALSE) {
        return Err((*name).to_owned());
    }
    if surface && q.swapchain_maintenance.swapchain_maintenance1 == vk::FALSE {
        return Err("swapchainMaintenance1".to_owned());
    }
    // Height maps of every kind are read through the material's linear sampler, and the
    // output passes filter the accumulation reference's RGBA32F radiance.
    for format in [
        vk::Format::R16_UNORM,
        vk::Format::R16_SNORM,
        vk::Format::R32_SFLOAT,
        vk::Format::R32G32B32A32_SFLOAT,
    ] {
        // SAFETY: `physical` came from this instance.
        let p = unsafe { instance.get_physical_device_format_properties(physical, format) };
        if !p
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
        {
            return Err(format!("linear filtering of {format:?} images"));
        }
    }

    opt.ray_dispatch &= q.ray_pipeline.ray_tracing_pipeline != 0
        && q.ray_pipeline.ray_tracing_pipeline_trace_rays_indirect != 0;
    opt.clusters &= opt.ray_dispatch
        && q.cluster.cluster_acceleration_structure != 0
        && q.ptlas.partitioned_acceleration_structure != 0
        && q.reorder.ray_tracing_invocation_reorder != 0;
    // The portable form of ray tracing pipelines has none.
    opt.lss &= opt.clusters && q.lss.linear_swept_spheres != 0;
    opt.device_address_commands &= q.address_commands.device_address_commands != 0;
    // Micromap builds take their addresses through device address commands.
    opt.omm &= q.omm.micromap != 0 && opt.device_address_commands;
    // Code without micromaps tests alpha in the candidate loop and reads none.
    opt.omm &= kernels.micromaps;
    opt.indirect_copy &= q.indirect_copy.indirect_memory_copy != 0
        && q.indirect_copy.indirect_memory_to_image_copy != 0;
    opt.unified_image_layouts &= q.unified.unified_image_layouts != 0;
    opt.shader_abort &= q.abort.shader_abort != 0 && q.constant_data.shader_constant_data != 0;
    opt.cooperative_vector &=
        q.coop.cooperative_vector != 0 && q.replicated.shader_replicated_composites != 0;
    opt.cooperative_vector_training =
        opt.cooperative_vector && q.coop.cooperative_vector_training != 0;
    opt.cooperative_matrix &= q.matrix.cooperative_matrix != 0;
    opt.shader_float8 &= q.float8.shader_float8 != 0;
    opt.memory_decompression &= q.decompression.memory_decompression != 0;
    opt.frame_boundary &= q.frame_boundary.frame_boundary != 0;
    opt.occupancy_priority &= q.occupancy.compute_occupancy_priority != 0;
    opt.generated_commands &= q.generated.device_generated_commands != 0;
    opt.executable_info &= q.executable.pipeline_executable_info != 0;
    opt.host_image_copy = q.v14.host_image_copy != 0;
    opt.relaxed_extended &= q.relaxed_extended.shader_relaxed_extended_instruction != 0;
    opt.float_atomic_add &= q.atomic_float.shader_buffer_float32_atomic_add != 0;
    opt.mesh_queries = q.mesh.mesh_shader_queries != 0;
    opt.ray_tracing_validation &= q.rt_validation.ray_tracing_validation != 0;
    if desc.validation == Validation::Full
        && !opt.ray_tracing_validation
        && !aftermath
        && !skip.contains(&RAY_TRACING_VALIDATION)
    {
        return Err(
            "VK_NV_ray_tracing_validation, which full validation needs (set NV_ALLOW_RAYTRACING_VALIDATION=1)"
                .into(),
        );
    }
    opt.present_wait &= q.present_id2.present_id2 != 0 && q.present_wait2.present_wait2 != 0;
    // Low latency keys its frames by present id.
    opt.low_latency &= opt.present_wait;
    opt.present_metering &= q.present_metering.present_metering != 0;
    opt.present_timing &= q.present_timing.present_timing != 0;
    opt.device_fault &= q.fault.device_fault != 0;
    opt.shader_abort &= opt.device_fault;
    opt.device_fault_ext &= q.fault_ext.device_fault != 0;
    opt.memory_priority &= q.priority.memory_priority != 0;
    opt.pageable_memory &= opt.memory_priority && q.pageable.pageable_device_local_memory != 0;

    let mut e = Box::<FeatureChain>::default();
    e.core.features = vk::PhysicalDeviceFeatures {
        shader_int64: 1,
        geometry_shader: 1,
        fill_mode_non_solid: 1,
        depth_bias_clamp: 1,
        shader_int16: 1,
        sampler_anisotropy: 1,
        pipeline_statistics_query: 1,
        multi_draw_indirect: 1,
        fragment_stores_and_atomics: 1,
        shader_storage_image_read_without_format: 1,
        shader_storage_image_write_without_format: 1,
        sparse_binding: 1,
        sparse_residency_buffer: 1,
        sparse_residency_image2_d: 1,
        shader_resource_min_lod: 1,
        shader_image_gather_extended: 1,
        shader_storage_image_extended_formats: 1,
        texture_compression_bc: 1,
        image_cube_array: 1,
        sparse_residency_image3_d: 1,
        sparse_residency_aliased: 1,
        shader_clip_distance: 1,
        shader_cull_distance: 1,
        depth_clamp: 1,
        multi_viewport: 1,
        ..Default::default()
    };
    e.v11.storage_buffer16_bit_access = 1;
    e.v11.uniform_and_storage_buffer16_bit_access = 1;
    e.v11.shader_draw_parameters = 1;
    e.v11.storage_push_constant16 = 1;
    e.v12 = e
        .v12
        .buffer_device_address(true)
        .scalar_block_layout(true)
        .uniform_buffer_standard_layout(true)
        .timeline_semaphore(true)
        .vulkan_memory_model(true)
        .vulkan_memory_model_device_scope(true)
        .shader_float16(true)
        .shader_int8(true)
        .storage_buffer8_bit_access(true)
        .draw_indirect_count(true)
        .shader_buffer_int64_atomics(true)
        .host_query_reset(true)
        .shader_subgroup_extended_types(true)
        .uniform_and_storage_buffer8_bit_access(true)
        .subgroup_broadcast_dynamic_id(true)
        .sampler_filter_minmax(true)
        .storage_push_constant8(true)
        .shader_output_layer(true)
        .shader_output_viewport_index(true)
        .sampler_mirror_clamp_to_edge(true);
    e.v13 = e
        .v13
        .synchronization2(true)
        .pipeline_creation_cache_control(true)
        .dynamic_rendering(true)
        .maintenance4(true)
        .shader_integer_dot_product(true)
        .shader_demote_to_helper_invocation(true)
        .shader_terminate_invocation(true)
        .subgroup_size_control(true)
        .compute_full_subgroups(true)
        .shader_zero_initialize_workgroup_memory(true);
    e.v14 = e
        .v14
        .maintenance5(true)
        .shader_subgroup_rotate(true)
        .shader_subgroup_rotate_clustered(true)
        .shader_float_controls2(true)
        .shader_expect_assume(true)
        .index_type_uint8(true)
        .host_image_copy(opt.host_image_copy);
    e.heap.descriptor_heap = 1;
    e.untyped.shader_untyped_pointers = 1;
    e.accel.acceleration_structure = 1;
    e.ray_query.ray_query = 1;
    e.position_fetch.ray_tracing_position_fetch = 1;
    e.mesh = e
        .mesh
        .task_shader(true)
        .mesh_shader(true)
        .mesh_shader_queries(opt.mesh_queries);
    e.cluster.cluster_acceleration_structure = 1;
    e.ptlas.partitioned_acceleration_structure = 1;
    e.maintenance8.maintenance8 = 1;
    e.reconvergence.shader_maximal_reconvergence = 1;
    // The shared atomics are for hooks' libraries, whose own structs can't set them.
    e.atomic_float = e
        .atomic_float
        .shader_buffer_float32_atomic_add(true)
        .shader_shared_float32_atomics(q.atomic_float.shader_shared_float32_atomics != 0)
        .shader_shared_float32_atomic_add(q.atomic_float.shader_shared_float32_atomic_add != 0);
    e.quad_control.shader_quad_control = 1;
    e.relaxed_extended.shader_relaxed_extended_instruction = 1;
    e.ray_pipeline.ray_tracing_pipeline = 1;
    e.ray_pipeline.ray_tracing_pipeline_trace_rays_indirect = 1;
    e.reorder.ray_tracing_invocation_reorder = 1;
    e.lss.linear_swept_spheres = 1;
    e.omm.micromap = 1;
    e.address_commands.device_address_commands = 1;
    e.indirect_copy = e
        .indirect_copy
        .indirect_memory_copy(true)
        .indirect_memory_to_image_copy(true);
    e.unified.unified_image_layouts = 1;
    e.abort.shader_abort = 1;
    e.constant_data.shader_constant_data = 1;
    e.coop.cooperative_vector = 1;
    e.coop.cooperative_vector_training = opt.cooperative_vector_training.into();
    e.replicated.shader_replicated_composites = 1;
    e.matrix.cooperative_matrix = 1;
    e.float8.shader_float8 = 1;
    // For hooks' libraries, as above.
    e.float8.shader_float8_cooperative_matrix = q.float8.shader_float8_cooperative_matrix;
    e.decompression.memory_decompression = 1;
    e.frame_boundary.frame_boundary = 1;
    e.occupancy.compute_occupancy_priority = 1;
    e.generated.device_generated_commands = 1;
    e.executable.pipeline_executable_info = 1;
    e.rt_validation.ray_tracing_validation = 1;
    e.swapchain_maintenance.swapchain_maintenance1 = 1;
    e.present_id2.present_id2 = 1;
    e.present_wait2.present_wait2 = 1;
    e.present_metering.present_metering = 1;
    e.present_timing.present_timing = 1;
    e.fault.device_fault = 1;
    e.fault_ext.device_fault = 1;
    e.priority.memory_priority = 1;
    e.pageable.pageable_device_local_memory = 1;
    e.diagnostics_config.flags = vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_SHADER_DEBUG_INFO
        | vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_RESOURCE_TRACKING
        | vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_AUTOMATIC_CHECKPOINTS
        | vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_SHADER_ERROR_REPORTING;
    e.link(&opt, true);

    let mut extensions = REQUIRED_EXTENSIONS.to_vec();
    extensions.extend_from_slice(surface_names);
    let mut add = |on: bool, names: &[&'static CStr]| {
        if on {
            extensions.extend_from_slice(names);
        }
    };
    add(
        opt.clusters,
        &[
            lye::nv::cluster_acceleration_structure::NAME,
            lye::nv::partitioned_acceleration_structure::NAME,
            lye::ext::ray_tracing_invocation_reorder::NAME,
        ],
    );
    add(opt.ray_dispatch, &[lye::khr::ray_tracing_pipeline::NAME]);
    add(
        opt.relaxed_extended,
        &[lye::khr::shader_relaxed_extended_instruction::NAME],
    );
    add(opt.float_atomic_add, &[lye::ext::shader_atomic_float::NAME]);
    add(opt.lss, &[lye::nv::ray_tracing_linear_swept_spheres::NAME]);
    add(opt.omm, &[lye::khr::opacity_micromap::NAME]);
    add(
        opt.device_address_commands,
        &[lye::khr::device_address_commands::NAME],
    );
    add(opt.indirect_copy, &[lye::khr::copy_memory_indirect::NAME]);
    add(
        opt.unified_image_layouts,
        &[lye::khr::unified_image_layouts::NAME],
    );
    add(opt.memory_priority, &[lye::ext::memory_priority::NAME]);
    add(
        opt.pageable_memory,
        &[lye::ext::pageable_device_local_memory::NAME],
    );
    add(opt.device_fault, &[lye::khr::device_fault::NAME]);
    add(opt.device_fault_ext, &[lye::ext::device_fault::NAME]);
    add(
        opt.shader_abort,
        &[
            lye::khr::shader_abort::NAME,
            lye::khr::shader_constant_data::NAME,
        ],
    );
    add(
        opt.checkpoints,
        &[lye::nv::device_diagnostic_checkpoints::NAME],
    );
    add(opt.aftermath, &[lye::nv::device_diagnostics_config::NAME]);
    add(opt.buffer_marker, &[lye::amd::buffer_marker::NAME]);
    add(
        opt.cooperative_vector,
        &[
            lye::nv::cooperative_vector::NAME,
            lye::ext::shader_replicated_composites::NAME,
        ],
    );
    add(
        opt.cooperative_matrix,
        &[lye::khr::cooperative_matrix::NAME],
    );
    add(opt.shader_float8, &[lye::ext::shader_float8::NAME]);
    add(
        opt.memory_decompression,
        &[lye::ext::memory_decompression::NAME],
    );
    add(opt.host_memory, &[lye::ext::external_memory_host::NAME]);
    add(
        opt.calibrated_timestamps,
        &[lye::khr::calibrated_timestamps::NAME],
    );
    add(opt.frame_boundary, &[lye::ext::frame_boundary::NAME]);
    add(
        opt.occupancy_priority,
        &[lye::nv::compute_occupancy_priority::NAME],
    );
    add(
        opt.generated_commands,
        &[lye::ext::device_generated_commands::NAME],
    );
    add(
        opt.conservative_raster,
        &[lye::ext::conservative_rasterization::NAME],
    );
    add(
        opt.executable_info,
        &[lye::khr::pipeline_executable_properties::NAME],
    );
    add(opt.ray_tracing_validation, &[RAY_TRACING_VALIDATION]);
    add(
        opt.present_wait,
        &[lye::khr::present_id2::NAME, lye::khr::present_wait2::NAME],
    );
    add(opt.low_latency, &[lye::nv::low_latency2::NAME]);
    add(opt.present_metering, &[lye::nv::present_metering::NAME]);
    add(opt.hdr_metadata, &[lye::ext::hdr_metadata::NAME]);
    // Calibrated timestamps are already in the list when present timing is on.
    add(opt.present_timing, &[lye::ext::present_timing::NAME]);
    Ok(Selection {
        extensions,
        offered: list,
        optional: opt,
        enable: e,
    })
}

/// The error for what `device`, or the instance, lacks.
pub(super) fn unsupported(device: &str, missing: String) -> Error {
    Error::Unsupported {
        device: device.to_owned(),
        missing,
    }
}
